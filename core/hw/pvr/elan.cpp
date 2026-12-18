// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
bool ta_native_ready();
#include <android/log.h>
#include <sched.h>
#include <sys/resource.h>
/*
	Copyright 2022 flyinghead

	This file is part of Flycast.

    Flycast is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 2 of the License, or
    (at your option) any later version.

    Flycast is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with Flycast.  If not, see <https://www.gnu.org/licenses/>.
 */
/*
 * VideoLogic custom transformation & lighting (T&L) chip (codenamed: ELAN)
 * 32 MB RAM
 * Clock: 100 MHz
 * 16 light sources per polygon
 *   ambient, parallel, point or spot (Fog lights and alpha lights also exist)
 *   Perspective conversion
 *   Near, far and side clipping, offscreen and backface culling
 *   bump mapping, environmental mapping
 * dynamic & static model processing
 * model cache system
 *
 * Each PVR2 chip renders half the screen (rectangular, stripes, and checker board options)
 * so textures have to be duplicated in each vram
 *
 * Area 0:
 * 005f6800 - 005f7cff asic A regs
 * 005f8000 - 005f9fff CLXA regs
 * 025f6800 - 025f7cff asic B regs
 * 025f8000 - 025f9fff CLXB regs
 *
 * Area 1:
 * 05000000 - 06ffffff CLXA vram
 * 07000000 - 08ffffff CLXB vram
 *
 * Area 2:
 * 085f6800 - 085f7cff  write both asic regs
 * 085f8000 - 085f9fff  write both PVR regs
 * 08800000 - 088000ff? elan regs
 * 09000000 - ?         elan command buffer
 * 0A000000 - 0bfffffff elan RAM
 */
#ifdef __ANDROID__
#include <sys/mman.h>
#include <unistd.h>
#endif
#include <thread>
#include <mutex>
#include <deque>
#include <condition_variable>
#include <atomic>
#include <unordered_map>
#include <list>
#include "elan.h"
#include "hw/mem/addrspace.h"
#include "pvr_mem.h"
#include "ta.h"
#include "ta_ctx.h"
#include "hw/holly/holly_intc.h"
#include "hw/holly/sb.h"
#include "hw/sh4/sh4_mem.h"
#include "hw/sh4/sh4_mmr.h"
#include "hw/sh4/sh4_sched.h"
#include "serialize.h"
#include "elan_struct.h"
#include "network/ggpo.h"
#include "cfg/option.h"
#include "hw/pvr/shared_geometry.h"
#ifdef FLYCAST_MALI_G52
#include "rend/mali/stream.h"
#include "rend/mali/placement.h"
#endif
#include "strip_depth.h"
#include <array>
#include <type_traits>
#ifdef __ARM_NEON
#include <arm_neon.h>
#endif
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>

void fillCapturedBackground(PolyParam *, Vertex *);
namespace elan {

constexpr u32 ELAN_RAM_MASK = ERAM_SIZE_MAX - 1;

static addrspace::handler elanRegHandler;
static addrspace::handler elanCmdHandler;
static addrspace::handler elanRamHandler;

u8 *RAM;
static u8 *view;
constexpr unsigned maxRoots = 4;
static bool mirrorBanks[maxRoots][ERAM_SIZE_MAX / 4096];
static bool *mirrored;
void finishChain(int);
u32 ERAM_SIZE;

static u32 reg10;
static u32 reg74;
static void markReset();
static bool canDeferRegisterJoin(bool status);
static u32 reg30 = 0x31;

static u32 elanCmd[32 / 4];

static int schedId = -1;

static u32 DYNACALL read_elanreg(u32 paddr)
{
	u32 addr = paddr & 0x01ffffff;
	switch (addr >> 16)
	{
	case 0x5F:
		if (addr >= 0x005F6800 && addr <= 0x005F7CFF)
			return sb_ReadMem(paddr);
		if (addr >= 0x005F8000 && addr <= 0x005F9FFF)
			return pvr_ReadReg(paddr);

		INFO_LOG(PVR, "Read from area2 not implemented [Unassigned], addr=%x", addr);
		return 0;

	case 0x80:
		//if ((addr & 0xFF) != 0x74)
		DEBUG_LOG(PVR, "ELAN read %08x [pc %08x]", addr, p_sh4rcb->cntx.pc);
		switch (addr & 0xFF)
		{
		case 0: // magic number
			return 0xe1ad0000;
		case 4: // revision
			return 0x10;	// 1 or x10
		case 0xc:
			// command queue size
			// loops until < 2 (v1) or 3 (v10)
			return 1;
		case 0x10: // sh4 if control?
			// b0 broadcast on cs1
			// b1 elan channel 2
			// b2 enable pvr #2
			// rewritten by bios as reg10 & ~1
			return reg10;
		case 0x14: // SDRAM refresh
			return 0x2029; //default 0x1429
		case 0x1c: // SDRAM CFG
			return 0x87320961;
		case 0x30: // Macro tiler config
			// 0 0 l l  l l l l  t t t t  0 0 r r  r r r r  b b b b  0 0 V H  0 0 0 T
			// lllll: left tile
			// tttt: top tile
			// rrrrrr: right tile
			// bbbb: bottom tile
			// V: tile vertically
			// H: tile horizontally
			// T: tiler enabled
			return reg30;
		case 0x74:
			// b0 dma completed
			// b1 cmd completed
			// b2-b3 geometry timeouts
			// b4-b6 errors?
			// Completion and DMA bits belong to this thread. A validated,
			// unsealed chain has no remaining guest-visible side effects.
			if (!canDeferRegisterJoin(true))
				finishChain(3);
			return reg74;
		case 0x78:	// IRQ MASK
			// 6 bits?
			return 0;
		default:
			return 0;
		}

	default:
		INFO_LOG(PVR, "Read from area2 not implemented [Unassigned], addr=%x", addr);
		return 0;
	}
}

static void DYNACALL write_elanreg(u32 paddr, u32 data)
{
	u32 addr = paddr & 0x01ffffff;
	// The border is consumed by display output, never by the TA parser.
	// Only the emulation thread writes completion status on validated chains.
	// Keep the guest acknowledge immediate. Do not postpone the write itself.
	const bool completion = addr == 0x00800074u && data == 2;
	// Ordinary PVR backing storage only, no inputs for TA decoding.
    const bool storage = addr > 0x005f8000u + SIGNATURE2_addr
            && addr < 0x005f8000u + FOG_TABLE_START_addr && !(addr & 3);
    // Existing D0 case has no side effects. The reset handler changes
    // status only for a zero write, which remains a synchronization point.
    const bool inert = addr==0x008000d0u || (addr==0x00800008u && data!=0);
    const bool reset = addr==0x00800008u && data==0;
    const bool renderStart = addr==0x005f8000u+STARTRENDER_addr;
    // Active IRQ waits run synchronously. No handed-off parser job
    // reads or modifies the normal interrupt bits.
    const bool interrupt = addr==SB_ISTNRM_addr;
    // These control display state or the raw TA input FSM, neither used
    // by the validated private parser. The write still runs immediately.
    const bool frameSetup = [addr]{
        const u32 reg=addr-0x005f8000u;
        if(reg>=FOG_TABLE_START_addr && reg<=FOG_TABLE_END_addr && !(reg&3))return true;
        switch(reg) {
          case SOFTRESET_addr: case FOG_COL_RAM_addr: case FOG_DENSITY_addr:
          case FB_R_SOF1_addr: case FB_R_SOF2_addr: case FB_W_SOF1_addr:
          case REGION_BASE_addr: case PARAM_BASE_addr:
          case ISP_BACKGND_D_addr: case ISP_BACKGND_T_addr:
          case FB_X_CLIP_addr: case FB_Y_CLIP_addr: case FB_W_LINESTRIDE_addr:
          case FB_W_CTRL_addr: case FB_R_CTRL_addr: return true;
          default:return false;
        }
    }();
    if ((!frameSetup && !interrupt && !reset && !renderStart && !inert && !storage && !completion && addr != 0x005f8000u + VO_BORDER_COL_addr) || !canDeferRegisterJoin(false))
		finishChain(3);
	switch (addr >> 16)
	{
	case 0x5F:
		if (addr>= 0x005F6800 && addr <= 0x005F7CFF)
			sb_WriteMem(paddr, data);
		else if (addr >= 0x005F8000 && addr <= 0x005F9FFF)
			pvr_WriteReg(paddr, data);
		else
			INFO_LOG(PVR, "Write to area2 not implemented [Unassigned], addr=%x, data=%x", addr, data);
		break;

	case 0x80:
		//if ((addr & 0xFF) != 0x74)
		DEBUG_LOG(PVR, "ELAN write %08x = %x", addr, data);
		switch (addr & 0xFF)
		{
		case 0x0:
			// 0 multiple times (_kmtlifAbortDisplayListProcessing)
			break;
		// 0x4: _kmtlifAbortDisplayListProcessing: 0
		case 0x8: // write-only. reset ?
			// 1 then 0
			// bios: 5
			// _kmtlifAbortDisplayListProcessing: 5 then 0
			// _kmtlifHandleDMATimeout: 1, 0, 4, 0...
			if (data == 0) { markReset(); reg74 = 0; }
			break;
		case 0xc:
			// 0
			break;
		case 0x10: // sh4 if control?
			reg10 = data;
			break;
		case 0x14: // SDRAM refresh
			// x2029
			break;
		case 0x1c: // SDRAM CFG
			break;
		case 0x30:
			reg30 = data;
			break;
		case 0x74:	// IRQ STAT
			reg74 &= ~data;
			break;
		// _kmtlifSetupElanInts:
		// 78 = 3f
		// 7C = 0
		// 80 = 17
		// 84 = 2b
		// 88 = 0
		case 0xd0: // _kmtlifSetCullingRegister
			// 6
			break;
		default:
			break;
		}
		break;

	default:
		INFO_LOG(PVR, "Write to area2 not implemented [Unassigned], addr=%x, data=%x", addr, data);
		break;
	}
}

static glm::vec4 unpackColor(u32 color)
{
	return glm::vec4((float)((color >> 16) & 0xff) / 255.f,
			(float)((color >> 8) & 0xff) / 255.f,
			(float)(color & 0xff) / 255.f,
			(float)(color >> 24) / 255.f);
}

static glm::vec4 unpackColor(u8 red, u8 green, u8 blue, u8 alpha = 0)
{
	return glm::vec4((float)red / 255.f, (float)green / 255.f, (float)blue / 255.f, (float)alpha / 255.f);
}

static u32 packColorBGRA(const glm::vec4& color)
{
	return (int)(std::min(1.f, color.a) * 255.f) << 24
			| (int)(std::min(1.f, color.r) * 255.f) << 16
			| (int)(std::min(1.f, color.g) * 255.f) << 8
			| (int)(std::min(1.f, color.b) * 255.f);
}

static u32 packColorRGBA(const glm::vec4& color)
{
	return (int)(std::min(1.f, color.r) * 255.f)
			| (int)(std::min(1.f, color.g) * 255.f) << 8
			| (int)(std::min(1.f, color.b) * 255.f) << 16
			| (int)(std::min(1.f, color.a) * 255.f) << 24;
}

static u32 (*packColor)(const glm::vec4& color) = packColorRGBA;

static GMP *curGmp;
static glm::mat4x4 curMatrix;
static int taMVMatrix = -1;
static int taNormalMatrix = -1;
static glm::mat4 projectionMatrix;
// Only the ELAN producer reads or writes this revision. A batch owns
// the actual matrices until the renderer finishes with all its jobs.
static u64 transformRevision;
static LightModel *curLightModel;
static ElanBase *curLights[MAX_LIGHTS];
static float nearPlane = 0.001f;
static float farPlane = 100000.f;
static bool envMapping;
static bool cullingReversed;
static bool openModifierVolume;
static bool shadowedVolume;
static TSP modelTSP;
static glm::vec4 gmpDiffuseColor0;
static glm::vec4 gmpSpecularColor0;
static glm::vec4 gmpDiffuseColor1;
static glm::vec4 gmpSpecularColor1;

struct State
{
	static constexpr u32 Null = 0xffffffff;

	u32 gmp = Null;
	u32 instance = Null;
	u32 lightModel = Null;
	u32 lights[MAX_LIGHTS] = {
			Null, Null, Null, Null, Null, Null, Null, Null,
			Null, Null, Null, Null, Null, Null, Null, Null
	};
	bool lightModelUpdated = false;
	float envMapUOffset = 0.f;
	float envMapVOffset = 0.f;
	float projMatrix[4] = { 579.411194f, -320.f, -579.411194f, -240.f };
	int projMatrixIdx = -1;

	void reset()
	{
		gmp = Null;
		instance = Null;
		lightModel = Null;
		for (auto& light : lights)
			light = Null;
		projMatrixIdx = -1;
		update();
		if (isDirectX(config::RendererType))
			packColor = packColorBGRA;
		else
			packColor = packColorRGBA;
	}
	void setMatrix(InstanceMatrix *pinstance)
	{
		instance = elanRamAddress(pinstance);
		updateMatrix();
	}

	void updateMatrix()
	{
		if (instance == Null)
		{
			taMVMatrix = -1;
			taNormalMatrix = -1;
			envMapUOffset = 0.f;
			envMapVOffset = 0.f;
			return;
		}
		InstanceMatrix *mat = (InstanceMatrix *)&view[instance];
		DEBUG_LOG(PVR, "Matrix %f %f %f %f\n       %f %f %f %f\n       %f %f %f %f\nLight: %f %f %f\n       %f %f %f\n       %f %f %f",
				-mat->tm00, -mat->tm10, -mat->tm20, -mat->tm30,
				mat->tm01, mat->tm11, mat->tm21, mat->tm31,
				-mat->tm02, -mat->tm12, -mat->tm22, -mat->tm32,
				mat->lm00, mat->lm10, mat->lm20,
				mat->lm01, mat->lm11, mat->lm21,
				mat->lm02, mat->lm12, mat->lm22);

		curMatrix = glm::mat4x4{
			-mat->tm00, mat->tm01, -mat->tm02, 0.f,
			-mat->tm10, mat->tm11, -mat->tm12, 0.f,
			-mat->tm20, mat->tm21, -mat->tm22, 0.f,
			-mat->tm30, mat->tm31, -mat->tm32, 1.f
		};
		glm::mat4x4 normalMatrix = glm::mat4x4{
			mat->lm00, mat->lm01, mat->lm02, 0.f,
			mat->lm10, mat->lm11, mat->lm12, 0.f,
			mat->lm20, mat->lm21, mat->lm22, 0.f,
			-mat->tm30, mat->tm31, -mat->tm32, 1.f
		};
		nearPlane = mat->_near;
		farPlane = mat->_far;
		envMapUOffset = mat->envMapU;
		envMapVOffset = mat->envMapV;
		++transformRevision;
		taMVMatrix = ta_add_matrix(glm::value_ptr(curMatrix));
		if (normalMatrix != curMatrix)
			taNormalMatrix = ta_add_matrix(glm::value_ptr(normalMatrix));
		else
			taNormalMatrix = taMVMatrix;
	}

	void setProjectionMatrix(void *p)
	{
		ProjMatrix *pm = (ProjMatrix *)&view[elanRamAddress(p)];
		projMatrix[0] = pm->fx;
		projMatrix[1] = pm->tx;
		projMatrix[2] = pm->fy;
		projMatrix[3] = pm->ty;
		DEBUG_LOG(PVR, "Proj matrix x: %f %f y: %f %f near %f far %f", pm->fx, pm->tx, pm->fy, pm->ty, nearPlane, farPlane);
		updateProjectionMatrix();
	}

	void updateProjectionMatrix()
	{
		// fx = -m00 * w/2
		// tx = -m20 * w/2 + left + w/2
		// fy = -m11 * h/2
		// ty = -m21 * h/2 + top + h/2
		projectionMatrix = glm::mat4(
				-projMatrix[0], 0,               0,  0,
				0,              projMatrix[2],   0,  0,
				-projMatrix[1], -projMatrix[3], -1, -1,
				0,              0,               0,  0
		);
		++transformRevision;
		projMatrixIdx = ta_add_matrix(glm::value_ptr(projectionMatrix));
	}

	void resetProjectionMatrix()
	{
		projMatrix[0] = 579.411194f;
		projMatrix[1] = -320.f;
		projMatrix[2] = -579.411194f;
		projMatrix[3] = -240.f;
	}

	int getProjectionMatrixIndex()
	{
		if (projMatrixIdx == -1)
			updateProjectionMatrix();
		return projMatrixIdx;
	}

	void setGMP(void *p)
	{
		gmp = elanRamAddress(p);
		updateGMP();
	}

	void updateGMP()
	{
		if (gmp == Null)
		{
			curGmp = nullptr;
			gmpDiffuseColor0 = glm::vec4(0);
			gmpSpecularColor0 = glm::vec4(0);
			gmpDiffuseColor1 = glm::vec4(0);
			gmpSpecularColor1 = glm::vec4(0);
		}
		else
		{
			curGmp = (GMP *)&view[gmp];
			DEBUG_LOG(PVR, "GMP paramSelect %x", curGmp->paramSelect.full);
			if (curGmp->paramSelect.d0)
				gmpDiffuseColor0 = unpackColor(curGmp->diffuse0);
			else
				gmpDiffuseColor0 = glm::vec4(0);
			if (curGmp->paramSelect.s0)
				gmpSpecularColor0 = unpackColor(curGmp->specular0);
			else
				gmpSpecularColor0 = glm::vec4(0);
			if (curGmp->paramSelect.d1)
				gmpDiffuseColor1 = unpackColor(curGmp->diffuse1);
			else
				gmpDiffuseColor1 = glm::vec4(0);
			if (curGmp->paramSelect.s1)
				gmpSpecularColor1 = unpackColor(curGmp->specular1);
			else
				gmpSpecularColor1 = glm::vec4(0);
		}
	}

	void setLightModel(void *p)
	{
		lightModel = elanRamAddress(p);
		updateLightModel();
	}

	void updateLightModel()
	{
		lightModelUpdated = true;
		if (lightModel == Null)
			curLightModel = nullptr;
		else
		{
			curLightModel = (LightModel *)&view[lightModel];
			DEBUG_LOG(PVR, "Light model mask: diffuse %04x specular %04x, ambient base %08x offset %08x", curLightModel->diffuseMask0, curLightModel->specularMask0,
					curLightModel->ambientBase0, curLightModel->ambientOffset0);
		}
	}

	void setLight(int lightId, void *p)
	{
		lights[lightId] = elanRamAddress(p);
		updateLight(lightId);
	}

	void updateLight(int lightId)
	{
		lightModelUpdated = true;
		if (lights[lightId] == Null)
		{
			elan::curLights[lightId] = nullptr;
			return;
		}
		PointLight *plight = (PointLight *)&view[lights[lightId]];
		if (plight->pcw.parallelLight)
		{
			ParallelLight *light = (ParallelLight *)plight;
			DEBUG_LOG(PVR, "  Parallel light %d: [%x] routing %d dmode %d col %d %d %d dir %f %f %f", light->lightId, plight->pcw.full,
					light->routing, light->dmode,
					light->red, light->green, light->blue,
					light->getDirX(), light->getDirY(), light->getDirZ());
		}
		else
		{
			DEBUG_LOG(PVR, "  Point light %d: [%x] routing %d dmode %d smode %d col %d %d %d dir %f %f %f pos %f %f %f dist %f %f angle %f %f",
					plight->lightId, plight->pcw.full, plight->routing, plight->dmode, plight->smode,
					plight->red, plight->green, plight->blue,
					plight->getDirX(), plight->getDirY(), plight->getDirZ(),
					plight->posX, plight->posY, plight->posZ,
					plight->distA(), plight->distB(),
					plight->angleA(), plight->angleB());
		}
		elan::curLights[lightId] = plight;
	}

	void update()
	{
		updateMatrix();
		updateGMP();
		updateLightModel();
		for (u32 i = 0; i < MAX_LIGHTS; i++)
			updateLight(i);
	}

	static u32 elanRamAddress(void *p)
	{
		if ((u8 *)p < view || (u8 *)p >= view + ERAM_SIZE)
			return Null;
		else
			return (u32)((u8 *)p - view);
	}

	void serialize(Serializer& ser)
	{
		ser << ta_get_list_type();
		ser << gmp;
		ser << instance;
		ser << projMatrix;
		ser << ta_get_tileclip();
		ser << lightModel;
		ser << lights;
	}

	void deserialize(Deserializer& deser)
	{
		projMatrixIdx = -1;
		if (deser.version() < Deserializer::V24)
		{
			reset();
			resetProjectionMatrix();
			return;
		}
		ta_parse_reset();
		u32 listType;
		deser >> listType;
		ta_set_list_type(listType);
		deser >> gmp;
		deser >> instance;
		if (deser.version() < Deserializer::V40)
		{
			deser.skip<u32>();	// projMatrix address
			resetProjectionMatrix();
		}
		else {
			deser >> projMatrix;
		}
		u32 tileclip;
		deser >> tileclip;
		ta_set_tileclip(tileclip);
		deser >> lightModel;
		deser >> lights;
		update();
	}
};

static State state;

static void setCoords(Vertex& vtx, float x, float y, float z)
{
	vtx.x = x;
	vtx.y = y;
	vtx.z = z;
}

static void SetEnvMapUV(Vertex& vtx)
{
	if (envMapping)
	{
		vtx.u = state.envMapUOffset;
		vtx.v = state.envMapVOffset;
		vtx.u1 = state.envMapUOffset;
		vtx.v1 = state.envMapVOffset;
	}
}

template<typename T>
static glm::vec3 getNormal(const T& vtx)
{
	// The signed 8-bit normal components have only 256 possible values.
	static constexpr auto normals = [] {
		std::array<float, 256> table{};
		for (int i = 0; i < 256; ++i)
			table[i] = (i < 128 ? i : i - 256) / 127.f;
		return table;
	}();
	return { normals[vtx.header.nx], normals[vtx.header.ny], normals[vtx.header.nz] };
}

template<typename T>
static void setNormal(Vertex& vd, const T& vs)
{
	glm::vec3 normal = getNormal(vs);
	vd.nx = normal.x;
	vd.ny = normal.y;
	vd.nz = normal.z;
}

static void setModelColors(glm::vec4& baseCol0, glm::vec4& offsetCol0, glm::vec4& baseCol1, glm::vec4& offsetCol1)
{
	if (curGmp == nullptr)
		return;
	if (curGmp->paramSelect.d0)
		baseCol0 = gmpDiffuseColor0;
	if (curGmp->paramSelect.s0)
		offsetCol0 = gmpSpecularColor0;
	if (curGmp->paramSelect.d1)
		baseCol1 = gmpDiffuseColor1;
	if (curGmp->paramSelect.s1)
		offsetCol1 = gmpSpecularColor1;
}

// Colors selected by the model stay fixed for the entire polygon list.
// Vertex RGB values already have eight bits per channel.
struct ListColors
{
	bool env = envMapping;
	bool useVertex0 = !curGmp || !curGmp->paramSelect.d0;
	bool useVertex1 = !curGmp || !curGmp->paramSelect.d1;
	bool bgra = packColor == packColorBGRA;

	void init(Vertex& v) const
	{
		glm::vec4 base0(1), spec0(0), base1(1), spec1(0);
		setModelColors(base0, spec0, base1, spec1);
		store(v.col, packColor(base0));
		store(v.spc, packColor(spec0));
		store(v.col1, packColor(base1));
		store(v.spc1, packColor(spec1));
	}

	static void store(u8 *dst, u32 value)
	{
		memcpy(dst, &value, sizeof(value));
	}

	u32 format(u32 flags) const
	{
		return flags | (env << 16) | (useVertex0 << 17) | (useVertex1 << 18) | (bgra << 19);
	}

	u32 fromArgb(u32 value) const
	{
		return bgra ? value : (value & 0xff00ff00u)
				| ((value & 0xffu) << 16) | ((value >> 16) & 0xffu);
	}
};

template<typename T>
#if defined(__ANDROID__) && defined(__clang__)
__attribute__((always_inline))
#endif
static void convertVertex(const T& vs, Vertex& vd, const ListColors& colors)
{
	setCoords(vd, vs.x, vs.y, vs.z);
	setNormal(vd, vs);
	if constexpr (!std::is_same_v<T, N2_VERTEX> && !std::is_same_v<T, N2_VERTEX_VR>)
	{
		if (!colors.env)
		{
			vd.u = vd.u1 = vs.uv.u;
			vd.v = vd.v1 = vs.uv.v;
		}
	}
	if constexpr (std::is_same_v<T, N2_VERTEX_VR> || std::is_same_v<T, N2_VERTEX_VUR>)
	{
		if (colors.useVertex0)
			colors.store(vd.col, colors.fromArgb(vs.rgb.argb0));
		if (colors.useVertex1)
			colors.store(vd.col1, colors.fromArgb(vs.rgb.argb1));
	}
	if constexpr (std::is_same_v<T, N2_VERTEX_VUB>)
	{
		// Stuff the bump map normals and parameters in the specular colors
		vd.spc[0] = vs.bump.tangent.x;
		vd.spc[1] = vs.bump.tangent.y;
		vd.spc[2] = vs.bump.tangent.z;
		vd.spc1[0] = vs.bump.bitangent.x;
		vd.spc1[1] = vs.bump.bitangent.y;
		vd.spc1[2] = vs.bump.bitangent.z;
		vd.spc[3] = vs.bump.scaleFactor.bumpDegree; // always 255?
		vd.spc1[3] = vs.bump.scaleFactor.fixedOffset; // always 0?
	}
}

// Only the ELAN producer accesses this cache. A protected range stays
// unchanged until its first write, at which point frozen() rejects it.
#ifdef __ANDROID__
static bool frozen(const u8 *data, size_t size, bool protect);
struct LocalBounds
{
	const void *source;
	size_t stride;
	u32 count;
	glm::vec3 min, max;
};
static LocalBounds boundsCache[2048]{};
#endif

template <typename T>
static void localBounds(const T* vertices, u32 count, glm::vec3& min, glm::vec3& max)
{
	min = { 1e38f, 1e38f, 1e38f };
	max = { -1e38f, -1e38f, -1e38f };
	u32 i = 0;
#ifdef __ARM_NEON
	// All ELAN vertex formats start with a packed header followed by XYZ.
	if (count >= 8)
	{
		float32x4_t lo = vdupq_n_f32(1e38f);
		float32x4_t hi = vdupq_n_f32(-1e38f);
		for (; i < count; ++i)
		{
#if defined(__ANDROID__) && defined(__arm__)
			// Prefetch interleaved positions ahead of the bounds scan on Cortex-A53.
			if (count - i > 12)
				__builtin_prefetch(vertices + i + 12);
#endif
			float32x4_t xyz;
			memcpy(&xyz, static_cast<const N2_VERTEX*>(&vertices[i]), sizeof(xyz));
			xyz = vsetq_lane_f32(0.f, xyz, 0);
			lo = vminq_f32(lo, xyz);
			hi = vmaxq_f32(hi, xyz);
		}
		min = { vgetq_lane_f32(lo, 1), vgetq_lane_f32(lo, 2), vgetq_lane_f32(lo, 3) };
		max = { vgetq_lane_f32(hi, 1), vgetq_lane_f32(hi, 2), vgetq_lane_f32(hi, 3) };
	}
#endif
	for (; i < count; i++)
	{
		glm::vec3 pos{ vertices[i].x, vertices[i].y, vertices[i].z };
		min = glm::min(min, pos);
		max = glm::max(max, pos);
	}
}

template <typename T>
static void boundingBox(const T* vertices, u32 count, glm::vec3& min, glm::vec3& max,
		const glm::mat4& curMatrix, bool producer)
{
#ifdef __ANDROID__
	if (producer && count >= 64 && !settings.network.online && !config::GGPOEnable
			&& frozen(reinterpret_cast<const u8 *>(vertices), sizeof(T) * count, true))
	{
		const auto key = uintptr_t(vertices) >> 4;
		auto& entry = boundsCache[(key ^ (key >> 11)) % std::size(boundsCache)];
		if (entry.source != vertices || entry.count != count || entry.stride != sizeof(T))
		{
			localBounds(vertices, count, min, max);
			entry = {vertices, sizeof(T), count, min, max};
		}
		else
		{
			min = entry.min;
			max = entry.max;
		}
	}
	else
#endif
		localBounds(vertices, count, min, max);
	glm::vec4 center((min + max) / 2.f, 1);
	glm::vec4 extents(max - glm::vec3(center), 0);
	// transform
	center = curMatrix * center;
	glm::vec3 extentX = curMatrix * glm::vec4(extents.x, 0, 0, 0);
	glm::vec3 extentY = curMatrix * glm::vec4(0, extents.y, 0, 0);
	glm::vec3 extentZ = curMatrix * glm::vec4(0, 0, extents.z, 0);
	// new AA extents
	glm::vec3 newExtent = glm::abs(extentX) + glm::abs(extentY) + glm::abs(extentZ);

	min = glm::vec3(center) - newExtent;
	max = glm::vec3(center) + newExtent;
}

template <typename T>
static bool isBetweenNearAndFar(const T* vertices, u32 count, bool& needNearClipping,
		const glm::mat4& curMatrix, float nearPlane, float farPlane, const glm::mat4& projectionMatrix,
		float *stripDepth = nullptr)
{
	glm::vec3 min;
	glm::vec3 max;
	boundingBox(vertices, count, min, max, curMatrix, stripDepth != nullptr);
	if (min.z > -nearPlane || max.z < -farPlane)
		return false;

	glm::vec4 pmin = projectionMatrix * glm::vec4(min, 1);
	glm::vec4 pmax = projectionMatrix * glm::vec4(max, 1);
	if (std::isnan(pmin.x) || std::isnan(pmin.y) || std::isnan(pmax.x) || std::isnan(pmax.y))
		return false;

	needNearClipping = max.z > -nearPlane;
	// Joining strips and fans duplicates vertices without changing their
	// bounds. Clipping, on the other hand, can change the bounds.
	if (stripDepth && shared_geometry::perStrip() && !needNearClipping && min.z < 0 && std::isfinite(min.z))
		*stripDepth = naomi2StripDepth(min.z, max.z);

	return true;
}

#ifdef __ANDROID__
struct ClipBlock
{
	static constexpr size_t size = 32;
	glm::vec3 lo, hi;
};

static void buildBlocks(const VertexList& verts, std::vector<ClipBlock>& blocks)
{
	blocks.reserve(verts.size() / ClipBlock::size);
	for (size_t end = ClipBlock::size; end <= verts.size(); end += ClipBlock::size)
	{
		glm::vec3 lo(1e30f), hi(-1e30f);
		for (size_t i = end - ClipBlock::size; i < end; i++)
		{
			const glm::vec3 p(verts[i].x, verts[i].y, verts[i].z);
			if (!glm::all(glm::lessThan(glm::abs(p), glm::vec3(1e25f))))
			{
				blocks.clear();
				return;
			}
			lo = glm::min(lo, p);
			hi = glm::max(hi, p);
		}
		blocks.push_back({lo, hi});
	}
}

#endif

// The indexed path consumes a single contiguous, immutable strip. Run the
// same clipping and interpolation rules for both output representations.
template<bool Indexed>
class StripClipper
{
	const glm::mat4& curMatrix;
	float nearPlane;
public:
	using Output = std::conditional_t<Indexed, std::vector<u32>, VertexList>;
	using Item = typename Output::value_type;

	StripClipper(Output& verts, const glm::mat4& transform, float plane, VertexList *cuts = nullptr)
		: curMatrix(transform), nearPlane(plane), output(verts), cuts(cuts) {}
	const Vertex& last() const { return history[(count - 1) & 1]; }

	void add(const Vertex& vtx)
	{
		float z = vtx.x * curMatrix[0][2] + vtx.y * curMatrix[1][2] + vtx.z * curMatrix[2][2] + curMatrix[3][2];
		clip(vtx, -z - nearPlane);
		count++;
	}

#ifdef __ANDROID__
	void addCached(const VertexList& vertices, const std::vector<ClipBlock>& blocks)
	{
		const glm::vec3 m(curMatrix[0][2], curMatrix[1][2], curMatrix[2][2]);
		const auto negative = glm::lessThan(m, glm::vec3(0.f));
		auto distance = [&](float x, float y, float z) {
			return -(x * m.x + y * m.y + z * m.z + curMatrix[3][2]) - nearPlane;
		};
		auto vertexDistance = [&](const Vertex& v) { return distance(v.x, v.y, v.z); };
		const Vertex *v = vertices.data();
		for (const auto& block : blocks)
		{
			const Vertex *end = v + ClipBlock::size;
			// Extremal corners use the same ordered dot product as add().
			const auto farCorner = glm::mix(block.lo, block.hi, negative);
			const auto nearCorner = glm::mix(block.hi, block.lo, negative);
			const float a = distance(nearCorner.x, nearCorner.y, nearCorner.z);
			const float b = distance(farCorner.x, farCorner.y, farCorner.z);
			// Fall back at the boundary, including cancellation in the dot product.
			const auto extent = glm::max(glm::abs(block.lo), glm::abs(block.hi));
			const float margin = 1e-6f * (glm::dot(extent, glm::abs(m))
					+ std::abs(curMatrix[3][2]) + std::abs(nearPlane));
			if (!(std::isfinite(a) && std::isfinite(b) && (a > margin || b < -margin)))
			{
				while (v < end)
					add(*v++);
				continue;
			}
			const bool inside = a > 0;
			// Resolve the two triangles that may touch the previous block.
			if (count < 2 || (clipCode >> 1) != (inside ? 0 : 3))
			{
				add(*v++);
				add(*v++);
			}
			if (inside)
			{
				if (dupeNext)
					output.push_back(original(*v, count));
				dupeNext = false;
				if constexpr (Indexed)
				{
					const size_t start = output.size();
					output.resize(start + (end - v));
					for (int i = 0; i < end - v; ++i)
						output[start + i] = count + i;
				}
				else
					output.insert(output.end(), v, end);
			}
			// Both possible remaining lengths are even. All-outside triangles
			// therefore leave the pending parity correction unchanged.
			count += end - v;
			clipCode = inside ? 0 : 7;
			if constexpr (!Indexed)
			{
				history[count & 1] = end[-2];
				history[(count - 1) & 1] = end[-1];
			}
			pDist = vertexDistance(end[-2]);
			qDist = vertexDistance(end[-1]);
			v = end;
		}
		while (v < vertices.data() + vertices.size())
			add(*v++);
	}
#endif

private:
	static decltype(auto) original(const Vertex& vertex, u32 index)
	{
		if constexpr (Indexed)
			return index;
		else
			return (vertex);
	}

	void sendVertex(const Item& r)
	{
		if (dupeNext)
			output.push_back(r);
		dupeNext = false;
		output.push_back(r);
	}

	// Three-Dimensional Homogeneous Clipping of Triangle Strips
	// Patrick-Gilles Maillot. Graphics Gems II - 1991
	void clip(const Vertex& r, float rDist)
	{
		const Vertex& p = Indexed ? (count >= 2 ? (&r)[-2] : r) : history[count & 1];
		const Vertex& q = Indexed ? (count >= 1 ? (&r)[-1] : r) : history[(count + 1) & 1];
		clipCode >>= 1;
		clipCode |= (int)(rDist < 0) << 2;
		if (count == 1)
		{
			switch (clipCode >> 1) {
			case 0: // Q and R inside
				sendVertex(original(q, count - 1));
				sendVertex(original(r, count));
				break;
			case 1: // Q outside, R inside
				sendVertex(interpolate(q, qDist, r, rDist));
				sendVertex(original(r, count));
				break;
			case 2: // Q inside, R outside
				sendVertex(original(q, count - 1));
				sendVertex(interpolate(q, qDist, r, rDist));
				break;
			case 3: // Q and R outside
				break;
			}
		}
		else if (count >= 2)
		{
			switch (clipCode)
			{
			case 0: // all inside
				sendVertex(original(r, count));
				break;
			case 1: // P outside, Q and R inside
				sendVertex(interpolate(r, rDist, p, pDist));
				sendVertex(original(q, count - 1));
				sendVertex(original(r, count));
				break;
			case 2: // P inside, Q outside and R inside
				sendVertex(original(r, count));
				sendVertex(interpolate(q, qDist, r, rDist));
				sendVertex(original(r, count));
				break;
			case 3: // P and Q outside, R inside
				{
					Item tmp = interpolate(r, rDist, p, pDist);
					sendVertex(tmp);
					sendVertex(tmp);
					sendVertex(tmp); // One more to preserve strip swap order
					sendVertex(interpolate(q, qDist, r, rDist));
					sendVertex(original(r, count));
				}
				break;
			case 4: // P and Q inside, R outside
				sendVertex(interpolate(r, rDist, p, pDist));
				sendVertex(original(q, count - 1));
				sendVertex(interpolate(q, qDist, r, rDist));
				break;
			case 5: // P outside, Q inside, R outside
				sendVertex(interpolate(q, qDist, r, rDist));
				break;
			case 6: // P inside, Q and R outside
				{
					Item tmp = interpolate(r, rDist, p, pDist);
					sendVertex(tmp);
					sendVertex(tmp);
					sendVertex(tmp); // One more to preserve strip swap order
				}
				break;
			case 7: // P, Q and R outside
				dupeNext = !dupeNext;
				break;
			}
		}
		if constexpr (!Indexed)
			history[count & 1] = r;
		pDist = qDist;
		qDist = rDist;
	}

	Item interpolate(const Vertex& v1, float f1, const Vertex& v2, float f2)
	{
		Vertex v;
		float a2 = std::abs(f1) / (std::abs(f1) + std::abs(f2));
		float a1 = 1 - a2;
		v.x = v1.x * a1 + v2.x * a2;
		v.y = v1.y * a1 + v2.y * a2;
		v.z = v1.z * a1 + v2.z * a2;

		v.u = v1.u * a1 + v2.u * a2;
		v.v = v1.v * a1 + v2.v * a2;
		v.u1 = v1.u1 * a1 + v2.u1 * a2;
		v.v1 = v1.v1 * a1 + v2.v1 * a2;

#ifdef __ARM_NEON
		// Each base/specular pair contains eight unsigned channels.
		static_assert(offsetof(Vertex, spc) == offsetof(Vertex, col) + 4);
		static_assert(offsetof(Vertex, spc1) == offsetof(Vertex, col1) + 4);
		auto mix = [a1, a2](uint32x4_t x, uint32x4_t y) {
			const auto c = vmlaq_n_f32(vmulq_n_f32(vcvtq_f32_u32(x), a1), vcvtq_f32_u32(y), a2);
#if __ARM_ARCH >= 8
			return vcvtaq_u32_f32(c);
#else
			const auto whole = vcvtq_u32_f32(c);
			const auto frac = vsubq_f32(c, vcvtq_f32_u32(whole));
			return vsubq_u32(whole, vcgeq_f32(frac, vdupq_n_f32(0.5f)));
#endif
		};
		auto colors = [&](size_t offset) {
			const auto x = vmovl_u8(vld1_u8(reinterpret_cast<const u8 *>(&v1) + offset));
			const auto y = vmovl_u8(vld1_u8(reinterpret_cast<const u8 *>(&v2) + offset));
			const auto a = mix(vmovl_u16(vget_low_u16(x)), vmovl_u16(vget_low_u16(y)));
			const auto b = mix(vmovl_u16(vget_high_u16(x)), vmovl_u16(vget_high_u16(y)));
			vst1_u8(reinterpret_cast<u8 *>(&v) + offset, vmovn_u16(vcombine_u16(vmovn_u32(a), vmovn_u32(b))));
		};
		colors(offsetof(Vertex, col));
		colors(offsetof(Vertex, col1));
#else
		for (size_t i = 0; i < std::size(v1.col); i++)
		{
			v.col[i] = (u8)std::round(v1.col[i] * a1 + v2.col[i] * a2);
			v.spc[i] = (u8)std::round(v1.spc[i] * a1 + v2.spc[i] * a2);
			v.col1[i] = (u8)std::round(v1.col1[i] * a1 + v2.col1[i] * a2);
			v.spc1[i] = (u8)std::round(v1.spc1[i] * a1 + v2.spc1[i] * a2);
		}
#endif
		v.nx = v1.nx * a1 + v2.nx * a2;
		v.ny = v1.ny * a1 + v2.ny * a2;
		v.nz = v1.nz * a1 + v2.nz * a2;

		if constexpr (Indexed)
		{
			// Source indices are small positive values. Complement intersection
			// indices so a duplicated cut only needs one new vertex.
			cuts->push_back(v);
			return ~u32(cuts->size() - 1);
		}
		else
			return v;
	}

	Output& output;
	VertexList *cuts;
	int count = 0;
	int clipCode = 0;
	Vertex history[2];
	float pDist = 0;
	float qDist = 0;
	bool dupeNext = false;
};

using TriangleStripClipper = StripClipper<false>;

static bool threadedGeometry()
{
#ifdef __ANDROID__
	return config::ThreadedRendering
			&& shared_geometry::supportsStrips()
			&& !config::EmulateFramebuffer && !settings.network.online && !config::GGPOEnable;
#else
	return false;
#endif
}

// Only stable model data gets protected. A first write invalidates the entire
// page until reset, so dynamic data continues through exact byte checks.
#ifdef __ANDROID__
constexpr u32 pageBytes = 4096;
enum : unsigned
{
	fresh,
	locked,
	dirty
};
static std::atomic<unsigned> pages[ERAM_SIZE_MAX / pageBytes]{};
static_assert(std::atomic<unsigned>::is_always_lock_free);

// Called by the Android fault handler. Keep this path allocation-free.
bool stripWrite(void *address)
{
	const auto offset = uintptr_t(address) - uintptr_t(RAM);
	if (offset >= ERAM_SIZE_MAX)
		return false;
	const unsigned i = offset / pageBytes;
	if (pages[i].load(std::memory_order_relaxed) != locked)
		return false;
	pages[i].store(dirty, std::memory_order_relaxed);
	return mprotect(RAM + i * pageBytes, pageBytes, PROT_READ | PROT_WRITE) == 0;
}

static bool frozenHost(const u8*,size_t,bool);
static bool frozen(const u8 *data, size_t size, bool protect)
{
 if (view!=RAM){
  const uintptr_t off=uintptr_t(data)-uintptr_t(view);
  if (!size||off>=ERAM_SIZE||size>ERAM_SIZE-off) return false;
  for(unsigned i=off/pageBytes;i<=(off+size-1)/pageBytes;++i)
   if(!mirrored[i]||pages[i].load(std::memory_order_relaxed)!=locked)return false;
  return true;
 }
 return frozenHost(data,size,protect);
}
static bool frozenHost(const u8 *data,size_t size,bool protect) {
 const auto offset = uintptr_t(data) - uintptr_t(RAM);
	static const bool supported = sysconf(_SC_PAGESIZE) == pageBytes;
	if (!supported || ERAM_SIZE != ERAM_SIZE_MAX || offset >= ERAM_SIZE || size > ERAM_SIZE - offset)
		return false;
	for (unsigned i = offset / pageBytes; i <= (offset + size - 1) / pageBytes; ++i)
	{
		const unsigned status = pages[i].load(std::memory_order_relaxed);
		if (status == locked)
			continue;
		if (!protect || status == dirty || mprotect(RAM + i * pageBytes, pageBytes, PROT_READ) != 0)
			return false;
		pages[i].store(locked, std::memory_order_relaxed);
	}
	return true;
}

namespace lane { static void invalidateLeaves(); }
static void releasePages()
{
	// A worker clearing packet metadata cannot unlock pages while the
	// producer is snapshotting the following root. Keep protection until reset.
	if (view != RAM)
		return;
	memset(mirrorBanks, 0, sizeof(mirrorBanks));
	lane::invalidateLeaves();
	for (unsigned i = 0; i < ERAM_SIZE_MAX / pageBytes; ++i)
		if (pages[i].exchange(fresh) == locked)
			mprotect(RAM + i * pageBytes, pageBytes, PROT_READ | PROT_WRITE);
}
#else
static bool frozen(const u8 *, size_t, bool) { return false; }
static void releasePages() {}
#endif

#ifdef __ANDROID__
// The screen viewport fits inside the TA tile dimensions. The framebuffer
// scissor may be smaller and uses scaled coordinates, so don't use it here.
// All boxes of a strip use the same projection. Keep the original
// half-pixel and cancellation guards independent of the box order.
struct TilePlanes
{
	struct Plane { glm::vec4 axis, magnitude; };
	glm::vec4 w;
	Plane sides[4];
	float nearLimit;
	bool native, useNear;

	TilePlanes(const float *m, const float *p, const glm::ivec2& extent, float clipPlane, bool ends)
		: w(-m[2], -m[6], -m[10], -m[14]),
		  native(ends && extent.x == 640 && extent.y == 480)
	{
		useNear = native && clipPlane > 0 && std::isfinite(clipPlane)
				&& !m[3] && !m[7] && !m[11] && m[15] == 1;
		nearLimit = useNear ? .98f * clipPlane - .001f : 0.f;
		auto side = [&](int j, float sign, float border) {
			const glm::vec4 row(m[j], m[j+4], m[j+8], m[j+12]);
			const float scale = p[j*5], shift = p[j+8];
			return Plane{row * (sign * scale) - w * (sign * (shift + border)),
					glm::abs(row * scale) + glm::abs(w) * (std::abs(shift) + std::abs(border))};
		};
		sides[0] = side(0, -1, 0);
		sides[1] = side(0, 1, extent.x);
		sides[2] = side(1, -1, 0);
		sides[3] = side(1, 1, extent.y);
	}

	bool outside(const glm::vec3& center, const glm::vec3& radius) const
	{
		const glm::vec4 c(center, 1), r(radius, 0);
		const glm::vec4 size = glm::abs(c) + r;
		auto lower = [&](glm::vec4 axis, glm::vec4 magnitude) {
			return glm::dot(axis, c) - glm::dot(glm::abs(axis), r) - .0001f * glm::dot(magnitude, size);
		};
		if (!(lower(w, glm::abs(w)) > .01f))
		{
			if (!useNear)
				return false;
			if (-lower(-w, glm::abs(w)) < nearLimit)
				return true;
		}
		const float guard = .001f + (native ? .5f : 2.f) * (std::abs(glm::dot(w, c)) + glm::dot(glm::abs(w), r));
		for (const auto& side : sides)
			if (lower(side.axis, side.magnitude) > guard)
				return true;
		return false;
	}
};

static bool supportedProjection(const float *p)
{
	return p[11] == -1 && !p[15] && !p[3] && !p[7] && !p[1] && !p[4] && !p[12] && !p[13];
}

static bool outsideTiles(const rend_context& ctx, const PolyParam& poly,
		const glm::vec3& center, const glm::vec3& radius)
{
	const auto& p = ctx.matrices[poly.projMatrix].mat;
	return supportedProjection(p) && TilePlanes(ctx.matrices[poly.mvMatrix].mat, p, ctx.globClip,
			poly.clipPlane, false).outside(center, radius);
}

static bool checkTiles(const rend_context& ctx)
{
	return !ctx.isRTT && !config::Widescreen && !config::SuperWidescreen
			&& !config::EmulateFramebuffer && ctx.globClip.x > 0 && ctx.globClip.y > 0;
}

// Clip in homogeneous coordinates. The strip (including fan connectors)
// is invisible only if every vertex is beyond the same plane. Leave
// intersecting strips and the original vertex order alone.
template <typename T>
static bool outsideStrip(const rend_context& ctx, const PolyParam& poly, const T *vertices, u32 count)
{
	if (size_t(poly.mvMatrix) >= ctx.matrices.size() || size_t(poly.projMatrix) >= ctx.matrices.size())
		return false;
	const float *m = ctx.matrices[poly.mvMatrix].mat;
	const float *p = ctx.matrices[poly.projMatrix].mat;
	if (p[11] != -1 || p[15] || p[3] || p[7] || p[1] || p[4] || p[12] || p[13])
		return false;

	// The conventional projection uses w = -z. Only the homogeneous
	// shader can reject against the near plane here. The CPU clipper
	// has already handled it for the other path.
	const float width = ctx.globClip.x;
	const float height = ctx.globClip.y;
	const float plane = poly.clipPlane;
	unsigned planes = plane > 0 ? 31 : 15;
	for (u32 i = 0; i < count; ++i)
	{
		const auto& v = vertices[i];
		// Track the size of each sum before cancellation to cover differences
		// between the CPU and shader transforms. Invalid values fail open.
		glm::vec3 pos, mag;
		for (unsigned k = 0; k < 3; ++k)
		{
			const float a = m[k] * v.x, b = m[k + 4] * v.y, c = m[k + 8] * v.z, d = m[k + 12];
			pos[k] = (a + b) + (c + d);
			mag[k] = (std::abs(a) + std::abs(b)) + (std::abs(c) + std::abs(d));
		}
		const float w = -pos.z;
		const float x = p[0] * pos.x + p[8] * pos.z;
		const float y = p[5] * pos.y + p[9] * pos.z;
		const float slack = .01f + (width == 640 && height == 480 ? .5f : 6.f) * std::abs(w);
		const float dx = slack + .0001f * (std::abs(p[0]) * mag.x + (std::abs(p[8]) + width) * mag.z);
		const float dy = slack + .0001f * (std::abs(p[5]) * mag.y + (std::abs(p[9]) + height) * mag.z);
		if (!(dx < 1e30f && dy < 1e30f) || (plane <= 0 && w <= .001f + .0001f * mag.z))
			return false;
		planes &= unsigned(x < -dx) | (unsigned(x > width * w + dx) << 1)
				| (unsigned(y < -dy) << 2) | (unsigned(y > height * w + dy) << 3)
				| (unsigned(w < .98f * plane - .001f - .0001f * mag.z) << 4);
		if (planes == 0)
			return false;
	}
	return count >= 3;
}

// Only the renderer writes the epoch and range. Bounds remain immutable.
struct StripLocation
{
	u64 lastUpdate = 0;
	u32 patch = 0, space = 0;
	std::vector<u16> remap;
	u64 epoch = 0;
	StripRange range;
	glm::vec3 center, radius;
	bool valid = true;

	void upload(StripArena& arena, const VertexList& vertices, u32 reserve = 0)
	{
		epoch = arena.epoch;
		range = arena.appendStrip(vertices);
		space = reserve;
		patch = arena.used + arena.upload.size();
		arena.upload.resize(arena.upload.size() + StripArena::slots * space);
		remap.clear();
		if (space && range.firstIndex != ~0u)
		{
			auto it = arena.indices.begin() + (range.firstIndex - arena.indicesUsed);
			remap.assign(it, it + vertices.size());
		}
	}

	explicit StripLocation(const VertexList& vertices)
	{
		glm::vec3 lo(INFINITY), hi(-INFINITY);
		for (const auto& v : vertices)
		{
			const glm::vec3 point(v.x, v.y, v.z);
			if (!glm::all(glm::lessThan(glm::abs(point), glm::vec3(1e12f))))
			{
				valid = false;
				return;
			}
			lo = glm::min(lo, point);
			hi = glm::max(hi, point);
		}
		center = (lo + hi) * .5f;
		radius = (hi - lo) * .5f;
	}
};
#endif

#ifdef __ANDROID__
// Renderer-owned bounds for an immutable, linear strip. Each box covers
// triangles [first, last) plus both shared endpoint vertices.
// Compact only profitable immutable packets. Keep the original strip order,
// including all fan connectors. No two vertices share an ID unless all
// attribute bytes agree. Limit lookup distance so a trimmed subrange cannot
// reference a vertex far outside its own span on an indexed draw.
static bool compactPacket(StripArena& arena, StripRange& range, const Vertex *src)
{
 const u32 n = range.count;
 if (n < 64 || n >= 0xffff || arena.indicesUsed + arena.indices.size() + n > arena.capacity)
  return false;
 const size_t base = arena.upload.size();
 const size_t start = arena.indices.size();
 u16 prev[512];
 std::fill_n(prev, 512, u16(0xffff));
 arena.indices.resize(start + n);
 u16 *map = arena.indices.data()+start;
 for (u32 i=0; i<n; ++i)
 {
  u32 position[3];
  memcpy(position, src+i, sizeof(position));
  const u32 key = (position[0]*73856093u ^ position[1]*19349663u ^ position[2]*83492791u) >> 23;
  u16& j = prev[key];
  if (j != 0xffff && i-j <= 64 && memcmp(src+j,src+i,sizeof(Vertex)) == 0)
   map[i] = map[j];
  else
  {
   j = u16(i);
   map[i] = u16(arena.upload.size()-base);
   arena.upload.push_back(src[i]);
  }
 }
 if ((arena.upload.size()-base)*5 > n*4)
 {
  arena.indices.resize(start);
  arena.upload.resize(base);
  return false;
 }
 range.firstIndex = u32(arena.indicesUsed+start);
 return true;
}

struct StripEnds
{
	static constexpr u32 step = 8;
	static constexpr u32 minVertices = step + 2;
	static_assert(step % 2 == 0);
	struct Box { glm::vec3 center, radius; };
	std::vector<Box> boxes;

	void build(const Vertex *src, u32 count)
	{
		if (count < minVertices || count > 65536 || !boxes.empty())
			return;
		boxes.reserve((count - 3) / step + 1);
		for (u32 start = 0; start < count - 2; start += step)
		{
			glm::vec3 lo(1e30f), hi(-1e30f);
			for (u32 i = start; i < std::min(start + step + 2, count); ++i)
			{
				const glm::vec3 v(src[i].x, src[i].y, src[i].z);
				if (!glm::all(glm::lessThan(glm::abs(v), glm::vec3(1e12f))))
				{
					boxes.clear();
					return;
				}
				lo = glm::min(lo, v);
				hi = glm::max(hi, v);
			}
			boxes.push_back({(lo + hi) * .5f, (hi - lo) * .5f});
		}
	}

	void trim(const rend_context& out, PolyParam& poly) const
	{
		auto& r = poly.resident;
		if (boxes.empty() || !poly.pcw.Gouraud || !poly.isNaomi2() || poly.localTriangles
				|| r.count < minVertices || (r.count - 3) / step + 1 != boxes.size()
				|| size_t(poly.mvMatrix) >= out.matrices.size() || size_t(poly.projMatrix) >= out.matrices.size())
			return;
		const auto& m = out.matrices[poly.mvMatrix].mat;
		if (m[3] || m[7] || m[11] || m[15] != 1)
			return;
		const auto& p = out.matrices[poly.projMatrix].mat;
		if (!supportedProjection(p))
			return;
		const TilePlanes planes(m, p, out.globClip, poly.clipPlane, true);
		auto outside = [&](u32 i) {
			return planes.outside(boxes[i].center, boxes[i].radius);
		};
		u32 lo = 0, hi = boxes.size();
		while (lo < hi && outside(lo))
			++lo;
		if (lo == hi)
		{
			r = {};
			return;
		}
		while (hi > lo + 1 && outside(hi - 1))
			--hi;
		// Keep one contiguous draw. Even starts preserve winding and the
		// cached source range stays intact for another view of this mesh.
		if (r.firstIndex == ~0u)
			r.first += lo * step;
		else
			r.firstIndex += lo * step;
		r.count = std::min(r.count, hi * step + 2) - lo * step;
	}
};
#endif

// The producer owns the lookup table. Raw data, seed and local bounds
// stay immutable while the renderer owns the arena epoch and range.
struct Packet
{
#ifdef __ANDROID__
	StripEnds ends;
#endif
	std::vector<u8> raw;
	bool protectedBytes = false;
	u32 format = 0;
	Vertex seed{};
	u64 epoch = 0;
	StripRange range;
	glm::vec3 center, radius;
	bool validBounds = true;
	bool outside(const glm::mat4& m, const glm::mat4& proj, const Rect& clip) const
	{
		const auto transform = proj * m;
		const auto centerClip = transform * glm::vec4(center, 1);
		const auto extents = glm::abs(transform[0]) * radius.x + glm::abs(transform[1]) * radius.y +
		                     glm::abs(transform[2]) * radius.z;
		const auto hi = centerClip + extents, lo = centerClip - extents;
		const auto edge = clip.origin + clip.size;
		return hi.w < 0 || hi.x < 0 || hi.y < 0 || lo.x > edge.x * hi.w || lo.y > edge.y * hi.w;
	}
};

// Stable owner sets. Only the producer accesses their contents. Retaining
// the set in the batch keeps every submitted raw pointer alive until reset.
struct PacketOwners
{
	std::vector<std::shared_ptr<Packet>> refs;
	size_t bytes = 0;
};
static std::shared_ptr<PacketOwners> owners;
static u64 ownerSerial;

struct PacketSlots
{
	struct Slot
	{
		const void *address = nullptr;
		std::shared_ptr<Packet> saved;
		u64 serial = 0;
		u32 cooldown = 0;
        u64 age = 0;
	};
	static constexpr size_t maxBytes = 4 * 1024 * 1024;
	static constexpr u32 indexBits = 13;
	static constexpr u32 indexSize = 1u << indexBits;
	static constexpr u32 capacity = indexSize / 2;

	// One-based indices keep empty buckets cheap and the slots contiguous.
	// The producer clears the table at half capacity before inserting again.
	u16 index[indexSize]{};
	Slot entries[capacity];
	u32 used = 0;

	void clear()
	{
		for (u32 i = 0; i < used; ++i)
			entries[i] = {};
		std::fill_n(index, indexSize, u16(0));
		used = 0;
		owners.reset();
	}

	u64 tick = 0;
    void reclaim(size_t& bytes) {
        const u32 initial = used;
        u32 live = 0;
        std::fill_n(index,indexSize,u16(0));
        bytes = 0;
        for (u32 i = 0; i < initial; ++i) {
            auto& e = entries[i];
            if (tick-e.age > 2048) { e={}; continue; }
            if (live != i) { entries[live]=std::move(e); e={}; }
            auto& cur = entries[live++];
            u32 h = (u32(uintptr_t(cur.address)>>3)*2654435761u) >> (32-indexBits);
            while (index[h]) h=(h+1)&(indexSize-1);
            index[h]=u16(live);
            if (cur.saved) bytes+=cur.saved->raw.size();
        }
        used=live;
        if (used>3800 || bytes>maxBytes) { clear(); bytes=0; }

    }

    Slot& get(const void *address)
	{
		u32 hash = (u32(uintptr_t(address) >> 3) * 2654435761u) >> (32 - indexBits);
		while (index[hash])
		{
			auto& slot = entries[index[hash] - 1];
			if (slot.address == address)
				return slot;
			hash = (hash + 1) & (indexSize - 1);
		}
		auto& slot = entries[used++];
		index[hash] = u16(used);
		slot.address = address;
		return slot;
	}
};
static PacketSlots packets;
static size_t packetBytes;
#ifdef __ANDROID__
// Evict only cold strips when the decoded vertex budget fills. In-flight
// jobs keep their own shared references to vertices and clip blocks.
static std::list<const void *> stripLru;
struct DecodedStrip
{
	std::list<const void *>::iterator position;
	std::shared_ptr<StripLocation> resident;
	u32 format, count;
	Vertex seed;
	std::shared_ptr<VertexList> vertices = std::make_shared<VertexList>();
	std::shared_ptr<std::vector<ClipBlock>> blocks;
};
static std::unordered_map<const void *, DecodedStrip> decoded;
static size_t decodedBytes;
#endif

static void clearPackets()
{
	releasePages();
#ifdef __ANDROID__
	decoded.clear();
	stripLru.clear();
	decodedBytes = 0;
	std::fill_n(boundsCache, std::size(boundsCache), LocalBounds{});
#endif
	packets.clear();
	packetBytes = 0;
}

struct JobTransform
{
	glm::mat4 matrix;
	glm::mat4 projection;
};

struct GeometryJob
{
#ifdef FLYCAST_MALI_G52
	u32 format;
#endif
	Packet *packet;
	u32 offset;
	u32 count;
	u32 index;
	bool translucent;
	bool prechecked; // already passed near and far checks without clipping
	u16 seedIndex;
	ListColors colors;
	u32 transform;
	float plane;
	float farDistance;
	void (*expand)(const GeometryJob&, const JobTransform&, const Vertex&, const u8 *, const rend_context&, VertexList&, PolyParam&);
};

#ifdef __ANDROID__
// A dropped frame can release its TA context before the worker finishes.
// Jobs own immutable input snapshots and write only to their own results.
struct ClipTask
{
	std::shared_ptr<StripLocation> location;
	std::vector<u32> refs;
	VertexList extra;
	std::shared_ptr<const VertexList> vertices;
	std::shared_ptr<const std::vector<ClipBlock>> blocks;
	glm::mat4 matrix;
	float plane;
	u32 index;
	bool translucent;
	glm::vec3 clippedMin, clippedMax;
	std::shared_ptr<VertexList> result = std::make_shared<VertexList>();
	u64 ticket;

	const Vertex& resolve(u32 ref) const
	{
		return ref >> 31 ? extra[~ref] : (*vertices)[ref];
	}

	// Renderer thread only, after the clip worker's completion ticket.
	bool bindStrip(StripArena& arena, PolyParam& poly) const
	{
		auto& saved = *location;
		const bool current = saved.epoch == arena.epoch;
		if (!arena.epoch || arena.slot >= StripArena::slots
				|| (current && saved.lastUpdate == arena.serial)
				|| arena.clipIndices.size() + refs.size() + 1 > StripArena::indicesPerSlot
				|| arena.intersections.size() + extra.size() > StripArena::verticesPerSlot)
			return false;

		// Allocate adjacent storage to keep the range of vertex IDs small on
		// Mali. Never reuse a previous epoch or overwrite an in-flight slot.
		if (!current || !saved.space || saved.space < extra.size())
		{
			const size_t room = std::max<size_t>(16, extra.size() + extra.size() / 2 + 4);
			const size_t required = vertices->size() + StripArena::slots * room;
			if (required >= 0xffff || arena.used + arena.upload.size() + required > arena.capacity)
				return false;
			saved.upload(arena, *vertices, room);
		}
		saved.lastUpdate = arena.serial;
		const u32 first = saved.range.first;
		const u32 cross = saved.patch + arena.slot * saved.space;
		if (!extra.empty())
		{
			arena.updates.push_back({cross, u32(extra.size())});
			arena.intersections.insert(arena.intersections.end(), extra.begin(), extra.end());
		}

		// Reserve a leading duplicate. The pass builder skips it unless this
		// strip would reverse winding in a primitive-restart draw.
		const u32 start = arena.clipIndices.size();
		arena.clipIndices.resize(start + refs.size() + 1);
		u16 *dst = arena.clipIndices.data() + start + 1;
		for (size_t k = 0; k < refs.size(); ++k)
		{
			const u32 r = refs[k];
			dst[k] = r >> 31 ? cross - first + ~r : (saved.remap.empty() ? r : saved.remap[r]);
		}
		dst[-1] = dst[0];
		poly.resident = {first, u32(refs.size()), arena.capacity + arena.slot * arena.indicesPerSlot + start};
		return true;
	}

	void run()
	{
		result->clear();
		if (location)
		{
			refs.clear();
			extra.clear();
			StripClipper<true> clipper(refs, matrix, plane, &extra);
			clipper.addCached(*vertices, *blocks);
			if (translucent)
			{
				// The original model bounds include clipped-away vertices.
				// Compute the sort bounds from the actual output instead.
				clippedMin = glm::vec3(1e38f);
				clippedMax = glm::vec3(-1e38f);
				for (u32 ref : refs)
				{
					const Vertex& v = resolve(ref);
					const glm::vec3 pos{v.x, v.y, v.z};
					clippedMin = glm::min(clippedMin, pos);
					clippedMax = glm::max(clippedMax, pos);
				}
			}
			return;
		}
		TriangleStripClipper clipper(*result, matrix, plane);
		clipper.addCached(*vertices, *blocks);
	}
};

struct WorkItem
{
	size_t first, count;
	Vertex seed;
	ListColors colors;
	glm::mat4 matrix;
	float plane;
	bool clip;
	u32 index;
	void (*expand)(WorkItem&, const u8 *, VertexList&);
};

struct DynamicGroup
{
	std::vector<WorkItem> items;
	std::vector<u8> bytes;
	std::shared_ptr<VertexList> result = std::make_shared<VertexList>();
	size_t input = 0;
	u64 ticket;

	void run()
	{
		result->clear();
		result->reserve(input + input / 4);
		for (auto& item : items)
			item.expand(item, bytes.data() + item.first, *result);
	}
};

// Separate FIFO workers let cached clipping overlap dynamic conversion.
// Publish only complete groups, and wait for the last ticket in each FIFO.
template<typename Job>
class GeometryWorker
{
	std::mutex mutex;
	std::condition_variable ready, finished;
	std::deque<std::shared_ptr<Job>> queue;
	u64 issued = 0, done = 0;
	bool stop = false;
	std::thread thread;

	void work()
	{
#ifdef FLYCAST_MALI_G52
		mali::Placement placement;
		if (shared_geometry::nativeMali())
			placement.apply(false);
#endif
		std::unique_lock<std::mutex> lock(mutex);
		for (;;)
		{
			ready.wait(lock, [&] { return stop || !queue.empty(); });
			if (stop)
				return;
			auto job = std::move(queue.front());
			queue.pop_front();
			lock.unlock();
			job->run();
			const u64 ticket = job->ticket;
			job.reset();
			lock.lock();
			done = ticket;
			finished.notify_all();
		}
	}

public:
	GeometryWorker() : thread(&GeometryWorker::work, this) {}
	~GeometryWorker()
	{
		{
			std::lock_guard<std::mutex> lock(mutex);
			stop = true;
		}
		ready.notify_one();
		thread.join();
	}

	void push(const std::shared_ptr<Job>& job)
	{
		std::unique_lock<std::mutex> lock(mutex);
		finished.wait(lock, [&] { return queue.size() < 64; });
		job->ticket = ++issued;
		queue.push_back(job);
		if (queue.size() == 1)
			ready.notify_one();
	}

	void wait(u64 ticket)
	{
		std::unique_lock<std::mutex> lock(mutex);
		finished.wait(lock, [&] { return done >= ticket; });
	}
};

template<typename Job>
static GeometryWorker<Job>& worker()
{
	static GeometryWorker<Job> instance;
	return instance;
}

template<typename Job>
static Job& acquireJob(std::vector<std::shared_ptr<Job>>& pool, size_t index)
{
	if (index == pool.size())
		pool.emplace_back();
	auto& job = pool[index];
	// The renderer can retain a range until the GPU upload is recorded.
	if (!job || job.use_count() != 1 || job->result.use_count() != 1)
		job = std::make_shared<Job>();
	return *job;
}
#endif

// If every delta from mesh to lamp satisfies
// dot(dir - threshold*unitCenter,delta) < 0 then the complete
// cone term is clamped to zero. Guard both transforms and the dot.
template<class Light>
static bool outsideCone(const glm::mat4& m,glm::vec3 lo,glm::vec3 hi,const Light& s)
{
 const float a=s.attnAngleA,b=s.attnAngleB;
 if(s.parallel || !(b<-.001f && b>=-2048.f && a>0 && a<-b))return false;
 const auto l=glm::make_vec3(s.position);
 const auto dir=glm::make_vec3(s.direction);
 const auto mid=(lo+hi)*.5f;
 const auto r=glm::max(mid-lo,hi-mid);
 const auto d=l-glm::vec3(m*glm::vec4(mid,1));
 const float norm2=glm::dot(d,d);
 if(!(norm2>.0001f && norm2<1e16f && glm::dot(dir,dir)<4.f))return false;
 const float cutoff=1+a/b;
 const auto plane=dir-(cutoff*glm::inversesqrt(norm2))*d;
 float scale=glm::dot(glm::abs(l)+glm::abs(glm::vec3(m[3])),glm::vec3(1));
 float reach=0;
 for(int i=0;i<3;++i){
  glm::vec3 axis=m[i];
  scale+=glm::dot(glm::abs(axis),glm::vec3(1))*(std::abs(mid[i])+r[i]);
  reach+=std::abs(glm::dot(plane,axis))*r[i];
 }
 return cutoff>.002f && scale<1e9f && glm::dot(plane,d)+reach<-.0005f*(scale+1);
}

static thread_local std::vector<u8> meshExclusions;
static thread_local const PolyParam *meshStart;
int meshMask(const rend_context& c, const PolyParam& pp) {
    if (meshStart != c.global_param_op.data() || meshExclusions.size()!=c.global_param_op.size()) return 0;
    return meshExclusions[&pp - meshStart];
}
void resetMasks() { meshStart=nullptr; }
struct ScreenTask;
struct GeometryBatch
{
	std::shared_ptr<ScreenTask> screen;
	std::vector<Vertex> dynamicSeeds;
	std::vector<std::shared_ptr<PacketOwners>> held;

	Packet *retain(PacketSlots::Slot& slot)
	{
		auto& saved = slot.saved;
		if (!owners || slot.serial != ownerSerial)
		{
			if (!owners || owners->bytes + saved->raw.size() > PacketSlots::maxBytes
					|| owners->refs.size() >= PacketSlots::capacity)
			{
				owners = std::make_shared<PacketOwners>();
				++ownerSerial;
			}
			owners->bytes += saved->raw.size();
			owners->refs.push_back(saved);
			slot.serial = ownerSerial;
		}
		if (held.empty() || held.back() != owners)
			held.push_back(owners);
		return saved.get();
	}

	const Vertex& seedFor(const GeometryJob& job) const
	{
		return job.packet ? job.packet->seed : dynamicSeeds[job.seedIndex];
	}

#ifdef __ANDROID__
	struct Resident
	{
		std::shared_ptr<StripLocation> location;
		std::shared_ptr<VertexList> vertices;
		u32 index;
		bool translucent;
	};
	// A sorting change after submission must materialize strip-only inputs.
	bool perStrip = false;
	std::vector<Resident> stable;
	std::vector<std::shared_ptr<DynamicGroup>> groups;
	std::vector<std::shared_ptr<ClipTask>> tasks;
	size_t submitted = 0, active = 0, used = 0, inputBytes = 0, strips = 0;

	bool reserveStrip(size_t size)
	{
		if (strips >= 2048 || inputBytes + size > 4 * 1024 * 1024)
			return false;
		++strips;
		inputBytes += size;
		return true;
	}

	void submit()
	{
		if (submitted < active)
			worker<DynamicGroup>().push(groups[submitted++]);
	}
#endif
	std::vector<u8> bytes;
	std::vector<GeometryJob> jobs;
	std::vector<JobTransform> transforms;
	u64 revision = 0;

	// Indices remain valid as the vector grows. Snapshot the current pair
	// even when no matrix command preceded the first job of this batch.
	u32 snapshotTransform()
	{
		if (revision != transformRevision || transforms.empty())
		{
			transforms.push_back({curMatrix, projectionMatrix});
			revision = transformRevision;
		}
		return u32(transforms.size() - 1);
	}

	void reset()
	{
#ifdef __ANDROID__
		// A context recycled without expansion may still have queued work.
		// Detach those pools instead of racing the previous frame's workers.
		if (used)
			tasks.clear();
		if (submitted)
			groups.clear();
		submitted = active = used = inputBytes = strips = 0;
		stable.clear();
#endif
		jobs.clear();
		dynamicSeeds.clear();
		held.clear();
		transforms.clear();
		bytes.clear();
	}
};

#ifdef __ANDROID__
// The producer has detached its completed screen. Until joinPrepared the
// preparation worker owns the tail of verts. Texture resolution touches only
// texture fields. The renderer owns packet residency and installs the final
// ranges in original polygon order, independently of physical vertex order.
// Each accepted strip retains its order, starting parity and vertex attributes.
// Never classify a corner on or behind the eye plane, or an unsupported transform.
struct WindowMask {
 const float *m,*p;
 float near;
 bool supported;
 WindowMask(const float* m,const float* p,float near):m(m),p(p),near(near),
 supported(p[11]==-1 && !p[15] && !p[3] && !p[7] && !p[1] && !p[4] && !p[12] && !p[13]) {}
 unsigned operator()(const Vertex& v)const{
  if(!supported)return 0;
  float err[3],q[3];
  for(int j=0;j<3;++j){
   float a=m[j]*v.x,b=m[j+4]*v.y,c=m[j+8]*v.z,d=m[j+12];
   q[j]=(a+b)+(c+d);err[j]=.0001f*(std::abs(a)+std::abs(b)+std::abs(c)+std::abs(d));
  }
  float w=-q[2];
  if(!(w>std::max(near,.01f)+err[2]))return 0;
  auto side=[&](unsigned j,float width){
   float s=p[5*j],b=p[8+j];
   float x=q[j]*s-w*b;
   float guard=.001f+2*w+2*std::abs(s)*err[j]+2*(std::abs(b)+width)*err[2];
   return unsigned(x<-guard)|(unsigned(x>width*w+guard)<<1);
  };
  return side(0,640)|(side(1,480)<<2);
 }
};
struct VisibleStrip {
 std::vector<Vertex> verts;
 std::vector<uint16_t> indices;

 void pack(const Vertex* src,unsigned n,const WindowMask& mask){
  uint16_t last[512],remap[3]={};
  std::fill_n(last,512,uint16_t(0xffff));
  verts.clear();indices.clear();
  auto emit=[&](unsigned i){
   auto& idx=remap[i%3];
   if(idx==0xffff){
    unsigned p[3];memcpy(p,src+i,12);
    auto& h=last[(p[0]*73856093u ^ p[1]*19349663u ^ p[2]*83492791u)>>23];
    if(h==0xffff || memcmp(&verts[h],src+i,sizeof(Vertex))){
     h=uint16_t(verts.size());verts.push_back(src[i]);
    }
    idx=h;
   }
   indices.push_back(idx);
  };
  unsigned prev=0,old=0,len=0;
  bool on=false;
  for(unsigned i=0;i<n;i++){

   remap[i%3]=0xffff;
   unsigned here=mask(src[i]),out=here&prev&old;
   old=prev;prev=here;
   if(++len<3)continue;
   if(out){on=false;continue;}
   if(!on){
    if(!indices.empty())indices.push_back(0xffff);
    if(!(len&1))emit(i-2);
    emit(i-2);emit(i-1);
    on=true;
   }
   emit(i);
  }
 }
};

static std::atomic<u32> lastScreenFp{~0u};
struct ScreenTask
{
    struct Range { u32 job, first, count, firstIndex = ~0u; };
#ifdef FLYCAST_MALI_G52
    mali::Stream stream;
#endif
    VisibleStrip compact;
    std::vector<u32> remapped;
    bool reduced = false;
    size_t base = 0;
    bool tiles = false;
    std::vector<Range> ranges;
    TA_context *ctx = nullptr;
    u64 ticket = 0;
    u32 fp = 0;
    static u32 controls()
    {
#if defined(__arm__)
        u32 v;
        asm volatile("vmrs %0, fpscr" : "=r"(v));
        return v & 0x07f70000u;
#elif defined(__aarch64__)
        u64 v;
        asm volatile("mrs %0, fpcr" : "=r"(v));
        return u32(v);
#elif defined(GEOMETRY_HOST_TEST)
        return emulatedFp;
#else
        return 0;
#endif
    }

    void run()
    {
        const auto& batch = *ctx->geometry;
        auto& out = ctx->rend;
        auto& vertices = out.verts;
#ifdef FLYCAST_MALI_G52
        stream.reset();
        const bool direct = shared_geometry::nativeMali();
#endif
        base = vertices.size();
        // This worker only prepares screen vertices. Adopt the last
        // observed render controls, then revalidate at consumption.
#if defined(__arm__)
        const u32 target = lastScreenFp.load(std::memory_order_relaxed);
        if (target != ~0u && target != controls()) {
            u32 current;
            asm volatile("vmrs %0, fpscr" : "=r"(current));
            current = (current & ~0x07f70000u) | target;
            asm volatile("vmsr fpscr,%0" :: "r"(current) : "memory");
        }
#endif
        tiles = checkTiles(out);
        fp = controls();
        ranges.clear();
        remapped.clear();
        // Final modifier volume pass draws the full-screen quad by absolute
        // index zero, even if a mesh has supplied its own indices earlier.
        remapped.insert(remapped.end(),{0,1,2,3});
        reduced = false;
        constexpr size_t limit = 8 * 1024 * 1024 / sizeof(Vertex);
        for (size_t i = 0; i < batch.jobs.size(); ++i)
        {
            const auto& job = batch.jobs[i];
            if (job.packet)
                continue;
            const auto& poly = (job.translucent ? out.global_param_tr : out.global_param_op)[job.index];
            if (!job.prechecked && !(poly.clipPlane > 0))
                continue;
            // The output tail is already the final draw data. Bound fan expansion per job.
            if (vertices.size() - base >= limit || job.count > (limit - (vertices.size() - base)) / 6)
                continue;
#ifdef FLYCAST_MALI_G52
            if (direct && (job.format == ICHList::VTX_TYPE_VU || job.format == ICHList::VTX_TYPE_VUR) && !job.translucent && tiles && poly.pcw.Gouraud && poly.pcw.Texture
                    && !poly.envMapping[0] && !job.colors.env && poly.clipPlane > 0
                    && job.count >= 16 && out.globClip.x == 640 && out.globClip.y == 480
                    && size_t(poly.mvMatrix)<out.matrices.size() && size_t(poly.projMatrix)<out.matrices.size()) {
                WindowMask mask(out.matrices[poly.mvMatrix].mat, out.matrices[poly.projMatrix].mat, poly.clipPlane);
                Range part{u32(i),0,0};
                const auto *data = batch.bytes.data()+job.offset;
                auto add = [&](const auto *src) {
                    return stream.append(src, job.count, batch.seedFor(job), mask, job.colors, part.first, part.count);
                };
                if (job.format == ICHList::VTX_TYPE_VU ? add(reinterpret_cast<const N2_VERTEX_VU *>(data))
                           : add(reinterpret_cast<const N2_VERTEX_VUR *>(data))) {
                    ranges.push_back(part);
                    continue;
                }
            }
#endif
            PolyParam result{};
            result.mvMatrix = poly.mvMatrix;
            result.projMatrix = poly.projMatrix;
            result.clipPlane = poly.clipPlane;
            result.count = 0;
            const u32 first = u32(vertices.size());
            job.expand(job, batch.transforms[job.transform], batch.seedFor(job),
                    batch.bytes.data() + job.offset, out, vertices, result);
            Range part{u32(i), first, result.count};
            const auto& op = out.global_param_op;
            // Leave mergeable neighbours, CPU-clipped geometry and other
            // targets on the ordinary expansion and index path.
            if (tiles && !job.translucent && poly.pcw.Gouraud && poly.isNaomi2()
                    && out.globClip.x == 640 && out.globClip.y == 480
                    && result.count >= 16 && result.count < 65535
                    && result.count + first == vertices.size()
                    && size_t(poly.mvMatrix) < out.matrices.size()
                    && size_t(poly.projMatrix) < out.matrices.size()
                    && (!job.index || !poly.equivalentIgnoreCullingDirection(op[job.index-1]))
                    && (job.index+1 == op.size() || !poly.equivalentIgnoreCullingDirection(op[job.index+1])))
            {
                const WindowMask mask(out.matrices[poly.mvMatrix].mat,
                        out.matrices[poly.projMatrix].mat, poly.clipPlane);
                compact.pack(vertices.data()+first, result.count, mask);
                if (compact.verts.size()*5 <= result.count*4
                        && remapped.size()+compact.indices.size() <= 131072)
                {
                    reduced = true;
                    vertices.resize(first);
                    vertices.insert(vertices.end(),compact.verts.begin(),compact.verts.end());
                    if (!compact.indices.empty())
                        part.firstIndex = u32(remapped.size());
                    part.count = u32(compact.indices.size());
                    for (u16 index : compact.indices)
                        remapped.push_back(index == 0xffff ? ~0u : first + index);
                }
            }
            ranges.push_back(part);
        }
    }

    bool consume(size_t index, size_t& cursor, VertexList&, PolyParam& poly) const
    {
        if (cursor >= ranges.size() || ranges[cursor].job != index)
            return false;
        const auto& r = ranges[cursor++];
        if (r.count != 0)
        {
#ifdef FLYCAST_MALI_G52
            if (r.first & mali::Stream::flag) {
                poly.resident = {r.first, r.count, ~0u};
                return true;
            }
#endif
            poly.first = r.firstIndex == ~0u ? r.first : r.firstIndex;
            // firstIndex is otherwise unused on a nonresident draw.
            poly.resident.firstIndex = r.firstIndex;
            poly.count = r.count;
        }
        return true;
    }
};

static ScreenTask *joinPrepared(TA_context *ctx)
{
    if (!ctx->geometry || !ctx->geometry->screen || !ctx->geometry->screen->ticket)
        return nullptr;
    auto& job = *ctx->geometry->screen;
    lastScreenFp.store(ScreenTask::controls(),std::memory_order_relaxed);
    worker<ScreenTask>().wait(job.ticket);
    job.ticket = 0;
    job.ctx = nullptr;
    if (job.fp == ScreenTask::controls() && job.tiles == checkTiles(ctx->rend))
        return &job;
    ctx->rend.verts.resize(job.base);
    return nullptr;
}

void drainPrepared(TA_context *ctx)
{
    joinPrepared(ctx);
}

// Preserve every strip connector and fan in the original order. Share only
// byte-identical vertices within a single immutable draw. The caller checks
// space for the uncompressed strip, so a linear fallback always fits.
StripRange StripArena::appendStrip(const VertexList& vertices)
{
	const size_t base = upload.size();
	StripRange range{u32(used + base), u32(vertices.size())};
	if (vertices.size() >= 0xffff || indicesUsed + indices.size() + vertices.size() > capacity)
	{
		upload.insert(upload.end(), vertices.begin(), vertices.end());
		return range;
	}

	// Hash positions for locality, then compare all attributes. A collision
	// simply emits another vertex. Never use the primitive restart index.
	u16 table[4096];
	const unsigned mask = vertices.size() < 256 ? 255 : vertices.size() < 1024 ? 1023 : 4095;
	std::fill_n(table, mask + 1, u16(0xffff));
	const size_t start = indices.size();
	indices.resize(start + vertices.size());
	for (size_t i = 0; i < vertices.size(); ++i)
	{
		const Vertex& vertex = vertices[i];
		u32 xyz[3];
		memcpy(xyz, &vertex.x, sizeof(xyz));
		const u32 hash = xyz[0] * 73856093u ^ xyz[1] * 19349663u ^ xyz[2] * 83492791u;
		u16& match = table[(hash >> 20) & mask];
		if (match == 0xffff || memcmp(&upload[base + match], &vertex, sizeof(Vertex)) != 0)
		{
			match = u16(upload.size() - base);
			upload.push_back(vertex);
		}
		indices[start + i] = match;
	}
	if (upload.size() - base == vertices.size())
		indices.resize(start);
	else
		range.firstIndex = u32(indicesUsed + start);
	return range;
}

bool recordedPerStrip(const TA_context& ctx)
{
	return ctx.geometry->perStrip;
}

void submitDynamic(TA_context *ctx)
{
	if (shared_geometry::ordered() && ctx->deferred
			&& !ctx->rend.isRTT && !ctx->nextContext && ctx->geometry
			&& ctx->geometry->perStrip && !ctx->geometry->jobs.empty()
			&& ctx->geometry->stable.empty() && !ctx->geometry->active && !ctx->geometry->used
			&& !ctx->geometry->bytes.empty() && ctx->rend.cachedRanges.empty())
	{
		auto& job = ctx->geometry->screen;
		if (!job)
			job = std::make_shared<ScreenTask>();
		job->ctx = ctx;
		worker<ScreenTask>().push(job);
	}
	if (ctx->deferred)
		ctx->geometry->submit();
}
#endif

void expandGeometry(TA_context& ctx, StripArena& arena)
{
	auto& batch = *ctx.geometry;
#ifdef __ANDROID__
	meshStart = ctx.rend.global_param_op.data();
    meshExclusions.assign(ctx.rend.global_param_op.size(),0);
    auto *prepared = joinPrepared(&ctx);
	if (prepared && prepared->reduced)
	{
		auto& out = ctx.rend;
		if (prepared->base < 4 || !arena.epoch || !out.idx.empty() || !checkTiles(out)
				|| out.globClip.x != 640 || out.globClip.y != 480 || out.render_passes.size() != 1
				|| !shared_geometry::ordered())
		{
			out.verts.resize(prepared->base);
			prepared = nullptr;
		}
		else
		{
			out.idx.assign(prepared->remapped.begin(),prepared->remapped.end());
		}
	}
#ifdef FLYCAST_MALI_G52
	mali::preparedStream = prepared ? &prepared->stream : nullptr;
#endif
	size_t cursor = 0;
	batch.submit();
	auto& out = ctx.rend;
	++arena.serial;
	const bool cull = arena.epoch && checkTiles(out);
	for (const auto& strip : batch.stable)
	{
		auto& poly = (strip.translucent ? out.global_param_tr : out.global_param_op)[strip.index];
		auto& saved = *strip.location;
		if (cull && saved.valid && size_t(poly.mvMatrix) < out.matrices.size()
				&& size_t(poly.projMatrix) < out.matrices.size()
				&& outsideTiles(out, poly, saved.center, saved.radius))
			continue;
		const auto& vertices = *strip.vertices;
		if (!arena.epoch || saved.epoch != arena.epoch)
		{
			if (!arena.epoch || arena.used + arena.upload.size() + vertices.size() > arena.capacity)
			{
				poly.first = out.verts.size();
				poly.count = vertices.size();
				out.verts.insert(out.verts.end(), vertices.begin(), vertices.end());
				continue;
			}
			saved.upload(arena, vertices);
		}
		poly.resident = saved.range;
	}
	if (batch.used)
		worker<ClipTask>().wait(batch.tasks[batch.used - 1]->ticket);
	for (size_t i = 0; i < batch.used; ++i)
	{
		const auto& task = *batch.tasks[i];
		auto& poly = (task.translucent ? out.global_param_tr : out.global_param_op)[task.index];
		if (task.location)
		{
			if (task.refs.empty())
				continue;
			if (!task.translucent)
			{
				if (task.bindStrip(arena, poly))
					continue;
			}
			else if (arena.epoch && shared_geometry::perStrip() && !out.isRTT && out.render_passes.size() == 1
					&& task.refs.size() >= 3 && !localSortCandidate(poly, task.refs.size())
					&& size_t(poly.mvMatrix) < out.matrices.size())
			{
				const float depth = poly.zvZ > 0 ? poly.zvZ : naomi2StripDepth(task.clippedMin,
						task.clippedMax, glm::make_mat4(out.matrices[poly.mvMatrix].mat));
				if (std::isfinite(depth) && task.bindStrip(arena, poly))
				{
					poly.zvZ = depth;
					continue;
				}
			}
			// Reuse the worker's result on arena overflow or renderer change.
			for (u32 r : task.refs)
				task.result->push_back(task.resolve(r));
		}
		poly.first = out.verts.size();
		poly.count = task.result->size();
		if (!poly.count)
			continue;
		if (!task.translucent && poly.pcw.Gouraud)
			out.appendCachedRange(task.result);
		else
			out.verts.insert(out.verts.end(), task.result->begin(), task.result->end());
	}
	if (batch.submitted)
		worker<DynamicGroup>().wait(batch.groups[batch.submitted - 1]->ticket);
	for (size_t i = 0; i < batch.submitted; ++i)
	{
		const auto& group = *batch.groups[i];
		for (const auto& item : group.items)
		{
			auto& poly = out.global_param_op[item.index];
			poly.first = out.verts.size() + item.first;
			poly.count = item.count;
		}
		if (!group.result->empty())
			out.appendCachedRange(group.result);
	}
	batch.submitted = batch.active = batch.used = 0;
#endif
	for (const GeometryJob& job : batch.jobs)
	{
		const auto& transform = batch.transforms[job.transform];
		auto& poly = (job.translucent ? ctx.rend.global_param_tr : ctx.rend.global_param_op)[job.index];
#ifdef __ANDROID__
		if (prepared && prepared->consume(&job - batch.jobs.data(), cursor, ctx.rend.verts, poly))
			continue;
#endif
		// Target type is known only at submission. For guest-visible writes
		// run the CPU clipper on this job's original, immutable vertices.
		if (ctx.rend.isRTT && config::RenderToTextureBuffer)
		{
			poly.clipPlane = 0;
			const u8 *data = job.packet ? job.packet->raw.data() : batch.bytes.data() + job.offset;
			job.expand(job, transform, batch.seedFor(job), data, ctx.rend, ctx.rend.verts, poly);
			continue;
		}
		if (!job.packet)
		{
			job.expand(job, transform, batch.seedFor(job), batch.bytes.data() + job.offset, ctx.rend, ctx.rend.verts, poly);
			continue;
		}
		Packet& p = *job.packet;
#ifdef __ANDROID__
		if (job.prechecked)
		{
			// Unclipped packets still use the standard projection and tile bounds.
			if (!job.translucent && cull && p.validBounds && size_t(poly.mvMatrix) < out.matrices.size() && size_t(poly.projMatrix) < out.matrices.size()
					&& outsideTiles(out, poly, p.center, p.radius))
				continue;
		}
		else
#endif
		if (!ctx.rend.isRTT && !config::Widescreen && !config::SuperWidescreen &&
		    p.outside(transform.matrix, transform.projection, ctx.rend.fbClip))
			continue;
		auto record = [&]
		{
			poly.resident = p.range;
#ifdef __ANDROID__
			if (cull && !job.translucent && p.validBounds && p.range.count >= StripEnds::minVertices)
			{
				p.ends.trim(out, poly);
				// A fully rejected strip never consumes its light mask.
				if (poly.resident.count && p.range.count >= 16
						&& size_t(poly.lightModel) < out.lightModels.size()
						&& size_t(poly.mvMatrix) < out.matrices.size())
				{
					const auto& model = out.lightModels[poly.lightModel];
					if (model.lightCount == 6)
					{
						const auto matrix = glm::make_mat4(out.matrices[poly.mvMatrix].mat);
						const auto r = p.radius + .00001f * (glm::abs(p.center) + p.radius + glm::vec3(1));
						unsigned mask = 0;
						for (unsigned i : {1u, 3u, 4u, 5u})
							if (outsideCone(matrix, p.center - r, p.center + r, model.lights[i]))
								mask |= 1u << i;
						meshExclusions[job.index] = u8(mask);
					}
				}
			}
#endif
			if (job.translucent && !job.prechecked)
			{
				// Fast geometry keeps the far edge without rescanning the strip.
				const auto& m = transform.matrix;
				const float depth = (m * glm::vec4(p.center, 1)).z -
				                    glm::dot(p.radius, glm::abs(glm::vec3(m[0].z, m[1].z, m[2].z)));
				poly.zvZ = -1.f / depth;
			}
		};
		if (arena.epoch && p.epoch == arena.epoch)
		{
			record();
			continue;
		}

		auto& verts = ctx.rend.verts;
		job.expand(job, transform, batch.seedFor(job), p.raw.data(), ctx.rend, ctx.rend.verts, poly);
		if (arena.epoch && arena.used + arena.upload.size() + poly.count <= arena.capacity)
		{
			p.epoch = arena.epoch;
			p.range = {u32(arena.used + arena.upload.size()), poly.count};
#ifdef __ANDROID__
			if (!job.translucent && p.validBounds && poly.count >= StripEnds::minVertices)
				p.ends.build(verts.data() + poly.first, poly.count);
#endif
#ifdef __ANDROID__
			if (job.translucent || !shared_geometry::ordered()
					|| !cull || !poly.pcw.Gouraud
					|| !compactPacket(arena, p.range, verts.data() + poly.first))
#endif
				arena.upload.insert(arena.upload.end(), verts.begin() + poly.first, verts.end());
			verts.resize(poly.first);
			poly.count = poly.first = 0;
			record();
		}
	}
	ctx.deferred = false;
}

template <typename T>
static void expandVertices(const T *vtx, u32 count, bool needClipping, const glm::mat4& matrix,
		float plane, Vertex taVtx, const ListColors& colors, VertexList& verts, PolyParam& poly)
{
	const size_t first = verts.size();
	poly.first = first;
	bool stripStart = true;
	if (!needClipping)
	{
		// All input vertices survive. Refer to the strip center by index
		// across reallocations and copy the previous vertex only on joins.
		size_t center = first;
		for (u32 i = 0; i < count; i++, vtx++)
		{
			convertVertex(*vtx, taVtx, colors);
			if (stripStart)
			{
				if (i != 0)
				{
					verts.push_back(verts.back());
					verts.push_back(taVtx);
					if ((verts.size() - first) & 1)
						verts.push_back(taVtx);
				}
				center = verts.size();
			}
			else if (vtx->header.isFan())
			{
				const Vertex last = verts.back();
				verts.push_back(last);
				verts.push_back(verts[center]);
				if ((verts.size() - first) & 1)
					verts.push_back(verts[center]);
				verts.push_back(verts[center]);
				verts.push_back(last);
			}
			verts.push_back(taVtx);
			stripStart = vtx->header.endOfStrip;
		}
	}
	else
	{
		// Clipping can drop or interpolate vertices, so keep the original
		// fan endpoints and track parity before clipping.
		Vertex fanCenterVtx{};
		int outStripIndex = 0;
		TriangleStripClipper clipper(verts, matrix, plane);

		for (u32 i = 0; i < count; i++)
		{
			convertVertex(*vtx, taVtx, colors);

			if (stripStart)
			{
				// Center vertex if triangle fan
				// Some strips start without the first-or-second flag.
				fanCenterVtx = taVtx;
				if (outStripIndex > 0)
				{
					// use degenerate triangles to link strips
					clipper.add(clipper.last());
					clipper.add(taVtx);
					outStripIndex += 2;
					if (outStripIndex & 1)
					{
						clipper.add(taVtx);
						outStripIndex++;
					}
				}
				stripStart = false;
			}
			else if (vtx->header.isFan())
			{
				// use degenerate triangles to link strips
				const Vertex fanLastVtx = clipper.last();
				clipper.add(fanLastVtx);
				clipper.add(fanCenterVtx);
				outStripIndex += 2;
				if (outStripIndex & 1)
				{
					clipper.add(fanCenterVtx);
					outStripIndex++;
				}
				// Triangle fan
				clipper.add(fanCenterVtx);
				clipper.add(fanLastVtx);
				outStripIndex += 2;
			}
			clipper.add(taVtx);
			outStripIndex++;
			if (vtx->header.endOfStrip)
				stripStart = true;

			vtx++;
		}
	}
	poly.count = verts.size() - first;
}

// Single guest producer. Its current TA context may detach while the
// command parser finishes, but the parser and renderer never own it together.
TA_context *captured;
static bool sealed;
static PolyParam background;
static Vertex corners[4];
static std::atomic<TA_context *> pending{};
static std::mutex pendingMutex;
static std::condition_variable released;

bool sealedForSubmit(TA_context *ctx)
{
	return sealed && captured == ctx;
}
void awaitGeometry(TA_context *ctx)
{
	if (pending.load(std::memory_order_acquire) != ctx)
		return;
	std::unique_lock<std::mutex> lock(pendingMutex);
	released.wait(lock, [ctx] { return pending.load(std::memory_order_acquire) != ctx; });
}
static void publishScreen(TA_context *ctx)
{
	ctx->rend.global_param_op[0] = background;
	std::copy_n(corners, 4, ctx->rend.verts.begin());
	submitDynamic(ctx);
	{
		std::lock_guard<std::mutex> lock(pendingMutex);
		pending.store(nullptr, std::memory_order_release);
	}
	released.notify_all();
}

template <typename T>
static void sendVertices(const ICHList *list, const T *vtx, bool needClipping,
		const PolyParam& pp, bool deferred, bool deferOpaque, float stripDepth)
{
	PolyParam& poly = ta_add_poly(pp);
	if (stripDepth > 0 && ta_get_list_type() == ListType_Translucent
			&& (size_t)pp.mvMatrix < (captured ? captured : ta_ctx)->rend.matrices.size()
			&& !memcmp((captured ? captured : ta_ctx)->rend.matrices[pp.mvMatrix].mat, glm::value_ptr(curMatrix), sizeof(curMatrix)))
		poly.zvZ = stripDepth;
	Vertex seed{};
	const ListColors colors;
	colors.init(seed);
	SetEnvMapUV(seed);
	auto& output = (captured ? captured : ta_ctx)->rend;
#ifdef __ANDROID__
	const bool translucentList = ta_get_list_type() == ListType_Translucent;
	// Triangle sorting still needs CPU vertices for translucent polygons.
	const bool parallel = !(shared_geometry::fastGeometry() && shared_geometry::perStrip())
			&& config::RenderResolution == 480 && threadedGeometry() && !config::RenderToTextureBuffer
			&& ((translucentList && shared_geometry::perStrip()) || ta_get_list_type() == ListType_Opaque);
#endif
	auto batchForStrip = [&]() -> GeometryBatch& {
		if (!(captured ? captured : ta_ctx)->geometry)
			(captured ? captured : ta_ctx)->geometry = std::make_shared<GeometryBatch>();
		auto& batch = *(captured ? captured : ta_ctx)->geometry;
		if (!(captured ? captured : ta_ctx)->deferred)
		{
			batch.reset();
#ifdef __ANDROID__
			batch.perStrip = shared_geometry::perStrip();
#endif
			(captured ? captured : ta_ctx)->deferred = true;
		}
		return batch;
	};
	// For native ordered draws, a translucent strip with an already computed
	// depth can also be cached. Keep the original depth and CPU clip test.
	// Native Mali can also reuse opaque packets without VRAM writeback.
	// Share the deferred packet cache after the producer has verified that
	// no CPU clipping is needed. Keep the original opaque shader and leave
	// translucent geometry available to either sorting algorithm.
	const bool prechecked = !pp.pcw.Volume && !needClipping && pp.isNaomi2() && pp.pcw.Gouraud
			&& ((deferOpaque && ta_get_list_type() == ListType_Opaque)
				|| (shared_geometry::nativeMali() && !deferred && translucentList && shared_geometry::fastGeometry() && shared_geometry::ordered()
					&& poly.zvZ > 0 && list->vtxCount >= 16));
	if (deferred || prechecked)
	{
		auto& batch = batchForStrip();
		// Limit the extra storage held by each reusable TA context.
		constexpr size_t maxBytes = 2 * 1024 * 1024;
		if (batch.jobs.size() >= 2048 || list->vtxCount > (maxBytes - batch.bytes.size()) / sizeof(T))
		{
			if (isBetweenNearAndFar(vtx, list->vtxCount, needClipping, curMatrix, nearPlane, farPlane, projectionMatrix))
				expandVertices(vtx, list->vtxCount, needClipping, curMatrix, nearPlane, seed, colors, output.verts, poly);
			return;
		}
		const bool translucent = ta_get_list_type() == ListType_Translucent;
		const auto& polys = translucent ? output.global_param_tr : output.global_param_op;
		const u32 index = static_cast<u32>(polys.size() - 1);
		Packet *packet = nullptr;
		const auto *data = reinterpret_cast<const u8 *>(vtx);
		const size_t size = sizeof(T) * list->vtxCount;
		if (deferred && pp.isNaomi2() && nearPlane > 0 && std::isfinite(nearPlane))
			poly.clipPlane = nearPlane;
		if ((prechecked || poly.clipPlane > 0) && list->vtxCount >= 16 && pp.pcw.Gouraud)
		{
			const u32 format = colors.format(list->flags);
			if (packetBytes > PacketSlots::maxBytes || packets.used >= PacketSlots::capacity)
				packets.reclaim(packetBytes);
			auto& slot = packets.get(vtx);
            slot.age=++packets.tick;
			auto& saved = slot.saved;
			if (slot.cooldown)
				--slot.cooldown;
			else if (saved && saved->format == format && saved->raw.size() == size &&
			         !memcmp(&seed, &saved->seed, sizeof(seed)) &&
			         ((saved->protectedBytes && frozen(data, size, false)) ||
			          !memcmp(data, saved->raw.data(), size)))
			{
				if (!saved->protectedBytes && frozen(data, size, true))
					saved->protectedBytes = true;
				packet = batch.retain(slot);
			}
			else if (saved)
			{
				packetBytes -= saved->raw.size();
				// The batch still owns any packet in flight. Avoid allocating
				// a replacement until this dynamic address has cooled down.
				slot.serial = 0;
				saved.reset();
				slot.cooldown = 120;
			}
			else
			{
				slot.serial = 0;
				saved = std::make_shared<Packet>();
				saved->raw.assign(data, data + size);
				saved->format = format;
				saved->seed = seed;
				glm::vec3 lo(1e30f), hi(-1e30f);
				for (u32 i = 0; i < list->vtxCount; ++i)
				{
					glm::vec3 v(vtx[i].x, vtx[i].y, vtx[i].z);
					if (!glm::all(glm::lessThan(glm::abs(v), glm::vec3(1e12f))))
						saved->validBounds = false;
					lo = glm::min(lo, v);
					hi = glm::max(hi, v);
				}
				saved->center = (lo + hi) * .5f;
				saved->radius = (hi - lo) * .5f;
				packetBytes += size;
			}
		}
		batch.jobs.push_back(
		    {
#ifdef FLYCAST_MALI_G52
		     list->flags,
#endif
		     packet, u32(batch.bytes.size()), list->vtxCount, index, translucent, prechecked,
		     u16(batch.dynamicSeeds.size()), colors, batch.snapshotTransform(), nearPlane, farPlane,
		     [](const GeometryJob& job, const JobTransform& transform, const Vertex& initial, const u8 *data, const rend_context& out, VertexList& destination, PolyParam& target)
		     {
			     const T *src = reinterpret_cast<const T *>(data);
			     bool clip = false;
#ifdef __ANDROID__
			     // Only uncached strips can be dropped before expansion.
			     // A cached packet may still need its first arena upload.
			     if (!job.translucent && !job.packet && (job.prechecked || target.clipPlane > 0) && job.count <= 32
			             && checkTiles(out) && outsideStrip(out, target, src, job.count))
				     return;
#endif
			     if (!job.prechecked && target.clipPlane <= 0
			             && !isBetweenNearAndFar(src, job.count, clip, transform.matrix, job.plane,
			                                     job.farDistance, transform.projection))
				     return;
			     expandVertices(src, job.count, clip, transform.matrix, job.plane, initial, job.colors, destination,
			                    target);
		     }});
		if (!packet)
		{
			batch.dynamicSeeds.push_back(seed);
			batch.bytes.insert(batch.bytes.end(), data, data + size);
		}
		return;
	}
#ifdef __ANDROID__
	// Cache the expanded model-space strip. Visibility and clipping still
	// use this submission's matrix and near plane.
	if (list->vtxCount >= 64 && !settings.network.online && !config::GGPOEnable
			&& frozen(reinterpret_cast<const u8 *>(vtx), sizeof(T) * list->vtxCount, false))
	{
		const u32 format = colors.format(list->flags);
		while (decodedBytes > 6 * 1024 * 1024 || decoded.size() >= 2048)
		{
			auto oldest = decoded.find(stripLru.back());
			const auto& strip = oldest->second;
			decodedBytes -= strip.vertices->capacity() * sizeof(Vertex);
			if (strip.blocks)
				decodedBytes -= strip.blocks->capacity() * sizeof(ClipBlock);
			decoded.erase(oldest);
			stripLru.pop_back();
		}
		auto [it, fresh] = decoded.try_emplace(vtx);
		auto& entry = it->second;
		if (fresh)
		{
			stripLru.push_front(vtx);
			entry.position = stripLru.begin();
			entry.format = format;
			entry.count = list->vtxCount;
			entry.seed = seed;
			PolyParam temp{};
			expandVertices(vtx, list->vtxCount, false, curMatrix, nearPlane, seed, colors, *entry.vertices, temp);
			decodedBytes += entry.vertices->capacity() * sizeof(Vertex);
		}
		else
			stripLru.splice(stripLru.begin(), stripLru, entry.position);
		if (entry.count == list->vtxCount && entry.format == format && !memcmp(&entry.seed, &seed, sizeof(seed)))
		{
			poly.first = output.verts.size();
			if (needClipping)
			{
				TriangleStripClipper clipper(output.verts, curMatrix, nearPlane);
				if (!entry.blocks && entry.vertices->size() >= ClipBlock::size)
				{
					entry.blocks = std::make_shared<std::vector<ClipBlock>>();
					buildBlocks(*entry.vertices, *entry.blocks);
					decodedBytes += entry.blocks->capacity() * sizeof(ClipBlock);
				}
				if (parallel && entry.blocks && batchForStrip().reserveStrip(entry.vertices->size() * sizeof(Vertex)))
				{
					auto& batch = *(captured ? captured : ta_ctx)->geometry;
					auto& task = acquireJob(batch.tasks, batch.used);
					task.location.reset();
					if (pp.isNaomi2() && pp.pcw.Gouraud && (!translucentList || !output.isRTT))
					{
						if (!entry.resident)
							entry.resident = std::make_shared<StripLocation>(*entry.vertices);
						task.location = entry.resident;
					}
					task.vertices = entry.vertices;
					task.blocks = entry.blocks;
					task.matrix = curMatrix;
					task.plane = nearPlane;
					task.index = (translucentList ? output.global_param_tr : output.global_param_op).size() - 1;
					task.translucent = translucentList;
					worker<ClipTask>().push(batch.tasks[batch.used++]);
					return;
				}
				if (entry.blocks)
					clipper.addCached(*entry.vertices, *entry.blocks);
				else
					for (const auto& vertex : *entry.vertices)
						clipper.add(vertex);
			}
			else if ((ta_get_list_type() == ListType_Opaque || (parallel && translucentList && poly.zvZ > 0))
					&& pp.pcw.Gouraud && pp.isNaomi2() && shared_geometry::supportsStrips()
					&& config::RenderResolution == 480 && !config::RenderToTextureBuffer && !config::EmulateFramebuffer)
			{
				// Only strips with a known sort depth may bypass translucent vertex reads.
				if (parallel && batchForStrip().reserveStrip(entry.vertices->size() * sizeof(Vertex)))
				{
					if (!entry.resident)
						entry.resident = std::make_shared<StripLocation>(*entry.vertices);
					const auto& polys = translucentList ? output.global_param_tr : output.global_param_op;
					(captured ? captured : ta_ctx)->geometry->stable.push_back({entry.resident, entry.vertices, u32(polys.size() - 1), translucentList});
					return;
				}
				if (translucentList)
				{
					output.verts.insert(output.verts.end(), entry.vertices->begin(), entry.vertices->end());
					poly.count = entry.vertices->size();
					return;
				}
				output.appendCachedRange(entry.vertices);
			}
			else
				output.verts.insert(output.verts.end(), entry.vertices->begin(), entry.vertices->end());
			poly.count = output.verts.size() - poly.first;
			return;
		}
	}
	if (parallel && !translucentList && pp.pcw.Gouraud && pp.isNaomi2()
			&& list->vtxCount >= 3 && list->vtxCount <= 8192
			&& batchForStrip().reserveStrip(list->vtxCount * sizeof(T)))
	{
		auto& batch = *(captured ? captured : ta_ctx)->geometry;
		if (batch.submitted == batch.active)
		{
			auto& group = acquireJob(batch.groups, batch.active++);
			group.bytes.clear();
			group.items.clear();
			group.input = 0;
		}
		auto& group = *batch.groups[batch.active - 1];
		group.items.push_back({group.bytes.size(), list->vtxCount, seed, colors, curMatrix, nearPlane,
				needClipping, u32(output.global_param_op.size() - 1),
				[](WorkItem& item, const u8 *data, VertexList& out) {
					PolyParam temp{};
					expandVertices(reinterpret_cast<const T *>(data), item.count, item.clip, item.matrix,
							item.plane, item.seed, item.colors, out, temp);
					item.first = temp.first;
					item.count = temp.count;
				}});
		const auto *data = reinterpret_cast<const u8 *>(vtx);
		group.bytes.insert(group.bytes.end(), data, data + list->vtxCount * sizeof(T));
		group.input += list->vtxCount;
		if (group.input >= 512)
			batch.submit();
		return;
	}
#endif
	expandVertices(vtx, list->vtxCount, needClipping, curMatrix, nearPlane, seed, colors, output.verts, poly);
}

class ModifierVolumeClipper
{
public:
	ModifierVolumeClipper(bool enabled) : enabled(enabled) {}

	void add(ModTriangle& tri)
	{
		if (enabled)
		{
			glm::vec3 dist{
				tri.x0 * curMatrix[0][2] + tri.y0 * curMatrix[1][2] + tri.z0 * curMatrix[2][2] + curMatrix[3][2],
				tri.x1 * curMatrix[0][2] + tri.y1 * curMatrix[1][2] + tri.z1 * curMatrix[2][2] + curMatrix[3][2],
				tri.x2 * curMatrix[0][2] + tri.y2 * curMatrix[1][2] + tri.z2 * curMatrix[2][2] + curMatrix[3][2]
			};
			dist = -dist - nearPlane;
			ModTriangle newTri[2];
			int n = sutherlandHodgmanClip(dist, tri, newTri);
			switch (n)
			{
			case 0:
				// fully clipped
				break;
			case 3:
				ta_add_triangle(tri);
				break;
			case 5:
				ta_add_triangle(tri);
				ta_add_triangle(newTri[0]);
				ta_add_triangle(newTri[1]);
				break;
			}
		}
		else
		{
			ta_add_triangle(tri);
		}
	}

private:
	//
	// Efficient Triangle and Quadrilateral Clipping within Shaders. M. McGuire
	// Journal of Graphics GPU and Game Tools - November 2011
	//
	glm::vec3 intersect(const glm::vec3& A, float Adist , const glm::vec3& B, float Bdist)
	{
		return (A * std::abs(Bdist) + B * std::abs(Adist)) / (std::abs(Adist) + std::abs(Bdist));
	}

	// Clip the triangle 'trig' with respect to the provided distances to the clipping plane.
	int sutherlandHodgmanClip(glm::vec3& dist, ModTriangle& trig, ModTriangle *newTrig)
	{
		constexpr float clipEpsilon = 0.f; //0.00001;
		constexpr float clipEpsilon2 = 0.f; //0.01;

		if (!glm::any(glm::greaterThanEqual(dist , glm::vec3(clipEpsilon2)))) {
			// all clipped: leave it alone as it will be projected onto the near plane in the shader
			return 3;
		}
		if (glm::all(glm::greaterThanEqual(dist , glm::vec3(-clipEpsilon))))
			// none clipped
			return 3;

		// There are either 1 or 2 vertices above the clipping plane. Tesselate into 3 triangles along the plane.
		glm::bvec3 above = glm::greaterThanEqual(dist, glm::vec3(0.f));
		glm::vec3 v0(trig.x0, trig.y0, trig.z0);
		glm::vec3 v1(trig.x1, trig.y1, trig.z1);
		glm::vec3 v2(trig.x2, trig.y2, trig.z2);
		glm::vec3 v3, v4;
		// Find the lonely vertex on one side of the plane
		if (above[0] == above[2])
		{
			// this is vertex 1 so cycle CCW
			v3 = v0;
			v0 = v1;
			v1 = v2;
			v2 = v3;
			dist = glm::vec3(dist.y, dist.z, dist.x);
		}
		else if (above[0] == above[1])
		{
			// this is vertex 2 so cycle CW
			v3 = v2;
			v2 = v1;
			v1 = v0;
			v0 = v3;
			dist = glm::vec3(dist.z, dist.x, dist.y);
		}
		v3 = intersect(v0, dist[0], v1, dist[1]);
		v4 = intersect(v0, dist[0], v2, dist[2]);
		// v0 v3 v4
		trig.x0 = v0.x;
		trig.y0 = v0.y;
		trig.z0 = v0.z;
		trig.x1 = v3.x;
		trig.y1 = v3.y;
		trig.z1 = v3.z;
		trig.x2 = v4.x;
		trig.y2 = v4.y;
		trig.z2 = v4.z;
		// v3 v1 v4
		newTrig[0].x0 = v3.x;
		newTrig[0].y0 = v3.y;
		newTrig[0].z0 = v3.z;
		newTrig[0].x1 = v1.x;
		newTrig[0].y1 = v1.y;
		newTrig[0].z1 = v1.z;
		newTrig[0].x2 = v4.x;
		newTrig[0].y2 = v4.y;
		newTrig[0].z2 = v4.z;
		// v2 v4 v1
		newTrig[1].x0 = v2.x;
		newTrig[1].y0 = v2.y;
		newTrig[1].z0 = v2.z;
		newTrig[1].x1 = v4.x;
		newTrig[1].y1 = v4.y;
		newTrig[1].z1 = v4.z;
		newTrig[1].x2 = v1.x;
		newTrig[1].y2 = v1.y;
		newTrig[1].z2 = v1.z;

		return 5;
	}

	bool enabled;
};

template <typename T>
static void sendMVPolygon(ICHList *list, const T *vtx, bool needClipping)
{
	ModifierVolumeParam mvp{};
	mvp.isp.full = list->isp.full;
	if (!openModifierVolume)
		mvp.isp.CullMode = 0;
	mvp.isp.VolumeLast = list->pcw.volume;
	mvp.isp.DepthMode &= 3;
	mvp.mvMatrix = taMVMatrix;
	mvp.projMatrix = state.getProjectionMatrixIndex();
	ta_add_poly(list->pcw.listType, mvp);

	ModifierVolumeClipper clipper(needClipping);
	glm::vec3 vtx0{};
	glm::vec3 vtx1{};
	u32 stripStart = 0;

	for (u32 i = 0; i < list->vtxCount; i++)
	{
		glm::vec3 v(vtx->x, vtx->y, vtx->z);
		u32 triIdx = i - stripStart;
		if (triIdx >= 2)
		{
			ModTriangle tri;

			if (triIdx & 1)
			{
				tri.x1 = vtx0.x;
				tri.y1 = vtx0.y;
				tri.z1 = vtx0.z;

				tri.x0 = vtx1.x;
				tri.y0 = vtx1.y;
				tri.z0 = vtx1.z;
			}
			else
			{
				tri.x0 = vtx0.x;
				tri.y0 = vtx0.y;
				tri.z0 = vtx0.z;

				tri.x1 = vtx1.x;
				tri.y1 = vtx1.y;
				tri.z1 = vtx1.z;
			}
			tri.x2 = v.x;
			tri.y2 = v.y;
			tri.z2 = v.z;

			clipper.add(tri);
		}
		if (vtx->header.endOfStrip)
			stripStart = i + 1;
		vtx0 = vtx1;
		vtx1 = v;
		vtx++;
	}
}

static int taLightModel = -1;

static void sendLights()
{
	if (!state.lightModelUpdated)
		return;

	state.lightModelUpdated = false;
	N2LightModel model;
	model.lightCount = 0;
	if (curLightModel == nullptr)
	{
		model.useBaseOver = 0;
		for (int i = 0; i < 2; i++)
		{
			model.ambientMaterialBase[i] = 0;
			model.ambientMaterialOffset[i] = 0;
			model.ambientBase[i][0] = model.ambientBase[i][1] = model.ambientBase[i][2] = model.ambientBase[i][3] = 1.f;
		}
		memset(model.ambientOffset, 0, sizeof(model.ambientOffset));
		taLightModel = -1;
		return;
	}
	model.ambientMaterialBase[0] = curLightModel->useAmbientBase0;
	model.ambientMaterialBase[1] = curLightModel->useAmbientBase1;
	model.ambientMaterialOffset[0] = curLightModel->useAmbientOffset0;
	model.ambientMaterialOffset[1] = curLightModel->useAmbientOffset1;
	model.useBaseOver = curLightModel->useBaseOver;
	model.bumpId1 = -1;
	model.bumpId2 = -1;
	memcpy(model.ambientBase[0], glm::value_ptr(unpackColor(curLightModel->ambientBase0)), sizeof(model.ambientBase[0]));
	memcpy(model.ambientBase[1], glm::value_ptr(unpackColor(curLightModel->ambientBase1)), sizeof(model.ambientBase[1]));
	memcpy(model.ambientOffset[0], glm::value_ptr(unpackColor(curLightModel->ambientOffset0)), sizeof(model.ambientOffset[0]));
	memcpy(model.ambientOffset[1], glm::value_ptr(unpackColor(curLightModel->ambientOffset1)), sizeof(model.ambientOffset[1]));

	for (u32 i = 0; i < MAX_LIGHTS; i++)
	{
		N2Light& light = model.lights[model.lightCount];
		for (int vol = 0; vol < 2; vol++)
		{
			light.diffuse[vol] = curLightModel->isDiffuse(i, vol);
			light.specular[vol] = curLightModel->isSpecular(i, vol);
		}
		if (!light.diffuse[0] && !light.specular[0]
				&& !light.diffuse[1] && !light.specular[1])
			continue;
		if (curLights[i] == nullptr)
		{
			INFO_LOG(PVR, "Light %d is referenced but undefined", i);
			continue;
		}
		if (i == curLightModel->bumpId1)
			model.bumpId1 = model.lightCount;
		if (i == curLightModel->bumpId2)
			model.bumpId2 = model.lightCount;
		light.parallel = curLights[i]->pcw.parallelLight;
		if (light.parallel)
		{
			ParallelLight *plight = (ParallelLight *)curLights[i];
			memcpy(light.color, glm::value_ptr(unpackColor(plight->red, plight->green, plight->blue)), sizeof(light.color));
			light.routing = plight->routing;
			light.dmode = plight->dmode;
			light.smode = N2_LMETHOD_SINGLE_SIDED;
			memcpy(light.direction, glm::value_ptr(-glm::vec4(plight->getDirX(), plight->getDirY(), plight->getDirZ(), 0)),
					sizeof(light.direction));
		}
		else
		{
			PointLight *plight = (PointLight *)curLights[i];
			memcpy(light.color, glm::value_ptr(unpackColor(plight->red, plight->green, plight->blue)), sizeof(light.color));
			light.routing = plight->routing;
			light.dmode = plight->dmode;
			light.smode = plight->smode;
			if (plight->posX == 0 && plight->posY == 0 && plight->posZ == 0
					&& plight->_distA == 0 && plight->_distB == 0
					&& plight->_angleA == 0 && plight->_angleB == 0)
			{
				// Lights not using distance or angle attenuation are converted into parallel lights on the CPU side?
				DEBUG_LOG(PVR, "Point -> parallel light[%d] dir %d %d %d", i, -(int8_t)plight->dirX, -(int8_t)plight->dirY, -(int8_t)plight->dirZ);
				light.parallel = true;
				memcpy(light.direction, glm::value_ptr(-glm::vec4(plight->getDirX(), plight->getDirY(), plight->getDirZ(), 0)),
						sizeof(light.direction));
			}
			else
			{
				memcpy(light.direction, glm::value_ptr(-glm::vec4(plight->getDirX(), plight->getDirY(), plight->getDirZ(), 0)),
						sizeof(light.direction));
				memcpy(light.position, glm::value_ptr(glm::vec4(plight->posX, plight->posY, plight->posZ, 1)), sizeof(light.position));
				light.distAttnMode = plight->dattenmode;
				light.attnDistA = plight->distA();
				light.attnDistB = plight->distB();
				light.attnAngleA = plight->angleA();
				light.attnAngleB = plight->angleB();
			}
		}
		model.lightCount++;
	}
	taLightModel = ta_add_light(model);
}

static void setStateParams(PolyParam& pp, const ICHList *list)
{
	sendLights();
	pp.mvMatrix = taMVMatrix;
	pp.normalMatrix = taNormalMatrix;
	pp.projMatrix = state.getProjectionMatrixIndex();
	pp.lightModel = taLightModel;
	pp.envMapping[0] = false;
	pp.envMapping[1] = false;
	if (curGmp != nullptr)
	{
		pp.glossCoef[0] = curGmp->gloss.getCoef0();
		pp.glossCoef[1] = curGmp->gloss.getCoef1();
		pp.constantColor[0] = curGmp->paramSelect.b0;
		pp.constantColor[1] = curGmp->paramSelect.b1;

		// Environment mapping
		if (curGmp->paramSelect.e0)
		{
			pp.pcw.Texture = 1;
			pp.pcw.Offset = 0;
			pp.tsp.UseAlpha = 1;
			pp.tsp.IgnoreTexA = 0;
			pp.envMapping[0] = true;
			pp.tcw = list->tcw0;
			envMapping = true;
		}
		if (curGmp->paramSelect.e1)
		{
			pp.pcw.Texture = 1;
			pp.pcw.Offset = 0;
			pp.tsp1.UseAlpha = 1;
			pp.tsp1.IgnoreTexA = 0;
			pp.envMapping[1] = true;
			pp.tcw1 = list->tcw1;
			envMapping = true;
		}
	}
	pp.tsp.full ^= modelTSP.full;
	pp.tsp1.full ^= modelTSP.full;

	// projFlip is for left-handed projection matrices (initd rear view mirror)
	bool projFlip = std::signbit(projectionMatrix[0][0]) == std::signbit(projectionMatrix[1][1]);
	pp.isp.CullMode ^= (u32)cullingReversed ^ (u32)projFlip;
	pp.pcw.Shadow ^= shadowedVolume;
	if (pp.pcw.Shadow == 0 || pp.pcw.Volume == 0)
	{
		pp.tsp1.full = -1;
		pp.tcw1.full = -1;
		pp.glossCoef[1] = 0;
		pp.constantColor[1] = false;
	}
//	else if (pp.pcw.Volume == 1)
//		printf("2-Volume poly listType %d vtxtype %x gmp params %x diff tcw %08x tsp %08x\n", ta_get_list_type(), list->flags, curGmp->paramSelect.full,
//				pp.tcw.full ^ pp.tcw1.full, pp.tsp.full ^ pp.tsp1.full);
}

static void sendPolygon(ICHList *list, int available)
{
	const int current = ta_get_list_type();
	const u32 type = current == -1 ? list->pcw.listType : current;
	// With VRAM copies enabled, retain the original translucent depth and
	// clipping path. Opaque packets can wait until we know the target.
	// Compact packets contain only the first material and UV set.
	const bool enabled = !list->pcw.volume && shared_geometry::fastGeometry() && shared_geometry::perStrip() && threadedGeometry()
			&& (!config::RenderToTextureBuffer || type == ListType_Opaque);
	const bool deferred = enabled && (type == ListType_Opaque || type == ListType_Translucent);
	const bool deferOpaque = !list->pcw.volume && !deferred && type == ListType_Opaque
			&& (config::RenderToTextureBuffer || shared_geometry::nativeMali())
			&& config::RenderResolution == 480 && threadedGeometry();
	if (enabled || deferOpaque)
	{
		const u32 stride = list->vertexSize();
		if (available < (int)sizeof(ICHList) || stride == 0 || list->vtxCount < 3
				|| list->vtxCount > (available - sizeof(ICHList)) / stride)
			return;
	}
	bool needClipping = false;
	float stripDepth = 0;
	auto visible = [&](const auto *vertices) {
		return deferred || isBetweenNearAndFar(vertices, list->vtxCount, needClipping,
				curMatrix, nearPlane, farPlane, projectionMatrix, &stripDepth);
	};

	switch (list->flags)
	{
	case ICHList::VTX_TYPE_V:
		{
			N2_VERTEX *vtx = (N2_VERTEX *)((u8 *)list + sizeof(ICHList));
			int listType = ta_get_list_type();
			if (listType == -1)
				listType = list->pcw.listType;
			if (listType & 1)
				sendMVPolygon(list, vtx, true);
			else
			{
				if (!visible(vtx))
					break;
				PolyParam pp{};
				pp.pcw.Shadow = list->pcw.shadow;
				pp.pcw.Texture = 0;
				pp.pcw.Offset = list->pcw.offset;
				pp.pcw.Gouraud = list->pcw.gouraud;
				pp.pcw.Volume = list->pcw.volume;
				pp.isp = list->isp;
				pp.tsp = list->tsp0;
				pp.tsp1 = list->tsp1;
				setStateParams(pp, list);
				sendVertices(list, vtx, needClipping, pp, deferred, deferOpaque, stripDepth);
			}
		}
		break;

	case ICHList::VTX_TYPE_VU:
		{
			N2_VERTEX_VU *vtx = (N2_VERTEX_VU *)((u8 *)list + sizeof(ICHList));
			int listType = ta_get_list_type();
			if (listType == -1)
				listType = list->pcw.listType;
			if (listType  & 1)
				sendMVPolygon(list, vtx, true);
			else
			{
				if (!visible(vtx))
					break;
				PolyParam pp{};
				pp.pcw.Shadow = list->pcw.shadow;
				pp.pcw.Texture = list->pcw.texture;
				pp.pcw.Offset = list->pcw.offset;
				pp.pcw.Gouraud = list->pcw.gouraud;
				pp.pcw.Volume = list->pcw.volume;
				pp.isp = list->isp;
				pp.tsp = list->tsp0;
				pp.tcw = list->tcw0;
				pp.tsp1 = list->tsp1;
				pp.tcw1 = list->tcw1;
				setStateParams(pp, list);
				sendVertices(list, vtx, needClipping, pp, deferred, deferOpaque, stripDepth);
			}
		}
		break;

	case ICHList::VTX_TYPE_VUR:
		{
			N2_VERTEX_VUR *vtx = (N2_VERTEX_VUR *)((u8 *)list + sizeof(ICHList));
			if (!visible(vtx))
				break;
			PolyParam pp{};
			pp.pcw.Shadow = list->pcw.shadow;
			pp.pcw.Texture = list->pcw.texture;
			pp.pcw.Offset = list->pcw.offset;
			pp.pcw.Gouraud = list->pcw.gouraud;
			pp.pcw.Volume = list->pcw.volume;
			pp.isp = list->isp;
			pp.tsp = list->tsp0;
			pp.tcw = list->tcw0;
			pp.tsp1 = list->tsp1;
			pp.tcw1 = list->tcw1;
			setStateParams(pp, list);
			sendVertices(list, vtx, needClipping, pp, deferred, deferOpaque, stripDepth);
		}
		break;

	case ICHList::VTX_TYPE_VR:
		{
			N2_VERTEX_VR *vtx = (N2_VERTEX_VR *)((u8 *)list + sizeof(ICHList));
			if (!visible(vtx))
				break;
			PolyParam pp{};
			pp.pcw.Shadow = list->pcw.shadow;
			pp.pcw.Texture = 0;
			pp.pcw.Offset = list->pcw.offset;
			pp.pcw.Gouraud = list->pcw.gouraud;
			pp.pcw.Volume = list->pcw.volume;
			pp.isp = list->isp;
			pp.tsp = list->tsp0;
			pp.tsp1 = list->tsp1;
			setStateParams(pp, list);
			sendVertices(list, vtx, needClipping, pp, deferred, deferOpaque, stripDepth);
		}
		break;

	case ICHList::VTX_TYPE_VUB:
		{
			// TODO
			//printf("BUMP MAP fmt %d filter %d src select %d dst %d\n", list->tcw0.PixelFmt, list->tsp0.FilterMode, list->tsp0.SrcSelect, list->tsp0.DstSelect);
			N2_VERTEX_VUB *vtx = (N2_VERTEX_VUB *)((u8 *)list + sizeof(ICHList));
			if (!visible(vtx))
				break;
			PolyParam pp{};
			pp.pcw.Shadow = list->pcw.shadow;
			pp.pcw.Texture = 1;
			pp.pcw.Offset = 1;
			pp.pcw.Gouraud = list->pcw.gouraud;
			pp.pcw.Volume = list->pcw.volume;
			pp.isp = list->isp;
			pp.tsp = list->tsp0;
			pp.tcw = list->tcw0;
			pp.tsp1 = list->tsp1;
			pp.tcw1 = list->tcw1;
			setStateParams(pp, list);
			sendVertices(list, vtx, needClipping, pp, deferred, deferOpaque, stripDepth);
		}
		break;

	default:
		WARN_LOG(PVR, "Unhandled poly format %x", list->flags);
		// initdv2 crash (area conquered screen after the 4th race)
		//die("Unsupported");
		break;
	}
	envMapping = false;
}

[[noreturn]] static void raiseError()
{
	// no idea if this is correct but it stops initdv2/v3jb sending garbage
	if (view == RAM)
		reg74 |= 0x12;
	throw TAParserException();
}

template<bool Active = true>
static void executeCommand(u8 *data, int size)
{
//	verify(size >= 0);
//	verify(size < (int)ERAM_SIZE);
//	if (0x2b00 == (u32)(data - RAM))
//		for (int i = 0; i < size; i += 4)
//			DEBUG_LOG(PVR, "Elan Parse %08x: %08x", (u32)(&data[i] - RAM), *(u32 *)&data[i]);

	while (size >= 32)
	{
		const int oldSize = size;
		ElanBase *cmd = (ElanBase *)data;
		if (cmd->pcw.naomi2)
		{
			switch(cmd->pcw.n2Command)
			{
			case PCW::null:
				size -= 32;
				break;

			case PCW::projMatrix:
				if (Active)
					state.setProjectionMatrix(data);
				size -= sizeof(ProjMatrix);
				break;

			case PCW::matrixOrLight:
				{
					InstanceMatrix *instance = (InstanceMatrix *)data;
					if (instance->isInstanceMatrix())
					{
						//DEBUG_LOG(PVR, "Model instance");
						if (Active)
							state.setMatrix(instance);
						size -= sizeof(InstanceMatrix);
						break;
					}
					if (Active)
					{
						if (instance->id1 & 0x10)
						{
							state.setLightModel(data);
						}
						else //if ((instance->id2 & 0x40000000) || (instance->id1 & 0xffffff00)) // FIXME what are these lights without id2|0x40000000? vf4
						{
							if (instance->pcw.parallelLight)
							{
								ParallelLight *light = (ParallelLight *)data;
								state.setLight(light->lightId, data);
							}
							else
							{
								PointLight *light = (PointLight *)data;
								state.setLight(light->lightId, data);
							}
						}
						//else
						//{
						//	WARN_LOG(PVR, "Other instance %08x %08x", instance->id1, instance->id2);
						//	for (int i = 0; i < 32; i += 4)
						//		INFO_LOG(PVR, "    %08x: %08x", (u32)(&data[i] - RAM), *(u32 *)&data[i]);
						//}
					}
					size -= sizeof(LightModel);
				}
				break;

			case PCW::model:
				{
					Model *model = (Model *)data;
					if (Active)
					{
						cullingReversed = model->param.cwCulling == 0;
						ta_set_tileclip((model->pcw.userClip << 28) | (ta_get_tileclip() & 0x0fffffff));
						openModifierVolume = model->param.openVolume;
						shadowedVolume = model->pcw.shadow;
						modelTSP = model->tsp;
						DEBUG_LOG(PVR, "Model offset %x size %x pcw %08x tsp %08x", model->offset, model->size, model->pcw.full, model->tsp.full);
					}
					executeCommand<Active>(&view[model->offset & 0x1ffffff8], model->size);
					cullingReversed = false;
					openModifierVolume = false;
					shadowedVolume = false;
					modelTSP.full = 0;
					size -= sizeof(Model);
				}
				break;

			case PCW::registerWait:
				{
					RegisterWait *wait = (RegisterWait *)data;
					if (wait->offset != (u32)-1 && wait->mask != 0)
					{
						DEBUG_LOG(PVR, "Register wait %x mask %x", wait->offset, wait->mask);
						// wait for interrupt
						HollyInterruptID inter;
						switch (wait->mask)
						{
						case 0x80:
							inter = holly_OPAQUE;
							break;
						case 0x100:
							inter = holly_OPAQUEMOD;
							break;
						case 0x200:
							inter = holly_TRANS;
							break;
						case 0x400:
							inter = holly_TRANSMOD;
							break;
						case 0x200000:
							inter = holly_PUNCHTHRU;
							break;
						default:
							WARN_LOG(PVR, "Unknown interrupt mask %x", wait->mask);
							// initdv2j: happens at end of race, garbage data after end of model due to wrong size?
							//die("unexpected");
							raiseError();
							break;
						}
						if (inter != (HollyInterruptID)-1)
						{
							asic_RaiseInterruptBothCLX(inter);
							TA_ITP_CURRENT += 32;
							if (Active)
								state.reset();
						}
					}
					size -= sizeof(RegisterWait);
				}
				break;

			case PCW::link:
				{
					Link *link = (Link *)data;
					if (link->offset & 0x80000000)
					{
						// elan v10 only
						if (link->size > VRAM_SIZE)
						{
							WARN_LOG(PVR, "Texture DMA from %x to %x (%x invalid)", DMAC_SAR(2), link->vramAddress & 0x1ffffff8, link->size);
							raiseError();
						}
						DEBUG_LOG(PVR, "Texture DMA from %x to %x (%x) %s", DMAC_SAR(2), link->vramAddress & 0x1ffffff8, link->size,
								data >= (u8 *)elanCmd && data < (u8 *)elanCmd + sizeof(elanCmd) ? "CMD" : "ERAM");
						memcpy(&vram[link->vramAddress & VRAM_MASK], &mem_b[DMAC_SAR(2) & RAM_MASK], link->size);
						// theoretical bandwidth: 64 bits @ 100 MHz
						// but initdv3j needs ~50 MB/s to boot
						sh4_sched_request(schedId, 512);
					}
					else if (link->offset & 0x20000000)
					{
						// elan v10 only
						if (link->size > VRAM_SIZE)
						{
							WARN_LOG(PVR, "Texture DMA from eram %x -> %x (%x invalid)", link->offset & ELAN_RAM_MASK, link->vramAddress & VRAM_MASK, link->size);
							raiseError();
						}
						DEBUG_LOG(PVR, "Texture DMA from eram %x -> %x (%x) %s", link->offset & ELAN_RAM_MASK, link->vramAddress & VRAM_MASK, link->size,
								data >= (u8 *)elanCmd && data < (u8 *)elanCmd + sizeof(elanCmd) ? "CMD" : "ERAM");
						memcpy(&vram[link->vramAddress & VRAM_MASK], &RAM[link->offset & ELAN_RAM_MASK], link->size);
						sh4_sched_request(schedId, 512);
					}
					else
					{
						DEBUG_LOG(PVR, "Link to %8x (%x)", link->offset, link->size);
						executeCommand<Active>(&view[link->offset & ELAN_RAM_MASK], link->size);
					}
					size -= sizeof(Link);
				}
				break;

			case PCW::gmp:
				if (Active)
					state.setGMP(data);
				size -= sizeof(GMP);
				break;

			case PCW::ich:
				{
					ICHList *ich = (ICHList *)data;
					if (Active)
					{
						DEBUG_LOG(PVR, "ICH flags %x, %d verts", ich->flags, ich->vtxCount);
						sendPolygon(ich, size);
					}
					size -= sizeof(ICHList) + ich->vertexSize() * ich->vtxCount;
				}
				break;

			default:
				WARN_LOG(PVR, "Unhandled Elan command %x", cmd->pcw.n2Command);
				raiseError();
				break;
			}
		}
		else
		{
			if (Active)
			{
				u32 pcw = *(u32 *)data;
				DEBUG_LOG(PVR, "Geometry type %d - %08x", (pcw >> 24) & 0xf, pcw);
				try {
					size -= ta_add_ta_data((u32 *)data, size);
				} catch (const TAParserException& e) {
					raiseError();
				}
			}
			else
			{
				u32 vertexSize = 32;
				int listType = ta_get_list_type();
				int i = 0;
				while (i < size)
				{
					PCW pcw = *(PCW *)&data[i];
					if (pcw.naomi2 == 1)
						break;
					switch (pcw.paraType)
					{
					case ParamType_End_Of_List:
						listType = -1;
						i += 32;
						break;
					case ParamType_Object_List_Set:
					case ParamType_User_Tile_Clip:
						i += 32;
						break;
					case ParamType_Polygon_or_Modifier_Volume:
						{
							static const u32 * const PolyTypeLut = TaTypeLut::instance().table;

							if (listType == -1)
								listType = pcw.listType;
							if (listType & 1)
							{
								// modifier volumes
								vertexSize = 64;
								i += 32;
							}
							else
							{
								u32 polyId = PolyTypeLut[pcw.objectControl];
								u32 polySize = polyId >> 30;
								u32 vertexType = (u8)polyId;
								if (vertexType == 5 || vertexType == 6 || (vertexType >= 11 && vertexType <= 14))
									vertexSize = 64;
								else
									vertexSize = 32;
								i += polySize == SZ64 ? 64 : 32;
							}
						}
						break;
					case ParamType_Sprite:
						if (listType == -1)
							listType = pcw.listType;
						vertexSize = 64;
						i += 32;
						break;
					case ParamType_Vertex_Parameter:
						i += vertexSize;
						break;
					default:
						WARN_LOG(PVR, "Invalid param type %d", pcw.paraType);
						raiseError();
						break;
					}
				}
				size -= i;
			}
		}
		data += oldSize - size;
	}
}

// One command chain in flight. The guest can still update ERAM while the
// parser owns the current TA context. Give it a private, offset-stable view.
void finishChain(int);
namespace lane {
static std::unique_ptr<u8[]> banks[maxRoots];
static State shadow;
// Bit 0 is an empty list, bit 1 a polygon list, bit 2 a modifier
// volume. A rejected ICH might not have started its list.
static unsigned possibleLists = 1;
static unsigned kindOfList(u32 type) { return type & 1 ? 4 : 2; }
static unsigned slot;
static u8 *image;
static unsigned budget,vertices,lists;
struct Leaf {
	u32 address, bytes;
	u32 listCount, vertexCount, lastMaterial, kinds;
};
static Leaf checked[4096]{};
static bool copyRange(u32 off, u32 n, bool model, bool& stable) {
 if (off>ERAM_SIZE || n>ERAM_SIZE-off || n>budget) return false;
 budget-=n;
 if (!n) return true;
 if (model && n>=1024 && frozenHost(RAM+off,n,true)) {
  stable=true;
  for (u32 i=off/pageBytes; i<=(off+n-1)/pageBytes; ++i)
   if(!mirrorBanks[slot][i]){
    memcpy(image+i*pageBytes,RAM+i*pageBytes,pageBytes);
    mirrorBanks[slot][i]=true;

   }

 } else {
  memcpy(image+off,RAM+off,n);

 }
 return true;
}
// Accept pure geometry, bounded model recursion, native 32-byte TA streams,
// and inert waits only. Leave DMA and guest-visible waits synchronous.
static bool copyChain(u32 off, u32 n, unsigned depth, bool model) {
 bool stable = false;
 if (depth>384 || (off&3) || !copyRange(off,n,model,stable))return false;
 auto& leaf = checked[((off >> 5) ^ (off >> 16)) & 4095];
 if (stable && n && leaf.bytes == n && leaf.address == off) {
  if (leaf.lastMaterial != State::Null)
   shadow.gmp = leaf.lastMaterial;
  if (possibleLists & 1)
   possibleLists |= leaf.kinds;
  lists += leaf.listCount;
  vertices += leaf.vertexCount;
  return true;
 }
 const u32 size=n, before=lists, beforeV=vertices;
 u32 material=State::Null, kinds=0;
 if (!n)return true;
 // A status read may run ahead only if the worker cannot subsequently
 // raise an ELAN error. Follow ta_poly_data through EndOfStrip and
 // require complete native commands. Never guess the parser continuation.
 bool polygon = false, continuing = false, native = false;
 unsigned nativeStride = 0;
 auto *p=image+off;
 while(n>=32) {
  auto* pc=reinterpret_cast<ElanBase*>(p);
  unsigned step=32;
  if (continuing && (pc->pcw.naomi2 || pc->pcw.paraType != 7)) return false;
  native = !pc->pcw.naomi2;
  if(!native){
   nativeStride = 0;
   switch(pc->pcw.n2Command) {
    case PCW::null: break;
    case PCW::projMatrix:step=sizeof(ProjMatrix);break;
    case PCW::matrixOrLight: {
     stable=false;
     auto *inst = reinterpret_cast<InstanceMatrix *>(p);
     const u32 addr = u32(p - image);
     if (inst->isInstanceMatrix()) {
      shadow.instance = addr;
      step = sizeof(InstanceMatrix);
     } else {
      if (inst->id1 & 0x10)
       shadow.lightModel = addr;
      else {
       const unsigned id = inst->pcw.parallelLight ? reinterpret_cast<ParallelLight *>(p)->lightId
                                                  : reinterpret_cast<PointLight *>(p)->lightId;
       if (id >= MAX_LIGHTS) return false;
       shadow.lights[id] = addr;
      }
      step = sizeof(LightModel);
     }
     break;
    }
    case PCW::gmp:
     shadow.gmp = material = u32(p - image);
     step = sizeof(GMP);
     break;
    case PCW::model:{
     stable=false;
     auto m=reinterpret_cast<Model*>(p);
     if(!copyChain(m->offset&0x1ffffff8,m->size,depth+1,true))return false;
     break;
    }
    case PCW::link:{
     stable=false;
     auto l=reinterpret_cast<Link*>(p);
     if(l->offset&0xa0000000u)return false;
     if (!copyChain(l->offset&ELAN_RAM_MASK,l->size,depth+1,false))return false;
     break;
    }
    case PCW::registerWait:{
     auto r=reinterpret_cast<RegisterWait*>(p);
     if(r->offset!=~0u && r->mask)return false;
     break;
    }
    case PCW::ich:{
     auto l=reinterpret_cast<ICHList*>(p);
     if (l->pcw.listType > 4) return false;
     const u32 kind = kindOfList(l->pcw.listType);
     kinds |= kind;
     if (possibleLists & 1) possibleLists |= kind;
     u32 stride=l->vertexSize();
     if (!stride || l->vtxCount>(n-32)/stride)return false;
     vertices+=l->vtxCount; ++lists;step+=stride*l->vtxCount;
     break;
    }
    default:return false;
   }
  }
  else
  {
   stable = false;
   // A native vertex may have a second 32-byte half containing arbitrary
   // floats. Never interpret that data as a link or a DMA instruction.
   switch (pc->pcw.paraType)
   {
    case 0: possibleLists = 1; nativeStride = 0; break;
    case 1: case 2: break;
    case 4:
    {
     if (pc->pcw.listType > 4) return false;
     if (possibleLists & 1)
      possibleLists = (possibleLists & 6) | kindOfList(pc->pcw.listType);
     if (possibleLists == 6) return false;
     polygon = possibleLists != 4;
     if (!polygon) {
      nativeStride = 64;
      break;
     }
     const u32 type = TaTypeLut::instance().table[pc->pcw.objectControl];
     if (type == TaTypeLut::INVALID_TYPE)
      return false;
     const unsigned format = u8(type);
     nativeStride = format == 5 || format == 6 || (format >= 11 && format <= 14) ? 64 : 32;
     step = (type >> 30) * 32;
     if (step != 32 && step != 64) return false;
     break;
    }
    case 5:
     polygon = false;
     if (pc->pcw.listType > 4) return false;
     if (possibleLists & 1)
      possibleLists = (possibleLists & 6) | kindOfList(pc->pcw.listType);
     if (possibleLists == 6) return false;
     nativeStride = 64;
     break;
    case 7:
     if (!nativeStride) return false;
     continuing = polygon && !pc->pcw.endOfStrip;
     step = nativeStride;
     break;
    default: return false;
   }
  }
  if(step>n)return false;
  p+=step;n-=step;
 }
 if (continuing || (native && n)) return false;
 if (stable)
  leaf = {off,size,lists-before,vertices-beforeV,material,kinds};
 return true;
}
static void invalidateLeaves() { memset(checked, 0, sizeof(checked)); }
static void bind(u8 *mem) {
 view=mem;
 curGmp=state.gmp==State::Null?nullptr:reinterpret_cast<GMP*>(mem+state.gmp);
 curLightModel=state.lightModel==State::Null?nullptr:reinterpret_cast<LightModel*>(mem+state.lightModel);
 for(size_t i=0;i<MAX_LIGHTS;++i)
  curLights[i]=state.lights[i]==State::Null?nullptr:reinterpret_cast<ElanBase*>(mem+state.lights[i]);
}
// One immutable image per outstanding root. Use a stable bank for each
// position in a batch so packet keys survive the next submission.
struct Task {
	u32 root[8], fpscr;
	TA_context *screen = nullptr;
};
struct Engine {
	std::mutex mutex;
	std::condition_variable wakeup, done;
	Task tasks[maxRoots + 9]{};
	unsigned submitted = 0, completed = 0;
	bool quit = false; unsigned failed=0,resetThrough=0;
	std::thread worker;

	Engine() : worker(&Engine::run, this) {}
	~Engine() {
		{
			std::lock_guard<std::mutex> lock(mutex);
			quit = true;
		}
		wakeup.notify_one();
		worker.join();
	}

	void run() {
		pthread_setname_np(pthread_self(), "Flycast-ELAN");
#ifdef FLYCAST_MALI_G52
		mali::Placement placement;
		if (shared_geometry::nativeMali())
			placement.apply(false);
#endif
		std::unique_lock<std::mutex> lock(mutex);
		for (;;) {
			wakeup.wait(lock, [this] { return completed < submitted || quit; });
			if (completed == submitted && quit)
				return;
			const unsigned index = completed;
			Task& t = tasks[index];
			lock.unlock();
			asm volatile("vmsr fpscr,%0"::"r"(t.fpscr):"memory");
			if (t.screen)
				publishScreen(t.screen);
			else
			{
				const unsigned bank = std::min<unsigned>(index, maxRoots - 1);
				const bool control = t.root[0] == 0 || reinterpret_cast<const Link *>(t.root)->pcw.n2Command == PCW::registerWait;
				mirrored = mirrorBanks[control ? 0 : bank];
				bind(banks[control ? 0 : bank].get());
				try {
					if (control && t.root[0])
						state.reset();
					else
						executeCommand<true>(reinterpret_cast<u8 *>(t.root), sizeof(t.root));
				} catch (const TAParserException&) {
					failed = index+1;
				}
				bind(RAM);
			}
			lock.lock();
			if (++completed == submitted)
				done.notify_one();
		}
	}
};
static Engine *active;
static unsigned trailing;
static bool finishCommand() {
	if (!active)
		return false;
	const auto *link = reinterpret_cast<const Link *>(elanCmd);
	if (link->pcw.naomi2 && link->pcw.n2Command == PCW::link
			&& !(link->offset & 0xa0000000u) && link->size == 0)
		return true;
	if (trailing == 8)
		return false;
	const bool eol = elanCmd[0] == 0;
	if (!eol) {
		if (!link->pcw.naomi2 || link->pcw.n2Command != PCW::registerWait)
			return false;
		const auto *request = reinterpret_cast<const RegisterWait *>(elanCmd);
		if (request->offset == ~0u || !request->mask)
			return true;
		switch (request->mask) {
		case 0x80: case 0x100: case 0x200: case 0x400: case 0x200000:
			break;
		default:
			return false;
		}
		// Keep the interrupt and TA_ITP_CURRENT synchronous. Only the
		// private parser reset must wait for the preceding geometry.
		executeCommand<false>(reinterpret_cast<u8 *>(elanCmd), sizeof(elanCmd));
	}
	auto& t = active->tasks[slot + trailing];
	t.screen = nullptr;
	memcpy(t.root, elanCmd, sizeof(t.root));
	asm volatile("vmrs %0, fpscr":"=r"(t.fpscr));
	{
		std::lock_guard<std::mutex> lock(active->mutex);
		active->submitted = slot + ++trailing;
	}
	active->wakeup.notify_one();
	return true;
}
static bool dispatch() {
	if (sealed) return false;
	if (finishCommand())
		return true;
	if (trailing)
		return false;
	const auto *link = reinterpret_cast<const Link *>(elanCmd);
	if (slot >= maxRoots || !link->pcw.naomi2 || link->pcw.n2Command != PCW::link
			|| (link->offset & 0xa0000000u) || link->size < 32 || !ta_ctx
			|| !shared_geometry::ordered()
			|| ERAM_SIZE != ERAM_SIZE_MAX)
		return false;
	if (!banks[slot])
		banks[slot].reset(new(std::nothrow) u8[ERAM_SIZE]);
	image = banks[slot].get();
	if (!image)
		return false;
	budget = 8 * 1024 * 1024;
	lists = vertices = 0;
	if (!active)
	{
		if (!ta_native_ready())
			return false;
		const u32 list = ta_get_list_type();
		possibleLists = list == ~0u ? 1u : kindOfList(list);
		shadow = state;
	}
	auto inherited = [](u32 a, u32 size) { bool stable=false; return a == State::Null || copyRange(a, size, false, stable); };
	if (!inherited(shadow.gmp, sizeof(GMP)) || !inherited(shadow.instance, sizeof(InstanceMatrix))
			|| !inherited(shadow.lightModel, sizeof(LightModel)))
		return false;
	for (u32 a : shadow.lights)
		if (!inherited(a, sizeof(PointLight))) return false;
	if (!copyChain(link->offset & ELAN_RAM_MASK, link->size, 0, false) || (!active && !lists))
		return false;
	static Engine engine;
	if (!active)
	{
		captured = ta_ctx;
		background = captured->rend.global_param_op[0];
		std::copy_n(captured->rend.verts.begin(), 4, corners);
	}
	active = &engine;
	auto& t = engine.tasks[slot];
	t.screen = nullptr;
	memcpy(t.root, elanCmd, sizeof(t.root));
	asm volatile("vmrs %0, fpscr":"=r"(t.fpscr));
	{
		std::lock_guard<std::mutex> lock(engine.mutex);
		engine.submitted = ++slot;
	}
	engine.wakeup.notify_one();
	return true;
}
}
// Accessed by the emulation thread only. Each queued root passed
// copyChain. Other commands drain before executing inline, including
// DMA and status clears. finishCommand applies IRQ effects immediately.
static void markReset() {
    // Same guest thread as submission. Failures are read only after joining.
    if (lane::active) lane::active->resetThrough=lane::slot+lane::trailing;
}
static bool canDeferRegisterJoin(bool status)
{
	if (!lane::active || sealed)
		return false;
	(void)status;
	return true;
}

bool captureScreen(TA_context *ctx)
{
	if (!lane::active || captured != ctx || sealed || !config::RenderToTextureBuffer)
		return false;
	sealed = true;
	return true;
}

void readBackground()
{
	fillCapturedBackground(&background, corners);
}

void submitScreen(TA_context *ctx)
{
	auto& e = *lane::active;
	auto& t = e.tasks[lane::slot + lane::trailing];
	t.screen = ctx;
	asm volatile("vmrs %0, fpscr":"=r"(t.fpscr));
	pending.store(ctx, std::memory_order_release);
	{
		std::lock_guard<std::mutex> lock(e.mutex);
		++e.submitted;
	}
	e.wakeup.notify_one();
}

void finishChain(int reason) {
	using namespace lane;
	if (!active) {
		return;
	}
	auto& e = *active;
	std::unique_lock<std::mutex> lock(e.mutex);
	e.done.wait(lock, [&e] { return e.completed == e.submitted; });
	if (e.failed) {
        if(e.failed>e.resetThrough) reg74 |= 0x12;
		e.failed = false;
	}
	e.resetThrough=0;
    e.submitted = e.completed = slot = trailing = 0;
	captured = nullptr;
	sealed = false;
	active = nullptr;
}

static void DYNACALL write_elancmd(u32 addr, u32 data)
{
//	DEBUG_LOG(PVR, "ELAN cmd %08x = %x", addr, data);
	addr = (addr & (sizeof(elanCmd) - 1)) / sizeof(u32);
	elanCmd[addr] = data;

	if (addr == 7)
	{
		try {
			if (!ggpo::rollbacking()){
    if(!lane::dispatch()){
     finishChain(0);
     executeCommand<true>((u8 *)elanCmd, sizeof(elanCmd));
    }
   }
			else {finishChain(0);executeCommand<false>((u8 *)elanCmd, sizeof(elanCmd));}
			if (!sh4_sched_is_scheduled(schedId))
				reg74 |= 2;
		} catch (const TAParserException& e) {
		}
	}
}

template<typename T>
static T DYNACALL read_elanram(u32 addr)
{
	return *(T *)&RAM[addr & ELAN_RAM_MASK];
}

template<typename T>
static void DYNACALL write_elanram(u32 addr, T data)
{
	*(T *)&RAM[addr & ELAN_RAM_MASK] = data;
}

int schedCallback(int tag, int cycles, int lag, void *arg)
{
	// DMA done
	reg74 |= 1;
	return 0;
}

void init()
{
	if (schedId == -1)
		schedId = sh4_sched_register(0, schedCallback);
}

void reset(bool hard)
{
	finishChain(2);
 view=RAM;
	clearPackets();
	if (hard)
	{
		memset(RAM, 0, ERAM_SIZE);
		state.reset();
		state.resetProjectionMatrix();
	}
}

void term()
{
	finishChain(2);
	clearPackets();
	if (schedId != -1) {
		sh4_sched_unregister(schedId);
		schedId = -1;
	}
}

void vmem_init()
{
	elanRegHandler = addrspace::registerHandler(nullptr, nullptr, read_elanreg, nullptr, nullptr, write_elanreg);
	elanCmdHandler = addrspace::registerHandler(nullptr, nullptr, nullptr, nullptr, nullptr, write_elancmd);
	elanRamHandler = addrspaceRegisterHandlerTemplate(read_elanram, write_elanram);
}

void vmem_map(u32 base)
{
	finishChain(2);
 view=RAM;
	if (!settings.platform.isNaomi2())
		return;
	addrspace::mapHandler(elanRegHandler, base | 8, base | 8);
	addrspace::mapHandler(elanCmdHandler, base | 9, base | 9);
	addrspace::mapHandler(elanRamHandler, base | 0xA, base | 0xB);
	addrspace::mapBlock(RAM, base | 0xA, base | 0xB, ELAN_RAM_MASK);
}

void serialize(Serializer& ser)
{
	finishChain(2);
	if (!settings.platform.isNaomi2())
		return;
	ser << reg10;
	ser << reg74;
	ser << elanCmd;
	if (!ser.rollback())
		ser.serialize(RAM, ERAM_SIZE);
	state.serialize(ser);
	sh4_sched_serialize(ser, schedId);
}

void deserialize(Deserializer& deser)
{
	finishChain(2);
 view=RAM;
	if (!settings.platform.isNaomi2())
		return;
	clearPackets();
	deser >> reg10;
	deser >> reg74;
	deser >> elanCmd;
	if (!deser.rollback())
		deser.deserialize(RAM, ERAM_SIZE);
	state.deserialize(deser);
	if (deser.version() >= Deserializer::V44)
		sh4_sched_deserialize(deser, schedId);
}

}
