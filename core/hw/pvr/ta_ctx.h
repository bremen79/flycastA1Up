// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
#pragma once
#include "types.h"
#include "ta_structs.h"
#include "pvr_regs.h"
#include "oslib/oslib.h"
#include <glm/glm.hpp>

#include <algorithm>
#include <cstring>
#include <memory>
#include <type_traits>
#include <vector>

namespace elan { struct GeometryBatch; }

class BaseTextureCacheData;
struct N2LightModel;

//Vertex storage types
struct Vertex
{
	float x,y,z;

	u8 col[4];
	u8 spc[4];

	float u,v;

	// Two volumes format
	u8 col1[4];
	u8 spc1[4];

	float u1,v1;

	// Naomi2 normal
	float nx,ny,nz;
};

namespace elan {
struct StripRange
{
	u32 first = 0, count = 0;
	u32 firstIndex = ~0u; // Linear unless the strip has local indices.
};
}

struct PolyParam
{
	u32 first;		//entry index , holds vertex/pos data
	u32 count;

	BaseTextureCacheData *texture;

	TSP tsp;
	TCW tcw;
	PCW pcw;
	ISP_TSP isp;
	float zvZ;
	u32 tileclip;
	TSP tsp1;
	TCW tcw1;
	BaseTextureCacheData *texture1;

	int mvMatrix;
	int normalMatrix;
	int projMatrix;
	float glossCoef[2];
	int lightModel;
	bool envMapping[2];
	bool constantColor[2];

	// Per-polygon metadata follows the material through translucent sorting.
	elan::StripRange resident;
	float clipPlane = 0;
	bool linearStrip = false;
	bool localTriangles = false;
	bool boundedStrip = false;

	void init()
	{
		resident = {};
		clipPlane = 0;
		linearStrip = false;
		localTriangles = false;
		boundedStrip = false;
		first = 0;
		count = 0;
		texture = nullptr;
		tsp.full = 0;
		tcw.full = 0;
		pcw.full = 0;
		isp.full = 0;
		zvZ = 0;
		tileclip = 0;
		tsp1.full = -1;
		tcw1.full = -1;
		texture1 = nullptr;

		mvMatrix = -1;
		normalMatrix = -1;
		projMatrix = -1;
		glossCoef[0] = 0;
		glossCoef[1] = 0;
		lightModel = -1;
		envMapping[0] = false;
		envMapping[1] = false;
		constantColor[0] = false;
		constantColor[1] = false;
	}

	bool equivalentIgnoreCullingDirection(const PolyParam& other) const
	{
		return ((pcw.full ^ other.pcw.full) & 0x300CE) == 0
			&& ((isp.full ^ other.isp.full) & 0xF4000000) == 0
			&& tcw.full == other.tcw.full
			&& tsp.full == other.tsp.full
			&& tileclip == other.tileclip
			&& tcw1.full == other.tcw1.full
			&& tsp1.full == other.tsp1.full
			&& mvMatrix == other.mvMatrix
			&& normalMatrix == other.normalMatrix
			&& projMatrix == other.projMatrix
			&& glossCoef[0] == other.glossCoef[0]
			&& glossCoef[1] == other.glossCoef[1]
			&& lightModel == other.lightModel
			&& envMapping[0] == other.envMapping[0]
			&& constantColor[0] == other.constantColor[0]
			&& envMapping[1] == other.envMapping[1]
			&& constantColor[1] == other.constantColor[1];
	}

	bool isNaomi2() const { return projMatrix != -1; }
};

struct ModifierVolumeParam
{
	u32 first;
	u32 count;
	ISP_Modvol isp;
	u32 tileclip;

	int mvMatrix;
	int projMatrix;

	void init()
	{
		first = 0;
		count = 0;
		isp.full = 0;
		tileclip = 0;
		mvMatrix = -1;
		projMatrix = -1;
	}

	bool isNaomi2() const { return projMatrix != -1; }
};

struct ModTriangle
{
	f32 x0,y0,z0,x1,y1,z1,x2,y2,z2;
};

constexpr size_t MAX_PASSES = 10;

struct  tad_context
{
	u8* thd_data;
	u8* thd_root;
	u8* thd_old_data;

	void Clear()
	{
		thd_old_data = thd_data = thd_root;
	}

	void ClearPartial()
	{
		thd_old_data = thd_data;
		thd_data = thd_root;
	}

	u8* End()
	{
		return thd_data == thd_root ? thd_old_data : thd_data;
	}

	void Reset(u8* ptr)
	{
		thd_root = ptr;
		Clear();
	}
};

struct RenderPass {
	bool autosort;
	bool z_clear;
	bool mv_op_tr_shared;	// Use opaque modvols geometry for translucent modvols
	u32 op_count;
	u32 mvo_count;
	u32 pt_count;
	u32 tr_count;
	u32 mvo_tr_count;
	u32 sorted_tr_count;
};

struct N2Matrix
{
	float mat[16];
};

struct N2Light
{
	float color[4];
	float direction[4];	// For parallel/spot
	float position[4];		// For spot/point

	int parallel;
	int routing;
	int dmode;
	int smode;

	int diffuse[2];
	int specular[2];

	float attnDistA;
	float attnDistB;
	float attnAngleA;	// For spot
	float attnAngleB;
	int distAttnMode;	// For spot/point
	int _pad[3];
};

struct N2LightModel
{
	N2Light lights[16];

	float ambientBase[2][4];	// base ambient colors
	float ambientOffset[2][4];	// offset ambient colors
	int ambientMaterialBase[2];	// base ambient light is multiplied by model material/color
	int ambientMaterialOffset[2];// offset ambient light is multiplied by model material/color

	int lightCount;
	int useBaseOver;			// base color overflows into offset color
	int bumpId1;				// Light index for vol0 bump mapping
	int bumpId2;				// Light index for vol1 bump mapping
};

struct SortedTriangle
{
	u32 polyIndex;
	u32 first;
	u32 count;
};

struct Rect
{
	Rect() = default;
	Rect(const glm::ivec2& origin, const glm::ivec2& size)
		: origin(origin), size(size)
	{}

	glm::ivec2 origin;
	glm::ivec2 size;

	glm::ivec2 bottomRight() const {
		return origin + size - glm::ivec2(1, 1);
	}
};

#ifdef __ANDROID__
// Keep logical vertex numbers intact when a range will be supplied directly
// by the cache. Ordinary value initialization still zeroes a Vertex. Relocate
// storage as bytes so growing the vector never reads an unwritten float.
template<typename T>
struct VertexAllocator : std::allocator<T>
{
	static_assert(std::is_trivially_copyable_v<T>);
	template<typename U> struct rebind { using other = VertexAllocator<U>; };
	inline static const T placeholder{};

	void construct(T *dst, const T& value)
	{
		::new (static_cast<void *>(dst)) T;
		if (&value != &placeholder)
			std::memcpy(dst, &value, sizeof(T));
	}
};
using VertexList = std::vector<Vertex, VertexAllocator<Vertex>>;
#else
using VertexList = std::vector<Vertex>;
#endif

struct rend_context
{
	f32 fZ_max;

	bool isRTT;
	bool clearFramebuffer;
	
	glm::ivec2 globClip;
	SCALER_CTL_type scaler_ctl;
	Rect fbClip;
	Rect tileClip;
	u32 fb_W_LINESTRIDE;
	u32 fb_W_SOF1;
	FB_W_CTRL_type fb_W_CTRL;
	u32 framebufferWidth;
	u32 framebufferHeight;
	int swapInterval;
	
	RGBAColor fog_clamp_min;
	RGBAColor fog_clamp_max;

	VertexList verts;
#ifdef __ANDROID__
	struct CachedRange
	{
		u32 first;
		std::shared_ptr<const VertexList> vertices;
	};
	std::vector<CachedRange> cachedRanges;

	void appendCachedRange(const std::shared_ptr<VertexList>& range)
	{
		cachedRanges.push_back({ static_cast<u32>(verts.size()), range });
		verts.resize(verts.size() + range->size(), VertexAllocator<Vertex>::placeholder);
	}

	void materializeRanges()
	{
		for (const auto& range : cachedRanges)
			std::memcpy(verts.data() + range.first, range.vertices->data(), range.vertices->size() * sizeof(Vertex));
		cachedRanges.clear();
	}
#endif
	std::vector<u32> idx;
	std::vector<ModTriangle> modtrig;
	std::vector<ModifierVolumeParam> global_param_mvo;
	std::vector<ModifierVolumeParam> global_param_mvo_tr;

	std::vector<PolyParam> global_param_op;
	std::vector<PolyParam> global_param_pt;
	std::vector<PolyParam> global_param_tr;
	std::vector<RenderPass> render_passes;
	std::vector<SortedTriangle> sortedTriangles;

	// Screen positions for this pass's translucent vertices, in vertex order.
	u32 projectedFirst = 0;
	std::vector<glm::vec2> projected;

	std::vector<N2Matrix> matrices;
	std::vector<N2LightModel> lightModels;

	void Clear()
	{
		idx.clear();
		global_param_op.clear();
		global_param_pt.clear();
		global_param_tr.clear();
		modtrig.clear();
		global_param_mvo.clear();
		global_param_mvo_tr.clear();
		render_passes.clear();
		sortedTriangles.clear();
		projected.clear();

		// Reserve space for background poly
		global_param_op.emplace_back();
		global_param_op.back().init();
#ifdef __ANDROID__
		cachedRanges.clear();
#endif
		verts.resize(4);

		fZ_max = 1.0f;
		matrices.clear();
		lightModels.clear();
		clearFramebuffer = false;
	}

	void newRenderPass();
};

#define TA_DATA_SIZE 8_MB

//vertex lists
struct TA_context
{
	u32 Address;
	u32 lastFrameUsed;

	tad_context tad;
	rend_context rend;

	TA_context *nextContext = nullptr;
	std::shared_ptr<elan::GeometryBatch> geometry;
	bool deferred = false;
	bool gpuOnlyTargetReady = false;
	/*
		Dreamcast games use up to 20k vtx, 30k idx, 1k (in total) parameters.
		at 30 fps, thats 600kvtx (900 stripped)
		at 20 fps thats 1.2M vtx (~ 1.8M stripped)

		allocations allow much more than that !

		some stats:
			recv:   idx: 33528, vtx: 23451, op: 128, pt: 4, tr: 133, mvo: 14, modt: 342
			sc:     idx: 26150, vtx: 17417, op: 162, pt: 12, tr: 244, mvo: 6, modt: 2044
			doa2le: idx: 47178, vtx: 34046, op: 868, pt: 0, tr: 354, mvo: 92, modt: 976 (overruns)
			ika:    idx: 46748, vtx: 33818, op: 984, pt: 9, tr: 234, mvo: 10, modt: 16, ov: 0  
			ct:     idx: 30920, vtx: 21468, op: 752, pt: 0, tr: 360, mvo: 101, modt: 732, ov: 0
			sa2:    idx: 36094, vtx: 24520, op: 1330, pt: 10, tr: 177, mvo: 39, modt: 360, ov: 0
	*/

	u8 *getTADataBegin() {
		return tad.thd_root;
	}

	u8 *getTADataEnd() {
		return tad.End();
	}

	void Alloc()
	{
		tad.Reset((u8*)allocAligned(32, TA_DATA_SIZE));

		rend.verts.reserve(32768);
		rend.idx.reserve(32768);
		rend.global_param_op.reserve(4096);
		rend.global_param_pt.reserve(4096);
		rend.global_param_tr.reserve(4096);
		rend.global_param_mvo.reserve(4096);
		rend.global_param_mvo_tr.reserve(4096);
		rend.modtrig.reserve(16384);

		if (settings.platform.isNaomi2())
		{
			rend.matrices.reserve(2000);
			rend.lightModels.reserve(150);
		}
		Reset();
	}

	void Reset()
	{
		verify(tad.End() - tad.thd_root <= (ptrdiff_t)TA_DATA_SIZE);
		tad.Clear();
		deferred = false;
		gpuOnlyTargetReady = false;
		nextContext = nullptr;
		rend.Clear();
	}

	~TA_context()
	{
		verify(tad.End() - tad.thd_root <= (ptrdiff_t)TA_DATA_SIZE);
		freeAligned(tad.thd_root);
	}
};

extern TA_context* ta_ctx;
extern tad_context ta_tad;

TA_context* tactx_Pop(u32 addr);
void tactx_Term();
TA_context *tactx_Alloc();

/*
	Ta Context

	Rend Context
*/

#define TACTX_NONE (0xFFFFFFFF)

void SetCurrentTARC(u32 addr);
bool QueueRender(TA_context* ctx);
TA_context* DequeueRender();
void ReleaseRenderSlot(TA_context *ctx);
void FinishRender(TA_context *ctx, bool slotReleased = false);

//must be moved to proper header
void FillBGP(TA_context* ctx);
void SerializeTAContext(Serializer& ser);
void DeserializeTAContext(Deserializer& deser);

PolyParam& ta_add_poly(const PolyParam& pp);
void ta_add_poly(int listType, const ModifierVolumeParam& mvp);
void ta_add_triangle(const ModTriangle& tri);
int ta_add_matrix(const float *matrix);
int ta_add_light(const N2LightModel& light);
u32 ta_add_ta_data(u32 *data, u32 size);
int getTAContextAddresses(u32 *addresses);
u32 ta_get_tileclip();
void ta_set_tileclip(u32 tileclip);
u32 ta_get_list_type();
void ta_set_list_type(u32 listType);
void ta_parse_reset();
namespace elan {
struct StripArena {
#ifdef __ANDROID__
	// Leave room for recurring strips as the visible set changes. Rotating
	// this buffer invalidates all resident ranges, including unchanged ones.
#ifdef FLYCAST_MALI_G52
	static constexpr u32 capacity = 24 * 1024 * 1024 / sizeof(Vertex);
#else
	static constexpr u32 capacity = 9 * 1024 * 1024 / sizeof(Vertex);
#endif
#else
	static constexpr u32 capacity = 6 * 1024 * 1024 / sizeof(Vertex);
#endif
	u64 epoch = 0;
	u32 used = 0;
	VertexList upload;
	u32 indicesUsed = 0;
	std::vector<u16> indices;
#ifdef __ANDROID__
	StripRange appendStrip(const VertexList& vertices);

	// Keep intersections near their source strip. Only the slot whose Vulkan
	// fence has retired may be rewritten, including after an RTT submission.
	static constexpr u32 slots = 3;
	static constexpr u32 indicesPerSlot = 65536;
	static constexpr u32 verticesPerSlot = 8192;
	struct Update { u32 first, count; };
	u32 slot = slots;
	u64 serial = 0;
	std::vector<Update> updates;
	VertexList intersections;
	std::vector<u16> clipIndices;
#endif
};
#ifdef __ANDROID__
bool recordedPerStrip(const TA_context& ctx);
void submitDynamic(TA_context *ctx);
#endif
void expandGeometry(TA_context& ctx, StripArena& arena);
}
void ta_finish_deferred(TA_context *ctx, elan::StripArena& arena);
void getRegionTileAddrAndSize(u32& address, u32& size);
void setTileClipping(rend_context& ctx);

void sortTriangles(rend_context& ctx, RenderPass& pass, const RenderPass& previousPass);
void sortPolyParams(std::vector<PolyParam>& polys, int first, int end, rend_context& ctx);
void fix_texture_bleeding(const std::vector<PolyParam>& polys, int first, int end, rend_context& ctx);
void makeIndex(std::vector<PolyParam>& polys, int first, int end, bool merge, rend_context& ctx);
void makePrimRestartIndex(std::vector<PolyParam>& polys, int first, int end, bool merge, rend_context& ctx);

class TAParserException : public FlycastException
{
public:
	TAParserException() : FlycastException("") {}
};
