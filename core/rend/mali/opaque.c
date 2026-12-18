// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
// SPDX-License-Identifier: GPL-2.0-or-later
#include "opaque.h"
#include "lighting.h"

typedef struct {
	uint32_t start;
	uint16_t secondary, mapOffset;
	uint8_t words, registers;
} Kernel;
#include "g52.inc"
_Static_assert(sizeof kernels / sizeof kernels[0] == MALI7_PROGRAMS, "lighting permutation count");

uint32_t mali7_crt_offset(void)
{
	enum { offset = sizeof machineCode - 576 };
	_Static_assert(offset % 64 == 0, "CRT program alignment");
	return offset;
}

bool mali7_init_programs(Mali7Manager *jm, uint32_t arenaBytes)
{
	return mali7_allocate(jm, arenaBytes, machineCode, sizeof machineCode);
}

bool mali7_setup_lit(uint32_t program, void *shaders, void *inputs, void *outputs, void *varyings)
{
	if (!program || program > UINT32_MAX - sizeof machineCode)
		return false;
	for (unsigned i = 0; i < MALI7_PROGRAMS; ++i) {
		const Kernel *k = kernels + i;
		const bool volume = i == MALI7_VOLUME || i == MALI7_SCREEN_VOLUME || i == MALI7_DIV_VOLUME;
		Mali7VertexProgram state = {program + k->start, k->secondary, (i == MALI7_TA || i == MALI7_SCREEN) ? 4 : volume ? 1 : i == 46 || i == MALI7_PALETTE ? 3 : 5, volume ? 2 : i == 46 ? 3 : 4, k->words, i == MALI7_PALETTE ? 6 : i == MALI7_ELAN ? 5 : 0, k->registers};
		if (!mali7_vertex_state((uint8_t *)shaders + i * 64, &state))
			return false;
	}
	uint8_t *in = inputs, *out = outputs;
	const uint32_t position[] = {183u << 22 | 16u << 10, 0}; // RGB32F with w=1
	memcpy(in, position, sizeof position);
	mali7_attribute(in + 8, 1, 187, 0); // two RGBA8 colors, separate binding
	mali7_attribute(in + 16, 1, 187, 4);
	mali7_attribute(in + 24, 0, 175, 24); // RG32F UV
	mali7_attribute(in + 32, 0, 183, 12); // RGB32F normal
	mali7_attribute(out, 1, MALI7_POS_SNAP, 0);
	for (unsigned i = 0; i < 3; ++i) {
		const unsigned format = i == 2 ? 183 : 215; // RGB16F, RGB16F, RG16F
		mali7_attribute(out + 8 + i * 8, 0, format, 6 * i);
		mali7_attribute((uint8_t *)varyings + i * 8, 0, format, 6 * i);
	}
	return true;
}

static int32_t integer(const uint8_t *p)
{
	int32_t value;
	memcpy(&value, p, sizeof value);
	return value;
}

// Restrict the sparse transform to matrices for which all removed terms
// are exactly zero or one. Projection scale and camera center remain variable.
static bool sparse(const float *n, const float *mv, const float *p)
{
	return mv[3] == 0 && mv[7] == 0 && mv[11] == 0 && mv[15] == 1
		&& p[1] == 0 && p[3] == 0 && p[4] == 0 && p[7] == 0 && p[11] == -1
		&& p[12] == 0 && p[13] == 0 && p[15] == 0
		&& n[1] == 0 && n[4] == 0 && n[8] == 0 && n[9] == 0
		&& n[12] == -1 && n[13] == -1;
}

static int selectKernel(const Mali7Material *m)
{
	const uint8_t *model = m->model, *lights = m->lights;
	int count = integer(lights + 1872);
	if ((unsigned)count > 7
			|| integer(model + 196)
			|| integer(lights + 1856) != 1 || integer(lights + 1864)
			|| integer(lights + 1876) != 1)
		return -1;
	float mv[16], proj[16];
	memcpy(mv, model, sizeof mv);
	memcpy(proj, model + 128, sizeof proj);
	if (!sparse(m->ndc, mv, proj))
		return -1;

	if (m->transformCount)
		return m->alpha && integer(model + 216) && !integer(model + 200) ? MALI7_PALETTE : -1;
	// The projected opaque and translucent paths share full-precision
	// (RGBA, RGB, UVQ) outputs. Blend and depth state remain independent.
	const bool projected = m->alpha || m->dividedOpaque;
	if (integer(model + 216))
		return integer(model + 200) ? (m->alpha ? 45 : -1) : (projected ? 43 : 37);
	const bool env = integer(model + 200) != 0;
	unsigned parallel = 0, route = 0, linear = 0;
	for (int i = 0; i < count; ++i) {
		const uint8_t *l = lights + 112 * i;
		unsigned routing = integer(l + 52);
		const bool special = routing == 12 && i == count - 1 && (count == 1 || count == 7 || (count == 4 && m->homogeneousAlpha));
		if ((!special && routing > 1) || integer(l + 56) != (special ? 3 : 0)
				|| integer(l + 60) != (special ? 3 : 0)
				|| integer(l + 64) != 1 || integer(l + 72) != 1)
			return -1;
		route |= routing << i;
		if (integer(l + 48) == 1)
			parallel |= 1u << i;
		else {
			if (integer(l + 96))
				linear |= 1u << i;
		}
	}
	if (linear != (count == 6 && (parallel == 1 || parallel == 5) ? 2u : 0u))
		return -1;
	if (count == 4 && parallel == 15 && route == 15)
		return projected ? (env ? 55 : 39) : (env ? 38 : 0);
	if (env && m->alpha && count == 6 && parallel == 7 && route == 54)
		return 44;
	if (env && count == 5 && parallel == 15 && route == 31)
		return projected ? 64 : 63;
	if (env)
		return -1;
	if (m->homogeneousAlpha)
		return count == 4 && parallel == 4 && route == 96 ? MALI7_SUBTRACT : -1;
	if (count == 2 && !parallel && route == 2 && !m->alpha)
		return m->dividedOpaque ? MALI7_DIVIDED_SPOT2 : 48;
	if (count == 2 && parallel == 3 && route == 3)
		return projected ? 54 : 49;
	if (count == 4 && parallel == 7 && route == 6)
		return projected ? 56 : 50;
	if (count == 5 && parallel == 15 && route == 31)
		return projected ? 62 : 61;
	if (count == 5 && parallel == 7 && route == 22)
		return projected ? 57 : 51;
	if (!count && m->alpha)
		return 52;
	if (count == 1 && parallel == 1 && route == 12 && m->alpha)
		return 53;
	if (count == 7 && parallel == 7 && route == 822 && m->alpha)
		return 59;
	if (count == 3 && parallel == 3 && route == 2)
		return projected ? 41 : 2;
	if (count == 4 && parallel == 7 && !route && !m->alpha)
		return m->dividedOpaque ? MALI7_DIVIDED_POINT4 : MALI7_POINT4;
	if (count == 3 && parallel == 7 && route == 0)
		return m->alpha ? -1 : (m->dividedOpaque ? MALI7_DIVIDED_DIR3 : 35);
	if (count != 6 || route != 54)
		return -1;
	if (parallel == 7)
		return projected ? 40 : 1;
	if (parallel == 5)
		return projected ? 58 : 36;
	if (parallel != 1)
		return -1;

	if (projected)
		return 42;
	unsigned excluded = 0;
	Mali7Sphere sphere;
	if (m->minimum && m->maximum && mali7_bound(&sphere, m->minimum, m->maximum, mv)) {
		for (unsigned i = 1; i < 6; ++i) {
			const uint8_t *l = lights + 112 * i;
			float pos[3], dir[3], a[4];
			memcpy(pos, l + 32, sizeof pos);
			memcpy(dir, l + 16, sizeof dir);
			memcpy(a, l + 80, sizeof a);
			if (mali7_spot_misses(&sphere, pos, dir, a[0], a[1], a[2], a[3], i != 1))
				excluded |= 1u << (i - 1);
		}
	}
	return (int)excluded + 3;
}

int mali7_bind_cached(const Mali7Material *m, void *push, uint32_t address,
		uint32_t key, Mali7Uniforms *cache, uint32_t *bytes)
{
	if (!m || !push || (!m->screen && (!m->model || (!m->volume && !m->lights))) || !m->ndc || !m->viewport)
		return -1;
	int id = m->volume ? (m->divVolume ? MALI7_DIV_VOLUME : m->screen ? MALI7_SCREEN_VOLUME : MALI7_VOLUME) : m->general ? (m->screen ? MALI7_SCREEN : MALI7_ELAN)
			: m->ta ? MALI7_TA : m->screen ? 46 : selectKernel(m);
	if (m->homogeneousAlpha && id != MALI7_SUBTRACT)
		id = MALI7_ELAN;
	if (id < 0) {
		if (m->transformCount)
			return -1;
		id = MALI7_ELAN;
	}
	if (key && cache->key == key && cache->kernel == id) {
		*bytes = 0;
		return id;
	}
	*cache = (Mali7Uniforms){key, address, id};
	const uint8_t *source[] = {(const uint8_t *)m->viewport, (const uint8_t *)m->ndc,
			m->model, m->lights};
	const Kernel *k = kernels + id;
	const uint16_t *map = uniformMap + k->mapOffset;
	for (unsigned i = 0; i < k->words; ++i)
		memcpy((uint8_t *)push + 4 * i, source[map[i] >> 11] + (map[i] & 2047), 4);
	*bytes = (4u * k->words + 63) & ~63u;
	memset((uint8_t *)push + 4 * k->words, 0, *bytes - 4 * k->words);
	return id;
}

int mali7_bind_lights(const Mali7Material *m, void *push)
{
	Mali7Uniforms cache;
	uint32_t bytes;
	return mali7_bind_cached(m, push, 0, 0, &cache, &bytes);
}

bool mali7_uses_offset(int id)
{
	return id != 38 && id != 45 && id != 46 && id != 52 && id != 53 && id != 55 && id != 63 && id != 64;
}
