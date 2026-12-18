// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include "bifrost.h"
#include "texture.h"

// JM v7, single sample, RGBA8 color and transient D24S8 depth.
// A pass owns its tile heap until the fragment completion is retired.
typedef struct {
	uint32_t samples, context, heapDescriptor, heap, heapBytes;
	uint32_t framebuffer, color, depth;
	uint32_t width, height;
} Mali7Pass;

static inline uint32_t mali7_extent(unsigned w, unsigned h)
{
	return (w - 1) | ((h - 1) << 16);
}

static inline uint32_t mali7_header_size(unsigned width, unsigned height)
{
	// AFBC tiled headers group 8x8 superblocks, 16 bytes per superblock.
	return (((width + 127) / 128 * ((height + 127) / 128) + 3) / 4) * 4096;
}

static inline uint32_t mali7_attachment_size(unsigned w, unsigned h, bool afbc)
{
	if (!w || !h || w > 4096 || h > 4096)
		return 0;
	if (afbc)
		return mali7_header_size(w, h) + ((w + 127) & ~127u) * ((h + 127) & ~127u) * 4;
	return ((w + 15) & ~15u) * ((h + 15) & ~15u) * 4;
}

static inline bool mali7_target(void *dst, uint32_t addr, uint32_t capacity,
		unsigned w, unsigned h, bool afbc, uint32_t clear)
{
	uint32_t size = mali7_attachment_size(w, h, afbc);
	if (!addr || !size || capacity < size || addr > UINT32_MAX - size
			|| (addr & (afbc ? 4095 : 63)) || (afbc && (w < 128 || h < 128)))
		return false;
	uint32_t rt[16] = {0};
	rt[0] = 4u << 24; // RGBA8 tile storage
	rt[1] = 0x86880099u | ((afbc ? 13u : 1u) << 8); // clean tiles, RGBA swizzle, write enable
	if (afbc) {
		rt[4] = addr;
		rt[6] = ((w + 127) / 128) * 8;
		rt[8] = addr + mali7_header_size(w, h);
	} else {
		rt[8] = addr;
		rt[10] = ((w + 15) & ~15u) * 64;
	}
	rt[12] = rt[13] = rt[14] = rt[15] = clear;
	memcpy(dst, rt, sizeof rt);
	return true;
}

static inline bool mali7_begin_pass(const Mali7Pass *pass, void *heap, void *context,
		void *storage, void *viewport, void *samples, void *framebuffer, void *fragment,
		uint32_t colorCapacity, bool afbc, uint32_t clear)
{
	const unsigned w = pass->width, h = pass->height;
	if (!pass->heapBytes || !pass->heap || pass->heap > UINT32_MAX - pass->heapBytes
			|| !pass->framebuffer || !pass->samples || !pass->context || !pass->heapDescriptor
			|| !pass->depth || (pass->heap | pass->heapDescriptor | pass->samples |
				pass->framebuffer | pass->context | pass->depth) % 64
			|| !mali7_target((uint8_t *)framebuffer + 192, pass->color, colorCapacity, w, h, afbc, clear))
		return false;
	const uint32_t wh = mali7_extent(w, h);
	const uint32_t tileHeap[8] = {0, pass->heapBytes, pass->heap, 0, pass->heap, 0,
			pass->heap + pass->heapBytes, 0};
	memcpy(heap, tileHeap, sizeof tileHeap);
	// Two hierarchy levels, small bins for the many narrow strips.
	uint32_t tiler[48] = {0};
	tiler[2] = 0x09;
	tiler[3] = wh;
	tiler[6] = pass->heapDescriptor;
	memcpy(context, tiler, sizeof tiler);
	const uint32_t local[8] = {0, 31};
	memcpy(storage, local, sizeof local);
	const uint32_t view[] = {0xff800000u, 0xff800000u, 0x7f800000, 0x7f800000,
			0, 0x3f800000, 0, wh};
	memcpy(viewport, view, sizeof view);
	uint32_t locations[64] = {0};
	locations[0] = locations[32] = 0x00800080;
	memcpy(samples, locations, sizeof locations);
	uint32_t fb[48] = {0};
	fb[4] = pass->samples;
	fb[8] = fb[10] = wh;
	fb[11] = 0x01001080; // 16x16 tiles, one 1024-byte color buffer
	fb[12] = 0x00210000; // D24, separate depth descriptor
	fb[14] = pass->context;
	fb[35] = 0x15;
	fb[36] = fb[40] = pass->depth;
	fb[38] = ((w + 15) & ~15u) * 64;
	memcpy(framebuffer, fb, sizeof fb);
	uint32_t job[16] = {0};
	job[4] = 0x10013; // fragment, job 1
	job[9] = mali7_extent((w + 15) / 16, (h + 15) / 16);
	job[10] = pass->framebuffer | 3u;
	memcpy(fragment, job, sizeof job);
	return true;
}

static inline void mali7_sampler(void *dst, bool nearest)
{
	const uint32_t sampler[8] = {0x46a99901u | (nearest ? 0x18000000u : 0u)};
	memcpy(dst, sampler, sizeof sampler);
}

static inline bool mali7_sample_state(void *dst, uint32_t wrap)
{
	static const uint32_t mode[] = {8, 12, 9};
	unsigned u = wrap & 3, v = wrap >> 2;
	if (u > 2 || v > 2)
		return false;
	const uint32_t sampler[8] = {0x46800901u | mode[u] << 16 | mode[v] << 12};
	memcpy(dst, sampler, sizeof sampler);
	return true;
}


static inline bool mali7_texture(void *dst, void *surface, uint32_t descriptor,
		uint32_t address, uint32_t capacity, unsigned w, unsigned h, bool afbc, bool tiled16)
{
	if ((tiled16 && (afbc || (w & (w - 1)) || (h & (h - 1)))) || !w || !h || w > 4096 || h > 4096 || !descriptor || (descriptor & 15)
			|| !address || (address & (afbc ? 4095 : 63)) || (afbc && (w < 128 || h < 128)))
		return false;
	uint32_t row = tiled16 ? ((w + 15) & ~15u) * 2 : mali7_pitch(w);
	uint32_t size = afbc ? mali7_attachment_size(w, h, true) : row * (tiled16 ? ((h + 15) & ~15u) : h);
	if (capacity < size || address > UINT32_MAX - size)
		return false;
	const uint32_t tex[8] = {tiled16 ? 0x10004022u : 0x2ec00022u, mali7_extent(w, h),
		(afbc ? 0xc688u : tiled16 ? 0x160au : 0x2688u), 0, descriptor};
	const uint32_t plane[4] = {address | (afbc ? 0x38u : 0u), 0,
		afbc ? ((w + 127) / 128) * 1024 : tiled16 ? 16 * row : row, size};
	memcpy(dst, tex, sizeof tex);
	memcpy(surface, plane, sizeof plane);
	return true;
}

// Opaque textured color with a depth write and GREATER test. A resolve
// instead loads a single varying and samples its own texture in the shader.
static inline bool mali7_opaque(void *dst, uint32_t program, bool resolve)
{
	if (!program || (program & 63))
		return false;
	uint32_t state[20] = {0};
	state[0] = program;
	state[2] = 0x10001;
	state[3] = (resolve ? 1u : 3u) << 16;
	// Implicit texture gradients need helper invocations in the entire 2x2 quad.
	state[4] = resolve ? 0x01582a00 : 0x01e02b00; // late depth from fragment shader
	state[8] = 0x0cc0ffff;
	state[12] = 0x80;
	state[15] = resolve ? 0x1001 : 0x10011021; // preload RGB and optionally texture
	state[16] = 0xa00;
	state[17] = 0xf0122122;
	state[18] = 0x19;
	state[19] = 0x010ed000;
	memcpy(dst, state, sizeof state);
	return true;
}

static inline void mali7_resolve_strip(void *dst, const Mali7Bindings *d)
{
	uint32_t w[64] = {0};
	w[4] = 0x1000f;
	w[8] = w[13] = 3;
	w[9] = 0x28000000;
	w[10] = 0x18038000 | MALI7_STRIP;
	w[16] = 0x3f800000;
	w[18] = d->tiler;
	w[32] = 3;
	w[36] = d->positions;
	w[40] = d->textures;
	w[42] = d->samplers;
	w[46] = d->fragmentState;
	w[52] = d->varyingBuffers;
	w[54] = d->fragmentInputs;
	w[56] = d->viewport;
	w[60] = d->threadStorage;
	memcpy(dst, w, sizeof w);
}
