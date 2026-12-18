// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include "opaque.h"

#ifdef __cplusplus
extern "C" {
#endif

// Offsets are relative to one frame arena. Only immutable geometry and
// textures live in [assets, color). Work buffers have disjoint lifetimes.
typedef struct {
	uint32_t width, height;
	uint32_t heap, scratch, assets, color, depth, end;
} Mali7Layout;

typedef struct {
	uint32_t vertices, colors, indices, vertexCount, indexCount;
	uint32_t pixels, width, height;
	uint32_t cullMode; // ISP values 2 and 3 cull front and back
	uint32_t wrap; // two bits per axis, U first (repeat, mirror, clamp)
	uint32_t materialKey; // see Mali7Uniforms
	bool tiled16; // tiled RGB565 or RGBA4444, otherwise linear RGBA8
	bool varyingColors;
	bool mipmaps;
	uint8_t mipMapD;
	bool nearest, rgba4444, alpha, shadow, additive, direct, tableFog;
	bool punch, ignoreAlpha, zWrite;
	uint8_t depthMode, blend;
	uint32_t flags, clip;
	float weight;
	uint8_t combine, fogMode;
	bool flat, triangles;
	uint32_t textureBase; // another retired JM arena for render-to-texture
	uint8_t volumeArea; // 0 single material, 1 outside, 2 inside
} Mali7Strip;

enum { MALI7_TILER_JOB = 13312, MALI7_FRAGMENT_JOB = 256, MALI7_STRIP_BYTES = 1088 };

typedef struct {
	Mali7Layout layout;
	uint8_t *packet;
	uint32_t gpu, count, cursor;
	bool compressed, aborted;
	uint32_t used, tail;
	Mali7Uniforms uniforms;
	bool fog;
	uint32_t code;
	float alphaRef;
	float fogVertex[4], clampLow[4], clampHigh[4], dither[4];
	const void *lightBlock;
	uint32_t lightAddress;
	uint32_t volumeIndex, volumeFaces, volumeBytes, volumeCount;
	float volumeShift, volumeScale;
	bool volumeClipped;
} Mali7Batch;

typedef struct {
	float low, high, boost, fade, mask, blur;
} Mali7Crt;

bool mali7_crt(uint8_t *base, const Mali7Layout *layout, uint32_t offset, uint32_t program,
		uint32_t src, uint32_t dst, uint32_t stride, uint32_t bytes, const Mali7Crt *crt);
bool mali7_begin(Mali7Batch *batch, const Mali7Layout *layout,
		void *packet, uint32_t capacity, uint32_t gpu, uint32_t program,
		uint32_t clear, bool compressed);
// All coordinates are pixels. The right and bottom edges are exclusive.
bool mali7_scissor(Mali7Batch *batch, uint32_t x, uint32_t y, uint32_t right, uint32_t bottom);
typedef struct { uint16_t left, top, right, bottom; int32_t plane[4]; const uint32_t *mask; } Mali7Window;
bool mali7_append_window(Mali7Batch *batch, const Mali7Strip *strip, const Mali7Material *material,
		const Mali7Window *window);
bool mali7_append(Mali7Batch *batch, const Mali7Strip *strip, const Mali7Material *material);
typedef enum {
	MALI7_TAG, MALI7_XOR, MALI7_OR, MALI7_INCLUDE, MALI7_EXCLUDE
} Mali7VolumeOp;
bool mali7_volume(Mali7Batch *b, uint32_t vertices, uint32_t n, unsigned cull, unsigned tag,
		Mali7VolumeOp op, bool divide, uint32_t clip,
		const float *ndc, const float *model);
bool mali7_shadow(Mali7Batch *b, uint8_t scale, bool tagged);
uint32_t mali7_end(Mali7Batch *batch);
// Write this frame directly to a linear RGBA8 attachment.
bool mali7_linear_target(Mali7Batch *batch, uint32_t address, uint32_t stride, uint32_t capacity);
bool mali7_table_fog(Mali7Batch *b, uint32_t program, const float colorDensity[4], const uint8_t table[256]);
// Append a screen-only overlay, with its own viewport and unfiltered RGBA texture.
bool mali7_fps_overlay(Mali7Batch *batch, uint32_t program, const uint32_t *pixels);
bool mali7_scanout(Mali7Batch *batch, uint32_t program, uint32_t width, uint32_t height);
bool mali7_resolve(Mali7Batch *batch, uint32_t program, uint32_t destination);

#ifdef __cplusplus
}
#endif
