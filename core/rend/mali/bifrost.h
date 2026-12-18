// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

// Bifrost v7 Job Manager, little endian ARM32 with same-address mappings.
// Only the renderer supplies addresses. Never interpret a guest word as a GPU VA.
#include <stdint.h>
#include <string.h>
#include <stdbool.h>

enum {
	MALI7_IDVS_BYTES = 384,
	MALI7_POS_SNAP = 94,
	MALI7_RGBA32F = 191,
	MALI7_TRIANGLES = 8,
	MALI7_STRIP = 10,
};

typedef struct {
	uint32_t code, secondaryOffset;
	uint16_t attributes, varyings;
	uint8_t pushedWords, ubos, secondaryRegisters;
} Mali7VertexProgram;

typedef struct {
	uint32_t tiler, viewport, threadStorage;
	uint32_t fragmentState, vertexState;
	uint32_t textures, samplers;
	uint32_t vertexBuffers, attributes;
	uint32_t varyingBuffers, vertexOutputs, fragmentInputs, positions;
	uint32_t push, uniforms;
} Mali7Bindings;

static inline bool mali7_vertex_state(void *dst, const Mali7VertexProgram *vs)
{
	if (vs->code == 0 || (vs->code & 63) || !vs->secondaryOffset
			|| (vs->secondaryOffset & 15) || vs->secondaryOffset > UINT32_MAX - vs->code
			|| vs->pushedWords > 128 || vs->attributes == 0 || vs->varyings < 2
			|| (vs->secondaryRegisters != 32 && vs->secondaryRegisters != 64))
		return false;
	// The two phases share one FAU layout. The lighting phase may need 64 registers.
	uint32_t w[16] = {0};
	w[0] = vs->code;
	w[3] = vs->attributes | ((uint32_t)vs->varyings << 16);
	w[4] = (2u << 12) | (vs->secondaryRegisters == 32 ? 2u << 14 : 0u) | vs->ubos;
	uint32_t preload = ((vs->pushedWords + 1u) / 2 << 15) | (3u << 13);
	w[12] = preload | (3u << 10); // position result address
	w[13] = preload;
	w[14] = vs->code + vs->secondaryOffset;
	memcpy(dst, w, sizeof w);
	return true;
}

static inline bool mali7_uniform_buffer(void *dst, uint32_t address, uint32_t size)
{
	if (!address || (address & 15) || !size || size > 65536
			|| size > UINT32_MAX - address)
		return false;
	uint64_t descriptor = ((uint64_t)address << 8) | ((size - 1) >> 4);
	memcpy(dst, &descriptor, sizeof descriptor);
	return true;
}

static inline bool mali7_buffer(void *dst, uint32_t address, uint32_t stride, uint32_t size)
{
	if (!address || (address & 63) || !size || size > UINT32_MAX - address)
		return false;
	const uint32_t w[4] = {address | 1u, 0, stride, size};
	memcpy(dst, w, sizeof w);
	return true;
}

static inline void mali7_attribute(void *dst, uint8_t binding, uint8_t format, uint32_t offset)
{
	const uint32_t w[2] = {binding | ((uint32_t)format << 22), offset};
	memcpy(dst, w, sizeof w);
}

// A shared template describes state only. Each emission starts with a fresh
// header because hardware writes completion status back into the job.
static inline bool mali7_draw_elements(void *dst, const Mali7Bindings *d, uint32_t ordinal,
		uint32_t next, uint32_t primitive, uint32_t count,
		uint32_t indices, uint32_t elements)
{
	if (indices ? ((indices & 1) || elements < 3 || elements > (UINT32_MAX - indices) / 2
			|| count > 65536) : elements != count)
		return false;
	if (!ordinal || ordinal > 65535 || (next & 63) || count < 3
			|| (primitive != MALI7_TRIANGLES && primitive != MALI7_STRIP)
			|| !d->tiler || !d->viewport || !d->threadStorage || !d->fragmentState
			|| !d->vertexState || !d->vertexBuffers || !d->attributes
			|| !d->varyingBuffers || !d->vertexOutputs || !d->fragmentInputs || !d->positions)
		return false;
	uint32_t w[MALI7_IDVS_BYTES / 4] = {0};
	w[4] = (ordinal << 16) | (10u << 1) | 1; // indexed vertex job
	w[5] = (ordinal - 1) << 16;
	w[6] = next;
	w[8] = count - 1;
	w[9] = (32u << 22) | (2u << 28);
	w[10] = primitive | (15u << 15) | (6u << 26); // first provoking, clip Z, secondary
	if (indices)
		w[10] |= (2u << 8) | (2u << 19); // uint16 indices, 0xffff restarts the strip
	w[13] = elements - 1;
	w[14] = indices;
	w[16] = 0x3f800000;
	w[18] = d->tiler;
	uint32_t *fs = w + 32, *vs = w + 64;
	fs[0] = vs[0] = 3;
	fs[4] = d->positions;
	fs[8] = d->textures;
	fs[10] = d->samplers;
	fs[14] = d->fragmentState;
	fs[22] = d->fragmentInputs;
	fs[24] = d->viewport;
	vs[6] = d->uniforms;
	vs[12] = d->push;
	vs[14] = d->vertexState;
	vs[16] = d->vertexBuffers;
	vs[18] = d->attributes;
	vs[22] = d->vertexOutputs;
	vs[20] = fs[20] = d->varyingBuffers;
	vs[28] = fs[28] = d->threadStorage;
	memcpy(dst, w, sizeof w);
	return true;
}

static inline bool mali7_draw(void *dst, const Mali7Bindings *d, uint32_t ordinal,
		uint32_t next, uint32_t primitive, uint32_t count)
{
	return mali7_draw_elements(dst, d, ordinal, next, primitive, count, 0, count);
}
