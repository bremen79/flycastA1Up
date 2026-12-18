// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <stdbool.h>
#include <stdint.h>
#include <string.h>

// Build once while registering immutable geometry. Keys include every input,
// so a shared position with a different normal, color or UV stays distinct.
// The caller supplies disjoint storage for count vertices and count indices.
static inline uint32_t mali7_index_strip(const void *vertices, uint32_t count,
		uint32_t stride, void *unique, uint16_t *indices)
{
	if (!vertices || !unique || !indices || count < 3 || count > 65535
			|| stride < 12 || stride > UINT32_MAX / count)
		return 0;
	uint16_t slots[512];
	memset(slots, 0xff, sizeof slots);
	const uint8_t *src = (const uint8_t *)vertices;
	uint8_t *dst = (uint8_t *)unique;
	uint32_t used = 0;
	for (uint32_t i = 0; i < count; ++i, src += stride) {
		uint32_t xyz[3];
		memcpy(xyz, src, sizeof xyz);
		uint32_t hash = (xyz[0] * 73856093u ^ xyz[1] * 19349663u ^ xyz[2] * 83492791u) >> 23;
		uint16_t index = slots[hash];
		if (index == UINT16_MAX || memcmp(dst + index * stride, src, stride) != 0) {
			index = (uint16_t)used++;
			slots[hash] = index;
			memcpy(dst + index * stride, src, stride);
		}
		indices[i] = index;
	}
	return used;
}

// Standard one-volume Flycast vertices have position, two colors, UV,
// second-volume attributes, then the normal. Only use this layout for
// shaders that consume the first volume and have uniform material colors.
// Keep all position, normal and coordinate bits.
static inline bool mali7_constant_material(const void *vertices, uint32_t count,
		void *compact, void *colors)
{
	if (!vertices || !compact || !colors || count < 3 || count > 65535)
		return false;
	const uint8_t *src = (const uint8_t *)vertices;
	uint8_t *dst = (uint8_t *)compact;
	memcpy(colors, src + 12, 8);
	for (uint32_t i = 0; i < count; ++i, src += 56, dst += 32) {
		if (memcmp(colors, src + 12, 8) != 0)
			return false;
		memcpy(dst, src, 12);
		memcpy(dst + 12, src + 44, 12);
		memcpy(dst + 24, src + 20, 8);
	}
	return true;
}

// One run of adjacent strips with identical state and transform. Compile into
// temporary cacheable storage, then upload once to an immutable geometry page.
// The compact index space reserves 0xffff for hardware primitive restart.
typedef struct {
	uint8_t *vertices, *colors;
	uint16_t *indices;
	uint32_t capacity, indexCapacity;
	uint32_t count, elements, cull;
	float lo[3], hi[3];
	bool varyingColors;
	int transform;
	uint16_t slots[512];
} Mali7Mesh;

static inline bool mali7_mesh_begin(Mali7Mesh *mesh, void *vertices, void *colors,
		uint16_t *indices, uint32_t capacity, uint32_t indexCapacity, uint32_t cull)
{
	if (!vertices || !colors || !indices || capacity < 3 || capacity > 65535
			|| indexCapacity < 3 || indexCapacity > UINT32_MAX / 2 || cull > 3)
		return false;
	mesh->vertices = (uint8_t *)vertices;
	mesh->colors = (uint8_t *)colors;
	mesh->indices = indices;
	mesh->capacity = capacity;
	mesh->indexCapacity = indexCapacity;
	mesh->count = mesh->elements = 0;
	mesh->cull = cull;
	mesh->varyingColors = false;
	mesh->transform = -1;
	memset(mesh->slots, 0xff, sizeof mesh->slots);
	return true;
}

static inline bool mali7_mesh_strip(Mali7Mesh *m, const void *vertices,
		uint32_t n, uint32_t cull)
{
	if (!vertices || n < 3 || n > m->capacity - m->count || cull > 3
			|| cull != m->cull)
		return false;
	if (n + (m->elements != 0) > m->indexCapacity - m->elements)
		return false;
	if (m->elements)
		m->indices[m->elements++] = UINT16_MAX;
	const uint8_t *p = (const uint8_t *)vertices;
	for (uint32_t i = 0; i < n; ++i, p += 56) {
		uint32_t xyz[3];
		memcpy(xyz, p, sizeof xyz);
		uint32_t hash = (xyz[0] * 73856093u ^ xyz[1] * 19349663u ^ xyz[2] * 83492791u) >> 23;
		uint16_t idx = m->slots[hash];
		const float slot = (float)m->transform;
		const uint32_t offset = idx * 32u;
		if (idx == UINT16_MAX || memcmp(m->vertices + offset, p, 12)
				|| (m->transform >= 0 ? memcmp(m->vertices + offset + 12, &slot, 4)
						: memcmp(m->vertices + offset + 12, p + 44, 12))
				|| memcmp(m->vertices + offset + 24, p + 20, 8)
				|| memcmp(m->colors + idx * 8u, p + 12, 8)) {
			idx = (uint16_t)m->count++;
			m->slots[hash] = idx;
			uint8_t *dst = m->vertices + idx * 32u;
			memcpy(dst, p, 12);
			memcpy(dst + 12, p + 44, 12);
			if (m->transform >= 0)
				memcpy(dst + 12, &slot, 4);
			memcpy(dst + 24, p + 20, 8);
			memcpy(m->colors + idx * 8u, p + 12, 8);
			m->varyingColors |= memcmp(m->colors, p + 12, 8) != 0;
			float pos[3];
			memcpy(pos, p, sizeof pos);
			for (unsigned j = 0; j < 3; ++j) {
				if (!idx || pos[j] < m->lo[j])
					m->lo[j] = pos[j];
				if (!idx || pos[j] > m->hi[j])
					m->hi[j] = pos[j];
			}
		}
		m->indices[m->elements++] = idx;
	}
	return true;
}
