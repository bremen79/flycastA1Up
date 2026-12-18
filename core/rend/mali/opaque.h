// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include "bifrost.h"
#include "job_manager.h"

#ifdef __cplusplus
extern "C" {
#endif

enum { MALI7_VOLUME = 47, MALI7_PALETTE = 60, MALI7_TA = 65, MALI7_SCREEN = 66, MALI7_ELAN = 67, MALI7_SCREEN_VOLUME = 68, MALI7_DIV_VOLUME = 69, MALI7_POINT4 = 70, MALI7_SUBTRACT = 71, MALI7_DIVIDED_DIR3 = 72,
	MALI7_DIVIDED_SPOT2 = 73, MALI7_DIVIDED_POINT4 = 74, MALI7_PROGRAMS = 75, MALI7_SHADER_BYTES = MALI7_PROGRAMS * 64,
	MALI7_MATERIAL_BYTES = 224, MALI7_LIGHT_BYTES = 1888, MALI7_PUSH_BYTES = 512 };

typedef struct {
	const float *viewport; // scale and translation, two vec4s
	const float *ndc;
	const void *model; // model, normal and projection followed by material flags
	const void *lights; // N2LightModel, std140
	const float *minimum, *maximum;
	bool alpha, screen, volume;
	const void *transforms;
	uint32_t transformCount;
	bool ta, general, divVolume, homogeneousAlpha, dividedOpaque;
} Mali7Material;

bool mali7_uses_offset(int id);
uint32_t mali7_crt_offset(void);
bool mali7_init_programs(Mali7Manager *jm, uint32_t arenaBytes);
bool mali7_setup_lit(uint32_t program, void *shaders, void *inputs, void *outputs, void *varyings);
// key must identify an immutable (model, lights, ndc, viewport) tuple within one pass.
// Zero disables re-use. Bounds may differ between draws.
typedef struct { uint32_t key, offset; int kernel; } Mali7Uniforms;
int mali7_bind_cached(const Mali7Material *material, void *push, uint32_t address,
		uint32_t key, Mali7Uniforms *cache, uint32_t *bytes);
// Returns the vertex state index, or -1 if this draw needs a different pipeline.
int mali7_bind_lights(const Mali7Material *material, void *push);

#ifdef __cplusplus
}
#endif
