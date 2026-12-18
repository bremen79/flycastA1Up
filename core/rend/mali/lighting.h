// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

// Eye-space enclosure of a finite object-space box under an affine model matrix.
// Include transform rounding, particularly on meshes far from their own origin.
typedef struct {
	float center[3], radius;
} Mali7Sphere;

static inline bool mali7_bound(Mali7Sphere *out, const float lo[3], const float hi[3],
		const float mv[16])
{
	float r2 = 0;
	for (unsigned j = 0; j < 3; ++j) {
		float center = mv[12 + j], extent = 0, scale = fabsf(center);
		for (unsigned i = 0; i < 3; ++i) {
			const float m = mv[4 * i + j];
			if (!(hi[i] >= lo[i]))
				return false;
			center += (lo[i] + hi[i]) * 0.5f * m;
			extent += (hi[i] - lo[i]) * 0.5f * fabsf(m);
			scale += (fabsf(lo[i]) + fabsf(hi[i])) * fabsf(m);
		}
		if (!(scale < 1e12f))
			return false;
		extent += 0.0001f + scale * 0.00001f;
		out->center[j] = center;
		r2 += extent * extent;
	}
	out->radius = sqrtf(r2);
	return true;
}

// For validated, finite NAOMI 2 spotlights only. Both attenuation functions
// must be enabled. An inconclusive result always keeps the light.
static inline bool mali7_spot_misses(const Mali7Sphere *box, const float position[3],
		const float direction[3], float distA, float distB, float angleA, float angleB,
		bool inverseDistance)
{
	float dot = 0, len2 = 0, norm2 = 0;
	for (unsigned i = 0; i < 3; ++i) {
		const float delta = position[i] - box->center[i];
		dot += delta * direction[i];
		len2 += delta * delta;
		norm2 += direction[i] * direction[i];
	}
	if (!(len2 < 1e24f && norm2 <= 4.0f && angleB <= 0.0f))
		return false;
	const float len = sqrtf(len2);
	const float radius = box->radius + 0.00002f * len;
	if (!(len > radius))
		return false;
	if (inverseDistance ? distB >= 0 : distB <= 0) {
		const float nearDistance = len - radius;
		const float distanceTerm = inverseDistance ? 1.f / nearDistance : nearDistance;
		if (distA + distB * distanceTerm < -0.0005f * (1.f + fabsf(distA)))
			return true;
	}
	// The visible sphere spans angle asin(radius / len) about the center.
	// Bound the largest dot product over that cone, including its interior.
	const float axis = dot / len;
	const float s = radius / len;
	const float c = sqrtf(1.f - s * s);
	const float norm = sqrtf(norm2);
	float upper = norm;
	if (axis < norm * c) {
		const float side = sqrtf(fmaxf(0.f, norm2 - axis * axis) + 0.00001f);
		upper = axis * c + side * s;
	}
	upper = fmaxf(0.f, upper + 0.0002f);
	return angleA + angleB * (1.f - upper) < -0.0005f * (1.f + fabsf(angleA));
}
