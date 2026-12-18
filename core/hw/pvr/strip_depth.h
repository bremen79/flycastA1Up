// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include "cfg/option.h"
#include "ta_ctx.h"
#include "shared_geometry.h"
#include <algorithm>
#include <cmath>

// Both ELAN and the post-clip sort must use the same representative depth.
// A strip's far edge can sort the entire surface behind overlapping geometry.
// Use the midpoint of its view-space bounds when they lie in front of the eye.
inline float naomi2StripDepth(float minZ, float maxZ)
{
#ifdef __ANDROID__
	if (shared_geometry::perStrip() && !shared_geometry::fastGeometry() && shared_geometry::supportsStrips()
			&& !settings.network.online && !config::GGPOEnable && maxZ < 0 && std::isfinite(minZ))
		return -1.f / (minZ + (maxZ - minZ) * 0.5f);
#endif
	return -1.f / std::min(minZ, maxZ);
}

// Use the same transform for materialized strips and indexed clip results.
inline float naomi2StripDepth(glm::vec3 min, glm::vec3 max, const glm::mat4& mvMat)
{
	glm::vec4 center((min + max) / 2.f, 1);
	glm::vec4 extents(max - glm::vec3(center), 0);
	// transform
	center = mvMat * center;
	glm::vec3 extentX = mvMat * glm::vec4(extents.x, 0, 0, 0);
	glm::vec3 extentY = mvMat * glm::vec4(0, extents.y, 0, 0);
	glm::vec3 extentZ = mvMat * glm::vec4(0, 0, extents.z, 0);
	// new AA extents
	glm::vec3 newExtent = glm::abs(extentX) + glm::abs(extentY) + glm::abs(extentZ);

	min = glm::vec3(center) - newExtent;
	max = glm::vec3(center) + newExtent;

	// project
	return naomi2StripDepth(min.z, max.z);
}

#ifdef __ANDROID__
// A potential local sort still needs the CPU vertices, even if the pass
// ends up exhausting its sort budget before reaching this strip.
inline bool localSortCandidate(const PolyParam& poly, size_t count)
{
	return count >= 256 && count < 1024 && poly.isNaomi2() && poly.pcw.Gouraud
			&& poly.tsp.SrcInstr == 4 && poly.tsp.DstInstr == 5;
}
#endif
