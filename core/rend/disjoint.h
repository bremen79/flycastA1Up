// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include "hw/pvr/ta_ctx.h"
#include <glm/glm.hpp>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>
#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

// Merge only across disjoint screen regions. Sorting is unchanged at every
// covered pixel. Screen coordinates below precede the viewport scale/shift.
inline void batchDisjointNaomi2(rend_context& ctx, const glm::mat4& ndc)
{
	auto& draws = ctx.sortedTriangles;
	if (ctx.isRTT || draws.size() < 128 || ctx.render_passes.size() != 1 || !settings.platform.isNaomi2())
		return;
	// Invert the axis-aligned screen mapping used by wDivide. Leave two
	// source pixels of slack at clip edges. Rotated views skip this test.
	float left = -1e9f, right = 1e9f, top = -1e9f, bottom = 1e9f;
	if (ndc[0][1] == 0 && ndc[1][0] == 0 && ndc[2][0] == 0 && ndc[2][1] == 0 &&
			ndc[0][3] == 0 && ndc[1][3] == 0 && ndc[2][3] == 0 && ndc[3][3] == 1 &&
			ndc[0][0] != 0 && ndc[1][1] != 0)
	{
		const float x = -ndc[3][0] / ndc[0][0], y = -ndc[3][1] / ndc[1][1];
		const float w = std::abs(1.f / ndc[0][0]) + 2, h = std::abs(1.f / ndc[1][1]) + 2;
		left = x - w;
		right = x + w;
		top = y - h;
		bottom = y + h;
	}
	// Project onto both diagonals too. Separation on any axis proves
	// the two draws disjoint. The diagonal margin covers both axes.
	struct Box
	{
#ifdef __ARM_NEON
		// One lane per separating axis, in the same order as the scalar tests.
		float32x4_t lo = vdupq_n_f32(1e9f), hi = vdupq_n_f32(-1e9f);
		void add(float x, float y)
		{
			const float32x4_t point = { x, y, x + y, x - y };
			lo = vminq_f32(lo, point);
			hi = vmaxq_f32(hi, point);
		}
		bool overlaps(const Box& q) const
		{
			const float32x4_t margin = { 1.f, 1.f, 2.f, 2.f };
			const uint32x4_t separated = vorrq_u32(vcltq_f32(vaddq_f32(hi, margin), q.lo),
					vcltq_f32(vaddq_f32(q.hi, margin), lo));
			const auto mask = vorr_u32(vget_low_u32(separated), vget_high_u32(separated));
			return vget_lane_u64(vreinterpret_u64_u32(mask), 0) == 0;
		}
#else
		float l = 1e9f, t = 1e9f, r = -1e9f, b = -1e9f;
		float minSum = 1e9f, minDiff = 1e9f, maxSum = -1e9f, maxDiff = -1e9f;
		void add(float x, float y)
		{
			l = std::min(l, x);
			r = std::max(r, x);
			t = std::min(t, y);
			b = std::max(b, y);
			minSum = std::min(minSum, x + y);
			maxSum = std::max(maxSum, x + y);
			minDiff = std::min(minDiff, x - y);
			maxDiff = std::max(maxDiff, x - y);
		}
		bool overlaps(const Box& q) const
		{
			return !(r + 1 < q.l || q.r + 1 < l || b + 1 < q.t || q.b + 1 < t ||
					maxSum + 2 < q.minSum || q.maxSum + 2 < minSum ||
					maxDiff + 2 < q.minDiff || q.maxDiff + 2 < minDiff);
		}
#endif
	};
	struct Batch
	{
		u32 head, tail;
	};
	struct Scratch
	{
		std::vector<Batch> batches;
		std::vector<u32> next, indices;
		std::vector<Box> boxes;
	};
	static thread_local Scratch scratch;
	auto& batches = scratch.batches;
	auto& next = scratch.next;
	auto& indices = scratch.indices;
	auto& boxes = scratch.boxes;
	boxes.resize(draws.size());
	next.assign(draws.size(), ~0u);
	batches.clear();
	const auto& polys = ctx.global_param_tr;
	for (u32 i = 0; i < draws.size(); ++i)
	{
		auto& d = draws[i];
		const auto& p = polys[d.polyIndex];
		Box box;
		bool valid = p.isNaomi2() && d.count;
		if (valid)
		{
			const float* m = ctx.matrices[p.mvMatrix].mat;
			const float* proj = ctx.matrices[p.projMatrix].mat;
			// ELAN perspective projection has w = -z. Other matrices are barriers.
			valid = proj[11] == -1 && proj[15] == 0 && proj[3] == 0 && proj[7] == 0 && proj[1] == 0 &&
			        proj[4] == 0 && proj[12] == 0 && proj[13] == 0;
			u32 count = 0;
			for (u32 tri = d.first; tri < d.first + d.count; tri += 3)
			{
				float px[3], py[3];
				for (u32 k = tri; valid && k < tri + 3; ++k)
				{
					if (ctx.idx[k] - ctx.projectedFirst < ctx.projected.size())
					{
						const auto& point = ctx.projected[ctx.idx[k] - ctx.projectedFirst];
						valid = std::abs(point.x) < 16384 && std::abs(point.y) < 16384;
						px[k - tri] = point.x;
						py[k - tri] = point.y;
						continue;
					}
					const auto& v = ctx.verts[ctx.idx[k]];
					const float z = m[2] * v.x + m[6] * v.y + m[10] * v.z + m[14];
					const float x = m[0] * v.x + m[4] * v.y + m[8] * v.z + m[12];
					const float y = m[1] * v.x + m[5] * v.y + m[9] * v.z + m[13];
					const float inv = -1.f / z;
					float sx = proj[0] * x * inv - proj[8], sy = proj[5] * y * inv - proj[9];
					if (!(z < -0.001f && std::abs(sx) < 16384 && std::abs(sy) < 16384))
					{
						valid = false;
						break;
					}
					px[k - tri] = sx;
					py[k - tri] = sy;
				}
				if (valid)
				{
					if ((px[0] < left && px[1] < left && px[2] < left) ||
							(px[0] > right && px[1] > right && px[2] > right) ||
							(py[0] < top && py[1] < top && py[2] < top) ||
							(py[0] > bottom && py[1] > bottom && py[2] > bottom))
						continue;
					float x1 = px[1] - px[0], y1 = py[1] - py[0];
					float x2 = px[2] - px[0], y2 = py[2] - py[0];
					float area = x1 * y2 - x2 * y1;
					// Avoid deciding near-edge cases on the CPU. Mali uses a
					// positive-height viewport and counterclockwise front faces.
					float bias = 0.08f * (1 + std::abs(x1) + std::abs(x2) + std::abs(y1) + std::abs(y2));
					if ((p.isp.CullMode == 2 && area < -bias) || (p.isp.CullMode == 3 && area > bias))
						continue;
					for (int j = 0; j < 3; ++j)
						box.add(px[j], py[j]);
				}
				// Survivors either stay put or move by whole triangles.
				if (d.first + count != tri)
					memcpy(ctx.idx.data() + d.first + count, ctx.idx.data() + tri, 3 * sizeof(u32));
				count += 3;
			}
			d.count = count;
			if (!count)
				continue;
		}
		if (!valid)
		{
			// Cover every valid projection, including both diagonal axes.
			box.add(-1e9f, 0);
			box.add(1e9f, 0);
			box.add(0, -1e9f);
			box.add(0, 1e9f);
		}
		// A draw can move to an earlier compatible batch only if it
		// crosses no overlapping batch. Bound the scan even on long lists.
		boxes[i] = box;
		bool joined = false;
		int remaining = 96;
		for (int j = (int)batches.size() - 1; valid && j >= 0 && remaining > 0; --j)
		{
			auto& batch = batches[j];
			const auto& q = polys[draws[batch.head].polyIndex];
			if (d.polyIndex == draws[batch.head].polyIndex ||
			    (p.mvMatrix == q.mvMatrix && p.texture == q.texture && p.equivalentIgnoreCullingDirection(q)))
			{
				if (p.isp.CullMode >= 2 && p.isp.CullMode != q.isp.CullMode)
				{
					for (u32 k = d.first; k < d.first + d.count; k += 3)
						std::swap(ctx.idx[k], ctx.idx[k + 1]);
				}
				next[batch.tail] = i;
				batch.tail = i;
				joined = true;
				break;
			}
			// Test actual members so gaps between distant draws stay usable.
			for (u32 k = batch.head; k != ~0u && remaining > 0; k = next[k])
			{
				if (box.overlaps(boxes[k]))
					remaining = 0;
				else
					--remaining;
			}
		}
		if (!joined)
			batches.push_back({i, i});
	}
	// Keep a zero-count sentinel when everything was culled. The provoking
	// vertex pass uses it to distinguish sorted indices from strips.
	if (batches.empty())
	{
		draws.resize(1);
		ctx.render_passes.front().sorted_tr_count = 1;
		return;
	}
	const u32 first = draws.front().first;
	// Each surviving index appears at most once. Reuse the allocation
	// and write only the live prefix, without growing it for each draw.
	if (indices.size() < ctx.idx.size() - first)
		indices.resize(ctx.idx.size() - first);
	// Batch heads are in submission order, so rewriting the draw array
	// cannot overwrite an unread member of a later batch.
	u32 n = 0, used = 0;
	for (const auto& batch : batches)
	{
		auto out = draws[batch.head];
		out.first = first + used;
		for (u32 j = batch.head; j != ~0u; j = next[j])
		{
			const auto& d = draws[j];
			memcpy(indices.data() + used, ctx.idx.data() + d.first, d.count * sizeof(u32));
			used += d.count;
		}
		out.count = first + used - out.first;
		draws[n++] = out;
	}
	memcpy(ctx.idx.data() + first, indices.data(), used * sizeof(u32));
	draws.resize(n);
	ctx.render_passes.front().sorted_tr_count = n;
}
