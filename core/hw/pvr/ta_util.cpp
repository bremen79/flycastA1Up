// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
#include "cabinet.h"
/*
	Copyright 2022 flyinghead

	This file is part of Flycast.

    Flycast is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 2 of the License, or
    (at your option) any later version.

    Flycast is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with Flycast.  If not, see <https://www.gnu.org/licenses/>.
 */
#include "ta_ctx.h"
#include "hw/pvr/shared_geometry.h"
#include "pvr_mem.h"
#include "cfg/option.h"
#include "strip_depth.h"
#ifdef FLYCAST_MALI_G52
#include "rend/mali/compact_vertex.h"
#endif
#include <algorithm>
#include <limits>
#include <cstring>
#include <glm/glm.hpp>
#include <glm/gtc/type_ptr.hpp>

//
// Check if a vertex has NaN or huge x,y,z values
//
static bool is_vertex_inf(const Vertex& vtx)
{
	// manic panic ghosts needs 1.0e25f for x and y
	return std::isnan(vtx.x) || fabsf(vtx.x) > 1e25f
			|| std::isnan(vtx.y) || fabsf(vtx.y) > 1e25f
			|| std::isnan(vtx.z) || vtx.z > 3.4e37f;
}

struct IndexTrig
{
	// Each strip triangle uses three consecutive vertices. Only the order
	// of the first two varies. ARM32 vertex indices leave the high bit free.
	static constexpr u32 Reversed = 1u << 31;

	IndexTrig() = default;
	IndexTrig(u32 pid, u32 last, bool reversed)
		: lastAndWinding(last | (reversed ? Reversed : 0)), pid(pid), z(0) {}

	u32 lastAndWinding;
	u32 pid;
	f32 z;
};
static_assert(sizeof(IndexTrig) == 12);

static bool operator<(const IndexTrig& left, const IndexTrig& right)
{
	return left.z < right.z;
}

static float getProjectedZ(const Vertex *v, const float *mat, const float *proj, glm::vec2 *screen)
{
	const float z = mat[2] * v->x + mat[6] * v->y + mat[10] * v->z + mat[14];
	const float inv = -1.f / z;
	if (screen)
	{
		const float x = mat[0] * v->x + mat[4] * v->y + mat[8] * v->z + mat[12];
		const float y = mat[1] * v->x + mat[5] * v->y + mat[9] * v->z + mat[13];
		*screen = z < -0.001f ? glm::vec2(proj[0] * x * inv - proj[8], proj[5] * y * inv - proj[9])
				: glm::vec2(1.e9f);
	}
	return inv;
}

// The common case is finite, nonnegative depth. Its IEEE 754 bit pattern
// sorts in numeric order. Keep equal-depth items in submission order.
template<typename Item>
static void sortDepth(std::vector<Item>& list, size_t radixThreshold = 1024)
{
	if (list.size() < radixThreshold || !std::numeric_limits<float>::is_iec559)
		return std::stable_sort(list.begin(), list.end());

	auto key = [](const Item& item) {
		u32 bits;
		memcpy(&bits, &item.z, sizeof(bits));
		return bits;
	};
	u32 counts[4][256] = {};
	u32 varying = 0;
	const u32 first = key(list.front());
	for (const auto& tri : list)
	{
		const u32 bits = key(tri);
		if (bits >= 0x7f800000u)
			return std::stable_sort(list.begin(), list.end());
		varying |= bits ^ first;
		for (unsigned byte = 0; byte < 4; ++byte)
			++counts[byte][(bits >> (8 * byte)) & 255];
	}
	static thread_local std::vector<Item> scratch;
	for (unsigned byte = 0; byte < 4; ++byte)
	{
		const unsigned shift = byte * 8;
		if (((varying >> shift) & 255) == 0)
			continue;
		u32 offset = 0;
		for (u32& count : counts[byte])
		{
			const u32 size = count;
			count = offset;
			offset += size;
		}
		scratch.resize(list.size());
		for (const auto& tri : list)
			scratch[counts[byte][(key(tri) >> shift) & 255]++] = tri;
		list.swap(scratch);
	}
}

void sortTriangles(rend_context& ctx, RenderPass& pass, const RenderPass& previousPass)
{
	int first = previousPass.tr_count;
	int count = pass.tr_count - first;
	if (count == 0)
		return;

	const PolyParam * const pp_base = &ctx.global_param_tr[first];
	const PolyParam * const pp_end = pp_base + count;

	//make lists of all triangles, with their pid and vid
	static std::vector<IndexTrig> triangleList;

	int vtx_count = ctx.verts.size() - pp_base->first;
	triangleList.reserve(vtx_count);
	triangleList.clear();

	// Vulkan tests the same triangles against the final viewport after
	// sorting. Share the divide, but keep every triangle in the sort so
	// that draw boundaries and the provoking vertex stay unchanged.
#ifdef __ANDROID__
	if (settings.platform.isNaomi2() && !ctx.isRTT && ctx.render_passes.size() == 1
			&& shared_geometry::supportsStrips() && vtx_count > 1024)
	{
		ctx.projectedFirst = pp_base->first;
		ctx.projected.resize(vtx_count);
	}
#endif

	for (const PolyParam *pp = pp_base; pp != pp_end; pp++)
	{
		if (pp->count < 3)
			continue;

		const Vertex *v0 = &ctx.verts[pp->first];
		const Vertex *v1 = &ctx.verts[pp->first + 1];

		if (pp->isNaomi2())
		{
			const float *mv = ctx.matrices[pp->mvMatrix].mat;
			const float *proj = nullptr;
			glm::vec2 *screen = nullptr;
			if (pp->first - ctx.projectedFirst < ctx.projected.size())
			{
				proj = ctx.matrices[pp->projMatrix].mat;
				screen = &ctx.projected[pp->first - ctx.projectedFirst];
			}
			float z0 = getProjectedZ(v0, mv, proj, screen);
			float z1 = getProjectedZ(v1, mv, proj, screen ? screen + 1 : nullptr);
			// ELAN joins strips with repeated vertices. Reuse the shared
			// edge test and advance parity and depth even across a join.
			auto same = [](const Vertex& a, const Vertex& b) {
				return a.x == b.x && a.y == b.y && a.z == b.z;
			};
			bool repeated = same(*v0, *v1);
			for (u32 i = 2; i < pp->count; ++i)
			{
				const float z2 = getProjectedZ(v0 + i, mv, proj, screen ? screen + i : nullptr);
				const bool nextRepeated = same(v0[i - 1], v0[i]);
				if (!repeated && !nextRepeated && !same(v0[i - 2], v0[i]))
				{
					triangleList.emplace_back((u32)(pp - pp_base), pp->first + i, (i & 1) != 0);
					triangleList.back().z = std::min(z0, std::min(z1, z2));
				}
				repeated = nextRepeated;
				z0 = z1;
				z1 = z2;
			}
			continue;
		}
		if (is_vertex_inf(*v0))
			v0 = nullptr;
		if (is_vertex_inf(*v1))
			v1 = nullptr;
		for (u32 i = 2; i < pp->count; i++)
		{
			const Vertex *v2 = &ctx.verts[pp->first + i];
			if (is_vertex_inf(*v2))
				v2 = nullptr;
			if (v0 != nullptr && v1 != nullptr && v2 != nullptr)
			{
				triangleList.emplace_back((u32)(pp - pp_base), pp->first + i, (i & 1) != 0);
				triangleList.back().z = std::min(std::min(v0->z, v1->z), v2->z);
			}
			if (i & 1)
				v1 = v2;
			else
				v0 = v2;
		}
	}

	//sort them
	CAB_ADD(triangles, triangleList.size());
	{
		CAB_TIME(sortUs);
		sortDepth(triangleList);
	}

	//Merge pids/draw cmds if two different pids are actually equal
	for (size_t k = 1; k < triangleList.size(); k++)
		if (triangleList[k].pid != triangleList[k - 1].pid)
		{
			const PolyParam& curPoly = pp_base[triangleList[k].pid];
			const PolyParam& prevPoly = pp_base[triangleList[k - 1].pid];
			if (curPoly.equivalentIgnoreCullingDirection(prevPoly)
					&& (curPoly.isp.CullMode < 2 || curPoly.isp.CullMode == prevPoly.isp.CullMode
						|| (curPoly.isNaomi2() && prevPoly.isp.CullMode >= 2)))
			{
				// Reverse winding to match the preceding batch. The last vertex
				// still supplies the flat color.
				if (curPoly.isp.CullMode >= 2 && curPoly.isp.CullMode != prevPoly.isp.CullMode)
					triangleList[k].lastAndWinding ^= IndexTrig::Reversed;
				triangleList[k].pid = triangleList[k - 1].pid;
			}
		}

	//re-assemble them into drawing commands

	int idx = -1;
	int idxSize = ctx.idx.size();
	ctx.idx.resize(idxSize + triangleList.size() * 3);

	for (size_t i = 0; i < triangleList.size(); i++)
	{
		int pid = triangleList[i].pid;
		const u32 code = triangleList[i].lastAndWinding;
		const u32 lastVertex = code & ~IndexTrig::Reversed;
		const u32 flip = code >> 31;
		auto *out = ctx.idx.data() + idxSize + i * 3;
		out[0] = lastVertex - 2 + flip;
		out[1] = lastVertex - 1 - flip;
		out[2] = lastVertex;

		if (idx != pid)
		{
			SortedTriangle cur = { (u32)(&pp_base[pid] - &ctx.global_param_tr[0]), (u32)(idxSize + i * 3), 0 };

			if (idx != -1)
			{
				SortedTriangle& last = ctx.sortedTriangles.back();
				last.count = cur.first - last.first;
			}

			ctx.sortedTriangles.push_back(cur);
			idx = pid;
		}
	}

	if (!triangleList.empty())
	{
		SortedTriangle& last = ctx.sortedTriangles.back();
		last.count = idxSize + triangleList.size() * 3 - last.first;
	}
	else
	{
		// Add a dummy one to signal we're using sorted triangles
		ctx.sortedTriangles.push_back({ (u32)(&pp_base[0] - &ctx.global_param_tr[0]), 0, 0});
	}
	pass.sorted_tr_count = ctx.sortedTriangles.size();

#if PRINT_SORT_STATS
	printf("Reassembled into %d from %d\n", (int)ctx.sortedTriangles.size(), pp_end - pp_base);
#endif
}

static bool operator<(const PolyParam& left, const PolyParam& right)
{
	return left.zvZ < right.zvZ;
}

#ifdef __ANDROID__
struct DepthIndex
{
	u32 index;
	float z;

	bool operator<(const DepthIndex& other) const { return z < other.z; }
};

static void sortStripDepths(PolyParam *first, PolyParam *end)
{
	constexpr size_t threshold = 128;
	const size_t count = end - first;
	if (count < threshold)
		return std::stable_sort(first, end);

	// Keep the large material and transform records in place during the
	// stable radix passes. Gather them once using the original strip indices.
	static thread_local std::vector<DepthIndex> order;
	static thread_local std::vector<PolyParam> sorted;
	order.resize(count);
	for (u32 i = 0; i < count; ++i)
	{
		if (!std::isfinite(first[i].zvZ))
			return std::stable_sort(first, end);
		order[i] = { i, first[i].zvZ };
	}
	sortDepth(order, threshold);
	sorted.resize(count);
	for (size_t i = 0; i < count; ++i)
		sorted[i] = first[order[i].index];
	std::copy(sorted.begin(), sorted.end(), first);
}
#endif

void sortPolyParams(std::vector<PolyParam>& polys, int first, int end, rend_context& ctx)
{
	if (end - first <= 1)
		return;

	PolyParam * const pp_end = polys.data() + end;

	for (PolyParam *pp = &polys[first]; pp != pp_end; pp++)
	{
		if (pp->count < 3)
		{
			if (pp->resident.count)
				continue;
			pp->zvZ = 0;
		}
		else
		{
			Vertex *vtx = &ctx.verts[pp->first];
			Vertex *vtx_end = vtx + pp->count;

			if (pp->isNaomi2())
			{
				// ELAN supplied the sort key for an unclipped strip.
				if (pp->zvZ > 0)
					continue;
				glm::mat4 mvMat = glm::make_mat4(ctx.matrices[pp->mvMatrix].mat);
				glm::vec3 min{ 1e38f, 1e38f, 1e38f };
				glm::vec3 max{ -1e38f, -1e38f, -1e38f };
				while (vtx != vtx_end)
				{
					glm::vec3 pos{ vtx->x, vtx->y, vtx->z };
					min = glm::min(min, pos);
					max = glm::max(max, pos);
					vtx++;
				}
				pp->zvZ = naomi2StripDepth(min, max, mvMat);
			}
			else
			{
				u32 zv = 0xFFFFFFFF;
				while (vtx != vtx_end)
				{
					zv = std::min(zv, (u32&)vtx->z);
					vtx++;
				}

				pp->zvZ = (f32&)zv;
			}
		}
	}

	if (std::is_sorted(&polys[first], pp_end))
		return;
#ifdef __ANDROID__
	sortStripDepths(&polys[first], pp_end);
#else
	std::stable_sort(&polys[first], pp_end);
#endif
}

void getRegionTileAddrAndSize(u32& address, u32& size)
{
	address = REGION_BASE;
	const bool type1_tile = ((FPU_PARAM_CFG >> 21) & 1) == 0;
	size = (type1_tile ? 5 : 6) * 4;
	bool empty_first_region = true;
	for (int i = type1_tile ? 4 : 5; i > 0; i--)
		if ((pvr_read32p<u32>(address + i * 4) & 0x80000000) == 0)
		{
			empty_first_region = false;
			break;
		}
	if (empty_first_region)
		address += size;
	RegionArrayTile tile;
	tile.full = pvr_read32p<u32>(address);
	if (tile.PreSort)
		// Windows CE weirdness
		size = 6 * 4;
}

int getTAContextAddresses(u32 *addresses)
{
	u32 addr;
	u32 tile_size;
	getRegionTileAddrAndSize(addr, tile_size);

	RegionArrayTile tile;
	tile.full = pvr_read32p<u32>(addr);
	u32 x = tile.X;
	u32 y = tile.Y;
	u32 count = 0;
	do {
		tile.full = pvr_read32p<u32>(addr);
		if (tile.X != x || tile.Y != y)
			break;
		// Try the opaque pointer
		u32 opbAddr = pvr_read32p<u32>(addr + 4);
		if (opbAddr & 0x80000000)
		{
			// Try the translucent pointer
			opbAddr = pvr_read32p<u32>(addr + 12);
			if (opbAddr & 0x80000000)
			{
				// Try the punch-through pointer
				if (tile_size >= 24)
					opbAddr = pvr_read32p<u32>(addr + 20);
				if (opbAddr & 0x80000000)
				{
					INFO_LOG(PVR, "Can't find any non-null OPB for pass %d", count);
					break;
				}
			}
		}
		addresses[count++] = pvr_read32p<u32>(opbAddr);
		addr += tile_size;
	} while (!tile.LastRegion && count < MAX_PASSES);

	return count;
}

void fix_texture_bleeding(const std::vector<PolyParam>& polys, int first, int end, rend_context& ctx)
{
	auto pp_end = polys.begin() + end;
	for (auto pp = polys.begin() + first; pp != pp_end; ++pp)
	{
		if (!pp->pcw.Texture || pp->count < 3 || pp->isNaomi2())
			continue;
		// Find polygons that are facing the camera (constant z)
		// and only use 0 and 1 for U and V (some tolerance around 1 for SA2)
		// then apply a half-pixel correction on U and V.
		const u32 last = pp->first + pp->count;
		bool need_fixing = true;
		float z = 0.f;
		for (u32 idx = pp->first; idx < last && need_fixing; idx++)
		{
			Vertex& vtx = ctx.verts[idx];

			if (vtx.u != 0.f && (vtx.u <= 0.995f || vtx.u > 1.f))
				need_fixing = false;
			else if (vtx.v != 0.f && (vtx.v <= 0.995f || vtx.v > 1.f))
				need_fixing = false;
			else if (idx == pp->first)
				z = vtx.z;
			else if (z != vtx.z)
				need_fixing = false;
		}
		if (!need_fixing)
			continue;
		u32 tex_width = 8 << pp->tsp.TexU;
		u32 tex_height = 8 << pp->tsp.TexV;
		for (u32 idx = pp->first; idx < last; idx++)
		{
			Vertex& vtx = ctx.verts[idx];
			if (vtx.u > 0.995f)
				vtx.u = 1.f;
			vtx.u = (0.5f + vtx.u * (tex_width - 1)) / tex_width;
			if (vtx.v > 0.995f)
				vtx.v = 1.f;
			vtx.v = (0.5f + vtx.v * (tex_height - 1)) / tex_height;
		}
	}
}

#ifdef __ANDROID__
// Sort within one translucent strip. The original depth key still determines
// its position relative to other strips. Preserve ties, winding and the last
// (provoking) vertex when replacing the strip with independent triangles.
static bool sortWithinStrip(rend_context& ctx, PolyParam& poly, bool reverse)
{
	if (size_t(poly.mvMatrix) >= ctx.matrices.size() || poly.first > ctx.verts.size()
			|| poly.count > ctx.verts.size() - poly.first)
		return false;

	const Vertex *v = ctx.verts.data() + poly.first;
	const float *m = ctx.matrices[poly.mvMatrix].mat;
	auto samePosition = [](const Vertex& a, const Vertex& b) {
		return a.x == b.x && a.y == b.y && a.z == b.z;
	};
	static std::vector<DepthIndex> triangles;
	triangles.clear();
	triangles.reserve(poly.count);
	float a = getProjectedZ(v, m, nullptr, nullptr);
	float b = getProjectedZ(v + 1, m, nullptr, nullptr);
	if (!std::isfinite(a) || !std::isfinite(b))
		return false;
	bool duplicate = samePosition(v[0], v[1]);
	for (u32 i = 2; i < poly.count; ++i)
	{
		const float c = getProjectedZ(v + i, m, nullptr, nullptr);
		if (!std::isfinite(c))
			return false;
		const bool adjacent = samePosition(v[i-1], v[i]);
		if (!duplicate && !adjacent && !samePosition(v[i-2], v[i]))
			triangles.push_back({i, std::min(a, std::min(b, c))});
		duplicate = adjacent;
		a = b;
		b = c;
	}
	if (std::is_sorted(triangles.begin(), triangles.end()))
		return false;

	sortDepth(triangles, 64);
	const u32 base = poly.first;
	poly.first = ctx.idx.size();
	poly.count = u32(triangles.size() * 3);
	poly.localTriangles = true;
	ctx.idx.resize(poly.first + poly.count);
	u32 *dst = ctx.idx.data() + poly.first;
	for (const auto& tri : triangles)
	{
		const u32 last = base + tri.index;
		const u32 flip = (tri.index & 1) ^ reverse;
		*dst++ = last - 2 + flip;
		*dst++ = last - 1 - flip;
		*dst++ = last;
	}
	return true;
}
#endif

//
// Create the vertex index, eliminating invalid vertices and merging strips when possible.
// Use primitive restart when merging strips.
//
void makePrimRestartIndex(std::vector<PolyParam>& polys, int first, int end, bool merge, rend_context& ctx)
{
	if (first >= (int)polys.size())
		return;
	PolyParam *last_poly = nullptr;
#ifdef __ANDROID__
	const PolyParam *previousClip = nullptr;
	// Bound CPU work across the entire pass. Small strips rarely benefit
	// and large ones can stall the render thread even on their own.
	u32 sortBudget = 0;
	if (&polys == &ctx.global_param_tr && !ctx.isRTT && ctx.render_passes.size() == 1
			&& ctx.render_passes.front().autosort && settings.platform.isNaomi2()
			&& shared_geometry::supportsStrips() && shared_geometry::perStrip()
			&& !shared_geometry::fastGeometry() && !settings.network.online && !config::GGPOEnable)
		sortBudget = 4096;
#endif
	const PolyParam *end_poly = polys.data() + end;
	for (PolyParam *poly = &polys[first]; poly != end_poly; poly++)
	{
		bool dupe_next_vtx = false;
#ifdef __ANDROID__
		// Clipped strips live in a separate buffer, but their winding must
		// still follow the draw that would have started the merged strip.
		// Keep this state local to the current render pass and polygon list.
		const bool clipped = poly->resident.count && poly->resident.firstIndex != ~0u
				&& poly->resident.firstIndex >= elan::StripArena::capacity;
		if (clipped || previousClip)
		{
			const PolyParam *head = previousClip ? previousClip : last_poly;
			if (merge && head && (previousClip || head->count) && (clipped || poly->count)
					&& poly->isp.CullMode >= 2 && poly->isp.CullMode != head->isp.CullMode
					&& poly->equivalentIgnoreCullingDirection(*head))
			{
				dupe_next_vtx = true;
				poly->isp.CullMode = head->isp.CullMode;
			}
			if (clipped)
			{
				if (dupe_next_vtx)
					++poly->resident.count;
				else
					++poly->resident.firstIndex;
			}
			previousClip = clipped ? poly : nullptr;
		}
#endif
		if (poly->resident.count)
		{
			last_poly = nullptr;
			continue;
		}
#ifdef __ANDROID__
		// Opaque worker strips already use absolute 32-bit indices and
		// primitive restart. Only nonmergeable draws enter this path.
		if (poly->count && poly->resident.firstIndex != ~0u)
		{
			verify(&polys == &ctx.global_param_op && !dupe_next_vtx
					&& poly->first == poly->resident.firstIndex
					&& size_t(poly->first) + poly->count <= ctx.idx.size());
			poly->resident.firstIndex = ~0u;
			last_poly = nullptr;
			continue;
		}
		// Only standard source-alpha blending, where overlap order is visible.
		if (poly->count <= sortBudget && localSortCandidate(*poly, poly->count))
		{
			sortBudget -= poly->count;
			if (sortWithinStrip(ctx, *poly, dupe_next_vtx))
			{
				last_poly = nullptr;
				continue;
			}
		}
#endif
		const bool join = merge && last_poly && last_poly->count && poly->equivalentIgnoreCullingDirection(*last_poly);
#ifdef FLYCAST_MALI_G52
		// Consecutive immutable TA strips already encode every restart.
		// Leave parity-changing joins and non-contiguous packets indexed.
		if (!join && !dupe_next_vtx && merge && mali::activePacketStream && mali::activePacketStream->raw
				&& (poly->first & mali::CompactBit) && poly->boundedStrip
				&& poly->count >= 3 && poly->count <= 65535 && poly->pcw.Gouraud)
		{
			PolyParam *stop = poly + 1;
			u32 n = poly->count;
			bool linear = true;
			for (; stop != end_poly && stop->equivalentIgnoreCullingDirection(*poly); ++stop)
			{
				if (!stop->boundedStrip || stop->first != poly->first + n || stop->count < 3 ||
				    stop->count > 65535 - n || (stop->isp.CullMode >= 2 && stop->isp.CullMode != poly->isp.CullMode))
				{
					linear = false;
					break;
				}
				n += stop->count;
			}
			if (linear)
			{
				for (auto *q = poly + 1; q != stop; ++q) q->count = 0;
				poly->count = n;
				poly = stop - 1;
				last_poly = nullptr;
				continue;
			}
		}
#endif
#ifdef __ANDROID__
		// Preserve both sides of a merge. Flat shading also needs indices
		// for the provoking vertex fixup on devices without the extension.
		if (!join && !dupe_next_vtx && poly->isNaomi2() && poly->pcw.Gouraud && poly->count >= 3
				&& shared_geometry::supportsStrips()
				&& (!merge || poly + 1 == end_poly || !(poly + 1)->equivalentIgnoreCullingDirection(*poly)))
		{
			poly->linearStrip = true;
			last_poly = nullptr;
			continue;
		}
#endif
		int first_index;
		if (join)
		{
			ctx.idx.push_back(~0);
			dupe_next_vtx = poly->isp.CullMode >= 2 && poly->isp.CullMode != last_poly->isp.CullMode;
			first_index = last_poly->first;
		}
		else
		{
			last_poly = poly;
			first_index = ctx.idx.size();
		}
		if (poly->boundedStrip && poly->count)
		{
#ifdef FLYCAST_MALI_G52
			if (mali::activePacketStream && mali::activePacketStream->raw && (poly->first & mali::CompactBit))
			{
				const auto *packet = mali::activePacketStream->raw + (poly->first & ~mali::CompactBit) * 32;
				bool boundary = true;
				for (u32 i = 0; i < poly->count; ++i) {
					if (boundary) {
						if (i) ctx.idx.push_back(~0u);
						if (dupe_next_vtx) ctx.idx.push_back(poly->first + i);
					}
					ctx.idx.push_back(poly->first + i);
					boundary = (packet[i * 32 + 3] & 16) != 0;
				}
			}
			else
#endif
			{
				if (dupe_next_vtx)
					ctx.idx.push_back(poly->first);
				for (u32 i = 0; i < poly->count; ++i) ctx.idx.push_back(poly->first + i);
			}
		}
		else
		{
#if defined(FLYCAST_MALI_G52)
			// Warm the vertex stream before the strip validity checks.
			if (!poly->isNaomi2() && size_t(poly->first) + 12 < ctx.verts.size())
				for (u32 j = 0; j < poly->count && j + 12 < ctx.verts.size() - poly->first; ++j)
					__builtin_prefetch(&ctx.verts[poly->first + j + 12], 0, 0);
#endif
			int last_good_vtx = -1;
			for (u32 i = 0; i < poly->count; i++)
			{
				const Vertex& vtx = ctx.verts[poly->first + i];
				if (!poly->isNaomi2() && is_vertex_inf(vtx))
				{
					bool odd = i & 1;
					while (i < poly->count - 1)
					{
						odd = !odd;
						const Vertex& next_vtx = ctx.verts[poly->first + i + 1];
						if (!is_vertex_inf(next_vtx))
						{
							if (poly->count - (i + 1) < 3)
								// skip remaining incomplete triangle
								i = poly->count - 1;
							else
							{
								if (last_good_vtx >= 0)
									// reset the strip
									ctx.idx.push_back(~0);
								if (odd && poly->isp.CullMode >= 2)
									// repeat next vertex to get culling right
									dupe_next_vtx = true;
							}
							break;
						}
						i++;
					}
				}
				else
				{
					last_good_vtx = poly->first + i;
					if (dupe_next_vtx)
					{
						ctx.idx.push_back(last_good_vtx);
						dupe_next_vtx = false;
					}
					ctx.idx.push_back(last_good_vtx);
				}
			}
		}
		if (last_poly == poly)
		{
			poly->first = first_index;
			poly->count = ctx.idx.size() - first_index;
		}
		else
		{
			last_poly->count = ctx.idx.size() - last_poly->first;
			poly->count = 0;
		}
	}
}

//
// Create the vertex index, eliminating invalid vertices and merging strips when possible.
// Use degenerate triangles to link strips.
//
void makeIndex(std::vector<PolyParam>& polys, int first, int end, bool merge, rend_context& ctx)
{
	if (first >= (int)polys.size())
		return;
	PolyParam *last_poly = nullptr;
	const PolyParam *end_poly = polys.data() + end;
	bool cullingReversed = false;
	for (PolyParam *poly = &polys[first]; poly != end_poly; poly++)
	{
		int first_index;
		bool dupe_next_vtx = false;
		if (merge
				&& last_poly != nullptr
				&& last_poly->count != 0
				&& poly->equivalentIgnoreCullingDirection(*last_poly))
		{
			const u32 last_vtx = ctx.idx[last_poly->first + last_poly->count - 1];
			ctx.idx.push_back(last_vtx);
			if (poly->isp.CullMode < 2 || poly->isp.CullMode == last_poly->isp.CullMode)
			{
				if (cullingReversed)
					ctx.idx.push_back(last_vtx);
				cullingReversed = false;
			}
			else
			{
				if (!cullingReversed)
					ctx.idx.push_back(last_vtx);
				cullingReversed = true;
			}
			dupe_next_vtx = true;
			first_index = last_poly->first;
		}
		else
		{
			last_poly = poly;
			first_index = ctx.idx.size();
			cullingReversed = false;
		}
		int last_good_vtx = -1;
		for (u32 i = 0; i < poly->count; i++)
		{
			const Vertex& vtx = ctx.verts[poly->first + i];
			if (!poly->isNaomi2() && is_vertex_inf(vtx))
			{
				while (i < poly->count - 1)
				{
					const Vertex& next_vtx = ctx.verts[poly->first + i + 1];
					if (!is_vertex_inf(next_vtx))
					{
						// repeat last and next vertices to link strips
						if (last_good_vtx >= 0)
						{
							verify(!dupe_next_vtx);
							ctx.idx.push_back(last_good_vtx);
							dupe_next_vtx = true;
						}
						break;
					}
					i++;
				}
			}
			else
			{
				last_good_vtx = poly->first + i;
				if (dupe_next_vtx)
				{
					ctx.idx.push_back(last_good_vtx);
					dupe_next_vtx = false;
				}
				const u32 count = ctx.idx.size() - first_index;
				if (((i ^ count) & 1) ^ cullingReversed)
					ctx.idx.push_back(last_good_vtx);
				ctx.idx.push_back(last_good_vtx);
			}
		}
		if (last_poly == poly)
		{
			poly->first = first_index;
			poly->count = ctx.idx.size() - first_index;
		}
		else
		{
			last_poly->count = ctx.idx.size() - last_poly->first;
			poly->count = 0;
		}
	}
}

