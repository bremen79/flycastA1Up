// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
// SPDX-License-Identifier: GPL-2.0-or-later
#include "scene.h"
#include "cfg/option.h"
#include "stream.h"
#include <cstddef>
#include <algorithm>
#ifdef __ARM_NEON
#include <arm_neon.h>
#endif
#ifdef FC_JM_TRACE
#include <android/log.h>
#define DIAG(...) __android_log_print(ANDROID_LOG_INFO,"FCProbe",__VA_ARGS__)
#else
#define DIAG(...) ((void)0)
#endif

namespace mali
{
static_assert(sizeof(Vertex) == 56 && offsetof(Vertex, col) == 12
		&& offsetof(Vertex, u) == 20 && offsetof(Vertex, nx) == 44);
static_assert(sizeof(N2LightModel) == MALI7_LIGHT_BYTES
		&& offsetof(N2LightModel, lightCount) == 1872);

static u32 count(const PolyParam& p)
{
	return p.resident.count ? p.resident.count : p.count;
}

static bool sameModel(const PolyParam& a, const PolyParam& b)
{
	return a.mvMatrix == b.mvMatrix && a.projMatrix == b.projMatrix
		&& a.normalMatrix == b.normalMatrix && a.lightModel == b.lightModel
		&& a.envMapping[0] == b.envMapping[0] && a.constantColor[0] == b.constantColor[0]
		&& a.clipPlane == b.clipPlane && a.glossCoef[0] == b.glossCoef[0];
}

static bool specialized(const PolyParam& p, bool alpha)
{
	// Single-volume, Gouraud, modulate, opaque GREATER with depth write.
	// Fog table, modifier volumes and global scissors are pass-level state.
	if (!p.isNaomi2())
		return !p.localTriangles && !p.pcw.Volume && (p.tileclip >> 28) < 2
			&& (p.tsp.FogCtrl == 0 || p.tsp.FogCtrl == 2)
			&& (!p.pcw.Texture || p.tsp.ShadInstr != 2)
			&& (!alpha || p.tsp.SrcInstr <= 1 || (p.tsp.SrcInstr == 4 && (p.tsp.DstInstr == 1 || p.tsp.DstInstr == 5)));
	if (alpha) {
		if (p.tsp.SrcInstr != 4 || (p.tsp.DstInstr != 5 && p.tsp.DstInstr != 1)
				|| !((p.tsp.ShadInstr == 1 && (!p.tsp.UseAlpha || p.envMapping[0]))
					|| (p.tsp.ShadInstr == 3 && p.tsp.UseAlpha)))
			return false;
	} else if (p.clipPlane < 0 || p.tsp.ShadInstr != 1 || (p.tsp.UseAlpha && !p.envMapping[0]))
		return false;
	return p.isNaomi2() && !p.localTriangles
		&& (p.pcw.Texture || p.constantColor[0])
		&& p.pcw.Gouraud && p.pcw.Offset != p.envMapping[0] && !p.pcw.Volume
		&& !p.pcw.User_Clip && p.isp.DepthMode == 4 && !p.isp.ZWriteDis
		&& (p.tcw.PixelFmt == Pixel565 || p.tcw.PixelFmt == Pixel4444
			|| (alpha && p.clipPlane > 0 && p.tsp.ShadInstr == 1 && p.tcw.PixelFmt == Pixel1555))
		&& p.tsp.FilterMode <= 1
		&& (p.tsp.FogCtrl == 0 || p.tsp.FogCtrl == 2);
}

#ifdef __ARM_NEON
// Fetch indexed vertices directly from the TA arena. Keep the exact strip
// order and restart boundaries, including degenerate triangles.
template<typename Index, bool Compact = false, bool Raw = false, bool Linear = false>
static bool gather(Mali7Mesh& m, const Vertex *vertices, size_t available,
		const Index *indices, u32 n, const CompactStream *stream = nullptr, u32 base = 0)
{
	if (n > m.capacity - m.count || n + 1 > m.indexCapacity - m.elements)
		return false;
	u32 count = m.count, end = m.elements;
	float32x4_t low = vdupq_n_f32(INFINITY);
	float32x4_t high = vdupq_n_f32(-INFINITY);
	uint8x8_t different = vdup_n_u8(0);
	uint8x8_t firstColor = count ? vld1_u8(m.colors) : different;
	const float transform = m.transform;
	bool restart = end != 0;
	for (u32 i = 0; i < n; ++i) {
		u32 index = Linear ? (CompactBit | (base+i)) : indices ? indices[i] : i;
		if (index == std::numeric_limits<Index>::max()) {
			restart = end != 0;
			continue;
		}
		if (restart) {
			m.indices[end++] = UINT16_MAX;
			restart = false;
		}
		uint32x4_t a;
		uint8x16_t b;
		uint8x8_t color;
		if (Compact && (index & CompactBit)) {
			index &= ~CompactBit;
			if (!Linear && index >= stream->size()) return false;
			if constexpr (Raw) {
				const u8 *src = stream->raw + index * 32 + 4;
				if constexpr (Linear)
					restart = (src[-1] & 0x10) != 0;
				a = vsetq_lane_u32(0, vreinterpretq_u32_u8(vld1q_u8(src)), 3);
				b = vcombine_u8(vdup_n_u8(0), vld1_u8(src + 12));
				color = vld1_u8(reinterpret_cast<const u8 *>(&stream->colors[index]));
			} else {
				const u8 *src = reinterpret_cast<const u8 *>(&stream->vertices[index]);
				a = vreinterpretq_u32_u8(vld1q_u8(src));
				b = vcombine_u8(vdup_n_u8(0), vld1_u8(src + 16));
				color = vld1_u8(src + 24);
			}
		} else {
			if (index >= available) return false;
			const u8 *src = reinterpret_cast<const u8 *>(vertices + index);
			a = vreinterpretq_u32_u8(vld1q_u8(src));
			uint32x4_t normal = vreinterpretq_u32_u8(vld1q_u8(src + 40));
			color = vld1_u8(src + 12);
			b = vcombine_u8(vreinterpret_u8_u32(vget_high_u32(normal)), vld1_u8(src + 20));
			if (m.transform < 0)
				a = vsetq_lane_u32(vgetq_lane_u32(normal,1), a, 3);
			else {
				a = vreinterpretq_u32_f32(vsetq_lane_f32(transform, vreinterpretq_f32_u32(a), 3));
				b = vcombine_u8(vdup_n_u8(0), vget_high_u8(b));
			}
		}
		u32 hash = (vgetq_lane_u32(a,0) * 73856093u ^ vgetq_lane_u32(a,1) * 19349663u
				^ vgetq_lane_u32(a,2) * 83492791u) >> 23;
		u16& slot = m.slots[hash];
		if (slot != UINT16_MAX) {
			auto *old = m.vertices + slot * 32;
			auto diff = vorrq_u8(veorq_u8(vld1q_u8(old), vreinterpretq_u8_u32(a)),
					veorq_u8(vld1q_u8(old + 16), b));
			auto d = vorr_u8(vorr_u8(vget_low_u8(diff), vget_high_u8(diff)),
					veor_u8(vld1_u8(m.colors + slot * 8), color));
			if (vget_lane_u64(vreinterpret_u64_u8(d), 0) == 0) {
				m.indices[end++] = slot;
				continue;
			}
		}
		if (!count)
			firstColor = color;
		different = vorr_u8(different, veor_u8(color, firstColor));
		vst1q_u8(m.vertices + 32 * count, vreinterpretq_u8_u32(a));
		vst1q_u8(m.vertices + 32 * count + 16, b);
		vst1_u8(m.colors + 8 * count, color);
		low = vminq_f32(low, vreinterpretq_f32_u32(a));
		high = vmaxq_f32(high, vreinterpretq_f32_u32(a));
		m.indices[end++] = slot = count++;
	}
	if (count != m.count) {
		float lo[4], hi[4];
		vst1q_f32(lo, low);
		vst1q_f32(hi, high);
		for (u32 j = 0; j < 3; ++j) {
			if (!m.count || lo[j] < m.lo[j])
				m.lo[j] = lo[j];
			if (!m.count || hi[j] > m.hi[j])
				m.hi[j] = hi[j];
		}
	}
	m.varyingColors |= vget_lane_u64(vreinterpret_u64_u8(different), 0) != 0;
	m.count = count;
	m.elements = end;
	return true;
}
#endif

bool GeometryList::prepare(const rend_context& ctx, const ResidentView& pool,
		const PolyParam& p, Mali7Mesh& mesh, bool second)
{
	const bool cached = p.resident.count != 0;
	const Vertex *v = cached ? pool.vertices : ctx.verts.data();
	const size_t available = cached ? pool.vertexCount : ctx.verts.size();
	const u32 n = count(p);
	const u32 first = cached ? p.resident.first : p.first;
	if (!v || n < 3 || n > 65535)
		return false;
	#ifdef __ARM_NEON
	if (!cached && !second && !alpha && !punch && (first & CompactBit)) {
		const u32 base = first & ~CompactBit;
		if (!pool.compact || !pool.compact->raw || base > pool.compact->size() ||
				n > pool.compact->size()-base || mesh.elements || 2*n > mesh.indexCapacity)
			return false;
		return gather<u32, true, true, true>(mesh, v, available, nullptr, n, pool.compact, base);
	}
#endif
	if (second) {
		// Remap only the referenced vertices. Keep strip restarts and the
		// original normals, including on the scalar packing path.
		const bool indexed = cached ? p.resident.firstIndex != ~0u : !p.linearStrip;
		const u32 start = cached ? p.resident.firstIndex : first;
		const size_t len = cached ? pool.indexCount : ctx.idx.size();
		if (indexed && ((cached && !pool.indices) || start > len || n > len - start))
			return false;
		linear.clear();
		for (u32 i = 0; i < n; ++i) {
			u32 id = !indexed ? i : cached ? pool.indices[start+i] : ctx.idx[start+i];
			if (indexed && id == (cached ? 0xffffu : ~0u)) {
				if (linear.size() >= 3 && !mali7_mesh_strip(&mesh, linear.data(), linear.size(), p.isp.CullMode))
					return false;
				linear.clear();
				continue;
			}
			const size_t base = !indexed || cached ? first : 0;
			if (base >= available || id >= available - base)
				return false;
			Vertex& out = linear.emplace_back(v[base+id]);
			memcpy(out.col, out.col1, 4);
			memcpy(out.spc, out.spc1, 4);
			out.u = out.u1;
			out.v = out.v1;
		}
		return linear.size() < 3 || mali7_mesh_strip(&mesh, linear.data(), linear.size(), p.isp.CullMode);
	}
	if (cached ? p.resident.firstIndex == ~0u : p.linearStrip) {
		if (first > available || n > available - first)
			return false;
#ifdef __ARM_NEON
		return gather<u32>(mesh, v + first, n, nullptr, n);
#else
		return mali7_mesh_strip(&mesh, v + first, n, p.isp.CullMode);
#endif
	}

	const u32 start = cached ? p.resident.firstIndex : first;
	const size_t len = cached ? pool.indexCount : ctx.idx.size();
	if ((cached && !pool.indices) || start > len || n > len - start)
		return false;
#ifdef __ARM_NEON
	if (cached)
		return first < available && gather(mesh, v + first, available - first, pool.indices + start, n);
	if (!alpha && !punch && pool.compact && !pool.compact->empty()) {
		if (pool.compact->raw)
			return gather<u32, true, true>(mesh, v, available, ctx.idx.data() + start, n, pool.compact);
		return gather<u32, true>(mesh, v, available, ctx.idx.data() + start, n, pool.compact);
	}
	return gather(mesh, v, available, ctx.idx.data() + start, n);
#else
	linear.clear();
	for (u32 i = 0; i < n; ++i) {
		const u32 index = cached ? pool.indices[start + i] : ctx.idx[start + i];
		if (index == (cached ? 0xffff : ~0u)) {
			if (linear.size() >= 3 && !mali7_mesh_strip(&mesh, linear.data(), linear.size(), p.isp.CullMode))
				return false;
			linear.clear();
			continue;
		}
		const size_t base = cached ? first : 0;
		if (base >= available || index >= available - base)
			return false;
		linear.push_back(v[base + index]);
	}
	return linear.size() < 3 || mali7_mesh_strip(&mesh, linear.data(), linear.size(), p.isp.CullMode);
#endif
}

static u32 wrap(bool clamp, bool flip)
{
	return clamp ? 2 : flip ? 1 : 0;
}

// Split the source, not the packed mesh. Each job builds its own 16-bit
// vertex map. Prefer a real primitive restart. For a continuous strip,
// repeat two vertices and advance by an even number to preserve winding.
static bool sliceDraw(const rend_context& ctx, const ResidentView& pool,
		const PolyParam& p, u32 offset, PolyParam& part, u32& next)
{
	if (direct(p) || offset >= count(p))
		return false;
	part = p;
	const bool cached = p.resident.count != 0;
	const bool indexed = cached ? p.resident.firstIndex != ~0u : !p.linearStrip;
	u32& first = cached ? (indexed ? part.resident.firstIndex : part.resident.first) : part.first;
	if (offset > UINT32_MAX - first)
		return false;
	first += offset;
	u32& n = cached ? part.resident.count : part.count;
	n -= offset;
	if (n <= UINT16_MAX)
		return true;
	if (p.localTriangles) {
		n = UINT16_MAX; // divisible by three
		next = offset + n;
		return true;
	}
	if (indexed) {
		const size_t size = cached ? pool.indexCount : ctx.idx.size();
		if (first > size || n > size - first || (cached && !pool.indices))
			return false;
		for (u32 k = UINT16_MAX; k > 0; --k) {
			if (cached ? pool.indices[first + k] == UINT16_MAX : ctx.idx[first + k] == ~0u) {
				n = k;
				next = offset + k + 1;
				return true;
			}
		}
	}
	n = UINT16_MAX - 1;
	next = offset + n - 2;
	return true;
}

bool GeometryList::compile(const rend_context& ctx, const ResidentView& resident,
		const TextureView *textures, size_t textureCount, u8 *dst, u32 first, u32 limit, bool sortedAlpha, MeshCache *cache, bool punchThrough)
{
	alpha = sortedAlpha;
	punch = punchThrough;
	draws.clear();
	transforms.clear();
	endOffset = 0;
	const auto& polys = punch ? ctx.global_param_pt : alpha ? ctx.global_param_tr : ctx.global_param_op;
	if ((!textures && textureCount) || !dst || !ctx.cachedRanges.empty() || (textureCount != polys.size() && textureCount != 2 * polys.size())
			|| first >= limit || (first & 63) || limit > UINT32_MAX - 63)
		return false;
	paramCount = polys.size();
	u32 cursor = first;
	u32 key = 0;
	const PolyParam *last = nullptr;
	size_t pass = 0;
	needsVolumes = false;
	bool second = false;
	PolyParam alternate, part;
	u32 offset = 0;
	for (size_t i = 0; i < polys.size();) {
		auto boundary = [&]() {
			const auto& rp = ctx.render_passes[pass];
			return punch ? rp.pt_count : alpha ? rp.tr_count : rp.op_count;
		};
		while (pass < ctx.render_passes.size() && i >= boundary())
			++pass;
		if (pass == ctx.render_passes.size() || boundary() > polys.size())
			return false;
		const auto& rp = ctx.render_passes[pass];
		const bool separate = alpha && !rp.mv_op_tr_shared;
		const auto countVolumes = [separate](const RenderPass& r) {
			return separate ? r.mvo_tr_count : r.mvo_count;
		};
		const bool receiver = polys[i].pcw.Shadow && config::ModifierVolumes
				&& countVolumes(rp) > (pass ? countVolumes(ctx.render_passes[pass-1]) : 0);
		const bool dual = receiver && polys[i].tsp1.full != ~0u;
		if (second) {
			alternate = polys[i];
			alternate.tsp = alternate.tsp1;
			alternate.tcw = alternate.tcw1;
		}
		const PolyParam& p = second ? alternate : polys[i];
		u32 n = count(p);
		const bool split = n > UINT16_MAX;
		u32 next = 0;
		if (split) {
			if (!sliceDraw(ctx, resident, p, offset, part, next))
				return false;
			n = count(part);
			DIAG("slice param=%u offset=%u count=%u total=%u", unsigned(i), offset, n, count(p));
		}
		if (n < 3) {
			offset = next;
			if (!next || next == count(p)) {
				offset = 0;
				++i;
				second = false;
			}
			continue;
		}
		needsVolumes |= dual || (alpha && receiver);
		const size_t tex = second && p.pcw.Texture ? i + polys.size() : i;
		if (tex >= textureCount)
			return false;
		const TextureView& t = textures[tex];
		const bool specializedShader = !dual && !(alpha && receiver) && specialized(p, alpha);
		const bool palette = specializedShader && alpha && p.isNaomi2() && !p.pcw.Texture && p.constantColor[0]
				&& !p.envMapping[0] && p.clipPlane == 0;
		const size_t start = transforms.size();
		if (palette)
			transforms.push_back(p.mvMatrix);
		size_t j = i + 1;
		for (; !split && !dual && !p.localTriangles && j < boundary(); ++j) {
			const PolyParam& q = polys[j];
			const TextureView& other = textures[j];
			if ((receiver && q.tsp1.full != ~0u) || direct(p) || direct(q) || !p.isNaomi2() || count(q) < 3 || count(q) > 65535 - n || ((p.pcw.full ^ q.pcw.full) & 0x300ce) || ((p.isp.full ^ q.isp.full) & 0xfc000000) || p.localTriangles != q.localTriangles || (palette ? !q.isNaomi2() || q.pcw.Texture || !q.constantColor[0]
						|| q.envMapping[0] || q.clipPlane != 0 || q.projMatrix != p.projMatrix
						: !sameModel(p, q))
					|| p.isp.CullMode != q.isp.CullMode || p.tsp.full != q.tsp.full
					|| p.tileclip != q.tileclip || p.pcw.Shadow != q.pcw.Shadow
					|| other.textureBase != t.textureBase || other.linearRGBA != t.linearRGBA || other.rgba4444 != t.rgba4444 || other.mipmaps != t.mipmaps || other.offset != t.offset || other.width != t.width || other.height != t.height)
				break;
			if (palette && std::find(transforms.begin() + start, transforms.end(), u32(q.mvMatrix)) == transforms.end()) {
				if (transforms.size() - start == 64)
					break;
				transforms.push_back(q.mvMatrix);
			}
			n += count(q);
		}
		if (dual || !last || ((last->pcw.full ^ p.pcw.full) & 0x300ce) || last->tcw.PixelFmt != p.tcw.PixelFmt || p.isNaomi2() != last->isNaomi2() || !sameModel(*last, p))
			++key;
		last = dual ? nullptr : &p;
		MeshCache::Shape shape{};
		if (direct(p)) {
			const auto *stream = preparedStream;
			const u32 id = p.resident.first & ~Stream::flag;
			if (!stream || id >= stream->packets.size() || alpha || p.envMapping[0])
				return false;
			const auto& v = stream->packets[id];
			if (v.bytes > limit - cursor || v.count != n)
				return false;
			memcpy(dst + (cursor - first), stream->bytes.data() + v.data, v.bytes);
			shape = {cursor, cursor + v.colors, cursor + v.indices, v.vertices, n, v.varying, {}, {}};
			memcpy(shape.lo, v.lo, sizeof v.lo);
			memcpy(shape.hi, v.hi, sizeof v.hi);
			cursor += v.bytes;
		}
		bool stable = !split && !dual && !shape.count && cache && cache->epoch && !palette && p.isNaomi2();
		u32 hash = 0;
		if (stable) {
			for (size_t k = i; k < j; ++k) {
				auto r = polys[k].resident;
				if (!r.count || (r.firstIndex != ~0u && r.firstIndex >= elan::StripArena::capacity)) {
					stable = false;
					break;
				}
				hash = (hash * 31u + r.first) * 16777619u ^ (r.firstIndex + r.count * 65537u);
			}
		}
		if (stable) {
			cache->refs += n;
			auto it = cache->entries.find(hash);
			if (it != cache->entries.end() && it->second.ranges.size() == j - i) {
				const auto& e = it->second;
				if (std::equal(e.ranges.begin(), e.ranges.end(), polys.begin() + i,
						[](const elan::StripRange& r, const PolyParam& q) {
							return r.first == q.resident.first && r.count == q.resident.count
									&& r.firstIndex == q.resident.firstIndex;
						})) {
					shape = e.shape;
					cache->hits += n;
				}
			}
		}
		if (!shape.count) {
			// Mesh construction writes every emitted vertex, color and index.
			// Keep the high-water size across smaller draws to avoid zero-filling.
			if (scratch.size() < n * 44)
				scratch.resize(n * 44);
			Mali7Mesh mesh;
			if (!mali7_mesh_begin(&mesh, scratch.data(), scratch.data() + n * 32,
					reinterpret_cast<u16 *>(scratch.data() + n * 40), n, n * 2, p.isp.CullMode))
				return false;
			for (size_t k = i; k < j; ++k) {
				if (palette) {
					const auto firstSlot = transforms.begin() + start;
					mesh.transform = std::find(firstSlot, transforms.end(), u32(polys[k].mvMatrix)) - firstSlot;
				}
				if (!prepare(ctx, resident, split ? part : polys[k], mesh, second)) {
					DIAG("prepare tr=%d i=%u",alpha,k);
					return false;
				}
			}
			if (mesh.count < 3) {
				if (next && next < count(p)) {
					offset = next;
					continue;
				}
				offset = 0;
				// Fewer than three distinct complete vertices cannot cover a pixel.
				second = false;
				i = j;
				continue;
			}
			if (!p.isNaomi2() && specializedShader && (settings.platform.isNaomi2() || !config::NativeDepthInterpolation)) {
				const bool decal = p.pcw.Texture && p.tsp.ShadInstr == 0;
				const bool forceAlpha = !p.tsp.UseAlpha || (p.pcw.Texture && p.tsp.ShadInstr <= 1);
				for (unsigned i = 0; i < (mesh.varyingColors ? mesh.count : 1u); ++i) {
					u8 *color = mesh.colors + i * 8;
					if (decal)
						memset(color, 255, 3);
					if (forceAlpha)
						color[3] = 255;
					if (!p.pcw.Texture || !p.pcw.Offset)
						memset(color + 4, 0, 4);
				}
			}
			const u32 bytes = (mesh.count * 32 + 63) & ~63u;
			const u32 colors = mesh.varyingColors ? mesh.count * 8 : 8;
			const u32 total = (bytes + colors + mesh.elements * 2 + 63) & ~63u;
			u32 offset = cursor;
			u8 *target = dst + (cursor - first);
			stable = stable && total <= cache->end - cache->next;
			if (stable) {
				offset = cache->next;
				target = cache->base + offset;
				cache->next += total;
			} else {
				if (total > limit - cursor)
					return false;
				cursor += total;
			}
			memcpy(target, mesh.vertices, mesh.count * 32);
			memcpy(target + bytes, mesh.colors, colors);
			memcpy(target + bytes + colors, mesh.indices, mesh.elements * 2);
			shape = {offset, offset + bytes, offset + bytes + colors, mesh.count, mesh.elements,
				mesh.varyingColors, {}, {}};
			memcpy(shape.lo, mesh.lo, sizeof shape.lo);
			memcpy(shape.hi, mesh.hi, sizeof shape.hi);
			if (stable) {
				auto& e = cache->entries[hash];
				e.ranges.clear();
				e.ranges.reserve(j - i);
				for (size_t k = i; k < j; ++k)
					e.ranges.push_back(polys[k].resident);
				e.shape = shape;
			}
		}
		Draw d{};
		d.param = i;
		d.specialized = specializedShader;
		d.table = start;
		d.slots = transforms.size() - start;
		d.strip = {shape.vertices, shape.colors, shape.indices, shape.count, shape.elements,
			t.offset, t.width, t.height, p.isp.CullMode,
			wrap(p.tsp.ClampU, p.tsp.FlipU) | (wrap(p.tsp.ClampV, p.tsp.FlipV) << 2),
			key, !t.linearRGBA, shape.varying, t.mipmaps, static_cast<u8>(p.tsp.MipMapD),
			p.tsp.FilterMode == 0, t.rgba4444, alpha, p.pcw.Shadow != 0, p.tsp.DstInstr == 1, direct(p), p.tsp.FogCtrl == 0};
		const bool sorted = alpha && ctx.render_passes[pass].autosort;
		d.strip.volumeArea = dual ? (second ? 2 : 1) : 0;
		if (dual)
			d.strip.shadow = false; // material selection replaces stencil darkening
		d.strip.triangles = p.localTriangles;
		d.strip.punch = punch;
		d.strip.flat = !p.pcw.Gouraud;
		d.strip.combine = p.tsp.ShadInstr;
		d.strip.fogMode = config::Fog ? p.tsp.FogCtrl : 2;
		d.strip.clip = config::Clipping && (p.tileclip >> 28) >= 2 ? p.tileclip : 0;
		d.strip.weight = 1.f;
		if (p.pcw.Texture && p.tsp.FilterMode > 1 && !punch && p.tcw.MipMapped) {
			d.strip.weight = .25f * (p.tsp.MipMapD & 3);
			if (p.tsp.FilterMode == 2)
				d.strip.weight = 1.f - d.strip.weight;
		}
		d.strip.flags = (p.clipPlane > 0 || (!settings.platform.isNaomi2() && config::NativeDepthInterpolation))
				| (p.tsp.UseAlpha << 1) | (p.pcw.Texture << 2) | ((p.tcw.PixelFmt == PixelBumpMap) << 3)
				| ((p.tsp.IgnoreTexA || p.tcw.PixelFmt == Pixel565) << 4)
				| (p.pcw.Offset << 5) | ((p.tsp.ColorClamp && (ctx.fog_clamp_min.full || ctx.fog_clamp_max.full != ~0u)) << 6) | (punch << 7);
		if (config::TextureFiltering != 0)
			d.strip.nearest = config::TextureFiltering == 1;
		d.strip.blend = (p.tsp.SrcInstr << 3) | p.tsp.DstInstr;
		d.strip.textureBase = t.textureBase;
		d.strip.ignoreAlpha = !p.pcw.Texture || p.tsp.IgnoreTexA;
		d.strip.depthMode = punch || sorted ? 6 : p.isp.DepthMode;
		d.strip.zWrite = punch || (!sorted && !p.isp.ZWriteDis);
		memcpy(d.lo, shape.lo, sizeof d.lo);
		memcpy(d.hi, shape.hi, sizeof d.hi);
		draws.push_back(d);
		if (next && next < count(p)) {
			offset = next;
			continue;
		}
		offset = 0;
		second = dual && !second;
		if (second)
			continue;
		i = j;
	}
	endOffset = cursor;
	return true;
}

bool GeometryList::record(Mali7Batch& batch, const rend_context& ctx, const float *ndc,
		u32 begin, u32 end, bool depthOnly, const Mali7Window *windows) const
{
	const auto& polys = punch ? ctx.global_param_pt : alpha ? ctx.global_param_tr : ctx.global_param_op;
	if (end < begin || end > polys.size() || !endOffset || !ndc || paramCount != polys.size() || batch.aborted)
		return false;
	struct Model {
		N2Matrix mv, normal, projection;
		int flags[4];
		float gloss[2];
		int constant[2];
	} model{};
	static_assert(sizeof(model) == MALI7_MATERIAL_BYTES);
	const float view[] = {1,1,1,0,320,240,0,0};
	Mali7Material m = {view, ndc, &model, nullptr, nullptr, nullptr, alpha, false, false, nullptr, 0};
	N2Matrix matrices[64];
	N2LightModel alternateLights;
	u32 current = 0;
	batch.uniforms.key = 0;
	for (const Draw& draw : draws) {
		if (draw.param < begin)
			continue;
		if (draw.param >= end)
			break;
		const PolyParam& p = polys[draw.param];
		const auto& strip = draw.strip;
		const bool second = strip.volumeArea == 2;
		if (second && !batch.volumeCount)
			continue;
		m.general = (windows && windows[draw.param].mask) || !draw.specialized || strip.weight != 1.f || strip.clip
				|| (strip.flags & (8 | 64)) || (punch && p.isNaomi2())
				|| (!p.isNaomi2() && ((strip.flags & 1) || (strip.flat && strip.varyingColors)))
				|| (alpha && (strip.depthMode != 6 || strip.zWrite))
				|| (!alpha && strip.blend != 8 && !(punch && strip.blend == 37));
		m.homogeneousAlpha = alpha && p.isNaomi2() && p.clipPlane > 0 && p.tsp.ShadInstr != 1;
		if (m.homogeneousAlpha && (p.tsp.ShadInstr != 3 || (p.tsp.IgnoreTexA && p.tcw.PixelFmt != Pixel565)))
			m.general = true;
		// For CPU-clipped geometry the PVR projection precedes viewport
		// clipping. Match this even when the lighting kernel is specialized.
		m.dividedOpaque = !alpha && !m.general && p.isNaomi2() && p.pcw.Texture && !(strip.flags & 1);
		model.flags[0] = p.pcw.Texture;
		model.flags[1] = (strip.flags & 8) != 0;
		model.flags[3] = (strip.flags & 1) | (strip.flat << 1);
		if (current != draw.strip.materialKey || m.screen) {
			m.screen = !p.isNaomi2();
			m.ta = m.screen && (punch || ctx.matrices.empty() || p.pcw.Offset || !p.pcw.Texture
					|| p.pcw.Gouraud || p.tsp.ShadInstr != 3 || draw.strip.blend != 37 || p.tsp.IgnoreTexA || p.tsp.FogCtrl == 0);
			if (m.screen) {
				m.lights = nullptr;
			} else {
				if (size_t(p.mvMatrix) >= ctx.matrices.size() || size_t(p.projMatrix) >= ctx.matrices.size()
						|| size_t(p.normalMatrix) >= ctx.matrices.size() || size_t(p.lightModel) >= ctx.lightModels.size()) {
					batch.aborted = true;
					return false;
				}
				model.mv = ctx.matrices[p.mvMatrix];
				model.normal = ctx.matrices[p.normalMatrix];
				model.projection = ctx.matrices[p.projMatrix];
				model.projection.mat[14] = p.clipPlane;
				model.flags[2] = p.envMapping[second];
				model.constant[0] = p.constantColor[second];
				model.gloss[0] = p.glossCoef[second];
				model.gloss[1] = p.glossCoef[1];
				m.lights = &ctx.lightModels[p.lightModel];
				if (second) {
					auto& a = alternateLights;
					a = ctx.lightModels[p.lightModel];
					for (auto& l : a.lights) {
						l.diffuse[0] = l.diffuse[1];
						l.specular[0] = l.specular[1];
					}
					memcpy(a.ambientBase[0], a.ambientBase[1], 16);
					memcpy(a.ambientOffset[0], a.ambientOffset[1], 16);
					a.ambientMaterialBase[0] = a.ambientMaterialBase[1];
					a.ambientMaterialOffset[0] = a.ambientMaterialOffset[1];
					m.lights = &a;
				}
			}
			current = draw.strip.materialKey;
		}
		m.transforms = matrices;
		m.transformCount = draw.slots;
		for (u32 i = 0; i < draw.slots; ++i) {
			u32 id = transforms[draw.table + i];
			if (id >= ctx.matrices.size())
				return false;
			matrices[i] = ctx.matrices[id];
		}
		m.minimum = draw.lo;
		m.maximum = draw.hi;
		// Replay sorted depth writes only after the last blended sample.
		// ZERO, ONE keeps the tile color unchanged.
		Mali7Strip depth;
		if (depthOnly) {
			if (p.isp.ZWriteDis)
				continue;
			depth = strip;
			depth.blend = 1;
			depth.zWrite = true;
			m.general = true;
		}
		const bool appended = mali7_append_window(&batch, depthOnly ? &depth : &strip, &m,
				windows ? windows + draw.param : nullptr);
		if (second)
			batch.lightBlock = nullptr; // alternateLights is temporary
		if (!appended) {
			#ifdef FC_JM_TRACE
			if (m.lights) {
				const auto *l = static_cast<const unsigned char *>(m.lights);
				auto word = [](const u8 *p) { u32 n; memcpy(&n,p,4);return n; };
				unsigned count = word(l+1872), parallel=0,route=0,lin=0;
				for (unsigned i=0; i<std::min(count, 12u); ++i) {
					parallel |= word(l+i*112+48)<<i;
					route |= word(l+i*112+52)<<i;
					if (!word(l+i*112+48)) lin |= word(l+i*112+96)<<i;
				}
				DIAG("lights=%u par=%u route=%u lin=%u constant=%u env=%u",count,parallel,route,lin,model.constant[0],model.flags[2]);
			}
#endif
			DIAG("append tr=%d i=%u used=%u",alpha,draw.param,batch.used);
			return false;
		}
	}
	batch.uniforms.key = 0;
	return true;
}
}

bool mali::recordVolumes(Mali7Batch& batch, const rend_context& ctx, const float *ndc,
		u32 triangles, u8 scale, u32 begin, u32 limit)
{
	static_assert(sizeof(ModTriangle) == 36);
	const auto& params = ctx.global_param_mvo;
	// Only a committed inclusion/exclusion group can affect the shadow mask.
	if (begin > limit || limit > params.size())
		return false;
	size_t committed = limit;
	while (committed > begin) {
		const auto& p = params[committed - 1];
		if (p.count && (p.isp.DepthMode == 1 || p.isp.DepthMode == 2))
			break;
		--committed;
	}
	// Tags encode independent XOR/inclusion groups in a single pass.
	// All other lists use the PVR two-bit accumulator for the entire pass.
	auto emptyMarker = [&](const ModifierVolumeParam& p) {
		if (p.count != 1)
			return false;
		const auto& t = ctx.modtrig[p.first];
		return !memcmp(&t.x0, &t.x1, 12) && !memcmp(&t.x0, &t.x2, 12);
	};
	bool tagged = true;
	unsigned groups = 0;
	for (size_t i = begin; i < committed; ++i) {
		const auto& p = params[i];
		if (!p.count)
			continue;
		if (p.first > ctx.modtrig.size() || p.count > ctx.modtrig.size() - p.first
				|| (p.isNaomi2() && (size_t(p.mvMatrix) >= ctx.matrices.size()
					|| size_t(p.projMatrix) >= ctx.matrices.size())))
			return false;
		if (emptyMarker(p))
			continue;
		if (!p.isNaomi2() || p.tileclip || p.count > 65535 / 3)
			tagged = false;
		if (p.isp.DepthMode) {
			if (!p.isp.VolumeLast || p.isp.DepthMode != 1 || ++groups > 127)
				tagged = false;
		} else if (i + 1 == committed || !params[i + 1].count
				|| p.first + p.count != params[i + 1].first
				|| p.mvMatrix != params[i + 1].mvMatrix || p.projMatrix != params[i + 1].projMatrix
				|| p.isp.CullMode != params[i + 1].isp.CullMode)
			tagged = false;
	}
	unsigned tag = 127;
	u32 start = ~0u;
	bool any = false;
	for (size_t i = begin; i < committed; ++i) {
		const auto& p = params[i];
		if (!p.count)
			continue;
		if (tagged && emptyMarker(p))
			continue;
		u32 end = p.first + p.count;
		if (start == ~0u)
			start = p.first;
		if (tagged)
			while (!params[i].isp.DepthMode)
				end += params[++i].count;
		const auto& t = ctx.modtrig[p.first];
		if (tagged && end == p.first + 1 && !memcmp(&t.x0, &t.x1, 12) && !memcmp(&t.x0, &t.x2, 12)) {
			start = ~0u;
			continue;
		}
		float model[32];
		if (p.isNaomi2()) {
			memcpy(model, ctx.matrices[p.mvMatrix].mat, 64);
			memcpy(model + 16, ctx.matrices[p.projMatrix].mat, 64);
		}
		const bool div = !settings.platform.isNaomi2() && config::NativeDepthInterpolation;
		auto emit = [&](u32 first, Mali7VolumeOp op) {
			if (end <= first)
				return false;
			while (first < end) {
				const u32 chunk = std::min(end - first, 65535u / 3);
				if (first > (UINT32_MAX - triangles) / 36
						|| !mali7_volume(&batch, triangles + first * 36, chunk * 3, p.isp.CullMode,
							tag, op, div, config::Clipping ? p.tileclip : 0, ndc, p.isNaomi2() ? model : nullptr))
					return false;
				first += chunk;
			}
			return true;
		};
		const auto op = !p.isp.VolumeLast && p.isp.DepthMode ? MALI7_OR : MALI7_XOR;
		if (!emit(p.first, tagged ? MALI7_TAG : op))
			return false;
		any = true;
		if (tagged) {
			--tag;
			start = ~0u;
		} else if (p.isp.DepthMode == 1 || p.isp.DepthMode == 2) {
			if (!emit(start, p.isp.DepthMode == 1 ? MALI7_INCLUDE : MALI7_EXCLUDE))
				return false;
			start = ~0u;
		}
	}
	return !any || mali7_shadow(&batch, scale, tagged);
}
