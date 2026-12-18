// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include "hw/pvr/ta_ctx.h"

#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

namespace mali
{
// N2 VU: three signed normal bytes, strip control, XYZ and UV.
// Keep the 24-byte guest layout, including the ignored control byte.
class Stream
{
public:
	struct Packet {
		u32 data, vertices, colors, indices, count, bytes;
		float lo[3], hi[3];
		bool varying;
	};
	std::vector<Packet> packets;
	std::vector<u8> bytes;
	static constexpr u32 flag = 0x80000000;

	void reset()
	{
		packets.clear();
		bytes.clear();
	}

	template<class T, class Mask, class Colors>
	bool append(const T *src, u32 count, const Vertex& seed, const Mask& mask, const Colors& colors, u32& id, u32& elements)
	{
		static_assert(sizeof(T) == 24 || sizeof(T) == 32);
		if (count > 16384 || bytes.size() + count * 44 + 128 > 4 * 1024 * 1024)
			return false;
		// The N2 maps -128 to -128/127. SNORM clamps it to -1.
		for (u32 i = 0; i < count; ++i)
			if (src[i].header.nx == 128 || src[i].header.ny == 128 || src[i].header.nz == 128)
				return false;
		u16 last[512];
		memset(last, 255, sizeof last);
		classify(src, count, mask);
		vertices.clear();
		vertices.reserve(count * 6);
		indices.reserve(count * 2);
		indices.clear();
		Packet p{};
		if constexpr (sizeof(T) == 32) {
			p.varying = colors.useVertex0;
			if (p.varying)
				tints.clear();
		}
		auto emit = [&](u32 i) {
			const auto& v = src[i];
			u32 pos[3];
			memcpy(pos, &v.x, 12);
			u32 h = (pos[0]*73856093u ^ pos[1]*19349663u ^ pos[2]*83492791u) >> 23;
			u16& j = last[h];
			u32 words[6];
			memcpy(words, &v, 24);
			words[0] &= 0xffffff;
			u32 base = 0;
			if constexpr (sizeof(T) == 32)
				base = colors.fromArgb(v.rgb.argb0);
			if (j == 65535 || (p.varying && tints[j * 2] != base)
					|| memcmp(vertices.data() + j * 6, words, 24)) {
				if (p.varying) {
					u32 spec;
					memcpy(&spec, seed.spc, sizeof spec);
					tints.push_back(base);
					tints.push_back(spec);
				}
				j = vertices.size() / 6;
				vertices.insert(vertices.end(), words, words + 6);
				float xyz[3];
				memcpy(xyz, pos, 12);
				for (int k=0; k<3; ++k) {
					if (!j || xyz[k] < p.lo[k]) p.lo[k] = xyz[k];
					if (!j || xyz[k] > p.hi[k]) p.hi[k] = xyz[k];
				}
			}
			indices.push_back(j);
		};

		bool active = false;
		u32 start = 0, a = 0, b = 0, maskA = 0, maskB = 0, center = 0, parity = 0;
		for (u32 i = 0; i < count; ++i) {
			const auto& v = src[i];
			u32 side = sides[i];
			if (i == start) {
				active = false;
				center = side;
				parity = 0;
			} else if (i - start >= 2) {
				if (v.header.isFan()) {
					active = false;
					a = start;
					maskA = center;
					parity = 0;
				}
				if ((side & maskA & maskB) == 0) {
					if (!active) {
						if (!indices.empty())
							indices.push_back(65535);
						if (parity)
							emit(a);
						emit(a);
						emit(b);
						active = true;
					}
					emit(i);
				} else {
					active = false;
				}
				parity ^= 1;
			}
			a = b;
			b = i;
			maskA = maskB;
			maskB = side;
			if (v.header.endOfStrip)
				start = i + 1;
		}

		elements = 0;
		if (vertices.size() < 18)
			return true;
		if (indices.size() > 65535)
			return false;
		p.data = bytes.size();
		p.vertices = vertices.size() / 6;
		p.colors = (vertices.size() * 4 + 63) & ~63u;
		p.indices = p.colors + (p.varying ? p.vertices * 8 : 8);
		p.count = indices.size();
		p.bytes = (p.indices + p.count * 2 + 63) & ~63u;
		bytes.resize(p.data + p.bytes);
		memcpy(bytes.data() + p.data, vertices.data(), vertices.size()*4);
		if (p.varying)
			memcpy(bytes.data() + p.data + p.colors, tints.data(), tints.size() * 4);
		else
			memcpy(bytes.data() + p.data + p.colors, reinterpret_cast<const u8 *>(&seed) + offsetof(Vertex, col), 8);
		memcpy(bytes.data() + p.data + p.indices, indices.data(), indices.size()*2);
		id = flag | packets.size();
		elements = p.count;
		packets.push_back(p);
		return true;
	}

private:
	// Test four guest vertices at once. Use the same two-pixel guard and
	// model-space error bounds as the scalar worker. Invalid or near-plane
	// vertices are kept. The scalar mask handles a short final group.
	template<class T, class Mask>
	void classify(const T *src, u32 count, const Mask& mask)
	{
		if (sides.size() < count)
			sides.resize(count);
		u32 i = 0;
#ifdef __ARM_NEON
		const float *m = mask.m, *p = mask.p;
		if (mask.supported) {
			for (; i + 4 <= count; i += 4) {
				auto load = [&](u32 j) {
					float32x4_t v;
					memcpy(&v, &src[i + j].x, sizeof v);
					return v;
				};
				auto a = vtrnq_f32(load(0), load(1));
				auto b = vtrnq_f32(load(2), load(3));
				auto x = vcombine_f32(vget_low_f32(a.val[0]), vget_low_f32(b.val[0]));
				auto y = vcombine_f32(vget_low_f32(a.val[1]), vget_low_f32(b.val[1]));
				auto z = vcombine_f32(vget_high_f32(a.val[0]), vget_high_f32(b.val[0]));
				float32x4_t err[3], q[3];
				for (int j = 0; j < 3; ++j) {
					auto t = vmulq_n_f32(x, m[j]);
					auto u = vmulq_n_f32(y, m[j+4]);
					auto v = vmulq_n_f32(z, m[j+8]);
					auto d = vdupq_n_f32(m[j+12]);
					q[j] = vaddq_f32(vaddq_f32(t, u), vaddq_f32(v, d));
					auto e = vaddq_f32(vabsq_f32(t), vabsq_f32(u));
					e = vaddq_f32(vaddq_f32(e, vabsq_f32(v)), vabsq_f32(d));
					err[j] = vmulq_n_f32(e, .0001f);
				}
				auto w = vnegq_f32(q[2]);
				auto valid = vcgtq_f32(w, vaddq_f32(err[2], vdupq_n_f32(std::max(mask.near, .01f))));
				auto side = [&](int j, float width) {
					float s = p[5*j], offset = p[8+j];
					auto pos = vsubq_f32(vmulq_n_f32(q[j], s), vmulq_n_f32(w, offset));
					auto guard = vaddq_f32(vdupq_n_f32(.001f), vaddq_f32(w, w));
					guard = vaddq_f32(guard, vmulq_n_f32(err[j], 2 * std::abs(s)));
					guard = vaddq_f32(guard, vmulq_n_f32(err[2], 2 * (std::abs(offset) + width)));
					auto lo = vcltq_f32(pos, vnegq_f32(guard));
					auto hi = vcgtq_f32(pos, vaddq_f32(vmulq_n_f32(w, width), guard));
					return vorrq_u32(vandq_u32(lo, vdupq_n_u32(1u << (2*j))),
							vandq_u32(hi, vdupq_n_u32(2u << (2*j))));
				};
				vst1q_u32(sides.data() + i, vandq_u32(valid, vorrq_u32(side(0, 640), side(1, 480))));
			}
		}
#endif
		for (; i < count; ++i) {
			Vertex v;
			v.x = src[i].x;
			v.y = src[i].y;
			v.z = src[i].z;
			sides[i] = mask(v);
		}
	}

	std::vector<u32> sides;
	std::vector<u32> tints;
	std::vector<u32> vertices;
	std::vector<u16> indices;
};

// Borrowed after joining the conversion worker. The TA context remains
// owned by this render thread until both lists finish recording.
inline thread_local const Stream *preparedStream = nullptr;

inline bool direct(const PolyParam& p)
{
	return p.resident.count && (p.resident.first & Stream::flag);
}
}
