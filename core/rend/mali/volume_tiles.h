// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace mali::volume
{
// All triangles in a tile stay in guest submission order. Retain a group
// identifier even when some faces miss this tile. Inclusion/exclusion is
// applied to the completed group, never independently to each face.
struct Point { float x, y, q; };
struct Row { float x, y, c; uint32_t bits; };
struct Face { Row edge[3], depth; };
static_assert(sizeof(Face) == 64);
struct Bounds { int l, t, r, b; };

class Tiles {
	std::vector<Bounds> boxes;
	std::vector<uint32_t> hits;
	size_t start = 0;
	uint32_t group = 0;
public:
	std::vector<Face> faces;
	std::vector<uint32_t> words;
	unsigned shift = 5;
	void clear()
	{
		faces.clear();
		boxes.clear();
		start = group = 0;
		words.clear();
	}

	static Point project(Point p, const float *m, const float *proj)
	{
		if (!m)
			return p;
		auto eye = [&](int i) {
			return std::fma(m[i+8], p.q, std::fma(m[i], p.x, m[i+4]*p.y)) + m[i+12];
		};
		const float x = eye(0), y = eye(1), z = std::min(eye(2), -0.001f);
		auto pixel = [&](int i) {
			return proj[i]*x + proj[4+i]*y + proj[8+i]*z + proj[12+i];
		};
		const float q = 1.f / pixel(3);
		return {pixel(0)*q, pixel(1)*q, q};
	}

	bool add(Point a, Point b, Point c, unsigned cull, bool useOr, uint32_t clip,
			int width, int height)
	{
		if (width <= 0 || width > 640 || height <= 0 || height > 480)
			return false;
		const double dx = double(b.x)-a.x, dy = double(b.y)-a.y;
		const double ex = double(c.x)-a.x, ey = double(c.y)-a.y;
		const double det = dx*ey - dy*ex;
		if (det == 0 || (cull == 2 && det < 0) || (cull == 3 && det > 0))
			return true;
		if (!std::isfinite(det) || !std::isfinite(a.q+b.q+c.q))
			return false;
		Bounds box{int(std::clamp(std::floor(std::min({a.x,b.x,c.x})),0.f,float(width))),
				int(std::clamp(std::floor(std::min({a.y,b.y,c.y})),0.f,float(height))),
				int(std::clamp(std::ceil(std::max({a.x,b.x,c.x})),0.f,float(width))),
				int(std::clamp(std::ceil(std::max({a.y,b.y,c.y})),0.f,float(height)))};
		if (box.l >= box.r || box.t >= box.b)
			return true;
		if (faces.size() >= 3072)
			return false;
		const double dq = double(b.q)-a.q, eq = double(c.q)-a.q;
		const double x = (dq*ey-dy*eq)/det, y = (dx*eq-dq*ex)/det;
		if (!std::isfinite(float(x)) || !std::isfinite(float(y))
				|| !std::isfinite(float(a.q-x*a.x-y*a.y)))
			return false;
		if (det < 0)
			std::swap(b,c);
		auto edge = [](Point p,Point q) {
			const double x = double(p.y)-q.y, y = double(q.x)-p.x;
			return Row{float(x),float(y),float(-x*p.x-y*p.y),0};
		};
		Face f{{edge(a,b),edge(b,c),edge(c,a)},
			{float(x),float(y),float(a.q-x*a.x-y*a.y),useOr ? 1u : 0u}};
		f.edge[0].bits = clip;
		faces.push_back(f);
		boxes.push_back(box);
		return true;
	}

	void commit(unsigned mode)
	{
		if ((mode != 1 && mode != 2) || start == faces.size())
			return;
		++group;
		while (start < faces.size())
			faces[start++].depth.bits |= (group << 2) | (mode == 2 ? 2u : 0u);
	}

	// Reject only if an edge excludes every sample center in this bin.
	// Bound accumulated float error including cancellation in the shader.
	static bool touches(const Face& face, int x, int y, unsigned shift)
	{
		const float left = float(x << shift) + 0.5f;
		const float top = float(y << shift) + 0.5f;
		const float span = float((1u << shift) - 1);
		for (const auto& e : face.edge) {
			const float a = e.x * (e.x > 0 ? left + span : left);
			const float b = e.y * (e.y > 0 ? top + span : top);
			const float tolerance = 2.e-6f * (std::abs(a) + std::abs(b) + std::abs(e.c) + 1.f);
			if (a + b + e.c < -tolerance)
				return false;
		}
		return true;
	}

	// One packed (start,count) header per bin and one index per hit.
	// Widen bins on unusually dense frames. A single bin always fits.
	void finish()
	{
		faces.resize(start);
		if (!start)
			return;
		for (shift = 4; shift <= 10; ++shift) {
			const int stride = (640 + (1<<shift) - 1) >> shift;
			const int bins = stride * ((480 + (1<<shift) - 1) >> shift);
			uint32_t cursor[1200]{};
			// Keep accepted (bin, face) pairs in submission order so the
			// scatter below never repeats the floating point edge tests.
			hits.clear();
			const unsigned limit = 16384 - bins;
			for (unsigned i = 0; i < start && hits.size() <= limit; ++i) {
				const auto& b = boxes[i];
				const int right = (b.r - 1) >> shift, bottom = (b.b - 1) >> shift;
				for (int y = b.t >> shift; y <= bottom; ++y) {
					for (int x = b.l >> shift; x <= right; ++x) {
						if (!touches(faces[i], x, y, shift))
							continue;
						const unsigned bin = y * stride + x;
						++cursor[bin];
						hits.push_back((bin << 16) | i);
					}
					if (hits.size() > limit)
						break;
				}
			}
			if (hits.size() > limit)
				continue;
			words.resize((bins + hits.size() + 3) & ~size_t(3));
			uint32_t first = bins;
			for (int i = 0; i < bins; ++i) {
				const uint32_t count = cursor[i];
				words[i] = first | (count << 16);
				cursor[i] = first;
				first += count;
			}
			for (uint32_t hit : hits)
				words[cursor[hit >> 16]++] = hit & 0xffff;
			return;
		}
	}
};
}
