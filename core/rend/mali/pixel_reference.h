// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include "pixel_order.h"

namespace mali::pixel
{
// One row of candidate samples at a time. Keep conservative coverage:
// deleting candidates during actual rasterization, clipping or depth
// testing cannot change the relative order of the surviving samples.
class Reference
{
	struct Slice {
		uint64_t round;
		std::vector<uint32_t> mask;
	};
	struct Triangle {
		Plane plane;
		std::vector<Slice> slices;
		bool mark(uint64_t round, int x, int y, unsigned& bytesLeft)
		{
			const auto& b = plane.bounds;
			unsigned width = b.r - b.l + 1;
			unsigned bit = (y - b.t) * width + (x - b.l);
			unsigned words = ((width * (b.b - b.t + 1) + 127) / 128) * 4;
			const unsigned bytes = words * sizeof(uint32_t);
			if (slices.empty()) {
				if (bytesLeft < bytes)
					return false;
				bytesLeft -= bytes;
				slices.push_back({0, std::vector<uint32_t>(words, ~0u)});
			}
			uint32_t flag = 1u << (bit & 31);
			slices[0].mask[bit / 32] &= ~flag;
			for (auto& s : slices)
				if (s.round == round) {
					s.mask[bit / 32] |= flag;
					return true;
				}
			if (bytesLeft < bytes)
				return false;
			bytesLeft -= bytes;
			slices.push_back({round, std::vector<uint32_t>(words)});
			slices.back().mask[bit / 32] |= flag;
			return true;
		}
	};
	struct Sample {
		double q;
		unsigned sequence, id;
		bool operator<(const Sample& b) const
		{
			if (q != b.q)
				return q < b.q;
			return sequence == b.sequence ? id < b.id : sequence < b.sequence;
		}
	};
	std::vector<Triangle> triangles;
public:
	void add(Plane p) { triangles.push_back({p, {}}); }

	// Each new maximum input id is an anchor. Replay smaller ids just
	// after that anchor, starting another round at every descent. Stable
	// sorting by (anchor, round) retains increasing input id within a
	// round. A sample belongs to exactly one mask. Reject masks that
	// alone would exceed the job arena before allocating their storage.
	template<class Emit>
	bool build(Box screen, unsigned& bytesLeft, Emit emit)
	{
		bool constant = true;
		for (auto& t : triangles) {
			t.plane.bounds = t.plane.bounds.intersect(screen);
			constant &= t.plane.low == t.plane.high;
		}
		if (constant) {
			std::stable_sort(triangles.begin(), triangles.end(), [](const Triangle& a, const Triangle& b) {
				return a.plane.low == b.plane.low ? a.plane.sequence < b.plane.sequence : a.plane.low < b.plane.low;
			});
		} else {
			std::vector<std::vector<Sample>> row(screen.r + 1);
			for (int y = screen.t; y <= screen.b; ++y) {
				for (unsigned i = 0; i < triangles.size(); ++i) {
					const auto& p = triangles[i].plane;
					if (y < p.bounds.t || y > p.bounds.b)
						continue;
					for (int x = p.bounds.l; x <= p.bounds.r; ++x)
						if (p.touches({x,y,x,y}))
							row[x].push_back({p.at(x, y), p.sequence, i});
				}
				for (auto& samples : row) {
					if (!std::is_sorted(samples.begin(), samples.end())) {
						std::sort(samples.begin(), samples.end());
						unsigned anchor = 0, prev = 0, round = 0;
						for (const auto& s : samples) {
							if (s.id >= anchor) {
								anchor = s.id;
								round = 0;
							} else {
								round += s.id < prev;
								if (!triangles[s.id].mark((uint64_t(anchor) << 32) | round,
										&samples - row.data(), y, bytesLeft))
									return false;
							}
							prev = s.id;
						}
					}
					samples.clear();
				}
			}
		}
		struct Draw {
			uint64_t key;
			const Plane *p;
			const uint32_t *mask;
		};
		std::vector<Draw> draws;
		for (const auto& t : triangles) {
			uint64_t key = uint64_t(&t - triangles.data()) << 32;
			if (t.slices.empty())
				draws.push_back({key, &t.plane, nullptr});
			for (const auto& s : t.slices)
				draws.push_back({s.round ? s.round : key, &t.plane, s.mask.data()});
		}
		std::stable_sort(draws.begin(), draws.end(), [](const Draw& a, const Draw& b) { return a.key < b.key; });
		for (const auto& d : draws)
			emit(*d.p, d.mask);
		return true;
	}
};
}
