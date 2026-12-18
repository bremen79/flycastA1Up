// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace mali::pixel
{
// Pixel-center coordinates, inclusive. Mali scissor edges use the same convention.
struct Box
{
	int l, t, r, b;
	bool empty() const { return l > r || t > b; }
	Box intersect(Box other) const
	{
		return {std::max(l, other.l), std::max(t, other.t), std::min(r, other.r), std::min(b, other.b)};
	}
	bool operator==(const Box& other) const
	{
		return l == other.l && t == other.t && r == other.r && b == other.b;
	}
};

struct Plane
{
	Box bounds;
	double dx, dy, origin;
	float low, high;
	struct Edge { double x,y,c; };
	Edge sides[3];
	bool touches(Box rect) const
	{
		if (rect.empty())
			return false;
		// Reject only if an entire rectangle is outside one edge. Expand
		// the test for viewport and rasterizer rounding.
		for (const auto& e : sides)
			if (e.x * (e.x > 0 ? rect.r : rect.l) + e.y * (e.y > 0 ? rect.b : rect.t) + e.c < 0)
				return false;
		return true;
	}
	uint32_t sequence, first, material;
	double at(int x, int y) const { return (dx * x + dy * y) + origin; }

	// Screen-space TA vertices carry reciprocal W. Interpolate before the
	// monotone log depth transform. Leave coverage, UVs and shading to Mali.
	template<class V>
	bool setup(const V& a, const V& b, const V& c, bool reference = false)
	{
		auto valid = [reference](const V& v) {
			if (reference)
				return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z) && v.z > 0;
			return std::abs(v.x) <= 32768 && std::abs(v.y) <= 32768 && v.z > 0 && v.z <= 1e30f;
		};
		if (!valid(a) || !valid(b) || !valid(c))
			return false;
		auto cell = [](float f) { return int(std::floor(std::clamp(f, -32768.f, 32768.f))); };
		bounds = {cell(std::min({a.x,b.x,c.x})), cell(std::min({a.y,b.y,c.y})),
				cell(std::max({a.x,b.x,c.x})), cell(std::max({a.y,b.y,c.y}))};
		low = std::min({a.z,b.z,c.z});
		high = std::max({a.z,b.z,c.z});
		dx = dy = 0;
		origin = a.z;

		const double x = double(b.x) - a.x, y = double(b.y) - a.y, z = double(b.z) - a.z;
		const double u = double(c.x) - a.x, v = double(c.y) - a.y, w = double(c.z) - a.z;
		const double det = x * v - y * u;
		auto edge = [&](const V& from, const V& to) {
			double ex = double(from.y)-to.y, ey = double(to.x)-from.x;
			if (det < 0) { ex = -ex; ey = -ey; }
			return Edge{ex,ey,ex * (0.5-from.x) + ey * (0.5-from.y)
					+ (reference ? 1.0 / 64.0 : 0.25) * (std::abs(ex)+std::abs(ey))};
		};
		sides[0] = edge(a,b);
		sides[1] = edge(b,c);
		sides[2] = edge(c,a);
		if (low == high)
			return true;
		if (std::abs(det) < 1e-12)
			return false;
		dx = (z * v - y * w) / det;
		dy = (x * w - z * u) / det;
		origin = a.z + dx * (0.5 - a.x) + dy * (0.5 - a.y);
		return true;
	}
};

struct Run
{
	Box box;
	uint32_t first, count, material;
	int32_t x = 0, y = 0, c = 0, side = 0;
};

// Grow a partial order only where depth intervals intersect. A linear
// difference attains its extrema at opposite corners. If the order changes
// within a rectangle, subdivide it, never the actual triangle. This avoids
// seams and preserves the original provoking vertex and texture derivatives.
class Planner
{
	using Id = uint32_t;
	struct Edge { Id to; int next; };
	std::vector<Plane> planes;
	std::vector<Edge> edges;
	std::vector<int> head;
	std::vector<Id> order;
	int tests, visits, extra, runLimit, fill;
	Box screen;

	bool emit(Id i, Box box)
	{
		const Plane& p = planes[i];
		if (indices.size() >= planes.size() + extra)
			return false;
		if (runs.empty() || runs.back().side || runs.back().material != p.material || !(runs.back().box == box))
		{
			if (int(runs.size()) >= runLimit)
				return false;
			runs.push_back({box, Id(indices.size()), 0, p.material});
		}
		indices.push_back(p.first);
		++runs.back().count;
		return true;
	}

	// A crossing pair needs just three draws: A where A precedes B, B
	// everywhere, then the complementary part of A. Use an integer plane
	// so the two shader invocations cannot disagree at a shared edge.
	bool pair(const std::vector<Id>& ids, Box box, Box common)
	{
		const auto& a = planes[ids[0]];
		const auto& b = planes[ids[1]];
		const double x = a.dx - b.dx, y = a.dy - b.dy, c = a.origin - b.origin;
		const double scale = 536870912.0 / (640 * std::abs(x) + 480 * std::abs(y) + std::abs(c));
		if (!(scale > 0 && scale < 1e100))
			return false;
		const int X = int(std::round(x * scale)), Y = int(std::round(y * scale));
		const int C = int(std::round(c * scale)) + (a.sequence > b.sequence);
		auto agrees = [&](int i, int j) {
			const double q = a.at(i,j), z = b.at(i,j);
			return (X*i + Y*j + C <= 0) == (q < z || (q == z && a.sequence < b.sequence));
		};
		// The order changes at most once per row. Test both endpoints
		// and both samples adjacent to the quantized transition.
		for (int j = common.t; j <= common.b; ++j) {
			if (--tests < 0 || !agrees(common.l,j) || !agrees(common.r,j))
				return false;
			if (X) {
				const int k = -(Y*j + C) / X;
				for (int i = std::max(common.l,k-1); i <= std::min(common.r,k+1); ++i)
					if (!agrees(i,j))
						return false;
			}
		}
		const Box covered = box.intersect(a.bounds);
		const int area = (covered.r-covered.l+1) * (covered.b-covered.t+1);
		if (area > fill || runs.size()+3 > size_t(runLimit) || indices.size()+3 > planes.size()+extra)
			return false;
		fill -= area;
		for (int side : {1,0,-1}) {
			const auto& p = side ? a : b;
			runs.push_back({box, Id(indices.size()), 1, p.material, X, Y, C, side});
			indices.push_back(p.first);
		}
		return true;
	}

	bool arrange(const std::vector<Id>& ids, Box box, unsigned depth = 0)
	{
		visits -= int(ids.size());
		if (visits < 0 || depth > 28)
			return false;
		if (ids.empty())
			return true;
		if (ids.size() == 1)
			return emit(ids.front(), box);
		edges.clear();
		const Id n = ids.size();
		head.assign(n, -1);
		// Sweep along X. Test each potentially overlapping pair once.
		order.resize(n);
		for (Id i = 0; i < n; ++i)
			order[i] = i;
		std::sort(order.begin(), order.end(), [&](Id i, Id j) {
			return planes[ids[i]].bounds.l < planes[ids[j]].bounds.l;
		});
		bool forward = true;
		auto connect = [&](Id from, Id to) {
			edges.push_back({to,head[from]});
			head[from] = int(edges.size()) - 1;
			forward &= from < to;
		};
		for (Id u = 0; u < n; ++u) {
			const Id i = order[u];
			const auto& a = planes[ids[i]];
			const Box bounds = a.bounds.intersect(box);
			for (Id v = u + 1; v < n; ++v) {
				const Id j = order[v];
				const auto& b = planes[ids[j]];
				if (b.bounds.l > bounds.r)
					break;
				if (--tests < 0 || edges.size() >= 16384)
					return false;
				const Box common = bounds.intersect(b.bounds);
				if (!a.touches(common) || !b.touches(common))
					continue;
				if (a.high < b.low || b.high < a.low) {
					connect(std::min(i,j),std::max(i,j));
					continue;
				}
				auto before = [&](int x, int y) {
					const double q = a.at(x,y), z = b.at(x,y);
					return q < z || (q == z && a.sequence < b.sequence);
				};
				const bool x = a.dx > b.dx, y = a.dy > b.dy;
				const bool ab = before(x ? common.l : common.r, y ? common.t : common.b);
				const bool ba = !before(x ? common.r : common.l, y ? common.b : common.t);
				if (ab && ba && (n <= 12 || depth > 0)) {
					if (n == 2 && pair(ids, box, common))
						return true;
					const bool horizontal = std::abs(a.dx-b.dx) * (common.r-common.l)
							>= std::abs(a.dy-b.dy) * (common.b-common.t);
					return split(ids, box, common, horizontal, depth);
				}
				if (ab)
					connect(i,j);
				if (ba)
					connect(j,i);
			}
		}
		if (!forward)
			return components(ids,box,depth);
		for (Id i : ids)
			if (!emit(i,box))
				return false;
		return true;
	}

	// Edges point from a required earlier draw to a later one. Crossings
	// contribute both directions. Only strongly connected components need
	// additional work. Use iterative DFS, never recursion per triangle.
	bool components(const std::vector<Id>& ids, Box box, unsigned depth)
	{
		const Id n = ids.size();
		std::vector<Id> finish, stack, members, ends;
		std::vector<int> link = head;
		std::vector<uint8_t> seen(n);
		for (Id i = n; i-- > 0;) {
			if (seen[i])
				continue;
			stack.push_back(i);
			seen[i] = 1;
			while (!stack.empty()) {
				const Id v = stack.back();
				int& e = link[v];
				if (e < 0) {
					finish.push_back(v);
					stack.pop_back();
					continue;
				}
				const Id to = edges[e].to;
				e = edges[e].next;
				if (!seen[to]) {
					stack.push_back(to);
					seen[to] = 1;
				}
			}
		}
		// Reverse the graph in place.
		link.assign(n,-1);
		for (Id i = 0; i < n; ++i) {
			for (int e = head[i]; e >= 0;) {
				const auto old = edges[e];
				edges[e] = {i,link[old.to]};
				link[old.to] = e;
				e = old.next;
			}
		}
		for (auto it = finish.rbegin(); it != finish.rend(); ++it) {
			if (!seen[*it])
				continue;
			stack.push_back(*it);
			seen[*it] = 0;
			while (!stack.empty()) {
				Id i = stack.back();
				stack.pop_back();
				members.push_back(ids[i]);
				for (int e = link[i]; e >= 0; e = edges[e].next) {
					Id j = edges[e].to;
					if (seen[j]) {
						stack.push_back(j);
						seen[j] = 0;
					}
				}
			}
			ends.push_back(members.size());
		}
		// All references to scratch graph storage end before any child
		// can rebuild it. Preserve original sequence numbers for equal Z.
		std::vector<Id> group;
		Id start = 0;
		for (Id end : ends) {
			if (end == start + 1) {
				if (!emit(members[start], box))
					return false;
			} else {
				group.assign(members.begin()+start, members.begin()+end);
				std::sort(group.begin(),group.end());
				const auto& a = planes[group[0]];
				const auto& b = planes[group[1]];
				if (group.size() == 2) {
					Box focus = a.bounds.intersect(b.bounds).intersect(box);
					bool horizontal = std::abs(a.dx-b.dx) * (focus.r-focus.l)
							>= std::abs(a.dy-b.dy) * (focus.b-focus.t);
					if (!pair(group,box,focus) && !split(group,box,focus,horizontal,depth))
						return false;
				} else if (!split(group,box,box,box.r-box.l >= box.b-box.t,depth))
					return false;
			}
			start = end;
		}
		return true;
	}

	bool split(const std::vector<Id>& ids, Box box, Box focus, bool horizontal, unsigned depth)
	{
		Box a = box, b = box;
		if (horizontal && focus.l < focus.r)
		{
			a.r = (focus.l + focus.r) / 2;
			b.l = a.r + 1;
		}
		else if (focus.t < focus.b)
		{
			a.b = (focus.t + focus.b) / 2;
			b.t = a.b + 1;
		}
		else
			return false;
		std::vector<Id> part;
		for (Box side : {a,b})
		{
			part.clear();
			for (Id i : ids)
				if (planes[i].touches(planes[i].bounds.intersect(side)))
					part.push_back(i);
			if (!arrange(part,side,depth+1))
				return false;
		}
		return true;
	}

public:
	std::vector<Run> runs;
	std::vector<Id> indices;
	static constexpr Id limit = 8192;
	void reset() { planes.clear(); runs.clear(); indices.clear(); }
	bool add(const Plane& p)
	{
		if (planes.size() >= limit || (!planes.empty() && p.low < planes.back().low))
			return false;
		planes.push_back(p);
		return true;
	}

	// Input is Flycast's stable minimum-depth order. Commit only a complete
	// result. Congested scenes retain the entire original triangle list.
	bool build(Box viewport, unsigned originalRuns)
	{
		runs.clear();
		indices.clear();
		screen = viewport;
		tests = 65536;
		fill = 640 * 480;
		visits = 32768;
		extra = 4096;
		runLimit = int(std::min(originalRuns, 4096u)) + 512;
		std::vector<Id> ids;
		for (Id start = 0; start < planes.size();)
		{
			float end = planes[start].high;
			Id j = start + 1;
			while (j < planes.size() && planes[j].low <= end)
			{
				end = std::max(end, planes[j].high);
				++j;
			}
			// Stable equal-depth sprites require no pairwise work.
			if (j == start + 1 || planes[start].low == end)
			{
				for (Id i = start; i < j; ++i)
					if (!emit(i,screen))
						return false;
			}
			else
			{
				ids.clear();
				for (Id i = start; i < j; ++i)
					if (!planes[i].bounds.intersect(screen).empty())
						ids.push_back(i);
				if (!arrange(ids,screen))
					return false;
			}
			start = j;
		}
		return true;
	}
};
}
