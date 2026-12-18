// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include "batch.h"
#include "mesh.h"
#include "compact_vertex.h"
#include <unordered_map>
#include "hw/pvr/ta_ctx.h"

namespace mali
{
// Inputs to a single geometry list. Offsets refer to the frame arena. The
// caller keeps textures and compiled meshes immutable until the slot retires.
struct TextureView {
	u32 offset, width, height;
	bool mipmaps = false;
	bool rgba4444 = false;
	bool linearRGBA = false;
	u32 textureBase = 0;
};

struct ResidentView {
	const Vertex *vertices;
	size_t vertexCount;
	const u16 *indices;
	size_t indexCount;
	const CompactStream *compact;
};

// Per GPU slot. StripArena ranges are immutable until its epoch changes,
// except for the slot-local clip indices and their referenced patches.
// A hash only accelerates lookup. Compare every source range before reuse.
class MeshCache
{
	friend class GeometryList;
	struct Shape {
		u32 vertices, colors, indices, count, elements;
		bool varying;
		float lo[3], hi[3];
	};
	struct Entry {
		std::vector<elan::StripRange> ranges;
		Shape shape;
	};
	std::unordered_map<u32, Entry> entries;
	u32 next = 0, end = 0;
	u64 epoch = 0;
	u8 *base = nullptr;

public:
	u32 hits = 0, refs = 0;
	void begin(u8 *address, u32 first, u32 limit, u64 generation)
	{
		if (generation != epoch || base != address || end != limit || next < first || next > limit - 262144) {
			entries.clear();
			next = first;
			end = limit;
			epoch = generation;
			base = address;
		}
		hits = refs = 0;
	}
};

class GeometryList
{
public:
	// Build the list once per geometry/texture generation. The caller
	// supplies one resolved texture per PolyParam and materialized ranges.
	// Bind white for untextured constant materials. Table fog is selected per
	// strip. Require identity color clamps for this pass.
	bool compile(const rend_context& ctx, const ResidentView& resident,
			const TextureView *textures, size_t textureCount, u8 *destination,
			u32 first, u32 limit, bool sortedAlpha = false, MeshCache *cache = nullptr, bool punchThrough = false);
	bool needsVolumes = false;
	u32 end() const { return endOffset; }
	size_t size() const { return draws.size(); }

	// Re-read matrices, clip distances, lighting and gloss every frame.
	// Recompile if draw order, geometry or material assignments change.
	bool record(Mali7Batch& batch, const rend_context& ctx, const float *ndc,
			u32 begin, u32 end, bool depthOnly = false, const Mali7Window *windows = nullptr) const;

private:
	struct Draw {
		Mali7Strip strip;
		u32 param, table;
		u8 slots; // Transform palettes are capped at 64 entries.
		bool specialized;
		float lo[3], hi[3];
	};
	std::vector<Draw> draws;
	std::vector<u32> transforms;
	std::vector<u8> scratch;
	std::vector<Vertex> linear;
	u32 endOffset = 0;
	size_t paramCount = 0;
	bool alpha = false, punch = false;
	bool prepare(const rend_context& ctx, const ResidentView& resident, const PolyParam& p,
			Mali7Mesh& mesh, bool second);
};
}

namespace mali
{
// Compile modifier lists, including contiguous N2 XOR groups with inclusion.
bool recordVolumes(Mali7Batch& batch, const rend_context& ctx, const float *ndc,
		u32 triangles, u8 scale, u32 begin, u32 end);
}
