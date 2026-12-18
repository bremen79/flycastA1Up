// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include "types.h"
#include <cstddef>
#include <vector>
struct TA_context;
namespace mali
{
// Tagged indices refer to this frame's compact opaque stream. The ordinary
// 32-bit arena and primitive restart retain their original meanings.
constexpr u32 CompactBit = 0x80000000u;
struct CompactVertex
{
	float x, y, z, normalX;
	float u, v;
	u8 col[4], spc[4];
};
static_assert(sizeof(CompactVertex) == 32 && offsetof(CompactVertex, u) == 16
		&& offsetof(CompactVertex, col) == 24);
// The renderer owns this view until Render finishes with the TA context.
// Colors are resolved while the correct face material is live. Positions and
// UVs are read directly from the immutable 32-byte hardware packet.
struct PacketColor { u8 col[4], spc[4]; };
static_assert(sizeof(PacketColor) == 8);
struct CompactStream {
	std::vector<CompactVertex> vertices; // Multi-context frames
	std::vector<PacketColor> colors;
	const u8 *raw = nullptr;
	size_t count = 0;
	bool used = false;

	void clear() {
		vertices.clear();
		raw = nullptr;
		count = 0;
		used = false;
	}
	void bind(const u8 *begin, size_t bytes) {
		if (bytes == 0 || bytes % 32 || bytes > 8 * 1024 * 1024)
			return;
		count = bytes / 32;
		if (colors.size() < count)
			colors.resize(count);
		raw = begin;
	}
	bool empty() const { return !used; }
	size_t size() const { return raw ? count : vertices.size(); }
};
// Borrowed only during ta_parse and its strip index generation.
extern CompactStream *activePacketStream;
void parseCompact(TA_context *ctx, CompactStream& stream);
}
