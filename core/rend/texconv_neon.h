// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include <arm_neon.h>

// Each 4x4 Morton tile contains four 2x2 blocks in TL, BL, TR, BR order.
// Split even and odd rows first, then transpose the two-pixel pairs.
template<bool compressed, int rotate>
static inline void decodeTile16(const unsigned char *src, const unsigned char *book,
		unsigned short *dst, unsigned stride)
{
	uint16x8x2_t rows;
	if constexpr (compressed)
	{
		auto block = [book](unsigned index) {
			return vreinterpret_u16_u8(vld1_u8(book + index * 8));
		};
		rows = vuzpq_u16(vcombine_u16(block(src[0]), block(src[1])),
				vcombine_u16(block(src[2]), block(src[3])));
	}
	else
		rows = vld2q_u16(reinterpret_cast<const unsigned short *>(src));

	for (unsigned i = 0; i < 2; i++)
	{
		uint16x8_t v = rows.val[i];
		if constexpr (rotate != 0)
			v = vsriq_n_u16(vshlq_n_u16(v, rotate), v, 16 - rotate);
		const auto pair = vtrn_u32(vreinterpret_u32_u16(vget_low_u16(v)),
				vreinterpret_u32_u16(vget_high_u16(v)));
		vst1_u16(dst + i * stride, vreinterpret_u16_u32(pair.val[0]));
		vst1_u16(dst + (i + 2) * stride, vreinterpret_u16_u32(pair.val[1]));
	}
}
