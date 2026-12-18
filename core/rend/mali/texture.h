// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

// Convert a linear RGB565 upload into complete 16x16 U-interleaved tiles.
// Write each tile once, sequentially, into the CPU-write/GPU-read mapping.
static inline bool mali7_tile565(void *dst, unsigned capacity, const void *src,
		unsigned width, unsigned height)
{
	if (!src || !dst || !width || !height || width > 4096 || height > 4096
			|| (width | height) % 16 || capacity < width * height * 2)
		return false;
	static const uint8_t xmap[16] = {0,1,4,5,16,17,20,21,64,65,68,69,80,81,84,85};
#if defined(__ARM_NEON)
	// In each 4x4 block rows 0 and 1 interleave in pixel pairs. Rows
	// 2 and 3 have the same pattern with the two pairs exchanged.
	for (unsigned by = 0; by < height; by += 16)
		for (unsigned bx = 0; bx < width; bx += 16) {
			uint8_t *tile = (uint8_t *)dst + (by * width + bx * 16) * 2;
			for (unsigned y = 0; y < 16; y += 2) {
				const uint8_t *row = (const uint8_t *)src + ((by + y) * width + bx) * 2;
				for (unsigned x = 0; x < 16; x += 8) {
					const uint8x16_t even = vld1q_u8(row + x * 2);
					const uint8x16_t odd = vld1q_u8(row + (width + x) * 2);
					const uint16x8_t reversed = vrev32q_u16(vreinterpretq_u16_u8(odd));
					const uint32x4x2_t p = vzipq_u32(vreinterpretq_u32_u8(even),
							vreinterpretq_u32_u16(reversed));
					for (unsigned i = 0; i < 2; ++i) {
						const unsigned offset = xmap[x + 4 * i] ^ ((xmap[y] * 3) & ~7u);
						uint8x16_t v = vreinterpretq_u8_u32(p.val[i]);
						if (y & 2)
							v = vextq_u8(v, v, 8);
						vst1q_u8(tile + offset * 2, v);
					}
				}
			}
		}
#else
	uint16_t tile[256];
	for (unsigned by = 0; by < height; by += 16)
		for (unsigned bx = 0; bx < width; bx += 16) {
			for (unsigned y = 0; y < 16; ++y) {
				const uint8_t *row = (const uint8_t *)src + ((by + y) * width + bx) * 2;
				for (unsigned x = 0; x < 16; ++x)
					memcpy(&tile[xmap[x] ^ (xmap[y] * 3)], row + 2 * x, 2);
			}
			memcpy((uint8_t *)dst + (by * width + bx * 16) * 2, tile, sizeof tile);
		}
#endif
	return true;
}

static inline unsigned mali7_level565(unsigned w, unsigned h)
{
	return ((w + 15) & ~15u) * ((h + 15) & ~15u) * 2;
}

// Flycast stores supplied mipmaps smallest first, tightly packed.
// The hardware table starts with level zero and even a 1x1 occupies a tile.
static inline uint32_t mali7_upload565(void *dst, uint32_t capacity, const void *src,
		uint32_t length, unsigned w, unsigned h, bool mipmaps)
{
	if (!dst || !src || !w || !h || w > 4096 || h > 4096 || (w & (w - 1))
			|| (h & (h - 1)) || (mipmaps && w != h))
		return 0;
	uint32_t used = 0;
	for (;;) {
		const unsigned bytes = w * h * 2;
		const unsigned size = mali7_level565(w, h);
		if (length < bytes || capacity - used < size)
			return 0;
		length -= bytes;
		const uint8_t *level = (const uint8_t *)src + length;
		uint8_t *target = (uint8_t *)dst + used;
		if (w >= 16 && h >= 16) {
			if (!mali7_tile565(target, size, level, w, h))
				return 0;
		} else {
			for (unsigned y = 0; y < h; y += 16)
				for (unsigned x = 0; x < w; x += 16) {
					uint16_t tile[256] = {0};
					for (unsigned i = 0; i < 16 && i + y < h; ++i)
						memcpy(tile + 16 * i, level + ((y + i) * w + x) * 2, (w < 16 ? w : 16) * 2);
					if (!mali7_tile565(target, sizeof tile, tile, 16, 16))
						return 0;
					target += sizeof tile;
				}
		}
		used += size;
		if (!mipmaps || w == 1)
			return length == 0 ? used : 0;
		w >>= 1;
		h >>= 1;
	}
}

#if defined(__ARM_NEON)
// Exact rounded scaling to 8 bits for all 32 and 64 possible inputs.
static inline uint8x8_t mali7_unorm5(uint16x8_t value)
{
	return vshrn_n_u16(vmlaq_n_u16(vdupq_n_u16(23), vandq_u16(value, vdupq_n_u16(31)), 527), 6);
}
static inline uint8x8_t mali7_unorm6(uint16x8_t value)
{
	return vshrn_n_u16(vmlaq_n_u16(vdupq_n_u16(33), vandq_u16(value, vdupq_n_u16(63)), 259), 6);
}
#endif

// Packed R5G5B5A1 inputs use the high five bits for red.
static inline bool mali7_expand5551(void *dst, uint32_t capacity, const void *src, uint32_t bytes)
{
	if (!src || !dst || !bytes || (bytes & 1) || bytes > capacity / 2)
		return false;
#if defined(__ARM_NEON)
	for (; bytes >= 16; bytes -= 16) {
		const uint16x8_t t = vreinterpretq_u16_u8(vld1q_u8((const uint8_t *)src));
		uint8x8x4_t rgba;
		rgba.val[0] = mali7_unorm5(vshrq_n_u16(t, 11));
		rgba.val[1] = mali7_unorm5(vshrq_n_u16(t, 6));
		rgba.val[2] = mali7_unorm5(vshrq_n_u16(t, 1));
		rgba.val[3] = vmovn_u16(vtstq_u16(t, vdupq_n_u16(1)));
		vst4_u8((uint8_t *)dst, rgba);
		src = (const uint8_t *)src + 16;
		dst = (uint8_t *)dst + 32;
	}
#endif
	for (uint32_t i = 0; i < bytes; i += 2) {
		uint16_t value;
		memcpy(&value, (const uint8_t *)src + i, 2);
		uint8_t *p = (uint8_t *)dst + i * 2;
		for (unsigned c = 0; c < 3; ++c)
			p[c] = ((((value >> (11 - 5 * c)) & 31) * 255) + 15) / 31;
		p[3] = (value & 1) ? 255 : 0;
	}
	return true;
}

// Small mip levels also need a cache-line aligned row stride.
static inline uint32_t mali7_pitch(uint32_t width)
{
	return (width * 4 + 63) & ~63u;
}

static inline void mali7_expand16(uint8_t *dst, const uint8_t *src, unsigned count, bool rgba4444)
{
#if defined(__ARM_NEON)
	for (; !rgba4444 && count >= 8; count -= 8, src += 16, dst += 32) {
		const uint16x8_t t = vreinterpretq_u16_u8(vld1q_u8(src));
		uint8x8x4_t rgba;
		rgba.val[0] = mali7_unorm5(vshrq_n_u16(t, 11));
		rgba.val[1] = mali7_unorm6(vshrq_n_u16(t, 5));
		rgba.val[2] = mali7_unorm5(t);
		rgba.val[3] = vdup_n_u8(255);
		vst4_u8(dst, rgba);
	}
#endif
	for (unsigned x = 0; x < count; ++x, dst += 4) {
		uint16_t t;
		memcpy(&t, src + x * 2, 2);
		if (rgba4444) {
			for (unsigned i = 0; i < 4; ++i)
				dst[i] = ((t >> (12 - i * 4)) & 15) * 17;
		} else {
			dst[0] = ((t >> 11) * 255 + 15) / 31;
			dst[1] = (((t >> 5) & 63) * 255 + 31) / 63;
			dst[2] = ((t & 31) * 255 + 15) / 31;
			dst[3] = 255;
		}
	}
}

// Match the sampling positions of a linear blit between adjacent levels.
// Only needed for replacements and uploads without a guest mip chain.
static inline void mali7_downsample(uint8_t *out, const uint8_t *in, unsigned w, unsigned h)
{
	const unsigned width = w > 1 ? w / 2 : 1, height = h > 1 ? h / 2 : 1;
	const unsigned pitch = mali7_pitch(w);
#if defined(__ARM_NEON)
	// Exact 2:1 reduction has four equal weights. Round only once.
	if (w >= 8 && w % 8 == 0 && h >= 2 && h % 2 == 0 && ((uintptr_t)in & 3) == 0) {
		for (unsigned y = 0; y < height; ++y) {
			for (unsigned x = 0; x < width; x += 4) {
				const uint32x4x2_t a = vld2q_u32((const uint32_t *)(in + x * 8));
				const uint32x4x2_t b = vld2q_u32((const uint32_t *)(in + pitch + x * 8));
				const uint8x16_t p = vreinterpretq_u8_u32(a.val[0]), q = vreinterpretq_u8_u32(a.val[1]);
				const uint8x16_t r = vreinterpretq_u8_u32(b.val[0]), s = vreinterpretq_u8_u32(b.val[1]);
				uint16x8_t lo = vaddl_u8(vget_low_u8(p), vget_low_u8(q));
				uint16x8_t hi = vaddl_u8(vget_high_u8(p), vget_high_u8(q));
				lo = vaddq_u16(lo, vaddl_u8(vget_low_u8(r), vget_low_u8(s)));
				hi = vaddq_u16(hi, vaddl_u8(vget_high_u8(r), vget_high_u8(s)));
				vst1q_u8(out + x * 4, vcombine_u8(vrshrn_n_u16(lo, 2), vrshrn_n_u16(hi, 2)));
			}
			in += 2 * pitch;
			out += mali7_pitch(width);
		}
		return;
	}
#endif
	for (unsigned y = 0; y < height; ++y) {
		const unsigned sy = ((2 * y + 1) * h - height) * 128 / height;
		const unsigned fy = sy & 255;
		const uint8_t *row = in + (sy >> 8) * pitch;
		for (unsigned x = 0; x < width; ++x) {
			const unsigned sx = ((2 * x + 1) * w - width) * 128 / width;
			const unsigned fx = sx & 255;
			const uint8_t *p = row + (sx >> 8) * 4;
			const unsigned dx = w > 1 ? 4 : 0, dy = h > 1 ? pitch : 0;
			for (unsigned c = 0; c < 4; ++c) {
				unsigned a = p[c] * (256 - fx) + p[c + dx] * fx;
				unsigned b = p[c + dy] * (256 - fx) + p[c + dx + dy] * fx;
				out[x * 4 + c] = (a * (256 - fy) + b * fy + 32768) >> 16;
			}
		}
		out += mali7_pitch(width);
	}
}

static inline void mali7_palette(uint8_t *dst, unsigned pitch, const uint8_t *src,
		unsigned width, unsigned height, const uint32_t *palette, unsigned entries)
{
#if defined(__ARM_NEON)
	if (entries == 16 && width >= 8 && width % 8 == 0) {
		const uint8x8x4_t lo = vld4_u8((const uint8_t *)palette);
		const uint8x8x4_t hi = vld4_u8((const uint8_t *)(palette + 8));
		for (unsigned y = 0; y < height; ++y) {
			for (unsigned x = 0; x < width; x += 8, src += 8) {
				const uint8x8_t idx = vand_u8(vld1_u8(src), vdup_n_u8(15));
				uint8x8x4_t colors;
				for (int channel = 0; channel < 4; ++channel) {
					const uint8x8x2_t table = {{lo.val[channel], hi.val[channel]}};
					colors.val[channel] = vtbl2_u8(table, idx);
				}
				vst4_u8(dst + 4 * x, colors);
			}
			dst += pitch;
		}
		return;
	}
#endif
	for (unsigned y = 0; y < height; ++y) {
		uint32_t *out = (uint32_t *)(dst + y * pitch);
		for (unsigned x = 0; x < width; ++x)
			out[x] = palette[*src++ & (entries - 1)];
	}
}
