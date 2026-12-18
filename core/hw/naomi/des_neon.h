// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

// Each vector holds one bit of 128 independent DES blocks.
namespace des_neon {
using V = uint64x2_t;

template<int shift>
static inline void transpose(V *rows)
{
	const V mask = vdupq_n_u64(~u64(0) / ((u64(1) << shift) + 1));
	for (int base = 0; base < 64; base += 2 * shift)
		for (int i = base; i < base + shift; ++i)
		{
			V& a = rows[i];
			V& b = rows[i + shift];
			const V diff = (vshrq_n_u64(a, shift) ^ b) & mask;
			a ^= vshlq_n_u64(diff, shift);
			b ^= diff;
		}
	if constexpr (shift > 1)
		transpose<shift / 2>(rows);
}

// Compile each output bit of the original table into a selection tree.
// The last two inputs reduce to one of 16 simple Boolean functions.
template<int bits, u64 table>
static inline __attribute__((always_inline)) V lookup(const V *x)
{
	if constexpr (bits == 2)
	{
		V a = x[0], b = x[1];
		if constexpr (table > 7) return ~lookup<2, 15 - table>(x);
		if constexpr (table == 0) return vdupq_n_u64(0);
		if constexpr (table == 1) return ~(a | b);
		if constexpr (table == 2) return a & ~b;
		if constexpr (table == 3) return ~b;
		if constexpr (table == 4) return b & ~a;
		if constexpr (table == 5) return ~a;
		if constexpr (table == 6) return a ^ b;
		return ~(a & b);
	}
	else
	{
		constexpr int half = 1 << (bits - 1);
		return vbslq_u64(x[bits - 1], lookup<bits-1, (table >> half)>(x),
				lookup<bits-1, table & ((u64(1) << half) - 1)>(x));
	}
}

template<const u32 (&box)[64], int bit = 0>
static inline __attribute__((always_inline)) void outputs(V *dst, const V *x)
{
	constexpr u64 table = [] {
		u64 t = 0;
		for (unsigned i = 0; i < 64; ++i)
			t |= u64((box[i] >> bit) & 1) << i;
		return t;
	}();
	if constexpr (table)
		dst[bit] ^= lookup<6, table>(x);
	if constexpr (bit < 31)
		outputs<box, bit+1>(dst, x);
}

template<const u32 (&box)[64], int offset>
static void apply(V *dst, const V *src, u32 key)
{
	V x[6];
	for (int i = 0; i < 6; ++i)
		x[i] = src[(offset + i) & 31] ^ vdupq_n_u64(-u64((key >> i) & 1));
	outputs<box>(dst, x);
}

static void round(V *dst, const V *src, const u32 *k)
{
	apply<DES_SBOX8, 31>(dst, src, k[0]);
	apply<DES_SBOX6, 7>(dst, src, k[0] >> 8);
	apply<DES_SBOX4, 15>(dst, src, k[0] >> 16);
	apply<DES_SBOX2, 23>(dst, src, k[0] >> 24);
	apply<DES_SBOX7, 3>(dst, src, k[1]);
	apply<DES_SBOX5, 11>(dst, src, k[1] >> 8);
	apply<DES_SBOX3, 19>(dst, src, k[1] >> 16);
	apply<DES_SBOX1, 27>(dst, src, k[1] >> 24);
}

static constexpr auto permutation = [] {
	std::array<int,64> p{};
	for (int i = 0; i < 64; ++i)
		p[i] = i;
	auto exchange = [&](int a, int b, u32 mask, int shift) {
		for (int i = 0; i < 32; ++i)
			if (mask & (1u << i))
			{
				int t = p[a+i+shift];
				p[a+i+shift] = p[b+i];
				p[b+i] = t;
			}
	};
	exchange(32, 0, 0x0f0f0f0f, 4);
	exchange(32, 0, 0x0000ffff, 16);
	exchange(0, 32, 0x33333333, 2);
	exchange(0, 32, 0x00ff00ff, 8);
	exchange(32, 0, 0x55555555, 1);
	return p;
}();

static void decode(u64 *data, const u32 *keys, unsigned words)
{
	for (unsigned block = 0; block < words; block += 128)
	{
		V rows[64], halves[64];
		for (int i = 0; i < 64; ++i)
			rows[i] = vld1q_u64(data + block + 2*i);
		transpose<32>(rows);
		for (int i = 0; i < 64; ++i)
			halves[i] = rows[permutation[i]];
		for (int i = 30; i > 0; i -= 4)
		{
			round(halves + 32, halves, keys + i);
			round(halves, halves + 32, keys + i - 2);
		}
		for (int i = 0; i < 64; ++i)
			rows[permutation[i]] = halves[i ^ 32];
		transpose<32>(rows);
		for (int i = 0; i < 64; ++i)
			vst1q_u64(data + block + 2*i, rows[i]);
	}
}
}
