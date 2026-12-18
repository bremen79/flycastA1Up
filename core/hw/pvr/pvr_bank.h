// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include "types.h"

constexpr u32 VRAM_BANK_BIT = 0x400000;

static inline u32 pvr_map32(u32 offset32)
{
	//64b wide bus is achieved by interleaving the banks every 32 bits
	const u32 static_bits = VRAM_MASK - (VRAM_BANK_BIT * 2 - 1) + 3;
	const u32 offset_bits = (VRAM_BANK_BIT - 1) & ~3;

	u32 bank = (offset32 & VRAM_BANK_BIT) / VRAM_BANK_BIT;

	u32 rv = offset32 & static_bits;

	rv |= (offset32 & offset_bits) * 2;

	rv |= bank * 4;
	
	return rv;
}

// The mapped words of a 32-bit port span are eight bytes apart.
// A bank crossing, unaligned word or VRAM wrap needs per-pixel mapping.
static inline bool pvrBankSpan(u32 addr, u32 bytes)
{
	return !(addr & 3) && bytes <= VRAM_BANK_BIT - (addr & (VRAM_BANK_BIT - 1));
}
