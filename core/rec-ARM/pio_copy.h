// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include "hw/naomi/naomi.h"
#include "hw/naomi/naomi_regs.h"
#include <algorithm>
#include <cstring>

// MOV.L @Rs,Rt; MOV.W Rt,@Rd; ADD #2,Rd; TST Rc,Rc; BF/S loop; ADD #-1,Rc.
// Only the destination and counter are live across iterations. The last
// ordinary iteration materializes Rt, T and the branch before any event.
struct PioCopy
{
	static u32 decode(const u16 *code)
	{
		const u32 src = code[0] >> 4 & 15, tmp = code[0] >> 8 & 15;
		const u32 dst = code[1] >> 8 & 15, cnt = code[3] >> 8 & 15;
		if (src == dst || src == tmp || src == cnt || dst == tmp || dst == cnt || tmp == cnt
				|| (code[0] & 0xf00f) != 0x6002 || code[1] != (0x2001 | dst << 8 | tmp << 4)
				|| code[2] != (0x7002 | dst << 8) || code[3] != (0x2008 | cnt << 8 | cnt << 4)
				|| code[4] != 0x8ffa || code[5] != (0x70ff | cnt << 8))
			return 0;
		return src | dst << 4 | cnt << 8;
	}

	static void run(u32 regs, int cost)
	{
		auto& ctx = Sh4cntx;
		auto& cycles = ctx.cycle_counter;
		auto& dst = ctx.r[regs >> 4 & 15];
		auto& count = ctx.r[regs >> 8];
		if (ctx.r[regs & 15] != (0xa0000000 | NAOMI_ROM_DATA_addr)
				|| cycles < 0 || !ctx.CpuRunning || ctx.interrupt_pend || !count
				|| (dst & 1) || !IsOnRam(dst) || bm_RamPageHasCode(dst))
			return;
		// Match the scheduler fast path. Bound the work to one RAM page
		// and stop before any device deadline or interrupt.
		const int ticks = std::clamp(ctx.sh4_sched_next / SH4_TIMESLICE, 0, 10);
		const int budget = cycles + ticks * SH4_TIMESLICE;
		if (budget < 2 * cost)
			return;
		const u32 words = std::min({count, u32(budget / cost - 1), u32((PAGE_SIZE - (dst & PAGE_MASK)) / 2)});
		u8 *out = GetMemPtr(dst, words * 2);
		// The board may reject protected data or a bank crossing. On
		// failure it must leave both RAM and the cartridge offset intact.
		if (!out || !copyNaomiPio(out, words * 2))
			return;
		count -= words;
		dst += 2 * words;
		cycles -= int(words) * cost;
		if (cycles < 0)
		{
			const int elapsed = ((-cycles + SH4_TIMESLICE - 1) / SH4_TIMESLICE) * SH4_TIMESLICE;
			cycles += elapsed;
			ctx.sh4_sched_next -= elapsed;
		}
	}
};
