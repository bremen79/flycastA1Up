// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

extern bool previewCounter0(u32 elapsed, u32& value);

// Recognize a zero-flag wait with a timer-based deadline, including calls
// to small helper blocks. Each iteration must preserve all its live inputs.
// Batch only complete iterations before the next event, then run one normally
// to materialize the final scratch writes and register values.
struct TimerPoll
{
	struct Guard
	{
		u32 *ptr;
		u32 value;
	};
	std::vector<Guard> inputs;
	std::vector<std::pair<void **, void *>> targets;
	std::vector<u32> pages;
	u32 *flag = nullptr, *origin = nullptr, *scale = nullptr, *limit = nullptr;
	int cost = 0, readAt = 0;

	RuntimeBlockInfo *tail = nullptr;
	unsigned visits = 0;
	static void run(TimerPoll *loop)
	{
		if (loop->tail)
		{
			// Allow call targets and the back edge to compile first.
			if (loop->visits >= 4 || ++loop->visits != 4)
				return;
			TimerPoll candidate;
			if (!candidate.build(loop->tail, Sh4cntx))
				return;
			*loop = std::move(candidate);
		}
		auto& c = Sh4cntx;
		if (c.cycle_counter < 0 || !c.CpuRunning || c.interrupt_pend)
			return;
		// Only include scheduler ticks that cannot dispatch a callback.
		const int ticks = std::clamp(c.sh4_sched_next / SH4_TIMESLICE, 0, 10);
		int count = (c.cycle_counter + ticks * SH4_TIMESLICE) / loop->cost - 1;
		if (count < 1)
			return;
		for (const auto& i : loop->inputs)
			if (*i.ptr != i.value)
				return;
		for (const auto& t : loop->targets)
			if (*t.first != t.second)
				return;
		for (u32 page : loop->pages)
			if (bm_RamPageHasCode(page))
				return;
		if (*loop->flag)
			return;
		// The counter decreases monotonically before underflow. Test both
		// endpoints and bound the conversion so it stays in signed range.
		float scale;
		memcpy(&scale, loop->scale, sizeof(scale));
		u32 timer;
		if (!previewCounter0(loop->readAt + (count - 1) * loop->cost, timer))
			return;
		const u32 delta = *loop->origin - timer;
		u32 first;
		if (!previewCounter0(loop->readAt, first) || first > *loop->origin || timer > first ||
		    delta >= 0x1000000u || !(scale > 0 && scale <= 64) || s32(float(delta) * scale) > s32(*loop->limit))
			return;
		c.cycle_counter -= count * loop->cost;
		if (c.cycle_counter < 0)
		{
			int elapsed = ((-c.cycle_counter + SH4_TIMESLICE - 1) / SH4_TIMESLICE) * SH4_TIMESLICE;
			c.cycle_counter += elapsed;
			c.sh4_sched_next -= elapsed;
		}
	}

	bool build(RuntimeBlockInfo *tail, Sh4Context& ctx)
	{
		if (tail->oplist.size() != 2 || tail->oplist[0].op != shop_readm || tail->oplist[1].op != shop_test)
			return false;
		// Propagate the single time-dependent value through subtraction,
		// conversion and scaling. Reject other uses and unknown side effects.
		enum Kind
		{
			Fixed,
			Timer,
			Difference,
			Converted,
			Scaled,
			Result
		};
		struct Value
		{
			u32 n = 0;
			Kind kind = Fixed;
			u32 *source = nullptr;
		};
		std::map<u32 *, Value> state;
		// Keep address and control inputs pinned. The flag, origin, scale
		// and limit can be reread if they have no other consumers.
		std::vector<u32 *> pins;
		auto pin = [&](Value v)
		{
			if (v.source)
				pins.push_back(v.source);
		};
		auto read = [&](u32 *ptr)
		{
			auto it = state.find(ptr);
			if (it != state.end())
				return it->second;
			u32 value;
			memcpy(&value, ptr, 4);
			inputs.push_back({ptr, value});
			return state[ptr] = Value{value, Fixed, ptr};
		};
		auto arg = [&](const shil_param& p)
		{
			return p.is_null() ? Value{} : p.is_imm() ? Value{p._imm} : read(p.reg_ptr(ctx));
		};
		auto valid = [](const shil_param& p)
		{
			return p.is_r32() && ((p._reg >= reg_r0 && p._reg <= reg_r15) || p._reg == reg_pr ||
			                      p._reg == reg_fpul || (p._reg >= reg_fr_0 && p._reg <= reg_fr_15));
		};
		auto block = tail;
		for (int step = 0; step < 16; ++step)
		{
			if (!block->read_only || pollIrDiscarded(block) || block->temp_block || block->has_jcond || !block->guest_cycles ||
			    block->oplist.size() > 24)
				return false;
			cost += block->guest_cycles;
			u32 pc = 0;
			bool test = false;
			for (const auto& op : block->oplist)
			{
				for (auto p : {&op.rs1, &op.rs2, &op.rs3})
					if (!p->is_null() && !p->is_imm() && !valid(*p))
						return false;
				if (!op.rd2.is_null() || op.rs1.is_null())
					return false;
				const auto a = arg(op.rs1), b = arg(op.rs2), off = arg(op.rs3);
				pin(off);
				if (op.op != shop_mov32 && op.op != shop_test && !(op.op == shop_sub && b.kind == Timer))
					pin(a);
				if (op.op != shop_setgt && op.op != shop_test && op.op != shop_fmul)
					pin(b);
				Value out;
				if (off.kind != Fixed || (b.kind != Fixed && op.op != shop_sub))
					return false;
				switch (op.op)
				{
				case shop_writem:
				case shop_readm:
				{
					u32 addr = a.n + off.n;
					if (a.kind != Fixed || op.size != 4 || (addr & 3))
						return false;
					if (addr == (TMU_TCNT0_addr | 0xe0000000u) && op.op == shop_readm && !readAt)
					{
						readAt = cost;
						out.kind = Timer;
						break;
					}
					if (!IsOnRam(addr))
						return false;
					auto ptr = (u32 *)GetMemPtr(addr, 4);
					if (!ptr)
						return false;
					if (op.op == shop_writem)
					{
						if (!op.rd.is_null() || !op.rs2.is_r32i())
							return false;
						state[ptr] = b;
						pages.push_back((addr & RAM_MASK) & ~(PAGE_SIZE - 1));
						continue;
					}
					out = read(ptr);
					break;
				}
				case shop_mov32:
					out = a;
					break;
				case shop_sub:
				case shop_add:
					if (a.kind != Fixed)
						return false;
					if (b.kind == Timer && op.op == shop_sub && a.source && !origin)
					{
						origin = a.source;
						out.kind = Difference;
					}
					else if (b.kind == Fixed)
						out.n = a.n + (op.op == shop_add ? b.n : -b.n);
					else
						return false;
					break;
				case shop_cvt_i2f_n:
					if (a.kind != Difference)
						return false;
					out.kind = Converted;
					break;
				case shop_fmul:
					if (a.kind != Converted || !b.source || scale)
						return false;
					scale = b.source;
					out.kind = Scaled;
					break;
				case shop_cvt_f2i_t:
					if (a.kind != Scaled)
						return false;
					out.kind = Result;
					break;
				case shop_jdyn:
					if (a.kind != Fixed || pc || (!op.rs2.is_null() && !op.rs2.is_imm()))
						return false;
					pc = a.n + b.n;
					continue;
				case shop_test:
					if (test || block != tail || a.kind != Fixed || !a.source || a.source != b.source ||
					    op.rd._reg != reg_sr_T)
						return false;
					flag = a.source;
					test = true;
					continue;
				case shop_setgt:
					if (test || block == tail || a.kind != Result || !b.source || limit || op.rd._reg != reg_sr_T)
						return false;
					limit = b.source;
					test = true;
					continue;
				default:
					return false;
				}
				if (!valid(op.rd))
					return false;
				state[op.rd.reg_ptr(ctx)] = out;
			}
			switch (block->BlockType)
			{
			case BET_DynamicCall:
			case BET_DynamicRet:
			case BET_DynamicJump:
				if (!pc || test)
					return false;
				break;
			case BET_StaticCall:
			case BET_StaticJump:
				if (test || pc)
					return false;
				pc = block->BranchBlock;
				break;
			case BET_Cond_1:
				if (!test || pc)
					return false;
				pc = block == tail ? block->BranchBlock : block->NextBlock;
				break;
			default:
				return false;
			}
			if (pc == tail->vaddr)
			{
				if (!flag || !limit || !scale || !origin || cost > SH4_TIMESLICE / 2)
					return false;
				for (const auto& g : inputs)
				{
					if (state[g.ptr].kind != Fixed || state[g.ptr].n != g.value)
						return false;
					if (state[g.ptr].source != g.ptr)
						pin(state[g.ptr]);
				}
				inputs.erase(std::remove_if(inputs.begin(), inputs.end(),
				                            [&](const Guard& g)
				                            {
					                            return (g.ptr == origin || g.ptr == limit || g.ptr == scale ||
					                                    g.ptr == flag) &&
					                                   state[g.ptr].source == g.ptr &&
					                                   std::find(pins.begin(), pins.end(), g.ptr) == pins.end();
				                            }),
				             inputs.end());
				return true;
			}
			if (!IsOnRam(pc) || (pc & 1))
				return false;
			auto next = bm_GetBlock(pc);
			if (!next || next->vaddr != pc)
				return false;
			auto slot = &p_sh4rcb->fpcb[(pc >> 1) & FPCB_MASK];
			targets.emplace_back(slot, *slot);
			block = next.get();
		}
		return false;
	}
};
