// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include <algorithm>

// A polling loop can include code on writable pages. Keep the exact
// bytes used by the translator, independently of the normal block checks.
struct PollPath
{
	struct Code {
		const u8 *source;
		std::vector<u8> bytes;
		u32 offset;
	};
	std::vector<Code> code;
	std::vector<std::pair<int, u32>> starts;

	bool record(RuntimeBlockInfo *block, int elapsed);
};

// Specialize short integer loops on the current invariant inputs. At the
// loop test, one RAM word is symbolic. Only its nonzero test and a single
// decrement may depend on that word. All other values are guarded constants.
struct Countdown {
	struct Guard { u32 *ptr; u32 expected; };
	std::vector<Guard> inputs;
	// Two values sampled from a timer can both change between timeslices.
	// Only their equality matters if neither is used in any other operation.
	u32 *lhs = nullptr, *rhs = nullptr;
	std::vector<std::pair<void **, void *>> targets;
	std::vector<u32> pages;
	u32 *counter = nullptr;
	int cost = 0;

	static void run(const Countdown *loop)
	{
		auto& cycles = Sh4cntx.cycle_counter;
		if (cycles < 0 || !Sh4cntx.CpuRunning)
			return;
		// Mirror intc_sched's no-event path. Never cross a pending IRQ
		// or a tick that would dispatch device callbacks. Bound stop latency.
		const int ticks = Sh4cntx.interrupt_pend ? 0
				: std::clamp(Sh4cntx.sh4_sched_next / SH4_TIMESLICE, 0, 10);
		const int budget = cycles + ticks * SH4_TIMESLICE;
		if (budget < 2 * loop->cost)
			return;
		if (loop->lhs && *loop->lhs != *loop->rhs)
			return;
		for (const auto& guard : loop->inputs)
			if (*guard.ptr != guard.expected)
				return;
		for (const auto& target : loop->targets)
			if (*target.first != target.second)
				return;
		for (u32 page : loop->pages)
			if (bm_RamPageHasCode(page))
				return;
		const u32 count = *loop->counter;
		if (count < 2)
			return;
		// Run at least one complete iteration normally to materialize all
		// scratch writes and registers before the next scheduler boundary.
		const u32 skip = std::min(count - 1, u32(budget / loop->cost - 1));
		*loop->counter = count - skip;
		cycles -= int(skip) * loop->cost;
		if (cycles < 0)
		{
			const int elapsed = ((-cycles + SH4_TIMESLICE - 1) / SH4_TIMESLICE) * SH4_TIMESLICE;
			cycles += elapsed;
			Sh4cntx.sh4_sched_next -= elapsed;
		}
	}

	// For a stationary poll every input must be invariant, including the
	// tested RAM word. Only a countdown may have a changing symbolic word.
	bool build(RuntimeBlockInfo *tail, Sh4Context& ctx, PollPath *poll = nullptr)
	{
		// Last load followed by tst Rn,Rn and a backwards branch if nonzero.
		const auto& ops = tail->oplist;
		if (tail->BlockType != BET_Cond_0 || tail->BranchBlock >= tail->vaddr
				|| ops.size() < 2 || ops.back().op != shop_test)
			return false;
		const auto& load = ops[ops.size()-2];
		if (load.op != shop_readm || !load.rd.is_r32i()
				|| !ops.back().rs1.is_r32i() || !ops.back().rs2.is_r32i()
				|| ops.back().rs1._reg != load.rd._reg || ops.back().rs2._reg != load.rd._reg)
			return false;

		enum Kind { Fixed, Count, Decremented };
		struct Value { u32 n = 0; Kind kind = Fixed; u32 *source = nullptr; };
		std::map<u32 *, Value> state;
		std::vector<u32 *> pinned;
		auto pin = [&](Value v) { if (v.source) pinned.push_back(v.source); };
		auto read = [&](u32 *p) {
			auto it = state.find(p);
			if (it != state.end())
				return it->second;
			inputs.push_back({p, *p});
			return state[p] = Value{*p, Fixed, p};
		};
		auto validReg = [](const shil_param& p) {
			return p.is_r32i() && ((p._reg >= reg_r0 && p._reg <= reg_r15) || p._reg == reg_pr);
		};
		auto arg = [&](const shil_param& p) {
			return p.is_null() ? Value{} : p.is_imm() ? Value{p._imm} : read(p.reg_ptr(ctx));
		};
		auto *block = tail;
		unsigned writes = 0;
		for (unsigned step = 0; step < 10; ++step)
		{
			if ((!poll && !block->read_only) || pollIrDiscarded(block) || block->temp_block || block->has_jcond || block->has_fpu_op
					|| block->oplist.size() > 32 || !block->guest_cycles)
				return false;
			if (poll && !poll->record(block, cost))
				return false;
			cost += block->guest_cycles;
			bool jumped = false, tested = false;
			u32 pc = 0, t = 0;
			for (const auto& op : block->oplist)
			{
				for (auto p : {&op.rs1, &op.rs2, &op.rs3})
					if (!p->is_null() && !p->is_imm() && !validReg(*p))
						return false;
				if (!op.rd2.is_null() || op.rs1.is_null())
					return false;
				const Value a = arg(op.rs1), b = arg(op.rs2), offset = arg(op.rs3);
				if ((b.kind != Fixed && op.op != shop_writem && &op != &ops.back()) || offset.kind != Fixed)
					return false;
				if (op.op != shop_seteq && op.op != shop_mov32) {
					pin(a);
					pin(b);
				}
				pin(offset);
				Value out;
				switch (op.op)
				{
				case shop_writem:
				case shop_readm: {
					const u32 addr = a.n + offset.n;
					if (a.kind != Fixed || op.size != 4 || (addr & 3) || !IsOnRam(addr))
						return false;
					auto *p = reinterpret_cast<u32 *>(GetMemPtr(addr, 4));
					if (!p)
						return false;
					if (op.op == shop_writem)
					{
						// The decrement source is the only nonconstant store.
						if (!op.rd.is_null() || op.rs2.is_null())
							return false;
						if (p == counter && (b.kind != Decremented || ++writes != 1))
							return false;
						state[p] = b;
						const u32 page = (addr & RAM_MASK) & ~(PAGE_SIZE - 1);
						if (std::find(pages.begin(), pages.end(), page) == pages.end())
							pages.push_back(page);
						continue;
					}
					if (!poll && &op == &load)
					{
						if (state.count(p))
							return false;
						counter = p;
						state[p] = Value{0, Count};
					}
					out = read(p);
					break;
				}
				case shop_mov32: out = a; break;
				case shop_add:
				case shop_sub: {
					const u32 delta = op.op == shop_add ? b.n : -b.n;
					if (a.kind != Fixed && (a.kind != Count || delta != ~0u))
						return false;
					out = {a.n + delta, a.kind == Count ? Decremented : Fixed};
					break;
				}
				case shop_shl:
				case shop_shr:
					if (a.kind != Fixed || b.n == 0 || b.n > 31)
						return false;
					out.n = op.op == shop_shl ? a.n << b.n : a.n >> b.n;
					break;
				case shop_setab:
					if (!poll || op.rd._reg != reg_sr_T)
						return false;
					out.n = a.n > b.n;
					break;
				case shop_seteq:
					if (a.kind != Fixed) return false;
					if (!poll && lhs == nullptr && a.source && b.source && a.n == b.n) {
						lhs = a.source;
						rhs = b.source;
					}
					else {
						pin(a);
						pin(b);
					}
					out.n = a.n == b.n;
					break;
				case shop_test:
					if (&op != &ops.back() || op.rd._reg != reg_sr_T
							|| (poll ? a.n == 0 : a.kind != Count))
						return false;
					out.n = 0;
					break;
				case shop_jdyn:
					if (a.kind != Fixed || jumped || (!op.rs2.is_null() && !op.rs2.is_imm()))
						return false;
					jumped = true;
					pc = a.n + b.n;
					continue;
				default: return false;
				}
				if (op.rd.is_r32i() && op.rd._reg == reg_sr_T && out.kind == Fixed) {
					tested = true;
					t = out.n;
				}
				else if (validReg(op.rd))
					state[op.rd.reg_ptr(ctx)] = out;
				else
					return false;
			}
			switch (block->BlockType)
			{
			case BET_DynamicCall: case BET_DynamicJump: case BET_DynamicRet:
				if (!jumped) return false;
				break;
			case BET_StaticCall: case BET_StaticJump: pc = block->BranchBlock; break;
			case BET_Cond_0: case BET_Cond_1:
				if (!tested) return false;
				pc = (t == (block->BlockType & 1)) ? block->BranchBlock : block->NextBlock;
				break;
			default: return false;
			}
			if (pc == tail->vaddr)
			{
				if ((!poll && writes != 1) || cost > SH4_TIMESLICE / 2)
					return false;
				for (const auto& guard : inputs)
				{
					const auto end = state.at(guard.ptr);
					if (end.kind != Fixed || end.n != guard.expected)
						return false;
					if (end.source != guard.ptr)
						pin(end);
				}
				if (lhs && state.at(lhs).source == lhs && state.at(rhs).source == rhs) {
					inputs.erase(std::remove_if(inputs.begin(), inputs.end(), [&](const Guard& g) {
						return (g.ptr == lhs || g.ptr == rhs)
							&& std::find(pinned.begin(), pinned.end(), g.ptr) == pinned.end();
					}), inputs.end());
				}
				return true;
			}
			if (!IsOnRam(pc) || (pc & 1)) return false;
			auto next = bm_GetBlock(pc);
			if (!next || next->vaddr != pc) return false;
			auto slot = &p_sh4rcb->fpcb[(pc >> 1) & FPCB_MASK];
			targets.emplace_back(slot, *slot);
			block = next.get();
		}
		return false;
	}
};

// Specialize only loops which return to the same test with all live
// inputs unchanged. One ordinary iteration reproduces the scratch writes
// and output registers before control can leave the loop.
struct StablePoll
{
	RuntimeBlockInfo *tail;
	unsigned visits = 0;
	unsigned misses = 0;
	Countdown guards;
	PollPath path;

	explicit StablePoll(RuntimeBlockInfo *block) : tail(block) {}

	bool prepare()
	{
		// Rebuild transactionally. A transient input may not describe a
		// closed loop. Keep the old, fully guarded path in that case.
		PollPath candidatePath;
		Countdown candidate;
		if (!candidate.build(tail, Sh4cntx, &candidatePath))
			return false;
		for (u32 page : candidate.pages)
			for (const auto& span : candidatePath.code)
				if (page < span.offset + span.bytes.size() && page + PAGE_SIZE > span.offset)
					return false;
		path = std::move(candidatePath);
		guards = std::move(candidate);
		return true;
	}

	static void run(StablePoll *poll)
	{
		// Let indirect calls and returns link before following the loop.
		if (poll->visits < 8 && (++poll->visits < 8 || !poll->prepare()))
			return;
		const auto& loop = poll->guards;
		auto& ctx = Sh4cntx;
		if (!loop.cost || !ctx.CpuRunning || ctx.cycle_counter < 0 || ctx.interrupt_pend)
			return;
		const int ticks = std::clamp(ctx.sh4_sched_next / SH4_TIMESLICE, 0, 10);
		const int budget = ctx.cycle_counter + ticks * SH4_TIMESLICE;
		if (budget < 2 * loop.cost)
			return;
		// Pointers and other invariant inputs can change between phases
		// of a program. Re-specialize only after sustained guard failures,
		// then run this iteration normally even if the rebuild succeeded.
		if (poll->misses == 256)
		{
			poll->misses = 0;
			poll->prepare();
			return;
		}
		++poll->misses;
		for (const auto& input : loop.inputs)
			if (*input.ptr != input.expected)
				return;
		for (const auto& target : loop.targets)
			if (*target.first != target.second)
				return;
		for (u32 page : loop.pages)
			if (bm_RamPageHasCode(page))
				return;
		for (const auto& span : poll->path.code)
			if (memcmp(span.source, span.bytes.data(), span.bytes.size()) != 0)
				return;

		poll->misses = 0;
		const int skip = budget / loop.cost - 1;
		int remaining = ctx.cycle_counter - skip * loop.cost;
		if (remaining < 0)
		{
			// Reproduce the no-event path of intc_sched. It saves the PC
			// of the first block entered with a negative cycle counter.
			const int elapsed = ((-remaining + SH4_TIMESLICE - 1) / SH4_TIMESLICE) * SH4_TIMESLICE;
			const int boundary = (ctx.cycle_counter + elapsed - SH4_TIMESLICE) % loop.cost;
			ctx.pc = poll->path.starts.front().second;
			for (const auto& start : poll->path.starts)
				if (start.first > boundary)
				{
					ctx.pc = start.second;
					break;
				}
			remaining += elapsed;
			ctx.sh4_sched_next -= elapsed;
		}
		ctx.cycle_counter = remaining;
	}
};
