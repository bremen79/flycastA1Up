// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

// Compile a guarded path through a store-queue producer and its loop latch.
// All guards precede guest-visible effects. The original blocks still handle
// exits, scheduler boundaries, ordinary memory and unexpected alignment.
static void emitQueueTrace(Arm32Assembler& a, const RuntimeBlockInfo& block)
{
	const auto& ops = block.oplist;
	if (!block.read_only || block.temp_block || !block.has_jcond || block.BlockType != BET_Cond_1 ||
	    ops.size() < 12 || ops.size() > 32 || ops.back().op != shop_writem || !IsOnRam(block.vaddr) ||
	    !block.guest_cycles || block.guest_cycles > 128)
		return;
	auto gp = [](const shil_param& p) { return p.is_r32i() && p._reg >= reg_r0 && p._reg <= reg_r15; };
	auto pair = [](const shil_param& p)
	{ return p.is_r64f() && p._reg >= reg_fr_0 && p._reg < reg_fr_15 && !((p._reg - reg_fr_0) & 1); };
	auto fp = [](const shil_param& p) { return p.is_r32f() && p._reg >= reg_fr_0 && p._reg <= reg_fr_15; };
	const auto& header = ops.back();
	if (!gp(header.rs1) || !gp(header.rs2) || header.size != 4 || !header.rs3.is_null())
		return;
	const auto queue = header.rs1._reg;
	if (header.rs2._reg == queue)
		return;
	const shil_opcode *load = nullptr, *test = nullptr;
	unsigned decrements = 0, writes = 0;
	for (size_t i = 0; i + 1 < ops.size(); ++i)
	{
		const auto& op = ops[i];
		if (!op.rd2.is_null() || !op.rs3.is_null())
			return;
		switch (op.op)
		{
			case shop_readm:
				if (load || !gp(op.rs1) || op.rs1._reg == queue || !pair(op.rd) || op.size != 8)
					return;
				load = &op;
				break;
			case shop_mov32:
				if (!fp(op.rd) || !op.rs1.is_imm() || op.rs1._imm != 0)
					return;
				break;
			case shop_fmul:
				if (!fp(op.rd) || !fp(op.rs1) || !fp(op.rs2))
					return;
				break;
			case shop_sub:
				if (!gp(op.rd) || op.rd._reg != queue || !gp(op.rs1) || op.rs1._reg != queue || !op.rs2.is_imm() ||
				    op.rs2._imm != 8 || decrements != writes)
					return;
				++decrements;
				break;
			case shop_writem:
				if (op.size != 8 || !gp(op.rs1) || op.rs1._reg != queue || !pair(op.rs2) ||
				    decrements != writes + 1 || writes >= 4)
					return;
				++writes;
				break;
			case shop_test:
				if (test || !gp(op.rs1) || !gp(op.rs2) || op.rs1._reg != op.rs2._reg || op.rs1._reg == queue ||
				    !op.rd.is_r32i() || op.rd._reg != reg_sr_T)
					return;
				test = &op;
				break;
			case shop_jcond:
				if (!test || i + 2 != ops.size() || !op.rs1.is_r32i() || op.rs1._reg != reg_sr_T)
					return;
				break;
			default:
				return;
		}
	}
	if (!test || !load || writes != 4 || decrements != 4 || ops[ops.size() - 2].op != shop_jcond)
		return;

	// Only decode a bounded load / branch / PREF latch on the same protected
	// page. Invalidation of the producer therefore covers both blocks.
	u32 latchPc = block.NextBlock;
	if (((latchPc ^ block.vaddr) & ~PAGE_MASK) || (latchPc & PAGE_MASK) > PAGE_SIZE - 6)
		return;
	const u8* code = GetMemPtr(latchPc, 6);
	if (!code)
		return;
	u16 words[3];
	memcpy(words, code, sizeof(words));
	if ((words[0] & 0xf00f) != 0xf009 || (words[1] & 0xf000) != 0xa000 || (words[2] & 0xf0ff) != 0x0083)
		return;
	RuntimeBlockInfo latch{};
	bool ok = latch.Setup(latchPc, block.fpu_cfg, true);
	// Speculative decode has no entry in the block manager's page counts.
	latch.sh4_code_size = 0;
	if (!ok || latch.BlockType != BET_StaticJump || latch.oplist.size() != 3 || latch.BranchBlock >= block.vaddr ||
	    latch.guest_cycles > 127)
		return;
	const auto& next = latch.oplist[0];
	const auto& inc = latch.oplist[1];
	const auto& send = latch.oplist[2];
	if (next.op != shop_readm || !pair(next.rd) || next.size != 8 || !next.rs3.is_null() || !gp(next.rs1) ||
	    next.rs1._reg == queue || inc.op != shop_add || !gp(inc.rd) || inc.rd._reg != next.rs1._reg ||
	    !gp(inc.rs1) || inc.rs1._reg != inc.rd._reg || !inc.rs2.is_imm() || inc.rs2._imm != 8 ||
	    send.op != shop_pref || !gp(send.rs1) || send.rs1._reg != queue)
		return;

	Label fallback;
	a.Ldr(r1, MemOperand(r8, ctxOffset(cycle_counter)));
	a.Cmp(r1, block.guest_cycles);
	a.B(lt, &fallback);
	a.loadSh4Reg(r0, test->rs1._reg);
	a.Cmp(r0, 0);
	a.B(eq, &fallback);
	a.loadSh4Reg(r5, queue);
	a.Sub(r5, r5, 32);
	a.Lsr(r0, r5, 26);
	a.Cmp(r0, 0x38);
	a.B(ne, &fallback);
	a.Tst(r5, 31);
	a.B(ne, &fallback);
	// Only cached, aligned main RAM. No MMIO, fault rewrites or page splits.
	auto ram = [&](Register addr, const shil_param& p)
	{
		a.loadSh4Reg(addr, p._reg);
		a.Lsr(r0, addr, 26);
		a.Cmp(r0, 0x23);
		a.B(ne, &fallback);
		a.Tst(addr, 7);
		a.B(ne, &fallback);
		a.Bic(r0, addr, 0xe0000000);
		a.Add(r0, r0, r8);
	};
	ram(r6, load->rs1);
	a.Vldr(d4, MemOperand(r0));
	ram(r7, next.rs1);
	a.Vldr(d5, MemOperand(r0));
	a.Sub(r1, r1, block.guest_cycles + latch.guest_cycles);
	a.Str(r1, MemOperand(r8, ctxOffset(cycle_counter)));
	a.loadSh4Reg(r2, header.rs2._reg);

	// D0..3 hold the packet. D8..15 cache guest FR pairs. Snapshot each
	// payload at its original store, but commit only the final result.
	unsigned valid = 0, dirty = 0, slot = 4;
	auto index = [](const shil_param& p) { return unsigned(p._reg - reg_fr_0); };
	auto read = [&](unsigned n)
	{
		unsigned bit = 1u << n;
		if (!(valid & bit))
			a.Vldr(SRegister(16 + n), MemOperand(r8, ctxOffset(fr) + 4 * n));
		valid |= bit;
	};
	for (const auto& op : ops)
	{
		if (op.op == shop_readm)
		{
			unsigned n = index(op.rd);
			a.Vmov(DRegister(8 + n / 2), d4);
			dirty |= 3u << n;
		}
		else if (op.op == shop_fmul)
		{
			read(index(op.rs1));
			read(index(op.rs2));
			a.Vmul(F32, SRegister(16 + index(op.rd)), SRegister(16 + index(op.rs1)), SRegister(16 + index(op.rs2)));
			dirty |= 1u << index(op.rd);
		}
		else if (op.op == shop_mov32)
		{
			a.Mov(r0, 0);
			a.Vmov(SRegister(16 + index(op.rd)), r0);
			dirty |= 1u << index(op.rd);
		}
		else if (op.op == shop_writem && op.size == 8)
		{
			unsigned n = index(op.rs2);
			if (--slot == 0)
			{
				// The final word store overwrites this pair's low lane.
				read(n + 1);
				a.Vmov(s1, SRegister(17 + n));
				a.Vmov(s0, r2);
			}
			else
			{
				read(n);
				read(n + 1);
				a.Vmov(DRegister(slot), DRegister(8 + n / 2));
			}
		}
		valid |= dirty;
	}
	dirty &= ~(3u << index(next.rd));
	for (unsigned i = 0; i < 16; ++i)
		if (dirty & (1u << i))
			a.Vstr(SRegister(16 + i), MemOperand(r8, ctxOffset(fr) + 4 * i));
	a.Vstr(d5, MemOperand(r8, next.rd.reg_nofs()));
	a.Add(r7, r7, 8);
	a.storeSh4Reg(r7, next.rs1._reg);
	a.storeSh4Reg(r5, queue);
	a.Mov(r0, 0);
	a.storeSh4Reg(r0, reg_sr_T);
	a.Sub(r1, r8, sizeof(Sh4Context));
	a.And(r0, r5, 32);
	a.Add(r0, r0, r1);
	a.Vstm(r0, NO_WRITE_BACK, DRegisterList(d0, 4));
	a.Mov(r0, r5);
	a.Ldr(r2, MemOperand(r8, ctxOffset(doSqWrite)));
	a.Blx(r2);
	a.Mov(r4, latch.BranchBlock);
	a.Sub(r2, r8, -rcbOffset(fpcb));
	a.Ubfx(r1, r4, 1, 24);
	a.Ldr(pc, MemOperand(r2, r1, LSL, 2));
	a.Bind(&fallback);
}
