// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

// Acyclic forward SHIL region with one store-queue back edge. The ordinary
// block remains the entry fallback. A side exit resumes at a block boundary.
namespace vertex_loop
{
using Block = RuntimeBlockInfo;

static bool gp(const shil_param& p)
{
	return p.is_r32i() && p._reg >= reg_r0 && p._reg <= reg_r15;
}

static bool fr(const shil_param& p)
{
	return p.is_r32f() && p._reg >= reg_fr_0 && p._reg <= reg_fr_15;
}

static bool pair(const shil_param& p)
{
	return p.is_r64f() && p._reg >= reg_fr_0 && p._reg < reg_fr_15 && !((p._reg - reg_fr_0) & 1);
}

static bool vec(const shil_param& p)
{
	return p.is_r32fv() == 4 && p._reg >= reg_fr_0 && p._reg <= reg_fr_12 && !((p._reg - reg_fr_0) & 3);
}

static bool integer(const shil_param& p)
{
	return gp(p) || (p.is_r32i() && p._reg == reg_fpul);
}

static bool flag(const shil_param& p)
{
	return p.is_r32i() && p._reg == reg_sr_T;
}

static bool imm(const shil_param& p, u32 n)
{
	return p.is_imm() && p._imm == n;
}

struct Node
{
	const Block* b = nullptr;
	int next = -1, branch = -1, queue = -1;
	Label label, exit;
};

struct Region
{
	Arm32Assembler& a;
	const Block& head;
	static constexpr int maxNodes = 21;
	// Bound code growth even for a graph with many short, divergent paths.
	unsigned remainingOps = 240;
	bool expand = true;
	bool done[maxNodes]{};
	u32 entry = 0;
	Node nodes[maxNodes];
	std::vector<std::unique_ptr<Block>> storage;
	int count = 0, back = -1;
	int score[16]{}, host[16]{};

	Label fallback, flush;

	Region(Arm32Assembler& a, const Block& b) : a(a), head(b) {}

	bool validate(Node& n)
	{
		auto& b = *n.b;
		if (!b.guest_cycles || b.guest_cycles > 100 || b.oplist.empty() || b.oplist.size() > 36 ||
		    ((b.vaddr ^ head.vaddr) & ~PAGE_MASK) || (b.vaddr & PAGE_MASK) + b.sh4_code_size > PAGE_SIZE)
			return false;
		int offset[16]{}, stores = 0;
		bool changed[16]{}, haveT = false, jumped = false;
		for (auto& op : b.oplist)
		{
			auto& d = op.rd;
			auto& x = op.rs1;
			auto& y = op.rs2;
			auto& z = op.rs3;
			if (!op.rd2.is_null() || (!z.is_null() && op.op != shop_readm))
				return false;
			if (gp(d))
				score[d._reg - reg_r0] += 2;
			if (gp(x))
				score[x._reg - reg_r0]++;
			if (gp(y))
				score[y._reg - reg_r0]++;
			if (flag(d))
			{
				if (jumped)
					return false;
				haveT = true;
			}
			switch (op.op)
			{
			case shop_readm:
				if (!gp(x) || changed[x._reg - reg_r0] || !y.is_null() ||
				    (!z.is_null() && (!gp(z) || changed[z._reg - reg_r0] || offset[z._reg - reg_r0])) ||
				    !((op.size == 8 && pair(d)) || (op.size == 4 && (gp(d) || fr(d)))))
					return false;
				break;
			case shop_writem:
				if (!gp(x) || changed[x._reg - reg_r0])
					return false;
				if (n.queue < 0)
					n.queue = x._reg;
				if (int(x._reg) != n.queue)
					return false;
				if (stores < 4)
				{
					if (op.size != 8 || !pair(y) || offset[x._reg - reg_r0] != -8 * (stores + 1))
						return false;
				}
				else if (stores != 4 || op.size != 4 || !gp(y) || offset[x._reg - reg_r0] != -32)
					return false;
				++stores;
				break;
			case shop_pref:
				if (!gp(x) || stores)
					return false;
				break;
			case shop_mov32:
				if (!((integer(d) && (fr(x) || integer(x))) ||
				      (fr(d) && (integer(x) || imm(x, 0) || imm(x, 0x3f800000)))))
					return false;
				break;
			case shop_ftrv:
				if (!vec(d) || !vec(x) || y.is_r32fv() != 16 || y._reg != reg_xf_0)
					return false;
				break;
			case shop_fipr:
				if (!fr(d) || !vec(x) || !vec(y))
					return false;
				break;
			case shop_fadd:
			case shop_fmul:
			case shop_fdiv:
				if (!fr(d) || !fr(x) || !(fr(y) || (op.op == shop_fadd && imm(y, 0))))
					return false;
				break;
			case shop_cvt_f2i_t:
				if (!integer(d) || !fr(x))
					return false;
				break;
			case shop_add:
			case shop_sub:
				if (!gp(d) || !gp(x) || !(gp(y) || (y.is_imm() && s32(y._imm) >= -128 && s32(y._imm) <= 128)))
					return false;
				break;
			case shop_sar:
			case shop_shl:
				if (!gp(d) || !integer(x) || !y.is_imm() || y._imm < 1 || y._imm > 31)
					return false;
				break;
			case shop_seteq:
			case shop_test:
			case shop_setgt:
				if (!flag(d) || !integer(x) || !(integer(y) || imm(y, 0) || imm(y, 1) || (op.op == shop_test && imm(y, 128))))
					return false;
				break;
			case shop_fsetgt:
				if (!flag(d) || !fr(x) || !fr(y))
					return false;
				break;
			case shop_jcond:
				if (!flag(x) || !haveT || jumped)
					return false;
				jumped = true;
				break;
			case shop_xor:
				// Paired SZ toggles surround a single explicitly sized load.
				if (b.oplist.size() != 3 || b.oplist[0].op != shop_xor || b.oplist[2].op != shop_xor ||
				    b.oplist[1].op != shop_readm || !d.is_r32i() || !x.is_r32i() || d._reg != reg_fpscr ||
				    x._reg != reg_fpscr || !imm(y, 0x100000))
					return false;
				break;
			default:
				return false;
			}
			if (gp(d))
			{
				int i = d._reg - reg_r0;
				if ((op.op == shop_add || op.op == shop_sub) && d._reg == x._reg && y.is_imm())
					offset[i] += (op.op == shop_add ? 1 : -1) * s32(y._imm);
				else
					changed[i] = true;
			}
		}
		if (stores)
		{
			if (stores != 5 || b.BlockType != BET_Cond_1 || offset[n.queue - reg_r0] != -32)
				return false;
			for (auto& op : b.oplist)
			{
				auto isQ = [&](const shil_param& p) { return gp(p) && int(p._reg) == n.queue; };
				if (isQ(op.rd) || isQ(op.rs1) || isQ(op.rs2) || isQ(op.rs3))
				{
					if (op.op == shop_sub && isQ(op.rd) && isQ(op.rs1) && imm(op.rs2, 8))
						continue;
					if (op.op != shop_writem || isQ(op.rs2))
						return false;
				}
			}
		}
		if (b.BlockType == BET_StaticJump)
			return !jumped;
		return (b.BlockType == BET_Cond_0 || b.BlockType == BET_Cond_1) && haveT && jumped == b.has_jcond;
	}

	int visit(u32 pc)
	{
		// The head's page protection must also invalidate every successor.
		if (pc < head.vaddr || ((pc ^ head.vaddr) & ~PAGE_MASK) || pc - head.vaddr > 384 || pc & 1)
			return -1;
		for (int i = 0; i < count; i++)
			if (nodes[i].b->vaddr == pc)
				return done[i] ? i : -1;
		if (count == maxNodes)
			return -1;
		int id = count++;
		Node& n = nodes[id];
		if (!id)
			n.b = &head;
		else
		{
			auto& b = *storage.emplace_back(new Block{});
			bool ok = b.Setup(pc, head.fpu_cfg, true);
			n.b = &b;
			if (!ok)
				return -1;
		}
		if (n.b->oplist.size() > remainingOps || !validate(n))
			return -1;
		remainingOps -= n.b->oplist.size();
		const auto& b = *n.b;
		if (b.BlockType == BET_StaticJump)
		{
			if (b.BranchBlock == head.vaddr || (expand && b.BranchBlock > head.vaddr &&
					b.BranchBlock < head.vaddr + head.sh4_code_size && b.oplist.back().op == shop_pref))
			{
				if (back != -1 || b.oplist.back().op != shop_pref)
					return -1;
				back = id;
				n.next = 0;
				if (b.BranchBlock != head.vaddr)
					entry = b.BranchBlock;
			}
			else if ((!expand && b.BranchBlock <= pc) || (n.next = visit(b.BranchBlock)) < 0)
				return -1;
		}
		else
		{
			if (b.NextBlock <= pc || (n.next = visit(b.NextBlock)) < 0)
				return -1;
			if ((id || (expand && back >= 0)) && n.queue < 0 && ((!expand && b.BranchBlock <= pc) || (n.branch = visit(b.BranchBlock)) < 0))
				return -1;
		}
		done[id] = true;
		return id;
	}

	// Speculative blocks never joined the block manager's protected page counts.
	~Region()
	{
		for (auto& b : storage)
			b->sh4_code_size = 0;
	}

	// The forward graph has no cycles once the back edge to node zero
	// is excluded. Reserve enough cycles for its longest path, but debit
	// only the blocks actually executed.
	unsigned cost(int i) const
	{
		auto& n = nodes[i];
		if (i == back) return 0;
		return n.b->guest_cycles + std::max(n.next > 0 ? cost(n.next) : 0, n.branch > 0 ? cost(n.branch) : 0);
	}

	Register get(const shil_param& p, Register scratch)
	{
		if (gp(p) && host[p._reg - reg_r0])
			return Register(host[p._reg - reg_r0]);
		a.loadSh4Reg(scratch, p._reg);
		return scratch;
	}

	Register dst(const shil_param& p)
	{
		return gp(p) && host[p._reg - reg_r0] ? Register(host[p._reg - reg_r0]) : r2;
	}

	void save(const shil_param& p, Register v)
	{
		if (!gp(p) || !host[p._reg - reg_r0])
			a.storeSh4Reg(v, p._reg);
	}

	void sync(bool load)
	{
		for (int i = 0; i < 16; i++)
			if (host[i])
			{
				if (load)
					a.loadSh4Reg(Register(host[i]), reg_r0 + i);
				else
					a.storeSh4Reg(Register(host[i]), reg_r0 + i);
			}
		a.Sub(r0, r8, -ctxOffset(fr));
		if (load)
			a.Vldm(r0, NO_WRITE_BACK, DRegisterList(d8, 8));
		else
			a.Vstm(r0, NO_WRITE_BACK, DRegisterList(d8, 8));
	}

	// Check all accesses before changing guest state. validate() proves that
	// each address is an entry register plus a known delta and optional index.
	// Direct loads only accept aligned P1 RAM. Other mappings need normal handlers.
	void guards(Node& n)
	{
		int off[16]{};
		if (n.queue >= 0)
		{
			auto q = get(shil_param(Sh4RegType(n.queue)), r0);
			a.Sub(r1, q, 32);
			a.Lsr(r2, r1, 26);
			a.Cmp(r2, 56);
			a.Tst(eq, r1, 31);
			a.B(ne, &n.exit);
		}
		for (auto& op : n.b->oplist)
		{
			auto& x = op.rs1;
			if (op.op == shop_readm)
			{
				auto base = get(x, r0);
				int delta = off[x._reg - reg_r0];
				if (!op.rs3.is_null())
				{
					a.Add(r2, base, get(op.rs3, r1));
					base = r2;
				}
				if (delta)
				{
					a.Add(r2, base, delta);
					base = r2;
				}
				a.Lsr(r3, base, 26);
				a.Cmp(r3, 35);
				a.Tst(eq, base, op.size - 1);
				a.B(ne, &n.exit);
			}
			if ((op.op == shop_add || op.op == shop_sub) && op.rd._reg == x._reg && op.rs2.is_imm())
				off[x._reg - reg_r0] += (op.op == shop_add ? 1 : -1) * s32(op.rs2._imm);
		}
	}

	// LR holds a private TA write cursor until the next observable boundary.
	void commitCursor()
	{
		a.Mov(r1, u32(uintptr_t(&ta_tad)));
		a.Str(lr, MemOperand(r1, offsetof(tad_context, thd_data)));
	}

	void reload()
	{
		a.Sub(r0, r8, -ctxOffset(xf));
		a.Vldm(r0, NO_WRITE_BACK, DRegisterList(d16, 8));
		a.Mov(r1, u32(uintptr_t(&ta_tad)));
		a.Ldr(lr, MemOperand(r1, offsetof(tad_context, thd_data)));
		a.Ldr(r2, MemOperand(r1, offsetof(tad_context, thd_root)));
		a.Mov(r1, u32(uintptr_t(ta_fsm)));
		a.Ldrb(r0, MemOperand(r1, 2048));
		// Limit zero disables direct submission. Only enter on a nonempty list.
		a.Sub(r3, lr, r2);
		a.Sub(r3, r3, 32);
		a.Cmp(r3, TA_DATA_SIZE - 32);
		a.Mov(hs, r0, 0);
		a.Cmp(r0, 1);
		a.Add(eq, r2, r2, TA_DATA_SIZE);
		a.Mov(ne, r2, 0);
		a.Mov(r0, 0);
		a.Vmov(d5, r2, r0);
	}

	bool lazyT = false;
	ConditionType predicate = al;
	void lower(const shil_opcode& op, int& store, bool latch)
	{
		auto& d = op.rd;
		auto& x = op.rs1;
		auto& y = op.rs2;
		auto f = [](const shil_param& p) { return SRegister(16 + p._reg - reg_fr_0); };
		auto v = [](const shil_param& p) { return DRegister(8 + (p._reg - reg_fr_0) / 2); };
		auto q = [](const shil_param& p) { return QRegister(4 + (p._reg - reg_fr_0) / 4); };
		auto boolean = [&](ConditionType cc)
		{
			predicate = cc;
			if (lazyT) return;
			a.Mov(r4, 0);
			a.Mov(cc, r4, 1);
		};
		switch (op.op)
		{
		case shop_readm:
		{
			auto src = get(x, r0);
			if (!op.rs3.is_null())
			{
				a.Add(r0, src, get(op.rs3, r1));
				src = r0;
			}
			a.Bic(r1, src, 0xe0000000);
			if (gp(d))
			{
				a.Ldr(dst(d), MemOperand(r8, r1));
				save(d, dst(d));
			}
			else
			{
				a.Add(r1, r8, r1);
				if (pair(d))
					a.Vldr(v(d), MemOperand(r1));
				else
					a.Vldr(f(d), MemOperand(r1));
			}
			break;
		}
		case shop_writem:
		{
			// Snapshot the SH4 values at the original store points. The low
			// word of the final pair is replaced by the packet header.
			if (store < 4)
				a.Vmov(DRegister(3 - store), v(y));
			else
			{
				a.Vmov(s0, get(y, r0));
				a.Sub(r3, r8, u32(sizeof(Sh4Context)));
				a.And(r1, get(x, r0), 32);
				a.Add(r3, r3, r1);
				a.Vstm(r3, NO_WRITE_BACK, DRegisterList(d0, 4));
			}
			++store;
			break;
		}
		case shop_pref:
		{
			Label skip;
			auto addr = get(x, r0);
			predicate = al;
			if (latch)
			{
				// Producer guards proved SQ mapping and 32-byte alignment.
				Label slow;
				a.Vmov(r1, s10);
				a.Cmp(lr, r1);
				a.B(hs, &slow);
				a.Vmov(r1, s0);
				a.Cmp(r1, 0xe0000000);
				a.B(lo, &slow);
				a.Tst(addr, 0x01800000);
				a.B(ne, &slow);
				a.Vstm(lr, WRITE_BACK, DRegisterList(d0, 4));
				a.B(&skip);
				a.Bind(&slow);
			}
			else
			{
				a.Lsr(r1, addr, 26);
				a.Cmp(r1, 56);
				a.B(ne, &skip);
			}
			a.Mov(r0, addr);
			commitCursor();
			a.Sub(r1, r8, u32(sizeof(Sh4Context)));
			a.Ldr(r2, MemOperand(r8, ctxOffset(doSqWrite)));
			a.Blx(r2);
			reload();
			a.Bind(&skip);
			break;
		}
		case shop_mov32:
			if (fr(d))
			{
				if (imm(x, 0x3f800000))
					a.Vmov(f(d), 1.f);
				else if (imm(x, 0))
				{
					a.Vmov(f(d), s11);
				}
				else
					a.Vmov(f(d), get(x, r0));
			}
			else
			{
				if (fr(x))
					a.Vmov(dst(d), f(x));
				else
					a.Mov(dst(d), get(x, r0));
				save(d, dst(d));
			}
			break;
		case shop_add:
		case shop_sub:
		{
			auto l = get(x, r0);
			if (y.is_imm())
				a.Add(dst(d), l, (op.op == shop_add ? 1 : -1) * s32(y._imm));
			else if (op.op == shop_add)
				a.Add(dst(d), l, get(y, r1));
			else
				a.Sub(dst(d), l, get(y, r1));
			save(d, dst(d));
			break;
		}
		case shop_sar:
			a.Asr(dst(d), get(x, r0), y._imm);
			save(d, dst(d));
			break;
		case shop_shl:
			a.Lsl(dst(d), get(x, r0), y._imm);
			save(d, dst(d));
			break;
		case shop_setgt:
		case shop_test:
		case shop_seteq:
		{
			auto l = get(x, r0);
			if (op.op == shop_test)
			{
				if (y.is_imm())
					a.Tst(l, y._imm);
				else
					a.Tst(l, get(y, r1));
			}
			else if (y.is_imm())
				a.Cmp(l, y._imm);
			else
				a.Cmp(l, get(y, r1));
			boolean(op.op == shop_setgt ? gt : eq);
			break;
		}
		case shop_fsetgt:
			a.Vcmp(f(x), f(y));
			a.Vmrs(RegisterOrAPSR_nzcv(APSR_nzcv), FPSCR);
			boolean(gt);
			break;
		case shop_ftrv:
		{
			auto l = v(x);
			DRegister h(8 + (x._reg - reg_fr_0) / 2 + 1);
			a.Vmul(F32, q0, q8, l, 0);
			a.Vmla(F32, q0, q9, DRegisterLane(l, 1));
			a.Vmla(F32, q0, q10, DRegisterLane(h, 0));
			a.Vmla(F32, q0, q11, DRegisterLane(h, 1));
			a.Vmov(v(d), d0);
			a.Vmov(DRegister(8 + (d._reg - reg_fr_0) / 2 + 1), d1);
			break;
		}
		case shop_fipr:
			a.Vmul(F32, q0, q(x), q(y));
			a.Vpadd(F32, d0, d0, d1);
			a.Vpadd(F32, d0, d0, d0);
			a.Vmov(f(d), s0);
			break;
		case shop_fadd:
			if (fr(y))
				a.Vadd(F32, f(d), f(x), f(y));
			else
			{
				a.Vadd(F32, f(d), f(x), s11);
			}
			break;
		case shop_fmul:
			a.Vmul(F32, f(d), f(x), f(y));
			break;
		case shop_fdiv:
			a.Vdiv(F32, f(d), f(x), f(y));
			break;
		case shop_cvt_f2i_t:
		{
			predicate = al;
			auto t = dst(d);
			a.Vcvt(S32, F32, s0, f(x));
			a.Vmov(t, s0);
			a.Mvn(r0, 127);
			a.Sub(r0, r0, 0x80000000);
			a.Cmp(t, r0);
			a.Mvn(gt, t, 0xf8000000);
			a.Vcmp(f(x), f(x));
			a.Vmrs(RegisterOrAPSR_nzcv(APSR_nzcv), FPSCR);
			a.Mov(ne, t, 0x80000000);
			save(d, t);
			break;
		}
		case shop_jcond: // T remains live through the delay slot.
		case shop_xor:   // Validated pair of FPSCR.SZ toggles.
			break;
		default:
			break; // Unsupported opcodes are rejected by validate().
		}
	}

	bool compile()
	{
		if (build()) return true;
		if (back < 0) return false;
		Region fallbackRegion(a, head);
		fallbackRegion.expand = false;
		return fallbackRegion.build();
	}

	bool build()
	{
		if (!head.read_only || head.temp_block || !IsOnRam(head.vaddr))
			return false;
		bool packet = false;

		if (visit(head.vaddr) != 0 || back < 0)
			return false;
		int inner = 0;
		if (entry)
		{
			inner = visit(entry);
			if (inner < 1 || nodes[inner].queue >= 0 || nodes[inner].b->BlockType != BET_Cond_1)
				return false;
		}
		const unsigned maxCycles = std::max(cost(0), cost(inner));
		if (maxCycles > 128)
			return false;
		for (int i = 0; i < count; i++)
		{
			if (nodes[i].queue < 0)
				continue;
			if (nodes[i].next != back)
				return false;
			packet = true;
		}
		if (!packet)
			return false;
		if (nodes[back].b->oplist.size() != 3 || nodes[back].b->oplist[0].op != shop_readm ||
		    nodes[back].b->oplist[1].op != shop_add)
			return false;
		// Only producers of the same packet may reach the latch. D0-D3
		// must stay live from the first paired write through the send.
		const auto& tail = nodes[back].b->oplist;
		const auto queue = tail.back().rs1._reg;
		if (tail[0].rd._reg == queue || tail[1].rd._reg == queue)
			return false;
		for (int i = 0; i < count; ++i)
		{
			const auto& n = nodes[i];
			if (n.branch == back || (n.next == back && n.queue != int(queue)))
				return false;
			if (n.queue < 0)
				continue;
			bool started = false;
			for (const auto& op : n.b->oplist)
			{
				started |= op.op == shop_writem;
				if (started && op.op != shop_writem && op.op != shop_sub &&
						op.op != shop_test && op.op != shop_jcond && op.op != shop_fmul)
					return false;
			}
		}
		// Keep T in r4, cycles in r5, and the five busiest integer registers
		// in the remaining callee-saved registers. r8 is the context base.
		// D8-D15 retain the guest FR bank across the TA callback.
		for (int r : {6, 7, 9, 10, 11})
		{
			int best = std::max_element(score, score + 16) - score;
			if (!score[best])
				break;
			host[best] = r;
			score[best] = 0;
		}
		a.Ldr(r2, MemOperand(r8, ctxOffset(doSqWrite)));
		a.Mov(r1, u32(uintptr_t(&ta_storeQueueNoElan)));
		a.Cmp(r2, r1);
		a.B(ne, &fallback);
		a.Ldr(r5, MemOperand(r8, ctxOffset(cycle_counter)));
		a.Cmp(r5, maxCycles);
		a.B(lt, &fallback);
		sync(true);

		reload();
		a.loadSh4Reg(r4, reg_sr_T);
		// Infer the T value at each destination from its incoming branches.
		// Unknown joins and static transfers retain physical T in r4.
		int incoming[maxNodes];
		std::fill_n(incoming, maxNodes, -2);
		auto merge = [&](int id, int t) {
			if (id < 0) return;
			if (incoming[id] == -2) incoming[id] = t;
			else if (incoming[id] != t) incoming[id] = -1;
		};
		for (int j = 0; j < count; ++j)
		{
			auto& from = nodes[j];
			if (from.b->BlockType == BET_StaticJump)
				merge(j == back ? inner : from.next, -1);
			else
			{
				merge(from.next, 1 - (from.b->BlockType & 1));
				merge(from.branch, from.b->BlockType & 1);
			}
		}
		// A failed head equality establishes a nonzero register throughout
		// the graph if no later instruction writes that register.
		int nz = -1;
		if (!expand && head.BlockType == BET_Cond_1)
			for (auto& op : head.oplist)
			{
				if (gp(op.rd) && int(op.rd._reg) == nz) nz = -1;
				if (flag(op.rd))
					nz = op.op == shop_seteq && gp(op.rs1) && imm(op.rs2, 0) ? int(op.rs1._reg) : -1;
			}
		for (int j = 1; j < count; ++j)
			for (auto& op : nodes[j].b->oplist)
				if (gp(op.rd) && int(op.rd._reg) == nz) nz = -1;
		for (int i = 0; i < count; i++)
		{
			Node& n = nodes[i];
			auto& b = *n.b;
			a.Bind(&n.label);
			guards(n);
			predicate = al;
			bool knownFalse = false;
			lazyT = b.BlockType != BET_StaticJump && incoming[n.next] >= 0 &&
				(n.branch < 0 || incoming[n.branch] >= 0);
			for (auto& op : b.oplist)
			{
				if (flag(op.rd))
				{
					knownFalse = i && op.op == shop_test && gp(op.rs1) && gp(op.rs2)
						&& int(op.rs1._reg) == nz && op.rs1._reg == op.rs2._reg;
				}
			}
			bool clobber = false;
			for (auto& op : b.oplist)
			{
				if (flag(op.rd)) clobber = false;
				if (op.op == shop_pref || op.op == shop_cvt_f2i_t) clobber = true;
			}
			lazyT &= !clobber;
			// A static transfer may propagate the input out of this node.
			if (b.BlockType == BET_StaticJump && incoming[i] >= 0)
				a.Mov(r4, incoming[i]);
			knownFalse &= n.queue >= 0 && b.BlockType == BET_Cond_1 && !lazyT;
			a.Sub(r5, r5, b.guest_cycles);
			int stores = 0;
			// Descending packet writes use one base, and commit the guest pointer once.
			int delta = 0;
			for (size_t k = 0; k < b.oplist.size(); ++k)
			{
				auto& op = b.oplist[k];
				if (knownFalse && flag(op.rd)) continue;
				if (op.op == shop_readm && pair(op.rd) && op.rs3.is_null() && k + 2 < b.oplist.size())
				{
					auto& inc = b.oplist[k+1];
					auto& read = b.oplist[k+2];
					if (inc.op == shop_add && inc.rd._reg == op.rs1._reg && inc.rs1._reg == op.rs1._reg &&
					    imm(inc.rs2, 8) && read.op == shop_readm && read.rs1._reg == op.rs1._reg &&
					    read.rs3.is_null() && pair(read.rd))
					{
						a.Bic(r1, get(op.rs1, r0), 0xe0000000);
						a.Add(r1, r8, r1);
						a.Vldr(DRegister(8 + (op.rd._reg - reg_fr_0)/2), MemOperand(r1));
						a.Vldr(DRegister(8 + (read.rd._reg - reg_fr_0)/2), MemOperand(r1, 8));
						lower(inc, stores, false);
						k += 2;
						continue;
					}
				}
				if (n.queue >= 0 && op.op == shop_sub && int(op.rd._reg) == n.queue)
				{
					delta += 8;
					if (delta == 8)
					{
						auto base = get(op.rs1, r0);
						a.Sub(dst(op.rd), base, 32);
						save(op.rd, dst(op.rd));
					}
				}
				else
					lower(op, stores, i == back);
			}
			if (knownFalse)
				a.Mov(r4, 0);
			else if (b.BlockType != BET_StaticJump)
			{
				ConditionType take = eq;
				if (predicate == al)
					a.Cmp(r4, b.BlockType & 1);
				else
					take = (b.BlockType & 1) ? predicate : (predicate == gt ? le : ne);
				if (n.branch >= 0)
					a.B(take, &nodes[n.branch].label);
				else
				{
					Label skip;
					a.B(take == eq ? ne : take == ne ? eq : take == le ? gt : le, &skip);
					if (lazyT) a.Mov(r4, b.BlockType & 1);
					a.Mov(r3, b.BranchBlock);
					a.B(&flush);
					a.Bind(&skip);
				}
			}
			if (!n.next)
			{
				a.Cmp(r5, maxCycles);
				a.B(lt, &nodes[inner].exit);
			}
			if (n.next != i + 1)
				a.B(&nodes[n.next ? n.next : inner].label);
		}
		for (int i = 0; i < count; i++)
		{
			auto& n = nodes[i];
			a.Bind(&n.exit);
			if (incoming[i] >= 0) a.Mov(r4, incoming[i]);
			a.Mov(r3, n.b->vaddr);
			a.B(&flush);
		}
		// r3 holds the first unexecuted guest PC. A head exit must resume
		// after the region to avoid re-entering it with a failed guard.
		a.Bind(&flush);
		commitCursor();
		sync(false);
		a.storeSh4Reg(r4, reg_sr_T);
		a.Str(r5, MemOperand(r8, ctxOffset(cycle_counter)));
		a.Mov(r4, r3);
		a.Cmp(r4, head.vaddr);
		a.B(eq, &fallback);
		a.Sub(r2, r8, -rcbOffset(fpcb));
		a.Ubfx(r1, r4, 1, 24);
		a.Ldr(pc, MemOperand(r2, r1, LSL, 2));
		a.Bind(&fallback);
		return true;
	}
};
} // namespace vertex_loop
