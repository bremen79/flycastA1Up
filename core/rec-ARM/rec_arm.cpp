// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
/*
	This file is part of Flycast.

    Flycast is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 2 of the License, or
    (at your option) any later version.

    Flycast is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with Flycast.  If not, see <https://www.gnu.org/licenses/>.
*/
#include "cabinet.h"
#include "types.h"

#if FEAT_SHREC == DYNAREC_JIT && HOST_CPU == CPU_ARM
#ifndef _M_ARM
#include <unistd.h>
#endif
#include <algorithm>
#include <memory>
#include <vector>
#if defined(__ANDROID__) && defined(__ARM_NEON)
#include "hw/pvr/ta.h"
#endif
#include <array>
#include <map>

#ifdef _M_ARM
#pragma push_macro("MemoryBarrier")
#pragma push_macro("Yield")
#undef MemoryBarrier
#undef Yield
#endif

#include <aarch32/macro-assembler-aarch32.h>
using namespace vixl::aarch32;

#ifdef _M_ARM
#pragma pop_macro("MemoryBarrier")
#pragma pop_macro("Yield")
#endif

#include "hw/sh4/sh4_opcode_list.h"
#include "hw/holly/sb.h"

#include "hw/sh4/sh4_mmr.h"
#include "hw/sh4/sh4_rom.h"
#include "hw/sh4/sh4_interrupts.h"
#include "hw/sh4/sh4_core.h"
#include "hw/sh4/dyna/ngen.h"
#include "hw/sh4/dyna/ssa_regalloc.h"
#include "hw/sh4/sh4_mem.h"
#include "cfg/option.h"
#include "arm_unwind.h"
#include "oslib/virtmem.h"
#include "emulator.h"

//#define CANONICALTEST

#if defined(__ANDROID__) && defined(__ARM_NEON) && !defined(STRICT_MODE) && !defined(CANONICALTEST)
#define ARM32_FAST_VECTORS
#endif

/*

	ARM ABI
		r0~r1: scratch, params, return
		r2~r3: scratch, params
		8 regs, v6 is platform dependent
			r4~r11
		r12 is "The Intra-Procedure-call scratch register"
		r13 stack
		r14 link
		r15 pc

		Registers f0-s15 (d0-d7, q0-q3) do not need to be preserved (and can be used for passing arguments or returning results in standard procedure-call variants).
		Registers s16-s31 (d8-d15, q4-q7) must be preserved across subroutine calls;
		Registers d16-d31 (q8-q15), if present, do not need to be preserved.

	Block linking
	Reg alloc
		r0~r4: scratch
		r5,r6,r7,r9,r10,r11: allocated
		r8: sh4 cntx

	fpu reg alloc
	d8:d15, single storage

*/

#ifdef __clang__
extern "C" char *stpcpy(char *dst, char const *src)
{
	size_t src_len = strlen(src);
	return (char *)memcpy(dst, src, src_len) + src_len;
}
#endif

#define rcbOffset(x) (-sizeof(Sh4RCB) + offsetof(Sh4RCB, x))
#define ctxOffset(x) (-sizeof(Sh4Context) + offsetof(Sh4Context, x))

#if defined(__ANDROID__) && !defined(STRICT_MODE)
static bool pollIrDiscarded(const RuntimeBlockInfo *block);
#include "countdown.h"
#include "timer_poll.h"
#include "pio_copy.h"
static bool enableCountdown;
#endif

struct DynaRBI : RuntimeBlockInfo
{
	DynaRBI(Sh4Context& sh4ctx, Sh4CodeBuffer& codeBuffer)
	: sh4ctx(sh4ctx), codeBuffer(codeBuffer) {}
	u32 Relink() override;

#if defined(__ANDROID__) && !defined(STRICT_MODE)
	std::unique_ptr<Countdown> loop;
	std::unique_ptr<TimerPoll> poll;
	std::unique_ptr<StablePoll> stablePoll;
	std::vector<u8> pollCode;
#endif
	// Position of the first patchable A32 branch relative to relink_offset.
	int linkOffset = -1;
	// The conditional exit can be regenerated long after the compiler's
	// intermediate instructions have been discarded.
	int lastOp = -1;
	bool lastOpSetsT = false;
	bool discardedIr = false;
	Register T_reg;
	Sh4Context& sh4ctx;
	Sh4CodeBuffer& codeBuffer;
};

#if defined(__ANDROID__) && !defined(STRICT_MODE)
static bool pollIrDiscarded(const RuntimeBlockInfo *block)
{
	return static_cast<const DynaRBI *>(block)->discardedIr;
}

#if defined(FLYCAST_MALI_G52) && defined(NDEBUG)
// Countdown and timer polls inspect other compiled blocks on demand.
// Keep a conservative superset of the operations both walkers accept.
static bool mayUsePollIr(const RuntimeBlockInfo& block)
{
	if (block.temp_block || block.has_jcond || !block.guest_cycles || block.oplist.size() > 32)
		return false;
	for (const auto& op : block.oplist)
	{
		if (!op.rd2.is_null() || op.rs1.is_null())
			return false;
		switch (op.op)
		{
		case shop_writem: case shop_readm: case shop_mov32:
		case shop_sub: case shop_add: case shop_shl: case shop_shr:
		case shop_setab: case shop_seteq: case shop_setgt:
		case shop_cvt_i2f_n: case shop_fmul: case shop_cvt_f2i_t:
		case shop_jdyn: case shop_test:
			break;
		default:
			return false;
		}
	}
	return true;
}
#endif

bool PollPath::record(RuntimeBlockInfo *block, int elapsed)
{
	if (!block->read_only)
	{
		const auto& bytes = static_cast<DynaRBI *>(block)->pollCode;
		if (bytes.empty() || !IsOnRam(block->addr))
			return false;
		const u8 *ptr = GetMemPtr(block->addr, bytes.size());
		if (!ptr || memcmp(ptr, bytes.data(), bytes.size()) != 0)
			return false;
		code.push_back({ptr, bytes, block->addr & RAM_MASK});
	}
	starts.emplace_back(elapsed, block->vaddr);
	return true;
}
#endif

static std::map<shilop, ConditionType> ccmap;
static std::map<shilop, ConditionType> ccnmap;

static const void *no_update;
static const void *intc_sched;
static const void *ngen_blockcheckfail;
static const void *ngen_LinkBlock_Generic_stub;
static const void *ngen_LinkBlock_cond_Branch_stub;
static const void *ngen_LinkBlock_cond_Next_stub;
static void (*ngen_FailedToFindBlock_)();
static void (*mainloop)(void *);
static void (*handleException)();
static void (*checkBlockFpu)();
static void (*checkBlockAddr)();

class Arm32Assembler;

struct arm_reg_alloc : RegAlloc<int, int, true>
{
	arm_reg_alloc(Arm32Assembler& ass) : ass(ass) {}

	void Preload(u32 reg, int nreg) override;
	void Writeback(u32 reg, int nreg) override;

	void Preload_FPU(u32 reg, int nreg) override;
	void Writeback_FPU(u32 reg, int nreg) override;

	SRegister mapFReg(const shil_param& prm, int index = 0)
	{
		return SRegister(mapf(prm, index));
	}
	Register mapReg(const shil_param& prm)
	{
		return Register(mapg(prm));
	}

#ifdef ARM32_FAST_VECTORS
	void beforeOp(const shil_opcode& op);
	void finishOp(shil_opcode *op);
	void drain();
private:
	// r5-r11 and s16-s31 have disjoint IDs in the ARM32 allocator.
	struct Store { int host, offset; };
	Store stores[4];
	unsigned count = 0;
	bool collecting = false;
	bool usesHost(int host) const;
	void beforeLoad(u32 reg, int host);
	void writeContext(u32 reg, int host);
#endif
private:
	Arm32Assembler& ass;
};

enum mem_op_type
{
	SZ_8,
	SZ_16,
	SZ_32I,
	SZ_32F,
	SZ_64F,
};

class Arm32Assembler : public MacroAssembler
{
	using FPBinOP = void (MacroAssembler::*)(DataType, SRegister, SRegister, SRegister);
	using FPUnOP = void (MacroAssembler::*)(DataType, SRegister, SRegister);
	using BinaryOP = void (MacroAssembler::*)(Register, Register, const Operand&);

public:
	Arm32Assembler(Sh4Context& sh4ctx, Sh4CodeBuffer& codeBuffer)
	: MacroAssembler((u8 *)codeBuffer.get(), codeBuffer.getFreeSpace(), A32), sh4ctx(sh4ctx), codeBuffer(codeBuffer), reg(*this) {}
	Arm32Assembler(Sh4Context& sh4ctx, Sh4CodeBuffer& codeBuffer, u8 *buffer, size_t size)
	: MacroAssembler(buffer, size, A32), sh4ctx(sh4ctx), codeBuffer(codeBuffer), reg(*this) {}

	void compile(RuntimeBlockInfo* block, bool force_checks, bool optimise);
	void rewrite(Register raddr, Register rt, SRegister ft, DRegister fd, bool write, bool is_sq, mem_op_type optp);
	void genMainLoop();
	void canonStart(const shil_opcode *op);
	void canonParam(const shil_opcode *op, const shil_param *par, CanonicalParamType tp);
	void canonCall(const shil_opcode *op, void *function);
	void canonFinish(const shil_opcode *op);

	void loadSh4Reg(Register Rt, u32 Sh4_Reg)
	{
		const int shRegOffs = getRegOffset((Sh4RegType)Sh4_Reg) - sizeof(Sh4Context);

		Ldr(Rt, MemOperand(r8, shRegOffs));
	}

	void storeSh4Reg(Register Rt, u32 Sh4_Reg)
	{
		const int shRegOffs = getRegOffset((Sh4RegType)Sh4_Reg) - sizeof(Sh4Context);

		Str(Rt, MemOperand(r8, shRegOffs));
	}

	void Finalize()
	{
		FinalizeCode();
		virtmem::flush_cache(GetBuffer()->GetStartAddress<void *>(), GetCursorAddress<u8 *>() - 1,
				GetBuffer()->GetStartAddress<void *>(), GetCursorAddress<u8 *>() - 1);
	}

	void jump(const void *code, ConditionType cond = al)
	{
		ptrdiff_t offset = reinterpret_cast<uintptr_t>(code) - GetBuffer()->GetStartAddress<uintptr_t>();
		verify((offset & 3) == 0);
		if (offset < -32 * 1024 * 1024 || offset >= 32 * 1024 * 1024)
		{
			WARN_LOG(DYNAREC, "jump offset too large: %d", offset);
			UseScratchRegisterScope scope(this);
			Register reg = scope.Acquire();
			Mov(cond, reg, (u32)code);
			Bx(cond, reg);
		}
		else
		{
			Label code_label(offset);
			B(cond, &code_label);
		}
	}

	void call(const void *code, ConditionType cond = al)
	{
		ptrdiff_t offset = reinterpret_cast<uintptr_t>(code) - GetBuffer()->GetStartAddress<uintptr_t>();
		verify((offset & 3) == 0);
		if (offset < -32 * 1024 * 1024 || offset >= 32 * 1024 * 1024)
		{
			WARN_LOG(DYNAREC, "call offset too large: %d", offset);
			UseScratchRegisterScope scope(this);
			Register reg = scope.Acquire();
			Mov(cond, reg, (u32)code);
			Blx(cond, reg);
		}
		else
		{
			Label code_label(offset);
			Bl(cond, &code_label);
		}
	}

	u32 relinkBlock(DynaRBI *block)
	{
		u32 start_offset = GetCursorOffset();
		block->linkOffset = -1;
		switch (block->BlockType)
		{
		case BET_Cond_0:
		case BET_Cond_1:
		{
			//quick opt here:
			//peek into reg alloc, store actual sr_T register to relink_data
#ifndef CANONICALTEST
			bool last_op_sets_flags = !block->has_jcond && block->lastOpSetsT
					&& ccmap.count(static_cast<shilop>(block->lastOp));
#else
			bool last_op_sets_flags = false;
#endif

			ConditionType CC = eq;

			if (last_op_sets_flags)
			{
				shilop op = static_cast<shilop>(block->lastOp);

				if ((block->BlockType & 1) == 1)
					CC = ccmap[op];
				else
					CC = ccnmap[op];
			}
			else
			{
				if (!block->has_jcond)
				{
					if (block->T_reg.IsRegister())
					{
						mov(r4, block->T_reg);
					}
					else
					{
						INFO_LOG(DYNAREC, "SLOW COND PATH %x", block->lastOp);
						loadSh4Reg(r4, reg_sr_T);
					}
				}
				cmp(r4, block->BlockType & 1);
			}
			// The CpuRunning tests are needed when transitioning to disabled mmu
			if (!mmu_enabled() && sh4ctx.CpuRunning)
			{
				block->linkOffset = GetCursorOffset() - start_offset;
				if (block->pBranchBlock)
					jump((void *)block->pBranchBlock->code, CC);
				else
					call(ngen_LinkBlock_cond_Branch_stub, CC);

				if (block->pNextBlock)
					jump((void *)block->pNextBlock->code);
				else
					call(ngen_LinkBlock_cond_Next_stub);
				nop();
				nop();
				nop();
				nop();
			}
			else
			{
				mov(Condition(CC).Negate(), r4, block->NextBlock);
				mov(CC, r4, block->BranchBlock);
				storeSh4Reg(r4, reg_nextpc);
				jump(no_update);
				// Make sure to use 6 ops in all cases
				if (isImmA32Or16Bits(block->NextBlock))
					nop();
				if (isImmA32Or16Bits(block->BranchBlock))
					nop();
			}
			break;
		}

		case BET_DynamicRet:
		case BET_DynamicCall:
		case BET_DynamicJump:
			if (!mmu_enabled() && sh4ctx.CpuRunning)
			{
				sub(r2, r8, -rcbOffset(fpcb));
				ubfx(r1, r4, 1, 24);
				ldr(pc, MemOperand(r2, r1, LSL, 2));
			}
			else
			{
				storeSh4Reg(r4, reg_nextpc);
				jump(no_update);
				nop();
			}
			break;

		case BET_StaticCall:
		case BET_StaticJump:
			if (!mmu_enabled() && sh4ctx.CpuRunning)
			{
				block->linkOffset = 0;
				if (block->pBranchBlock == nullptr)
					call(ngen_LinkBlock_Generic_stub);
				else
					call((void *)block->pBranchBlock->code);
				nop();
				nop();
				nop();
			}
			else
			{
				mov(r4, block->BranchBlock);
				storeSh4Reg(r4, reg_nextpc);
				jump(no_update);
				// Make sure to use 4 ops in all cases
				if (isImmA32Or16Bits(block->BranchBlock))
					nop();
			}
			break;

		case BET_StaticIntr:
		case BET_DynamicIntr:
			if (block->BlockType == BET_StaticIntr)
				mov(r4, block->NextBlock);
			//else -> already in r4 djump !

			storeSh4Reg(r4, reg_nextpc);
			call((void *)UpdateINTC);
			loadSh4Reg(r4, reg_nextpc);
			jump(no_update);
			break;

		default:
			ERROR_LOG(DYNAREC, "Error, Relink() Block Type: %X", block->BlockType);
			verify(false);
			break;
		}
		return GetCursorOffset() - start_offset;
	}

private:
	Register GetParam(const shil_param& param, Register raddr = r0);
	void binaryOp(shil_opcode* op, BinaryOP dtop);
	void binaryFpOp(shil_opcode* op, FPBinOP fpop);
	void unaryFpOp(shil_opcode* op, FPUnOP fpop);
	void vmem_slowpath(Register raddr, Register rt, SRegister ft, DRegister fd, mem_op_type optp, bool read);
	Register GenMemAddr(shil_opcode* op, Register raddr = r0);
	bool readMemImmediate(RuntimeBlockInfo* block, shil_opcode* op, bool optimise);
	bool writeMemImmediate(RuntimeBlockInfo* block, shil_opcode* op, bool optimise);
	// The allocator can split a guest pair across non-adjacent scalars.
	void loadFloatPair(const shil_param& dst)
	{
		const auto lo = reg.mapFReg(dst, 0);
		const auto hi = reg.mapFReg(dst, 1);
		if (!(lo.GetCode() & 1) && hi.GetCode() == lo.GetCode() + 1)
			Vldr(DRegister(lo.GetCode() / 2), MemOperand(r0));
		else
		{
			Vldr(lo, MemOperand(r0));
			Vldr(hi, MemOperand(r0, 4));
		}
	}

	void genMmuLookup(RuntimeBlockInfo* block, const shil_opcode& op, u32 write, Register& raddr);
#ifdef ARM32_FAST_VECTORS
	void transformPair(const shil_opcode& a, const shil_opcode& b);
	bool useVectors = false;
	bool matrixLoaded = false;
	u32 prefetched = 0;
#endif
	void compileOp(RuntimeBlockInfo* block, shil_opcode* op, bool optimise);

	static bool isImmA32Or16Bits(u32 v) {
		return v <= 65535 || ImmediateA32::IsImmediateA32(v);
	}

	Sh4Context& sh4ctx;
	Sh4CodeBuffer& codeBuffer;
	arm_reg_alloc reg;
	struct CC_PS
	{
		CanonicalParamType type;
		const shil_param* par;
	};
	std::vector<CC_PS> CC_pars;
};

#ifdef ARM32_FAST_VECTORS
// Delay context stores across independent scalar operations. This gives
// loads and FP results time to become available on in-order cores. Keep
// stores ordered, and commit them before guest memory, helpers and exits.
bool arm_reg_alloc::usesHost(int host) const
{
	for (unsigned i = 0; i < count; ++i)
		if (stores[i].host == host)
			return true;
	return false;
}

void arm_reg_alloc::beforeLoad(u32 reg, int host)
{
	const int offset = getRegOffset((Sh4RegType)reg) - (int)sizeof(Sh4Context);
	for (unsigned i = 0; i < count; ++i)
		if (stores[i].host == host || stores[i].offset == offset)
		{
			drain();
			return;
		}
}

void arm_reg_alloc::writeContext(u32 reg, int host)
{
	if (!collecting || count == std::size(stores))
		drain();
	stores[count++] = { host, int(getRegOffset((Sh4RegType)reg)) - int(sizeof(Sh4Context)) };
	if (!collecting)
		drain();
}

void arm_reg_alloc::drain()
{
	for (unsigned i = 0; i < count; ++i)
	{
		const auto [host, offset] = stores[i];
		const MemOperand dst(r8, offset);
		if (host < 16)
			ass.Str(Register(host), dst);
		else if (!(host & 1) && i + 1 < count && stores[i + 1].host == host + 1
				&& stores[i + 1].offset == offset + 4)
		{
			ass.Vstr(DRegister(host / 2), dst);
			++i;
		}
		else
			ass.Vstr(SRegister(host), dst);
	}
	count = 0;
}

void arm_reg_alloc::beforeOp(const shil_opcode& op)
{
	if (count == 0)
		return;
	switch (op.op)
	{
	case shop_add: case shop_sub: case shop_and: case shop_or: case shop_xor:
	case shop_shl: case shop_shr: case shop_sar: case shop_mov32:
	case shop_fadd: case shop_fsub: case shop_fmul: case shop_fneg: case shop_fabs:
		if ((op.rd.is_r32i() && !usesHost(mapReg(op.rd).GetCode()))
				|| (op.rd.is_r32f() && !usesHost(mapFReg(op.rd).GetCode())))
			return;
		break;
	default:
		break;
	}
	drain();
}

void arm_reg_alloc::finishOp(shil_opcode *op)
{
	collecting = true;
	OpEnd(op);
	collecting = false;
}
#endif

void arm_reg_alloc::Preload(u32 reg, int nreg)
{
#ifdef ARM32_FAST_VECTORS
	beforeLoad(reg, nreg);
#endif
	ass.loadSh4Reg(Register(nreg), reg);
}
void arm_reg_alloc::Writeback(u32 reg, int nreg)
{
	// jdyn keeps the dynamic PC in r4 until block exit.
	if (reg == reg_pc_dyn)
		return;
#ifdef ARM32_FAST_VECTORS
	writeContext(reg, nreg);
#else
	ass.storeSh4Reg(Register(nreg), reg);
#endif
}

void arm_reg_alloc::Preload_FPU(u32 reg, int nreg)
{
#ifdef ARM32_FAST_VECTORS
	beforeLoad(reg, nreg);
#endif
	const s32 shRegOffs = getRegOffset((Sh4RegType)reg) - sizeof(Sh4Context);

	ass.Vldr(SRegister(nreg), MemOperand(r8, shRegOffs));
}
void arm_reg_alloc::Writeback_FPU(u32 reg, int nreg)
{
#ifdef ARM32_FAST_VECTORS
	writeContext(reg, nreg);
#else
	const s32 offset = getRegOffset((Sh4RegType)reg) - sizeof(Sh4Context);
	ass.Vstr(SRegister(nreg), MemOperand(r8, offset));
#endif
}

static ArmUnwindInfo unwinder;
std::map<u32, u32 *> ArmUnwindInfo::fdes;

static u32 jmp_stack;

class Arm32Dynarec : public Sh4Dynarec
{
public:
	Arm32Dynarec() {
		sh4Dynarec = this;
	}

	void init(Sh4Context& sh4ctx, Sh4CodeBuffer& codeBuffer) override;
	void reset() override;
	RuntimeBlockInfo *allocateBlock() override;
	void handleException(host_context_t &context) override;
	bool rewrite(host_context_t& context, void *faultAddress) override;

	void mainloop(void* context) override
	{
		do {
			restarting = false;
			generate_mainloop();

			::mainloop(context);
			if (restarting && !emu.restartCpu())
				restarting = false;
		} while (restarting);
	}

	void compile(RuntimeBlockInfo* block, bool smc_check, bool optimise) override {
		ass = new Arm32Assembler(*sh4ctx, *codeBuffer);
		ass->compile(block, smc_check, optimise);
#if defined(FLYCAST_MALI_G52) && defined(NDEBUG)
		// Relinking uses only the saved exit information. Keep the SHIL
		// for block-map dumps in debug builds.
#if defined(__ANDROID__) && !defined(STRICT_MODE)
		if (mayUsePollIr(*block))
			block->oplist.shrink_to_fit();
		else
#endif
		{
			static_cast<DynaRBI *>(block)->discardedIr = true;
			std::vector<shil_opcode>().swap(block->oplist);
		}
#endif
		delete ass;
		ass = nullptr;
	}

	void canonStart(const shil_opcode *op) override {
		ass->canonStart(op);
	}
	void canonParam(const shil_opcode *op, const shil_param *param, CanonicalParamType paramType) override {
		ass->canonParam(op, param, paramType);
	}
	void canonCall(const shil_opcode *op, void *function)override {
		ass->canonCall(op, function);
	}
	void canonFinish(const shil_opcode *op) override {
		ass->canonFinish(op);
	}

private:
	void generate_mainloop();

	Sh4Context *sh4ctx = nullptr;
	Sh4CodeBuffer *codeBuffer = nullptr;
	bool restarting = false;
	Arm32Assembler *ass = nullptr;
};
static Arm32Dynarec instance;

u32 DynaRBI::Relink()
{
	// A32 direct links keep the same condition and layout. Avoid building
	// a macro assembler just to change the destination of one or two branches.
	if (linkOffset >= 0 && !mmu_enabled() && sh4ctx.CpuRunning)
	{
		auto *site = reinterpret_cast<u32 *>((u8 *)code + relink_offset + linkOffset);
		bool conditional = BlockType == BET_Cond_0 || BlockType == BET_Cond_1;
		const unsigned count = conditional ? 2 : 1;
		u32 words[2];
		for (unsigned i = 0; i < count; ++i)
		{
			auto *target = i ? pNextBlock : pBranchBlock;
			const void *stub = !conditional ? ngen_LinkBlock_Generic_stub
					: i ? ngen_LinkBlock_cond_Next_stub : ngen_LinkBlock_cond_Branch_stub;
			const void *dest = target ? (const void *)target->code : stub;
			const s32 delta = (uintptr_t)dest - (uintptr_t)(site + i) - 8;
			if ((site[i] & 0x0e000000) != 0x0a000000 || (delta & 3)
					|| delta < -0x2000000 || delta >= 0x2000000)
				goto assemble;
			// The generic static link uses BL even once resolved.
			words[i] = (site[i] & 0xf0000000) | (conditional && target ? 0x0a000000 : 0x0b000000)
					| ((u32(delta) >> 2) & 0xffffff);
		}
		if (memcmp(site, words, count * sizeof(u32)) != 0)
		{
			memcpy(site, words, count * sizeof(u32));
			auto *last = (u8 *)(site + count) - 1;
			virtmem::flush_cache(site, last, site, last);
		}
		return linkOffset + (conditional ? 24 : 16);
	}
assemble:
	Arm32Assembler ass(sh4ctx, codeBuffer, (u8 *)code + relink_offset, host_code_size - relink_offset);

	u32 size = ass.relinkBlock(this);

	ass.Finalize();

	return size;
}

Register Arm32Assembler::GetParam(const shil_param& param, Register raddr)
{
	if (param.is_imm())
	{
		Mov(raddr, param._imm);
		return raddr;
	}
	if (param.is_r32i())
		return reg.mapReg(param);

	die("Invalid parameter");
	return Register();
}

void Arm32Assembler::binaryOp(shil_opcode* op, BinaryOP dtop)
{
	Register rs1 = GetParam(op->rs1);
	
	Register rs2 = r1;
	if (op->rs2.is_imm())
	{
		if (ImmediateA32::IsImmediateA32(op->rs2._imm))
		{
			((*this).*dtop)(reg.mapReg(op->rd), rs1, Operand(op->rs2._imm));
			return;
		}
		// A negative stack offset often fits directly as a subtraction.
		if ((op->op == shop_add || op->op == shop_sub) && ImmediateA32::IsImmediateA32(-op->rs2._imm))
		{
			if (op->op == shop_add)
				Sub(reg.mapReg(op->rd), rs1, -op->rs2._imm);
			else
				Add(reg.mapReg(op->rd), rs1, -op->rs2._imm);
			return;
		}
		Mov(rs2, op->rs2._imm);
	}
	else if (op->rs2.is_r32i())
	{
		rs2 = reg.mapReg(op->rs2);
	}
	else
	{
		ERROR_LOG(DYNAREC, "ngen_Bin ??? %d", op->rs2.type);
		verify(false);
	}

	((*this).*dtop)(reg.mapReg(op->rd), rs1, rs2);
}

void Arm32Assembler::binaryFpOp(shil_opcode* op, FPBinOP fpop)
{
	SRegister rs1 = s0;
	if (op->rs1.is_imm())
	{
		Mov(r0, op->rs1._imm);
		Vmov(rs1, r0);
	}
	else
	{
		rs1 = reg.mapFReg(op->rs1);
	}

	SRegister rs2 = s1;
	if (op->rs2.is_imm())
	{
		Mov(r0, op->rs2._imm);
		Vmov(rs2, r0);
	}
	else
	{
		rs2 = reg.mapFReg(op->rs2);
	}

	((*this).*fpop)(DataType(F32), reg.mapFReg(op->rd), rs1, rs2);
}

void Arm32Assembler::unaryFpOp(shil_opcode* op, FPUnOP fpop)
{
	((*this).*fpop)(DataType(F32), reg.mapFReg(op->rd), reg.mapFReg(op->rs1));
}

void Arm32Assembler::canonStart(const shil_opcode *op)
{ 
	CC_pars.clear();
}

void Arm32Assembler::canonParam(const shil_opcode *op, const shil_param *par, CanonicalParamType tp)
{ 
	switch(tp)
	{
		case CPT_f32rv:
#ifdef __ARM_PCS_VFP
			// -mfloat-abi=hard
			if (reg.IsAllocg(*par))
				Vmov(reg.mapReg(*par), s0);
			else if (reg.IsAllocf(*par))
				Vmov(reg.mapFReg(*par), s0);
			break;
#endif

		case CPT_u32rv:
		case CPT_u64rvL:
			if (reg.IsAllocg(*par))
				Mov(reg.mapReg(*par), r0);
			else if (reg.IsAllocf(*par))
				Vmov(reg.mapFReg(*par), r0);
			else
				die("unhandled param");
			break;

		case CPT_u64rvH:
			verify(reg.IsAllocg(*par));
			Mov(reg.mapReg(*par), r1);
			break;

		case CPT_u32:
		case CPT_ptr:
		case CPT_f32:
		case CPT_sh4ctx:
			{
				CC_PS t = { tp, par };
				CC_pars.push_back(t);
			}
			break;

		default:
			die("invalid tp");
			break;
	}
}

#ifdef ARM32_FAST_VECTORS
static bool fastVectors;
#endif

void Arm32Assembler::canonCall(const shil_opcode *op, void *function)
{
	Register rd = r0;
	SRegister fd = s0;

	for (int i = CC_pars.size(); i-- > 0; )
	{
		CC_PS& param = CC_pars[i];
		if (param.type == CPT_ptr)
		{
			Mov(rd, (u32)param.par->reg_ptr(sh4ctx));
		}
		else if (param.type == CPT_sh4ctx)
		{
			Mov(rd, reinterpret_cast<uintptr_t>(&sh4ctx));
		}
		else
		{
			if (param.par->is_reg())
			{
#ifdef __ARM_PCS_VFP
				// -mfloat-abi=hard
				if (param.type == CPT_f32)
				{
					if (reg.IsAllocg(*param.par))
						Vmov(fd, reg.mapReg(*param.par));
					else if (reg.IsAllocf(*param.par))
						Vmov(fd, reg.mapFReg(*param.par));
					else
						die("Must not happen!");
					continue;
				}
#endif

				if (reg.IsAllocg(*param.par))
					Mov(rd, reg.mapReg(*param.par));
				else if (reg.IsAllocf(*param.par))
					Vmov(rd, reg.mapFReg(*param.par));
				else
					die("Must not happen!");
			}
			else
			{
				verify(param.par->is_imm());
				Mov(rd, param.par->_imm);
			}
		}
		rd = Register(rd.GetCode() + 1);
		fd = SRegister(fd.GetCode() + 1);
	}
	call(function);
	for (const CC_PS& ccParam : CC_pars)
	{
		const shil_param& prm = *ccParam.par;
		if (ccParam.type == CPT_ptr && prm.count() == 2 && reg.IsAllocf(prm) && (op->rd._reg == prm._reg || op->rd2._reg == prm._reg))
		{
			// fsca rd param is a pointer to a 64-bit reg so reload the regs if allocated
			const int shRegOffs = prm.reg_nofs();
			Vldr(reg.mapFReg(prm, 0), MemOperand(r8, shRegOffs));
			Vldr(reg.mapFReg(prm, 1), MemOperand(r8, shRegOffs + 4));
		}
	}
}

void Arm32Assembler::canonFinish(const shil_opcode *op)
{ 
	CC_pars.clear(); 
}

static mem_op_type memop_type(shil_opcode* op)
{
	bool fp32 = op->rs2.is_r32f() || op->rd.is_r32f();

	if (op->size == 1)
		return SZ_8;
	else if (op->size == 2)
		return SZ_16;
	else if (op->size == 4)
		return fp32 ? SZ_32F : SZ_32I;
	else if (op->size == 8)
		return SZ_64F;

	die("Unknown op");
	return SZ_32I;
}

const u32 memop_bytes[] = { 1, 2, 4, 4, 8 };
static const void *_mem_hndl_SQ32[3][14];
static const void *_mem_hndl[2][3][14];
const void * const _mem_func[2][2] =
{
	{ (void *)addrspace::write32, (void *)addrspace::write64 },
	{ (void *)addrspace::read32, (void *)addrspace::read64 },
};

void Arm32Assembler::vmem_slowpath(Register raddr, Register rt, SRegister ft, DRegister fd, mem_op_type optp, bool read)
{
	if (!raddr.Is(r0))
		Mov(r0, raddr);

	if (!read)
	{
		if (optp <= SZ_32I)
			Mov(r1, rt);
		else if (optp == SZ_32F)
			Vmov(r1, ft);
		else if (optp == SZ_64F)
			Vmov(r2, r3, fd);
	}

	const void *funct = nullptr;

	if (optp <= SZ_32I)
		funct = _mem_hndl[read][optp][raddr.GetCode()];
	else
		funct = _mem_func[read][optp - SZ_32F];

	verify(funct != nullptr);
	call(funct);

	if (read)
	{
		if (optp <= SZ_32I)
			Mov(rt, r0);
		else if (optp == SZ_32F)
			Vmov(ft, r0);
		else if (optp == SZ_64F)
			Vmov(fd, r0, r1);
	}
}

bool Arm32Dynarec::rewrite(host_context_t& context, void *faultAddress)
{
	static constexpr struct
	{
		u32 mask;
		u32 key;
		bool read;
		mem_op_type optp;
		u32 offs;
	}
	op_table[] =
	{
		//LDRSB
		{ 0x0E500FF0, 0x001000D0, true, SZ_8, 1 },
		//LDRSH
		{ 0x0E500FF0, 0x001000F0, true, SZ_16, 1 },
		//LDR
		{ 0x0E500010, 0x06100000, true, SZ_32I, 1 },
		//VLDR.32
		{ 0x0F300F00, 0x0D100A00, true, SZ_32F, 2 },
		//VLDR.64
		{ 0x0F300F00, 0x0D100B00, true, SZ_64F, 2 },

		//
		//STRB
		{ 0x0FF00010, 0x07C00000, false, SZ_8, 1 },
		//STRH
		{ 0x0FF00FF0, 0x018000B0, false, SZ_16, 1 },
		//STR
		{ 0x0E500010, 0x06000000, false, SZ_32I, 1 },
		//VSTR.32
		{ 0x0F300F00, 0x0D000A00, false, SZ_32F, 2 },
		//VSTR.64
		{ 0x0F300F00, 0x0D000B00, false, SZ_64F, 2 },

		{ 0, 0 },
	};

	union arm_mem_op
	{
		struct
		{
			u32 Ra:4;
			u32 pad0:8;
			u32 Rt:4;
			u32 Rn:4;
			u32 pad1:2;
			u32 D:1;
			u32 pad3:1;
			u32 pad4:4;
			u32 cond:4;
		};

		u32 full;
	};

	if (codeBuffer == nullptr)
		// init() not called yet
		return false;
	if ((u8 *)context.pc < (u8 *)codeBuffer->getBase()
			|| (u8 *)context.pc >= (u8 *)codeBuffer->getBase() + codeBuffer->getSize())
		return false;
	u32 *regs = context.reg;
	arm_mem_op *ptr = (arm_mem_op *)context.pc;

	mem_op_type optp;
	bool read;
	s32 offs = -1;

	u32 fop = ptr[0].full;

	for (int i = 0; op_table[i].mask; i++)
	{
		if ((fop & op_table[i].mask) == op_table[i].key)
		{
			optp = op_table[i].optp;
			read = op_table[i].read;
			offs = op_table[i].offs;
		}
	}

	if (offs == -1)
	{
		ERROR_LOG(DYNAREC, "%08X : invalid size", fop);
		die("can't decode opcode\n");
	}

	ptr -= offs;

	Register raddr, rt;
	SRegister ft;
	DRegister fd;

	//Get used regs from opcodes ..
	
	if ((ptr[0].full & 0x0FE00070) == 0x07E00050)
	{
		//from ubfx !
		raddr = Register(ptr[0].Ra);
	}
	else if ((ptr[0].full & 0x0FE00000) == 0x03C00000)
	{
		raddr = Register(ptr[0].Rn);
	}
	else
	{
		ERROR_LOG(DYNAREC, "fail raddr %08X {@%08X}:(", ptr[0].full, regs[1]);
		die("Invalid opcode: vmem fixup\n");
	}
	//from mem op
	rt = Register(ptr[offs].Rt);
	ft = SRegister(ptr[offs].Rt * 2 + ptr[offs].D);
	fd = DRegister(ptr[offs].D * 16 + ptr[offs].Rt);

	//get some other relevant data
	u32 sh4_addr = regs[raddr.GetCode()];
	u32 fault_offs = (uintptr_t)faultAddress - regs[8];
	bool is_sq = (sh4_addr >> 26) == 0x38;

	// fault offset must always be the addr from ubfx (sanity check)
	// ignore last 2 bits zeroed to avoid sigbus errors
	verify(fault_offs == 0 || (fault_offs & ~3) == (sh4_addr & 0x1FFFFFFC));

	ass = new Arm32Assembler(*sh4ctx, *codeBuffer, (u8 *)ptr, 12);
	ass->rewrite(raddr, rt, ft, fd, !read, is_sq, optp);
	delete ass;
	ass = nullptr;
	context.pc = (size_t)ptr;

	return true;
}

void Arm32Assembler::rewrite(Register raddr, Register rt, SRegister ft, DRegister fd, bool write, bool is_sq, mem_op_type optp)
{
	if (is_sq && write && optp >= SZ_32I)
	{
		if (optp >= SZ_32F)
		{
			if (!raddr.Is(r0))
				Mov(r0, raddr);
			else
				Nop();
			raddr = r0;
		}
		switch (optp)
		{
		case SZ_32I:
			Mov(r1, rt);
			break;
		case SZ_32F:
			Vmov(r1, ft);
			break;
		case SZ_64F:
			Vmov(r2, r3, fd);
			break;
		default:
			break;
		}
		call(_mem_hndl_SQ32[optp - SZ_32I][raddr.GetCode()]);
	}
	else
	{
		//Fallback to function !

		if (optp >= SZ_32F)
		{
			if (!raddr.Is(r0))
				Mov(r0, raddr);
			else
				Nop();
		}

		if (write)
		{
			if (optp <= SZ_32I)
				Mov(r1, rt);
			else if (optp == SZ_32F)
				Vmov(r1, ft);
			else if (optp == SZ_64F)
				Vmov(r2, r3, fd);
		}

		const void *funct;

		if (optp >= SZ_32F)
			funct = _mem_func[!write][optp - SZ_32F];
		else
			funct = _mem_hndl[!write][optp][raddr.GetCode()];

		call(funct);

		if (!write)
		{
			if (optp <= SZ_32I)
				Mov(rt, r0);
			else if (optp == SZ_32F)
				Vmov(ft, r0);
			else if (optp == SZ_64F)
				Vmov(fd, r0, r1);
		}
	}

	Finalize();
}

Register Arm32Assembler::GenMemAddr(shil_opcode* op, Register raddr)
{
	if (op->rs3.is_imm())
	{
		if (ImmediateA32::IsImmediateA32(op->rs3._imm))
		{
			Add(raddr, reg.mapReg(op->rs1), op->rs3._imm);
		}
		else 
		{
			Mov(r1, op->rs3._imm);
			Add(raddr, reg.mapReg(op->rs1), r1);
		}
	}
	else if (op->rs3.is_r32i())
	{
		Add(raddr, reg.mapReg(op->rs1), reg.mapReg(op->rs3));
	}
	else if (!op->rs3.is_null())
	{
		ERROR_LOG(DYNAREC, "rs3: %08X", op->rs3.type);
		die("invalid rs3");
	}
	else if (op->rs1.is_imm())
	{
		Mov(raddr, op->rs1._imm);
	}
	else
	{
		raddr = reg.mapReg(op->rs1);
	}

	return raddr;
}

extern u32 readTmuCounter0();

bool Arm32Assembler::readMemImmediate(RuntimeBlockInfo* block, shil_opcode* op, bool optimise)
{
	if (!op->rs1.is_imm())
		return false;

	void *ptr;
	bool isram;
	u32 addr;
	if (!rdv_readMemImmediate(op->rs1._imm, op->size, ptr, isram, addr, block))
		return false;
	
	mem_op_type optp = memop_type(op);
	Register rd = (optp != SZ_32F && optp != SZ_64F) ? reg.mapReg(op->rd) : r0;

	if (isram)
	{
		if (optp == SZ_32F || optp == SZ_64F)
			ptr = (void *)((uintptr_t)ptr & ~3);
		Mov(r0, (u32)ptr);
		switch(optp)
		{
		case SZ_8:
			Ldrsb(rd, MemOperand(r0));
			break;

		case SZ_16:
			Ldrsh(rd, MemOperand(r0));
			break;

		case SZ_32I:
			Ldr(rd, MemOperand(r0));
			break;

		case SZ_32F:
			Vldr(reg.mapFReg(op->rd), MemOperand(r0));
			break;

		case SZ_64F:
			if (reg.IsAllocf(op->rd))
			{
				loadFloatPair(op->rd);
			}
			else
			{
				Vldr(d0, MemOperand(r0));
				Vstr(d0, MemOperand(r8, op->rd.reg_nofs()));
			}
			break;
		}
	}
	else
	{
#if defined(__ANDROID__) && !defined(STRICT_MODE)
		// Direct access to the same live counter used by the register handler.
		if (optp == SZ_32I && op->rs1._imm == (TMU_TCNT0_addr | 0xE0000000u)
				&& !mmu_enabled())
		{
			call((void *)readTmuCounter0);
			Mov(rd, r0);
			return true;
		}
#endif
		// Not RAM
		if (optp == SZ_64F)
		{
			// Need to call the handler twice
			Mov(r0, op->rs1._imm);
			call(ptr);
			if (reg.IsAllocf(op->rd))
				Vmov(reg.mapFReg(op->rd, 0), r0);
			else
				Str(r0, MemOperand(r8, op->rd.reg_nofs()));

			Mov(r0, op->rs1._imm + 4);
			call(ptr);
			if (reg.IsAllocf(op->rd))
				Vmov(reg.mapFReg(op->rd, 1), r0);
			else
				Str(r0, MemOperand(r8, op->rd.reg_nofs() + 4));
		}
		else
		{
			Mov(r0, op->rs1._imm);
			call(ptr);

			switch(optp)
			{
			case SZ_8:
				Sxtb(r0, r0);
				break;

			case SZ_16:
				Sxth(r0, r0);
				break;

			case SZ_32I:
			case SZ_32F:
				break;

			default:
				die("Invalid size");
				break;
			}

			if (reg.IsAllocg(op->rd))
				Mov(rd, r0);
			else if (reg.IsAllocf(op->rd))
				Vmov(reg.mapFReg(op->rd), r0);
			else
				die("Unsupported");
		}
	}

	return true;
}

bool Arm32Assembler::writeMemImmediate(RuntimeBlockInfo* block, shil_opcode* op, bool optimise)
{
	if (!op->rs1.is_imm())
		return false;

	void *ptr;
	bool isram;
	u32 addr;
	if (!rdv_writeMemImmediate(op->rs1._imm, op->size, ptr, isram, addr, block))
		return false;

	mem_op_type optp = memop_type(op);
	Register rs2 = r1;
	SRegister rs2f = s0;
	if (op->rs2.is_imm())
		Mov(rs2, op->rs2._imm);
	else if (optp == SZ_32F)
		rs2f = reg.mapFReg(op->rs2);
	else if (optp != SZ_64F)
		rs2 = reg.mapReg(op->rs2);

	if (isram)
	{
		if (optp == SZ_32F || optp == SZ_64F)
			ptr = (void *)((uintptr_t)ptr & ~3);
		Mov(r0, (u32)ptr);
		switch(optp)
		{
		case SZ_8:
			Strb(rs2, MemOperand(r0));
			break;

		case SZ_16:
			Strh(rs2, MemOperand(r0));
			break;

		case SZ_32I:
			Str(rs2, MemOperand(r0));
			break;

		case SZ_32F:
			Vstr(rs2f, MemOperand(r0));
			break;

		case SZ_64F:
			if (reg.IsAllocf(op->rs2))
			{
				Vstr(reg.mapFReg(op->rs2, 0), MemOperand(r0));
				Vstr(reg.mapFReg(op->rs2, 1), MemOperand(r0, 4));
			}
			else
			{
				Vldr(d0, MemOperand(r8, op->rs2.reg_nofs()));
				Vstr(d0, MemOperand(r0));
			}
			break;

		default:
			die("Invalid size");
			break;
		}
	}
	else
	{
		if (optp == SZ_64F)
			die("SZ_64F not supported");
		Mov(r0, op->rs1._imm);
		if (optp == SZ_8)
			Uxtb(r1, rs2);
		else if (optp == SZ_16)
			Uxth(r1, rs2);
		else if (optp == SZ_32F)
			Vmov(r1, rs2f);
		else if (!rs2.Is(r1))
			Mov(r1, rs2);

		call(ptr);
	}
	return true;
}

void Arm32Assembler::genMmuLookup(RuntimeBlockInfo* block, const shil_opcode& op, u32 write, Register& raddr)
{
	if (mmu_enabled())
	{
		Label inCache;
		Label done;

		Lsr(r1, raddr, 12);
		Ldr(r1, MemOperand(r9, r1, LSL, 2));
		Cmp(r1, 0);
		B(ne, &inCache);
		if (!raddr.Is(r0))
			Mov(r0, raddr);
		Mov(r1, write);
		Mov(r2, block->vaddr + op.guest_offs - (op.delay_slot ? 2 : 0));	// pc
		call((void *)mmuDynarecLookup);
		B(&done);
		Bind(&inCache);
		And(r0, raddr, 0xFFF);
		Orr(r0, r0, r1);
		Bind(&done);
		raddr = r0;
	}
}

static void interpreter_fallback(Sh4Context *ctx, u16 op, OpCallFP *oph, u32 pc)
{
	try {
		oph(ctx, op);
	} catch (SH4ThrownException& ex) {
		if (pc & 1)
		{
			// Delay slot
			AdjustDelaySlotException(ex);
			pc--;
		}
		Do_Exception(pc, ex.expEvn);
		handleException();
	}
}

static void do_sqw_mmu_no_ex(u32 addr, Sh4Context *ctx, u32 pc)
{
	try {
		ctx->doSqWrite(addr, ctx);
	} catch (SH4ThrownException& ex) {
		if (pc & 1)
		{
			// Delay slot
			AdjustDelaySlotException(ex);
			pc--;
		}
		Do_Exception(pc, ex.expEvn);
		handleException();
	}
}

#ifdef ARM32_FAST_VECTORS
// q8-q11 hold XMTRX. Only keep them across inline operations known to
// leave those registers and the guest XF bank intact. Calls (including
// memory slow paths), bank changes and unknown operations invalidate them.
static bool preservesMatrix(const shil_opcode& op)
{
	for (const auto *dst : { &op.rd, &op.rd2 })
		if (dst->is_reg() && dst->_reg <= reg_xf_15 && dst->_reg + dst->count() > reg_xf_0)
			return false;

	switch (op.op)
	{
	case shop_add: case shop_sub: case shop_mov32: case shop_mov64:
	case shop_fadd: case shop_fsub: case shop_fmul: case shop_fipr:
	case shop_fneg: case shop_fabs: case shop_fmac: case shop_and:
	case shop_or: case shop_xor: case shop_shl: case shop_shr:
		return true;
	default:
		return false;
	}
}

// Interleave independent multiply chains on Cortex-A53 without changing
// the accumulation order of either vector. q4-q7 belong to the allocator.
void Arm32Assembler::transformPair(const shil_opcode& a, const shil_opcode& b)
{
	Sub(r0, r8, -a.rs1.reg_nofs());
	Sub(r1, r8, -b.rs1.reg_nofs());
	Sub(r2, r8, -a.rs2.reg_nofs());
	Vldm(r0, NO_WRITE_BACK, DRegisterList(d0, 2));
	Vldm(r1, NO_WRITE_BACK, DRegisterList(d4, 2));
	Vldm(r2, NO_WRITE_BACK, DRegisterList(d16, 8));
	Vmul(F32, q1, q8, d0, 0);
	Vmul(F32, q3, q8, d4, 0);
	Vmla(F32, q1, q9, DRegisterLane(d0, 1));
	Vmla(F32, q3, q9, DRegisterLane(d4, 1));
	Vmla(F32, q1, q10, DRegisterLane(d1, 0));
	Vmla(F32, q3, q10, DRegisterLane(d5, 0));
	Vmla(F32, q1, q11, DRegisterLane(d1, 1));
	Vmla(F32, q3, q11, DRegisterLane(d5, 1));
	Vstm(r0, NO_WRITE_BACK, DRegisterList(d2, 2));
	Vstm(r1, NO_WRITE_BACK, DRegisterList(d6, 2));
}
#endif

void Arm32Assembler::compileOp(RuntimeBlockInfo* block, shil_opcode* op, bool optimise)
{
	switch(op->op)
	{
		case shop_readm:
			if (!readMemImmediate(block, op, optimise))
			{
				mem_op_type optp = memop_type(op);
				Register raddr = GenMemAddr(op);
				genMmuLookup(block, *op, 0, raddr);

				if (addrspace::virtmemEnabled()) {
#ifdef ARM32_FAST_VECTORS
					// Hint one subsequent cache line per incrementing pointer.
					// Mask after addition to stay inside the guest window. Leave
					// the contiguous fault-rewrite sequence below unchanged.
					if (op->size >= 4 && op->rs3.is_null() && op->rs1.is_r32i()
							&& op->rs1._reg <= reg_r15 && op != &block->oplist.back()
							&& !(prefetched & (1u << op->rs1._reg)) && !mmu_enabled())
					{
						const auto& next = op[1];
						if (next.op == shop_add && next.rd.is_r32i() && next.rd._reg == op->rs1._reg
								&& next.rs1.is_r32i() && next.rs1._reg == op->rs1._reg
								&& next.rs2.is_imm() && next.rs2._imm == op->size)
						{
							prefetched |= 1u << op->rs1._reg;
							Add(r2, raddr, 64);
							Bic(r2, r2, 0xe0000000);
							Pld(MemOperand(r8, r2));
						}
					}
#endif
					Bic(r1, raddr, optp == SZ_32F || optp == SZ_64F ? 0xE0000003 : 0xE0000000);

					switch(optp)
					{
					case SZ_8:	
						Ldrsb(reg.mapReg(op->rd), MemOperand(r1, r8));
						break;

					case SZ_16: 
						Ldrsh(reg.mapReg(op->rd), MemOperand(r1, r8));
						break;

					case SZ_32I: 
						Ldr(reg.mapReg(op->rd), MemOperand(r1, r8));
						break;

					case SZ_32F:
						Add(r1, r1, r8);	//3 opcodes, there's no [REG+REG] VLDR
						Vldr(reg.mapFReg(op->rd), MemOperand(r1));
						break;

					case SZ_64F:
						Add(r1, r1, r8);	//3 opcodes, there's no [REG+REG] VLDR
						if (reg.IsAllocf(op->rd))
						{
							const auto lo = reg.mapFReg(op->rd, 0);
							const auto hi = reg.mapFReg(op->rd, 1);
							if (!(lo.GetCode() & 1) && hi.GetCode() == lo.GetCode() + 1)
								Vldr(DRegister(lo.GetCode() / 2), MemOperand(r1));
							else
							{
								Vldr(d0, MemOperand(r1));
								Vmov(lo, s0);
								Vmov(hi, s1);
							}
						}
						else
						{
							Vldr(d0, MemOperand(r1));
							Vstr(d0, MemOperand(r8, op->rd.reg_nofs()));
						}
						break;
					}
				} else {
					switch(optp)
					{
					case SZ_8:	
						vmem_slowpath(raddr, reg.mapReg(op->rd), s0, d0, optp, true);
						break;

					case SZ_16: 
						vmem_slowpath(raddr, reg.mapReg(op->rd), s0, d0, optp, true);
						break;

					case SZ_32I: 
						vmem_slowpath(raddr, reg.mapReg(op->rd), s0, d0, optp, true);
						break;

					case SZ_32F:
						vmem_slowpath(raddr, r0, reg.mapFReg(op->rd), d0, optp, true);
						break;

					case SZ_64F:
						vmem_slowpath(raddr, r0, s0, d0, optp, true);
						if (reg.IsAllocf(op->rd))
						{
							// d0 aliases s0:s1. Allocated scalars live in s16-s31.
							Vmov(reg.mapFReg(op->rd, 0), s0);
							Vmov(reg.mapFReg(op->rd, 1), s1);
						}
						else
						{
							Vstr(d0, MemOperand(r8, op->rd.reg_nofs()));
						}
						break;
					}
				}
			}
			break;

		case shop_writem:
			if (!writeMemImmediate(block, op, optimise))
			{
				mem_op_type optp = memop_type(op);

				Register raddr = GenMemAddr(op);
				genMmuLookup(block, *op, 1,raddr);

				Register rs2 = r2;
				SRegister rs2f = s2;
				DRegister rs2d = d0;

				if (optp == SZ_64F)
				{
					if (reg.IsAllocf(op->rs2))
					{
						const auto lo = reg.mapFReg(op->rs2, 0);
						const auto hi = reg.mapFReg(op->rs2, 1);
						if (!(lo.GetCode() & 1) && hi.GetCode() == lo.GetCode() + 1)
							rs2d = DRegister(lo.GetCode() / 2);
						else
						{
							Vmov(s0, lo);
							Vmov(s1, hi);
						}
					}
					else
					{
						Vldr(d0, MemOperand(r8, op->rs2.reg_nofs()));
					}
				}
				else if (op->rs2.is_imm())
				{
					Mov(rs2, op->rs2._imm);
					if (optp == SZ_32F)
						Vmov(rs2f, rs2);
				}
				else
				{
					if (optp == SZ_32F)
						rs2f = reg.mapFReg(op->rs2);
					else
						rs2 = reg.mapReg(op->rs2);
				}
				if (addrspace::virtmemEnabled())
				{
					Bic(r1, raddr, optp == SZ_32F || optp == SZ_64F ? 0xE0000003 : 0xE0000000);

					switch(optp)
					{
					case SZ_8:
						Strb(rs2, MemOperand(r1, r8));
						break;

					case SZ_16:
						Strh(rs2, MemOperand(r1, r8));
						break;

					case SZ_32I:
						Str(rs2, MemOperand(r1, r8));
						break;

					case SZ_32F:
						Add(r1, r1, r8);	//3 opcodes: there's no [REG+REG] VLDR, also required for SQ
						Vstr(rs2f, MemOperand(r1));
						break;

					case SZ_64F:
						Add(r1, r1, r8);	//3 opcodes: there's no [REG+REG] VLDR, also required for SQ
						Vstr(rs2d, MemOperand(r1));
						break;
					}
				} else {
					switch(optp)
					{
					case SZ_8:
						vmem_slowpath(raddr, rs2, s0, d0, optp, false);
						break;

					case SZ_16:
						vmem_slowpath(raddr, rs2, s0, d0, optp, false);
						break;

					case SZ_32I:
						vmem_slowpath(raddr, rs2, s0, d0, optp, false);
						break;

					case SZ_32F:
						vmem_slowpath(raddr, r0, rs2f, d0, optp, false);
						break;

					case SZ_64F:
						vmem_slowpath(raddr, r0, s0, rs2d, optp, false);
						break;
					}
				}
			}
			break;

		//dynamic jump, r+imm32.This will be at the end of the block, but doesn't -have- to be the last opcode
		case shop_jdyn:
			verify(op->rd.is_reg() && op->rd._reg == reg_pc_dyn);
			if (op->rs2.is_imm())
			{
				Mov(r2, op->rs2.imm_value());
				Add(r4, reg.mapReg(op->rs1), r2);
			}
			else
			{
				Mov(r4, reg.mapReg(op->rs1));
			}
			break;

		case shop_mov32:
			verify(op->rd.is_r32());

			if (op->rs1.is_imm())
			{
				if (op->rd.is_r32i())
				{
					Mov(reg.mapReg(op->rd), op->rs1._imm);
				}
				else
				{
					if (op->rs1._imm==0)
					{
						//VEOR(reg.mapFReg(op->rd),reg.mapFReg(op->rd),reg.mapFReg(op->rd));
						//hum, vmov can't do 0, but can do all kind of weird small consts ... really useful ...
						//simd is slow on a9
#if 0
						Movw(r0, 0);
						Vmov(reg.mapFReg(op->rd), r0);
#else
						//1-1=0 !
						//should be slightly faster ...
						//we could get rid of the imm mov, if not for infs & co ..
						Vmov(reg.mapFReg(op->rd), 1.f);
						Vsub(reg.mapFReg(op->rd), reg.mapFReg(op->rd), reg.mapFReg(op->rd));
#endif
					}
					else if (op->rs1._imm == 0x3F800000)
						Vmov(reg.mapFReg(op->rd), 1.f);
					else
					{
						Mov(r0, op->rs1._imm);
						Vmov(reg.mapFReg(op->rd), r0);
					}
				}
			}
			else if (op->rs1.is_r32())
			{
				u32 type = 0;

				if (reg.IsAllocf(op->rd))
					type |= 1;

				if (reg.IsAllocf(op->rs1))
					type |= 2;

				switch(type)
				{
				case 0: // reg = reg
					Mov(reg.mapReg(op->rd), reg.mapReg(op->rs1));
					break;

				case 1: // vfp = reg
					Vmov(reg.mapFReg(op->rd), reg.mapReg(op->rs1));
					break;

				case 2: // reg = vfp
					Vmov(reg.mapReg(op->rd), reg.mapFReg(op->rs1));
					break;

				case 3: // vfp = vfp
					Vmov(reg.mapFReg(op->rd), reg.mapFReg(op->rs1));
					break;
				}
			}
			else
			{
				die("Invalid mov32 size");
			}
			break;
			
		case shop_mov64:
			verify(op->rs1.is_r64f() && op->rd.is_r64f());
			if (reg.IsAllocf(op->rd))
			{
				verify(reg.IsAllocf(op->rs1));
				SRegister rd0 = reg.mapFReg(op->rd, 0);
				SRegister rs0 = reg.mapFReg(op->rs1, 0);
				SRegister rd1 = reg.mapFReg(op->rd, 1);
				SRegister rs1 = reg.mapFReg(op->rs1, 1);
				if (rd0.Is(rs1))
				{
					Vmov(s0, rd0);
					Vmov(rd0, rs0);
					Vmov(rd1, s0);
				}
				else
				{
					if (!rd0.Is(rs0))
						Vmov(rd0, rs0);
					if (!rd1.Is(rs1))
						Vmov(rd1, rs1);
				}
			}
			else
			{
				Vldr(d0, MemOperand(r8, op->rs1.reg_nofs()));
				Vstr(d0, MemOperand(r8, op->rd.reg_nofs()));
			}
			break;

		case shop_jcond:
			verify(op->rd.is_reg() && op->rd._reg == reg_pc_dyn);
			Mov(r4, reg.mapReg(op->rs1));
			break;

		case shop_ifb:
			if (op->rs1._imm) 
			{
				Mov(r1, op->rs2._imm);
				storeSh4Reg(r1, reg_nextpc);
			}

			Sub(r0, r8, sizeof(Sh4Context));
			Mov(r1, op->rs3._imm);
			if (!mmu_enabled())
			{
				call((void *)OpPtr[op->rs3._imm]);
			}
			else
			{
				Mov(r2, reinterpret_cast<uintptr_t>(*OpDesc[op->rs3._imm]->oph));	// op handler
				Mov(r3, block->vaddr + op->guest_offs - (op->delay_slot ? 1 : 0));	// pc
				call((void *)interpreter_fallback);
			}
			break;

#ifndef CANONICALTEST
		case shop_neg:
			Rsb(reg.mapReg(op->rd), reg.mapReg(op->rs1), 0);
			break;
		case shop_not:
			Mvn(reg.mapReg(op->rd), reg.mapReg(op->rs1));
			break;

		case shop_shl:
			binaryOp(op, &MacroAssembler::Lsl);
			break;
		case shop_shr:
			binaryOp(op, &MacroAssembler::Lsr);
			break;
		case shop_sar:
			binaryOp(op, &MacroAssembler::Asr);
			break;

		case shop_and:
			binaryOp(op, &MacroAssembler::And);
			break;
		case shop_or:
			binaryOp(op, &MacroAssembler::Orr);
			break;
		case shop_xor:
			binaryOp(op, &MacroAssembler::Eor);
			break;

		case shop_add:
			binaryOp(op, &MacroAssembler::Add);
			break;
		case shop_sub:
			binaryOp(op, &MacroAssembler::Sub);
			break;
		case shop_ror:
			binaryOp(op, &MacroAssembler::Ror);
			break;

		case shop_adc:
			{
				Register rs1 = GetParam(op->rs1, r1);
				Register rs2 = GetParam(op->rs2, r2);
				Register rs3 = GetParam(op->rs3, r3);

				Lsr(SetFlags, r0, rs3, 1); 					 //C=rs3, r0=0
				Adc(SetFlags, reg.mapReg(op->rd), rs1, rs2); //(C,rd)=rs1+rs2+rs3(C)
				Adc(reg.mapReg(op->rd2), r0, 0);			 //rd2=C, (or MOVCS rd2, 1)
			}
			break;

		case shop_rocr:
			{
				Register rd2 = reg.mapReg(op->rd2);
				Register rs1 = GetParam(op->rs1, r1);
				Register rs2 = GetParam(op->rs2, r2);
				if (!rd2.Is(rs1)) {
					Lsr(SetFlags, rd2, rs2, 1);	//C=rs2, rd2=0
					And(rd2, rs1, 1);     		//get new carry
				} else {
					Lsr(SetFlags, r0, rs2, 1);	//C=rs2, rd2=0
					Add(r0, rs1, 1);
				}
				Rrx(reg.mapReg(op->rd), rs1);	//RRX w/ carry :)
				if (rd2.Is(rs1))
					Mov(rd2, r0);
			}
			break;
			
		case shop_rocl:
			{
				Register rs1 = GetParam(op->rs1, r1);
				Register rs2 = GetParam(op->rs2, r2);
				Orr(SetFlags, reg.mapReg(op->rd), rs2, Operand(rs1, LSL, 1)); //(C,rd)= rs1<<1 + (|) rs2
				Mov(reg.mapReg(op->rd2), 0);								  //clear rd2 (for ADC/MOVCS)
				Adc(reg.mapReg(op->rd2), reg.mapReg(op->rd2), 0);			  //rd2=C (or MOVCS rd2, 1)
			}
			break;
			
		case shop_sbc:
			{
				Register rd2 = reg.mapReg(op->rd2);
				Register rs1 = GetParam(op->rs1, r1);
				if (rs1.Is(rd2))
				{
					Mov(r1, rs1);
					rs1 = r1;
				}
				Register rs2 = GetParam(op->rs2, r2);
				if (rs2.Is(rd2))
				{
					Mov(r2, rs2);
					rs2 = r2;
				}
				Register rs3 = GetParam(op->rs3, r3);
				Eor(rd2, rs3, 1);
				Lsr(SetFlags, rd2, rd2, 1); //C=rs3, rd2=0
				Sbc(SetFlags, reg.mapReg(op->rd), rs1, rs2);
				Mov(cc, rd2, 1);
			}
			break;
		
		case shop_negc:
			{
				Register rd2 = reg.mapReg(op->rd2);
				Register rs1 = GetParam(op->rs1, r1);
				if (rs1.Is(rd2))
				{
					Mov(r1, rs1);
					rs1 = r1;
				}
				Register rs2 = GetParam(op->rs2, r2);
				Eor(rd2, rs2, 1);
				Lsr(SetFlags, rd2, rd2, 1);						//C=rs3, rd2=0
				Sbc(SetFlags, reg.mapReg(op->rd), rd2, rs1);	// rd2 == 0
				Mov(cc, rd2, 1);
			}
			break;

		case shop_shld:
			{
				verify(!op->rs2.is_imm());
				And(SetFlags, r0, reg.mapReg(op->rs2), 0x8000001F);
				Rsb(mi, r0, r0, 0x80000020);
				Register rs1 = GetParam(op->rs1, r1);
				Lsr(mi, reg.mapReg(op->rd), rs1, r0);
				Lsl(pl, reg.mapReg(op->rd), rs1, r0);
			}		
			break;

		case shop_shad:
			{
				verify(!op->rs2.is_imm());
				And(SetFlags, r0, reg.mapReg(op->rs2), 0x8000001F);
				Rsb(mi, r0, r0, 0x80000020);
				Register rs1 = GetParam(op->rs1, r1);
				Asr(mi, reg.mapReg(op->rd), rs1, r0);
				Lsl(pl, reg.mapReg(op->rd), rs1, r0);
			}		
			break;

		case shop_sync_sr:
			//must flush: SRS, SRT, r0-r7, r0b-r7b
			call((void *)UpdateSR);
			break;

		case shop_sync_fpscr:
			Sub(r0, r8, sizeof(Sh4Context));
			call((void *)Sh4Context::UpdateFPSCR);
			break;

		case shop_test:
		case shop_seteq:
		case shop_setge:
		case shop_setgt:
		case shop_setae:
		case shop_setab:
			{
				Register rd = reg.mapReg(op->rd);
				Register rs1 = GetParam(op->rs1, r0);

				Register rs2 = r1;
				bool is_imm = false;

				if (op->rs2.is_imm())
				{
					if (!ImmediateA32::IsImmediateA32(op->rs2._imm))
						Mov(rs2, (u32)op->rs2._imm);
					else
						is_imm = true;
				}
				else if (op->rs2.is_r32i())
				{
					rs2 = reg.mapReg(op->rs2);
				}
				else
				{
					ERROR_LOG(DYNAREC, "ngen_Bin ??? %d", op->rs2.type);
					verify(false);
				}

				if (op->op == shop_test)
				{
					if (is_imm)
						Tst(rs1, op->rs2._imm);
					else
						Tst(rs1, rs2);
				}
				else
				{
					if (is_imm)
						Cmp(rs1, op->rs2._imm);
					else
						Cmp(rs1, rs2);
				}

				static const ConditionType opcls2[] = { eq, eq, ge, gt, hs, hi };

				Mov(rd, 0);
				Mov(opcls2[op->op-shop_test], rd, 1);
			}
			break;

		case shop_setpeq:
			{
				Register rs1 = GetParam(op->rs1, r1);
				Register rs2 = GetParam(op->rs2, r2);
				Eor(r1, rs1, rs2);
				Mov(reg.mapReg(op->rd), 0);
				
				Tst(r1, 0xFF000000u);
				Tst(ne, r1, 0x00FF0000u);
				Tst(ne, r1, 0x0000FF00u);
				Tst(ne, r1, 0x000000FFu);
				Mov(eq, reg.mapReg(op->rd), 1);
			}
			break;
		
		//UXTH for zero extention and/or more mul forms (for 16 and 64 bits)

		case shop_mul_u16:
			{
				Register rs2 = GetParam(op->rs2, r2);
				Uxth(r1, reg.mapReg(op->rs1));
				Uxth(r2, rs2);
				Mul(reg.mapReg(op->rd), r1, r2);
			}
			break;
		case shop_mul_s16:
			{
				Register rs2 = GetParam(op->rs2, r2);
				Sxth(r1, reg.mapReg(op->rs1));
				Sxth(r2, rs2);
				Mul(reg.mapReg(op->rd), r1, r2);
			}
			break;
		case shop_mul_i32:
			{
				Register rs2 = GetParam(op->rs2, r2);
				//x86_opcode_class opdt[]={op_movzx16to32,op_movsx16to32,op_mov32,op_mov32,op_mov32};
				//x86_opcode_class opmt[]={op_mul32,op_mul32,op_mul32,op_mul32,op_imul32};
				//only the top 32 bits are different on signed vs unsigned

				Mul(reg.mapReg(op->rd), reg.mapReg(op->rs1), rs2);
			}
			break;
		case shop_mul_u64:
			{
				Register rs2 = GetParam(op->rs2, r2);
				Umull(reg.mapReg(op->rd), reg.mapReg(op->rd2), reg.mapReg(op->rs1), rs2);
			}
			break;
		case shop_mul_s64:
			{
				Register rs2 = GetParam(op->rs2, r2);
				Smull(reg.mapReg(op->rd), reg.mapReg(op->rd2), reg.mapReg(op->rs1), rs2);
			}
			break;
	
		case shop_pref:
			{
				ConditionType cc = eq;
				if (!op->rs1.is_imm())
				{
					Lsr(r1, reg.mapReg(op->rs1), 26);
					Mov(r0, reg.mapReg(op->rs1));
					Cmp(r1, 0x38);
				}
				else
				{
					// The SSA pass has already checked that the
					// destination is a store queue so no need to check
					Mov(r0, op->rs1.imm_value());
					cc = al;
				}

				Sub(r1, r8, sizeof(Sh4Context));
				if (mmu_enabled())
				{
					Mov(r2, block->vaddr + op->guest_offs - (op->delay_slot ? 1 : 0));	// pc
					call((void *)do_sqw_mmu_no_ex, cc);
				}
				else
				{
					Ldr(r2, MemOperand(r8, ctxOffset(doSqWrite)));
					Blx(cc, r2);
				}
			}
			break;

		case shop_ext_s8:
		case shop_ext_s16:
			if (op->op == shop_ext_s8)
				Sxtb(reg.mapReg(op->rd), reg.mapReg(op->rs1));
			else
				Sxth(reg.mapReg(op->rd), reg.mapReg(op->rs1));
			break;
			
		case shop_xtrct:
			{
				Register rd = reg.mapReg(op->rd);
				Register rs1;
				if (op->rs1.is_imm()) {
					rs1 = r1;
					Mov(rs1, op->rs1._imm);
				}
				else
				{
					rs1 = reg.mapReg(op->rs1);
				}
				Register rs2;
				if (op->rs2.is_imm()) {
					rs2 = r2;
					Mov(rs2, op->rs2._imm);
				}
				else
				{
					rs2 = reg.mapReg(op->rs2);
				}
				if (rd.Is(rs1))
				{
					verify(!rd.Is(rs2));
					Lsr(rd, rs1, 16);
					Lsl(r0, rs2, 16);
				}
				else
				{
					Lsl(rd, rs2, 16);
					Lsr(r0, rs1, 16);
				}
				Orr(rd, rd, r0);
			}
			break;

		//
		// FPU
		//

		case shop_fadd:
		case shop_fsub:
		case shop_fmul:
		case shop_fdiv:
			{
				static const FPBinOP opcds[] = {
						&MacroAssembler::Vadd, &MacroAssembler::Vsub, &MacroAssembler::Vmul, &MacroAssembler::Vdiv
				};
				binaryFpOp(op, opcds[op->op - shop_fadd]);
			}
			break;

		case shop_fabs:
		case shop_fneg:
			{
				static const FPUnOP opcds[] = { &MacroAssembler::Vabs, &MacroAssembler::Vneg };
				unaryFpOp(op, opcds[op->op - shop_fabs]);
			}
			break;

		case shop_fsqrt:
			unaryFpOp(op, &MacroAssembler::Vsqrt);
			break;

		case shop_fmac:
			{
				SRegister rd = reg.mapFReg(op->rd);
				SRegister rs1 = s1;
				if (op->rs1.is_imm())
				{
					Mov(r0, op->rs1.imm_value());
					Vmov(rs1, r0);
				}
				else
					rs1 = reg.mapFReg(op->rs1);
				SRegister rs2 = s2;
				if (op->rs2.is_imm())
				{
					Mov(r1, op->rs2.imm_value());
					Vmov(rs2, r1);
				}
				else
				{
					rs2 = reg.mapFReg(op->rs2);
					if (rs2.Is(rd))
					{
						Vmov(s2, rs2);
						rs2 = s2;
					}
				}
				SRegister rs3 = s3;
				if (op->rs3.is_imm())
				{
					Mov(r2, op->rs3.imm_value());
					Vmov(rs3, r2);
				}
				else
				{
					rs3 = reg.mapFReg(op->rs3);
					if (rs3.Is(rd))
					{
						Vmov(s3, rs3);
						rs3 = s3;
					}
				}
				if (!rd.Is(rs1))
					Vmov(rd, rs1);
				Vfma(rd, rs2, rs3);
			}
			break;

		case shop_fsrra:
			Vmov(s1, 1.f);
			Vsqrt(s0, reg.mapFReg(op->rs1));
			Vdiv(reg.mapFReg(op->rd), s1, s0);
			break;

		case shop_fsetgt:
		case shop_fseteq:
#if 1
			//this is apparently much faster (tested on A9)
			Mov(reg.mapReg(op->rd), 0);
			Vcmp(reg.mapFReg(op->rs1), reg.mapFReg(op->rs2));

			Vmrs(RegisterOrAPSR_nzcv(APSR_nzcv), FPSCR);
			if (op->op == shop_fsetgt)
				Mov(gt, reg.mapReg(op->rd), 1);
			else
				Mov(eq, reg.mapReg(op->rd), 1);
#else
			if (op->op == shop_fsetgt)
				Vcgt(d0, reg.mapFReg(op->rs1), reg.mapFReg(op->rs2));
			else
				Vceq(d0, reg.mapFReg(op->rs1), reg.mapFReg(op->rs2));

			Vmov(r0, s0);
			And(reg.mapReg(op->rd), r0, 1);
#endif
			break;
			

		case shop_fsca:
			//r1: base ptr
			Mov(r1, (u32)sin_table & 0xFFFF);
			if (op->rs1.is_imm())
				Mov(r0, op->rs1._imm & 0xFFFF);
			else
				Uxth(r0, reg.mapReg(op->rs1));
			Movt(r1, (u32)sin_table >> 16);

			Add(r0, r1, Operand(r0, LSL, 3));

			if (reg.IsAllocf(op->rd))
			{
				loadFloatPair(op->rd);
			}
			else
			{
				Vldr(d0, MemOperand(r0));
				Vstr(d0, MemOperand(r8, op->rd.reg_nofs()));
			}
			break;
#ifdef ARM32_FAST_VECTORS
		case shop_fipr:
		case shop_ftrv:
		{
			if (!useVectors)
			{
				shil_chf[op->op](op);
				break;
			}
			// Vectors have been flushed by OpBegin. Keep s16-s31 (q4-q7)
			// for the register allocator and use caller-saved NEON registers.
			Sub(r0, r8, -op->rs1.reg_nofs());
			const bool selfDot = op->op == shop_fipr && op->rs1._reg == op->rs2._reg;
			if (!selfDot && (op->op != shop_ftrv || !matrixLoaded))
				Sub(r1, r8, -op->rs2.reg_nofs());
			Vldm(r0, NO_WRITE_BACK, DRegisterList(d0, 2));
			if (op->op == shop_fipr)
			{
				if (!selfDot)
					Vldm(r1, NO_WRITE_BACK, DRegisterList(d2, 2));
				Vmul(F32, q0, q0, selfDot ? q0 : q1);
				Vpadd(F32, d0, d0, d1);
				Vpadd(F32, d0, d0, d0);
				Vmov(reg.mapFReg(op->rd), s0);
			}
			else
			{
				if (!matrixLoaded)
					Vldm(r1, NO_WRITE_BACK, DRegisterList(d16, 8));
				if (op->rd.reg_nofs() != op->rs1.reg_nofs())
					Sub(r0, r8, -op->rd.reg_nofs());
				Vmul(F32, q1, q8, d0, 0);
				Vmla(F32, q1, q9, DRegisterLane(d0, 1));
				Vmla(F32, q1, q10, DRegisterLane(d1, 0));
				Vmla(F32, q1, q11, DRegisterLane(d1, 1));
				Vstm(r0, NO_WRITE_BACK, DRegisterList(d2, 2));
			}
			break;
		}
#endif
		case shop_frswap:
			Sub(r0, r8, -op->rs1.reg_nofs());
			Sub(r1, r8, -op->rd.reg_nofs());
			//Assumes no FPU reg alloc here
			//frswap touches all FPU regs, so all spans should be clear here ..
			Vldm(r1, NO_WRITE_BACK, DRegisterList(d0, 8));
			Vldm(r0, NO_WRITE_BACK, DRegisterList(d8, 8));
			Vstm(r0, NO_WRITE_BACK, DRegisterList(d0, 8));
			Vstm(r1, NO_WRITE_BACK, DRegisterList(d8, 8));
			break;

		case shop_cvt_f2i_t:
			{
				SRegister from = reg.mapFReg(op->rs1);
				Register to = reg.mapReg(op->rd);
				Vcvt(S32, F32, s0, from);
				Vmov(to, s0);
				Mvn(r0, 127);
				Sub(r0, r0, 0x80000000);
				Cmp(to, r0);
				Mvn(gt, to, 0xf8000000);
				Vcmp(from, from);
				Vmrs(RegisterOrAPSR_nzcv(APSR_nzcv), FPSCR);
				Mov(ne, to, 0x80000000);
			}
			break;

		case shop_cvt_i2f_n:	// may be some difference should be made ?
		case shop_cvt_i2f_z:
			Vmov(s0, reg.mapReg(op->rs1));
			Vcvt(F32, S32, reg.mapFReg(op->rd), s0);
			break;
#endif

		default:
			shil_chf[op->op](op);
			break;
	}
}

#if defined(__ANDROID__) && defined(__ARM_FEATURE_IDIV)
// A self-branch that only reloads a word and tests it for nonzero.
// The address must survive each iteration. The runtime guard below
// additionally restricts batching to the scheduler-owned Maple status.
static bool isWordPoll(const RuntimeBlockInfo& block)
{
	if (block.BlockType != BET_Cond_0 || block.BranchBlock != block.vaddr
			|| block.has_jcond || block.oplist.size() != 2)
		return false;
	const auto& load = block.oplist[0];
	const auto& test = block.oplist[1];
	return load.op == shop_readm && load.size == 4 && load.rs3.is_null()
		&& load.rs1.is_r32i() && load.rs1._reg >= reg_r0 && load.rs1._reg <= reg_r15
		&& load.rd.is_r32i() && load.rd._reg >= reg_r0 && load.rd._reg <= reg_r15
		&& load.rd._reg != load.rs1._reg && load.rd2.is_null()
		&& test.op == shop_test && test.rd.is_r32i() && test.rd._reg == reg_sr_T
		&& test.rs1.is_r32i() && test.rs1._reg == load.rd._reg
		&& test.rs2.is_r32i() && test.rs2._reg == load.rd._reg;
}
#endif

#ifdef ARM32_FAST_VECTORS
#include "queue_trace.h"
extern u8 ta_fsm[2049];
#include "vertex_loop.h"
#endif

void Arm32Assembler::compile(RuntimeBlockInfo* block, bool force_checks, bool optimise)
{
	block->code = (DynarecCodeEntryPtr)codeBuffer.get();

#ifdef ARM32_FAST_VECTORS
	if (!force_checks && !mmu_enabled() && addrspace::virtmemEnabled()
			&& !settings.network.online && !config::GGPOEnable)
	{
		// A rejected region emits nothing. All entry guards fall through to
		// the ordinary block, including its existing store-queue optimization.
		if (fastVectors && codeBuffer.getFreeSpace() >= 32_KB && block->BlockType == BET_Cond_1
				&& block->oplist.size() >= 8 && std::any_of(block->oplist.begin(), block->oplist.end(),
					[](const shil_opcode& op) { return op.op == shop_ftrv; }))
			vertex_loop::Region(*this, *block).compile();
		emitQueueTrace(*this, *block);
	}
#endif

	//reg alloc
	static constexpr int alloc_regs[] = { 5, 6, 7, 9, 10, 11, -1 };
	static constexpr int alloc_regs_mmu[] = { 5, 6, 7, 10, 11, -1 };
	// The allocator pops from the back. Allocate even/odd pairs in D register order.
	static constexpr int alloc_fpu[] = { 31, 30, 29, 28, 27, 26, 25, 24,
					23, 22, 21, 20, 19, 18, 17, 16, -1 };
	reg.DoAlloc(block, mmu_enabled() ? alloc_regs_mmu : alloc_regs, alloc_fpu);

	u8* blk_start = GetCursorAddress<u8 *>();

	#if defined(__ANDROID__) && !defined(STRICT_MODE)
	if (settings.platform.isNaomi() && !force_checks && block->read_only
			&& !block->temp_block && !mmu_enabled() && !settings.network.online && !config::GGPOEnable
			&& block->BlockType == BET_Cond_0 && block->BranchBlock == block->vaddr
			&& block->sh4_code_size == 12 && block->guest_opcodes == 6 && block->guest_cycles > 0)
	{
		u16 code[6];
		if (const u8 *ptr = GetMemPtr(block->addr, sizeof(code)))
		{
			memcpy(code, ptr, sizeof(code));
			if (const u32 regs = PioCopy::decode(code))
			{
				Mov(r0, regs);
				Mov(r1, block->guest_cycles);
				call((void *)PioCopy::run);
			}
		}
	}
	if (enableCountdown
			&& !force_checks && !mmu_enabled() && !settings.network.online && !config::GGPOEnable
			&& block->BlockType == BET_Cond_1 && block->BranchBlock < block->vaddr
			&& block->oplist.size() == 2 && block->oplist[0].op == shop_readm && block->oplist[1].op == shop_test)
	{
		auto poll = std::make_unique<TimerPoll>();
		poll->tail = block;
		Mov(r0, (u32)poll.get());
		call((void *)TimerPoll::run);
		static_cast<DynaRBI *>(block)->poll = std::move(poll);
	}
	if (enableCountdown && !force_checks && !mmu_enabled() && !settings.network.online && !config::GGPOEnable
			&& block->BlockType == BET_Cond_0 && block->BranchBlock < block->vaddr)
	{
		auto loop = std::make_unique<Countdown>();
		if (loop->build(block, sh4ctx))
		{
			__android_log_print(ANDROID_LOG_INFO,"FCPerf","loop cost=%d guards=%zu",loop->cost,loop->inputs.size());
			Mov(r0, (u32)loop.get());
			call((void *)Countdown::run);
			static_cast<DynaRBI *>(block)->loop = std::move(loop);
		}
	}
	// Retain short writable blocks for guarded RAM polls. The normal
	// code verification below still runs on every ordinary iteration.
	if (enableCountdown && force_checks && !mmu_enabled() && !block->temp_block
			&& !settings.network.online && !config::GGPOEnable && IsOnRam(block->addr)
			&& block->sh4_code_size <= 128 && (block->addr & RAM_MASK) + block->sh4_code_size <= RAM_SIZE)
	{
		auto *info = static_cast<DynaRBI *>(block);
		if (const u8 *bytes = GetMemPtr(block->addr, block->sh4_code_size))
			info->pollCode.assign(bytes, bytes + block->sh4_code_size);
		if (block->BlockType == BET_Cond_0 && block->BranchBlock < block->vaddr
				&& block->oplist.size() == 2 && block->oplist[0].op == shop_readm
				&& block->oplist[1].op == shop_test)
		{
			info->stablePoll = std::make_unique<StablePoll>(block);
			Mov(r0, (u32)info->stablePoll.get());
			call((void *)StablePoll::run);
		}
	}
#endif
	// Overlap the counter load with register preloads on in-order cores.
	const bool earlyCounter = !force_checks && !mmu_enabled();
	if (earlyCounter)
		Ldr(r1, MemOperand(r8, ctxOffset(cycle_counter)));
	if (!block->oplist.empty())
		reg.OpBegin(&block->oplist[0], 0);

	// block checks
	if (mmu_enabled())
	{
		Mov(r0, block->vaddr);
		Mov(r1, block->addr);
		call((void *)checkBlockAddr);
	}
	if (force_checks)
	{
		u32 addr = block->addr;
		Mov(r0, addr);

		// Keep the host base in scratch r3. Resolve each access separately
		// so non-contiguous mappings and a final halfword still work.
		uintptr_t base = 0;
		for (s32 left = block->sh4_code_size; left > 0; left -= 4, addr += 4)
		{
			const bool word = left > 2;
			const auto ptr = (uintptr_t)GetMemPtr(addr, word ? 4 : 2);
			if (ptr == 0)
				continue;
			if (base == 0 || ptr - base > (word ? 4095u : 255u))
			{
				base = ptr;
				Mov(r3, base);
			}
			const MemOperand src(r3, int(ptr - base));
			u32 expected = 0;
			if (word)
			{
				Ldr(r2, src);
				memcpy(&expected, (const void *)ptr, 4);
			}
			else
			{
				Ldrh(r2, src);
				memcpy(&expected, (const void *)ptr, 2);
			}
			Mov(r1, expected);
			Cmp(r1, r2);
			jump(ngen_blockcheckfail, ne);
		}
	}
	if (mmu_enabled() && block->has_fpu_op)
	{
		Mov(r0, block->vaddr);
		call((void *)checkBlockFpu);
	}

	//scheduler
	if (!earlyCounter)
		Ldr(r1, MemOperand(r8, ctxOffset(cycle_counter)));
	Cmp(r1, 0);
	// Fall through on the common path. intc_sched returns the new
	// cycle count in r1, where the block already expects it.
	// Keep the two PC materialization instructions off the hot path.
	Label schedule;
	Bl(mi, &schedule);
	const u32 cycles = block->guest_cycles;
#if defined(__ANDROID__) && defined(__ARM_FEATURE_IDIV)
	if (!force_checks && !mmu_enabled() && isWordPoll(*block))
	{
		Label ordinary;
		Cmp(r1, 0);
		B(lt, &ordinary);
		Bic(r2, reg.mapReg(block->oplist[0].rs1), 0xa0000000);
		Mov(r3, SB_MDST_addr);
		Cmp(r2, r3);
		B(ne, &ordinary);
		Mov(r2, (u32)&SB_MDST);
		Ldr(r2, MemOperand(r2));
		Cmp(r2, 0);
		B(eq, &ordinary);
		// Only the scheduler can complete DMA. Leave one actual iteration
		// to set both registers and cross the same negative cycle boundary.
		Mov(r2, cycles);
		Udiv(r3, r1, r2);
		Mls(r1, r3, r2, r1);
		Bind(&ordinary);
	}
#endif
	if (!ImmediateA32::IsImmediateA32(cycles))
	{
		Sub(r1, r1, cycles & ~3);
		Sub(r1, r1, cycles & 3);
	}
	else
	{
		Sub(r1, r1, cycles);
	}
	Str(r1, MemOperand(r8, ctxOffset(cycle_counter)));

#ifdef ARM32_FAST_VECTORS
	useVectors = fastVectors && !settings.network.online && !config::GGPOEnable;
	matrixLoaded = false;
	prefetched = 0;
#endif
	//compile the block's opcodes
	shil_opcode* op;
	for (size_t i = 0; i < block->oplist.size(); i++)
	{
		op = &block->oplist[i];
		
		op->host_offs = GetCursorOffset();

		if (i != 0)
			reg.OpBegin(op, i);

#ifdef ARM32_FAST_VECTORS
		reg.beforeOp(*op);
		if (useVectors && op->op == shop_ftrv && i + 1 < block->oplist.size())
		{
			auto *next = &block->oplist[i + 1];
			// FTRV works in place on aligned four-register FR groups.
			if (next->op == shop_ftrv && op->rd._reg == op->rs1._reg
					&& next->rd._reg == next->rs1._reg && next->rd._reg != op->rd._reg
					&& next->rs2._reg == op->rs2._reg)
			{
				reg.OpEnd(op);
				next->host_offs = GetCursorOffset();
				reg.OpBegin(next, ++i);
				transformPair(*op, *next);
				reg.OpEnd(next);
				matrixLoaded = true;
				continue;
			}
		}
#endif
		compileOp(block, op, optimise);
#ifdef ARM32_FAST_VECTORS
		matrixLoaded = (useVectors && op->op == shop_ftrv)
				|| (matrixLoaded && preservesMatrix(*op));
		reg.finishOp(op);
#else
		reg.OpEnd(op);
#endif
	}
#ifdef ARM32_FAST_VECTORS
	reg.drain();
#endif
	if (block->BlockType == BET_Cond_0 || block->BlockType == BET_Cond_1)
	{
		// Store the arm reg containing sr.T in the block
		// This will be used when the block in (re)linked
		const shil_param param = shil_param(reg_sr_T);
		if (reg.IsAllocg(param))
			((DynaRBI *)block)->T_reg = reg.mapReg(param);
		else
			((DynaRBI *)block)->T_reg = Register();
	}
	reg.Cleanup();

	//Relink written bytes must be added to the count !

	block->relink_offset = GetCursorOffset();
	block->relink_data = 0;

	auto *compiled = static_cast<DynaRBI *>(block);
	compiled->lastOp = block->oplist.empty() ? -1 : static_cast<int>(block->oplist.back().op);
	compiled->lastOpSetsT = !block->oplist.empty() && block->oplist.back().rd._reg == reg_sr_T;
	relinkBlock(compiled);
	Bind(&schedule);
	Mov(r0, block->vaddr);
	jump(intc_sched);
	Finalize();
	codeBuffer.advance(GetCursorOffset());

	u8* pEnd = GetCursorAddress<u8 *>();
	//blk_start might not be the same, due to profiling counters ..
	block->host_opcodes = (pEnd - blk_start) / 4;

	//host code size needs to cover the entire range of the block
	block->host_code_size = pEnd - (u8*)block->code;
}

void Arm32Dynarec::reset()
{
	INFO_LOG(DYNAREC, "Arm32Dynarec::reset");
	::mainloop = nullptr;
	unwinder.clear();

	if (sh4ctx->CpuRunning)
	{
		// Force the dynarec out of mainloop() to regenerate it
		sh4ctx->CpuRunning = 0;
		restarting = true;
	}
	else
		generate_mainloop();
}

void Arm32Dynarec::generate_mainloop()
{
	if (::mainloop != nullptr)
		return;

	INFO_LOG(DYNAREC, "Generating main loop");
	Arm32Assembler ass(*sh4ctx, *codeBuffer);

	ass.genMainLoop();
}

void Arm32Assembler::genMainLoop()
{
	unwinder.start(GetCursorAddress<void *>());
	// Stubs
	Label ngen_LinkBlock_Shared_stub;
// ngen_LinkBlock_Generic_stub
	ngen_LinkBlock_Generic_stub = GetCursorAddress<const void *>();
	Mov(r1,r4);		// djump/pc -> in case we need it ..
	B(&ngen_LinkBlock_Shared_stub);
// ngen_LinkBlock_cond_Branch_stub
	ngen_LinkBlock_cond_Branch_stub = GetCursorAddress<const void *>();
	Mov(r1, 1);
	B(&ngen_LinkBlock_Shared_stub);
// ngen_LinkBlock_cond_Next_stub
	ngen_LinkBlock_cond_Next_stub = GetCursorAddress<const void *>();
	Mov(r1, 0);
	B(&ngen_LinkBlock_Shared_stub);
// ngen_LinkBlock_Shared_stub
	Bind(&ngen_LinkBlock_Shared_stub);
	Mov(r0, lr);
	Sub(r0, r0, 4);		// go before the call
	call((void *)rdv_LinkBlock);
	Bx(r0);
// ngen_FailedToFindBlock_
	ngen_FailedToFindBlock_ = GetCursorAddress<void (*)()>();
	if (mmu_enabled())
	{
		call((void *)rdv_FailedToFindBlock_pc);
	}
	else
	{
		Mov(r0, r4);
		call((void *)rdv_FailedToFindBlock);
	}
	Bx(r0);
// ngen_blockcheckfail
	ngen_blockcheckfail = GetCursorAddress<const void *>();
	call((void *)rdv_BlockCheckFail);
	if (mmu_enabled())
	{
		Label jumpblockLabel;
		Cmp(r0, 0);
		B(ne, &jumpblockLabel);
		loadSh4Reg(r0, reg_nextpc);
		call((void *)bm_GetCodeByVAddr);
		Bind(&jumpblockLabel);
	}
	Bx(r0);

	// Main loop
	Label no_updateLabel;
// mainloop:
	::mainloop = GetCursorAddress<void (*)(void *)>();
	RegisterList savedRegisters = RegisterList::Union(
			RegisterList(r4, r5, r6, r7),
			RegisterList(r8, r9, r10, r11),
			RegisterList(r12, lr));
	{
		UseScratchRegisterScope scope(this);
		scope.ExcludeAll();
		Push(savedRegisters);
	}
	unwinder.allocStack(0, 40);
	unwinder.saveReg(0, r4, 40);
	unwinder.saveReg(0, r5, 36);
	unwinder.saveReg(0, r6, 32);
	unwinder.saveReg(0, r7, 28);
	unwinder.saveReg(0, r8, 24);
	unwinder.saveReg(0, r9, 20);
	unwinder.saveReg(0, r10, 16);
	unwinder.saveReg(0, r11, 12);
	unwinder.saveReg(0, r12, 8);
	unwinder.saveReg(0, lr, 4);
	Label longjumpLabel;
	if (!mmu_enabled())
	{
		// r8: context
		Mov(r8, r0);
	}
	else
	{
		Sub(sp, sp, 4);
		unwinder.allocStack(0, 8);
		Push(r0);									// push context
		unwinder.saveReg(0, r4, 4);

		Mov(r0, reinterpret_cast<uintptr_t>(&jmp_stack));
		Mov(r1, sp);
		Str(r1, MemOperand(r0));

		Bind(&longjumpLabel);

		Ldr(r8, MemOperand(sp));					// r8: context
		Mov(r9, (uintptr_t)mmuAddressLUT);			// r9: mmu LUT
	}
	Ldr(r4, MemOperand(r8, ctxOffset(pc)));			// r4: pc
	B(&no_updateLabel);								// Go to mainloop !
	// this code is here for fall-through behavior of do_iter
	Label do_iter;
	Label cleanup;
// intc_sched: r0 is pc, r1 is cycle_counter
	intc_sched = GetCursorAddress<const void *>();
	Add(r1, r1, SH4_TIMESLICE);
	Str(r1, MemOperand(r8, ctxOffset(cycle_counter)));
	Str(r0, MemOperand(r8, ctxOffset(pc)));
	Ldr(r0, MemOperand(r8, ctxOffset(CpuRunning)));
	Cmp(r0, 0);
	B(eq, &cleanup);
	// Most timeslices end before the next device event. Avoid a C++ call
	// in that case, leaving the full update to handle any pending IRQ.
	Label fullUpdate;
	Ldr(r2, MemOperand(r8, ctxOffset(sh4_sched_next)));
	Ldr(r3, MemOperand(r8, ctxOffset(interrupt_pend)));
	Cmp(r2, SH4_TIMESLICE);
	B(lt, &fullUpdate);
	Cmp(r3, 0);
	B(ne, &fullUpdate);
	Sub(r2, r2, SH4_TIMESLICE);
	Str(r2, MemOperand(r8, ctxOffset(sh4_sched_next)));
	Bx(lr);
	Bind(&fullUpdate);
	Mov(r4, lr);
	call((void *)UpdateSystem_INTC);
	Cmp(r0, 0);
	B(ne, &do_iter);
	Mov(lr, r4);
	Ldr(r1, MemOperand(r8, ctxOffset(cycle_counter)));
	Bx(lr);
// do_iter:
	Bind(&do_iter);
	Ldr(r4, MemOperand(r8, ctxOffset(pc)));

// no_update:
	no_update = GetCursorAddress<const void *>();
	Bind(&no_updateLabel);
	// next_pc _MUST_ be on r4
	Ldr(r0, MemOperand(r8, ctxOffset(CpuRunning)));
	Cmp(r0, 0);
	B(eq, &cleanup);

	if (!mmu_enabled())
	{
		Sub(r2, r8, -rcbOffset(fpcb));
		Ubfx(r1, r4, 1, 24);	// 24+1 bits: 32 MB
									// RAM wraps around so if actual RAM size is 16MB, we won't overflow
		Ldr(pc, MemOperand(r2, r1, LSL, 2));
	}
	else
	{
		Mov(r0, r4);
		call((void *)bm_GetCodeByVAddr);
		Bx(r0);
	}

// cleanup:
	Bind(&cleanup);
	if (mmu_enabled())
		Add(sp, sp, 8);	// pop context & alignment
	{
		UseScratchRegisterScope scope(this);
		scope.ExcludeAll();
		Pop(savedRegisters);
	}
	Bx(lr);

	// Exception handler
	handleException = GetCursorAddress<void (*)()>();
	if (mmu_enabled())
	{
		Mov(r0, reinterpret_cast<uintptr_t>(&jmp_stack));
		Ldr(r1, MemOperand(r0));
		Mov(sp, r1);
		B(&longjumpLabel);
	}

	// MMU Check block: SR.FD == 1 (FPU enabled)
	// r0: vaddr
	checkBlockFpu = GetCursorAddress<void (*)()>();
	loadSh4Reg(r2, reg_sr_status);
	Tst(r2, 1 << 15);			// test SR.FD bit
	Bx(eq, lr);					// return if set
	Mov(r1, Sh4Ex_FpuDisabled);	// exception code
	call((void *)Do_Exception);
	loadSh4Reg(r4, reg_nextpc);
	B(&no_updateLabel);

	// MMU Check block: pc == vaddr
	// r0: vaddr, r1: addr
	checkBlockAddr = GetCursorAddress<void (*)()>();
	loadSh4Reg(r2, reg_nextpc);
	Cmp(r2, r0);
	Bx(eq, lr);
	Mov(r0, r1);
	jump(ngen_blockcheckfail, ne);

	// Polling the Maple DMA status is a hot loop on Naomi. The read
	// handler just returns the live register. Keep all writes and DMA
	// completion events on their normal paths.
	const void *readWord = GetCursorAddress<const void *>();
	Bic(r1, r0, 0xa0000000);
	Mov(r2, SB_MDST_addr);
	Cmp(r1, r2);
	Mov(eq, r1, (u32)&SB_MDST);
	Ldr(eq, r0, MemOperand(r1));
	Bx(eq, lr);
	jump((void *)addrspace::read32);

    // Memory handlers
    for (int s=0;s<6;s++)
	{
		const void* fn=s==0?(void*)addrspace::read8SX32:
				 s==1?(void*)addrspace::read16SX32:
				 s==2?readWord:
				 s==3?(void*)addrspace::write8:
				 s==4?(void*)addrspace::write16:
				 s==5?(void*)addrspace::write32:
				 0;

		bool read=s<=2;

		//r0 to r13
		for (int i=0;i<=13;i++)
		{
			if (i==1 || i ==2 || i == 3 || i == 4 || i==12 || i==13)
				continue;

			const void *v;
			if (i == 0 && s != 3 && s != 4) {
				v = fn;
			}
			else
			{
				v = GetCursorAddress<const void *>();
				Mov(r0, Register(i));
				if (s == 3)
					Uxtb(r1, r1);
				else if (s == 4)
					Uxth(r1, r1);
				jump(fn);
			}

			_mem_hndl[read][s % 3][i] = v;
		}
	}

	for (int optp = SZ_32I; optp <= SZ_64F; optp++)
	{
		//r0 to r13
		for (int reg = 0; reg <= 13; reg++)
		{
			if (reg == 1 || reg == 2 || reg == 3 || reg == 4 || reg == 12 || reg == 13)
				continue;
			if (optp != SZ_32I && reg != 0)
				continue;

			_mem_hndl_SQ32[optp - SZ_32I][reg] = GetCursorAddress<const void *>();

			if (optp == SZ_64F)
			{
				Lsr(r1, r0, 26);
				Cmp(r1, 0x38);
				And(r1, r0, 0x3F);
				Add(r1, r1, r8);
				jump((void *)&addrspace::write64, ne);
				Strd(r2, r3, MemOperand(r1, getRegOffset(reg_sq_buffer) - sizeof(Sh4Context)));
			}
			else
			{
				And(r3, Register(reg), 0x3F);
				Lsr(r2, Register(reg), 26);
				Add(r3, r3, r8);
				Cmp(r2, 0x38);
				if (reg != 0)
					Mov(ne, r0, Register(reg));
				jump((void *)&addrspace::write32, ne);
				Str(r1, MemOperand(r3, getRegOffset(reg_sq_buffer) - sizeof(Sh4Context)));
			}
			Bx(lr);
		}
	}
	Finalize();
	codeBuffer.advance(GetBuffer()->GetSizeInBytes());

	size_t unwindSize = unwinder.end(codeBuffer.getSize() - 128);
	verify(unwindSize <= 128);

    rdv_SetFailedToFindBlockHandler(ngen_FailedToFindBlock_);

	INFO_LOG(DYNAREC, "readm helpers: up to %p", GetCursorAddress<void *>());
}

void Arm32Dynarec::init(Sh4Context& sh4ctx, Sh4CodeBuffer& codeBuffer)
{
	INFO_LOG(DYNAREC, "Initializing the ARM32 dynarec");
#ifdef ARM32_FAST_VECTORS
	fastVectors = config::loadBool("cabinet", "FastVectors", true);
#endif

#if defined(__ANDROID__) && !defined(STRICT_MODE)
	enableCountdown = config::loadBool("cabinet", "Countdown", true);
#endif
	ccmap[shop_test] = eq;
	ccnmap[shop_test] = ne;

	ccmap[shop_seteq] = eq;
	ccnmap[shop_seteq] = ne;
	
	ccmap[shop_setge] = ge;
	ccnmap[shop_setge] = lt;
	
	ccmap[shop_setgt] = gt;
	ccnmap[shop_setgt] = le;

	ccmap[shop_setae] = hs;
	ccnmap[shop_setae] = lo;

	ccmap[shop_setab] = hi;
	ccnmap[shop_setab] = ls;

	this->sh4ctx = &sh4ctx;
	this->codeBuffer = &codeBuffer;
}

void Arm32Dynarec::handleException(host_context_t &context)
{
	context.pc = (uintptr_t)::handleException;
}

RuntimeBlockInfo* Arm32Dynarec::allocateBlock()
{
	generate_mainloop(); // FIXME why is this needed?
	return new DynaRBI(*sh4ctx, *codeBuffer);
};
#endif
