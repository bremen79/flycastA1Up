// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
#include "cabinet.h"
#include "types.h"
#include <unordered_set>
#ifdef __ANDROID__
#include "cfg/option.h"
#include "hw/mem/addrspace.h"
#include <xxhash.h>
#include <array>
#include <algorithm>
#include <cstdio>
#include <sys/stat.h>
#include <cstring>
#include <memory>
#include <unordered_map>
#include <vector>
#endif

#include "hw/sh4/sh4_interpreter.h"
#include "hw/sh4/sh4_core.h"
#include "hw/sh4/sh4_interrupts.h"

#include "hw/sh4/sh4_mem.h"
#include "hw/sh4/modules/mmu.h"

#include "blockmanager.h"
#include "ngen.h"
#include "decoder.h"
#include "oslib/virtmem.h"
#include "oslib/oslib.h"

#if FEAT_SHREC != DYNAREC_NONE

constexpr u32 CODE_SIZE = 10_MB;
constexpr u32 TEMP_CODE_SIZE = 1_MB;
constexpr u32 FULL_SIZE = CODE_SIZE + TEMP_CODE_SIZE;
DECLARE_CODE_CACHE(SH4_TCB, FULL_SIZE)

static u8* CodeCache;
static u8* TempCodeCache;
ptrdiff_t cc_rx_offset;

static std::unordered_set<u32> smc_hotspots;

static Sh4CodeBuffer codeBuffer;
Sh4Dynarec *sh4Dynarec;
Sh4Recompiler *Sh4Recompiler::Instance;

void *Sh4CodeBuffer::get()
{
	return tempBuffer ? &TempCodeCache[tempLastAddr] : &CodeCache[lastAddr];
}

void Sh4CodeBuffer::advance(u32 size)
{
	if (tempBuffer)
		tempLastAddr += size;
	else
		lastAddr += size;
}

u32 Sh4CodeBuffer::getFreeSpace()
{
	if (tempBuffer)
		return TEMP_CODE_SIZE - tempLastAddr;
	else
		return CODE_SIZE - lastAddr;
}

void *Sh4CodeBuffer::getBase()
{
	return CodeCache;
}

u32 Sh4CodeBuffer::getSize()
{
	return FULL_SIZE;
}

void Sh4CodeBuffer::reset(bool temporary)
{
	if (temporary)
		tempLastAddr = 0;
	else
		lastAddr = 0;
}

#ifdef __ANDROID__
// Only addresses and fingerprints persist. Native code stays in the ordinary
// SH4 code buffer, unlinked until the first matching compilation request.
namespace sh4_profile
{
constexpr u32 MaxBlocks = 6144;
constexpr u32 PageSize = 4096;
constexpr u32 Span = PageSize + 128;
constexpr u32 MaxPages = 768;
constexpr u32 Version = 0x53483401;
constexpr unsigned LearningFrames = 450;

struct Hint
{
	u32 pc, fpscr, bytes;
	u32 reserved = 0;
	u64 fingerprint;
};

struct Header
{
	u32 version, count;
	u64 checksum;
};

static_assert(sizeof(Hint) == 24 && sizeof(Header) == 16);

struct Discard
{
	void operator()(RuntimeBlockInfo *block) const
	{
		// Setup did not register a staged block in the protected block counters.
		block->sh4_code_size = 0;
		delete block;
	}
};

using Pending = std::unique_ptr<RuntimeBlockInfo, Discard>;
using Snapshot = std::array<u8, Span>;
static std::unordered_map<u32, Pending> pending;
static std::unordered_map<u32, Snapshot> pages;
static std::vector<Hint> hints;
static std::string path;
static unsigned frame;
static bool ready, learning, fromState;

static bool supportsProfile(bool state)
{
	// Boot hints identify protected SH4 RAM pages on every board. Restored
	// programs use separate profiles and retain their existing restrictions.
	if (!state)
		return RAM_SIZE == 16_MB || RAM_SIZE == 32_MB;
#ifdef FLYCAST_MALI_G52
	if (settings.platform.isConsole())
		return RAM_SIZE == 16_MB;
	if (settings.platform.isNaomi1())
		return RAM_SIZE == 32_MB;
#endif
	return settings.platform.isNaomi2() && RAM_SIZE == 32_MB;
}

static bool supported()
{
	return supportsProfile(fromState) && !mmu_enabled()
			&& IReadMem16 == &addrspace::read16 && config::DynarecEnabled
			&& config::Sh4Clock == 200 && !settings.network.online && !config::GGPOEnable;
}

static u32 page(u32 pc)
{
	return (pc & RAM_MASK) & ~(PageSize - 1);
}

static bool valid(u32 pc, u32 bytes)
{
	const u32 region = pc & 0xfe000000;
	return (region == 0x0c000000 || region == 0x8c000000 || region == 0xac000000)
			&& !(pc & 1) && bytes && !(bytes & 1) && bytes <= PageSize - (pc & (PageSize - 1))
			&& (pc & RAM_MASK) >= 0x10000 && pc != 0xac010000 && page(pc) <= RAM_SIZE - Span;
}

static bool eligible(const RuntimeBlockInfo& b)
{
	return b.read_only && !b.temp_block && b.addr == b.vaddr && !b.blockcheck_failures
			&& valid(b.addr, b.sh4_code_size) && !(b.fpu_cfg.full >> 22)
			&& !(b.BlockType == BET_Cond_0 && b.BranchBlock < b.vaddr);
}

static void discardCode()
{
	pending.clear();
	pages.clear();
}

static void reset()
{
	discardCode();
	hints.clear();
	path.clear();
	frame = 0;
	ready = learning = fromState = false;
}

static bool readHints()
{
	FILE *file = std::fopen(path.c_str(), "rb");
	if (!file)
		return false;
	Header header{};
	bool ok = std::fread(&header, sizeof(header), 1, file) == 1
			&& header.version == Version && header.count && header.count <= MaxBlocks;
	if (ok)
	{
		hints.resize(header.count);
		ok = std::fread(hints.data(), sizeof(Hint), hints.size(), file) == hints.size()
				&& std::fgetc(file) == EOF && !std::ferror(file)
				&& XXH64(hints.data(), hints.size() * sizeof(Hint), Version) == header.checksum;
	}
	ok = ok && std::all_of(hints.begin(), hints.end(), [](const Hint& h) {
		return !h.reserved && !(h.fpscr >> 22) && valid(h.pc, h.bytes);
	});
#ifdef FLYCAST_MALI_G52
	// Record one cache hit per profile load for startup eviction.
	if (ok)
		futimens(fileno(file), nullptr);
#endif
	std::fclose(file);
	if (!ok)
	{
		hints.clear();
		return false;
	}
	return true;
}

static void saveHints()
{
	if (hints.empty())
		return;
	const std::string tmp = path + ".tmp";
	FILE *file = std::fopen(tmp.c_str(), "wb");
	if (!file)
		return;
	const Header header{Version, u32(hints.size()), XXH64(hints.data(), hints.size() * sizeof(Hint), Version)};
	const bool ok = std::fwrite(&header, sizeof(header), 1, file) == 1
			&& std::fwrite(hints.data(), sizeof(Hint), hints.size(), file) == hints.size();
	if (std::fclose(file) || !ok || std::rename(tmp.c_str(), path.c_str()))
		std::remove(tmp.c_str());
	else
		NOTICE_LOG(DYNAREC, "Saved %zu SH4 hints (%s)", hints.size(), fromState ? "state" : "boot");
}

static void observe(const RuntimeBlockInfo& b)
{
	if (path.empty() || (!learning && ready) || hints.size() >= MaxBlocks || !eligible(b) || !supported())
		return;
	// Start the boot window at the first eligible block in guest RAM.
	ready = true;
	if (learning && (!fromState || frame > 10 || !settings.platform.isNaomi2()))
		hints.push_back({b.vaddr, b.fpu_cfg.full, b.sh4_code_size, 0, XXH64(&mem_b[page(b.addr)], Span, Version)});
}

static void prepare()
{
	const auto available = codeBuffer.getFreeSpace();
	for (const auto& h : hints)
	{
		if (codeBuffer.getFreeSpace() < 4_MB || available - codeBuffer.getFreeSpace() >= 2_MB)
			break;
		if (pending.count(h.pc) || !bm_IsRamPageProtected(h.pc) || smc_hotspots.count(h.pc))
			continue;
		const u32 p = page(h.pc);
		if (XXH64(&mem_b[p], Span, Version) != h.fingerprint)
			continue;

		fpscr_t cfg{};
		cfg.full = h.fpscr;
		Pending block(sh4Dynarec->allocateBlock());
		block->sh4_code_size = 0;
		try
		{
			if (!block->Setup(h.pc, cfg, true) || block->sh4_code_size != h.bytes)
				continue;
		}
		catch (const FlycastException&)
		{
			continue;
		}
		block->blockcheck_failures = 0;
		if (!eligible(*block))
			continue;
		if (pages.find(p) == pages.end())
		{
			if (pages.size() == MaxPages)
				break;
			std::memcpy(pages[p].data(), &mem_b[p], Span);
		}
		sh4Dynarec->compile(block.get(), false, true);
		pending.emplace(h.pc, std::move(block));
	}
	NOTICE_LOG(DYNAREC, "Prepared %zu SH4 blocks (%s)", pending.size(), fromState ? "state" : "boot");
}

// Called only by the regular compiler on a real cache miss. Compare the
// complete page including any constants folded by the SH4 optimizer.
static RuntimeBlockInfo *take(u32 pc, u32 failures)
{
	if (pending.empty() || failures || !supported())
		return nullptr;
	const auto it = pending.find(pc);
	if (it == pending.end())
		return nullptr;
	Pending block = std::move(it->second);
	pending.erase(it);
	const auto saved = pages.find(page(pc));
	if (block->fpu_cfg.full != Sh4cntx.fpscr.full || (block->has_fpu_op && Sh4cntx.sr.FD)
			|| !bm_IsRamPageProtected(pc) || smc_hotspots.count(pc) || saved == pages.end()
			|| std::memcmp(saved->second.data(), &mem_b[page(pc)], Span))
		return nullptr;
	block->SetProtectedFlags();
	verify(block->read_only);
	return block.release();
}
}

void Sh4Recompiler::beginProfile(bool state)
{
	using namespace sh4_profile;
	sh4_profile::reset();
	if (!supportsProfile(state) || settings.content.fileName.empty()
			|| !config::DynarecEnabled || settings.network.online || config::GGPOEnable)
		return;
	const auto& name = settings.content.fileName;
	const auto& id = settings.content.gameId;
	const u64 key = XXH64(name.data(), name.size(), XXH64(id.data(), id.size(), Version));
	path = hostfs::getShaderCachePath("sh4-v1-" + std::to_string(key) + (state ? "-state.bin" : "-boot.bin"));
	fromState = ready = state;
}

void Sh4Recompiler::profileVBlank()
{
	using namespace sh4_profile;
	if (!ready || !Sh4cntx.CpuRunning)
		return;
	if (!supported())
	{
		sh4_profile::reset();
		return;
	}
	if (++frame == 1)
	{
		if (readHints())
			prepare();
		learning = pending.empty();
		hints.clear();
		if (learning)
			hints.reserve(MaxBlocks);
	}
	if (frame >= LearningFrames)
	{
		if (learning)
			saveHints();
		sh4_profile::reset();
	}
}
#endif

void Sh4Recompiler::clear_temp_cache(bool full)
{
	//printf("recSh4:Temp Code Cache clear at %08X\n", curr_pc);
	codeBuffer.reset(true);
	bm_ResetTempCache(full);
}

void Sh4Recompiler::ResetCache()
{
#ifdef __ANDROID__
	sh4_profile::discardCode();
#endif
	INFO_LOG(DYNAREC, "recSh4:Dynarec Cache clear at %08X free space %d", getContext()->pc, codeBuffer.getFreeSpace());
	codeBuffer.reset(false);
	bm_ResetCache();
	smc_hotspots.clear();
	clear_temp_cache(true);
}

void Sh4Recompiler::Run()
{
	getContext()->restoreHostRoundingMode();

	u8 *sh4_dyna_rcb = (u8 *)getContext() + sizeof(Sh4Context);
	INFO_LOG(DYNAREC, "cntx // fpcb offset: %td // pc offset: %td // pc %08X", (u8*)p_sh4rcb->fpcb - sh4_dyna_rcb,
			(u8*)&getContext()->pc - sh4_dyna_rcb, getContext()->pc);
	
	sh4Dynarec->mainloop(sh4_dyna_rcb);

	getContext()->CpuRunning = false;
}

void AnalyseBlock(RuntimeBlockInfo* blk);

bool RuntimeBlockInfo::Setup(u32 rpc, fpscr_t rfpu_cfg, bool speculative)
{
	addr = host_code_size = 0;
	guest_cycles = guest_opcodes = host_opcodes = 0;
	sh4_code_size = 0;
	pBranchBlock=pNextBlock=0;
	code=0;
	has_jcond=false;
	BranchBlock = NullAddress;
	NextBlock = NullAddress;
	BlockType = BET_SCL_Intr;
	has_fpu_op = false;
	temp_block = false;
	
	vaddr = rpc;
	if (vaddr & 1)
	{
		// read address error
		Do_Exception(vaddr, Sh4Ex_AddressErrorRead);
		return false;
	}
	else if (mmu_enabled())
	{
		MmuError rv = mmu_instruction_translation(vaddr, addr);
		if (rv != MmuError::NONE)
		{
			DoMMUException(vaddr, rv, MMU_TT_IREAD);
			return false;
		}
	}
	else
	{
		addr = vaddr;
	}
	fpu_cfg=rfpu_cfg;
	
	oplist.clear();
	oplist.reserve(8);

	try {
		if (!dec_DecodeBlock(this, SH4_TIMESLICE / 2, speculative))
			return false;
	}
	catch (const SH4ThrownException& ex) {
		if (!speculative)
			Do_Exception(rpc, ex.expEvn);
		return false;
	}
	if (speculative)
		read_only = true;
	else
		SetProtectedFlags();

	AnalyseBlock(this);

	return true;
}

//Called to compile code @pc
static DynarecCodeEntryPtr compilePC(u32 blockcheck_failures)
{
	CAB_TIME(jitUs);
	CAB_ADD(blocks, 1);
	const u32 pc = Sh4cntx.pc;

	if (codeBuffer.getFreeSpace() < 32_KB || pc == 0x8c0000e0 || pc == 0xac010000 || pc == 0xac008300)
		Sh4Recompiler::Instance->ResetCache();

#ifdef __ANDROID__
	if (auto *ready = sh4_profile::take(pc, blockcheck_failures))
	{
		bm_AddBlock(ready);
		return ready->code;
	}
#endif
	RuntimeBlockInfo* rbi = sh4Dynarec->allocateBlock();

	if (!rbi->Setup(pc, Sh4cntx.fpscr))
	{
		delete rbi;
		return nullptr;
	}
	rbi->blockcheck_failures = blockcheck_failures;
	if (smc_hotspots.find(rbi->addr) != smc_hotspots.end())
	{
		codeBuffer.useTempBuffer(true);
		if (codeBuffer.getFreeSpace() < 32_KB)
			Sh4Recompiler::Instance->clear_temp_cache(false);
		rbi->temp_block = true;
		if (rbi->read_only)
			INFO_LOG(DYNAREC, "WARNING: temp block %x (%x) is protected!", rbi->vaddr, rbi->addr);
	}
	bool do_opts = !rbi->temp_block;
	bool block_check = !rbi->read_only;
	sh4Dynarec->compile(rbi, block_check, do_opts);
	verify(rbi->code != nullptr);

	bm_AddBlock(rbi);
#ifdef __ANDROID__
	sh4_profile::observe(*rbi);
#endif

	codeBuffer.useTempBuffer(false);

	return rbi->code;
}

DynarecCodeEntryPtr DYNACALL rdv_FailedToFindBlock_pc()
{
	return rdv_FailedToFindBlock(Sh4cntx.pc);
}

DynarecCodeEntryPtr DYNACALL rdv_FailedToFindBlock(u32 pc)
{
	//DEBUG_LOG(DYNAREC, "rdv_FailedToFindBlock %08x", pc);
	Sh4cntx.pc=pc;
	DynarecCodeEntryPtr code = compilePC(0);
	if (code == NULL)
		code = bm_GetCodeByVAddr(Sh4cntx.pc);
	else
		code = (DynarecCodeEntryPtr)CC_RW2RX(code);
	return code;
}

static void ngen_FailedToFindBlock_internal() {
	rdv_FailedToFindBlock(Sh4cntx.pc);
}

void (*ngen_FailedToFindBlock)() = &ngen_FailedToFindBlock_internal;

// addr must be the physical address of the start of the block
DynarecCodeEntryPtr DYNACALL rdv_BlockCheckFail(u32 addr)
{
	DEBUG_LOG(DYNAREC, "rdv_BlockCheckFail @ %08x", addr);
	u32 blockcheck_failures = 0;
	if (mmu_enabled())
	{
		RuntimeBlockInfoPtr block = bm_GetBlock(addr);
		if (block)
		{
			blockcheck_failures = block->blockcheck_failures + 1;
			if (blockcheck_failures > 5)
			{
				bool inserted = smc_hotspots.insert(addr).second;
				if (inserted)
					DEBUG_LOG(DYNAREC, "rdv_BlockCheckFail SMC hotspot @ %08x fails %d", addr, blockcheck_failures);
			}
			bm_DiscardBlock(block.get());
		}
	}
	else
	{
		Sh4cntx.pc = addr;
		Sh4Recompiler::Instance->ResetCache();
	}
	return (DynarecCodeEntryPtr)CC_RW2RX(compilePC(blockcheck_failures));
}

//Finds or compiles code @pc
static DynarecCodeEntryPtr findOrCompile()
{
	DynarecCodeEntryPtr rv = bm_GetCodeByVAddr(Sh4cntx.pc);  // Returns exec addr
	if (rv == ngen_FailedToFindBlock)
		rv = (DynarecCodeEntryPtr)CC_RW2RX(compilePC(0));  // Returns rw addr
	
	return rv;
}

void* DYNACALL rdv_LinkBlock(u8* code,u32 dpc)
{
	// code is the RX addr to return after, however bm_GetBlock returns RW
	//DEBUG_LOG(DYNAREC, "rdv_LinkBlock %p pc %08x", code, dpc);
	RuntimeBlockInfoPtr rbi = bm_GetBlock(code);
	bool stale_block = false;
	if (!rbi)
	{
		stale_block = true;
		rbi = bm_GetStaleBlock(code);
	}
	
	verify(rbi != NULL);

	u32 bcls = BET_GET_CLS(rbi->BlockType);

	if (bcls == BET_CLS_Static)
	{
		if (rbi->BlockType == BET_StaticIntr)
			Sh4cntx.pc = rbi->NextBlock;
		else
			Sh4cntx.pc = rbi->BranchBlock;
	}
	else if (bcls == BET_CLS_Dynamic)
	{
		Sh4cntx.pc = dpc;
	}
	else if (bcls == BET_CLS_COND)
	{
		if (dpc)
			Sh4cntx.pc = rbi->BranchBlock;
		else
			Sh4cntx.pc = rbi->NextBlock;
	}

	DynarecCodeEntryPtr rv = findOrCompile();  // Returns rx ptr

	if (mmu_enabled())
		return (void *)rv;
	if (!stale_block)
	{
		if (bcls == BET_CLS_Dynamic)
		{
			verify(rbi->relink_data == 0 || rbi->pBranchBlock == NULL);

			if (rbi->pBranchBlock != NULL)
			{
				rbi->pBranchBlock->RemRef(rbi);
				rbi->pBranchBlock = NULL;
				rbi->relink_data = 1;
			}
			else if (rbi->relink_data == 0)
			{
				rbi->pBranchBlock = bm_GetBlock(Sh4cntx.pc).get();
				rbi->pBranchBlock->AddRef(rbi);
			}
		}
		else
		{
			RuntimeBlockInfo* nxt = bm_GetBlock(Sh4cntx.pc).get();

			if (rbi->BranchBlock == Sh4cntx.pc)
				rbi->pBranchBlock = nxt;
			if (rbi->NextBlock == Sh4cntx.pc)
				rbi->pNextBlock = nxt;

			nxt->AddRef(rbi);
		}
		u32 ncs = rbi->relink_offset + rbi->Relink();
		verify(rbi->host_code_size >= ncs);
		rbi->host_code_size = ncs;
	}
	else
	{
		INFO_LOG(DYNAREC, "null RBI: from %08X to %08X -- unlinked stale block -- code %p next %p", rbi->vaddr, Sh4cntx.pc, code, rv);
	}
	
	return (void*)rv;
}

void Sh4Recompiler::Reset(bool hard)
{
#ifdef __ANDROID__
	sh4_profile::reset();
#endif
	super::Reset(hard);
	if (hard)
		// in case ram base has changed
		sh4Dynarec->init(*getContext(), codeBuffer);
	ResetCache();
	if (hard)
		bm_Reset();
}

void Sh4Recompiler::Init()
{
	INFO_LOG(DYNAREC, "Sh4Recompiler::Init");
	super::Init();
	bm_Init();
	
	if (addrspace::virtmemEnabled())
		verify(&mem_b[0] == ((u8*)getContext()->sq_buffer + sizeof(Sh4Context) + 0x0C000000));

	// Call the platform-specific magic to make the pages RWX
	CodeCache = nullptr;
#ifdef FEAT_NO_RWX_PAGES
	bool rc = virtmem::prepare_jit_block(SH4_TCB, FULL_SIZE, (void**)&CodeCache, &cc_rx_offset);
#else
	bool rc = virtmem::prepare_jit_block(SH4_TCB, FULL_SIZE, (void**)&CodeCache);
#endif
	verify(rc);
	// Ensure the pointer returned is non-null
	verify(CodeCache != nullptr);

	TempCodeCache = CodeCache + CODE_SIZE;
	sh4Dynarec->init(*getContext(), codeBuffer);
	bm_ResetCache();
}

void Sh4Recompiler::Term()
{
#ifdef __ANDROID__
	sh4_profile::reset();
#endif
	INFO_LOG(DYNAREC, "Sh4Recompiler::Term");
#ifdef FEAT_NO_RWX_PAGES
	if (CodeCache != nullptr)
		virtmem::release_jit_block(CodeCache, (u8 *)CodeCache + cc_rx_offset, FULL_SIZE);
#else
	if (CodeCache != nullptr && CodeCache != SH4_TCB)
		virtmem::release_jit_block(CodeCache, FULL_SIZE);
#endif
	CodeCache = nullptr;
	TempCodeCache = nullptr;
	bm_Term();
	super::Term();
}

Sh4Executor *Get_Sh4Recompiler()
{
	return new Sh4Recompiler();
}

static bool translateAddress(u32 addr, int size, u32 access, u32& outAddr, RuntimeBlockInfo* block)
{
	if (mmu_enabled() && mmu_is_translated(addr, size))
	{
		if (addr & (size - 1))
			// Unaligned
			return false;
		if (block != nullptr
				&& (addr >> 12) != (block->vaddr >> 12)
				&& (addr >> 12) != ((block->vaddr + block->sh4_code_size - 1) >> 12))
			// When full mmu is on, only consider addresses in the same 4k page
			return false;

		u32 paddr;
		MmuError rv = access == MMU_TT_DREAD ?
				mmu_data_translation<MMU_TT_DREAD>(addr, paddr)
				: mmu_data_translation<MMU_TT_DWRITE>(addr, paddr);
		if (rv != MmuError::NONE)
			return false;

		addr = paddr;
	}
	outAddr = addr;

	return true;
}

bool rdv_readMemImmediate(u32 addr, int size, void*& ptr, bool& isRam, u32& physAddr, RuntimeBlockInfo* block)
{
	size = std::min(size, 4);
	if (!translateAddress(addr, size, MMU_TT_DREAD, physAddr, block))
		return false;
	ptr = addrspace::readConst(physAddr, isRam, size);

	return true;
}

bool rdv_writeMemImmediate(u32 addr, int size, void*& ptr, bool& isRam, u32& physAddr, RuntimeBlockInfo* block)
{
	size = std::min(size, 4);
	if (!translateAddress(addr, size, MMU_TT_DWRITE, physAddr, block))
		return false;
	ptr = addrspace::writeConst(physAddr, isRam, size);

	return true;
}

void rdv_SetFailedToFindBlockHandler(void (*handler)())
{
	ngen_FailedToFindBlock = handler;
}
#endif  // FEAT_SHREC != DYNAREC_NONE
