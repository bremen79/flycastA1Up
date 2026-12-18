// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
#include "cabinet.h"
#include "ta_ctx.h"
#include "spg.h"
#include "cfg/option.h"
#include "Renderer_if.h"
#include "serialize.h"
#include "stdclass.h"

#include <algorithm>
#include <condition_variable>
#include <mutex>
#include <vector>

#ifdef __ANDROID__
namespace elan {
void awaitGeometry(TA_context *);
void drainPrepared(TA_context *);
}
#endif
extern u32 fskip;
#ifdef __ANDROID__
static unsigned skipsRemaining;
static bool skippedAutomatically;
#else
static unsigned RenderCount;
#endif

TA_context* ta_ctx;
tad_context ta_tad;

static void tactx_Recycle(TA_context* ctx);
static TA_context *tactx_Find(u32 addr, bool allocnew = false);

void SetCurrentTARC(u32 addr)
{
	if (addr != TACTX_NONE)
	{
		if (ta_ctx)
			SetCurrentTARC(TACTX_NONE);

		verify(ta_ctx == 0);
		//set new context
		ta_ctx = tactx_Find(addr,true);

		//copy cached params
		ta_tad = ta_ctx->tad;
	}
	else
	{
		//Flush cache to context
		verify(ta_ctx != 0);
		ta_ctx->tad=ta_tad;
		
		//clear context
		ta_ctx=0;
		ta_tad.Reset(0);
	}
}

static TA_context* rqueue;
static std::mutex queueMutex;
static std::condition_variable slotAvailable;
static bool cancelWait;

#ifdef __ANDROID__
// Only screen draws count toward the skip interval. Later draws may sample an
// offscreen result or the guest may read it back even when this screen is skipped.
static bool skipScreen(const TA_context& ctx)
{
	if (ctx.rend.isRTT || config::EmulateFramebuffer)
		return false;

	const unsigned interval = std::clamp(config::SkipFrame.get(), 0, 6);
	if (skipsRemaining > interval)
		skipsRemaining = interval;
	if (skipsRemaining != 0)
	{
		--skipsRemaining;
		return true;
	}

	// Bound automatic skipping to one missed opportunity. In particular, a
	// slow pipeline compilation must not let the game run ahead for seconds.
	const int mode = config::AutoSkipFrame;
	if (!skippedAutomatically && config::ThreadedRendering && mode != 0)
	{
		const bool late = mode == 2 && cabinet::latePresent();
		// With a free queue the emulation thread can still be behind.
		// Use the existing four-vblank sample and tolerate display jitter.
		const bool behind = mode == 2 && interval == 0 && SH4SpeedPercent > 0.f
				&& SH4SpeedPercent < 97.f;
		if (late || behind || (rqueue && (mode == 2 || SH4SpeedPercent < 85.f)))
		{
			if (late)
				CAB_ADD(lateSkips, 1);
			skippedAutomatically = true;
			return true;
		}
	}
	skippedAutomatically = false;
	skipsRemaining = interval;
	return false;
}
#endif

bool QueueRender(TA_context* ctx)
{
	verify(ctx != 0);
	
	std::unique_lock<std::mutex> lock(queueMutex);
	bool skipFrame = !rend_is_enabled();
	if (!skipFrame)
	{
#ifdef __ANDROID__
		skipFrame = skipScreen(*ctx);
		const bool waitForSlot = !skipFrame;
#else
		skipFrame = ++RenderCount % (config::SkipFrame + 1) != 0;
		const bool waitForSlot = !skipFrame
				&& (config::AutoSkipFrame == 0 || (config::AutoSkipFrame == 1 && SH4SpeedPercent >= 85.f));
#endif
		if (waitForSlot && config::ThreadedRendering && rqueue != nullptr)
		{
			CAB_TIME(waitUs);
#ifdef __ANDROID__
			cabinet::Timer detail{cabinet::queueUs};
#endif
			slotAvailable.wait(lock, [] { return !rqueue || cancelWait; });
			cancelWait = false;
		}
	}

	if (skipFrame || rqueue)
	{
		lock.unlock();
		tactx_Recycle(ctx);
		if (rend_is_enabled())
		{
			CAB_ADD(skipped, 1);
			fskip++;
		}
		return false;
	}
	// disable net rollbacks until the render thread has processed the frame
	rend_disable_rollback();
	cancelWait = false;
	verify(rqueue == nullptr);
	rqueue = ctx;


	return true;
}

TA_context* DequeueRender()
{
	std::lock_guard<std::mutex> lock(queueMutex);
	if (rqueue != nullptr)
		FrameCount++;

	return rqueue;
}

void ReleaseRenderSlot(TA_context *ctx)
{
	{
		std::lock_guard<std::mutex> lock(queueMutex);
		verify(rqueue == ctx);
		rqueue = nullptr;
	}
	slotAvailable.notify_one();
}

void FinishRender(TA_context *ctx, bool slotReleased)
{
	if (ctx == nullptr)
	{
		std::lock_guard<std::mutex> lock(queueMutex);
		cancelWait = true;
		slotAvailable.notify_one();
		return;
	}
	if (!slotReleased)
		ReleaseRenderSlot(ctx);
	tactx_Recycle(ctx);
}

static std::mutex mtx_pool;
using Lock = std::lock_guard<std::mutex>;

static std::vector<TA_context*> ctx_pool;
static std::vector<TA_context*> ctx_list;

TA_context *tactx_Alloc()
{
	TA_context *ctx = nullptr;
	{
		Lock _(mtx_pool);
		if (!ctx_pool.empty()) {
			ctx = ctx_pool.back();
			ctx_pool.pop_back();
		}
	}

	if (ctx == nullptr) {
		ctx = new TA_context();
		ctx->Alloc();
	}
	return ctx;
}

static void tactx_Recycle(TA_context* ctx)
{
#ifdef __ANDROID__
	elan::awaitGeometry(ctx);
	elan::drainPrepared(ctx);
#endif
	if (ctx->nextContext != nullptr)
		tactx_Recycle(ctx->nextContext);
	Lock _(mtx_pool);
	if (ctx_pool.size() > 3) {
		delete ctx;
	}
	else {
		ctx->Reset();
		ctx_pool.push_back(ctx);
	}
}

static TA_context *tactx_Find(u32 addr, bool allocnew)
{
	TA_context *oldCtx = nullptr;
	for (TA_context *ctx : ctx_list)
	{
		if (ctx->Address == addr) {
			ctx->lastFrameUsed = FrameCount;
			return ctx;
		}
		if (FrameCount - ctx->lastFrameUsed > 60)
			oldCtx = ctx;
	}

	if (allocnew)
	{
		TA_context *ctx;
		if (oldCtx != nullptr)
		{
			ctx = oldCtx;
			ctx->Reset();
		}
		else
		{
			ctx = tactx_Alloc();
			ctx_list.push_back(ctx);
		}
		ctx->Address = addr;
		ctx->lastFrameUsed = FrameCount;

		return ctx;
	}
	return nullptr;
}

TA_context *tactx_Pop(u32 addr)
{
	for (size_t i = 0; i < ctx_list.size(); i++)
	{
		if (ctx_list[i]->Address == addr)
		{
			TA_context *ctx = ctx_list[i];
			
			if (::ta_ctx == ctx)
				SetCurrentTARC(TACTX_NONE);

			ctx_list.erase(ctx_list.begin() + i);

			return ctx;
		}
	}
	return nullptr;
}

void tactx_Term()
{
#ifdef __ANDROID__
	skipsRemaining = 0;
	skippedAutomatically = false;
#endif
	if (ta_ctx != nullptr)
		SetCurrentTARC(TACTX_NONE);

	for (TA_context *ctx : ctx_list)
		delete ctx;
	ctx_list.clear();

	Lock _(mtx_pool);
	for (TA_context *ctx : ctx_pool)
		delete ctx;
	ctx_pool.clear();
}

const u32 NULL_CONTEXT = ~0u;

static void serializeContext(Serializer& ser, const TA_context *ctx)
{
	if (ser.dryrun())
	{
		// Maximum size: address, size, data
		ser.skip(4 + 4 + TA_DATA_SIZE);
		return;
	}
	if (ctx == nullptr)
	{
		ser << NULL_CONTEXT;
		return;
	}
	ser << ctx->Address;
	const tad_context& tad = ctx == ::ta_ctx ? ta_tad : ctx->tad;
	const u32 taSize = tad.thd_data - tad.thd_root;
	ser << taSize;
	ser.serialize(tad.thd_root, taSize);
}

static void deserializeContext(Deserializer& deser, TA_context **pctx)
{
	u32 address;
	deser >> address;
	if (address == NULL_CONTEXT)
	{
		*pctx = nullptr;
		return;
	}
	u32 size;
	deser >> size;
	if (size > TA_DATA_SIZE)
		throw Deserializer::Exception("Invalid TA context size");
	*pctx = tactx_Find(address, true);
	tad_context& tad = (*pctx)->tad;
	deser.deserialize(tad.thd_root, size);
	tad.thd_data = tad.thd_root + size;
	if (deser.version() < Deserializer::V26)
	{
		u32 render_pass_count;
		deser >> render_pass_count;
		deser.skip(sizeof(u32) * render_pass_count);
	}
}

void SerializeTAContext(Serializer& ser)
{
	ser << (u32)ctx_list.size();
	int curCtx = -1;
	for (const auto& ctx : ctx_list)
	{
		if (ctx == ::ta_ctx)
			curCtx = (int)(&ctx - &ctx_list[0]);
		serializeContext(ser, ctx);
	}
	ser << curCtx;
}

void DeserializeTAContext(Deserializer& deser)
{
	if (::ta_ctx != nullptr)
		SetCurrentTARC(TACTX_NONE);
	if (deser.version() >= Deserializer::V25)
	{
		u32 listSize;
		deser >> listSize;
		for (const auto& ctx : ctx_list)
			tactx_Recycle(ctx);
		ctx_list.clear();
		for (u32 i = 0; i < listSize; i++)
		{
			TA_context *ctx;
			deserializeContext(deser, &ctx);
		}
		int curCtx;
		deser >> curCtx;
		if (curCtx >= 0 && curCtx < (int)ctx_list.size())
			SetCurrentTARC(ctx_list[curCtx]->Address);
	}
	else
	{
		TA_context *ta_cur_ctx;
		deserializeContext(deser, &ta_cur_ctx);
		if (ta_cur_ctx != nullptr)
			SetCurrentTARC(ta_cur_ctx->Address);
		if (deser.version() >= Deserializer::V20)
			deserializeContext(deser, &ta_cur_ctx);
	}
}
