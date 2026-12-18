// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#ifdef __ANDROID__
#include <android/log.h>
#include <atomic>
#include <time.h>

namespace cabinet {
using Counter = std::atomic<unsigned>;
static_assert(Counter::is_always_lock_free);
inline Counter processed{}, drawn{}, skipped{}, silent{}, requested{}, processUs{}, drawUs{}, waitUs{}, swapUs{}, audioWaitUs{}, fenceUs{}, acquireUs{}, triangles{}, sortUs{};
inline Counter queueUs{}, endUs{};
inline Counter jitUs{}, blocks{}, pipelineUs{}, presentStart{}, lateSkips{}, textureHits{}, textureWrites{}, savedBinds{}, vkPresents{};

inline long long micros(clockid_t clock = CLOCK_MONOTONIC) {
	timespec t;
	clock_gettime(clock, &t);
	return t.tv_sec * 1000000LL + t.tv_nsec / 1000;
}
// The caller can return while the presentation worker is still in the driver.
// Track both scopes independently so neither can clear the other's timestamp.
inline Counter asyncPresentStart{};
struct PresentScope {
	Counter& start;
	explicit PresentScope(Counter& start = presentStart) : start(start) {
		start.store(unsigned(micros()), std::memory_order_relaxed);
	}
	~PresentScope() { start.store(0, std::memory_order_relaxed); }
};
inline bool latePresent() {
	const unsigned main = presentStart.load(std::memory_order_relaxed);
	const unsigned worker = asyncPresentStart.load(std::memory_order_relaxed);
	if (!main && !worker)
		return false;
	const unsigned now = unsigned(micros());
	return (main && now - main > 3000) || (worker && now - worker > 3000);
}
struct Timer {
	Counter& counter;
	long long start = micros();
	~Timer() { counter.fetch_add(unsigned(micros() - start), std::memory_order_relaxed); }
};

// Oboe may consume multiple packets together. When enough audio is queued,
// distribute the producer's wait across vblanks instead of blocking mid-frame.
inline std::atomic<bool> audioAhead{false};
inline void pace(unsigned long long guestUs, bool allow) {
	static thread_local unsigned long long previous = 0;
	static thread_local long long deadline = 0;
	const auto delta = guestUs - previous;
	previous = guestUs;
	if (!audioAhead.exchange(false, std::memory_order_relaxed) || !allow
			|| delta < 10000 || delta > 22000) {
		deadline = 0;
		return;
	}
	const auto now = micros();
	deadline += delta;
	if (deadline < now - 3000 || deadline > now + 18000)
		deadline = now;
	if (deadline > now) {
		timespec delay{0, long(deadline - now) * 1000};
		nanosleep(&delay, nullptr);
	}
}

// Called on the emulation thread only. Times on different threads overlap.
inline void vblank(unsigned long long guestUs) {
	static auto guestStart = guestUs;
	const auto now = micros();
	static auto start = now, last = now, cpu = micros(CLOCK_THREAD_CPUTIME_ID);
	static unsigned frames = 0, peak = 0, slow = 0;
	unsigned gap = unsigned(now - last);
	last = now;
	if (gap > peak) peak = gap;
	slow += gap > 25000;
	++frames;
	if (now - start < 1000000) return;
	auto c = micros(CLOCK_THREAD_CPUTIME_ID);
	__android_log_print(ANDROID_LOG_INFO, "FCPerf",
		"us=%lld guest_us=%llu vbl=%u max_us=%u over25=%u cpu_us=%lld proc=%u draws=%u skips=%u process_us=%u draw_us=%u wait_us=%u swap_us=%u audio_wait_us=%u silent=%u requested=%u fence_us=%u acquire_us=%u triangles=%u sort_us=%u jit_us=%u blocks=%u pipeline_us=%u late_skips=%u hits=%u writes=%u saved_binds=%u vk_presents=%u queue_us=%u end_us=%u",
		now-start, guestUs >= guestStart ? guestUs - guestStart : 0ULL, frames, peak, slow, c-cpu, processed.exchange(0), drawn.exchange(0),
		skipped.exchange(0), processUs.exchange(0), drawUs.exchange(0), waitUs.exchange(0),
		swapUs.exchange(0), audioWaitUs.exchange(0), silent.exchange(0), requested.exchange(0),
		fenceUs.exchange(0), acquireUs.exchange(0), triangles.exchange(0), sortUs.exchange(0),
		jitUs.exchange(0), blocks.exchange(0), pipelineUs.exchange(0), lateSkips.exchange(0),
		textureHits.exchange(0), textureWrites.exchange(0), savedBinds.exchange(0), vkPresents.exchange(0), queueUs.exchange(0), endUs.exchange(0));
	guestStart = guestUs;
	start = now;
	cpu = c;
	frames = peak = slow = 0;
}
}
#define CAB_TIME(name) cabinet::Timer cabinetTimer{cabinet::name}
#define CAB_ADD(name, n) cabinet::name.fetch_add(n, std::memory_order_relaxed)
#else
#define CAB_TIME(name) ((void)0)
#define CAB_ADD(name, n) ((void)0)
#endif
