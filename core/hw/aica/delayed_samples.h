// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include "rend/mali/placement.h"
#include <pthread.h>
// Exactly one owner advances the ARM7 and AICA. Publish a count of
// already elapsed sample ticks. Each claim is bounded so that a guest
// access waits only for the current group, then takes the rest locally.

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <algorithm>
#include <cassert>
template<class Device>
class DelayedSamples {
    static constexpr unsigned count=255, ready=256, running=512, closing=1024;
    static constexpr unsigned trigger=8, chunk=8, maximum=64;
    static_assert(std::atomic<unsigned>::is_always_lock_free);
    Device &dev;
    std::atomic<unsigned> word{0};
    std::mutex lock;
    std::condition_variable posted,done;
    bool stopped=false;
    std::thread worker;
    void consume() {
        pthread_setname_np(pthread_self(), "Flycast-AICA");
        mali::Placement placement;
        placement.apply(false);
        std::unique_lock<std::mutex> guard(lock);
        for (;;) {
            posted.wait(guard,[&]{return stopped || ((word.load(std::memory_order_acquire)&ready));});
            if (stopped) return;
            guard.unlock();
            auto w=word.load(std::memory_order_acquire);
            while ((w&ready) && !(w&closing)) {
                assert(!(w&running) && (w&count)>0);
                const unsigned n=std::min(w&count,chunk);
                if (!word.compare_exchange_weak(w,w|running,std::memory_order_acq_rel)) continue;
                dev.advance(n);
                w=word.load(std::memory_order_acquire);
                for (;;) {
                    assert((w&running) && (w&count)>=n);
                    auto next=(w-n)&~running;
                    if ((next&closing)||!(next&count)) next&=~ready;
                    if (word.compare_exchange_weak(w,next,std::memory_order_acq_rel)) {
                        if (next&closing) {
                            std::lock_guard<std::mutex> signal(lock);
                            done.notify_one();
                            w=0;
                        } else w=next;
                        break;
                    }
                }
            }
            guard.lock();
        }
    }
public:
    explicit DelayedSamples(Device& d):dev(d),worker(&DelayedSamples::consume,this){}
    void drain() {
        if (word.load(std::memory_order_acquire)==0) return;
        const auto prev=word.fetch_or(closing,std::memory_order_acq_rel);
        if (prev&running) {
            std::unique_lock<std::mutex> guard(lock);
            done.wait(guard,[&]{return !(word.load(std::memory_order_acquire)&running);});
        }
        auto remaining=word.exchange(0,std::memory_order_acq_rel);
        assert(!(remaining&running));
        if (remaining&count) dev.advance(remaining&count);
    }
    void tick() {
        auto w=word.load(std::memory_order_acquire);
        for (;;) {
            assert((w&count)<maximum && !(w&closing));
            unsigned next=w+1;
            if ((next&count)>=trigger) next|=ready;
            if (word.compare_exchange_weak(w,next,std::memory_order_acq_rel)) {
                if ((next&count)==maximum) drain();
                else if ((next^w)&ready) {
                    std::lock_guard<std::mutex> guard(lock);
                    posted.notify_one();
                }
                return;
            }
        }
    }
    ~DelayedSamples() {
        drain();
        {std::lock_guard<std::mutex> guard(lock);stopped=true;posted.notify_one();}
        worker.join();
    }
};

