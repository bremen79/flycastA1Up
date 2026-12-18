// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include "cabinet.h"
#include "job_manager.h"
#include "placement.h"
#include <android/hardware_buffer.h>
#include <android/log.h>
#include <sys/socket.h>
#include <sys/mman.h>
#include <unistd.h>

namespace mali
{
// Android's public NDK exports the gralloc descriptors over a Unix socket.
// Accept a single allocation of the requested size. Ignore metadata fds.
class DisplayBuffer
{
	static int exportFd(AHardwareBuffer *buffer, u32 size)
	{
		int pair[2];
		if (socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, pair))
			return -1;
		alignas(cmsghdr) char control[CMSG_SPACE(16 * sizeof(int))];
		char payload[2048];
		iovec vec{payload, sizeof payload};
		msghdr msg{};
		msg.msg_iov = &vec;
		msg.msg_iovlen = 1;
		msg.msg_control = control;
		msg.msg_controllen = sizeof control;
		int fd = -1;
		if (!AHardwareBuffer_sendHandleToUnixSocket(buffer, pair[0])
				&& recvmsg(pair[1], &msg, MSG_CMSG_CLOEXEC) > 0) {
			for (auto c = CMSG_FIRSTHDR(&msg); c; c = CMSG_NXTHDR(&msg, c)) {
				if (c->cmsg_level != SOL_SOCKET || c->cmsg_type != SCM_RIGHTS)
					continue;
				size_t count = (c->cmsg_len - CMSG_LEN(0)) / sizeof(int);
				auto *fds = reinterpret_cast<int *>(CMSG_DATA(c));
				for (size_t i = 0; i < count; ++i) {
					off64_t bytes = lseek64(fds[i], 0, SEEK_END);
					if (bytes >= size && bytes < size + 65536 && fd < 0 && !(msg.msg_flags & MSG_CTRUNC))
						fd = fds[i];
					else
						close(fds[i]);
				}
			}
		}
		close(pair[0]);
		close(pair[1]);
		return fd;
	}

public:
	AHardwareBuffer *buffer = nullptr;
	u32 address = 0, bytes = 0, stride = 0;
	Mali7Import mapping{};

	bool init(Mali7Manager& jm, AHardwareBuffer *b, unsigned scale = 1)
	{
		buffer = b;
		AHardwareBuffer_acquire(b);
		AHardwareBuffer_Desc d{};
		AHardwareBuffer_describe(buffer, &d);
#ifdef FC_JM_TRACE
		__android_log_print(4,"FCProbe","window %u x %u stride=%u fmt=%u usage=%x",d.width,d.height,d.stride,d.format,unsigned(d.usage));
#endif
		if (d.width != 640 * scale || d.height != 480 * scale || d.layers != 1
				|| d.format != AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM)
			return false;
		if (d.stride < d.width || d.stride > 2048 || d.stride % 16)
			return false;
		stride = d.stride * 4;
		bytes = stride * d.height;
		int fd = exportFd(buffer, bytes);
#ifdef FC_JM_TRACE
		__android_log_print(4,"FCProbe","fd=%d",fd);
#endif
		if (fd < 0)
			return false;
		bool ok = mali7_import(&jm, fd, bytes, &mapping);
		close(fd);
#ifdef FC_JM_TRACE
		__android_log_print(4,"FCProbe","import %d flags=%x",ok,unsigned(mapping.flags));
#endif
		address = mapping.address;
		return ok;
	}

	void reset()
	{
		if (mapping.ptr)
			munmap(mapping.ptr, mapping.size);
		if (buffer)
			AHardwareBuffer_release(buffer);
		buffer = nullptr;
		address = 0;
		mapping = {};
	}
	~DisplayBuffer() { reset(); }
};
}

#include <android/native_window.h>
#include <dlfcn.h>
#include <poll.h>
#include "wsi/context.h"
#include <thread>
#include <mutex>
#include <condition_variable>

namespace mali
{
// The cabinet's API 29 libnativewindow supplies these additional queue
// operations. Resolve at runtime. Menu and game frames share one producer.
class WindowQueue
{
	struct WindowBuffer;
	ANativeWindow *window = nullptr;
	WindowBuffer *pending = nullptr;
	DisplayBuffer *current = nullptr;
	DisplayBuffer pool[8];
	Mali7Manager *manager = nullptr;
	bool active = false;
	int format = 0;
	void *lib = nullptr;
	int (*dequeue)(ANativeWindow *, WindowBuffer **, int *) = nullptr;
	int (*queue)(ANativeWindow *, WindowBuffer *, int) = nullptr;
	int (*cancel)(ANativeWindow *, WindowBuffer *, int) = nullptr;
	int (*setCount)(ANativeWindow *, size_t) = nullptr;
	int (*dimensions)(ANativeWindow *, int, int) = nullptr;
	int (*usage)(ANativeWindow *, uint64_t) = nullptr;
	AHardwareBuffer *(*getBuffer)(WindowBuffer *) = nullptr;

	template<class T>
	bool symbol(T& dst, const char *name)
	{
		dst = reinterpret_cast<T>(dlsym(lib, name));
		return dst != nullptr;
	}

public:
	bool init(Mali7Manager& jm)
	{
		void *w, *d;
		GraphicsContext::Instance()->getWindow(&w, &d);
		window = static_cast<ANativeWindow *>(w);
		manager = &jm;
		lib = dlopen("libnativewindow.so", RTLD_NOW | RTLD_LOCAL);
		return window && lib && symbol(dequeue,"ANativeWindow_dequeueBuffer")
			&& symbol(queue,"ANativeWindow_queueBuffer") && symbol(cancel,"ANativeWindow_cancelBuffer")
			&& symbol(setCount,"ANativeWindow_setBufferCount")
			&& symbol(dimensions, "ANativeWindow_setBuffersDimensions")
			&& symbol(usage,"ANativeWindow_setUsage") && symbol(getBuffer,"ANativeWindowBuffer_getHardwareBuffer");
	}

	DisplayBuffer *acquire(unsigned scale)
	{
		if (pending)
			return nullptr;
		if (!active) {
			format = ANativeWindow_getFormat(window);
			if (ANativeWindow_setBuffersGeometry(window, 640 * scale, 480 * scale, AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM))
				return nullptr;
			active = true;
			if (setCount(window, 4) || dimensions(window,640 * scale,480 * scale) || usage(window, AHARDWAREBUFFER_USAGE_GPU_FRAMEBUFFER
					| AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE | AHARDWAREBUFFER_USAGE_CPU_READ_RARELY))
				return nullptr;
		}
		int fence = -1;
		WindowBuffer *next = nullptr;
		int status = dequeue(window, &next, &fence);
		if (status) {
#ifdef FC_JM_TRACE
			__android_log_print(4,"FCProbe","dequeue %d",status);
#endif
			return nullptr;
		}
		if (fence >= 0) {
			pollfd p{fence, POLLIN, 0};
			if (poll(&p, 1, 500) != 1 || !(p.revents & POLLIN)) {
				cancel(window, next, fence);
				return nullptr;
			}
			close(fence);
		}
		auto *buffer = getBuffer(next);
		for (auto& image : pool) {
			if (!buffer)
				break;
			if (!image.buffer && !image.init(*manager, buffer, scale))
				break;
			if (image.buffer == buffer && image.address) {
				current = &image;
				pending = next;
				return current;
			}
		}
		cancel(window, next, -1);
		return nullptr;
	}

	bool show(DisplayBuffer *buffer, int fence)
	{
		if (!pending || buffer != current)
			return false;
		int status = queue(window, pending, fence);
		pending = nullptr;
		current = nullptr;
		return status == 0;
	}

	void hide()
	{
		if (pending) {
			cancel(window, pending, -1);
			pending = nullptr;
		}
		if (active) {
			usage(window, AHARDWAREBUFFER_USAGE_GPU_FRAMEBUFFER);
			setCount(window, 0);
			dimensions(window,0,0);
			ANativeWindow_setBuffersGeometry(window, 0, 0, format);
			for (auto& b : pool)
				b.reset();
			current = nullptr;
			active = false;
		}
	}

	~WindowQueue()
	{
		if (lib)
			dlclose(lib);
	}
};

// Only the presentation thread talks to BufferQueue while a game is
// running. It returns the previous buffer with its JM completion fence
// and acquires the next one while the CPU builds the next job chain.
class Display
{
	WindowQueue output;
	unsigned scale = 1;
	std::thread worker;
	std::mutex mutex;
	std::condition_variable changed;
	enum class State { Empty, Fetch, Ready, Post, Failed, Stop };
	State state = State::Empty;
	DisplayBuffer *image = nullptr;
	int fence = -1;

	void run()
	{
		pthread_setname_np(pthread_self(), "Flycast-Display");
		Placement placement;
		placement.apply(false);
		std::unique_lock<std::mutex> lock(mutex);
		for (;;) {
			changed.wait(lock, [this] {
				return state == State::Post || state == State::Fetch || state == State::Stop;
			});
			if (state == State::Stop)
				return;
			const bool post = state == State::Post;
			lock.unlock();
			DisplayBuffer *next = nullptr;
			{
				// Include BufferQueue backpressure and the release fence, but
				// never count time waiting for the renderer to submit a frame.
				cabinet::PresentScope presenting(cabinet::asyncPresentStart);
				if (!post || output.show(image, fence))
					next = output.acquire(scale);
			}
			lock.lock();
			image = next;
			state = next ? State::Ready : State::Failed;
			changed.notify_one();
		}
	}

public:
	bool init(Mali7Manager& jm)
	{
		return output.init(jm);
	}
	DisplayBuffer *acquire(unsigned requestedScale)
	{
		std::unique_lock<std::mutex> lock(mutex);
		if (state == State::Empty) {
			scale = requestedScale;
			state = State::Fetch;
			worker = std::thread([this] { run(); });
		}
		changed.wait(lock, [this] { return state == State::Ready || state == State::Failed; });
		return scale == requestedScale ? image : nullptr;
	}
	bool show(DisplayBuffer *buffer, int fd)
	{
		std::lock_guard<std::mutex> lock(mutex);
		if (state != State::Ready || image != buffer) {
			if (fd >= 0)
				close(fd);
			return false;
		}
		fence = fd;
		state = State::Post;
		changed.notify_one();
		return true;
	}
	bool running() const { return worker.joinable(); }
	void stop()
	{
		if (!worker.joinable())
			return;
		{
			std::unique_lock<std::mutex> lock(mutex);
			changed.wait(lock, [this] { return state == State::Ready || state == State::Failed; });
			state = State::Stop;
			changed.notify_one();
		}
		worker.join();
		state = State::Empty;
	}
	void hide()
	{
		stop();
		output.hide();
	}
	~Display() { stop(); }
};
}
