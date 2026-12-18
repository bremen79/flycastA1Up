// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
// SPDX-License-Identifier: GPL-2.0-or-later
// ARM32 Kbase Job Manager 11.17. Use the normal application device context.
// This backend only supports the tested G52 revision and 4 KiB pages.
#include "job_manager.h"
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <stdatomic.h>
#include <stddef.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

enum { PageBytes = 4096, DeviceType = 0x80 };
typedef struct { uint16_t major, minor; } Version;
typedef struct { uint64_t address; uint32_t length, flags; } Properties;
typedef union {
	struct { uint64_t pages, committed, growth, flags; } request;
	struct { uint64_t flags, handle; } result;
} Allocation;
typedef struct { uint64_t address; uint32_t count, stride; } Submission;
typedef struct { uint8_t id, type; } Dependency;
typedef struct {
	uint64_t job, token, complement, resources;
	uint16_t resourceCount, legacy;
	Dependency dependencies[2];
	uint8_t id, priority, device, jobSlot;
	uint32_t requirements;
} Atom;
typedef struct {
	uint32_t result;
	uint8_t id, reserved[3];
	uint64_t token, complement;
} Completion;
_Static_assert(sizeof(Atom) == 48 && offsetof(Atom, id) == 40 &&
		offsetof(Atom, dependencies) == 36 && sizeof(Completion) == 24, "JM ABI");
_Static_assert(sizeof(Submission) == 16 && sizeof(Allocation) == 32, "ioctl ABI");

static bool compatible(const uint8_t *data, size_t size)
{
	unsigned seen = 0;
	while (size) {
		if (size < 4)
			return false;
		uint32_t key;
		memcpy(&key, data, 4);
		unsigned bytes = 1u << (key & 3);
		if (size < bytes + 4)
			return false;
		uint64_t value = 0;
		memcpy(&value, data + 4, bytes);
		size -= 4 + bytes;
		data += 4 + bytes;
		unsigned bit;
		switch (key >> 2) {
		case 25: // shader mask
			if (value != 1) return false;
			bit = 1;
			break;
		case 51: // tiler features
			if (value != 0x209) return false;
			bit = 2;
			break;
		case 55: // GPU ID
			if (value != 0x74021000) return false;
			bit = 4;
			break;
		case 60: // coherency
			if (value != 0x1f) return false;
			bit = 8;
			break;
		case 82: // execution engines
			if (value != 3) return false;
			bit = 16;
			break;
		default:
			continue;
		}
		if (seen & bit)
			return false;
		seen |= bit;
	}
	return seen == 31;
}

bool mali7_open(Mali7Manager *jm)
{
	*jm = (Mali7Manager){ .fd = -1 };
	if (sizeof(void *) != 4 || sysconf(_SC_PAGESIZE) != PageBytes)
		return false;
	jm->fd = open("/dev/mali0", O_RDWR | O_NONBLOCK | O_CLOEXEC);
	if (jm->fd < 0)
		return false;
	Version version = {0};
	uint32_t flags = 0;
	if (ioctl(jm->fd, _IOWR(DeviceType, 0, Version), &version) != 0
			|| version.major != 11 || version.minor != 17
			|| ioctl(jm->fd, _IOW(DeviceType, 1, uint32_t), &flags) != 0)
		goto fail;
	jm->tracking = mmap(NULL, PageBytes, PROT_NONE, MAP_SHARED, jm->fd, 3 * PageBytes);
	if (jm->tracking == MAP_FAILED) {
		jm->tracking = NULL;
		goto fail;
	}
	Properties props = {0};
	uint8_t data[16384];
	const int length = ioctl(jm->fd, _IOW(DeviceType, 3, Properties), &props);
	if (length <= 0 || (size_t)length > sizeof data)
		goto fail;
	props.address = (uintptr_t)data;
	props.length = length;
	if (ioctl(jm->fd, _IOW(DeviceType, 3, Properties), &props) == length
			&& compatible(data, length))
		return true;
fail:
	mali7_close(jm);
	return false;
}

static void *mapBuffer(int fd, uint32_t bytes, bool code)
{
	enum { CpuReadWrite = 3, GpuRead = 4, GpuWrite = 8, GpuExecute = 16,
		LocalCoherent = 1 << 11, Cached = 1 << 12, SameVa = 1 << 13 };
	const unsigned flags = CpuReadWrite | GpuRead | LocalCoherent | SameVa
			| (code ? GpuExecute : GpuWrite);
	Allocation a = { .request = { bytes / PageBytes, bytes / PageBytes, 0, flags } };
	if (ioctl(fd, _IOWR(DeviceType, 5, Allocation), &a) != 0
			|| (a.result.flags & (flags | Cached | GpuExecute | GpuWrite)) != flags
			|| !a.result.handle || a.result.handle % PageBytes || a.result.handle >= INT64_MAX)
		return NULL;
	void *ptr = mmap64(NULL, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, a.result.handle);
	if (ptr == MAP_FAILED)
		return NULL;
	if (!ptr || (uintptr_t)ptr > UINT32_MAX - bytes) {
		munmap(ptr, bytes);
		return NULL;
	}
	return ptr;
}

bool mali7_allocate(Mali7Manager *jm, uint32_t arenaBytes, const void *program, uint32_t programBytes)
{
	if (jm->fd < 0 || jm->arenaSize || !arenaBytes || arenaBytes % PageBytes
			|| !program || !programBytes || programBytes > UINT32_MAX - (PageBytes - 1))
		return false;
	jm->arenaSize = arenaBytes;
	jm->codeSize = (programBytes + PageBytes - 1) & ~(PageBytes - 1);
	for (unsigned i = 0; i < 2; ++i) {
		jm->slots[i] = mapBuffer(jm->fd, arenaBytes, false);
		if (!jm->slots[i])
			goto fail;
	}
	uint8_t *code = mapBuffer(jm->fd, jm->codeSize, true);
	if (!code)
		goto fail;
	jm->code = code;
	memcpy(code, program, programBytes);
	memset(code + programBytes, 0, jm->codeSize - programBytes);
	atomic_thread_fence(memory_order_seq_cst);
	if (memcmp(code, program, programBytes) == 0)
		return true;
fail:
	mali7_close(jm);
	return false;
}

static uint64_t milliseconds(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (uint64_t)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

static bool retire(Mali7Manager *jm, const Completion *event)
{
	unsigned id = event->id;
	if (id == 0 || id > 10 || !jm->pending[id] || event->token != jm->pending[id]
			|| event->complement != ~event->token)
		return false;
	jm->pending[id] = 0;
	if (event->result != 1) {
		jm->failed = true;
		jm->errorCode = event->result;
	}
	return true;
}

static bool drainSlot(Mali7Manager *jm, unsigned slot)
{
	const unsigned id = 1 + 2 * slot;
	if (!jm->pending[id] && !jm->pending[id + 1] && !jm->pending[5+slot]
			&& !jm->pending[id + 6] && !jm->pending[id + 7])
		return true;
	const uint64_t deadline = milliseconds() + 1000;
	while (jm->pending[id] || jm->pending[id + 1] || jm->pending[5+slot]
			|| jm->pending[id + 6] || jm->pending[id + 7]) {
		struct pollfd p = { .fd = jm->fd, .events = POLLIN };
		uint64_t now = milliseconds();
		if (now >= deadline)
			return false;
		int rc = poll(&p, 1, (int)(deadline - now));
		if (rc == -1 && errno == EINTR)
			continue;
		if (rc != 1 || p.revents != POLLIN)
			return false;
		Completion events[10];
		ssize_t bytes = read(jm->fd, events, sizeof events);
		if (bytes < 0 && (errno == EINTR || errno == EAGAIN))
			continue;
		if (bytes <= 0 || bytes % sizeof(Completion))
			return false;
		++jm->reads;
		for (size_t i = 0; i < (size_t)bytes / sizeof(Completion); ++i)
			if (!retire(jm, events + i))
				return false;
	}
	atomic_thread_fence(memory_order_seq_cst);
	return true;
}

bool mali7_wait(Mali7Manager *jm, unsigned slot)
{
	if (slot > 1 || jm->fd < 0)
		return false;
	if (!drainSlot(jm, slot))
		jm->failed = true;
	return !jm->failed;
}

static bool sendAtoms(Mali7Manager *jm, const Atom *atoms, unsigned count)
{
	Submission s = { (uintptr_t)atoms, count, sizeof *atoms };
	atomic_thread_fence(memory_order_seq_cst);
	if (ioctl(jm->fd, _IOW(DeviceType, 2, Submission), &s) != 0) {
		jm->failed = true;
		return false;
	}
	++jm->submissions;
	for (unsigned i = 0; i < count; ++i)
		jm->pending[atoms[i].id] = atoms[i].token;
	return true;
}

bool mali7_import(Mali7Manager *jm, int fd, uint32_t bytes, Mali7Import *out)
{
	typedef union {
		struct { uint64_t flags, handle; uint32_t type, padding; } in;
		struct { uint64_t flags, address, pages; } out;
	} Import;
	_Static_assert(sizeof(Import) == 24, "UMM ABI");
	enum { Shared = 1 << 18, Local = 1 << 11, SameVa = 1 << 13, Mmap = 1 << 14 };
	Import req = { .in = { 15 | Shared | Local, (uintptr_t)&fd, 2, 0 } };
	if (fd < 0 || !bytes || !out || jm->fd < 0 || ioctl(jm->fd, _IOWR(DeviceType, 22, Import), &req))
		return false;
	out->flags = req.out.flags;
	if (req.out.pages > UINT32_MAX / PageBytes || req.out.pages * PageBytes < bytes
			|| !req.out.address || req.out.address % PageBytes || req.out.address >= INT64_MAX)
		return false;
	out->size = req.out.pages * PageBytes;
	uint64_t address = req.out.address;
	if (out->flags & (SameVa | Mmap)) {
		void *p = mmap64(NULL, out->size, PROT_READ | PROT_WRITE, MAP_SHARED, jm->fd, address);
		if (p == MAP_FAILED)
			return false;
		out->ptr = p;
		address = (uintptr_t)p;
	}
	if (address > UINT32_MAX - out->size)
		return false;
	out->address = address;
	return true;
}

int mali7_stream(Mali7Manager *jm)
{
	typedef struct { char name[32]; } Stream;
	Stream stream = {"Flycast"};
	return ioctl(jm->fd, _IOW(DeviceType, 24, Stream), &stream);
}

typedef struct { int fd, stream; } Fence;

static bool submit(Mali7Manager *jm, unsigned slot, uint32_t tilerOffset,
		uint32_t fragmentOffset, bool compressed, bool separate, uint32_t target, Fence *fence, uint32_t post)
{
	if (slot > 1 || jm->failed || jm->fd < 0 || !jm->code || !jm->slots[slot]
			|| (tilerOffset | fragmentOffset) % 64 || tilerOffset > jm->arenaSize - 384
			|| fragmentOffset > jm->arenaSize - 64 || jm->sequence > UINT64_MAX - 5)
		return false;
	unsigned first = 1 + slot * 2;
	if (jm->pending[first] || jm->pending[first + 1] || jm->pending[5 + slot]
			|| jm->pending[first + 6] || jm->pending[first + 7])
		return false;

	// Keep atom IDs until their completions are read. Chain
	// successive tilers to one another and successive fragment passes to
	// one another. Only a frame's own fragment depends on its tiler data.
	Atom atoms[5] = {0};
	for (unsigned stage = 0; stage < 2; ++stage) {
		Atom *a = atoms + stage;
		a->job = (uintptr_t)jm->slots[slot] + (stage ? fragmentOffset : tilerOffset);
		a->id = first + stage;
		a->token = ++jm->sequence;
		a->complement = ~a->token;
		a->requirements = stage ? (1u | (compressed ? 1u << 13 : 0)) : 0x16;
		uint8_t previous = 1 + (1 - slot) * 2 + stage;
		if (jm->pending[previous + 6])
			previous += 6;
		if (jm->pending[previous])
			a->dependencies[stage] = (Dependency){ previous, 2 };
	}
	unsigned last = 1;
	if (post) {
		if (separate || (post & 4095) || post > jm->arenaSize - 16384
				|| tilerOffset > 16384 - 384 || fragmentOffset > 16384 - 64)
			return false;
		// The screen quad can be binned independently. Its fragment pass
		// samples the game color attachment only after both inputs finish.
		for (unsigned i = 0; i < 2; ++i) {
			Atom *a = atoms + 2 + i;
			a->job = atoms[i].job + post;
			a->id = first + 6 + i;
			a->token = ++jm->sequence;
			a->complement = ~a->token;
			a->requirements = i ? 1u : 0x16;
		}
		atoms[2].dependencies[0] = (Dependency){atoms[0].id, 1};
		atoms[3].dependencies[0] = (Dependency){atoms[2].id, 1};
		atoms[3].dependencies[1] = (Dependency){atoms[1].id, 1};
		last = 3;
	}
	uint64_t resource = (uint64_t)target | 1u; // exclusive writer
	if (target) {
		atoms[last].requirements |= 1u << 8;
		atoms[last].resources = (uintptr_t)&resource;
		atoms[last].resourceCount = 1;
	}
	if (separate)
		return sendAtoms(jm, atoms, 1) && mali7_wait(jm, slot) && sendAtoms(jm, atoms + 1, 1);
	atoms[1].dependencies[0] = (Dependency){ atoms[0].id, 1 };
	if (fence) {
		Atom *trigger = atoms + last + 1;
		trigger->id = 5 + slot;
		trigger->token = ++jm->sequence;
		trigger->complement = ~trigger->token;
		trigger->job = (uintptr_t)fence;
		trigger->requirements = 0x202;
		trigger->dependencies[0] = (Dependency){atoms[last].id, 1};
	}
	return sendAtoms(jm, atoms, last + 1 + (fence != NULL));
}

bool mali7_submit(Mali7Manager *jm, unsigned slot, uint32_t tilerOffset,
		uint32_t fragmentOffset, bool compressed, bool separate)
{
	return submit(jm, slot, tilerOffset, fragmentOffset, compressed, separate, 0, NULL, 0);
}

bool mali7_present(Mali7Manager *jm, unsigned slot, uint32_t tilerOffset,
		uint32_t fragmentOffset, uint32_t address)
{
	return address && address % PageBytes == 0
			&& submit(jm, slot, tilerOffset, fragmentOffset, false, false, address, NULL, 0);
}

bool mali7_filtered(Mali7Manager *jm, unsigned slot, uint32_t tilerOffset,
		uint32_t fragmentOffset, uint32_t post, uint32_t address, int stream, int *fd)
{
	Fence fence = {-1, stream};
	if (!address || address % PageBytes || !post || !submit(jm, slot, tilerOffset,
			fragmentOffset, false, false, address, stream >= 0 ? &fence : NULL, post))
		return false;
	*fd = fence.fd;
	return stream >= 0 ? fence.fd >= 0 : mali7_wait(jm, slot);
}

int mali7_fenced(Mali7Manager *jm, unsigned slot, uint32_t tilerOffset,
		uint32_t fragmentOffset, uint32_t address, int stream)
{
	Fence fence = {-1, stream};
	if (!address || address % PageBytes || stream < 0
			|| !submit(jm, slot, tilerOffset, fragmentOffset, false, false, address, &fence, 0))
		return -1;
	return fence.fd;
}

bool mali7_close(Mali7Manager *jm)
{
	if (jm->fd < 0)
		return true;
	// Never recycle pages if retirement cannot be confirmed.
	if (!drainSlot(jm, 0) || !drainSlot(jm, 1)) {
		jm->failed = true;
		return false;
	}
	for (unsigned i = 0; i < 2; ++i)
		if (jm->slots[i])
			munmap(jm->slots[i], jm->arenaSize);
	if (jm->code)
		munmap((void *)jm->code, jm->codeSize);
	if (jm->tracking)
		munmap(jm->tracking, PageBytes);
	close(jm->fd);
	*jm = (Mali7Manager){ .fd = -1 };
	return true;
}
