// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include "types.h"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <vector>
#ifdef FLYCAST_MALI_G52
#include <sys/mman.h>
#endif

// A 32-bit host may have plenty of free address space but no single
// contiguous range for a whole DIMM after switching games.
class DimmMemory
{
#ifdef FLYCAST_MALI_G52
	static constexpr u32 Bank = 8_MB;
	std::vector<u8 *> banks;
#else
	u8 *data = nullptr;
#endif
	u32 bytes = 0;

public:
	DimmMemory() = default;
	DimmMemory(const DimmMemory&) = delete;
	DimmMemory& operator=(const DimmMemory&) = delete;
	~DimmMemory() { reset(); }

	void reset()
	{
#ifdef FLYCAST_MALI_G52
		for (u8 *bank : banks)
			munmap(bank, std::min(bytes, Bank));
		banks.clear();
#else
		std::free(data);
		data = nullptr;
#endif
		bytes = 0;
	}

	// Sizes are powers of two. Banks are zero-filled and remain at stable
	// addresses until the staging worker has joined.
	bool allocate(u32 size)
	{
		reset();
		if (!size || (size & (size - 1)))
			return false;
#ifdef FLYCAST_MALI_G52
		const u32 count = std::max(1u, size / Bank);
		banks.reserve(count);
		bytes = size;
		for (u32 i = 0; i < count; ++i)
		{
			void *p = mmap(nullptr, std::min(size, Bank), PROT_READ | PROT_WRITE,
					MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
			if (p == MAP_FAILED)
			{
				reset();
				return false;
			}
			banks.push_back(static_cast<u8 *>(p));
		}
#else
		data = static_cast<u8 *>(std::calloc(1, size));
		if (!data)
			return false;
		bytes = size;
#endif
		return true;
	}

	explicit operator bool() const { return bytes != 0; }

	u8 *ptr(u32 offset) const
	{
#ifdef FLYCAST_MALI_G52
		return banks[offset / Bank] + offset % Bank;
#else
		return data + offset;
#endif
	}

	u32 contiguous(u32 offset) const
	{
#ifdef FLYCAST_MALI_G52
		return std::min(bytes - offset, Bank - offset % Bank);
#else
		return bytes - offset;
#endif
	}

	// Split host copies only. Guest addressing wraps at the DIMM size.
	template<class F>
	void visit(u32 offset, u32 size, F fn) const
	{
		while (size)
		{
			offset &= bytes - 1;
			u32 n = std::min(size, contiguous(offset));
			fn(ptr(offset), n);
			offset += n;
			size -= n;
		}
	}

	void read(u32 offset, void *dst, u32 size) const
	{
		auto out = static_cast<u8 *>(dst);
		visit(offset, size, [&](u8 *p, u32 n) {
			std::memcpy(out, p, n);
			out += n;
		});
	}
};
