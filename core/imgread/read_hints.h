// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include "types.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <new>
#include <memory>
#ifdef FLYCAST_MALI_G52
#include <sys/stat.h>
#endif
// Only block numbers are retained between launches. Hinted data is always
// decoded from the current read-only image before the guest receives it.
template<u32 maxEntries, u32 maxBytes>
class ReadHints
{
	static constexpr u32 Speculative = ~0u;
	struct Entry { u32 index, slot; };
	Entry entries[maxEntries]{};
	u32 count = 0;
	u32 limit = 0;
	u32 stride = 0;
	u32 total = 0;
	u32 seen[maxEntries]{};
	u32 used = 0;
	std::unique_ptr<u8[]> payload;
	std::string path;

public:
	void save()
	{
		if (used == 0 || path.empty())
			return;
		// A short session must not forget later disc reads. Prefer the
		// current working set, then retain successful hints up to the cap.
		// Keep the live list separate so subsequent reads can displace them.
		u32 merged[maxEntries];
		std::copy_n(seen, used, merged);
		std::sort(merged, merged + used);
		u32 n = used;
		for (u32 i = 0; i < count && n < limit; ++i)
			if (entries[i].slot != Speculative && !std::binary_search(merged, merged + used, entries[i].index))
				merged[n++] = entries[i].index;
		const std::string tmp = path + ".tmp";
		if (auto f = std::fopen(tmp.c_str(), "wb"))
		{
			const u32 header[] = { 1, total, stride, n };
			bool ok = std::fwrite(header, sizeof(header), 1, f) == 1
				&& std::fwrite(merged, sizeof(u32), n, f) == n;
			if (std::fclose(f) != 0 || !ok || std::rename(tmp.c_str(), path.c_str()) != 0)
				std::remove(tmp.c_str());
		}
	}

	template<class Reader>
	void begin(std::string file, u32 blockSize, u32 blocks, Reader read)
	{
		prepare(std::move(file), blockSize, blocks, 0, read);
	}

	// Cartridge data resides in the DIMM. Recording the work list must
	// never make a queued segment appear ready before the worker publishes it.
	template<class Queue>
	void schedule(std::string file, u32 blockSize, u32 blocks, u32 bootBlocks, Queue queue)
	{
		prepare(std::move(file), blockSize, blocks, bootBlocks,
				[&](u32 index, u8 *) { return queue(index); });
	}

private:
	template<class Reader>
	void prepare(std::string file, u32 blockSize, u32 blocks, u32 bootBlocks, Reader read)
	{
		if (!path.empty() || file.empty() || !blockSize || !blocks || blockSize > maxBytes)
			return;
		path = std::move(file);
		total = blocks;
		stride = blockSize;
		limit = std::min(maxEntries, maxBytes / blockSize);
		u32 ids[maxEntries]{};
		u32 n = 0;
		if (auto f = std::fopen(path.c_str(), "rb"))
		{
			u32 header[4]{};
			bool ok = std::fread(header, sizeof(header), 1, f) == 1
				&& header[0] == 1 && header[1] == blocks && header[2] == blockSize
				&& header[3] > 0 && header[3] <= limit
				&& std::fread(ids, sizeof(u32), header[3], f) == header[3]
				&& std::fgetc(f) == EOF && !std::ferror(f);
			if (ok)
			{
				std::sort(ids, ids + header[3]);
				if (ids[header[3] - 1] < blocks
						&& std::adjacent_find(ids, ids + header[3]) == ids + header[3])
					n = header[3];
			}
#ifdef FLYCAST_MALI_G52
			// Refresh recency once on load, never on individual disc reads.
			if (n)
				futimens(fileno(f), nullptr);
#endif
			std::fclose(f);
		}
		// Prioritize learned reads, then spend spare capacity on boot data.
		// The list stays unique and sorted for sequential I/O and load().
		if (n < std::min(bootBlocks, limit))
		{
			// The result is a contiguous prefix plus the learned IDs above it.
			// Move those high IDs to the end before filling the prefix in place.
			const u32 target = std::min(blocks, std::min(bootBlocks, limit));
			u32 prefix = target;
			while (n && ids[n - 1] >= prefix)
				ids[--prefix] = ids[--n];
			for (u32 i = 0; i < prefix; ++i)
				ids[i] = i;
			n = target;
		}
		if (!n)
			return;
		if (!bootBlocks)
		{
			payload.reset(new (std::nothrow) u8[n * stride]);
			if (!payload)
				return;
		}
		// Include nearby alternatives between learned runs in the DIMM.
		// Bound extra work to one boot window. Unused guesses must never
		// displace actual reads on disk or expand the next launch's budget.
		u32 spare = bootBlocks && n >= bootBlocks ? std::min(bootBlocks, limit - n) : 0;
		for (u32 i = 0; i < n; ++i)
		{
			if (spare && i && ids[i] - ids[i - 1] - 1 <= std::min(spare, bootBlocks / 2))
			{
				for (u32 j = ids[i - 1] + 1; j < ids[i]; ++j)
				{
					--spare;
					if (read(j, nullptr))
						entries[count++] = {j, Speculative};
				}
			}
			u8 *out = payload ? payload.get() + i * stride : nullptr;
			if (read(ids[i], out))
				entries[count++] = {ids[i], i};
		}
	}

public:
	bool load(u32 index, u8 *out) const
	{
		if (!payload || !count)
			return false;
		const auto e = std::lower_bound(entries, entries + count, index,
				[](const Entry& entry, u32 n) { return entry.index < n; });
		if (e == entries + count || e->index != index)
			return false;
		std::memcpy(out, payload.get() + e->slot * stride, stride);
		return true;
	}

	u32 size() const { return count; }

	// Only for callers that already maintain a loaded-block bitmap.
	void recordFirstRead(u32 index)
	{
		if (used < limit && index < total)
			seen[used++] = index;
	}

	void record(u32 index)
	{
		if (used < limit && index < total && std::find(seen, seen + used, index) == seen + used)
			seen[used++] = index;
	}
};
