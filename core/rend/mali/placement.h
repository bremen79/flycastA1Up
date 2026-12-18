// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <sched.h>
#include <unistd.h>

namespace mali
{
// This cabinet has four interchangeable Cortex-A53 cores. Leave one
// available to the SH4 and share the other three between the workers.
// Only change our own threads and respect Android's allowed CPU set.
class Placement
{
	cpu_set_t original{};
	bool changed = false;

public:
	Placement() = default;
	Placement(const Placement&) = delete;
	Placement& operator=(const Placement&) = delete;

	void apply(bool guest)
	{
		if (changed || sysconf(_SC_NPROCESSORS_ONLN) != 4 || sched_getaffinity(0, sizeof original, &original))
			return;
		// A worker can inherit the guest's narrower mask on creation.
		cpu_set_t allowed;
		if (sched_getaffinity(getpid(), sizeof allowed, &allowed))
			return;
		cpu_set_t mask;
		CPU_ZERO(&mask);
		for (int i = 0; i < 4; ++i)
			if ((i == 3) == guest && CPU_ISSET(i, &allowed))
				CPU_SET(i, &mask);
		if (CPU_COUNT(&mask))
			changed = sched_setaffinity(0, sizeof mask, &mask) == 0;
	}

	~Placement()
	{
		if (changed)
			sched_setaffinity(0, sizeof original, &original);
	}
};
}
