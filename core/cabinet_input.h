// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#ifdef __ANDROID__
#include <initializer_list>
#include "cabinet.h"

namespace cabinet {
// P1 face buttons only. Do not queue movement, menu, coin or start inputs.
inline Counter taps[11]{}, rawDown{}, mappedDown{}, polls{}, edges{}, recovered{};
inline void press(unsigned key) {
	if (key & 0x707u) {
		mappedDown++;
		taps[__builtin_ctz(key)].store(unsigned(micros()), std::memory_order_release);
	}
}

inline void poll(unsigned& buttons, const unsigned *mapping) {
	const unsigned now = unsigned(micros());
	static unsigned last, previous;
	if (!last) last = now;
	++polls;
	for (int i : {0, 1, 2, 8, 9, 10}) {
		unsigned down = taps[i].exchange(0, std::memory_order_acquire);
		// Preserve a tap released between consecutive input reads. Expire
		// old presses so menu transitions cannot replay them later.
		if (down && now - down < 80000 && !(buttons & mapping[i]) && !(previous & mapping[i])) {
			buttons |= mapping[i];
			++recovered;
		}
		if ((buttons & ~previous) & mapping[i]) ++edges;
	}
	previous = buttons;
	if (now - last >= 1000000) {
		__android_log_print(ANDROID_LOG_INFO, "FCInput",
			"raw=%u mapped=%u polls=%u edges=%u recovered=%u",
			rawDown.exchange(0), mappedDown.exchange(0), polls.exchange(0),
			edges.exchange(0), recovered.exchange(0));
		last = now;
	}
}
}
#endif
