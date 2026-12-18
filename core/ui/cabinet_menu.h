// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <android/keycodes.h>
#include <bitset>
#include <mutex>

// The built-in stick reports Android buttons even when mapped to guest axes.
// Only the Android input thread routes events. ImGui consumes a snapshot.
namespace cabinet {
class MenuInput {
public:
	using Keys = std::bitset<256>;
	enum class Route { Game, Menu, Capture, Toggle };

	void connect(int id) {
		std::lock_guard<std::mutex> lock(mutex);
		device = id;
		owned.reset();
		held.reset();
		taps.reset();
	}
	void disconnect(int id) {
		std::lock_guard<std::mutex> lock(mutex);
		if (device == id)
			device = -1;
	}
	void setOpen(bool open) {
		std::lock_guard<std::mutex> lock(mutex);
		if (open != visible) {
			visible = open;
			held.reset();
			taps.reset();
			// Retain ownership until key-up, even if A just resumed play.
		}
	}
	Route route(int id, unsigned key, bool down, bool capturing) {
		std::lock_guard<std::mutex> lock(mutex);
		if (id != device || device < 0 || key >= owned.size())
			return Route::Game;
		if (!down) {
			if (!owned[key])
				return Route::Game; // Release gameplay input held across pause.
			owned.reset(key);
			held.reset(key);
			return capturing ? Route::Capture : Route::Menu;
		}
		if (owned[key])
			return Route::Menu;
		if (!visible)
			return Route::Game;
		owned.set(key);
		if (capturing)
			return Route::Capture;
		if (key == AKEYCODE_BUTTON_R2)
			return Route::Toggle;
		held.set(key);
		taps.set(key);
		return Route::Menu;
	}
	bool snapshot(Keys& keys) {
		std::lock_guard<std::mutex> lock(mutex);
		if (device < 0)
			return false;
		keys = held | taps;
		taps.reset();
		return true;
	}
private:
	std::mutex mutex;
	int device = -1;
	bool visible = true;
	Keys owned, held, taps;
};
inline MenuInput menuInput;
inline MenuInput::Keys menuKeys; // UI thread only
}
