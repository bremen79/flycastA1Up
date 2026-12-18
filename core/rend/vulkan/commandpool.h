// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
/*
	Created on: Oct 8, 2019

	Copyright 2019 flyinghead

	This file is part of Flycast.

    Flycast is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 2 of the License, or
    (at your option) any later version.

    Flycast is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with Flycast.  If not, see <https://www.gnu.org/licenses/>.
*/
#pragma once
#include "vulkan.h"

#include <vector>
#include <memory>

class CommandPool : public FlightManager
{
public:
	void Init(size_t chainSize = 2);
	void Term();
	void BeginFrame(bool extraRttSlot = false);
	void EndFrame();
	void EndFrameAndWait();
	vk::CommandBuffer Allocate(bool submitLast = false);
	vk::CommandBuffer AllocateSecondary();

	int GetIndex() const {
		return index;
	}

	void addToFlight(Deletable *object) override {
		inFlightObjects[index].emplace_back(object);
	}

private:
	// Vulkan requires separate pools for concurrent recording.
	struct Secondary
	{
		vk::UniqueCommandPool pool;
		vk::CommandBuffer buffer;
	};
	struct RecordingSlot
	{
		std::vector<Secondary> lanes;
		size_t used = 0;
	};
	std::vector<RecordingSlot> managed;
	int index = 0;
	std::vector<std::vector<vk::UniqueCommandBuffer>> freeBuffers;
	std::vector<std::vector<vk::UniqueCommandBuffer>> inFlightBuffers;
	std::vector<bool> lastBuffers;
	std::vector<vk::UniqueCommandPool> commandPools;
	std::vector<vk::UniqueFence> fences;
	// Normally two slots. A separate RTT submission can use a third.
	size_t chainSize;
	std::vector<std::vector<std::unique_ptr<Deletable>>> inFlightObjects;
	bool frameStarted = false;
	bool lastWasRtt = false;
	vk::Device device{};
};
