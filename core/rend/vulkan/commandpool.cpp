// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
#include "cabinet.h"
/*
	Copyright 2023 flyinghead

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
#include "commandpool.h"
#include "vulkan_context.h"

void CommandPool::Init(size_t chainSize)
{
	// Release command buffers before destroying their parent pools on resize.
	if (commandPools.size() > chainSize)
		Term();
	this->chainSize = chainSize;
	device = VulkanContext::Instance()->GetDevice();
	while (commandPools.size() < chainSize)
	{
		commandPools.push_back(device.createCommandPoolUnique(
				vk::CommandPoolCreateInfo(vk::CommandPoolCreateFlagBits::eTransient, VulkanContext::Instance()->GetGraphicsQueueFamilyIndex())));
		fences.push_back(device.createFenceUnique(vk::FenceCreateInfo(vk::FenceCreateFlagBits::eSignaled)));
	}
	managed.resize(chainSize);
	freeBuffers.resize(chainSize);
	inFlightBuffers.resize(chainSize);
	inFlightObjects.resize(chainSize);
}

void CommandPool::Term()
{
	if (!fences.empty())
	{
		std::vector<vk::Fence> allFences = vk::uniqueToRaw(fences);
		vk::Result res = device.waitForFences(allFences, true, UINT64_MAX);
		if (res != vk::Result::eSuccess)
			WARN_LOG(RENDERER, "CommandPool::Term: waitForFences failed %d", (int)res);
	}
	inFlightObjects.clear();
	freeBuffers.clear();
	inFlightBuffers.clear();
	fences.clear();
	commandPools.clear();
	managed.clear();
	index = 0;
	frameStarted = false;
	lastWasRtt = false;
}

void CommandPool::BeginFrame(bool extraRttSlot)
{
	if (frameStarted)
		return;
	if (extraRttSlot && chainSize == 2)
		Init(3);
	frameStarted = true;
	index = (index + 1) % chainSize;
	{
		CAB_TIME(fenceUs);
		// Always wait for the slot being recycled. The screen drawer has
		// two images, so also retire the submission two slots back if
		// neither this submission nor the previous one is an RTT.
		vk::Fence pending[2] = { *fences[index] };
		u32 count = 1;
		if (chainSize == 3 && VulkanContext::Instance()->GetSwapChainSize() < 3 && !extraRttSlot && !lastWasRtt)
			pending[count++] = *fences[(index + 1) % chainSize];
		lastWasRtt = extraRttSlot;
		vk::Result res = device.waitForFences(count, pending, VK_TRUE, UINT64_MAX);
		if (res != vk::Result::eSuccess)
			WARN_LOG(RENDERER, "CommandPool::BeginFrame: waitForFences failed %d", (int)res);
	}
	std::vector<vk::UniqueCommandBuffer>& inFlightBuf = inFlightBuffers[index];
	std::vector<vk::UniqueCommandBuffer>& freeBuf = freeBuffers[index];
	std::move(inFlightBuf.begin(), inFlightBuf.end(), std::back_inserter(freeBuf));
	inFlightBuf.clear();
	auto& slot = managed[index];
	device.resetCommandPool(*commandPools[index], slot.lanes.empty()
			? vk::CommandPoolResetFlagBits::eReleaseResources : vk::CommandPoolResetFlags{});
	// The fence retired every primary that referred to these secondaries.
	for (size_t i = 0; i < slot.used; ++i)
		device.resetCommandPool(*slot.lanes[i].pool, {});
	slot.used = 0;
	inFlightObjects[index].clear();
	lastBuffers.clear();
}

void CommandPool::EndFrame()
{
	if (!frameStarted)
		return;
	frameStarted = false;
	std::vector<vk::CommandBuffer> commandBuffers = vk::uniqueToRaw(inFlightBuffers[index]);
	if (!commandBuffers.empty())
	{
		// sort buffers: !last, last
		size_t len = commandBuffers.size() - 1;
		while (len != 0)
		{
			for (size_t i = 0; i < len; i++)
				if (lastBuffers[i] && !lastBuffers[i + 1]) {
					std::vector<bool>::swap(lastBuffers[i], lastBuffers[i + 1]);
					std::swap(commandBuffers[i], commandBuffers[i + 1]);
				}
			len--;
		}
	}
	device.resetFences(fences[index].get());
	VulkanContext::Instance()->SubmitCommandBuffers(commandBuffers, *fences[index]);
}

vk::CommandBuffer CommandPool::Allocate(bool submitLast)
{
	if (freeBuffers[index].empty())
	{
		inFlightBuffers[index].emplace_back(std::move(
				device.allocateCommandBuffersUnique(vk::CommandBufferAllocateInfo(*commandPools[index], vk::CommandBufferLevel::ePrimary, 1))
				.front()));
	}
	else
	{
		inFlightBuffers[index].emplace_back(std::move(freeBuffers[index].back()));
		freeBuffers[index].pop_back();
	}
	lastBuffers.push_back(submitLast);
	return *inFlightBuffers[index].back();
}

vk::CommandBuffer CommandPool::AllocateSecondary()
{
	auto& slot = managed[index];
	if (slot.used == slot.lanes.size())
	{
		auto pool = device.createCommandPoolUnique(vk::CommandPoolCreateInfo({},
				VulkanContext::Instance()->GetGraphicsQueueFamilyIndex()));
		auto buffer = device.allocateCommandBuffers(vk::CommandBufferAllocateInfo(
				*pool, vk::CommandBufferLevel::eSecondary, 1)).front();
		slot.lanes.push_back({std::move(pool), buffer});
	}
	return slot.lanes[slot.used++].buffer;
}

void CommandPool::EndFrameAndWait()
{
	EndFrame();
	vk::Result res = device.waitForFences(fences[index].get(), true, UINT64_MAX);
	if (res != vk::Result::eSuccess)
		WARN_LOG(RENDERER, "CommandPool::waitForCommandCompletion: waitForFences failed %d", (int)res);
	inFlightObjects[index].clear();
}
