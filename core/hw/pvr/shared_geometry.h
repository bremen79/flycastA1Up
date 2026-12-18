// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include "cfg/option.h"
#ifdef FLYCAST_MALI_G52
#include "rend/mali/pixel_option.h"
#endif


// The ordered path shares scheduling between both strip shading modes.
// Preserve the original inline path for framebuffer copies and online play.
namespace shared_geometry
{
inline bool nativeMali()
{
#ifdef FLYCAST_MALI_G52
	return true;
#else
	return false;
#endif
}

inline bool supportsStrips()
{
	return config::RendererType == RenderType::Vulkan || nativeMali();
}

// Resolve at use time so a game change never rewrites manual settings.
inline bool perStrip()
{
#ifdef FLYCAST_MALI_G52
	if (config::AutomaticSorting && settings.platform.isNaomi())
		return settings.platform.isNaomi2();
#endif
	return config::PerStripSorting;
}

inline bool fastGeometry()
{
#ifdef FLYCAST_MALI_G52
	if (config::AutomaticSorting && settings.platform.isNaomi())
		return settings.platform.isNaomi2();
#endif
	return config::FastGeometry;
}

inline bool ordered()
{
	return config::ThreadedRendering && supportsStrips()
			&& perStrip() && config::RenderToTextureBuffer && config::RenderResolution == 480
			&& !config::EmulateFramebuffer && !settings.network.online && !config::GGPOEnable;
}
}
