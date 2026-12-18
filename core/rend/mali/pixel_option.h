// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include "cfg/option.h"

namespace config
{
inline Option<bool> AutomaticSorting("rend.AutomaticSorting", false);
inline Option<bool> ReferencePixelOrder("rend.ReferencePixelOrder", false);
inline Option<bool> AdaptivePixelOrder("rend.AdaptivePixelOrder", false);
}
