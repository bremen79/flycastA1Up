#version 450
// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
// SPDX-License-Identifier: GPL-2.0-or-later
layout(location=0) in float depth;
layout(location=0) out vec4 color;

void main()
{
#ifdef HOMOGENEOUS
	float w = 100000.0 / depth;
#else
	float w = 100000.0 * depth;
#endif
	gl_FragDepth = log2(1.0 + max(w, -0.999999)) / 34.0;
	// The final quad supplies the shadow opacity as a constant varying.
	color = vec4(0.0, 0.0, 0.0, depth);
}
