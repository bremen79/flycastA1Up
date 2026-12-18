#version 450
// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
// SPDX-License-Identifier: GPL-2.0-or-later
layout(location=0) in vec3 position;
layout(location=0) out float depth;
layout(std140, binding=1) uniform Screen {
	mat4 ndc;
};

void main()
{
	vec4 p = ndc * vec4(position, 1.0);
#ifdef HOMOGENEOUS
	p /= p.z;
	p.z = p.w;
	depth = p.w;
#else
	depth = p.z;
	p.zw = vec2(0.0, 1.0);
#endif
	gl_Position = vec4(vec2(320.0, 240.0) * p.xy, p.zw);
}
