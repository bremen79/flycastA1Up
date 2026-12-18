#version 450
// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
// SPDX-License-Identifier: GPL-2.0-or-later
// Screen-space PowerVR strips. Project colour and UV by reciprocal W.
layout(location=0) in vec3 position;
layout(location=1) in vec4 base;
layout(location=2) in vec4 offset;
layout(location=3) in vec2 uv;
layout(location=0) out vec4 tint;
layout(location=1) out vec3 specular;
layout(location=2) out vec3 uvq;
layout(std140, binding=1) uniform Screen {
	mat4 ndc;
};
void main()
{
	vec4 p = ndc * vec4(position, 1.0);
	gl_Position = vec4(vec2(320.0, 240.0) * p.xy, 0.0, 1.0);
	tint = base * p.z;
	specular = offset.rgb * p.z;
	uvq = vec3(unpackHalf2x16(packHalf2x16(uv)) * p.z, p.z);
}
