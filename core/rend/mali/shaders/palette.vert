#version 450
// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
// SPDX-License-Identifier: GPL-2.0-or-later
// Each vertex carries a palette slot in place of the unused normal.
// Primitive restart preserves the original sorted order of the strips.
layout(location=0) in vec4 position;
layout(location=1) in vec4 base;
layout(location=2) in vec4 offset;
layout(location=0) out vec4 tint;
layout(location=1) out vec3 specular;
layout(location=2) out vec3 uvq;

layout(std140, binding=1) uniform Screen {
	mat4 ndc;
};
layout(std140, binding=2) uniform Model {
	mat4 mv;
	mat4 normalMatrix;
	mat4 proj;
};
layout(std140, binding=4) uniform Transforms {
	mat4 transforms[64];
};

void main()
{
	mat4 transform = transforms[int(position.w)];
	vec3 eye = fma(transform[0].xyz, vec3(position.x), transform[1].xyz * position.y);
	eye = fma(transform[2].xyz, vec3(position.z), eye) + transform[3].xyz;
	vec2 pixel = fma(proj[2].xy, vec2(eye.z), vec2(proj[0].x, proj[1].y) * eye.xy);
	float q = 1.0 / -eye.z;
	precise vec2 divided = pixel * q;
	precise vec2 normalized = divided * vec2(ndc[0].x, ndc[1].y);
	precise vec2 xy = normalized - vec2(1.0);
	precise vec2 extent = vec2(320.0, 240.0) * xy;
	gl_Position = vec4(extent, 0.0, 1.0);
	tint = base * q;
	specular = offset.rgb * q;
	uvq = vec3(0.0, 0.0, q);
}
