#version 450
// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
// SPDX-License-Identifier: GPL-2.0-or-later
layout(location=0) in vec3 position;
layout(location=0) out float depth;
layout(std140, binding=1) uniform Screen {
	mat4 ndc;
};
layout(std140, binding=2) uniform Model {
	mat4 mv;
	mat4 proj;
};

void main()
{
	vec4 eye = mv * vec4(position, 1.0);
	eye.z = min(eye.z, -0.001);
	vec4 pixel = proj * eye;
	vec4 clip = ndc * vec4(pixel.xy / pixel.w, 1.0 / pixel.w, 1.0);
	gl_Position = vec4(vec2(320.0, 240.0) * clip.xy, 0.0, 1.0);
	depth = clip.z;
}
