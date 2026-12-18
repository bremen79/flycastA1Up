// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
// SPDX-License-Identifier: GPL-2.0-or-later
// The PVR stores the two endpoints of each segment in reverse order
// relative to the linear lookup used by the GL and Vulkan fog textures.
layout(std140, binding=1) uniform TableFog {
	vec4 colorDensity;
	vec4 segments[128];
};

float fogWeight(float reciprocalW)
{
	float z = clamp(colorDensity.w * reciprocalW, 1.0, 255.9999);
	float exponent = floor(log2(z));
	float m = z * exp2(4.0 - exponent) - 16.0;
	int index = clamp(int(exponent * 16.0 + floor(m)), 0, 127);
	vec2 pair = segments[index].xy;
	return mix(pair.x, pair.y, fract(m));
}

vec3 applyFog(vec3 rgb, float reciprocalW)
{
	return mix(rgb, colorDensity.rgb, fogWeight(reciprocalW));
}
