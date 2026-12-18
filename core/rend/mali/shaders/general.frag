#version 450
// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
// SPDX-License-Identifier: GPL-2.0-or-later
#extension GL_GOOGLE_include_directive : require
#ifdef FLAT
#define COLOR flat
#else
#define COLOR
#endif
layout(location=0) COLOR in vec4 tint;
layout(location=1) COLOR in vec4 specular;
layout(location=2) in vec3 uvq;
layout(binding=0) uniform sampler2D tex;
layout(std140, binding=0) uniform Draw {
	ivec4 drawState; // options, combine, fog, clip mode
	vec4 clipRect;
	vec4 fogVertex;
	vec4 clampLow;
	vec4 clampHigh;
	vec4 dither;
	vec4 factors; // alpha reference (0..255), trilinear weight
#if defined(PIXEL_PARTITION) || defined(MODIFIER_RECEIVER)
	ivec4 partitionPlane;
#endif
};
#include "fog.glsl"
#ifdef MODIFIER_RECEIVER
#include "modifiers.glsl"
#endif
#ifdef PIXEL_MASK
// Screen-space materials have no ELAN lights. Use that slot for an
// immutable one-bit-per-sample mask, at most 640*480/8 bytes.
layout(std140, binding=3) uniform PixelMask { uvec4 mask[2400]; };
#endif
layout(location=0) out vec4 color;

void main()
{
#ifdef MATERIAL_FLAGS
	const ivec4 state = ivec4(MATERIAL_FLAGS, MATERIAL_COMBINE, MATERIAL_FOG, 0);
#else
	#define state drawState
#endif
	bool homogeneous = (state.x & 1) != 0;
	vec2 coord = homogeneous ? uvq.xy : uvq.xy / uvq.z;
	vec4 t = texture(tex, coord);
	#if defined(PIXEL_PARTITION) || defined(MODIFIER_RECEIVER)
	// One triangle is drawn on both sides of a crossing. Use exactly
	// complementary integer predicates after sampling for derivatives.
	ivec2 pixel = ivec2(gl_FragCoord.xy);
	#ifdef PIXEL_MASK
	uint bit = uint(pixel.y - partitionPlane.y) * uint(partitionPlane.z)
			+ uint(pixel.x - partitionPlane.x);
	if ((mask[bit >> 7][(bit >> 5) & 3u] & (1u << (bit & 31u))) == 0u)
		discard;
#else
	int side = partitionPlane.x * pixel.x + partitionPlane.y * pixel.y + partitionPlane.z;
#ifdef MODIFIER_RECEIVER
	if (partitionPlane.w != 0)
#endif
	if ((side <= 0) != (partitionPlane.w > 0))
		discard;
#endif
#endif
	vec4 c = tint, o = specular;
#ifndef FLAT
	if (!homogeneous) {
		c /= uvq.z;
		o /= uvq.z;
	}
#endif
	if (state.w != 0) {
		bool inside = all(greaterThanEqual(gl_FragCoord.xy, clipRect.xy))
			&& all(lessThan(gl_FragCoord.xy, clipRect.zw));
		if (inside == (state.w == 3))
			discard;
	}
	float q = homogeneous ? 1.0 / uvq.z : uvq.z;
	if ((state.x & 2) == 0)
		c.a = 1.0;
	if (state.z == 3)
		c = vec4(colorDensity.rgb, fogWeight(q));
	if ((state.x & 4) != 0) {
		if ((state.x & 8) != 0) {
			float s = 1.5707963 * (225.0 * t.a + 15.0 * t.r) / 255.0;
			float r = 6.2831852 * (225.0 * t.g + 15.0 * t.b) / 255.0;
			t = vec4(1.0, 1.0, 1.0, clamp(o.a + o.r * sin(s)
				+ o.g * cos(s) * cos(r - 6.2831852 * o.b), 0.0, 1.0));
		} else if ((state.x & 16) != 0)
			t.a = 1.0;
		if (state.y == 0)
			c = t;
		else if (state.y == 1)
			c = vec4(c.rgb * t.rgb, t.a);
		else if (state.y == 2)
			c.rgb = mix(c.rgb, t.rgb, t.a);
		else
			c *= t;
		if ((state.x & 40) == 32)
			c.rgb += o.rgb;
	}
	if ((state.x & 64) != 0)
		c = clamp(c, clampLow, clampHigh);
	if (state.z == 0)
		c.rgb = applyFog(c.rgb, q);
	else if (state.z == 1 && (state.x & 40) == 32)
		c.rgb = mix(c.rgb, fogVertex.rgb, o.a);
	c *= factors.y;
	if ((state.x & 128) != 0) {
		if (round(c.a * 255.0) < factors.x)
			discard;
		c.a = 1.0;
	}
	if ((state.x & 256) != 0) {
		const vec4 rows[] = vec4[](vec4(5,13,7,15),vec4(9,1,11,3),vec4(6,14,4,12),vec4(10,2,8,0));
		ivec2 p = ivec2(gl_FragCoord.xy) & 3;
		float r = rows[p.y][p.x];
		c = clamp(floor(c * 255.0 + vec4(r,r,r,1.0) / dither) / 255.0, 0.0, 1.0);
	}
#ifdef MODIFIER_RECEIVER
	bool modified = inVolume(q);
	if ((state.x & 512) != 0) {
		if (modified != ((state.x & 1024) != 0))
			discard;
	} else if (modified)
		c.rgb *= factors.w;
#endif
	color = c;
	gl_FragDepth = log2(1.0 + max(100000.0 * q, -0.999999)) / 34.0;
}
