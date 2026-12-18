#version 450
// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
// SPDX-License-Identifier: GPL-2.0-or-later
// Position, vertex colors and UV for a single Gouraud-shaded volume.
// Supply LIGHT_COUNT, PARALLEL, ROUTE and OMIT at offline compilation.
layout(location=0) in vec3 position;
layout(location=1) in vec4 base;
layout(location=2) in vec4 offset;
layout(location=3) in vec2 uv;
layout(location=4) in vec3 normal;
#if defined(BLENDED)
layout(location=0) out vec4 tint;
vec3 diffuseColor;
#else
layout(location=0) out vec3 diffuseColor;
#endif
layout(location=1) out vec3 specularColor;
#if defined(BLENDED)
layout(location=2) out vec3 uvq;
vec2 uvOut;
#else
vec2 uvOut;
layout(location=2) out vec3 uvq;
#endif

layout(std140, binding=1) uniform Screen {
	mat4 ndc;
};
layout(std140, binding=2) uniform Model {
	mat4 mv;
	mat4 normalMatrix;
	mat4 proj;
	ivec4 flags;
	vec2 gloss;
	ivec2 constantColor;
};
struct Light {
	vec4 color;
	vec4 direction;
	vec4 position;
	ivec4 mode;
	ivec4 channels;
	vec4 attenuation;
	ivec4 params;
};
layout(std140, binding=3) uniform Lighting {
	Light lights[16];
	vec4 ambientBase[2];
	vec4 ambientOffset[2];
};

void illuminate(int i, vec3 eye, vec3 n, vec3 reflection, inout vec3 diffuse, inout vec3 specular)
{
	vec3 color = lights[i].color.rgb;
	vec3 dir;
	if ((PARALLEL & (1 << i)) != 0)
		dir = normalize(lights[i].direction.xyz);
	else
	{
		vec3 delta = lights[i].position.xyz - eye;
		dir = normalize(delta);
		vec4 att = lights[i].attenuation;
		float dist = length(delta);
		if ((LINEAR_MASK & (1 << i)) == 0)
			dist = 1.0 / dist;
		color *= clamp(att.x + att.y * dist, 0.0, 1.0);
		float angle = 1.0 - max(0.0, dot(dir, lights[i].direction.xyz));
		color *= clamp(angle * att.w + att.z, 0.0, 1.0);
	}
	float factor = 2.0 * max(dot(n, dir), 0.0);
	diffuse += color * factor * base.rgb;
	factor = 2.0 * clamp(pow(max(dot(dir, reflection), 0.0), gloss.x), 0.0, 1.0);
	if ((ROUTE & (1 << i)) != 0)
		specular += color * factor * offset.rgb;
	else
		diffuse += color * factor * offset.rgb;
}

#ifndef ALPHA_LIGHT
#define ALPHA_LIGHT -1
#endif

void main()
{
	// Preserve the cabinet's Y, X, Z, translation accumulation order.
	// Even a single rounding step can change the winner of a D24 comparison.
	vec3 eye = fma(mv[0].xyz, vec3(position.x), mv[1].xyz * position.y);
	eye = fma(mv[2].xyz, vec3(position.z), eye) + mv[3].xyz;
#if defined(UNLIT)
	diffuseColor = base.rgb;
#if defined(ENVIRONMENT)
	vec3 n = normalize(mat3(normalMatrix) * normal);
	specularColor = vec3(0.0);
	uvOut = clamp(unpackHalf2x16(packHalf2x16(uv)) + (n.xy * 0.5 + 0.5), 0.0, 1.0);
#else
	specularColor = offset.rgb;
	uvOut = unpackHalf2x16(packHalf2x16(uv));
#endif
#else
	vec3 n = normalize(mat3(normalMatrix) * normal);
	vec3 reflection = reflect(normalize(eye), n);
	vec3 diffuse = vec3(0.0), specular = vec3(0.0);
#define APPLY(I) if (I != ALPHA_LIGHT && LIGHT_COUNT > I && (OMIT & (1 << I)) == 0) illuminate(I, eye, n, reflection, diffuse, specular)
	APPLY(0);
	APPLY(1);
	APPLY(2);
	APPLY(3);
	APPLY(4);
	APPLY(5);
	APPLY(6);
	diffuse += ambientBase[0].rgb * base.rgb;
	specular += ambientOffset[0].rgb;
	specular += max(diffuse - vec3(1.0), vec3(0.0));
	diffuseColor = clamp(diffuse, 0.0, 1.0);
#if defined(ENVIRONMENT)
	specularColor = vec3(0.0);
	uvOut = clamp(unpackHalf2x16(packHalf2x16(uv)) + (n.xy * 0.5 + 0.5), 0.0, 1.0);
#else
	specularColor = clamp(specular, 0.0, 1.0);
	uvOut = unpackHalf2x16(packHalf2x16(uv));
#endif
#endif

#if defined(BLENDED)
	float opacity = base.a;
#if ALPHA_LIGHT >= 0
	// Subtractive special-effect light, routed to diffuse alpha.
	float power = lights[ALPHA_LIGHT].color.r;
#if (PARALLEL & (1 << ALPHA_LIGHT)) == 0
	vec3 delta = lights[ALPHA_LIGHT].position.xyz - eye;
	vec4 att = lights[ALPHA_LIGHT].attenuation;
	float angle = 1.0 - max(0.0, dot(normalize(delta), lights[ALPHA_LIGHT].direction.xyz));
	power *= clamp(att.x + att.y / length(delta), 0.0, 1.0);
	power *= clamp(angle * att.w + att.z, 0.0, 1.0);
#endif
	opacity = clamp(opacity - 2.0 * power, 0.0, 1.0);
#endif
	tint = vec4(diffuseColor, opacity);
#endif
	vec2 pixel = fma(proj[2].xy, vec2(eye.z), vec2(proj[0].x, proj[1].y) * eye.xy);
	#if defined(BLENDED) && !defined(HOMOGENEOUS)
	float q = 1.0 / -eye.z;
	precise vec2 divided = pixel * q;
	precise vec2 normalized = divided * vec2(ndc[0].x, ndc[1].y);
	precise vec2 xy = normalized - vec2(1.0);
	tint *= q;
	specularColor *= q;
	uvq = vec3(uvOut * q, q);
	precise vec2 extent = vec2(320.0, 240.0) * xy;
	gl_Position = vec4(extent, 0.0, 1.0);
#else
	precise vec2 scaled = pixel * vec2(ndc[0].x, ndc[1].y);
	float w = -eye.z;
#if !defined(BLENDED) || defined(HOMOGENEOUS)
	uvq = vec3(uvOut, w);
#endif
	precise vec2 clip = scaled - vec2(w);
	precise vec2 extent = vec2(320.0, 240.0) * clip;
	gl_Position = vec4(extent, w - proj[3].z, w);
#endif
}
