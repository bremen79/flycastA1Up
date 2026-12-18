#version 450
// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
// SPDX-License-Identifier: GPL-2.0-or-later
// Complete single-volume TA and ELAN vertex path. The material UBO
// occupies the same 224 bytes used by the specialized light kernels.
layout(location=0) in vec3 position;
layout(location=1) in vec4 base;
layout(location=2) in vec4 offset;
layout(location=3) in vec2 uv;
layout(location=0) out vec4 tint;
layout(location=1) out vec4 specular;
layout(location=2) out vec3 uvq;
layout(std140, binding=1) uniform Screen {
	mat4 ndc;
};
layout(std140, binding=2) uniform Model {
	mat4 mv;
	mat4 normalMatrix;
	mat4 proj;
	ivec4 flags; // textured, bump, environment, homogeneous depth
	vec2 gloss;
	ivec2 constantColor;
};
#ifdef ELAN
layout(location=4) in vec3 normal;
struct Light {
	vec4 color;
	vec4 direction;
	vec4 position;
	ivec4 mode; // parallel, routing, diffuse model, specular model
	ivec4 channels;
	vec4 attenuation;
	ivec4 params;
};
layout(std140, binding=3) uniform Lighting {
	Light lights[16];
	vec4 ambientBase[2];
	vec4 ambientOffset[2];
	ivec2 baseMaterial;
	ivec2 offsetMaterial;
	ivec4 config;
};

void lightVertex(vec3 eye, vec3 n)
{
	vec4 diffuse = vec4(0.0, 0.0, 0.0, base.a);
	vec4 shine = vec4(0.0, 0.0, 0.0, offset.a);
	vec3 reflected = reflect(normalize(eye), n);
	for (int i = 0; i < min(config.x, 16); ++i) {
		ivec4 mode = lights[i].mode;
		vec3 rgb = lights[i].color.rgb;
		vec3 dir;
		if (mode.x == 1)
			dir = normalize(lights[i].direction.xyz);
		else {
			vec3 d = lights[i].position.xyz - eye;
			dir = normalize(d);
			vec4 att = lights[i].attenuation;
			if (att.x != 1.0 || att.y != 0.0) {
				float r = length(d);
				if (lights[i].params.x == 0)
					r = 1.0 / r;
				rgb *= clamp(att.x + att.y * r, 0.0, 1.0);
			}
			float angle = 1.0 - max(0.0, dot(dir, lights[i].direction.xyz));
			rgb *= clamp(att.z + att.w * angle, 0.0, 1.0);
		}
		float power = (mode.y & 8) != 0 ? -2.0 : 2.0;
		if (lights[i].channels.x == 1) {
			float d = dot(n, dir);
			float factor = power * (mode.z == 0 ? max(0.0, d) : mode.z == 1 ? abs(d) : 1.0);
			if ((mode.y & 4) != 0)
				diffuse.a += rgb.r * factor;
			else if ((mode.y & 2) != 0)
				shine.rgb += rgb * factor * base.rgb;
			else
				diffuse.rgb += rgb * factor * base.rgb;
		}
		if (lights[i].channels.z == 1) {
			float d = dot(reflected, dir);
			float factor = power;
			if (mode.w < 2)
				factor *= clamp(pow(mode.w == 0 ? max(0.0, d) : abs(d), gloss.x), 0.0, 1.0);
			if ((mode.y & 4) != 0)
				shine.a += rgb.r * factor;
			else if ((mode.y & 1) != 0)
				shine.rgb += rgb * factor * offset.rgb;
			else
				diffuse.rgb += rgb * factor * offset.rgb;
		}
	}
	diffuse.rgb += ambientBase[0].rgb * (baseMaterial.x == 1 ? base.rgb : vec3(1.0));
	shine.rgb += ambientOffset[0].rgb * (offsetMaterial.x == 1 ? offset.rgb : vec3(1.0));
	if (config.y == 1)
		shine += max(diffuse - 1.0, vec4(0.0));
	tint = clamp(diffuse, 0.0, 1.0);
	specular = clamp(shine, 0.0, 1.0);
}
#endif

void main()
{
	tint = base;
	specular = offset;
	vec2 st = unpackHalf2x16(packHalf2x16(uv));
	vec4 p;
#ifdef ELAN
	vec4 eye = mv * vec4(position, 1.0);
	vec3 n = normalize(mat3(normalMatrix) * normal);
	if (flags.y == 0) {
		if (constantColor.x == 0)
			lightVertex(eye.xyz, n);
		if (flags.x == 0)
			tint += specular;
	}
	if (flags.z == 1)
		st = clamp(st + (n.xy * 0.5 + 0.5), 0.0, 1.0);
	vec4 pixel = proj * eye;
	if ((flags.w & 1) != 0)
		p = vec4((ndc * vec4(pixel.xy, 1.0, pixel.w)).xy, pixel.w - proj[3].z, pixel.w);
	else
		p = ndc * vec4(pixel.xy / pixel.w, 1.0 / pixel.w, 1.0);
#else
	p = ndc * vec4(position, 1.0);
	if ((flags.w & 1) != 0) {
		p /= p.z;
		p.z = p.w;
	}
#endif
	if ((flags.w & 1) == 0) {
		if ((flags.w & 2) == 0) {
			tint *= p.z;
			specular *= p.z;
		}
		uvq = vec3(st * p.z, p.z);
		p.zw = vec2(0.0, 1.0);
	} else
		uvq = vec3(st, p.w);
	gl_Position = vec4(vec2(320.0,240.0) * p.xy, p.zw);
}
