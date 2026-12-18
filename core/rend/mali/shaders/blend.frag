#version 450
// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
// SPDX-License-Identifier: GPL-2.0-or-later
layout(location=0) in vec4 base;
layout(location=1) in vec3 offset;
layout(location=2) in vec3 uvq;
layout(binding=0) uniform sampler2D tex;
layout(location=0) out vec4 color;

#ifdef TABLE_FOG
#extension GL_GOOGLE_include_directive : require
#include "fog.glsl"
#endif

void main()
{
#ifdef HOMOGENEOUS
	color = base * texture(tex, uvq.xy) + vec4(offset, 0.0);
#ifdef TABLE_FOG
	color.rgb = applyFog(color.rgb, 1.0 / uvq.z);
#endif
	gl_FragDepth = log2(1.0 + max(100000.0 / uvq.z, -0.999999)) / 34.0;
#else
	color = (base / uvq.z) * textureProj(tex, uvq) + vec4(offset / uvq.z, 0.0);
#ifdef TABLE_FOG
	color.rgb = applyFog(color.rgb, uvq.z);
#endif
	gl_FragDepth = log2(1.0 + max(100000.0 * uvq.z, -0.999999)) / 34.0;
#endif
}
