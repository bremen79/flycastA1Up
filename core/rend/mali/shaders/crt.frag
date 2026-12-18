#version 450
// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
// SPDX-License-Identifier: GPL-2.0-or-later
// zfast_crt_standard, Copyright (C) 2017 Greg Hogan (SoltanGris42)
// Adapted from libretro/glsl-shaders/crt/shaders/zfast_crt.glsl for the
// G52. The quad carries biased source coordinates and the six parameters.
// At 2x, the 1.0001 bias shifts the last pixel by <0.13 output pixels.
// It affects the beam and cubic filter but cannot change column parity.
layout(location=0) noperspective in vec4 samplePoint; // source xy, blur, mask
layout(location=1) noperspective in vec4 beam; // low, high, boost, fade / RGB
layout(binding=0) uniform sampler2D tex;
layout(location=0) out vec4 fragColor;
void main()
{
    vec2 center = floor(samplePoint.xy) + 0.5;
    vec2 f = samplePoint.xy - center;
    vec2 p = center + 4.0 * f * f * f;
    p.x = mix(p.x, samplePoint.x, samplePoint.z);
    vec3 rgb = texture(tex, p * vec2(1.0/640.0, 1.0/480.0)).rgb;
    float y = f.y * f.y;
    float yy = y * y;
    float low = beam.z - beam.x * (y - 2.05 * yy);
    float high = 1.0 - beam.y * (yy - 2.8 * yy * y);
    float mask = f.x < 0.0 ? 1.0 - samplePoint.w : 1.0;
    fragColor = vec4(rgb * mix(low * mask, high, dot(rgb, vec3(beam.w))), 1.0);
}
