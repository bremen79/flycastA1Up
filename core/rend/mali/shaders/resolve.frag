#version 450
// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
// SPDX-License-Identifier: GPL-2.0-or-later
layout(location=0) noperspective in vec3 uvq;
layout(binding=0) uniform sampler2D tex;
layout(location=0) out vec4 fragColor;
void main(){fragColor=texture(tex,uvq.xy/uvq.z);}
