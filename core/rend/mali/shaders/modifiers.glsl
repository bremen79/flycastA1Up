// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
// SPDX-License-Identifier: GPL-2.0-or-later
// UBO 4 is reserved for the ELAN vertex light table. Face indices are
// local to this pass. All four buffers are immutable until job retirement.
layout(std140, binding=2) uniform VolumeBins { uvec4 binWords[4096]; };
struct VolumeFace { vec4 a; vec4 b; vec4 c; vec4 depth; };
layout(std140, binding=4) uniform VolumeA { VolumeFace facesA[1024]; };
layout(std140, binding=5) uniform VolumeB { VolumeFace facesB[1024]; };
layout(std140, binding=6) uniform VolumeC { VolumeFace facesC[1024]; };

uint binWord(uint i) { return binWords[i >> 2][i & 3u]; }

bool insideEdge(vec3 edge, vec3 samplePos)
{
	float d = dot(edge, samplePos);
	return d > 0.0 || (d == 0.0 && (edge.x > 0.0 || (edge.x == 0.0 && edge.y > 0.0)));
}

bool inVolume(float q)
{
	uint shift = uint(factors.z);
	uvec2 pixel = uvec2(gl_FragCoord.xy);
	uvec2 tile = pixel >> shift;
	uint header = binWord(tile.y * ((639u >> shift) + 1u) + tile.x);
	uint group = 0u;
	bool stencil = false, accumulated = false;
	vec3 coord = vec3(gl_FragCoord.xy, 1.0);
	for (uint i = 0u; i < (header >> 16); ++i) {
		uint id = binWord((header & 65535u) + i);
		VolumeFace f;
#ifdef SINGLE_VOLUME_BANK
		f = facesA[id];
		// A depth miss cannot change stencil. Empty groups are identities,
		// so only depth hits need to advance the group below.
		if (!(dot(f.depth.xyz, coord) >= q))
			continue;
		vec3 edges = vec3(dot(f.a.xyz, coord), dot(f.b.xyz, coord), dot(f.c.xyz, coord));
		if (any(lessThan(edges, vec3(0.0))))
			continue;
		if (!all(greaterThan(edges, vec3(0.0)))) {
			if (!insideEdge(f.a.xyz,coord) || !insideEdge(f.b.xyz,coord) || !insideEdge(f.c.xyz,coord))
				continue;
		}
#else
		if (id < 1024u)
			f = facesA[id];
		else if (id < 2048u)
			f = facesB[id-1024u];
		else
			f = facesC[id-2048u];
		uint clip = floatBitsToUint(f.a.w);
		if ((clip >> 28) >= 2u) {
			uvec2 t = pixel >> 5;
			bool hit = t.x >= (clip & 63u) && t.x <= ((clip >> 6) & 63u)
				&& t.y >= ((clip >> 12) & 31u) && t.y <= ((clip >> 17) & 31u);
			if (hit == ((clip & 0x10000000u) != 0u))
				continue;
		}
		if (!insideEdge(f.a.xyz,coord) || !insideEdge(f.b.xyz,coord) || !insideEdge(f.c.xyz,coord))
			continue;
#endif
		uint op = floatBitsToUint(f.depth.w);
		if ((op >> 2) != (group >> 2)) {
			if (stencil)
				accumulated = (group & 2u) == 0u;
			stencil = false;
		}
		group = op;
#ifndef SINGLE_VOLUME_BANK
		if (dot(f.depth.xyz,coord) >= q)
#endif
			stencil = (op & 1u) != 0u || !stencil;
	}
	return stencil ? (group & 2u) == 0u : accumulated;
}
