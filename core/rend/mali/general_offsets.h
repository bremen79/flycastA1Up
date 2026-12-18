// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
// Fragment byte offset, register preload and two LD_VAR preloads.
static const unsigned generalPrograms[][3] = {
	{181952, 0x880, 0x18011021},
	{185920, 0x880, 0x00001021},
	{190720, 0x80, 0x00000001},
	{193920, 0x80, 0x10011021},
	{194624, 0x80, 0x10011021},
	{197696, 0x80, 0x18011021},
	{198400, 0x80, 0x18011021},
};
// Fixed material variants use identical inputs and arithmetic to the
// general shader, with compile-time state and no tile discard.
static inline const unsigned *materialProgram(const Mali7Strip *s, bool *compactInputs)
{
	static const unsigned materials[][3] = {
		{206912, 0x80, 0x10011021},
		{207296, 0x80, 0x10011021},
		{207680, 0x80, 0x00001021},
		{208128, 0x80, 0x18011021},
		{208640, 0x80, 0x10011021},
		{209088, 0x80, 0x18011021},
		{209600, 0x80, 0x10011021},
		{210112, 0x80, 0x10011021},
		{263488, 0x80, 0x10011021},
		{264192, 0x80, 0x10011021},
		{264960, 0x80, 0x18011021},
		{265728, 0x80, 0x18011021},
		{266496, 0x80, 0x18011021},
		{279040, 0x80, 0x10011011},
		{279744, 0x80, 0x18011011},
		{280512, 0x80, 0x10011011},
		{281152, 0x80, 0x18011011},
		{281536, 0x80, 0x10011011},
		{281856, 0x80, 0x10111001},
		{282176, 0x80, 0x10111001},
	};
	if (!s->clip && s->flags < 256 && s->combine < 4 && s->fogMode < 4)
		switch (s->flags | (s->combine << 8) | (s->fogMode << 10) | (s->flat << 12)) {
		case 0x0935: return materials[0];
		case 0x0925: return materials[1];
		case 0x1b27: return materials[2];
		case 0x0727: return materials[3];
		case 0x0735: return materials[4];
		case 0x0737: return materials[5];
		case 0x09a5: return materials[6];
		case 0x0975: return materials[7];
		case 0x0135: return materials[8];
		case 0x0125: return materials[9];
		case 0x0327: return materials[10];
		case 0x0337: return materials[11];
		case 0x0b27: return materials[12];
		case 0x0315: *compactInputs = true; return materials[13];
		case 0x0307: *compactInputs = true; return materials[14];
		case 0x0311: *compactInputs = true; return materials[15];
		case 0x0b07: *compactInputs = true; return materials[16];
		case 0x0b15: *compactInputs = true; return materials[17];
		case 0x0b01: *compactInputs = true; return materials[18];
		case 0x0b11: *compactInputs = true; return materials[19];
		}
	return generalPrograms[s->flat];
}
