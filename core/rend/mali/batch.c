// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
// SPDX-License-Identifier: GPL-2.0-or-later
#include "batch.h"
#include "fog_offsets.h"
#include "perspective_offsets.h"
#include "ta_offsets.h"
#include "general_offsets.h"
#include "modifier_offsets.h"
#include "pixel_offsets.h"
#include "mask_offsets.h"
#include "blend.h"
#include "render_pass.h"
#include "texture.h"

enum {
	Framebuffer = 512, Samples = 768, Context = 1024, HeapDesc = 1280,
	Storage = 1344, View = 1472, State = 1536, Sampler = 1664, Additive = 2752,
	AlphaState = 1792, AlphaOutputs = 1920, AlphaVary = 1984, WithoutOffset = 2048,
	Receiver = 2112, Volume = 2304 + 64, VolumeOut = 2496, VolumeIn = 2688,
	Vary = 2304, Pos = 2560, Uv = 2624, Attributes = 2880, Outputs = 2944,
	FlatOut = 0, FlatIn = 64, GeneralOut = 128, GeneralIn = 192, PaletteIn = 4032, ScreenState = 3776, ScreenOut = 3904, ScreenIn = 3968,
	Samplers = 3072, VertexState = 4096, Background = 13120, TintUV = 13248,
	Divided = VertexState + MALI7_SHADER_BYTES, DividedReceiver = Divided + 128,
	DividedFog = DividedReceiver + 128, DividedFogReceiver = DividedFog + 128,
	FogOpaque = 9472, FogReceiver = 9600, FogAlpha = 9728, FogAdditive = 9856,
	FogBackground = 9984, FogBindings = 10112, FogData = 10176, Nearest = 12288, Direct = 13056,
	Job = MALI7_TILER_JOB, VertexBuffers = 384, VaryingBuffers = 448,
	Texture = 512, Surface = 544, Push = 576
};
_Static_assert(DividedFogReceiver + 128 <= FogOpaque && Background + 128 <= TintUV && TintUV + 64 <= Job && FogData + 129 * 16 <= Nearest && Nearest + 11 * 64 <= Job, "shader descriptor area");
_Static_assert(Push + MALI7_PUSH_BYTES == MALI7_STRIP_BYTES, "draw descriptor area");

static void stencil(uint32_t *state, unsigned ref, unsigned test, unsigned write,
		unsigned compare, unsigned fail, unsigned pass)
{
	state[9] = 0x10000 | write * 257;
	state[10] = state[11] = ref | test << 8 | compare << 16 | fail << 19 | fail << 22 | pass << 25;
}

bool mali7_begin(Mali7Batch *b, const Mali7Layout *l, void *packet, uint32_t capacity,
		uint32_t gpu, uint32_t program, uint32_t clear, bool compressed)
{
	*b = (Mali7Batch){ .aborted = true };
	if (!l->width || !l->height || l->width > 1024 || l->height > 1024 || !gpu || gpu % 4096 || !packet || (uintptr_t)packet % 64
			|| !program || program % 4096 || l->end > UINT32_MAX - gpu
			|| l->heap < Job + MALI7_STRIP_BYTES || l->heap > capacity
			|| l->heap >= l->scratch || l->scratch >= l->assets || l->assets >= l->color
			|| l->color >= l->depth || l->depth >= l->end
			|| (l->heap | l->scratch | l->assets | l->color | l->depth | l->end) % 4096
			|| l->end - l->depth < mali7_attachment_size(l->width, l->height, false))
		return false;

	uint8_t *p = packet;
	memset(p, 0, Job);
	const Mali7Pass pass = {gpu + Samples, gpu + Context, gpu + HeapDesc, gpu + l->heap,
		l->scratch - l->heap, gpu + Framebuffer, gpu + l->color, gpu + l->depth, l->width, l->height};
	if (!mali7_begin_pass(&pass, p + HeapDesc, p + Context, p + Storage, p + View,
				p + Samples, p + Framebuffer, p + MALI7_FRAGMENT_JOB, l->depth - l->color, compressed, clear)
			|| !mali7_opaque(p + State, program + 256, false)
			|| !mali7_setup_lit(program, p + VertexState, p + Attributes, p + Outputs, p + Vary))
		return false;
	// Sorted translucency, depth GEQUAL, no Z write. The blend equation
	// for both color and alpha is dst + (src - dst) * src.a.
	uint32_t alpha[20];
	memcpy(alpha, p + State, sizeof alpha);
	alpha[0] = program + 768;
	alpha[8] = 0x06c0ffff;
	alpha[15] = 0x18011021; // projected UVQ and RGBA preloads
	alpha[16] = 0xa01;
	alpha[17] = 0xf0503503;
	alpha[18] = 0x1a;
	memcpy(p + AlphaState, alpha, sizeof alpha);
	uint32_t screen[20];
	memcpy(screen, alpha, sizeof screen);
	screen[0] = program + 1792;
	screen[3] = 2u << 16;
	screen[15] = 0x18011011; // projected UVQ in r0..2 and tint in r4..7
	memcpy(p + ScreenState, screen, sizeof screen);
	mali7_attribute(p + ScreenOut, 1, MALI7_POS_SNAP, 0);
	mali7_attribute(p + ScreenOut + 8, 0, 223, 0);
	mali7_attribute(p + ScreenOut + 16, 0, 183, 8);
	memcpy(p + ScreenIn, p + ScreenOut + 8, 16);
	alpha[17] = 0xf0523523; // dst + src * src.a
	memcpy(p + Additive, alpha, sizeof alpha);
	// Store the opaque polygon's receiver bit in tile-local stencil.
	uint32_t state[20];
	memcpy(state, p + State, sizeof state);
	stencil(state, 0, 0, 128, 7, 0, 1);
	memcpy(p + State, state, sizeof state);
	stencil(state, 128, 0, 128, 7, 0, 1);
	memcpy(p + Receiver, state, sizeof state);
	// Keep depth and stencil identical when using projected UVQ.
	for (unsigned i = 0; i < 4; ++i) {
		uint32_t divided[20];
		memcpy(divided, p + ((i & 1) ? Receiver : State), sizeof divided);
		divided[0] = program + (i < 2 ? DividedProgram : DividedFogProgram);
		if (i >= 2)
			divided[4] |= 3;
		memcpy(p + Divided + i * 128, divided, sizeof divided);
	}
	// A TA background can have a gradient or nonzero depth. Draw that
	// strip with ALWAYS and Z writes instead of approximating it by a clear.
	memcpy(screen + 16, state + 16, 16);
	screen[8] = 0x0fc0ffff;
	memcpy(p + Background, screen, sizeof screen);
	state[0] = program + 1280;
	state[2] = 0;
	state[3] = 1u << 16;
	state[4] = 0x41e02300; // the first clause issues ATEST, wait on dependency 6
	state[8] = 0x04c0ffff;
	state[15] = 1;
	state[16] = state[17] = state[19] = 0;
	state[18] = 3; // blend OFF for stencil-only draws
	memcpy(p + Volume, state, sizeof state);
	mali7_attribute(p + VolumeOut, 1, MALI7_POS_SNAP, 0);
	mali7_attribute(p + VolumeOut + 8, 0, 167, 0); // R32F
	mali7_attribute(p + VolumeIn, 0, 167, 0);
	// The compiler compacts vertex input locations after dead-code elimination.
	mali7_attribute(p + PaletteIn, 0, MALI7_RGBA32F, 0);
	memcpy(p + PaletteIn + 8, p + Attributes + 8, 16);
	memcpy(p + Direct, p + Attributes, 40);
	mali7_attribute(p + Direct, 0, 183, 4);
	mali7_attribute(p + Direct + 24, 0, 175, 16);
	mali7_attribute(p + Direct + 32, 0, 123, 0);
	memcpy(p + WithoutOffset, p + Attributes, 16);
	memcpy(p + WithoutOffset + 16, p + Attributes + 24, 16);
	// Without specular input the compiler renumbers UVQ to varying 1.
	// The vertex shader still writes the full 44-byte record.
	mali7_attribute(p + TintUV, 0, 191, 0);
	mali7_attribute(p + TintUV + 8, 0, 183, 32);
	mali7_attribute(p + GeneralOut, 1, MALI7_POS_SNAP, 0);
	mali7_attribute(p + FlatOut, 1, MALI7_POS_SNAP, 0);
	for (unsigned i = 0; i < 3; ++i) {
		mali7_attribute(p + GeneralOut + 8 + i * 8, 0, i == 2 ? 183 : 191, i * 16);
		mali7_attribute(p + GeneralIn + i * 8, 0, i == 2 ? 183 : 191, i * 16);
		// LD_VAR.flat reads raw 32-bit words. Keep UVQ interpolated.
		mali7_attribute(p + FlatOut + 8 + i * 8, 0, i == 2 ? 183 : 157, i * 16);
		mali7_attribute(p + FlatIn + i * 8, 0, i == 2 ? 183 : 157, i * 16);
	}
	mali7_attribute(p + AlphaOutputs, 1, MALI7_POS_SNAP, 0);
	for (unsigned i = 0; i < 3; ++i) {
		const unsigned format = i == 0 ? 191 : 183;
		const unsigned offset = i == 0 ? 0 : i == 1 ? 16 : 28;
		mali7_attribute(p + AlphaOutputs + 8 + 8 * i, 0, format, offset);
		mali7_attribute(p + AlphaVary + 8 * i, 0, format, offset);
	}
	for (unsigned v = 0; v < 3; ++v)
		for (unsigned u = 0; u < 3; ++u)
			{
				const unsigned mode = 4 * v + u;
				mali7_sample_state(p + Samplers + 64 * mode, mode);
				uint32_t state;
				memcpy(&state, p + Samplers + 64 * mode, 4);
				state = (state & ~(1u << 21)) | (3u << 27);
				memcpy(p + Nearest + 64 * mode, &state, 4);
			}
	*b = (Mali7Batch){ .layout = *l, .packet = p, .gpu = gpu, .cursor = l->scratch,
		.compressed = compressed, .used = Job };
	b->code = program;
	return true;
}

bool mali7_table_fog(Mali7Batch *b, uint32_t program, const float colorDensity[4], const uint8_t table[256])
{
	if (b->aborted || b->count || !table || !colorDensity)
		return false;
	uint8_t *p = b->packet;
	if (!mali7_uniform_buffer(p + FogBindings + 16, b->gpu + FogData, 129 * 16))
		return false;
	memcpy(p + FogData, colorDensity, 16);
	for (unsigned i = 0; i < 128; ++i) {
		const float pair[] = {table[i + 128] / 255.f, table[i] / 255.f};
		memcpy(p + FogData + 16 + i * 16, pair, sizeof pair);
	}
	const unsigned src[] = {State, Receiver, AlphaState, Additive, Background};
	const unsigned code[] = {FogOpaqueProgram, FogOpaqueProgram, FogBlendProgram, FogBlendProgram, FogScreenProgram};
	for (unsigned i = 0; i < 5; ++i) {
		uint32_t state[20];
		memcpy(state, p + src[i], sizeof state);
		state[0] = program + code[i];
		state[4] |= 3; // UBO 2 contains the frame's fog table
		memcpy(p + FogOpaque + 128 * i, state, sizeof state);
	}
	b->fog = true;
	return true;
}

static bool asset(const Mali7Layout *l, uint32_t addr, uint32_t len)
{
	return addr >= l->assets && addr < l->color && len <= l->color - addr;
}

// Up to 13 surfaces followed by a 64-byte aligned trilinear sampler.
enum { MipSampler = 768, MipPush = 832 };
_Static_assert(Surface + 13 * 16 <= MipSampler, "mip table area");

static bool mipLevels(uint8_t *p, const Mali7Strip *s, uint32_t pixels, uint32_t capacity)
{
	if ((s->tiled16 && (s->width != s->height || (s->width & (s->width - 1))))
			|| s->mipMapD > 15 || !mali7_sample_state(p + MipSampler, s->wrap))
		return false;
	unsigned last = 0;
	for (unsigned w = s->width, h = s->height; ; ) {
		const uint32_t stride = s->tiled16 ? ((w + 15) & ~15u) * 32 : mali7_pitch(w);
		const uint32_t size = s->tiled16 ? mali7_level565(w, h) : stride * h;
		if (size > capacity)
			return false;
		const uint32_t plane[] = {pixels, 0, stride, size};
		memcpy(p + Surface + 16 * last, plane, sizeof plane);
		if (w == 1 && h == 1)
			break;
		w = w > 1 ? w / 2 : 1;
		h = h > 1 ? h / 2 : 1;
		++last;
		pixels += size;
		capacity -= size;
	}
	const uint32_t lod[] = {(s->tiled16 ? 0x160au : 0x2688u) | (last << 16), last << 24};
	memcpy(p + Texture + 8, lod, sizeof lod);
	// D_Adjust_LoD_Bias minus one, in signed 8.8 fixed point.
	const int bias[] = {-1, -5, -3, -2};
	uint32_t sampler[3];
	memcpy(sampler, p + MipSampler, sizeof sampler);
	if (s->nearest)
		sampler[0] = (sampler[0] & ~((1u << 21) | (3u << 30))) | (3u << 27);
	else if (s->punch)
		sampler[0] &= ~(3u << 30);
	else
		sampler[0] |= 3u << 30;
	sampler[1] = last << 24;
	sampler[2] = (uint16_t)(256 * (s->mipMapD < 4 ? bias[s->mipMapD] : -1));
	memcpy(p + MipSampler, sampler, sizeof sampler);
	return true;
}

bool mali7_scissor(Mali7Batch *b, uint32_t x, uint32_t y, uint32_t right, uint32_t bottom)
{
	if (b->aborted || b->count || x >= right || y >= bottom
			|| right > b->layout.width || bottom > b->layout.height)
		return false;
	const uint32_t edges[] = { x | (y << 16), (right - 1) | ((bottom - 1) << 16) };
	memcpy(b->packet + View + 24, edges, sizeof edges);
	return true;
}

bool mali7_append(Mali7Batch *b, const Mali7Strip *s, const Mali7Material *m)
{
	return mali7_append_window(b, s, m, NULL);
}

bool mali7_append_window(Mali7Batch *b, const Mali7Strip *s, const Mali7Material *m,
		const Mali7Window *window)
{
	if (b->aborted)
		return false;
	b->aborted = true;
	const Mali7Layout *l = &b->layout;
	const uint32_t n = s->vertexCount;
	const unsigned inputStride = s->direct ? 24 : 32;
	const unsigned push = s->mipmaps ? MipPush : Push;
	if (s->cullMode > 3 || push + MALI7_PUSH_BYTES > l->heap - b->used || b->count >= 65535
			|| n < 3 || n > 65535 || s->indexCount < 3 || s->indexCount > UINT32_MAX / 2
			|| !asset(l, s->vertices, n * inputStride) || !asset(l, s->colors, s->varyingColors ? n * 8 : 8)
			|| !asset(l, s->indices, s->indexCount * 2) || !asset(l, s->pixels, 1))
		return false;
	const uint32_t size = (n * 16 + 63) & ~63u;
	if (!m || m->alpha != s->alpha)
		return false;
	uint32_t gpu = b->gpu, offset = b->used, desc = gpu + offset;
	uint8_t *p = b->packet + offset;
	memset(p + VertexBuffers + 32, 0, 32);
	memset(p + VaryingBuffers + 32, 0, 32);
	memset(p + Surface + 16, 0, push - Surface - 16);
	uint32_t pushed;
	const uint32_t texture = s->textureBase ? s->textureBase : gpu;
	// Homogeneous modulate ignores vertex alpha. Opaque RGB varyings
	// suffice, but the fragment must still provide the texture's alpha.
	const bool modulate = m->alpha && !m->screen && !m->general && s->combine == 1
			&& (s->flags & 5) == 5 && !m->transformCount;
	Mali7Material rgb;
	if (modulate) {
		rgb = *m;
		rgb.alpha = false;
		m = &rgb;
	}
	int shader = mali7_bind_cached(m, p + push, desc + push, s->materialKey, &b->uniforms, &pushed);
	const bool general = shader == MALI7_ELAN || shader == MALI7_SCREEN;
	const bool divided = m->dividedOpaque && !general;
	const bool rgba = divided || m->ta || (m->alpha && !m->screen);
	const uint32_t stride = general ? 44 : rgba ? 40 : 24;
	const uint32_t varyingSize = (n * stride + 63) & ~63u;
	if (size + varyingSize > l->assets - b->cursor)
		return false;
	if (shader < 0 || !mali7_texture(p + Texture, p + Surface, desc + Surface,
				texture + s->pixels, l->color - s->pixels, s->width, s->height, false, s->tiled16)
			|| (s->mipmaps && !mipLevels(p, s, texture + s->pixels, l->color - s->pixels))
			|| s->wrap > 10 || (s->wrap & 3) > 2
			|| !mali7_buffer(p + VertexBuffers, gpu + s->vertices, inputStride, n * inputStride)
			|| !mali7_buffer(p + VertexBuffers + 16, gpu + s->colors, s->varyingColors ? 8 : 0, s->varyingColors ? n * 8 : 8)
			|| !mali7_buffer(p + VaryingBuffers, gpu + b->cursor, stride, varyingSize)
			|| !mali7_buffer(p + VaryingBuffers + 16, gpu + b->cursor + varyingSize, 16, size))
		return false;

	if (s->rgba4444) {
		if (!s->tiled16)
			return false;
		const uint32_t format = (186u << 22) | 0x22u;
		const uint16_t abgr = 0x1053u;
		memcpy(p + Texture, &format, 4);
		memcpy(p + Texture + 8, &abgr, 2);
	}
	uint32_t uniforms = 0;
	if (shader == MALI7_PALETTE) {
		// The index stored in position.w is local to this draw. UBO 5
		// holds only the matrices actually used, in first-use order.
		if (!m->transforms || !m->transformCount || m->transformCount > 64
				|| push + pushed + 64 + m->transformCount * 64 > l->heap - b->used)
			return false;
		uint8_t *table = p + push + pushed;
		uniforms = desc + push + pushed;
		memset(table, 0, 64);
		if (!mali7_uniform_buffer(table + 40, uniforms + 64, m->transformCount * 64))
			return false;
		memcpy(table + 64, m->transforms, m->transformCount * 64);
		pushed += 64 + m->transformCount * 64;
	}
	const bool fog = b->fog && s->tableFog;
	uint32_t fs;
	uint32_t fragmentBindings = 0;
	bool compactInputs = false;
	if (general) {
		// All programs use the same draw ABI. Only the ELAN program needs
		// the indexed light table. Reuse it across consecutive materials.
		const bool upload = shader == MALI7_ELAN && m->lights != b->lightBlock;
		enum { Bindings = 128, Draw = 192, Lights = 320 };
		uint32_t bytes = Lights + (upload ? ((MALI7_LIGHT_BYTES + 63) & ~63u) : 0);
		if (push + pushed + bytes > l->heap - b->used || s->depthMode > 7 || s->blend > 63)
			return false;
		fs = offset + push + pushed;
		uint8_t *data = b->packet + fs;
		memset(data, 0, Lights);
		const bool partition = window && window->plane[3];
		const bool receiver = b->volumeCount && (s->volumeArea || (s->alpha && s->shadow));
		const bool masked = window && window->mask;
		const bool singleBank = !masked && b->volumeCount <= 1024 && !b->volumeClipped;
		const unsigned *program = masked ? maskPrograms[2 * receiver + s->flat]
				: receiver ? modifierPrograms[(singleBank ? 2 : 0) + s->flat]
				: partition ? partitionPrograms[s->flat] : materialProgram(s, &compactInputs);
		uint32_t *state = (uint32_t *)data;
		memcpy(state, b->packet + AlphaState, 80);
		state[0] = b->code + program[0];
		state[4] |= 3u | (1u << 16);
		if (compactInputs)
			state[4] &= ~(1u << 16);
		if (receiver) {
			// Only the single-bank program fits the normal 32-register allocation.
			state[4] = (state[4] & ~(singleBank ? 0xffu : 0x30ffu)) | 8u;
			if (b->volumeCount > 3072 || !mali7_uniform_buffer(data + Bindings + 24,
					b->volumeIndex, b->volumeBytes))
				return false;
			for (unsigned j = 0; j < 3; ++j) {
				unsigned first = j * 1024;
				if (first >= b->volumeCount)
					first = 0;
				unsigned n = b->volumeCount - first;
				if (!mali7_uniform_buffer(data + Bindings + 40 + j * 8,
						b->volumeFaces + first * 64, (n > 1024 ? 1024 : n) * 64))
					return false;
			}
			memcpy(data + Draw + 104, &b->volumeShift, 4);
			memcpy(data + Draw + 108, &b->volumeScale, 4);
		}
		if (masked) {
			if (shader != MALI7_SCREEN || window->right >= 640 || window->bottom >= 480
					|| window->left > window->right || window->top > window->bottom)
				return false;
			const uint32_t pixels = (window->right - window->left + 1) * (window->bottom - window->top + 1);
			const uint32_t maskBytes = ((pixels + 127) / 128) * 16;
			if (push + pushed + bytes + maskBytes > l->heap - b->used
					|| !mali7_uniform_buffer(data + Bindings + 32, gpu + fs + bytes, maskBytes))
				return false;
			memcpy(data + bytes, window->mask, maskBytes);
			bytes += (maskBytes + 63) & ~63u;
			if (!receiver)
				state[4] = (state[4] & ~255u) | 5u;
		}
		state[8] = 0x00c0ffff | (s->depthMode << 24) | (s->zWrite << 27);
		state[12] = program[1];
		state[15] = program[2];
		if (!s->alpha)
			stencil(state, s->shadow ? 128 : 0, 0, 128, 7, 0, 1);
		if (s->blend == 8)
			memcpy(state + 16, b->packet + State + 64, 16);
		else {
			uint32_t fn = blendEquation[s->blend];
			if (fn)
				state[17] = 0xf0000000 | fn | (fn << 12);
			else {
				// Both fragment programs end with BLEND (no return clause).
				// The blend program reads the previous RGBA8 sample in-tile.
				state[17] = 0xf0000000;
				state[18] = 0;
				state[19] = b->code + blendPrograms[s->blend];
			}
		}
		fragmentBindings = gpu + fs + Bindings;
		if (!mali7_uniform_buffer(data + Bindings + 8, gpu + fs + Draw, Lights - Draw)
				|| !mali7_uniform_buffer(data + Bindings + 16, gpu + FogData, 129 * 16))
			return false;
		if (shader == MALI7_ELAN) {
			if (upload) {
				b->lightBlock = m->lights;
				b->lightAddress = gpu + fs + Lights;
				memcpy(data + Lights, m->lights, MALI7_LIGHT_BYTES);
			}
			if (!mali7_uniform_buffer(data + Bindings + 32, b->lightAddress, MALI7_LIGHT_BYTES))
				return false;
			uniforms = fragmentBindings;
		}
		const uint32_t clip = s->clip;
		const uint32_t flags[] = {s->flags | (s->volumeArea ? 512u : 0u)
				| (s->volumeArea == 2 ? 1024u : 0u), s->combine, s->fogMode, clip >> 28};
		const float bounds[] = {(clip & 63) * 32.f, ((clip >> 12) & 31) * 32.f,
				(((clip >> 6) & 63) + 1) * 32.f, (((clip >> 17) & 31) + 1) * 32.f};
		memcpy(data + Draw, flags, 16);
		memcpy(data + Draw + 16, bounds, 16);
		memcpy(data + Draw + 32, b->fogVertex, 16);
		memcpy(data + Draw + 48, b->clampLow, 16);
		memcpy(data + Draw + 64, b->clampHigh, 16);
		memcpy(data + Draw + 80, b->dither, 16);
		memcpy(data + Draw + 96, &b->alphaRef, 4);
		memcpy(data + Draw + 100, &s->weight, 4);
		if (partition)
			memcpy(data + Draw + 112, window->plane, 16);
		pushed += bytes;
	} else if (divided) {
		fs = s->shadow ? (fog ? DividedFogReceiver : DividedReceiver)
				: (fog ? DividedFog : Divided);
	} else if (modulate || shader == MALI7_SUBTRACT) {
		if (push + pushed + 128 > l->heap - b->used)
			return false;
		fs = offset + push + pushed;
		uint32_t *state = (uint32_t *)(b->packet + fs);
		memcpy(state, b->packet + (s->additive ? Additive : AlphaState), 80);
		state[0] = shader == MALI7_SUBTRACT ? b->code + generalPrograms[fog ? 5 : 6][0]
				: (s->flags & 16) ? b->code + (fog ? FogOpaqueProgram : 256)
				: b->code + generalPrograms[fog ? 3 : 4][0];
		if (fog)
			state[4] |= 3;
		state[15] = shader == MALI7_SUBTRACT ? 0x18011021 : 0x10011021;
		pushed += 128;
	} else if (m->ta) {
		// A short per-strip descriptor supplies the ISP depth and alpha rules.
		if (push + pushed + 128 > l->heap - b->used || s->depthMode > 7)
			return false;
		fs = offset + push + pushed;
		uint32_t *state = (uint32_t *)(b->packet + fs);
		memcpy(state, b->packet + (s->alpha && s->additive ? Additive : AlphaState), 80);
		const unsigned id = fog | (s->ignoreAlpha << 1) | (s->punch << 2);
		state[0] = b->code + taPrograms[id];
		state[4] |= fog ? 3 : s->punch ? 2 : 0;
		state[8] = 0x00c0ffff | (s->depthMode << 24) | (s->zWrite << 27);
		if (s->alpha && s->blend < 16) {
			// A + B*C. Source factor ZERO or ONE, arbitrary destination factor.
			const unsigned factors[] = {1, 9, 2, 10, 5, 13, 6, 14};
			unsigned fn = (s->blend < 8 ? 1 : 2) | 0x30 | (factors[s->blend & 7] << 8);
			state[17] = 0xf0000000 | fn | (fn << 12);
		}
		if (!s->alpha) {
			memcpy(state + 16, b->packet + State + 64, 16);
			stencil(state, s->shadow ? 128 : 0, 0, 128, 7, 0, 1);
		}
		pushed += 128;
	} else if (m->screen)
		fs = s->alpha ? ScreenState : fog ? FogBackground : Background;
	else if (s->alpha)
		fs = s->additive ? (fog ? FogAdditive : Additive) : (fog ? FogAlpha : AlphaState);
	else
		fs = s->shadow ? (fog ? FogReceiver : Receiver) : (fog ? FogOpaque : State);
	uint32_t viewport = gpu + View;
	if (window) {
		if (window->plane[3] && (!general || !s->alpha || !s->triangles))
			return false;
		// Keep one immutable viewport per clipped job. Never modify the
		// pass viewport after earlier draws have referenced it.
		if (push + pushed + 64 > l->heap - b->used || window->left > window->right
				|| window->top > window->bottom || window->right >= l->width || window->bottom >= l->height)
			return false;
		uint32_t rect[8];
		memcpy(rect, b->packet + View, sizeof rect);
		rect[6] = window->left | ((uint32_t)window->top << 16);
		rect[7] = window->right | ((uint32_t)window->bottom << 16);
		viewport = desc + push + pushed;
		memcpy(p + push + pushed, rect, sizeof rect);
		pushed += 64;
	}
	const uint32_t outputs = general ? (s->flat ? FlatOut : GeneralOut)
			: rgba ? AlphaOutputs : m->screen ? ScreenOut : Outputs;
	const uint32_t inputs = compactInputs ? TintUV : general ? (s->flat ? FlatIn : GeneralIn)
			: rgba ? AlphaVary : m->screen ? ScreenIn : Vary;
	const Mali7Bindings bind = {gpu + Context, viewport, gpu + Storage,
			gpu + fs, gpu + VertexState + 64 * shader, desc + Texture, s->mipmaps ? desc + MipSampler : gpu + (s->nearest ? Nearest : Samplers) + 64 * s->wrap,
			desc + VertexBuffers, gpu + (s->direct ? Direct : shader == MALI7_PALETTE ? PaletteIn : mali7_uses_offset(shader) ? Attributes : WithoutOffset), desc + VaryingBuffers, gpu + outputs,
			gpu + inputs, gpu + b->cursor + varyingSize, b->uniforms.offset, uniforms};
	if (!mali7_draw_elements(p, &bind, b->count + 1, 0, s->triangles ? MALI7_TRIANGLES : MALI7_STRIP, n,
				gpu + s->indices, s->indexCount))
		return false;
	if (fragmentBindings)
		memcpy(p + 128 + 6 * 4, &fragmentBindings, 4);
	else if (fog || s->punch) {
		if (s->punch) {
			memcpy(b->packet + FogBindings + 32, &b->alphaRef, 4);
			if (!mali7_uniform_buffer(b->packet + FogBindings + 8, gpu + FogBindings + 32, 16))
				return false;
		}
		const uint32_t ubo = gpu + FogBindings;
		memcpy(p + 128 + 6 * 4, &ubo, 4);
	}
	if (s->cullMode >= 2) {
		// Counterclockwise front faces in a positive-height viewport.
		uint32_t draw = 3u | (1u << 5) | (1u << (s->cullMode + 4));
		memcpy(p + 128, &draw, sizeof draw);
	}
	if (b->count)
		memcpy(b->packet + b->tail + 24, &desc, sizeof desc);
	b->tail = offset;
	b->used += push + pushed;
	b->cursor += size + varyingSize;
	b->count++;
	b->aborted = false;
	return true;
}

uint32_t mali7_end(Mali7Batch *b)
{
	if (b->aborted || !b->count)
		return 0;
	return b->used;
}

bool mali7_linear_target(Mali7Batch *b, uint32_t address, uint32_t stride, uint32_t capacity)
{
	if (b->aborted || !address || (address | stride) % 64 || stride < b->layout.width * 4
			|| stride > capacity / b->layout.height || capacity > UINT32_MAX - address)
		return false;
	uint32_t *rt = (uint32_t *)(b->packet + Framebuffer + 192);
	rt[1] = 0x86880299u;
	rt[4] = rt[6] = 0;
	rt[8] = address;
	rt[10] = stride;
	b->compressed = false;
	return true;
}

static bool fullscreen(Mali7Batch *b, uint32_t program, uint32_t width, uint32_t height, bool afbc)
{
	const Mali7Layout *l = &b->layout;
	uint8_t *p = b->packet;
	uint32_t gpu = b->gpu;
	const float w = l->width, h = l->height;
	const float pos[4][4] = {{0,0,.5f,1},{w,0,.5f,1},{0,h,.5f,1},{w,h,.5f,1}};
	const float uv[4][4] = {{0,0,1,1},{1,0,1,1},{0,1,1,1},{1,1,1,1}};
	memcpy(p + Pos, pos, sizeof pos);
	memcpy(p + Uv, uv, sizeof uv);
	mali7_sampler(p + Sampler, width == l->width && height == l->height);
	mali7_attribute(p + Vary, 0, MALI7_RGBA32F, 0);
	b->aborted = true;
	if (!mali7_opaque(p + State, program, true)
			|| !mali7_texture(p + Job + Texture, p + Job + Surface, gpu + Job + Surface,
					gpu + l->color, l->depth - l->color, width, height, afbc, false)
			|| !mali7_buffer(p + Job + VaryingBuffers, gpu + Uv, 16, 64))
		return false;
	const Mali7Bindings bind = {.tiler = gpu + Context, .positions = gpu + Pos,
		.fragmentState = gpu + State, .viewport = gpu + View, .threadStorage = gpu + Storage,
		.textures = gpu + Job + Texture, .samplers = gpu + Sampler,
		.varyingBuffers = gpu + Job + VaryingBuffers, .fragmentInputs = gpu + Vary};
	mali7_resolve_strip(p + Job, &bind);
	b->compressed = false;
	b->aborted = false;
	b->count = 1;
	b->tail = Job;
	b->used = Job + Push;
	return true;
}

// A second, independent descriptor packet in the unused resolve area.
// Only the final fragment job uses depth storage. It depends on the game
// fragment job, so the retired game tiler heap can back transient depth.
bool mali7_crt(uint8_t *base, const Mali7Layout *l, uint32_t offset, uint32_t program,
		uint32_t src, uint32_t dst, uint32_t stride, uint32_t bytes, const Mali7Crt *crt)
{
	enum { W = 1280, H = 960, Heap = 16384 };
	if (offset >= l->end || l->end - offset < Heap + 1024 * 1024
			|| l->scratch - l->heap < W * H * 4 || src >= offset || offset - src < 640 * 480 * 4)
		return false;
	uint8_t *p = base + offset;
	uint32_t gpu = (uintptr_t)p;
	memset(p, 0, Job + Push);
	const Mali7Pass pass = {gpu + Samples, gpu + Context, gpu + HeapDesc, gpu + Heap,
		l->end - offset - Heap, gpu + Framebuffer, dst, (uintptr_t)base + l->heap, W, H};
	Mali7Batch b = {.packet = p, .layout = {.width = W, .height = H}};
	if (!mali7_begin_pass(&pass, p + HeapDesc, p + Context, p + Storage, p + View,
			p + Samples, p + Framebuffer, p + MALI7_FRAGMENT_JOB, bytes, false, 0)
			|| !mali7_linear_target(&b, dst, stride, bytes)
			|| !mali7_opaque(p + State, program + mali7_crt_offset(), true)
			|| !mali7_texture(p + Job + Texture, p + Job + Surface, gpu + Job + Surface,
					(uintptr_t)base + src, offset - src, 640, 480, false, false)
			|| !mali7_buffer(p + Job + VaryingBuffers, gpu + Uv, 32, 128))
		return false;
	uint32_t *state = (uint32_t *)(p + State);
	state[3] = 2u << 16;
	state[15] = 0x18111801; // preload both RGBA varyings from the quad
	mali7_sampler(p + Sampler, false);
	mali7_attribute(p + Vary, 0, MALI7_RGBA32F, 0);
	mali7_attribute(p + Vary + 8, 0, MALI7_RGBA32F, 16);
	for (unsigned i = 0; i < 4; i++) {
		float x = (i & 1) ? W : 0, y = (i & 2) ? H : 0;
		const float pos[] = {x, y, .5f, 1};
		// Fold zfast's UV bias and the exact 2:1 scale into the quad.
		const float uv[] = {x * .50005f, y * .50005f, crt->blur, crt->mask,
				crt->low, crt->high, crt->boost, .3333f * crt->fade};
		memcpy(p + Pos + 16*i, pos, sizeof pos);
		memcpy(p + Uv + 32*i, uv, sizeof uv);
	}
	const Mali7Bindings bind = {.tiler = gpu + Context, .positions = gpu + Pos,
		.fragmentState = gpu + State, .viewport = gpu + View, .threadStorage = gpu + Storage,
		.textures = gpu + Job + Texture, .samplers = gpu + Sampler,
		.varyingBuffers = gpu + Job + VaryingBuffers, .fragmentInputs = gpu + Vary};
	mali7_resolve_strip(p + Job, &bind);
	return true;
}

bool mali7_scanout(Mali7Batch *b, uint32_t program, uint32_t width, uint32_t height)
{
	return !b->aborted && !b->count && fullscreen(b, program, width, height, false);
}

bool mali7_resolve(Mali7Batch *b, uint32_t program, uint32_t dest)
{
	const Mali7Layout *l = &b->layout;
	return mali7_end(b) && b->compressed && dest >= l->depth && dest < l->end
			&& dest - l->depth >= mali7_attachment_size(l->width, l->height, false)
			&& mali7_target(b->packet + Framebuffer + 192, b->gpu + dest, l->end - dest,
					l->width, l->height, false, 0)
			&& fullscreen(b, program, l->width, l->height, true);
}

// A decreasing nonzero tag records one XOR/inclusion group in bits 0..6.
// Older tags have a bit outside the current write mask and fail EQUAL.
static void linkVolume(Mali7Batch *b, uint32_t bytes)
{
	const uint32_t address = b->gpu + b->used;
	if (b->count)
		memcpy(b->packet + b->tail + 24, &address, sizeof address);
	b->tail = b->used;
	b->used += bytes;
	b->count++;
	b->aborted = false;
}

bool mali7_fps_overlay(Mali7Batch *b, uint32_t program, const uint32_t *pixels)
{
	enum { Quad = 256, UV = 320, Input = 384, Buffers = 448, Tex = 512, Plane = 544,
		Point = 576, Test = 640, Window = 768, Image = 832, Size = 64 * 12 * 4 };
	if (b->aborted || !b->count)
		return false;
	// A full job chain must still present the guest frame.
	if (b->count >= 65535 || b->layout.heap - b->used < Image + Size)
		return true;
	uint8_t *p = b->packet + b->used;
	const uint32_t desc = b->gpu + b->used;
	const float y = b->layout.height - 30.f;
	const float pos[4][4] = {{6,y,0,1},{134,y,0,1},{6,y+24,0,1},{134,y+24,0,1}};
	const float uv[4][4] = {{0,0,1,1},{1,0,1,1},{0,1,1,1},{1,1,1,1}};
	memcpy(p + Quad, pos, sizeof pos);
	memcpy(p + UV, uv, sizeof uv);
	memcpy(p + Image, pixels, Size);
	memcpy(p + Window, b->packet + View, 32);
	const uint32_t edges[] = {0, mali7_extent(b->layout.width, b->layout.height)};
	memcpy(p + Window + 24, edges, sizeof edges);
	mali7_attribute(p + Input, 0, MALI7_RGBA32F, 0);
	mali7_sampler(p + Point, true);
	if (!mali7_opaque(p + Test, program, true)
			|| !mali7_texture(p + Tex, p + Plane, desc + Plane, desc + Image, Size, 64, 12, false, false)
			|| !mali7_buffer(p + Buffers, desc + UV, 16, 64))
		return false;
	const uint32_t always = 0x07c0ffff; // no depth test or write
	memcpy(p + Test + 32, &always, sizeof always);
	const Mali7Bindings bind = {.tiler = b->gpu + Context, .positions = desc + Quad,
		.fragmentState = desc + Test, .viewport = desc + Window, .threadStorage = b->gpu + Storage,
		.textures = desc + Tex, .samplers = desc + Point,
		.varyingBuffers = desc + Buffers, .fragmentInputs = desc + Input};
	mali7_resolve_strip(p, &bind);
	const uint32_t header[] = {((b->count + 1) << 16) | 15u, b->count << 16};
	memcpy(p + 16, header, sizeof header);
	linkVolume(b, Image + Size);
	return true;
}

static bool volumeRect(Mali7Batch *b, uint32_t vertices, uint32_t n, unsigned cull, unsigned tag,
		Mali7VolumeOp op, bool divide, const uint32_t *edges,
		const float *ndc, const float *model)
{
	enum { Input = 512, Test = 576, Data = 704 };
	if (b->aborted)
		return false;
	b->aborted = true;
	if (!n || n % 3 || n > 65535 || cull > 3 || (op == MALI7_TAG && (!tag || tag > 127)) || (model && divide)
			|| b->count >= 65535 || b->layout.heap - b->used < Data + MALI7_PUSH_BYTES
			|| !asset(&b->layout, vertices, 12 * n) || vertices % 4)
		return false;
	const uint32_t positions = (16 * n + 63) & ~63u, depth = (4 * n + 63) & ~63u;
	if (positions + depth > b->layout.assets - b->cursor)
		return false;
	const uint32_t gpu = b->gpu, desc = gpu + b->used;
	uint8_t *p = b->packet + b->used;
	memset(p + VertexBuffers, 0, Data - VertexBuffers);
	const float view[] = {1,1,1,0,320,240,0,0};
	const Mali7Material m = {.viewport = view, .ndc = ndc, .model = model,
		.screen = !model, .volume = true, .divVolume = divide};
	const int kernel = divide ? MALI7_DIV_VOLUME : model ? MALI7_VOLUME : MALI7_SCREEN_VOLUME;
	uint32_t size;
	if (mali7_bind_cached(&m, p + Data, desc + Data, 0, &b->uniforms, &size) != kernel
			|| !mali7_buffer(p + VertexBuffers, gpu + (vertices & ~63u), 12, 12 * n + (vertices & 63))
			|| !mali7_buffer(p + VaryingBuffers, gpu + b->cursor, 4, depth)
			|| !mali7_buffer(p + VaryingBuffers + 16, gpu + b->cursor + depth, 16, positions))
		return false;
	mali7_attribute(p + Input, 0, 183, vertices & 63);
	uint32_t state[20];
	memcpy(state, b->packet + Volume, sizeof state);
	if (divide)
		state[0] = b->code + generalPrograms[2][0];
	switch (op) {
	case MALI7_TAG: stencil(state, 0, 127 ^ tag, tag, 2, 0, 3); break;
	case MALI7_XOR: stencil(state, 2, 0, 2, 7, 0, 3); break;
	case MALI7_OR: stencil(state, 2, 2, 2, 7, 0, 1); break;
	case MALI7_INCLUDE:
	case MALI7_EXCLUDE:
		state[8] = 0x07c0ffff; // accumulate even where the depth test failed
		if (op == MALI7_INCLUDE)
			stencil(state, 1, 3, 3, 3, 2, 1);
		else
			stencil(state, 1, 3, 3, 2, 2, 0);
		break;
	default: return false;
	}
	uint32_t viewport = gpu + View;
	if (edges) {
		uint32_t rect[8];
		memcpy(rect, b->packet + View, sizeof rect);
		rect[6] = edges[0];
		rect[7] = edges[1];
		memcpy(p + Input + 32, rect, sizeof rect);
		viewport = desc + Input + 32;
	}
	memcpy(p + Test, state, sizeof state);
	const Mali7Bindings bind = {gpu + Context, viewport, gpu + Storage, desc + Test,
		gpu + VertexState + 64 * kernel, 0, 0, desc + VertexBuffers, desc + Input,
		desc + VaryingBuffers, gpu + VolumeOut, gpu + VolumeIn, gpu + b->cursor + depth, desc + Data, 0};
	if (!mali7_draw(p, &bind, b->count + 1, 0, MALI7_TRIANGLES, n))
		return false;
	if (cull >= 2) {
		const uint32_t draw = 35u | (1u << (cull + 4));
		memcpy(p + 128, &draw, 4);
	}
	b->cursor += positions + depth;
	linkVolume(b, Data + size);
	return true;
}

bool mali7_volume(Mali7Batch *b, uint32_t vertices, uint32_t n, unsigned cull, unsigned tag,
		Mali7VolumeOp op, bool divide, uint32_t clip,
		const float *ndc, const float *model)
{
	if ((clip >> 28) < 2)
		return volumeRect(b, vertices, n, cull, tag, op, divide, NULL, ndc, model);
	uint32_t v[2];
	memcpy(v, b->packet + View + 24, sizeof v);
	const unsigned l = v[0] & 65535, t = v[0] >> 16, r = (v[1] & 65535) + 1, d = (v[1] >> 16) + 1;
	unsigned x = (clip & 63) * 32, y = ((clip >> 12) & 31) * 32;
	unsigned x2 = (((clip >> 6) & 63) + 1) * 32, y2 = (((clip >> 17) & 31) + 1) * 32;
	x = x < l ? l : x;
	y = y < t ? t : y;
	x2 = x2 > r ? r : x2;
	y2 = y2 > d ? d : y2;
	const bool inverted = (clip >> 28) & 1;
	if (x >= x2 || y >= y2)
		return !inverted || volumeRect(b, vertices, n, cull, tag, op, divide, NULL, ndc, model);
	// No fragment discard for stencil-only geometry. Partition the outside
	// into four disjoint rectangles so an XOR sample is never hit twice.
	const unsigned regions[][4] = {
		{x,y,x2,y2}, {l,t,r,y}, {l,y2,r,d}, {l,y,x,y2}, {x2,y,r,y2}
	};
	for (unsigned i = inverted ? 1 : 0; i < (inverted ? 5 : 1); ++i) {
		const unsigned *a = regions[i];
		if (a[0] >= a[2] || a[1] >= a[3])
			continue;
		const uint32_t edges[] = {a[0] | (a[1] << 16), (a[2]-1) | ((a[3]-1) << 16)};
		if (!volumeRect(b, vertices, n, cull, tag, op, divide, edges, ndc, model))
			return false;
	}
	return true;
}

bool mali7_shadow(Mali7Batch *b, uint8_t scale, bool tagged)
{
	if (b->aborted)
		return false;
	b->aborted = true;
	enum { Quad = 256, Opacity = 320, Buffers = 384, Final = 448, Bytes = 576 };
	if (b->count >= 65535 || b->layout.heap - b->used < Bytes)
		return false;
	uint32_t gpu = b->gpu, desc = gpu + b->used;
	uint8_t *p = b->packet + b->used;
	memset(p + Quad, 0, Bytes - Quad);
	float w = b->layout.width, h = b->layout.height;
	const float pos[4][4] = {{0,0,.5f,1},{w,0,.5f,1},{0,h,.5f,1},{w,h,.5f,1}};
	const float alpha = 1.f - scale / 256.f;
	memcpy(p + Quad, pos, sizeof pos);
	memcpy(p + Opacity, &alpha, sizeof alpha);
	if (!mali7_buffer(p + Buffers, desc + Opacity, 0, 4))
		return false;
	uint32_t state[20];
	memcpy(state, b->packet + Volume, sizeof state);
	memcpy(state + 16, b->packet + AlphaState + 64, 16);
	state[8] = 0x07c0ffff;
	if (tagged)
		stencil(state, 129, 255, 127, 3, 2, 2);
	else
		stencil(state, 129, 129, 3, 2, 2, 2);
	memcpy(p + Final, state, sizeof state);
	const Mali7Bindings bind = {.tiler = gpu + Context, .positions = desc + Quad,
		.fragmentState = desc + Final, .viewport = gpu + View, .threadStorage = gpu + Storage,
		.varyingBuffers = desc + Buffers, .fragmentInputs = gpu + VolumeIn};
	mali7_resolve_strip(p, &bind);
	const uint32_t header[] = {((b->count + 1) << 16) | 15u, b->count << 16};
	memcpy(p + 16, header, sizeof header);
	linkVolume(b, Bytes);
	return true;
}
