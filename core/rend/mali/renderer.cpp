// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
// SPDX-License-Identifier: GPL-2.0-or-later
#include "scene.h"
#include "volume_tiles.h"
#include "pixel_reference.h"
#include "pixel_option.h"

#include "texture.h"
#include "render_pass.h"
#include "display.h"
#include "hw/pvr/Renderer_if.h"
#include "hw/pvr/ta.h"
#include "hw/pvr/shared_geometry.h"
#include "hw/pvr/pvr_mem.h"
#include "hw/pvr/pvr_bank.h"
#include "rend/TexCache.h"
#include "rend/sorter.h"
#include "rend/disjoint.h"
#include <glm/gtc/type_ptr.hpp>
#include "rend/transform_matrix.h"
#include <chrono>
#include <sys/resource.h>
#include <time.h>
#ifdef FC_JM_TRACE
#include <android/log.h>
#define JM_TRACE(...) __android_log_print(ANDROID_LOG_INFO, "FCProbe", __VA_ARGS__)
#else
#define JM_TRACE(...) ((void)0)
#endif

namespace mali
{
namespace
{
constexpr u32 MiB = 1024 * 1024;
// Per-triangle transparency can require thousands of disjoint draw jobs.
constexpr u32 heap = 10 * MiB;
constexpr u32 assets = heap + 20 * MiB;
constexpr u32 geometry = assets + 28 * MiB;
constexpr u32 resident = geometry + 6 * MiB;
constexpr u32 color = resident + 14 * MiB;
// A sampled RTT may cover more than the scanout. Its transient depth
// can overlap the CRT resolve packet, which is only used for scanout.
constexpr u32 depth = color + 2 * MiB;
constexpr u32 resolve = depth + 640 * 480 * 4;
constexpr Mali7Layout layout = {640, 480, heap, heap + 12 * MiB, assets, color, depth,
		resolve + 640 * 480 * 4};
constexpr float ndc[] = {2.f/640,0,0,0, 0,2.f/480,0,0, 0,0,1,0, -1,-1,0,1};

#ifdef __ARM_NEON
// Store two RGB565 pixels per word without touching the other bank.
// These writes only run in full framebuffer mode, where every vblank
// reads VRAM regardless of the direct-write dirty flag.
template<bool Argb1555>
static void store16(const u8 *src, u32 address, u32 stride, int width, Rect clip, FB_W_CTRL_type ctrl)
{
	static constexpr u8 pattern[4][8] = {
		{5,13,7,15,5,13,7,15}, {9,1,11,3,9,1,11,3},
		{6,14,4,12,6,14,4,12}, {10,2,8,0,10,2,8,0}
	};
	for (int y = clip.origin.y; y <= clip.bottomRight().y; ++y) {
		const u8 *row = src + y * width * 4;
		u32 dst = address + y * stride + clip.origin.x * 2;
		auto *bank = pvrBankSpan(dst, clip.size.x * 2)
				? reinterpret_cast<u32 *>(&vram[pvr_map32(dst)]) : nullptr;
		const auto bias = !Argb1555 && ctrl.fb_dither ? vld1_u8(pattern[y & 3]) : vdup_n_u8(0);
		const auto rb = vshr_n_u8(bias, 1), g = vshr_n_u8(bias, 2);
		for (int x = clip.origin.x; x <= clip.bottomRight().x; x += 8, dst += 16) {
			const auto rgba = vld4_u8(row + x * 4);
			uint32x4_t words;
			if constexpr (Argb1555) {
				// Match FBLineWriter1555, including equality at the alpha threshold.
				const auto a = vshll_n_u8(vcge_u8(rgba.val[3], vdup_n_u8(ctrl.fb_alpha_threshold)), 8);
				const auto r = vsriq_n_u16(a, vshll_n_u8(rgba.val[0], 8), 1);
				const auto g5 = vsriq_n_u16(r, vshll_n_u8(rgba.val[1], 8), 6);
				words = vreinterpretq_u32_u16(vsriq_n_u16(g5, vshll_n_u8(rgba.val[2], 8), 11));
			} else {
				const auto r5 = vshll_n_u8(vqadd_u8(rgba.val[0], rb), 8);
				const auto g6 = vshll_n_u8(vqadd_u8(rgba.val[1], g), 8);
				const auto b5 = vshll_n_u8(vqadd_u8(rgba.val[2], rb), 8);
				words = vreinterpretq_u32_u16(vsriq_n_u16(vsriq_n_u16(r5, g6, 5), b5, 11));
			}
			if (bank) {
				vst1q_lane_u32(bank, words, 0);
				vst1q_lane_u32(bank + 2, words, 1);
				vst1q_lane_u32(bank + 4, words, 2);
				vst1q_lane_u32(bank + 6, words, 3);
				if (x + 8 <= clip.bottomRight().x)
					bank += 8;
			} else {
				pvr_write32p<u32, true>(dst, vgetq_lane_u32(words, 0));
				pvr_write32p<u32, true>(dst + 4, vgetq_lane_u32(words, 1));
				pvr_write32p<u32, true>(dst + 8, vgetq_lane_u32(words, 2));
				pvr_write32p<u32, true>(dst + 12, vgetq_lane_u32(words, 3));
			}
		}
	}
}
#endif

// Full framebuffer games mix CPU writes with PowerVR output. Retire the
// draw before releasing the SH4, then fetch the display from VRAM at vblank.
static void storeFramebuffer(const rend_context& ctx, const u8 *src, u8 *scratch,
		glm::ivec2 size, Rect clip)
{
	const int w = ctx.framebufferWidth, h = ctx.framebufferHeight;
	clip = intersect(clip, Rect({0, 0}, size));
	if (clip.size.x <= 0 || clip.size.y <= 0)
		return;
	// The readback surface has a fixed 640-pixel pitch. Reuse the retired
	// tiler's scratch space for packed rows and the PVR scaler.
	if (w != size.x || h != size.y) {
		const float sx = float(w) / size.x, sy = float(h) / size.y;
		for (int y = clip.origin.y; y <= clip.bottomRight().y; ++y) {
			const float v = std::clamp((y + .5f) * sy - .5f, 0.f, float(h - 1));
			const int iy = int(v);
			const u8 *top = src + iy * 640 * 4;
			const u8 *bottom = iy + 1 < h ? top + 640 * 4 : top;
			for (int x = clip.origin.x; x <= clip.bottomRight().x; ++x) {
				const float u = std::clamp((x + .5f) * sx - .5f, 0.f, float(w - 1));
				const int ix = int(u), next = std::min(ix + 1, w - 1);
				for (int c = 0; c < 4; ++c) {
					const int a = ix * 4 + c, b = next * 4 + c;
					const float t = top[a] + (top[b] - top[a]) * (u - ix);
					const float z = bottom[a] + (bottom[b] - bottom[a]) * (u - ix);
					scratch[(y * size.x + x) * 4 + c] = u8(t + (z - t) * (v - iy) + .5f);
				}
			}
		}
		src = scratch;
	} else if (w != 640) {
		for (int y = 0; y < h; ++y)
			memcpy(scratch + y * w * 4, src + y * 640 * 4, w * 4);
		src = scratch;
	}
#ifdef __ARM_NEON
	const u32 pitch = std::max(u32(size.x * 2), ctx.fb_W_LINESTRIDE * 8u);
	if ((ctx.fb_W_CTRL.fb_packmode == 1 || ctx.fb_W_CTRL.fb_packmode == 3)
			&& !((ctx.fb_W_SOF1 | pitch | clip.origin.x) & 3)
			&& (ctx.fb_W_CTRL.fb_packmode == 3 || !(clip.size.x & 7))) {
		if (ctx.fb_W_CTRL.fb_packmode == 3) {
			// Keep partial words on the scalar path so adjacent pixels survive.
			Rect body = clip;
			body.size.x &= ~7;
			if (body.size.x)
				store16<true>(src, ctx.fb_W_SOF1 & VRAM_MASK, pitch, size.x, body, ctx.fb_W_CTRL);
			clip.origin.x += body.size.x;
			clip.size.x -= body.size.x;
			if (clip.size.x)
				WriteFramebuffer(size.x, size.y, src, ctx.fb_W_SOF1 & VRAM_MASK, ctx.fb_W_CTRL, pitch, clip);
		} else
			store16<false>(src, ctx.fb_W_SOF1 & VRAM_MASK, pitch, size.x, clip, ctx.fb_W_CTRL);
		return;
	}
#endif
	WriteFramebuffer(size.x, size.y, src, ctx.fb_W_SOF1 & VRAM_MASK, ctx.fb_W_CTRL,
			ctx.fb_W_LINESTRIDE * 8, clip);
}

struct Page {
	u32 last = assets + 512;
	u64 generation = 1;
};

class Texture : public BaseTextureCacheData
{
	friend class TextureCache;
	struct Copy {
		u32 offset = 0, size = 0;
		u64 generation = 0;
		bool ready = false;
	} copies[2];
	struct Indexed {
		u32 first;
		Copy copy;
		u32 palette[256];
	};
	std::vector<Indexed> converted[2];
	TextureView view{};
	const Page *targetPage = nullptr;
	u64 targetEpoch = 0;
	std::vector<u8> image;

public:
	Texture(TSP tsp, TCW tcw, int area) : BaseTextureCacheData(tsp, tcw, area) {}
	std::string GetId() override { return std::to_string(startAddress); }

	// Keep the rendered image in the producer's arena until a guest write
	// or another render to the same target replaces it.
	bool target(Page& page, u32 base, unsigned slot, u32 w, u32 h, u32& address)
	{
		auto& c = copies[slot];
		const u32 size = w * h * 4;
		if (c.generation != page.generation || c.size < size || c.ready) {
			if (size > geometry - page.last)
				return false;
			c = {page.last, size, page.generation, false};
			page.last += size;
		}
		address = base + c.offset;
		view = {c.offset, w, h, false, false, true, base};
		targetPage = &page;
		targetEpoch = page.generation;
		dirty = 0;
		unprotectVRam();
		return true;
	}

	void UploadToGPU(int w, int h, const u8 *data, bool mip, bool supplied) override
	{
		targetPage = nullptr;
		image.clear();
		for (auto& variants : converted)
			for (auto& v : variants)
				v.copy.ready = false;
		for (auto& c : copies)
			c.ready = false;
		if (w <= 0 || h <= 0 || w > 2048 || h > 2048 || !data || (supplied && (!mip || w != h || (w & (w - 1)))))
			return;
		view = {0, u32(w), u32(h), mip, tex_type == TextureType::_4444, false};
		if (mip && (!supplied || tex_type == TextureType::_5551 || tex_type == TextureType::_8888)) {
			// Guest chains are stored smallest first. JM expects the opposite
			// order, with each linear level starting on a cache line.
			view.linearRGBA = true;
			view.rgba4444 = false;
			u32 bytes = 0, input = 0;
			for (int x = w, y = h; ; x = std::max(1, x / 2), y = std::max(1, y / 2)) {
				bytes += mali7_pitch(x) * y;
				if (supplied)
					input += x * y;
				if (x == 1 && y == 1)
					break;
			}
			image.resize(bytes);
			auto *level = image.data();
			for (;;) {
				const u32 stride = mali7_pitch(w);
				if (supplied || level == image.data()) {
					if (supplied)
						input -= w * h;
					for (int y = 0; y < h; ++y) {
						u32 first = input + y * w;
						u8 *row = level + y * stride;
						if (tex_type == TextureType::_8888)
							memcpy(row, data + first * 4, w * 4);
						else if (tex_type == TextureType::_5551)
							mali7_expand5551(row, stride, data + first * 2, w * 2);
						else if (tex_type == TextureType::_565 || tex_type == TextureType::_4444)
							mali7_expand16(row, data + first * 2, w, tex_type == TextureType::_4444);
						else {
							image.clear();
							return;
						}
					}
				}
				if (w == 1 && h == 1)
					break;
				u8 *next = level + stride * h;
				if (!supplied)
					mali7_downsample(next, level, w, h);
				level = next;
				w = std::max(1, w / 2);
				h = std::max(1, h / 2);
			}
		} else if (tex_type == TextureType::_565 || tex_type == TextureType::_4444) {
			u32 bytes = w * h * 2;
			u32 tiled = mali7_level565(w, h);
			if (mip)
				for (int i = w / 2; i; i >>= 1) {
					bytes += i * i * 2;
					tiled += mali7_level565(i, i);
				}
			image.resize(tiled);
			if (mali7_upload565(image.data(), tiled, data, bytes, w, h, mip) != tiled)
				image.clear();
		} else if (!mip) {
			view.linearRGBA = true;
			if (tex_type == TextureType::_5551) {
				image.resize(w * h * 4);
				if (!mali7_expand5551(image.data(), image.size(), data, w * h * 2))
					image.clear();
			} else if (tex_type == TextureType::_8888)
				image.assign(data, data + w * h * 4);
			else if (tex_type == TextureType::_8)
				image.assign(data, data + w * h);
		}
	}

	bool bind(TextureView& result, Page& page, u8 *base, unsigned slot, TCW control, const u32 *palette)
	{
		if (targetPage) {
			result = view;
			return targetPage->generation == targetEpoch;
		}
		if (image.empty())
			return false;
		const bool indexed = tex_type == TextureType::_8;
		const u32 pitch = mali7_pitch(view.width);
		const u32 size = view.linearRGBA && !view.mipmaps ? pitch * view.height : image.size();
		Indexed *selection = nullptr;
		u32 entries = control.PixelFmt == PixelPal4 ? 16 : 256;
		if (indexed) {
			u32 first = entries == 16 ? control.PalSelect * 16 : (control.PalSelect >> 4) * 256;
			auto& variants = converted[slot];
			for (auto& v : variants)
				if (v.first == first) {
					selection = &v;
					break;
				}
			if (!selection) {
				selection = &variants.emplace_back();
				selection->first = first;
			}
			palette += first;
			if (selection->copy.ready && memcmp(selection->palette, palette, entries * sizeof(u32)))
				selection->copy.ready = false;
		}
		Copy& c = indexed ? selection->copy : copies[slot];
		if (c.generation != page.generation || c.size < size) {
			if (size > geometry - page.last)
				return false;
			c = {page.last, size, page.generation, false};
			page.last += (size + 63) & ~63u;
		}
		if (indexed && !c.ready) {
			memcpy(selection->palette, palette, entries * sizeof(u32));
			mali7_palette(base + c.offset, pitch, image.data(), view.width, view.height, palette, entries);
			c.ready = true;
		} else if (!c.ready) {
			if (view.linearRGBA && !view.mipmaps && pitch != view.width * 4) {
				for (u32 y = 0; y < view.height; ++y)
					memcpy(base + c.offset + y * pitch, image.data() + y * view.width * 4, view.width * 4);
			} else
				memcpy(base + c.offset, image.data(), size);
			c.ready = true;
		}
		result = view;
		result.offset = c.offset;
		return true;
	}
};

class TextureCache final : public BaseTextureCache<Texture>
{
public:
	// Called only with both JM slots idle, before building any descriptors.
	// Ordinary uploads can be reconstructed from image. A sampled render
	// target may exist only in GPU memory, even many frames after its draw.
	void recycle(Page& page, u8 *base, unsigned slot)
	{
		std::vector<Texture *> live;
		for (auto& entry : cache) {
			auto& t = entry.second;
			if (t.targetPage == &page && t.targetEpoch == page.generation)
				live.push_back(&t);
		}
		std::sort(live.begin(), live.end(), [](const Texture *a, const Texture *b) {
			return a->view.offset < b->view.offset;
		});
		++page.generation;
		page.last = assets + 512;
		for (Texture *t : live) {
			const u32 size = t->view.width * t->view.height * 4;
			if (t->view.offset != page.last)
				memmove(base + page.last, base + t->view.offset, size);
			t->view.offset = page.last;
			t->targetEpoch = page.generation;
			t->copies[slot] = {page.last, size, page.generation, false};
			page.last += size;
		}
		JM_TRACE("page recycle slot=%u targets=%zu bytes=%u", slot, live.size(), page.last - assets - 512);
	}
};

// Only screen-space TA geometry. A strip whose vertices all lie beyond
// the same screen edge cannot cover a sample, even across restarts.
static bool outside(const rend_context& ctx, const PolyParam& p, const CompactStream& compact, bool indexed = true)
{
	const bool packed = (p.first & CompactBit) && !p.resident.count && !p.isNaomi2();
	const size_t first = packed ? p.first & ~CompactBit : p.first;
	const size_t available = packed ? compact.size() : indexed ? ctx.idx.size() : ctx.verts.size();
	if (p.resident.count || p.isNaomi2() || p.linearStrip || p.localTriangles
			|| first > available || p.count > available - first)
		return false;
	unsigned mask = 15;
	for (u32 i = first; i < first + p.count; ++i) {
		u32 id = packed ? (CompactBit | i) : indexed ? ctx.idx[i] : i;
		if (id == ~0u)
			continue;
		if (id & CompactBit) {
			id &= ~CompactBit;
			if (id >= compact.size()) return false;
			struct Point { float x, y; } v;
			if (compact.raw)
				memcpy(&v, compact.raw + id * 32 + 4, sizeof v);
			else
				v = {compact.vertices[id].x, compact.vertices[id].y};
			mask &= (v.x <= 0) | ((v.y <= 0) << 1) | ((v.x >= ctx.framebufferWidth) << 2) | ((v.y >= ctx.framebufferHeight) << 3);
			if (!mask) return false;
			continue;
		}
		if (id >= ctx.verts.size())
			return false;
		auto& v = ctx.verts[id];
		mask &= (v.x <= 0) | ((v.y <= 0) << 1) | ((v.x >= ctx.framebufferWidth) << 2) | ((v.y >= ctx.framebufferHeight) << 3);
		if (!mask)
			return false;
	}
	return true;
}

static bool background(const rend_context& ctx, const PolyParam& p, u32& clear)
{
	if (p.count != 4 || p.linearStrip || p.first > ctx.idx.size() || ctx.idx.size() - p.first < 4 || p.pcw.Texture || p.isNaomi2() || p.pcw.Shadow
			|| p.isp.DepthMode != 7 || p.pcw.Offset || ctx.verts.size() < 4)
		return false;
	const auto *v = ctx.verts.data();
	for (unsigned i = 0; i < 4; ++i)
		if (ctx.idx[p.first + i] != i || memcmp(v[i].col, v[0].col, 4) || v[i].z > 1.e-10f
				|| ((i & 1) ? v[i].x < ctx.framebufferWidth : v[i].x > 0)
				|| ((i & 2) ? v[i].y < ctx.framebufferHeight : v[i].y > 0))
			return false;
	memcpy(&clear, v[0].col, 4);
	clear |= 0xff000000;
	return true;
}

#ifdef FC_JM_TRACE
static u64 threadUs()
{
	timespec tv;
	clock_gettime(CLOCK_THREAD_CPUTIME_ID,&tv);
	return u64(tv.tv_sec)*1000000+tv.tv_nsec/1000;
}

static u64 micros()
{
	using namespace std::chrono;
	return duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count();
}

#endif

// Count only screen submissions. A game can issue several offscreen passes
// per refresh. Draw the counter in the final native pass, never in guest VRAM.
class FrameCounter
{
	using Clock = std::chrono::steady_clock;
	Clock::time_point start{};
	unsigned frames = 0;
	u32 pixels[64 * 12];

	void update(unsigned tenths)
	{
		static constexpr u8 font[][5] = {
			{62,81,73,69,62}, {0,66,127,64,0}, {66,97,81,73,70}, {33,65,69,75,49},
			{24,20,18,127,16}, {39,69,69,69,57}, {60,74,73,73,48}, {1,113,9,5,3},
			{54,73,73,73,54}, {6,73,73,41,30}, {127,9,9,9,1}, {127,9,9,9,6},
			{70,73,73,73,49}, {0,96,96,0,0}, {8,8,8,8,8}
		};
		std::fill_n(pixels, 64 * 12, 0xff181818u);
		auto glyph = [&](unsigned x, unsigned index) {
			for (unsigned i = 0; i < 5; ++i)
				for (unsigned j = 0; j < 7; ++j)
					if (font[index][i] & (1 << j))
						pixels[(j + 2) * 64 + x + i] = 0xff44eaffu;
		};
		glyph(4, 10);
		glyph(11, 11);
		glyph(18, 12);
		if (tenths >= 1000 && tenths < 10000)
			glyph(28, tenths / 1000);
		if (tenths >= 100 || tenths == 0)
			glyph(35, tenths >= 10000 ? 14 : tenths / 100 % 10);
		glyph(42, tenths >= 10000 ? 14 : tenths / 10 % 10);
		glyph(48, 13);
		glyph(54, tenths >= 10000 ? 14 : tenths % 10);
	}

public:
	void reset() { start = {}; }
	void posted() { ++frames; }
	bool draw(Mali7Batch& batch, u32 program)
	{
		if (!config::ShowFPS) {
			reset();
			return true;
		}
		const auto now = Clock::now();
		if (start == Clock::time_point{}) {
			start = now;
			frames = 0;
			update(10000);
		} else {
			const auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(now - start).count();
			if (elapsed >= 1000000) {
				update((frames * 10000000ull + elapsed / 2) / elapsed);
				start = now;
				frames = 0;
			}
		}
		return mali7_fps_overlay(&batch, program, pixels);
	}
};

class Direct final : public Renderer
{
	CompactStream compact;
	Mali7Manager jm{};
	FrameCounter fps;
	Placement placement;
	Display output;
	DisplayBuffer readback;
	DisplayBuffer *lastScreen = nullptr;
	unsigned lastScale = 1;

	// Display keeps the dequeued Android buffer until show(). Keep its
	// completion fence with it across RTT passes and guest register writes.
	DisplayBuffer *pendingScreen = nullptr;
	unsigned pendingSlot = 0;
	unsigned pendingScale = 1;
	int pendingFence = -1;

	void releasePendingScreen()
	{
		if (pendingFence >= 0)
			close(pendingFence);
		pendingFence = -1;
		pendingScreen = nullptr;
	}

	void discardScreen()
	{
		if (!pendingScreen)
			return;
		// A superseded frame never goes through BufferQueue, so Android
		// cannot provide a release fence before we reuse this buffer.
		releasePendingScreen();
		if (!mali7_wait(&jm, pendingSlot))
			throw RendererException("Native scanout retirement failed");
	}

	bool filter(unsigned slot, DisplayBuffer *screen, u32 source, int& fence)
	{
		const Mali7Crt params{
			std::clamp<int>(config::CRTScanLow, 0, 100) * .1f,
			float(std::clamp<int>(config::CRTScanHigh, 0, 50)),
			std::clamp<int>(config::CRTBoost, 50, 150) * .01f,
			std::clamp<int>(config::CRTFade, 0, 100) * .01f,
			std::clamp<int>(config::CRTMask, 0, 100) * .01f,
			(100 - std::clamp<int>(config::CRTSharpness, 0, 100)) * .01f
		};
		return mali7_crt(jm.slots[slot], &layout, resolve, uintptr_t(jm.code), source,
				screen->address, screen->stride, screen->bytes, &params)
			&& mali7_filtered(&jm, slot, MALI7_TILER_JOB, MALI7_FRAGMENT_JOB,
					resolve, screen->address, stream, &fence);
	}
	std::vector<u8> preview;

	// The menu returns the native buffers to Android. Read the completed
	// scanout before that handoff, never the intermediate RTT or the menu.
	bool capturePreview()
	{
		if (!lastScreen)
			return !preview.empty();
		if (!mali7_wait(&jm, 0) || !mali7_wait(&jm, 1))
			return false;
		preview.resize(640 * 480 * 3);
		void *ptr;
		if (AHardwareBuffer_lock(lastScreen->buffer, AHARDWAREBUFFER_USAGE_CPU_READ_RARELY,
				-1, nullptr, &ptr)) {
			preview.clear();
			return false;
		}
		for (unsigned y = 0; y < 480; ++y) {
			const auto *src = static_cast<const u8 *>(ptr) + y * lastScale * lastScreen->stride;
			u8 *dst = preview.data() + y * 640 * 3;
			for (unsigned x = 0; x < 640; ++x)
				memcpy(dst + 3 * x, src + 4 * x * lastScale, 3);
		}
		AHardwareBuffer_unlock(lastScreen->buffer, nullptr);
		return true;
	}

	int stream = -1;
	Page pages[2];
	MeshCache meshes[2];
	TextureCache textures;
	elan::StripArena arena;
	std::unique_ptr<Vertex[]> vertices;
	std::vector<u16> indices;
	std::vector<TextureView> op, pt, tr;
	std::vector<PolyParam> orderedAlpha;
	pixel::Planner planner;
	std::vector<Mali7Window> windows;

	// The masks are referenced by the job builder until alpha.record returns.
	std::vector<pixel::Reference> references;

	bool referenceAlpha(rend_context& ctx)
	{
		const auto last = scissor.bottomRight();
		const pixel::Box screen{scissor.origin.x, scissor.origin.y, last.x, last.y};
		std::vector<SortedTriangle> spans;
		unsigned sorted = 0, start = 0;
		references.clear();
		references.resize(ctx.render_passes.size());
		unsigned maskBytesLeft = heap;
		auto window = [&](const pixel::Box& b, const uint32_t *mask) {
			windows.push_back({u16(b.l), u16(b.t), u16(b.r), u16(b.b),
					{b.l, b.t, b.r - b.l + 1, mask ? 1 : 0}, mask});
		};
		for (auto& pass : ctx.render_passes) {
			if (pass.sorted_tr_count > ctx.sortedTriangles.size() || pass.sorted_tr_count < sorted
					|| pass.tr_count > ctx.global_param_tr.size() || pass.tr_count < start)
				return false;
			if (!pass.autosort) {
				for (unsigned i = start; i < pass.tr_count; ++i)
					window(screen, nullptr);
			} else {
				auto& ref = references[&pass - ctx.render_passes.data()];
				for (; sorted < pass.sorted_tr_count; ++sorted) {
					const auto& span = ctx.sortedTriangles[sorted];
					if (span.polyIndex < start || span.polyIndex >= pass.tr_count || span.count % 3
							|| span.first > ctx.idx.size() || span.count > ctx.idx.size() - span.first)
						return false;
					for (u32 j = span.first; j < span.first + span.count; j += 3) {
						const u32 a = ctx.idx[j], b = ctx.idx[j+1], c = ctx.idx[j+2];
						pixel::Plane p;
						p.sequence = std::max({a,b,c});
						p.first = j;
						p.material = span.polyIndex;
						if (p.sequence >= ctx.verts.size())
							return false;
						const auto& v = ctx.verts;
						if (!p.setup(v[a], v[b], v[c], true)) {
							// Repeated vertices link adjacent strips without drawing.
							auto same = [&](u32 i, u32 k) { return v[i].x == v[k].x && v[i].y == v[k].y; };
							if (same(a,b) || same(a,c) || same(b,c)
									|| (double(v[b].x) - v[a].x) * (double(v[c].y) - v[a].y)
										== (double(v[c].x) - v[a].x) * (double(v[b].y) - v[a].y))
								continue;
							return false;
						}
						// Same face convention as the positive-height native viewport.
						// Keep uncertain edge-on faces for the GPU to decide.
						const auto cull = ctx.global_param_tr[p.material].isp.CullMode;
						if (cull >= 2) {
							double x = double(v[b].x) - v[a].x, y = double(v[b].y) - v[a].y;
							double u = double(v[c].x) - v[a].x, w = double(v[c].y) - v[a].y;
							double det = x * w - y * u;
							double margin = (std::abs(x) + std::abs(y) + std::abs(u) + std::abs(w) + 1) / 32;
							if (cull == 2 ? det < -margin : det > margin)
								continue;
						}
						ref.add(p);
					}
				}
				const size_t begin = spans.size();
				if (!ref.build(screen, maskBytesLeft, [&](const pixel::Plane& p, const uint32_t *mask) {
					if (mask || spans.size() == begin || windows.back().mask
							|| spans.back().polyIndex != p.material || spans.back().count >= 65535) {
						spans.push_back({p.material, u32(ctx.idx.size()), 0});
						window(mask ? p.bounds : screen, mask);
					}
					spans.back().count += 3;
					for (u32 k = 0; k < 3; ++k) {
						const u32 i = ctx.idx[p.first + k];
						ctx.idx.push_back(i);
					}
				}))
					return false;
			}
			pass.sorted_tr_count = spans.size();
			start = pass.tr_count;
		}
		ctx.sortedTriangles.swap(spans);
		return sorted == spans.size();
	}

	bool planAlpha(rend_context& ctx)
	{
		if (ctx.render_passes.size() != 1 || !ctx.render_passes.front().autosort
				|| scissor.size.x <= 0 || scissor.size.y <= 0)
			return false;
		planner.reset();
		bool varying = false;
		for (const auto& span : ctx.sortedTriangles) {
			if (span.polyIndex >= ctx.global_param_tr.size() || span.count % 3
					|| span.first > ctx.idx.size() || span.count > ctx.idx.size() - span.first)
				return false;
			const auto& p = ctx.global_param_tr[span.polyIndex];
			if (p.isNaomi2() || p.tsp.SrcSelect || p.tsp.DstSelect
					|| (p.tsp1.full != ~0u && (p.tsp1.SrcSelect || p.tsp1.DstSelect)))
				return false;
			for (u32 i = span.first; i < span.first + span.count; i += 3) {
				const u32 a = ctx.idx[i], b = ctx.idx[i+1], c = ctx.idx[i+2];
				pixel::Plane plane;
				// TA strips use consecutive vertex numbers, including after
				// the cyclic rotation for flat shading. Last index breaks ties.
				plane.sequence = std::max({a,b,c});
				plane.first = i;
				plane.material = span.polyIndex;
				if (plane.sequence >= ctx.verts.size()
						|| !plane.setup(ctx.verts[a],ctx.verts[b],ctx.verts[c]) || !planner.add(plane))
					return false;
				varying |= plane.low != plane.high;
			}
		}
		if (!varying)
			return true;
		const auto last = scissor.bottomRight();
		const pixel::Box screen{scissor.origin.x, scissor.origin.y, last.x, last.y};
		if (!planner.build(screen, ctx.sortedTriangles.size()) || planner.runs.empty())
			return false;

		// No mutation until the entire bounded plan has succeeded.
		const u32 first = ctx.idx.size();
		ctx.idx.resize(first + 3 * planner.indices.size());
		u32 out = first;
		for (u32 i : planner.indices)
			for (u32 j = 0; j < 3; ++j)
				ctx.idx[out++] = ctx.idx[i+j];
		ctx.sortedTriangles.clear();
		for (const auto& run : planner.runs) {
			ctx.sortedTriangles.push_back({run.material, first + run.first * 3, run.count * 3});
			const auto& box = run.box;
			windows.push_back({u16(box.l), u16(box.t), u16(box.r), u16(box.b),
					{run.x, run.y, run.c, run.side}, nullptr});
		}
		ctx.render_passes.front().sorted_tr_count = ctx.sortedTriangles.size();
		return true;
	}

	// Sorted PVR triangles share the index and vertex streams. Only remap
	// the material ranges, keeping the TA's stable order across passes.
	bool orderAlpha(rend_context& ctx)
	{
		if (ctx.sortedTriangles.empty() && references.empty())
			return true;
		orderedAlpha.clear();
		auto& list = ctx.global_param_tr;
		u32 start = 0, sorted = 0;
		for (auto& pass : ctx.render_passes) {
			if (pass.tr_count < start || pass.tr_count > list.size()
					|| pass.sorted_tr_count < sorted || pass.sorted_tr_count > ctx.sortedTriangles.size())
				return false;
			if (pass.autosort) {
				for (; sorted < pass.sorted_tr_count; ++sorted) {
					const auto& span = ctx.sortedTriangles[sorted];
					if (span.polyIndex < start || span.polyIndex >= pass.tr_count || span.count % 3
							|| span.first > ctx.idx.size() || span.count > ctx.idx.size() - span.first)
						return false;
					for (u32 n = 0; n < span.count;) {
						auto& p = orderedAlpha.emplace_back(list[span.polyIndex]);
						p.first = span.first + n;
						p.count = std::min(65535u, span.count - n);
						p.resident = {};
						p.linearStrip = false;
						p.localTriangles = true;
						n += p.count;
					}
				}
			} else {
				orderedAlpha.insert(orderedAlpha.end(), list.begin() + start, list.begin() + pass.tr_count);
			}
			start = pass.tr_count;
			pass.tr_count = orderedAlpha.size();
		}
		list.swap(orderedAlpha);
		return sorted == ctx.sortedTriangles.size();
	}

	std::vector<u8> packet;
	GeometryList opaque, punch, alpha;
	volume::Tiles tiles;

	// Only translucent receivers and dual materials need per-sample depth
	// queries. Ordinary opaque shadows continue to use the tile stencil.
	bool volumeTable(Mali7Batch& b, const rend_context& ctx, u8 *base, u32& cursor,
			const std::vector<ModifierVolumeParam>& params, u32 begin, u32 end)
	{
		b.volumeCount = 0;
		b.volumeClipped = false;
		if (begin > end || end > params.size())
			return false;
		tiles.clear();
		for (u32 i = begin; i < end; ++i) {
			const auto& p = params[i];
			if (!p.count)
				continue;
			if (p.first > ctx.modtrig.size() || p.count > ctx.modtrig.size() - p.first)
				return false;
			b.volumeClipped |= config::Clipping && (p.tileclip >> 28) >= 2;
			const float *mv = nullptr, *proj = nullptr;
			if (p.isNaomi2()) {
				if (size_t(p.mvMatrix) >= ctx.matrices.size() || size_t(p.projMatrix) >= ctx.matrices.size())
					return false;
				mv = ctx.matrices[p.mvMatrix].mat;
				proj = ctx.matrices[p.projMatrix].mat;
			}
			auto point = [&](float x, float y, float z) {
				return volume::Tiles::project({x, y, z}, mv, proj);
			};
			for (u32 j = 0; j < p.count; ++j) {
				const auto& t = ctx.modtrig[p.first+j];
				// Some lists end strips with repeated points at infinity.
				// Reject zero-area faces before projection can produce NaNs
				// and invalidate unrelated volumes in this pass.
				if ((t.x0 == t.x1 && t.y0 == t.y1 && t.z0 == t.z1)
						|| (t.x1 == t.x2 && t.y1 == t.y2 && t.z1 == t.z2)
						|| (t.x2 == t.x0 && t.y2 == t.y0 && t.z2 == t.z0))
					continue;
				if (!tiles.add(point(t.x0,t.y0,t.z0), point(t.x1,t.y1,t.z1), point(t.x2,t.y2,t.z2),
						p.isp.CullMode, !p.isp.VolumeLast && p.isp.DepthMode,
						config::Clipping ? p.tileclip : 0, b.layout.width, b.layout.height))
					return false;
			}
			tiles.commit(p.isp.DepthMode);
		}
		tiles.finish();
		if (tiles.faces.empty())
			return true;
		const u32 bytes = tiles.words.size() * sizeof(u32);
		const u32 padded = (bytes + 63) & ~63u;
		const u32 faces = tiles.faces.size() * sizeof(volume::Face);
		if (faces + padded > resident - cursor)
			return false;
		b.volumeIndex = b.gpu + cursor;
		b.volumeFaces = b.volumeIndex + padded;
		b.volumeBytes = bytes;
		b.volumeCount = tiles.faces.size();
		b.volumeShift = tiles.shift;
		b.volumeScale = scale / 256.f;
		memcpy(base + cursor, tiles.words.data(), bytes);
		memcpy(base + cursor + padded, tiles.faces.data(), faces);
		cursor += padded + faces;
		return true;
	}
	Rect scissor;
	u8 alphaRef = 0;
	TA_context *context = nullptr;
	u32 palette[1024], sequence = 0;
	u8 scale = 0;
	bool fog = false;
	u8 table[256];
	float colorDensity[4]{}, fogVertex[4]{};
	bool prepare(unsigned slot)
	{
		if (!context->deferred)
			return true;
		static u64 serial;
		if (!arena.epoch || std::max(arena.used, arena.indicesUsed) > arena.capacity * 9 / 10) {
			arena.epoch = ++serial;
			arena.used = arena.indicesUsed = 0;
		}
		arena.upload.clear();
		arena.indices.clear();
		arena.intersections.clear();
		arena.updates.clear();
		arena.clipIndices.clear();
		arena.slot = slot;
		ta_finish_deferred(context, arena);
		if (arena.upload.size() > arena.capacity - arena.used
				|| arena.indices.size() > arena.capacity - arena.indicesUsed
				|| arena.clipIndices.size() > arena.indicesPerSlot)
			return false;
		// The arena has fixed capacity. Only the uploaded prefix is readable.
		if (!vertices)
			vertices.reset(new Vertex[arena.capacity]);
		indices.resize(arena.capacity + 2 * arena.indicesPerSlot);
		std::copy(arena.upload.begin(), arena.upload.end(), vertices.get() + arena.used);
		std::copy(arena.indices.begin(), arena.indices.end(), indices.begin() + arena.indicesUsed);
		arena.used += arena.upload.size();
		arena.indicesUsed += arena.indices.size();
		size_t start = 0;
		for (auto u : arena.updates) {
			if (u.first > arena.used || u.count > arena.used - u.first || u.count > arena.intersections.size() - start)
				return false;
			std::copy_n(arena.intersections.begin() + start, u.count, vertices.get() + u.first);
			start += u.count;
		}
		std::copy(arena.clipIndices.begin(), arena.clipIndices.end(), indices.begin() + arena.capacity + slot * arena.indicesPerSlot);
		return true;
	}

	bool bind(const std::vector<PolyParam>& polys, std::vector<TextureView>& views, unsigned slot)
	{
		views.resize(polys.size());
		for (size_t i = 0; i < polys.size(); ++i) {
			const auto& p = polys[i];
			if (!p.pcw.Texture || (!p.resident.count && p.count < 3)) {
				views[i] = {assets, 16, 16};
				continue;
			}
			if (p.pcw.Shadow && p.tsp1.full != ~0u && config::ModifierVolumes) {
				if (views.size() == polys.size())
					views.resize(polys.size() * 2);
				auto *other = static_cast<Texture *>(p.texture1);
				if (!other || !other->bind(views[i + polys.size()], pages[slot], jm.slots[slot], slot, p.tcw1, palette))
					return false;
			}
			auto *t = static_cast<Texture *>(p.texture);
			if (!t || !t->bind(views[i], pages[slot], jm.slots[slot], slot, p.tcw, palette)) {
				JM_TRACE("bind i=%u fmt=%u type=%d t=%p", unsigned(i), p.tcw.PixelFmt, t ? int(t->tex_type) : -1, t);
				return false;
			}
		}
		return true;
	}

public:
	bool Init() override
	{
		packet.resize(heap + 63);
		if (!mali7_open(&jm) || !mali7_init_programs(&jm, layout.end)) {
			JM_TRACE("open failed %d", errno);
			mali7_close(&jm);
			return false;
		}
		for (auto base : jm.slots)
			memset(base + assets, 255, 512);
		if (!output.init(jm)) {
			JM_TRACE("layer init failed %d",errno);
			mali7_close(&jm);
			return false;
		}
		AHardwareBuffer_Desc d{};
		d.width = 640;
		d.height = 480;
		d.layers = 1;
		d.format = AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM;
		d.usage = AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN | AHARDWAREBUFFER_USAGE_GPU_FRAMEBUFFER;
		AHardwareBuffer *buffer = nullptr;
		if (!AHardwareBuffer_allocate(&d, &buffer)) {
			if (!readback.init(jm, buffer) || readback.stride != 640 * 4)
				readback.address = 0;
			AHardwareBuffer_release(buffer);
		}
		placement.apply(false);
		stream = mali7_stream(&jm);
		JM_TRACE("stream=%d errno=%d",stream,errno);
		JM_TRACE("G52 ready nice=%d",getpriority(PRIO_PROCESS,0));
		return true;
	}

	void Term() override
	{
		releasePendingScreen();
		lastScreen = nullptr;
		preview.clear();
		textures.Clear();
		output.stop();
		if (stream >= 0) close(stream);
		if (mali7_close(&jm))
			output.hide();
	}
	bool supportsCachedRanges() const override { return true; }
	bool GetLastFrame(std::vector<u8>& rgb, int& width, int& height) override
	{
		if (!capturePreview())
			return false;
		width = 640;
		height = 480;
		rgb = preview;
		return true;
	}
	bool RenderLastFrame() override
	{
		fps.reset();
		if (output.running()) {
			// The menu path drains both slots before returning buffers.
			releasePendingScreen();
			output.stop();
			capturePreview();
			lastScreen = nullptr;
			if (mali7_wait(&jm, 0) && mali7_wait(&jm, 1))
				output.hide();
		}
		return false;
	}
	void RenderFramebuffer(const FramebufferInfo& info) override
	{
		PixelBuffer<u32> pixels;
		int w = 1, h = 1;
		const bool blank = !info.fb_r_ctrl.fb_enable || info.vo_control.blank_video;
		if (!blank)
			ReadFramebuffer(info, pixels, w, h);
		if (w < 1 || h < 1 || size_t(w) * h > (depth - color) / 4) {
			throw RendererException("Native framebuffer dimensions exceed the scanout allocation");
		}
		const unsigned slot = sequence++ & 1;
		if (!mali7_wait(&jm, slot))
			throw RendererException("Framebuffer retirement failed");
		auto *base = jm.slots[slot];
		if (blank) {
			u8 rgba[4];
			rgba[0] = info.vo_border_col.red() * 255.f;
			rgba[1] = info.vo_border_col.green() * 255.f;
			rgba[2] = info.vo_border_col.blue() * 255.f;
			rgba[3] = 255;
			memcpy(base + color, rgba, sizeof rgba);
		} else {
			memcpy(base + color, pixels.data(), size_t(w) * h * 4);
		}
		Mali7Batch batch;
		const u32 program = uintptr_t(jm.code);
		const bool crt = config::CRT;
		discardScreen();
		auto *screen = output.acquire(crt ? 2 : 1);
		int fence = -1;
		// Framebuffer scanout already samples color. Use the idle geometry
		// scratch range as the intermediate, keeping both inputs distinct.
		const u32 intermediate = layout.scratch;
		if (!screen || !mali7_begin(&batch, &layout, base, heap, uintptr_t(base), program, 0, false)
				|| !mali7_scanout(&batch, program, w, h)
				|| !fps.draw(batch, program)
				|| !(crt ? mali7_linear_target(&batch, uintptr_t(base) + intermediate, 640 * 4, assets - intermediate)
						&& filter(slot, screen, intermediate, fence)
					: mali7_linear_target(&batch, screen->address, screen->stride, screen->bytes)
						&& mali7_present(&jm, slot, MALI7_TILER_JOB, MALI7_FRAGMENT_JOB, screen->address)
						&& mali7_wait(&jm, slot))
				|| !output.show(screen, fence))
			throw RendererException("Framebuffer scanout failed");
		fps.posted();
		lastScale = crt ? 2 : 1;
		lastScreen = screen;
		if (sequence == 1)
			NOTICE_LOG(RENDERER, "G52 native framebuffer %dx%d", w, h);
	}

	BaseTextureCacheData *GetTexture(TSP tsp, TCW tcw, int area) override
	{
		auto *t = textures.getTextureCacheData(tsp, tcw, area);
		if (t->NeedsUpdate())
			t->Update();
		return t;
	}

	void Process(TA_context *ctx) override
	{
		context = ctx;
		if (config::Fog) {
			if (updateFogTable) {
				updateFogTable = false;
				MakeFogTexture(table);
				fog = std::any_of(table, table + 256, [](u8 x) { return x != 0; });
			}
			FOG_COL_VERT.getRGBColor(fogVertex);
			FOG_COL_RAM.getRGBColor(colorDensity);
			colorDensity[3] = FOG_DENSITY.get() * config::ExtraDepthScale;
		} else {
			fog = false;
			updateFogTable = true;
		}
		if (sequence == 0)
			NOTICE_LOG(RENDERER, "G52 JM pass %ux%u, table fog %d", ctx->rend.framebufferWidth, ctx->rend.framebufferHeight, fog);
		if (resetTextureCache) {
			// A consumer can still be sampling a target from the other slot.
			if (!mali7_wait(&jm, 0) || !mali7_wait(&jm, 1))
				throw RendererException("Native texture retirement failed");
			textures.Clear();
			for (auto& p : pages) {
				p.last = assets + 512;
				++p.generation;
			}
			resetTextureCache = false;
		}
		textures.CollectCleanup();
		// Resolve scaler registers before the guest can start its next frame.
		const auto& rc = ctx->rend;
		const Rect target({0, 0}, {rc.framebufferWidth, rc.framebufferHeight});
		TransformMatrix transform(rc, rc.framebufferWidth, rc.framebufferHeight);
		scissor = intersect(target, transform.getBaseScissor());
		parseCompact(ctx, compact);
		if (updatePalette) {
			updatePalette = false;
			memcpy(palette, palette32_ram, sizeof palette);
		}
		scale = FPU_SHAD_SCALE.scale_factor;
		alphaRef = PT_ALPHA_REF & 255;
	}

	bool Present() override
	{
		if (pendingScreen)
		{
			// show consumes the fence even on failure.
			auto *screen = pendingScreen;
			pendingScreen = nullptr;
			int fence = pendingFence;
			pendingFence = -1;
			if (!output.show(screen, fence))
				throw RendererException("Native scanout failed");
			fps.posted();
			lastScale = pendingScale;
			lastScreen = screen;
		}
		return true;
	}

	bool Render() override
	{
		auto& ctx = context->rend;
		const unsigned slot = sequence++ & 1;
		auto *base = jm.slots[slot];
		const u32 gpu = uintptr_t(base), program = uintptr_t(jm.code);
		auto *cpu = reinterpret_cast<u8 *>((uintptr_t(packet.data()) + 63) & ~uintptr_t(63));
#ifdef FC_JM_TRACE
		const auto start = micros(), t0=threadUs();
#endif
#define CHECK(x) do { if (!(x)) { JM_TRACE("reject n=%u line=%d err=%x",sequence,__LINE__,jm.errorCode); throw RendererException("Unsupported native Mali draw or job error at " + std::to_string(__LINE__)); } } while (0)
		CHECK(config::ThreadedRendering && shared_geometry::nativeMali()
				&& config::RenderResolution == 480
				&& !settings.network.online && !config::GGPOEnable);
		CHECK(prepare(slot));
		ctx.materializeRanges();
		if (!ctx.sortedTriangles.empty())
			batchDisjointNaomi2(ctx, glm::make_mat4(ndc));
		setFirstProvokingVertex(ctx);
		windows.clear();
		references.clear();
		if (settings.platform.isNaomi1() && !config::AutomaticSorting && config::ReferencePixelOrder && !ctx.sortedTriangles.empty()
				&& scissor.size.x > 0 && scissor.size.y > 0) {
			CHECK(referenceAlpha(ctx));
		} else if (settings.platform.isNaomi1() && !config::AutomaticSorting && config::AdaptivePixelOrder && !ctx.isRTT && !ctx.sortedTriangles.empty()) {
			const bool planned = planAlpha(ctx);
			JM_TRACE("pixel n=%u fallback=%d runs=%zu", sequence, !planned, windows.size());
			(void)planned;
		}
		CHECK(orderAlpha(ctx));
		if (sequence < 6 || ctx.isRTT)
			JM_TRACE("frame %u rtt=%d dims=%ux%u passes=%u op=%u pt=%u tr=%u mv=%u fog=%d scale=%u",
				sequence,ctx.isRTT,ctx.framebufferWidth,ctx.framebufferHeight,ctx.render_passes.size(),
				ctx.global_param_op.size(),ctx.global_param_pt.size(),ctx.global_param_tr.size(),ctx.modtrig.size(),fog,scale);
		if (ctx.isRTT)
			JM_TRACE("target n=%u copy=%d addr=%x mode=%d stride=%u clip=%d,%d+%d,%d", sequence,
				bool(config::RenderToTextureBuffer),ctx.fb_W_SOF1,ctx.fb_W_CTRL.fb_packmode,
				ctx.fb_W_LINESTRIDE*8,ctx.fbClip.origin.x,ctx.fbClip.origin.y,ctx.fbClip.size.x,ctx.fbClip.size.y);
		const bool framebuffer = !ctx.isRTT && config::EmulateFramebuffer;
		const bool offscreen = ctx.isRTT || framebuffer;
		const bool sampleTarget = ctx.isRTT && !config::RenderToTextureBuffer;
		const u32 width = ctx.framebufferWidth, height = ctx.framebufferHeight;
		CHECK(!ctx.render_passes.empty() && (ctx.isRTT
				? width && height && (sampleTarget
						? width <= 1024 && height <= 1024 && !(width % 16)
							&& mali7_attachment_size(width, height, false) <= depth - color
						: width <= 640 && height <= 480)
				: framebuffer ? width && height && width <= 640 && height <= 480
				: width == 640 && height == 480));
		glm::ivec2 scaledSize;
		Rect frameClip;
		if (framebuffer) {
			getWriteFBToVramParams(ctx, scaledSize, frameClip);
			CHECK(scaledSize.x > 0 && scaledSize.y > 0 && u64(scaledSize.x) * scaledSize.y <= (assets - layout.scratch) / 4
					&& ctx.fb_W_CTRL.fb_packmode <= 6);
		}
		const u32 address = ctx.fb_W_SOF1 & VRAM_MASK;
		const u32 stride = ctx.fb_W_LINESTRIDE ? ctx.fb_W_LINESTRIDE * 8 : width * 2;
		Rect copyClip;
		if (ctx.isRTT) {
			CHECK(ctx.fb_W_CTRL.fb_packmode <= 3 && !(address & 1));
			if (!sampleTarget) {
				copyClip = intersect(ctx.fbClip, Rect({0, 0}, {std::min(width, stride / 2), height}));
				if (copyClip.size.x > 0 && copyClip.size.y > 0) {
					const auto last = copyClip.bottomRight();
					CHECK(u64(last.y) * stride + (last.x + 1) * 2 <= VRAM_MASK + 1u - address);
				}
			}
		}
		const bool visible = scissor.size.x > 0 && scissor.size.y > 0;
		const bool full = scissor.size.x == int(width) && scissor.size.y == int(height);
		u32 clear = 0xff000000;
		for (auto list : {&ctx.global_param_op, &ctx.global_param_tr, &ctx.global_param_pt})
			for (auto& p : *list) {
				if (p.resident.count || p.count < 3)
					continue;
				if ((list == &ctx.global_param_op && !p.isp.DepthMode)
						|| (full && &p == ctx.global_param_op.data() && !(fog && p.tsp.FogCtrl == 0) && background(ctx, p, clear)) || outside(ctx, p, compact))
					p.count = 0;
			}
#ifdef FC_JM_TRACE
		const auto prepared = micros(), t1=threadUs();
#endif
		if (!mali7_wait(&jm, slot)) {
#ifdef FC_JM_TRACE
			for (unsigned i = 0; i < 2; ++i) {
				const auto *base = jm.slots[i];
				JM_TRACE("status slot=%u frag=%x", i, *(const u32 *)(base + MALI7_FRAGMENT_JOB));
				for (u32 off = MALI7_TILER_JOB, n = 0; off <= heap - 384 && !(off % 64) && n < 4096; ++n) {
					const auto *job = (const u32 *)(base + off);
					if (job[0] != 1) {
						JM_TRACE("job slot=%u n=%u status=%x size=%u count=%u",i,n,job[0],job[8]+1,job[13]+1);
						break;
					}
					if (!job[6]) break;
					off = job[6] - uintptr_t(base);
				}
			}
#endif
			CHECK(false);
		}
#ifdef FC_JM_TRACE
		const auto retired = micros();
#endif
		auto& page = pages[slot];
		const u32 reserve = sampleTarget ? width * height * 4 : 0;
		if (reserve > geometry - page.last || !bind(ctx.global_param_op, op, slot) || !bind(ctx.global_param_pt, pt, slot) || !bind(ctx.global_param_tr, tr, slot)
				|| reserve > geometry - page.last) {
			CHECK(mali7_wait(&jm, slot ^ 1));
			textures.recycle(page, base, slot);
			CHECK(bind(ctx.global_param_op, op, slot) && bind(ctx.global_param_pt, pt, slot) && bind(ctx.global_param_tr, tr, slot));
		}
#ifdef FC_JM_TRACE
		const auto bound = micros(), t2=threadUs();
#endif
		ResidentView pool{vertices.get(), arena.used, indices.data(), indices.size(), &compact};
		const u32 bytes = ctx.modtrig.size() * sizeof(ModTriangle);
		CHECK(bytes <= resident - geometry);
		auto& cache = meshes[slot];
		cache.begin(base, resident, color, arena.epoch);
		if (bytes)
			memcpy(base + geometry, ctx.modtrig.data(), bytes);
		const u32 first = geometry + ((bytes + 63u) & ~63u);
		CHECK(opaque.compile(ctx, pool, op.data(), op.size(), base + first, first, resident, false, &cache));
		CHECK(punch.compile(ctx, pool, pt.data(), pt.size(), base + opaque.end(), opaque.end(), resident, false, &cache, true));
		CHECK(alpha.compile(ctx, pool, tr.data(), tr.size(), base + punch.end(), punch.end(), resident, true, &cache));
#ifdef FC_JM_TRACE
		const auto built = micros(), t3=threadUs();
#endif
		Mali7Batch batch;
		Mali7Layout passLayout = layout;
		passLayout.width = width;
		passLayout.height = height;
		CHECK(mali7_begin(&batch, &passLayout, cpu, heap, gpu, program, clear, !sampleTarget));
		if (fog)
			CHECK(mali7_table_fog(&batch, program, colorDensity, table));
		batch.alphaRef = alphaRef;
		memcpy(batch.fogVertex, fogVertex, sizeof fogVertex);
		ctx.fog_clamp_min.getRGBAColor(batch.clampLow);
		ctx.fog_clamp_max.getRGBAColor(batch.clampHigh);
		if (visible && !full)
			CHECK(mali7_scissor(&batch, scissor.origin.x, scissor.origin.y,
					scissor.origin.x + scissor.size.x, scissor.origin.y + scissor.size.y));
		RenderPass previous{};
		u32 cursor = alpha.end();
		for (const auto& pass : ctx.render_passes) {
			if (!visible)
				break;
			batch.volumeCount = 0;
			const bool shared = pass.mv_op_tr_shared;
			if ((opaque.needsVolumes || punch.needsVolumes || (shared && alpha.needsVolumes))
					&& pass.mvo_count > previous.mvo_count
					&& !volumeTable(batch, ctx, base, cursor, ctx.global_param_mvo, previous.mvo_count, pass.mvo_count))
				JM_TRACE("opaque modifier table unavailable, using primary material");
			CHECK(opaque.record(batch, ctx, ndc, previous.op_count, pass.op_count));
			CHECK(punch.record(batch, ctx, ndc, previous.pt_count, pass.pt_count));
			if (config::ModifierVolumes && pass.mvo_count != previous.mvo_count)
				CHECK(recordVolumes(batch, ctx, ndc, geometry, scale, previous.mvo_count, pass.mvo_count));
			if (!shared) {
				batch.volumeCount = 0;
				if (alpha.needsVolumes && pass.mvo_tr_count > previous.mvo_tr_count
						&& !volumeTable(batch, ctx, base, cursor, ctx.global_param_mvo_tr,
							previous.mvo_tr_count, pass.mvo_tr_count))
					JM_TRACE("translucent modifier table unavailable, using primary material");
			}
			CHECK(alpha.record(batch, ctx, ndc, previous.tr_count, pass.tr_count, false,
					windows.empty() ? nullptr : windows.data()));
			if (&pass != &ctx.render_passes.back() && config::TranslucentPolygonDepthMask
					&& pass.sorted_tr_count != previous.sorted_tr_count)
				CHECK(alpha.record(batch, ctx, ndc, previous.tr_count, pass.tr_count, true));
			previous = pass;
		}
		// A clear-only pass still needs a tiler chain. The receiver stencil
		// is zero, so the shadow quad cannot write a color sample.
		if (!batch.count)
			CHECK(mali7_shadow(&batch, 0, false));
		if (sampleTarget) {
			// JM orders all fragment passes. This attachment is written and
			// sampled only by those passes, so CPU completion is unnecessary.
			u32 target;
			Texture *rt = textures.getRTTexture(address, ctx.fb_W_CTRL.fb_packmode, width, height);
			CHECK(rt->target(page, gpu, slot, width, height, target));
			CHECK(mali7_linear_target(&batch, target, width * 4, width * height * 4));
		} else if (offscreen)
			CHECK(mali7_linear_target(&batch, readback.address ? readback.address : gpu + color, 640 * 4, depth - color));
#ifdef FC_JM_TRACE
		auto queuedAt = micros(), t4=threadUs();
#endif
		const bool crt = !offscreen && config::CRT;
		if (!offscreen)
			discardScreen();
		auto *screen = offscreen ? nullptr : output.acquire(crt ? 2 : 1);
		CHECK(offscreen || screen);
		if (!offscreen)
			CHECK(crt ? mali7_linear_target(&batch, gpu + color, 640 * 4, depth - color)
					: mali7_linear_target(&batch, screen->address, screen->stride, screen->bytes));
		if (!offscreen)
			CHECK(fps.draw(batch, program));
		u32 len = mali7_end(&batch);
		CHECK(len != 0);
		memcpy(base, cpu, len);
		if (offscreen)
			CHECK(!sampleTarget && readback.address
					? mali7_present(&jm, slot, MALI7_TILER_JOB, MALI7_FRAGMENT_JOB, readback.address)
					: mali7_submit(&jm, slot, MALI7_TILER_JOB, MALI7_FRAGMENT_JOB, false, false));
		else {
			int fence = -1;
			if (crt) {
				CHECK(filter(slot, screen, color, fence));
			} else if (stream >= 0) {
				fence = mali7_fenced(&jm, slot, MALI7_TILER_JOB, MALI7_FRAGMENT_JOB, screen->address, stream);
				if (sequence < 6) JM_TRACE("fence=%d errno=%d",fence,errno);
				CHECK(fence >= 0);
			} else {
				CHECK(mali7_present(&jm, slot, MALI7_TILER_JOB, MALI7_FRAGMENT_JOB, screen->address));
				CHECK(mali7_wait(&jm, slot));
			}
			pendingScreen = screen;
			pendingSlot = slot;
			pendingScale = crt ? 2 : 1;
			pendingFence = fence;
			if (!config::DelayFrameSwapping)
				Present();
		}
		if (offscreen && !sampleTarget) {
			CHECK(mali7_wait(&jm, slot));
			void *rgba = base + color;
			if (readback.address)
				CHECK(!AHardwareBuffer_lock(readback.buffer, AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN, -1, nullptr, &rgba));
			if (framebuffer) {
				storeFramebuffer(ctx, static_cast<const u8 *>(rgba), base + layout.scratch, scaledSize, frameClip);
			} else {
				// Avoid a protection fault for each page of a contiguous guest write.
				if (copyClip.origin.x == 0 && copyClip.size.x * 2 == int(stride) && copyClip.size.y > 0)
					prepareVramWrite(address + copyClip.origin.y * stride, copyClip.size.y * stride);
				// The mapped attachment keeps its 640-pixel pitch even for smaller passes.
				WriteTextureToVRam(640, height, static_cast<const u8 *>(rgba), reinterpret_cast<u16 *>(&vram[address]),
						ctx.fb_W_CTRL, stride, copyClip);
			}
			if (readback.address)
				CHECK(!AHardwareBuffer_unlock(readback.buffer, nullptr));
		}

		JM_TRACE("jm n=%u jobs=%u bytes=%u tex=%u refs=%u hits=%u prep=%u wait=%u bind=%u build=%u send=%u post=%u total=%u tcpu=%u pCPU=%u bCPU=%u sCPU=%u qCPU=%u",
			sequence,batch.count,alpha.end()-geometry,page.last-assets,cache.refs,cache.hits,
			u32(prepared-start),u32(retired-prepared),u32(bound-retired),u32(built-bound),u32(queuedAt-built),u32(micros()-queuedAt),u32(micros()-start),u32(threadUs()-t0),u32(t1-t0),u32(t3-t2),u32(t4-t3),u32(threadUs()-t4));
#undef CHECK
		return !offscreen;
	}
};
}
}


Renderer *rend_mali()
{
	return new mali::Direct();
}
