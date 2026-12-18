// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
/*
	Created on: Oct 8, 2019

	Copyright 2019 flyinghead

	This file is part of Flycast.

    Flycast is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 2 of the License, or
    (at your option) any later version.

    Flycast is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with Flycast.  If not, see <https://www.gnu.org/licenses/>.
*/
#include "drawer.h"
#include "hw/pvr/shared_geometry.h"
#include "hw/pvr/pvr_mem.h"
#include "rend/sorter.h"
#include "rend/disjoint.h"
#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

#include <thread>
#include <condition_variable>
#include <mutex>
#include <array>

namespace {
class DrawWriter {
 enum Kind : uint32_t { Draw, IndexDraw, Pipeline, VertexBuffer, IndexBuffer, Descriptor, Scissor, Constants, StencilTag };
 // All arguments are values. The renderer retains ownership of the referenced
 // resources through queue submission, as it does for inline recording.
 struct Op {
  Kind kind;
  uint32_t a;
  union {
   struct { uint32_t first; int32_t base; } draw;
   VkPipeline pipeline;
   struct { VkBuffer buffer; VkDeviceSize offset; } input;
   struct { VkDescriptorSet set; uint32_t offsets[2]; } desc;
   VkRect2D rect;
   float push[6];
  };
 };
 static constexpr unsigned capacity=8192, batch=64;
 alignas(64) Op ops[capacity];
 unsigned written=0;
 bool active=false;
 std::mutex mutex;
 std::condition_variable ready, finished;
 unsigned visible=0;
 bool end=false, idle=true, stop=false;
 vk::CommandBuffer buffer{};
 vk::PipelineLayout layout{};
 std::thread worker;

 void run(){
  std::unique_lock<std::mutex> lock(mutex);
  unsigned first=0;
  for(;;){
   ready.wait(lock,[&]{return stop || (!idle && (first<visible || end));});
   if(stop)return;
   unsigned last=visible;
   bool final=end;
   lock.unlock();
   for(;first<last;++first){
    const auto& op=ops[first];
    switch(op.kind){
    case Draw: buffer.draw(op.a,1,op.draw.first,0);break;
    case IndexDraw: buffer.drawIndexed(op.a,1,op.draw.first,op.draw.base,0);break;
    case StencilTag:
     buffer.setStencilCompareMask(vk::StencilFaceFlagBits::eFrontAndBack,127 ^ op.a);
     buffer.setStencilWriteMask(vk::StencilFaceFlagBits::eFrontAndBack,op.a);
     break;
    case Pipeline: buffer.bindPipeline(vk::PipelineBindPoint::eGraphics,vk::Pipeline(op.pipeline));break;
    case VertexBuffer: buffer.bindVertexBuffers(0,vk::Buffer(op.input.buffer),op.input.offset);break;
    case IndexBuffer: buffer.bindIndexBuffer(vk::Buffer(op.input.buffer),op.input.offset,vk::IndexType(op.a));break;
    case Descriptor: buffer.bindDescriptorSets(vk::PipelineBindPoint::eGraphics,layout,1,
      vk::DescriptorSet(op.desc.set),vk::ArrayProxy<const uint32_t>(op.a,op.desc.offsets));break;
    case Scissor: buffer.setScissor(0,vk::Rect2D(op.rect));break;
    case Constants: buffer.pushConstants<float>(layout,vk::ShaderStageFlagBits::eFragment,0,
      vk::ArrayProxy<const float>(6,op.push));break;
    }
   }
   lock.lock();
   if(final){
    first=0;
    idle=true;
    finished.notify_one();
   }
  }
 }
 void publish(bool final){
  std::lock_guard<std::mutex> lock(mutex);
  visible=written;
  end=final;
  idle=false;
  ready.notify_one();
 }
public:
 DrawWriter():worker(&DrawWriter::run,this){}
 ~DrawWriter(){
  drain();
  {
   std::lock_guard<std::mutex> lock(mutex);
   stop=true;
   ready.notify_one();
  }
  worker.join();
 }
 void begin(vk::CommandBuffer target,vk::PipelineLayout pipelineLayout){
  // Called after setup, while the consumer is idle. First publication
  // synchronizes the handles and the entire immutable prefix.
  buffer=target;layout=pipelineLayout;written=0;sealed=false;active=true;
 }
 bool sealed=false;
 void seal() {
  if(active && !sealed) { publish(true);sealed=true; }
 }
 void drain(){
  if(!active)return;
  seal();
  std::unique_lock<std::mutex> lock(mutex);
  finished.wait(lock,[&]{return idle;});
  active=false;
 }
 class Sink {
  vk::CommandBuffer cb;
  DrawWriter* writer;
  Op* next(){
   if(!writer || !writer->active)return nullptr;
   if(writer->written==capacity){
    writer->drain();
    return nullptr;
   }
   if(writer->written && !(writer->written%(batch)))writer->publish(false);
   return &writer->ops[writer->written++];
  }
 public:
  Sink(vk::CommandBuffer cb,DrawWriter* writer):cb(cb),writer(writer){}
  void draw(uint32_t n,uint32_t one,uint32_t first,uint32_t zero){
   if(auto p=next()){p->kind=Draw;p->a=n;p->draw={first,0};}
   else cb.draw(n,one,first,zero);
  }
  void drawIndexed(uint32_t n,uint32_t one,uint32_t first,int32_t base,uint32_t zero){
   if(auto p=next()){p->kind=IndexDraw;p->a=n;p->draw={first,base};}
   else cb.drawIndexed(n,one,first,base,zero);
  }
  void tag(u32 n) {
   if (auto *p=next()) { p->kind=StencilTag; p->a=n; }
   else {
    cb.setStencilCompareMask(vk::StencilFaceFlagBits::eFrontAndBack,127 ^ n);
    cb.setStencilWriteMask(vk::StencilFaceFlagBits::eFrontAndBack,n);
   }
  }
  void bindPipeline(vk::PipelineBindPoint point,vk::Pipeline pipe){
   if(auto p=next()){p->kind=Pipeline;p->pipeline=static_cast<VkPipeline>(pipe);}
   else cb.bindPipeline(point,pipe);
  }
  void bindVertexBuffers(uint32_t slot,vk::Buffer v,vk::DeviceSize offset){
   if(auto p=next()){p->kind=VertexBuffer;p->input={static_cast<VkBuffer>(v),offset};}
   else cb.bindVertexBuffers(slot,v,offset);
  }
  void bindIndexBuffer(vk::Buffer v,vk::DeviceSize offset,vk::IndexType type){
   if(auto p=next()){p->kind=IndexBuffer;p->a=uint32_t(type);p->input={static_cast<VkBuffer>(v),offset};}
   else cb.bindIndexBuffer(v,offset,type);
  }
  void bindDescriptorSets(vk::PipelineBindPoint point,vk::PipelineLayout l,uint32_t slot,
                          vk::DescriptorSet set,vk::ArrayProxy<const uint32_t> offsets){
   if(writer && (offsets.size()>2 || slot!=1 || l!=writer->layout))writer->drain();
   if(auto p=next()){
    p->kind=Descriptor;p->a=offsets.size();p->desc.set=static_cast<VkDescriptorSet>(set);
    for(unsigned i=0;i<p->a;i++)p->desc.offsets[i]=offsets.data()[i];
   }else cb.bindDescriptorSets(point,l,slot,set,offsets);
  }
  void setScissor(uint32_t slot,vk::Rect2D rect){
   if(auto p=next()){p->kind=Scissor;p->rect=static_cast<VkRect2D>(rect);}
   else cb.setScissor(slot,rect);
  }
  template<typename T>
  void pushConstants(vk::PipelineLayout l,vk::ShaderStageFlags flags,uint32_t offset,const std::array<T,6>& data){
   if(auto p=next()){p->kind=Constants;std::copy_n(data.data(),6,p->push);}
   else cb.pushConstants<T>(l,flags,offset,data);
  }
 };
};
thread_local DrawWriter* recordingDraws=nullptr;
struct DrawScope {
 explicit DrawScope(vk::CommandBuffer cb,vk::PipelineLayout layout,bool enabled){
  if(enabled){
   static thread_local DrawWriter worker;
   worker.begin(cb,layout);
   recordingDraws=&worker;
  }
 }
 DrawWriter *prefix=nullptr;
 void split(){
  prefix=recordingDraws;
  if(prefix)prefix->seal();
  recordingDraws=nullptr;
 }
 void join(){if(prefix){prefix->drain();prefix=nullptr;}}
 ~DrawScope(){
  join();
  if(recordingDraws){
   recordingDraws->drain();
   recordingDraws=nullptr;
  }
 }
};
}

TileClipping BaseDrawer::SetTileClip(vk::CommandBuffer cmdBuffer, u32 val, vk::Rect2D& clipRect)
{
	DrawWriter::Sink sink(cmdBuffer,recordingDraws);
	Rect rect;
	TileClipping clipmode = matrices.getTileClip(val, rect);
	if (clipmode != TileClipping::Off)
	{
		clipRect.offset.x = rect.origin.x;
		clipRect.offset.y = rect.origin.y;
		clipRect.extent.width = rect.size.x;
		clipRect.extent.height = rect.size.y;
	}
	if (clipmode == TileClipping::Outside)
		SetScissor(sink, clipRect);
	else
		SetScissor(sink, baseScissor);

	return clipmode;
}

void BaseDrawer::SetBaseScissor(const vk::Extent2D& viewport) {
	Rect scissor = matrices.getBaseScissor();
	baseScissor = vk::Rect2D{ {scissor.origin.x, scissor.origin.y}, {(u32)scissor.size.x, (u32)scissor.size.y} };
}

void BaseDrawer::scaleAndWriteFramebuffer(vk::CommandBuffer commandBuffer, FramebufferAttachment *finalFB)
{
	static const float scopeColor[4] = { 0.25f, 0.25f, 0.25f, 0.25f };
	CommandBufferDebugScope _(commandBuffer, "scaleAndWriteFramebuffer", scopeColor);

	u32 width = rendContext->globClip.x;
	u32 height = rendContext->globClip.y;
	glm::ivec2 scaledSize;
	Rect finalClip;
	getWriteFBToVramParams(*rendContext, scaledSize, finalClip);

	FramebufferAttachment *scaledFB = nullptr;

	if (scaledSize.x != (int)width || scaledSize.y != (int)height)
	{
		const u32 scaledW = scaledSize.x;
		const u32 scaledH = scaledSize.y;

		scaledFB = new FramebufferAttachment(GetContext()->GetPhysicalDevice(), GetContext()->GetDevice());
		scaledFB->Init(scaledW, scaledH, vk::Format::eR8G8B8A8Unorm, vk::ImageUsageFlagBits::eTransferSrc | vk::ImageUsageFlagBits::eTransferDst,
				"SCALED FRAMEBUFFER");

		setImageLayout(commandBuffer, scaledFB->GetImage(), vk::Format::eR8G8B8A8Unorm, 1, vk::ImageLayout::eUndefined,
				vk::ImageLayout::eTransferDstOptimal);

		vk::ImageBlit imageBlit;
		imageBlit.setSrcOffsets({ vk::Offset3D(0, 0, 0), vk::Offset3D(width, height, 1) });
		imageBlit.setSrcSubresource(vk::ImageSubresourceLayers(vk::ImageAspectFlagBits::eColor, 0, 0, 1));
		imageBlit.setDstOffsets({ vk::Offset3D(0, 0, 0), vk::Offset3D(scaledW, scaledH, 1) });
		imageBlit.setDstSubresource(imageBlit.srcSubresource);
		commandBuffer.blitImage(finalFB->GetImage(), vk::ImageLayout::eTransferSrcOptimal, scaledFB->GetImage(), vk::ImageLayout::eTransferDstOptimal,
				1, &imageBlit, vk::Filter::eLinear);

		setImageLayout(commandBuffer, scaledFB->GetImage(), vk::Format::eR8G8B8A8Unorm, 1, vk::ImageLayout::eTransferDstOptimal,
				vk::ImageLayout::eTransferSrcOptimal);

		finalFB = scaledFB;
		width = scaledW;
		height = scaledH;
	}

	vk::BufferImageCopy copyRegion(0, width, height, vk::ImageSubresourceLayers(vk::ImageAspectFlagBits::eColor, 0, 0, 1), vk::Offset3D(0, 0, 0),
			vk::Extent3D(width, height, 1));
	commandBuffer.copyImageToBuffer(finalFB->GetImage(), vk::ImageLayout::eTransferSrcOptimal,
			*finalFB->GetBufferData()->buffer, copyRegion);

	vk::BufferMemoryBarrier bufferMemoryBarrier(
			vk::AccessFlagBits::eTransferWrite,
			vk::AccessFlagBits::eHostRead,
			vk::QueueFamilyIgnored,
			vk::QueueFamilyIgnored,
			*finalFB->GetBufferData()->buffer,
			0,
			vk::WholeSize);
	commandBuffer.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
					vk::PipelineStageFlagBits::eHost, {}, nullptr, bufferMemoryBarrier, nullptr);

	commandBuffer.end();
	commandPool->EndFrameAndWait();

	PixelBuffer<u32> tmpBuf;
	tmpBuf.init(width, height);
	finalFB->GetBufferData()->download(width * height * 4, tmpBuf.data());

	WriteFramebuffer(width, height, (u8 *)tmpBuf.data(), rendContext->fb_W_SOF1 & VRAM_MASK,
			rendContext->fb_W_CTRL, rendContext->fb_W_LINESTRIDE * 8, finalClip);

	delete scaledFB;
}

void Drawer::DrawPoly(const vk::CommandBuffer& cmdBuffer, u32 listType, bool sortTriangles, const PolyParam& poly, u32 first, u32 count, bool linear, bool grouped)
{
	DrawWriter::Sink sink(cmdBuffer,recordingDraws);
	static const float scopeColor[4] = { 0.25f, 0.50f, 0.25f, 1.0f };
	CommandBufferDebugScope _(cmdBuffer, "DrawPoly", scopeColor);

	vk::Rect2D scissorRect;
	TileClipping tileClip = SetTileClip(cmdBuffer, poly.tileclip, scissorRect);

	float trilinearAlpha = 1.f;
	if (poly.tsp.FilterMode > 1 && poly.pcw.Texture && listType != ListType_Punch_Through && poly.tcw.MipMapped == 1)
	{
		trilinearAlpha = 0.25f * (poly.tsp.MipMapD & 0x3);
		if (poly.tsp.FilterMode == 2)
			// Trilinear pass A
			trilinearAlpha = 1.f - trilinearAlpha;
	}
	int gpuPalette = poly.texture == nullptr || !poly.texture->gpuPalette ? 0
			: poly.tsp.FilterMode + 1;
	float palette_index = 0.f;
	if (gpuPalette != 0)
	{
		if (config::TextureFiltering == 1)
			gpuPalette = 1; // force nearest
		else if (config::TextureFiltering == 2)
			gpuPalette = 2; // force linear
		if (poly.tcw.PixelFmt == PixelPal4)
			palette_index = float(poly.tcw.PalSelect << 4) / 1023.f;
		else
			palette_index = float((poly.tcw.PalSelect >> 4) << 8) / 1023.f;
	}

	if (tileClip == TileClipping::Inside || trilinearAlpha != 1.f || gpuPalette != 0)
	{
		const std::array<float, 6> pushConstants = {
				(float)scissorRect.offset.x,
				(float)scissorRect.offset.y,
				(float)scissorRect.offset.x + (float)scissorRect.extent.width,
				(float)scissorRect.offset.y + (float)scissorRect.extent.height,
				trilinearAlpha,
				palette_index
		};
		sink.pushConstants<float>(pipelineManager->GetPipelineLayout(), vk::ShaderStageFlagBits::eFragment, 0, pushConstants);
	}

	pipelineManager->fixedShape = !rendContext->isRTT && listType==ListType_Opaque && poly.isNaomi2()
        && size_t(poly.lightModel)<rendContext->lightModels.size() ? rendContext->lightModels[poly.lightModel].lights[0]._pad[0] : 0;
    vk::Pipeline pipeline = pipelineManager->GetPipeline(listType, sortTriangles, poly, gpuPalette, dithering, grouped, zeroFogTable);
    pipelineManager->fixedShape = 0;
	if (pipeline != boundPipeline)
	{
		sink.bindPipeline(vk::PipelineBindPoint::eGraphics, pipeline);
		boundPipeline = pipeline;
	}
	else
		CAB_ADD(savedBinds, 1);
	if (poly.pcw.Texture || poly.isNaomi2())
	{
		vk::DeviceSize offset = 0;
		u32 index = 0;
		if (poly.isNaomi2())
		{
			switch (listType)
			{
			case ListType_Opaque:
				offset = offsets.naomi2OpaqueOffset;
				index = &poly - &rendContext->global_param_op[0];
				break;
			case ListType_Punch_Through:
				offset = offsets.naomi2PunchThroughOffset;
				index = &poly - &rendContext->global_param_pt[0];
				break;
			case ListType_Translucent:
				offset = offsets.naomi2TranslucentOffset;
				index = &poly - &rendContext->global_param_tr[0];
				break;
			}
		}
		descriptorSets.bindPerPolyDescriptorSets(sink, poly, index, curMainBuffer, offset, offsets.lightsOffset,
				listType == ListType_Punch_Through, grouped);
	}
	if (poly.resident.firstIndex != ~0u && poly.resident.count)
		sink.drawIndexed(count, 1, poly.resident.firstIndex, first, 0);
	else if (linear)
		sink.draw(count, 1, first, 0);
	else
		sink.drawIndexed(count, 1, first, 0, 0);
}

// On Mali, a small indexed draw can cover a large range of vertex IDs
// after depth sorting. Pack long lists in draw order to keep each range tight.
static bool linearTriangles(const rend_context& ctx)
{
	return ctx.sortedTriangles.size() >= 128 && ctx.render_passes.size() == 1
			&& !settings.platform.isNaomi2() && VulkanContext::Instance()->GetVendorID() == VulkanContext::VENDOR_ARM;
}

// Sorted Mali draws do not write depth or stencil. When both blend
// operations add a source-only term to the destination, the draw order
// can change without changing the sum (apart from rounding).
static void batchAdditive(rend_context& ctx)
{
	auto& draws = ctx.sortedTriangles;
	const auto& polys = ctx.global_param_tr;
	auto additive = [](const PolyParam& p) {
		const u32 src = p.tsp.SrcInstr;
		return p.tsp.DstInstr == 1 && (src == 1 || src == 4 || src == 5);
	};

	// Limit the search to a few recent materials. Use a chain per material
	// so triangles retain their original winding and provoking vertex.
	struct Batch { u32 head, tail; };
	Batch batches[12];
	static std::vector<u32> next;
	static std::vector<u32> indices;
	// Leave ordinary transparency untouched when no adjacent pair qualifies.
	if (std::adjacent_find(draws.begin(), draws.end(), [&](const SortedTriangle& a, const SortedTriangle& b) {
			return additive(polys[a.polyIndex]) && additive(polys[b.polyIndex]);
		}) == draws.end())
		return;
	next.assign(draws.size(), ~0u);
	indices.clear();
	const u32 first = draws.front().first;
	u32 written = 0;
	for (u32 i = 0; i < draws.size(); )
	{
		unsigned count = 0;
		do {
			const auto& p = polys[draws[i].polyIndex];
			if (!additive(p))
			{
				if (count == 0)
				{
					batches[count++] = {i, i};
					++i;
				}
				break;
			}
			unsigned n = 0;
			for (; n < count; ++n)
			{
				const auto& q = polys[draws[batches[n].head].polyIndex];
				if (p.texture == q.texture && p.isp.CullMode == q.isp.CullMode
						&& p.equivalentIgnoreCullingDirection(q))
				{
					next[batches[n].tail] = i;
					batches[n].tail = i;
					break;
				}
			}
			if (n == count)
				batches[count++] = {i, i};
			++i;
		} while (i < draws.size() && count < std::size(batches));

		for (unsigned n = 0; n < count; ++n)
		{
			const u32 head = batches[n].head;
			SortedTriangle draw{draws[head].polyIndex, first + (u32)indices.size(), 0};
			for (u32 j = head; j != ~0u; j = next[j])
			{
				const auto& src = draws[j];
				const u32 *begin = ctx.idx.data() + src.first;
				indices.insert(indices.end(), begin, begin + src.count);
				draw.count += src.count;
			}
			draws[written++] = draw;
		}
	}
	std::copy(indices.begin(), indices.end(), ctx.idx.begin() + first);
	draws.resize(written);
	ctx.render_passes.front().sorted_tr_count = written;
}

void Drawer::DrawSorted(const vk::CommandBuffer& cmdBuffer, const std::vector<SortedTriangle>& polys, u32 first, u32 last, bool multipass, u32 vertexBase)
{
	boundPipeline = nullptr; // Other passes can change the bound pipeline.
	if (first == last)
		return;

	static const float scopeColor[4] = { 0.25f, 0.50f, 0.50f, 1.0f };
	CommandBufferDebugScope _(cmdBuffer, "DrawSorted", scopeColor);

	const bool linear = vertexBase != 0;
	for (u32 idx = first; idx < last; idx++)
		DrawPoly(cmdBuffer, ListType_Translucent, true, rendContext->global_param_tr[polys[idx].polyIndex],
				linear ? vertexBase + (polys[idx].first - polys.front().first) : polys[idx].first,
				polys[idx].count, linear);
	if (multipass && config::TranslucentPolygonDepthMask)
	{
		// Write to the depth buffer now. The next render pass might need it. (Cosmic Smash)
		for (u32 idx = first; idx < last; idx++)
		{
			const SortedTriangle& param = polys[idx];
			const PolyParam& polyParam = rendContext->global_param_tr[param.polyIndex];
			if (polyParam.isp.ZWriteDis)
				continue;
			vk::Pipeline pipeline = pipelineManager->GetDepthPassPipeline(polyParam.isp.CullMode, polyParam.isNaomi2());
			cmdBuffer.bindPipeline(vk::PipelineBindPoint::eGraphics, pipeline);
			vk::Rect2D scissorRect;
			SetTileClip(cmdBuffer, polyParam.tileclip, scissorRect);
			cmdBuffer.drawIndexed(param.count, 1, rendContext->idx.size() + param.first, 0, 0);
		}
	}
}

// Static indices are followed by a separate dynamic region per fence slot.
static constexpr size_t stripIndexOffset = elan::StripArena::capacity * sizeof(Vertex);
#ifdef __ANDROID__
static constexpr size_t stripIndexCount = elan::StripArena::capacity
		+ elan::StripArena::slots * elan::StripArena::indicesPerSlot;
#else
static constexpr size_t stripIndexCount = elan::StripArena::capacity;
#endif

void Drawer::prepareStrips(TA_context *ctx)
{
	if (!ctx->deferred)
		return;
	// Immutable vertex ranges are append-only until rotation. Defer freeing the
	// previous arena until the command pool has retired its in-flight users.
	static u64 serial;
	if (!arena.epoch || std::max(arena.used, arena.indicesUsed) > arena.capacity * 9 / 10)
	{
		if (stripBuffer)
			commandPool->addToFlight(new Deleter(stripBuffer.release()));
		arena.epoch = ++serial;
		arena.used = arena.indicesUsed = 0;
	}
	arena.upload.clear();
	arena.indices.clear();
#ifdef __ANDROID__
	arena.slot = commandPool->GetIndex();
	arena.intersections.clear();
	arena.updates.clear();
	arena.clipIndices.clear();
#endif
	ta_finish_deferred(ctx, arena);
	if (!arena.upload.empty())
	{
		if (!stripBuffer)
			stripBuffer = std::make_unique<BufferData>(stripIndexOffset + stripIndexCount * sizeof(u16),
					vk::BufferUsageFlagBits::eVertexBuffer | vk::BufferUsageFlagBits::eIndexBuffer);
		if (!arena.indices.empty())
		{
			stripBuffer->upload(arena.indices.size() * sizeof(u16), arena.indices.data(),
					stripIndexOffset + arena.indicesUsed * sizeof(u16));
			arena.indicesUsed += arena.indices.size();
		}
		stripBuffer->upload(arena.upload.size() * sizeof(Vertex), arena.upload.data(), arena.used * sizeof(Vertex));
		arena.used += arena.upload.size();
	}
#ifdef __ANDROID__
	if (!arena.clipIndices.empty())
	{
		auto *mapped = static_cast<u8 *>(stripBuffer->MapMemory());
		const Vertex *src = arena.intersections.data();
		for (const auto& update : arena.updates)
		{
			memcpy(mapped + update.first * sizeof(Vertex), src, update.count * sizeof(Vertex));
			src += update.count;
		}
		const size_t index = arena.capacity + arena.slot * arena.indicesPerSlot;
		memcpy(mapped + stripIndexOffset + index * sizeof(u16), arena.clipIndices.data(),
				arena.clipIndices.size() * sizeof(u16));
		stripBuffer->UnmapMemory();
	}
#endif
}

void Drawer::DrawList(const vk::CommandBuffer& cmdBuffer, u32 listType, bool sortTriangles, const std::vector<PolyParam>& polys, u32 first, u32 last)
{
	DrawWriter::Sink sink(cmdBuffer,recordingDraws);
	boundPipeline = nullptr; // Other passes can change the bound pipeline.
	if (first == last)
		return;

	static const float scopeColor[4] = { 0.50f, 0.25f, 0.50f, 1.0f };
	CommandBufferDebugScope _(cmdBuffer, "DrawList", scopeColor);

	bool resident = false;
	bool localIndices = false;
	for (u32 i = first; i < last; ++i)
	{
		const PolyParam& poly = polys[i];
		const bool cached = poly.resident.count != 0;
		if (!hasStripDraw(poly))
			continue;
		if (cached != resident)
		{
			resident = cached;
			sink.bindVertexBuffers(0, resident ? stripBuffer->buffer.get() : curMainBuffer, 0);
		}
		// Linear draws do not use the index binding. Leave it alone until
		// the next indexed draw, including across changes of vertex buffer.
		if (cached && poly.resident.firstIndex != ~0u && !localIndices)
		{
			sink.bindIndexBuffer(stripBuffer->buffer.get(), stripIndexOffset, vk::IndexType::eUint16);
			localIndices = true;
		}
		else if (!cached && !poly.linearStrip && localIndices)
		{
			sink.bindIndexBuffer(curMainBuffer, offsets.indexOffset, vk::IndexType::eUint32);
			localIndices = false;
		}
		if (cached)
			DrawPoly(cmdBuffer, listType, sortTriangles, poly, poly.resident.first, poly.resident.count, true);
		else
			DrawPoly(cmdBuffer, listType, sortTriangles, poly, poly.first, poly.count, poly.linearStrip,
					listType == ListType_Translucent && i < groupedStrips.size() && groupedStrips[i]);
	}
	if (resident)
		sink.bindVertexBuffers(0, curMainBuffer, 0);
	if (localIndices)
		sink.bindIndexBuffer(curMainBuffer, offsets.indexOffset, vk::IndexType::eUint32);
}

static ModVolMode volumeOperation(const ModifierVolumeParam& volume)
{
	return !volume.isp.VolumeLast && volume.isp.DepthMode > 0 ? ModVolMode::Or : ModVolMode::Xor;
}

static bool accumulatesVolume(const ModifierVolumeParam& volume)
{
	return volume.isp.DepthMode == 1 || volume.isp.DepthMode == 2;
}

// Each group must be exactly one XOR draw followed by its own inclusion.
// Preserve the existing OR of prior results in bit 0. With decreasing even
// tags, any earlier tag has a bit outside the current mask and fails EQUAL.
// Only zero and the current tag therefore toggle. All other samples are kept.
struct TagWindow
{
	int start = -1;
	int end = 0;
};

static TagWindow tagWindow(const ModifierVolumeParam *params, int count, const rend_context& ctx)
{
	if (count < 8 || ctx.isRTT || ctx.render_passes.size() != 1)
		return {};
	int starts[63] = {};
	int runs = 0, end = 0;
	for (int i = 0; i < count;)
	{
		if (!params[i].count)
		{
			++i;
			continue;
		}
		const int begin = i;
		const auto& p = params[i];
		const auto op = volumeOperation(p);
		u32 n = p.count;
		if (u64(p.first) + n > ctx.modtrig.size())
			return {};
		if (p.isNaomi2())
		{
			while (i + 1 < count && !accumulatesVolume(params[i]))
			{
				const auto& next = params[i + 1];
				if (!next.count || u64(p.first) + n != next.first
						|| u64(next.first) + next.count > UINT32_MAX / 3
						|| p.mvMatrix != next.mvMatrix || p.projMatrix != next.projMatrix
						|| p.tileclip != next.tileclip || p.isp.CullMode != next.isp.CullMode
						|| volumeOperation(next) != op)
					break;
				n += next.count;
				++i;
			}
		}
		if (u64(p.first) + n > ctx.modtrig.size())
			return {};
		if (accumulatesVolume(params[i]))
		{
			if (p.isNaomi2() && op == ModVolMode::Xor && params[i].isp.DepthMode == 1
					&& begin == end && p.tileclip == 0)
				starts[runs++ % 63] = begin;
			else
				runs = 0;
			end = i + 1;
		}
		else if (end == 0 || runs == 0 || i + 1 < count)
		{
			// Before the suffix, an uncommitted draw can leave the parity
			// bit dirty. Accept only a single repeated point in that case.
			bool repeated = false;
			if (n == 1)
			{
				const auto& t = ctx.modtrig[p.first];
				repeated = !memcmp(&t.x0, &t.x1, 3 * sizeof(float))
					&& !memcmp(&t.x0, &t.x2, 3 * sizeof(float));
			}
			if (!repeated)
			{
				for (int j = i + 1; j < count; ++j)
					if (params[j].count && accumulatesVolume(params[j]))
						return {};
				break;
			}
		}
		++i;
	}
	if (runs < 8)
		return {};
	return {starts[runs > 63 ? runs % 63 : 0], end};
}

void Drawer::DrawModVols(const vk::CommandBuffer& cmdBuffer, int first, int count)
{
	DrawWriter::Sink sink(cmdBuffer,recordingDraws);
	if (count == 0 || rendContext->modtrig.empty() || !config::ModifierVolumes)
		return;

	static const float scopeColor[4] = { 0.75f, 0.25f, 0.25f, 1.0f };
	CommandBufferDebugScope _(cmdBuffer, "DrawModVols", scopeColor);

	sink.bindVertexBuffers(0, curMainBuffer, offsets.modVolOffset);

	const ModifierVolumeParam *params = &rendContext->global_param_mvo[first];

	TagWindow tags;
#ifdef __ANDROID__
	if (settings.platform.isNaomi2() && GetContext()->GetVendorID() == VulkanContext::VENDOR_ARM)
		tags = tagWindow(params, count, *rendContext);
#endif
	if (tags.start >= 0)
		count = tags.end;
	u32 tag = 126;
	vk::Pipeline previous{};
	int mod_base = -1;
	vk::Pipeline pipeline;
	vk::Rect2D scissorRect;

	for (int cmv = 0; cmv < count; cmv++)
	{
		const ModifierVolumeParam& param = params[cmv];

		if (param.count == 0)
			continue;

		const bool tagged = tags.start >= 0 && cmv >= tags.start;
		const ModVolMode operation = volumeOperation(param);
		const int uniformIndex = first + cmv;
		u32 triangles = param.count;
		if (param.isNaomi2() && !rendContext->isRTT)
		{
			// Consecutive triangles can share the first draw's matrices and stencil
			// operation. Stop at the first inclusion/exclusion and apply it below
			// over the entire original volume, including any previous draws.
			while (cmv + 1 < count && !accumulatesVolume(params[cmv]))
			{
				const ModifierVolumeParam& next = params[cmv + 1];
				if (next.count == 0 || u64(param.first) + triangles != next.first
						|| u64(next.first) + next.count > UINT32_MAX / 3
						|| next.mvMatrix != param.mvMatrix || next.projMatrix != param.projMatrix
						|| next.tileclip != param.tileclip || next.isp.CullMode != param.isp.CullMode
						|| volumeOperation(next) != operation)
					break;
				triangles += next.count;
				++cmv;
			}
		}

		if (mod_base == -1)
			mod_base = param.first;

		pipeline = pipelineManager->GetModifierVolumePipeline(tagged ? ModVolMode::Tag : operation, param.isp.CullMode, param.isNaomi2());
		if (!tagged || pipeline != previous)
			sink.bindPipeline(vk::PipelineBindPoint::eGraphics, pipeline);
		if (tagged)
		{
			previous = pipeline;
			sink.tag(tag);
			tag -= 2;
		}
		descriptorSets.bindPerPolyDescriptorSets(sink, param, uniformIndex, curMainBuffer, offsets.naomi2ModVolOffset);
		SetTileClip(cmdBuffer, param.tileclip, scissorRect);
		// TODO inside clipping

		sink.draw(triangles * 3, 1, param.first * 3, 0);

		if (tagged)
			mod_base = -1;
		else if (accumulatesVolume(params[cmv]))
		{
			const ModVolMode mode = params[cmv].isp.DepthMode == 1 ? ModVolMode::Inclusion : ModVolMode::Exclusion;
			pipeline = pipelineManager->GetModifierVolumePipeline(mode, param.isp.CullMode, param.isNaomi2());
			sink.bindPipeline(vk::PipelineBindPoint::eGraphics, pipeline);
			sink.draw((param.first + triangles - mod_base) * 3, 1, mod_base * 3, 0);
			mod_base = -1;
		}
	}
	sink.bindVertexBuffers(0, curMainBuffer, 0);
	SetTileClip(cmdBuffer, 0, scissorRect);

	const std::array<float, 6> pushConstants = { 1 - FPU_SHAD_SCALE.scale_factor / 256.f, 0, 0, 0, 0, 0 };
	sink.pushConstants<float>(pipelineManager->GetPipelineLayout(), vk::ShaderStageFlagBits::eFragment, 0, pushConstants);

	pipeline = pipelineManager->GetModifierVolumePipeline(tags.start >= 0 ? ModVolMode::TaggedFinal : ModVolMode::Final, 0, false);
	sink.bindPipeline(vk::PipelineBindPoint::eGraphics, pipeline);
	sink.drawIndexed(4, 1, 0, 0, 0);
}

void Drawer::WriteMainBuffer(BufferPacker& packer, BufferData& buffer, size_t uniformStride)
{
	packer.upload(buffer);
	// The main buffer is host coherent. Fill its reserved range without a staging copy.
	if (uniformStride != 0)
	{
		writeNaomi2Uniforms(static_cast<u8 *>(buffer.MapMemory()) + offsets.naomi2OpaqueOffset, uniformStride, false, &groupedStrips);
		buffer.UnmapMemory();
	}
}

u32 Drawer::UploadMainBuffer(const VertexShaderUniforms& vertexUniforms, const FragmentShaderUniforms& fragmentUniforms, BufferPacker& packer, BufferData *&pending, size_t& stride, bool defer)
{

	const auto& verts = rendContext->verts;
	const auto& idx = rendContext->idx;
	u32 vertexBase = 0;
	u32 indexCount = idx.size();
	u32 packedCount = 0;
	if (linearTriangles(*rendContext))
	{
		// In a single pass the sorted triangles form the tail of the index
		// buffer. Only upload original vertices used by the preceding strips.
		indexCount = rendContext->sortedTriangles.front().first;
		packedCount = idx.size() - indexCount;
		vertexBase = 4; // background quad
		for (u32 i = 0; i < indexCount; ++i)
			if (idx[i] != ~0u) // primitive restart
				vertexBase = std::max(vertexBase, idx[i] + 1);
	}
	size_t cursor = 0;
#ifdef __ANDROID__
	// Only opaque NAOMI 2 strips can be cached. Linear triangle packing
	// is exclusive to other platforms. Keep every original vertex offset.
	for (const auto& range : rendContext->cachedRanges)
	{
		verify(vertexBase == 0 && range.first >= cursor);
		if (cursor < range.first)
			packer.add(verts.data() + cursor, (range.first - cursor) * sizeof(Vertex));
		packer.add(range.vertices->data(), range.vertices->size() * sizeof(Vertex));
		cursor = range.first + range.vertices->size();
	}
#endif
	const size_t vertexEnd = vertexBase ? vertexBase : verts.size();
	if (cursor < vertexEnd)
		packer.add(verts.data() + cursor, (vertexEnd - cursor) * sizeof(Vertex));
	if (packedCount)
		packer.add(nullptr, packedCount * sizeof(Vertex));
	// Modifier Volumes
	offsets.modVolOffset = packer.add(rendContext->modtrig.data(), rendContext->modtrig.size() * sizeof(decltype(*rendContext->modtrig.data())));
	// Index
	offsets.indexOffset = packer.add(idx.data(), indexCount * sizeof(u32));
	// Uniform buffers
	offsets.vertexUniformOffset = packer.addUniform(&vertexUniforms, sizeof(vertexUniforms));
	offsets.fragmentUniformOffset = packer.addUniform(&fragmentUniforms, sizeof(fragmentUniforms));

	size_t uniformStride = 0;
	if (settings.platform.isNaomi2())
	{
		uniformStride = reserveNaomi2Uniforms(packer, offsets, false);
#ifdef __ANDROID__
		auto classify = [](const auto& model) -> int
		{
			// Volume zero only. Bit i identifies light i in each mask. The
			// shape IDs match computeColors, where zero selects the full loop.
			const int n = model.lightCount;
			if (n != 3 && n != 4 && n != 6)
				return 0;
			unsigned directional = 0;
			unsigned offset = 0;
			for (int i = 0; i < n; ++i)
			{
				const auto& v = model.lights[i];
				if (v.diffuse[0] != 1 || v.specular[0] != 1 || v.dmode != 0 || v.smode != 0
						|| (v.routing != 0 && v.routing != 1))
					return 0;
				offset |= unsigned(v.routing) << i;
				if (v.parallel == 1)
					directional |= 1u << i;
				else if ((v.attnDistA == 1.f && v.attnDistB == 0.f)
						|| (v.attnAngleA == 1.f && v.attnAngleB == 0.f)
						|| v.distAttnMode != (i == 1 ? 1 : 0))
					return 0;
			}
			if (n == 3 && directional == 0b111 && offset == 0)
				return 1;
			if (n == 4 && directional == 0b1111 && offset == 0b1111)
				return 2;
			if (n == 6 && (directional == 0b111 || directional == 0b101) && offset == 0b110110)
				return directional == 0b111 ? 3 : 4;
			if (n == 3 && directional == 0b011 && offset == 0b010)
				return 5;
			return 0;
		};
		for (auto& model : rendContext->lightModels)
			model.lights[0]._pad[0] = classify(model);
#endif
		offsets.lightsOffset = packNaomi2Lights(packer);
	}

	BufferData *buffer = GetMainBuffer(packer.size());
	// CPU recording references handles and offsets only. Keep all packer
	// sources alive in Draw until the coherent writes have completed.
	if (defer && !packedCount)
	{
		pending = buffer;
		stride = uniformStride;
		curMainBuffer = buffer->buffer.get();
		return vertexBase;
	}
	pending = nullptr;
	WriteMainBuffer(packer, *buffer, uniformStride);
	if (packedCount)
	{
		// Write directly to coherent mapped memory in provoking-vertex order.
		u8 *dest = static_cast<u8 *>(buffer->MapMemory()) + vertexBase * sizeof(Vertex);
		for (u32 i = 0; i < packedCount; ++i)
			memcpy(dest + i * sizeof(Vertex), &verts[idx[indexCount + i]], sizeof(Vertex));
		buffer->UnmapMemory();
	}
	curMainBuffer = buffer->buffer.get();
	return vertexBase;
}

#ifdef __ANDROID__
// Keep primitive order and use a separate uniform record for each strip.
// A restart also resets winding and the provoking vertex at each boundary.
static void groupStrips(rend_context& ctx, std::vector<u8>& grouped)
{
	grouped.clear();
	auto& polys = ctx.global_param_tr;
	if (!settings.platform.isNaomi2() || ctx.isRTT || !config::PerStripSorting
			|| ctx.render_passes.size() != 1 || polys.size() < 128
			|| VulkanContext::Instance()->GetVendorID() != VulkanContext::VENDOR_ARM)
		return;
	auto eligible = [](const PolyParam& p) {
		return p.isNaomi2() && !p.localTriangles && !p.resident.count
				&& p.count >= 3 && p.count <= 128 && p.pcw.Gouraud && p.clipPlane == 0;
	};
	grouped.resize(polys.size());
	// Bind the full uniform array even for a short group. Leave the
	// last few records ungrouped to keep that range within the buffer.
	for (size_t i = 0; i + N2BatchSize <= polys.size(); ++i)
	{
		auto& p = polys[i];
		if (!eligible(p))
			continue;
		size_t end = i + 1;
		unsigned draws = 1;
		for (; end < polys.size() && end - i < N2BatchSize; ++end)
		{
			const auto& q = polys[end];
			// A previously merged strip leaves an unused uniform slot.
			if (!q.count && !q.resident.count)
				continue;
			if (!eligible(q) || p.texture != q.texture || p.tsp.full != q.tsp.full
					|| p.tcw.full != q.tcw.full || p.tileclip != q.tileclip || p.lightModel != q.lightModel
					|| ((p.pcw.full ^ q.pcw.full) & 0x300ce) || ((p.isp.full ^ q.isp.full) & 0xfc000000))
				break;
			++draws;
		}
		if (draws < 2)
			continue;
		const u32 start = ctx.idx.size();
		for (size_t k = i; k < end; ++k)
		{
			auto& q = polys[k];
			if (!q.count)
				continue;
			// Keep each referenced uniform live after its own draw disappears.
			grouped[k] = 1;
			if (k != i)
				ctx.idx.push_back(~0u);
			for (u32 v = q.first; v < q.first + q.count; ++v)
			{
				// Standard Vulkan only consumes the first volume.
				const u32 vertex = q.linearStrip ? v : ctx.idx[v];
				if (vertex != ~0u)
					ctx.verts[vertex].col1[0] = u8(k - i);
				ctx.idx.push_back(vertex);
			}
			q.count = 0;
		}
		p.first = start;
		p.count = ctx.idx.size() - start;
		p.linearStrip = false;
		i = end - 1;
	}
}
#endif

bool Drawer::Draw(const Texture *fogTexture, const Texture *paletteTexture)
{
	FragmentShaderUniforms fragUniforms = MakeFragmentUniforms<FragmentShaderUniforms>();
	zeroFogTable = !rendContext->isRTT && rendContext->render_passes.size() == 1
			&& fogTexture != nullptr && fogTexture->zeroFogTable;
	dithering = config::EmulateFramebuffer && rendContext->fb_W_CTRL.fb_dither && rendContext->fb_W_CTRL.fb_packmode <= 3;
	if (dithering)
	{
		switch (rendContext->fb_W_CTRL.fb_packmode)
		{
		case 0: // 0555 KRGB 16 bit
		case 3: // 1555 ARGB 16 bit
			fragUniforms.ditherDivisor[0] = fragUniforms.ditherDivisor[1] = fragUniforms.ditherDivisor[2] = 2.f;
			break;
		case 1: // 565 RGB 16 bit
			fragUniforms.ditherDivisor[0] = fragUniforms.ditherDivisor[2] = 2.f;
			fragUniforms.ditherDivisor[1] = 4.f;
			break;
		case 2: // 4444 ARGB 16 bit
			fragUniforms.ditherDivisor[0] = fragUniforms.ditherDivisor[1] = fragUniforms.ditherDivisor[2] = 1.f;
			break;
		default:
			break;
		}
		fragUniforms.ditherDivisor[3] = 1.f;
	}

	currentScissor = vk::Rect2D();

	vk::CommandBuffer cmdBuffer = BeginRenderPass();

	static const float scopeColor[4] = { 0.75f, 0.75f, 0.75f, 1.0f };
	CommandBufferDebugScope _(cmdBuffer, "Draw", scopeColor);

	if (VulkanContext::Instance()->GetVendorID() == VulkanContext::VENDOR_ARM)
		batchDisjointNaomi2(*rendContext, matrices.GetNormalMatrix());

	if (VulkanContext::Instance()->hasProvokingVertex())
	{
		// Pipelines are using VK_EXT_provoking_vertex, no need to
		// re-order vertices
	}
	else
	{
		setFirstProvokingVertex(*rendContext);
	}

	if (!rendContext->isRTT && linearTriangles(*rendContext))
		batchAdditive(*rendContext);

#ifdef __ANDROID__
	groupStrips(*rendContext, groupedStrips);
#endif
	// Upload vertex and index buffers
	VertexShaderUniforms vtxUniforms;
	vtxUniforms.ndcMat = matrices.GetNormalMatrix();

	bool stream = false;
#if defined(__ANDROID__) && !defined(VK_DEBUG)
	stream = settings.platform.isNaomi2() && shared_geometry::ordered()
			&& !rendContext->isRTT && rendContext->render_passes.size() == 1
			&& GetContext()->GetVendorID() == VulkanContext::VENDOR_ARM;
#endif
	BufferPacker packer;
	BufferData *pending = nullptr;
	size_t stride = 0;
	const u32 vertexBase = UploadMainBuffer(vtxUniforms, fragUniforms, packer, pending, stride,
			stream && splitDraw && !linearTriangles(*rendContext));

	// Update per-frame descriptor set and bind it
	descriptorSets.updateUniforms(curMainBuffer, (u32)offsets.vertexUniformOffset, (u32)offsets.fragmentUniformOffset,
			fogTexture->GetImageView(), paletteTexture->GetImageView());
	descriptorSets.bindPerFrameDescriptorSets(cmdBuffer);

	// Bind vertex and index buffers
	cmdBuffer.bindVertexBuffers(0, curMainBuffer, {0});
	cmdBuffer.bindIndexBuffer(curMainBuffer, offsets.indexOffset, vk::IndexType::eUint32);

	// Make sure to push constants even if not used
	const std::array<float, 6> pushConstants = { 0, 0, 0, 0, 0, 0 };
	cmdBuffer.pushConstants<float>(pipelineManager->GetPipelineLayout(), vk::ShaderStageFlagBits::eFragment, 0, pushConstants);

	DrawScope writer(cmdBuffer, pipelineManager->GetPipelineLayout(), stream);
	RenderPass previous_pass{};
    for (int render_pass = 0; render_pass < (int)rendContext->render_passes.size(); render_pass++)
    {
        const RenderPass& current_pass = rendContext->render_passes[render_pass];

        DEBUG_LOG(RENDERER, "Render pass %d OP %d PT %d TR %d MV %d autosort %d", render_pass + 1,
        		current_pass.op_count - previous_pass.op_count,
				current_pass.pt_count - previous_pass.pt_count,
				current_pass.tr_count - previous_pass.tr_count,
				current_pass.mvo_count - previous_pass.mvo_count, current_pass.autosort);
		DrawList(cmdBuffer, ListType_Opaque, false, rendContext->global_param_op, previous_pass.op_count, current_pass.op_count);
		DrawList(cmdBuffer, ListType_Punch_Through, false, rendContext->global_param_pt, previous_pass.pt_count, current_pass.pt_count);
		DrawModVols(cmdBuffer, previous_pass.mvo_count, current_pass.mvo_count - previous_pass.mvo_count);
		if (splitDraw && stream) {
            writer.split();
            cmdBuffer=secondaries[1];
            currentScissor=baseScissor;
            boundPipeline=nullptr;
            descriptorSets.bindPerFrameDescriptorSets(cmdBuffer);
            cmdBuffer.bindVertexBuffers(0,curMainBuffer,{0});
            cmdBuffer.bindIndexBuffer(curMainBuffer, offsets.indexOffset, vk::IndexType::eUint32);
            cmdBuffer.pushConstants<float>(pipelineManager->GetPipelineLayout(),vk::ShaderStageFlagBits::eFragment,0,pushConstants);
        }
        if (current_pass.autosort)
        {
			if (!stream && !config::PerStripSorting)
				DrawSorted(cmdBuffer, rendContext->sortedTriangles, previous_pass.sorted_tr_count, current_pass.sorted_tr_count, render_pass + 1 < (int)rendContext->render_passes.size(), vertexBase);
			else
				DrawList(cmdBuffer, ListType_Translucent, true, rendContext->global_param_tr, previous_pass.tr_count, current_pass.tr_count);
        }
		else
			DrawList(cmdBuffer, ListType_Translucent, false, rendContext->global_param_tr, previous_pass.tr_count, current_pass.tr_count);
		previous_pass = current_pass;
    }
    if (splitDraw) {
        if (pending != nullptr)
            WriteMainBuffer(packer, *pending, stride);
        writer.join();
        for(auto cb:secondaries) cb.end();
        currentCommandBuffer.executeCommands(stream?2:1,secondaries);

    }
    curMainBuffer = nullptr;

    return !rendContext->isRTT;
}

void TextureDrawer::Init(SamplerManager *samplerManager, ShaderManager *shaderManager, TextureCache *textureCache)
{
	if (!rttPipelineManager)
		rttPipelineManager = std::make_unique<RttPipelineManager>();
	rttPipelineManager->Init(shaderManager);
	Drawer::Init(samplerManager, rttPipelineManager.get());

	this->textureCache = textureCache;
}

void TextureDrawer::prepareTarget(rend_context& ctx)
{
	// Resolve guest memory protection before signaling the emulation thread.
	int w, h;
	getPvrFramebufferSize(ctx, w, h);
	texture = textureCache->getRTTexture(ctx.fb_W_SOF1 & VRAM_MASK, ctx.fb_W_CTRL.fb_packmode, w, h);
	texture->dirty = 0;
	texture->unprotectVRam();
	prepared = true;
}

vk::CommandBuffer TextureDrawer::BeginRenderPass()
{
	DEBUG_LOG(RENDERER, "RenderToTexture packmode=%d stride=%d - %d x %d @ %06x", rendContext->fb_W_CTRL.fb_packmode, rendContext->fb_W_LINESTRIDE * 8,
			rendContext->fbClip.size.x, rendContext->fbClip.size.y, rendContext->fb_W_SOF1 & VRAM_MASK);

	textureAddr = rendContext->fb_W_SOF1 & VRAM_MASK;
	u32 width = rendContext->framebufferWidth;
	u32 height = rendContext->framebufferHeight;
	matrices.CalcMatrices(rendContext, width, height);

	rttPipelineManager->CheckSettingsChange();
	VulkanContext *context = GetContext();
	vk::Device device = context->GetDevice();

	NewImage();
	vk::CommandBuffer commandBuffer = commandPool->Allocate(true);
	commandBuffer.begin(vk::CommandBufferBeginInfo(vk::CommandBufferUsageFlagBits::eOneTimeSubmit));

	if (!depthAttachment || width > depthAttachment->getExtent().width || height > depthAttachment->getExtent().height)
	{
		if (!depthAttachment)
			depthAttachment = std::make_unique<FramebufferAttachment>(context->GetPhysicalDevice(), device);
		else
			GetContext()->WaitIdle();
		depthAttachment->Init(width, height, GetContext()->GetDepthFormat(),
				vk::ImageUsageFlagBits::eDepthStencilAttachment | vk::ImageUsageFlagBits::eTransientAttachment,
				"RTT DEPTH ATTACHMENT");
		setImageLayout(commandBuffer, depthAttachment->GetImage(), GetContext()->GetDepthFormat(),
				1, vk::ImageLayout::eUndefined, vk::ImageLayout::eDepthStencilAttachmentOptimal);
	}
	vk::Image colorImage;
	vk::ImageView colorImageView;
	vk::ImageLayout colorImageCurrentLayout;

	if (!config::RenderToTextureBuffer)
	{
		int wpo2, hpo2;
		getPvrFramebufferSize(*rendContext, wpo2, hpo2);
		if (!prepared)
			texture = textureCache->getRTTexture(textureAddr, rendContext->fb_W_CTRL.fb_packmode, wpo2, hpo2);
		if (textureCache->IsInFlight(texture, false))
		{
			texture->readOnlyImageView = *texture->imageView;
			texture->deferDeleteResource(commandPool);
		}
		textureCache->SetInFlight(texture);

		constexpr vk::ImageUsageFlags imageUsage = vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eSampled;
		if (!texture->image || texture->format != vk::Format::eR8G8B8A8Unorm
				|| texture->extent.width != width || texture->extent.height != height
				|| (texture->usageFlags & imageUsage) != imageUsage)
		{
			texture->extent = vk::Extent2D(width, height);
			texture->format = vk::Format::eR8G8B8A8Unorm;
			texture->needsStaging = true;
			texture->CreateImage(vk::ImageTiling::eOptimal, imageUsage,
					vk::ImageLayout::eUndefined, vk::ImageAspectFlagBits::eColor);
			colorImageCurrentLayout = vk::ImageLayout::eUndefined;
		}
		else
		{
			colorImageCurrentLayout = vk::ImageLayout::eShaderReadOnlyOptimal;
		}
		colorImage = *texture->image;
		colorImageView = texture->GetImageView();
	}
	else
	{
		if (!colorAttachment || width > colorAttachment->getExtent().width || height > colorAttachment->getExtent().height)
		{
			if (!colorAttachment)
				colorAttachment = std::make_unique<FramebufferAttachment>(context->GetPhysicalDevice(), device);
			else
				GetContext()->WaitIdle();
			colorAttachment->Init(width, height, vk::Format::eR8G8B8A8Unorm,
					vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eTransferSrc,
					"RTT COLOR ATTACHMENT");
			colorImageCurrentLayout = vk::ImageLayout::eUndefined;
		}
		else
			colorImageCurrentLayout = vk::ImageLayout::eTransferSrcOptimal;
		colorImage = colorAttachment->GetImage();
		colorImageView = colorAttachment->GetImageView();
	}
	this->width = width;
	this->height = height;

	setImageLayout(commandBuffer, colorImage, vk::Format::eR8G8B8A8Unorm, 1, colorImageCurrentLayout, vk::ImageLayout::eColorAttachmentOptimal);

	std::array<vk::ImageView, 2> imageViews = {
		colorImageView,
		depthAttachment->GetImageView(),
	};
	framebuffers.resize(GetContext()->GetSwapChainSize());
	framebuffers[GetCurrentImage()] = device.createFramebufferUnique(vk::FramebufferCreateInfo(vk::FramebufferCreateFlags(),
			rttPipelineManager->GetRenderPass(), imageViews, width, height, 1));

	const std::array<vk::ClearValue, 2> clear_colors = { vk::ClearColorValue(std::array<float, 4> { 0.f, 0.f, 0.f, 1.f }), vk::ClearDepthStencilValue { 0.f, 0 } };
	commandBuffer.beginRenderPass(vk::RenderPassBeginInfo(rttPipelineManager->GetRenderPass(),	*framebuffers[GetCurrentImage()],
			vk::Rect2D( { 0, 0 }, { width, height }), clear_colors), vk::SubpassContents::eInline);
	commandBuffer.setViewport(0, vk::Viewport(0.0f, 0.0f, (float)width, (float)height, 1.0f, 0.0f));
	Rect scissor = matrices.getBaseScissor();
	baseScissor = vk::Rect2D(vk::Offset2D(scissor.origin.x, scissor.origin.y), vk::Extent2D(scissor.size.x, scissor.size.y));
	commandBuffer.setScissor(0, baseScissor);
	currentCommandBuffer = commandBuffer;

	return commandBuffer;
}

void TextureDrawer::EndRenderPass()
{
	currentCommandBuffer.endRenderPass();

	u32 fbw = rendContext->framebufferWidth;
	u32 fbh = rendContext->framebufferHeight;

	if (config::RenderToTextureBuffer)
	{
		vk::BufferImageCopy copyRegion(0, fbw, fbh,
				vk::ImageSubresourceLayers(vk::ImageAspectFlagBits::eColor, 0, 0, 1), vk::Offset3D(0, 0, 0),
				vk::Extent3D(fbw, fbh, 1));
		currentCommandBuffer.copyImageToBuffer(colorAttachment->GetImage(), vk::ImageLayout::eTransferSrcOptimal,
				*colorAttachment->GetBufferData()->buffer, copyRegion);

		vk::BufferMemoryBarrier bufferMemoryBarrier(
				vk::AccessFlagBits::eTransferWrite,
				vk::AccessFlagBits::eHostRead,
				vk::QueueFamilyIgnored,
				vk::QueueFamilyIgnored,
				*colorAttachment->GetBufferData()->buffer,
				0,
				vk::WholeSize);
		currentCommandBuffer.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
						vk::PipelineStageFlagBits::eHost, {}, nullptr, bufferMemoryBarrier, nullptr);
	}
	currentCommandBuffer.end();

	currentCommandBuffer = nullptr;

	if (config::RenderToTextureBuffer)
	{
		commandPool->EndFrameAndWait();

		u16 *dst = (u16 *)&vram[textureAddr];

#ifdef __ANDROID__
		// The transfer barrier and frame fence above make the staging buffer
		// readable. Keep it mapped until the synchronous writeback completes.
		const auto& readback = *colorAttachment->GetBufferData();
		verify(u64(fbw) * fbh * 4 <= readback.bufferSize);
		struct ReadMapping
		{
			const BufferData& buffer;
			const u8 *data;
			~ReadMapping() { buffer.UnmapMemory(); }
		} src{readback, static_cast<const u8 *>(readback.MapMemory())};
		WriteTextureToVRam(fbw, fbh, src.data, dst, rendContext->fb_W_CTRL, rendContext->fb_W_LINESTRIDE * 8, rendContext->fbClip);
#else
		PixelBuffer<u32> tmpBuf;
		tmpBuf.init(fbw, fbh);
		colorAttachment->GetBufferData()->download(fbw * fbh * 4, tmpBuf.data());
		WriteTextureToVRam(fbw, fbh, (u8 *)tmpBuf.data(), dst, rendContext->fb_W_CTRL, rendContext->fb_W_LINESTRIDE * 8, rendContext->fbClip);
#endif
	}
	else
	{
		commandPool->EndFrame();
		//memset(&vram[fb_rtt.TexAddr << 3], '\0', size);

		if (!prepared)
		{
			texture->dirty = 0;
			texture->unprotectVRam();
		}
		prepared = false;
	}
	Drawer::EndRenderPass();
}

void ScreenDrawer::Init(SamplerManager *samplerManager, ShaderManager *shaderManager, const vk::Extent2D& viewport)
{
	emulateFramebuffer = config::EmulateFramebuffer;
	this->shaderManager = shaderManager;
	if (this->viewport != viewport)
	{
		if (!framebuffers.empty()) {
			verify(commandPool != nullptr);
			commandPool->addToFlight(new Deleter(std::move(framebuffers)));
		}
		if (!colorAttachments.empty())
			commandPool->addToFlight(new Deleter(std::move(colorAttachments)));
		if (depthAttachment)
			commandPool->addToFlight(new Deleter(depthAttachment.release()));
		transitionNeeded.clear();
		clearNeeded.clear();
	}
	this->viewport = viewport;
	if (!depthAttachment)
	{
		depthAttachment = std::make_unique<FramebufferAttachment>(
				GetContext()->GetPhysicalDevice(), GetContext()->GetDevice());
		depthAttachment->Init(viewport.width, viewport.height, GetContext()->GetDepthFormat(),
				vk::ImageUsageFlagBits::eDepthStencilAttachment | vk::ImageUsageFlagBits::eTransientAttachment,
				"DEPTH ATTACHMENT");
	}

	if (!renderPassLoad)
	{
		std::array<vk::AttachmentDescription, 2> attachmentDescriptions = {
				// Color attachment
				vk::AttachmentDescription(vk::AttachmentDescriptionFlags(), vk::Format::eR8G8B8A8Unorm, vk::SampleCountFlagBits::e1,
						vk::AttachmentLoadOp::eLoad, vk::AttachmentStoreOp::eStore,
						vk::AttachmentLoadOp::eDontCare, vk::AttachmentStoreOp::eDontCare,
						config::EmulateFramebuffer ? vk::ImageLayout::eTransferSrcOptimal : vk::ImageLayout::eShaderReadOnlyOptimal,
						config::EmulateFramebuffer ? vk::ImageLayout::eTransferSrcOptimal : vk::ImageLayout::eShaderReadOnlyOptimal),
				// Depth attachment
				vk::AttachmentDescription(vk::AttachmentDescriptionFlags(), GetContext()->GetDepthFormat(), vk::SampleCountFlagBits::e1,
						vk::AttachmentLoadOp::eClear, vk::AttachmentStoreOp::eDontCare,
						vk::AttachmentLoadOp::eClear, vk::AttachmentStoreOp::eDontCare,
						vk::ImageLayout::eUndefined, vk::ImageLayout::eDepthStencilAttachmentOptimal),
		};
		vk::AttachmentReference colorReference(0, vk::ImageLayout::eColorAttachmentOptimal);
		vk::AttachmentReference depthReference(1, vk::ImageLayout::eDepthStencilAttachmentOptimal);

		vk::SubpassDescription subpass(vk::SubpassDescriptionFlags(), vk::PipelineBindPoint::eGraphics,
						nullptr,
						colorReference,
						nullptr,
						&depthReference);

		vk::SubpassDependency dependency(0, vk::SubpassExternal, vk::PipelineStageFlagBits::eColorAttachmentOutput, vk::PipelineStageFlagBits::eFragmentShader,
				vk::AccessFlagBits::eColorAttachmentWrite, vk::AccessFlagBits::eShaderRead,vk::DependencyFlagBits::eByRegion);

		renderPassLoad = GetContext()->GetDevice().createRenderPassUnique(vk::RenderPassCreateInfo(vk::RenderPassCreateFlags(),
				attachmentDescriptions,
				subpass,
				dependency));

		attachmentDescriptions[0].loadOp = vk::AttachmentLoadOp::eClear;
		renderPassClear = GetContext()->GetDevice().createRenderPassUnique(vk::RenderPassCreateInfo(vk::RenderPassCreateFlags(),
				attachmentDescriptions,
				subpass,
				dependency));
	}
	size_t size = GetSwapChainSize();
	if (colorAttachments.size() > size)
	{
		colorAttachments.resize(size);
		framebuffers.resize(size);
		transitionNeeded.resize(size);
		clearNeeded.resize(size);
	}
	else
	{
		std::array<vk::ImageView, 2> attachments = {
				nullptr,
				depthAttachment->GetImageView(),
		};
		while (colorAttachments.size() < size)
		{
			colorAttachments.push_back(std::make_unique<FramebufferAttachment>(
					GetContext()->GetPhysicalDevice(), GetContext()->GetDevice()));
			vk::ImageUsageFlags usage = vk::ImageUsageFlagBits::eColorAttachment;
			if (config::EmulateFramebuffer)
				usage |= vk::ImageUsageFlagBits::eTransferSrc;
			else
				usage |= vk::ImageUsageFlagBits::eSampled;
			colorAttachments.back()->Init(viewport.width, viewport.height, vk::Format::eR8G8B8A8Unorm, usage,
					"COLOR ATTACHMENT " + std::to_string(colorAttachments.size() - 1));
			attachments[0] = colorAttachments.back()->GetImageView();
			vk::FramebufferCreateInfo createInfo(vk::FramebufferCreateFlags(), *renderPassLoad,
					attachments, viewport.width, viewport.height, 1);
			framebuffers.push_back(GetContext()->GetDevice().createFramebufferUnique(createInfo));
			transitionNeeded.push_back(true);
			clearNeeded.push_back(true);
		}
	}
	frameRendered = false;

	if (!screenPipelineManager)
		screenPipelineManager = std::make_unique<PipelineManager>();
	screenPipelineManager->Init(shaderManager, *renderPassLoad);
	Drawer::Init(samplerManager, screenPipelineManager.get());
}

vk::CommandBuffer ScreenDrawer::BeginRenderPass()
{
	if (!renderPassStarted)
	{
		NewImage();
#ifdef __ANDROID__
		// Also cover renderer changes and render pass recreation.
		screenPipelineManager->warmCabinetPipelines();
#endif
		frameRendered = false;
		vk::CommandBuffer commandBuffer = commandPool->Allocate(true);
		commandBuffer.begin(vk::CommandBufferBeginInfo(vk::CommandBufferUsageFlagBits::eOneTimeSubmit));

		if (transitionNeeded[GetCurrentImage()])
		{
			setImageLayout(commandBuffer, colorAttachments[GetCurrentImage()]->GetImage(), vk::Format::eR8G8B8A8Unorm,
					1, vk::ImageLayout::eUndefined,
					emulateFramebuffer ? vk::ImageLayout::eTransferSrcOptimal : vk::ImageLayout::eShaderReadOnlyOptimal);
			transitionNeeded[GetCurrentImage()] = false;
		}

		vk::RenderPass renderPass = clearNeeded[GetCurrentImage()] || rendContext->clearFramebuffer ? *renderPassClear : *renderPassLoad;
		clearNeeded[GetCurrentImage()] = false;
        splitPass=nullptr;
#if defined(__ANDROID__) && !defined(VK_DEBUG)
        if (!emulateFramebuffer && settings.platform.isNaomi2() && shared_geometry::ordered()
             && !rendContext->isRTT && rendContext->render_passes.size()==1
             && GetContext()->GetVendorID()==VulkanContext::VENDOR_ARM)
            splitPass=renderPass;
#endif
		const std::array<vk::ClearValue, 2> clear_colors = { vk::ClearColorValue(std::array<float, 4> { 0.f, 0.f, 0.f, 1.f }), vk::ClearDepthStencilValue { 0.f, 0 } };
		commandBuffer.beginRenderPass(vk::RenderPassBeginInfo(renderPass, *framebuffers[GetCurrentImage()],
				vk::Rect2D( { 0, 0 }, viewport), clear_colors), splitPass ? vk::SubpassContents::eSecondaryCommandBuffers : vk::SubpassContents::eInline);
		currentCommandBuffer = commandBuffer;
		renderPassStarted = true;
	}
	splitDraw=bool(splitPass);
    const vk::Viewport area(0.f,0.f,float(viewport.width),float(viewport.height),1.f,0.f);
    if(splitDraw) {
        const vk::CommandBufferInheritanceInfo inheritance(splitPass,0,*framebuffers[GetCurrentImage()]);
        for(auto& cb:secondaries) {
            cb = commandPool->AllocateSecondary();
            cb.begin(vk::CommandBufferBeginInfo(vk::CommandBufferUsageFlagBits::eOneTimeSubmit | vk::CommandBufferUsageFlagBits::eRenderPassContinue,&inheritance));
            cb.setViewport(0,area);
        }
    } else currentCommandBuffer.setViewport(0,area);

	matrices.CalcMatrices(rendContext, viewport.width, viewport.height);

	SetBaseScissor(viewport);
	if(splitDraw) {
        for(auto cb:secondaries) cb.setScissor(0,baseScissor);
        return secondaries[0];
    }
    currentCommandBuffer.setScissor(0, baseScissor);

	return currentCommandBuffer;
}

void ScreenDrawer::EndRenderPass()
{
	if (!renderPassStarted)
		return;
	currentCommandBuffer.endRenderPass();
	if (emulateFramebuffer)
	{
		scaleAndWriteFramebuffer(currentCommandBuffer, colorAttachments[GetCurrentImage()].get());
	}
	else
	{
		currentCommandBuffer.end();
		commandPool->EndFrame();
		aspectRatio = getOutputFramebufferAspectRatio();
	}
	currentCommandBuffer = nullptr;
	Drawer::EndRenderPass();
	frameRendered = true;
}
