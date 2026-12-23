#include "vkapriltag/gpu/GpuRefiner.h"

#include <algorithm>
#include <cstring>
#include <string>
#include <utility>

#include "vkapriltag/common/Options.h"
#include "vkapriltag/gpu/GpuDetector.h"
#include "vkapriltag/vk/EmbeddedShaders.h"
#include "vkapriltag/vk/Shader.h"

namespace apriltag_vulkan {

namespace {

using vk::CheckVk;

struct QuadIn {
  float p[4][2];
  float reversed, pad;
};

struct Push {
  int32_t width, height, decimation, cells, base;
};

vk::ShaderSource RefineShader(const char *name) {
  if (const vk::EmbeddedShader *embedded = vk::FindEmbeddedShader(name)) {
    return vk::ShaderSource(embedded->code, embedded->bytes, name);
  }
  return vk::ShaderSource(std::string(SHADER_DIR) + "/" + name + ".comp.spv");
}

void ComputeBarrier(VkCommandBuffer cmd, VkPipelineStageFlags to, VkAccessFlags access) {
  VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, access};
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, to, 0, 1, &barrier, 0, nullptr, 0, nullptr);
}

}  // namespace

std::shared_ptr<GpuRefiner> GpuRefiner::Create(const vk::Context &ctx, const vk::Lane &lane, const DetectorConfig &config) {
  if (!Options::FromEnvironment().Bool("APRILTAG_VK_GPU_REFINE", false)) return nullptr;
  VkFormatProperties format;
  vkGetPhysicalDeviceFormatProperties(ctx.physical_device(), VK_FORMAT_R8_UNORM, &format);
  const bool filterable = (format.linearTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) != 0;
  // The shaders hold borders of 4 to 8 cells and windows of at most 15 pixel differences.
  const bool fits = config.tag_width >= 4 && config.tag_width <= 8 && config.decimation <= 3;
  if (!filterable || !fits || !ctx.caps().unified_memory || !ctx.caps().has_subgroup_arithmetic) return nullptr;
  std::shared_ptr<GpuRefiner> refiner(new GpuRefiner(ctx, lane, config));
  const bool mapped = refiner->lane_ != nullptr && refiner->texels_ != nullptr && refiner->results_.host_visible() &&
                      refiner->results_.coherent() && refiner->quads_.host_visible();
  return mapped ? refiner : nullptr;
}

GpuRefiner::GpuRefiner(const vk::Context &ctx, const vk::Lane &lane, const DetectorConfig &config)
    : ctx_(ctx), lane_(ctx.CreateSiblingLane(lane)), width_(config.width), height_(config.height),
      quads_(ctx, kMaxQuads * sizeof(QuadIn), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, vk::MemoryKind::DeviceLocalMapped),
      sides_(ctx, kMaxQuads * 4 * 32, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, vk::MemoryKind::DeviceLocal),
      results_(ctx, kMaxQuads * sizeof(GpuRefined), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, vk::MemoryKind::DeviceLocalMapped) {
  try {
    CreateImage();
    if (texels_ != nullptr) CreatePipelines();
  } catch (...) {
    Destroy();
    throw;
  }
}

GpuRefiner::~GpuRefiner() { Destroy(); }

void GpuRefiner::Destroy() {
  const VkDevice dev = ctx_.device();
  if (lane_ != nullptr) lane_->WaitIdle();
  for (Batch &b : batches_) vkDestroyEvent(dev, b.event, nullptr);
  vkDestroyPipeline(dev, sides_pl_, nullptr);
  vkDestroyPipeline(dev, clip_pl_, nullptr);
  vkDestroyPipelineLayout(dev, layout_, nullptr);
  vkDestroyDescriptorPool(dev, pool_, nullptr);
  vkDestroyDescriptorSetLayout(dev, set_layout_, nullptr);
  vkDestroySampler(dev, sampler_, nullptr);
  vkDestroyImageView(dev, view_, nullptr);
  vkDestroyImage(dev, image_, nullptr);
  vkFreeMemory(dev, image_memory_, nullptr);
}

void GpuRefiner::CreateImage() {
  const VkDevice dev = ctx_.device();
  VkImageCreateInfo info{};
  info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
  info.imageType = VK_IMAGE_TYPE_2D;
  info.format = VK_FORMAT_R8_UNORM;
  info.extent = {width_, height_, 1};
  info.mipLevels = info.arrayLayers = 1;
  info.samples = VK_SAMPLE_COUNT_1_BIT;
  info.tiling = VK_IMAGE_TILING_LINEAR;
  info.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
  info.initialLayout = VK_IMAGE_LAYOUT_PREINITIALIZED;
  CheckVk(vkCreateImage(dev, &info, nullptr, &image_), "vkCreateImage");
  VkMemoryRequirements reqs;
  vkGetImageMemoryRequirements(dev, image_, &reqs);
  const VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
  const uint32_t type = ctx_.FindMemoryType(reqs.memoryTypeBits, host, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  if (type == UINT32_MAX) return;
  VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, reqs.size, type};
  CheckVk(vkAllocateMemory(dev, &alloc, nullptr, &image_memory_), "vkAllocateMemory (refiner image)");
  CheckVk(vkBindImageMemory(dev, image_, image_memory_, 0), "vkBindImageMemory");
  const VkImageSubresource sub{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0};
  VkSubresourceLayout layout;
  vkGetImageSubresourceLayout(dev, image_, &sub, &layout);
  void *mapped = nullptr;
  CheckVk(vkMapMemory(dev, image_memory_, 0, VK_WHOLE_SIZE, 0, &mapped), "vkMapMemory (refiner image)");
  texels_ = static_cast<uint8_t *>(mapped) + layout.offset;
  row_pitch_ = layout.rowPitch;
  VkImageViewCreateInfo view{};
  view.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
  view.image = image_;
  view.viewType = VK_IMAGE_VIEW_TYPE_2D;
  view.format = info.format;
  view.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  CheckVk(vkCreateImageView(dev, &view, nullptr, &view_), "vkCreateImageView");
}

void GpuRefiner::CreatePipelines() {
  const VkDevice dev = ctx_.device();
  VkSamplerCreateInfo sampler{};
  sampler.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
  sampler.magFilter = sampler.minFilter = VK_FILTER_LINEAR;
  sampler.addressModeU = sampler.addressModeV = sampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  sampler.unnormalizedCoordinates = VK_TRUE;
  CheckVk(vkCreateSampler(dev, &sampler, nullptr, &sampler_), "vkCreateSampler");

  VkDescriptorSetLayoutBinding bindings[4];
  for (uint32_t k = 0; k < 4; ++k) {
    bindings[k] = {k, k == 3 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                   VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
  }
  const VkDescriptorSetLayoutCreateInfo set_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 4, bindings};
  CheckVk(vkCreateDescriptorSetLayout(dev, &set_info, nullptr, &set_layout_), "vkCreateDescriptorSetLayout");
  const VkDescriptorPoolSize sizes[2] = {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3}, {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1}};
  const VkDescriptorPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 2, sizes};
  CheckVk(vkCreateDescriptorPool(dev, &pool_info, nullptr, &pool_), "vkCreateDescriptorPool");
  const VkDescriptorSetAllocateInfo set_alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, pool_, 1, &set_layout_};
  CheckVk(vkAllocateDescriptorSets(dev, &set_alloc, &set_), "vkAllocateDescriptorSets");
  const VkDescriptorBufferInfo buffers[3] = {
      {quads_.get(), 0, VK_WHOLE_SIZE}, {sides_.get(), 0, VK_WHOLE_SIZE}, {results_.get(), 0, VK_WHOLE_SIZE}};
  const VkDescriptorImageInfo image{sampler_, view_, VK_IMAGE_LAYOUT_GENERAL};
  VkWriteDescriptorSet writes[4];
  for (uint32_t k = 0; k < 4; ++k) {
    writes[k] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set_, k, 0, 1, bindings[k].descriptorType,
                 k == 3 ? &image : nullptr, k == 3 ? nullptr : &buffers[k], nullptr};
  }
  vkUpdateDescriptorSets(dev, 4, writes, 0, nullptr);

  const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push)};
  const VkPipelineLayoutCreateInfo layout{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &set_layout_, 1, &push};
  CheckVk(vkCreatePipelineLayout(dev, &layout, nullptr, &layout_), "vkCreatePipelineLayout");
  auto pipeline = [&](const char *name) {
    const vk::Shader shader(dev, RefineShader(name));
    VkComputePipelineCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    info.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, shader.module(), "main", nullptr};
    info.layout = layout_;
    VkPipeline p = VK_NULL_HANDLE;
    CheckVk(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &info, nullptr, &p), "vkCreateComputePipelines");
    return p;
  };
  sides_pl_ = pipeline("refine_sides");
  clip_pl_ = pipeline("refine_clip");
  for (Batch &b : batches_) {
    const VkEventCreateInfo info{VK_STRUCTURE_TYPE_EVENT_CREATE_INFO, nullptr, 0};
    CheckVk(vkCreateEvent(dev, &info, nullptr, &b.event), "vkCreateEvent");
  }
}

void GpuRefiner::Upload(const uint8_t *grey) {
  frame_ = nullptr;
  if (!crowded_) return;
  lane_->WaitIdle();  // the last frame's batches may still read the image
  for (uint32_t y = 0; y < height_; ++y) std::memcpy(texels_ + y * row_pitch_, grey + size_t(y) * width_, width_);
  frame_ = grey;
}

bool GpuRefiner::Start(const std::vector<DetectedQuad> &quads, const Image &image, int decimation, int width_at_border,
                       bool reversed_border) {
  crowded_ = quads.size() >= kMinQuads;
  const uint8_t *frame = std::exchange(frame_, nullptr);
  batch_count_ = 0;
  if (!crowded_ || frame == nullptr || frame != image.data || image.width != int32_t(width_) || image.height != int32_t(height_) ||
      image.stride != image.width || width_at_border < 4 || width_at_border > 8 || decimation > 3) {
    return false;
  }
  VkCommandBuffer cmd = lane_->BeginCommands();
  lane_->WaitIdle();
  const size_t n = quads.size(), given = std::min<size_t>(kMaxQuads, size_t(kShare * float(n)));
  first_ = n - given;
  auto *in = static_cast<QuadIn *>(quads_.mapped());
  for (size_t i = 0; i < given; ++i) {
    QuadIn q{};
    for (int k = 0; k < 8; ++k) q.p[k / 2][k % 2] = static_cast<float>(quads[first_ + i].p[k / 2][k % 2]);
    q.reversed = reversed_border ? 1.0f : 0.0f;
    in[i] = q;
  }
  if (!image_ready_) {
    VkImageMemoryBarrier b{};
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    b.oldLayout = VK_IMAGE_LAYOUT_PREINITIALIZED;
    b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = image_;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
    image_ready_ = true;
  }
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout_, 0, 1, &set_, 0, nullptr);
  const size_t size = std::max<size_t>(kBatchQuads, (given + kMaxBatches - 1) / kMaxBatches);
  for (size_t end = given; end > 0; ++batch_count_) {
    Batch &b = batches_[batch_count_];
    b.end = end;
    b.begin = end > size ? end - size : 0;
    b.done.store(false, std::memory_order_relaxed);
    CheckVk(vkResetEvent(ctx_.device(), b.event), "vkResetEvent");
    const Push push{int32_t(width_), int32_t(height_), decimation, width_at_border, int32_t(b.begin)};
    const uint32_t count = uint32_t(b.end - b.begin);
    vkCmdPushConstants(cmd, layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sides_pl_);
    vkCmdDispatch(cmd, 4 * count, 1, 1);
    ComputeBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, clip_pl_);
    vkCmdDispatch(cmd, count, 1, 1);
    ComputeBarrier(cmd, VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_HOST_READ_BIT);
    vkCmdSetEvent(cmd, b.event, VK_PIPELINE_STAGE_TRANSFER_BIT);
    end = b.begin;
  }
  lane_->Submit(cmd);
  return true;
}

const GpuRefined *GpuRefiner::Result(size_t i) const {
  if (i < first_) return nullptr;
  const size_t k = i - first_;
  for (uint32_t n = 0; n < batch_count_; ++n) {
    const Batch &b = batches_[n];
    if (k < b.begin || k >= b.end) continue;
    if (!b.done.load(std::memory_order_acquire)) {
      if (vkGetEventStatus(ctx_.device(), b.event) != VK_EVENT_SET) return nullptr;
      b.done.store(true, std::memory_order_release);
    }
    return static_cast<const GpuRefined *>(results_.mapped()) + k;
  }
  return nullptr;
}

}  // namespace apriltag_vulkan
