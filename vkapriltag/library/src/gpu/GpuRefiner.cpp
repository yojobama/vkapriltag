#include "vkapriltag/gpu/GpuRefiner.h"

#include <algorithm>
#include <cstring>
#include <string>
#include <utility>

#include "vkapriltag/gpu/GpuDetector.h"
#include "vkapriltag/vk/EmbeddedShaders.h"
#include "vkapriltag/vk/Shader.h"

namespace vkat {

namespace {

using vk::CheckVk;

struct QuadIn {
  float p[4][2];
  float Reversed, Pad;
};

struct Push {
  int32_t Width, Height, Decimation, Cells, Base;
};

// Returns a shader, embedded in the binary or else from SHADER_DIR.
// pName: the shader's name without extension.
vk::ShaderSource RefineShader(const char *pName) {
  if (const vk::EmbeddedShader *pEmbedded = vk::FindEmbeddedShader(pName)) {
    return vk::ShaderSource(pEmbedded->pCode, pEmbedded->Bytes, pName);
  }
  return vk::ShaderSource(std::string(SHADER_DIR) + "/" + pName + ".comp.spv");
}

// Records a memory barrier that makes compute shader writes visible.
// Cmd: the command buffer being recorded.
// to: the stages that wait.
// Access: the accesses that see the writes.
void ComputeBarrier(VkCommandBuffer Cmd, VkPipelineStageFlags to, VkAccessFlags Access) {
  VkMemoryBarrier Barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, Access};
  vkCmdPipelineBarrier(Cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, to, 0, 1, &Barrier, 0, nullptr, 0, nullptr);
}

}  // namespace

std::shared_ptr<GpuRefiner> GpuRefiner::Create(const vk::Context &Ctx, const vk::Lane &QueueLane, const DetectorConfig &Config) {
  if (!Config.GpuRefine) return nullptr;
  VkFormatProperties Format;
  vkGetPhysicalDeviceFormatProperties(Ctx.GetPhysicalDevice(), VK_FORMAT_R8_UNORM, &Format);
  const bool Filterable = (Format.linearTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) != 0;
  // The shaders hold borders of 4 to 8 cells and windows of at most 15 pixel differences.
  const bool Fits = Config.TagWidth >= 4 && Config.TagWidth <= 8 && Config.Decimation <= 3;
  if (!Filterable || !Fits || !Ctx.GetCaps().UnifiedMemory || !Ctx.GetCaps().HasSubgroupArithmetic || Ctx.GetCaps().SubgroupSize < 8) return nullptr;
  std::shared_ptr<GpuRefiner> pRefiner(new GpuRefiner(Ctx, QueueLane, Config));
  const bool Mapped = pRefiner->m_pLane != nullptr && pRefiner->m_pTexels != nullptr && pRefiner->m_Results.IsHostVisible() &&
                      pRefiner->m_Results.IsCoherent() && pRefiner->m_Quads.IsHostVisible();
  return Mapped ? pRefiner : nullptr;
}

GpuRefiner::GpuRefiner(const vk::Context &Ctx, const vk::Lane &QueueLane, const DetectorConfig &Config)
    : m_Context(Ctx), m_pLane(Ctx.CreateSiblingLane(QueueLane)), m_Width(Config.Width), m_Height(Config.Height),
      m_Quads(Ctx, kMaxQuads * sizeof(QuadIn), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, vk::MemoryKind::kDeviceLocalMapped),
      m_Sides(Ctx, kMaxQuads * 4 * 32, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, vk::MemoryKind::kDeviceLocal),
      m_Results(Ctx, kMaxQuads * sizeof(GpuRefined), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, vk::MemoryKind::kDeviceLocalMapped) {
  try {
    CreateImage();
    if (m_pTexels != nullptr) CreatePipelines();
  } catch (...) {
    Destroy();
    throw;
  }
}

GpuRefiner::~GpuRefiner() { Destroy(); }

void GpuRefiner::Destroy() {
  const VkDevice Dev = m_Context.GetDevice();
  if (m_pLane != nullptr) m_pLane->WaitIdle();
  for (Batch &b : m_Batches) vkDestroyEvent(Dev, b.Event, nullptr);
  vkDestroyPipeline(Dev, m_SidesPl, nullptr);
  vkDestroyPipeline(Dev, m_ClipPl, nullptr);
  vkDestroyPipelineLayout(Dev, m_Layout, nullptr);
  vkDestroyDescriptorPool(Dev, m_Pool, nullptr);
  vkDestroyDescriptorSetLayout(Dev, m_SetLayout, nullptr);
  vkDestroySampler(Dev, m_Sampler, nullptr);
  vkDestroyImageView(Dev, m_View, nullptr);
  vkDestroyImage(Dev, m_Image, nullptr);
  vkFreeMemory(Dev, m_ImageMemory, nullptr);
}

void GpuRefiner::CreateImage() {
  const VkDevice Dev = m_Context.GetDevice();
  VkImageCreateInfo Info{};
  Info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
  Info.imageType = VK_IMAGE_TYPE_2D;
  Info.format = VK_FORMAT_R8_UNORM;
  Info.extent = {m_Width, m_Height, 1};
  Info.mipLevels = Info.arrayLayers = 1;
  Info.samples = VK_SAMPLE_COUNT_1_BIT;
  Info.tiling = VK_IMAGE_TILING_LINEAR;
  Info.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
  Info.initialLayout = VK_IMAGE_LAYOUT_PREINITIALIZED;
  CheckVk(vkCreateImage(Dev, &Info, nullptr, &m_Image), "vkCreateImage");
  VkMemoryRequirements Reqs;
  vkGetImageMemoryRequirements(Dev, m_Image, &Reqs);
  const VkMemoryPropertyFlags Host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
  const uint32_t Type = m_Context.FindMemoryType(Reqs.memoryTypeBits, Host, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  if (Type == UINT32_MAX) return;
  VkMemoryAllocateInfo Alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, Reqs.size, Type};
  CheckVk(vkAllocateMemory(Dev, &Alloc, nullptr, &m_ImageMemory), "vkAllocateMemory (refiner image)");
  CheckVk(vkBindImageMemory(Dev, m_Image, m_ImageMemory, 0), "vkBindImageMemory");
  const VkImageSubresource Sub{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0};
  VkSubresourceLayout Layout;
  vkGetImageSubresourceLayout(Dev, m_Image, &Sub, &Layout);
  void *pMapped = nullptr;
  CheckVk(vkMapMemory(Dev, m_ImageMemory, 0, VK_WHOLE_SIZE, 0, &pMapped), "vkMapMemory (refiner image)");
  m_pTexels = static_cast<uint8_t *>(pMapped) + Layout.offset;
  m_RowPitch = Layout.rowPitch;
  VkImageViewCreateInfo View{};
  View.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
  View.image = m_Image;
  View.viewType = VK_IMAGE_VIEW_TYPE_2D;
  View.format = Info.format;
  View.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  CheckVk(vkCreateImageView(Dev, &View, nullptr, &m_View), "vkCreateImageView");
}

void GpuRefiner::CreatePipelines() {
  const VkDevice Dev = m_Context.GetDevice();
  VkSamplerCreateInfo Sampler{};
  Sampler.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
  Sampler.magFilter = Sampler.minFilter = VK_FILTER_LINEAR;
  Sampler.addressModeU = Sampler.addressModeV = Sampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  Sampler.unnormalizedCoordinates = VK_TRUE;
  CheckVk(vkCreateSampler(Dev, &Sampler, nullptr, &m_Sampler), "vkCreateSampler");

  VkDescriptorSetLayoutBinding Bindings[4];
  for (uint32_t k = 0; k < 4; ++k) {
    Bindings[k] = {k, k == 3 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                   VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
  }
  const VkDescriptorSetLayoutCreateInfo SetInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 4, Bindings};
  CheckVk(vkCreateDescriptorSetLayout(Dev, &SetInfo, nullptr, &m_SetLayout), "vkCreateDescriptorSetLayout");
  const VkDescriptorPoolSize Sizes[2] = {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3}, {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1}};
  const VkDescriptorPoolCreateInfo PoolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 2, Sizes};
  CheckVk(vkCreateDescriptorPool(Dev, &PoolInfo, nullptr, &m_Pool), "vkCreateDescriptorPool");
  const VkDescriptorSetAllocateInfo SetAlloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, m_Pool, 1, &m_SetLayout};
  CheckVk(vkAllocateDescriptorSets(Dev, &SetAlloc, &m_Set), "vkAllocateDescriptorSets");
  const VkDescriptorBufferInfo Buffers[3] = {
      {m_Quads.Get(), 0, VK_WHOLE_SIZE}, {m_Sides.Get(), 0, VK_WHOLE_SIZE}, {m_Results.Get(), 0, VK_WHOLE_SIZE}};
  const VkDescriptorImageInfo ImageDescriptor{m_Sampler, m_View, VK_IMAGE_LAYOUT_GENERAL};
  VkWriteDescriptorSet Writes[4];
  for (uint32_t k = 0; k < 4; ++k) {
    Writes[k] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_Set, k, 0, 1, Bindings[k].descriptorType,
                 k == 3 ? &ImageDescriptor : nullptr, k == 3 ? nullptr : &Buffers[k], nullptr};
  }
  vkUpdateDescriptorSets(Dev, 4, Writes, 0, nullptr);

  const VkPushConstantRange PushRange{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push)};
  const VkPipelineLayoutCreateInfo Layout{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &m_SetLayout, 1, &PushRange};
  CheckVk(vkCreatePipelineLayout(Dev, &Layout, nullptr, &m_Layout), "vkCreatePipelineLayout");
  auto Pipeline = [&](const char *pName) {
    const vk::Shader RefineModule(Dev, RefineShader(pName));
    VkComputePipelineCreateInfo Info{};
    Info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    Info.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, RefineModule.GetModule(), "main", nullptr};
    Info.layout = m_Layout;
    VkPipeline p = VK_NULL_HANDLE;
    CheckVk(vkCreateComputePipelines(Dev, VK_NULL_HANDLE, 1, &Info, nullptr, &p), "vkCreateComputePipelines");
    return p;
  };
  m_SidesPl = Pipeline("refine_sides");
  m_ClipPl = Pipeline("refine_clip");
  for (Batch &b : m_Batches) {
    const VkEventCreateInfo Info{VK_STRUCTURE_TYPE_EVENT_CREATE_INFO, nullptr, 0};
    CheckVk(vkCreateEvent(Dev, &Info, nullptr, &b.Event), "vkCreateEvent");
  }
}

void GpuRefiner::Upload(const uint8_t *pGrey) {
  m_pFrame = nullptr;
  if (!m_Crowded) return;
  m_pLane->WaitIdle();  // the last frame's batches may still read the image
  for (uint32_t y = 0; y < m_Height; ++y) std::memcpy(m_pTexels + y * m_RowPitch, pGrey + size_t(y) * m_Width, m_Width);
  m_pFrame = pGrey;
}

bool GpuRefiner::Start(const std::vector<DetectedQuad> &Quads, const Image &FrameImage, int Decimation, int WidthAtBorder,
                       bool ReversedBorder) {
  const uint8_t *pFrame = std::exchange(m_pFrame, nullptr);
  m_BatchCount = 0;
  if (!m_Crowded || pFrame == nullptr || pFrame != FrameImage.pData || FrameImage.Width != int32_t(m_Width) || FrameImage.Height != int32_t(m_Height) ||
      FrameImage.Stride != FrameImage.Width || WidthAtBorder < 4 || WidthAtBorder > 8 || Decimation > 3) {
    return false;
  }
  VkCommandBuffer Cmd = m_pLane->BeginCommands();
  m_pLane->WaitIdle();
  const size_t n = Quads.size(), Given = std::min<size_t>(kMaxQuads, size_t(kShare * float(n)));
  m_First = n - Given;
  auto *in = static_cast<QuadIn *>(m_Quads.GetMapped());
  for (size_t i = 0; i < Given; ++i) {
    QuadIn q{};
    for (int k = 0; k < 8; ++k) q.p[k / 2][k % 2] = static_cast<float>(Quads[m_First + i].p[k / 2][k % 2]);
    q.Reversed = ReversedBorder ? 1.0f : 0.0f;
    in[i] = q;
  }
  if (!m_ImageReady) {
    VkImageMemoryBarrier b{};
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    b.oldLayout = VK_IMAGE_LAYOUT_PREINITIALIZED;
    b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = m_Image;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(Cmd, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
    m_ImageReady = true;
  }
  vkCmdBindDescriptorSets(Cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_Layout, 0, 1, &m_Set, 0, nullptr);
  const size_t Size = std::max<size_t>(kBatchQuads, (Given + kMaxBatches - 1) / kMaxBatches);
  for (size_t End = Given; End > 0; ++m_BatchCount) {
    Batch &b = m_Batches[m_BatchCount];
    b.End = End;
    b.Begin = End > Size ? End - Size : 0;
    b.Done.store(false, std::memory_order_relaxed);
    CheckVk(vkResetEvent(m_Context.GetDevice(), b.Event), "vkResetEvent");
    const Push PushData{int32_t(m_Width), int32_t(m_Height), Decimation, WidthAtBorder, int32_t(b.Begin)};
    const uint32_t Count = uint32_t(b.End - b.Begin);
    vkCmdPushConstants(Cmd, m_Layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushData), &PushData);
    vkCmdBindPipeline(Cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_SidesPl);
    vkCmdDispatch(Cmd, 4 * Count, 1, 1);
    ComputeBarrier(Cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
    vkCmdBindPipeline(Cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_ClipPl);
    vkCmdDispatch(Cmd, Count, 1, 1);
    ComputeBarrier(Cmd, VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_HOST_READ_BIT);
    vkCmdSetEvent(Cmd, b.Event, VK_PIPELINE_STAGE_TRANSFER_BIT);
    End = b.Begin;
  }
  m_pLane->Submit(Cmd);
  return true;
}

const GpuRefined *GpuRefiner::Result(size_t i) const {
  if (i < m_First) return nullptr;
  const size_t k = i - m_First;
  for (uint32_t n = 0; n < m_BatchCount; ++n) {
    const Batch &b = m_Batches[n];
    if (k < b.Begin || k >= b.End) continue;
    if (!b.Done.load(std::memory_order_acquire)) {
      if (vkGetEventStatus(m_Context.GetDevice(), b.Event) != VK_EVENT_SET) return nullptr;
      b.Done.store(true, std::memory_order_release);
    }
    return static_cast<const GpuRefined *>(m_Results.GetMapped()) + k;
  }
  return nullptr;
}

}  // namespace vkat
