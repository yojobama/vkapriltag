#include "vkapriltag/vk/ComputePipeline.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace vkat::vk {

namespace {

struct TraceState {
  std::mutex Mutex;
  std::atomic<bool> Active{false};
  std::string Text;
};

// Returns the process-wide trace state.
TraceState &Trace() {
  static TraceState s;
  return s;
}

// Returns "<bytes>:<FNV-1a hash>" of a push constant block.
// pData: the block.
// Bytes: its size in bytes.
std::string PushHash(const void *pData, uint32_t Bytes) {
  uint64_t h = 1469598103934665603ull;
  const unsigned char *p = static_cast<const unsigned char *>(pData);
  for (uint32_t i = 0; i < Bytes; ++i) h = (h ^ p[i]) * 1099511628211ull;
  char Text[40];
  std::snprintf(Text, sizeof Text, "%u:%016llx", Bytes, static_cast<unsigned long long>(h));
  return Text;
}

// Returns the name of a barrier kind as written in the trace.
// k: the kind.
const char *BarrierName(BarrierKind k) {
  switch (k) {
    case BarrierKind::kNone: return "none";
    case BarrierKind::kCompute: return "compute";
    case BarrierKind::kComputeAndTransfer: return "compute+transfer";
    case BarrierKind::kComputeAndPredicate: return "compute+predicate";
    case BarrierKind::kComputeTransferAndPredicate: return "compute+transfer+predicate";
  }
  return "?";
}

}  // namespace

void DispatchTrace::Start() {
  TraceState &t = Trace();
  std::lock_guard<std::mutex> Lock(t.Mutex);
  t.Text.clear();
  t.Active.store(true);
}

std::string DispatchTrace::Stop() {
  TraceState &t = Trace();
  std::lock_guard<std::mutex> Lock(t.Mutex);
  t.Active.store(false);
  return std::move(t.Text);
}

bool DispatchTrace::Active() { return Trace().Active.load(std::memory_order_relaxed); }

void DispatchTrace::Note(const std::string &Line) {
  TraceState &t = Trace();
  if (!t.Active.load(std::memory_order_relaxed)) return;
  std::lock_guard<std::mutex> Lock(t.Mutex);
  t.Text += Line;
  t.Text += '\n';
}

ComputePipeline::ComputePipeline(const Context &Ctx, const ShaderSource &Source,
                                 const std::vector<VkBuffer> &Buffers,
                                 uint32_t PushConstantBytes, WorkgroupSize GroupSize,
                                 std::vector<uint32_t> ExtraSpecialisationConstants)
    : m_Device(Ctx.GetDevice()),
      m_Shader(Ctx.GetDevice(), Source),
      m_PushConstantBytes(PushConstantBytes),
      m_WorkgroupSize(GroupSize),
      m_Label(Source.Label) {
  // Releases whatever was created so far if a later step throws.
  struct Cleanup {
    ComputePipeline *pSelf;
    ~Cleanup() {
      if (pSelf != nullptr) pSelf->Destroy();
    }
  } Guard{this};
  for (int i = 0; i < 3; ++i) m_MaxWorkgroupCount[i] = Ctx.GetCaps().MaxWorkgroupCount[i];

  // Fail at build time rather than with an obscure driver error later.
  if (m_WorkgroupSize.Invocations() > Ctx.GetCaps().MaxWorkgroupInvocations ||
      m_WorkgroupSize.x > Ctx.GetCaps().MaxWorkgroupSize[0] ||
      m_WorkgroupSize.y > Ctx.GetCaps().MaxWorkgroupSize[1] ||
      m_WorkgroupSize.z > Ctx.GetCaps().MaxWorkgroupSize[2]) {
    throw std::runtime_error(Source.Label + ": requested workgroup size " +
                             std::to_string(m_WorkgroupSize.x) + "x" +
                             std::to_string(m_WorkgroupSize.y) + "x" +
                             std::to_string(m_WorkgroupSize.z) +
                             " exceeds this device's compute limits");
  }

  // Descriptor set layout: one storage buffer binding per entry in `Buffers`.
  std::vector<VkDescriptorSetLayoutBinding> Bindings(Buffers.size());
  for (size_t i = 0; i < Buffers.size(); ++i) {
    Bindings[i] = VkDescriptorSetLayoutBinding{};
    Bindings[i].binding = static_cast<uint32_t>(i);
    Bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    Bindings[i].descriptorCount = 1;
    Bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  }

  VkDescriptorSetLayoutCreateInfo LayoutInfo{};
  LayoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  LayoutInfo.bindingCount = static_cast<uint32_t>(Bindings.size());
  LayoutInfo.pBindings = Bindings.data();
  CheckVk(vkCreateDescriptorSetLayout(m_Device, &LayoutInfo, nullptr, &m_SetLayout),
          "vkCreateDescriptorSetLayout");

  VkPushConstantRange PushRange{};
  PushRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  PushRange.offset = 0;
  PushRange.size = PushConstantBytes;

  VkPipelineLayoutCreateInfo PipelineLayoutInfo{};
  PipelineLayoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  PipelineLayoutInfo.setLayoutCount = 1;
  PipelineLayoutInfo.pSetLayouts = &m_SetLayout;
  if (PushConstantBytes > 0) {
    PipelineLayoutInfo.pushConstantRangeCount = 1;
    PipelineLayoutInfo.pPushConstantRanges = &PushRange;
  }
  CheckVk(vkCreatePipelineLayout(m_Device, &PipelineLayoutInfo, nullptr, &m_PipelineLayout),
          "vkCreatePipelineLayout");

  // Workgroup dimensions are specialisation constants 0/1/2; caller constants follow from ID 3.
  std::vector<uint32_t> SpecData = {m_WorkgroupSize.x, m_WorkgroupSize.y, m_WorkgroupSize.z};
  SpecData.insert(SpecData.end(), ExtraSpecialisationConstants.begin(),
                  ExtraSpecialisationConstants.end());
  std::vector<VkSpecializationMapEntry> SpecEntries(SpecData.size());
  for (uint32_t i = 0; i < SpecData.size(); ++i) {
    SpecEntries[i].constantID = i;
    SpecEntries[i].offset = i * sizeof(uint32_t);
    SpecEntries[i].size = sizeof(uint32_t);
  }
  VkSpecializationInfo SpecInfo{};
  SpecInfo.mapEntryCount = static_cast<uint32_t>(SpecEntries.size());
  SpecInfo.pMapEntries = SpecEntries.data();
  SpecInfo.dataSize = SpecData.size() * sizeof(uint32_t);
  SpecInfo.pData = SpecData.data();

  VkPipelineShaderStageCreateInfo StageInfo{};
  StageInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  StageInfo.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  StageInfo.module = m_Shader.GetModule();
  StageInfo.pName = "main";
  StageInfo.pSpecializationInfo = &SpecInfo;

  VkComputePipelineCreateInfo PipelineInfo{};
  PipelineInfo.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  PipelineInfo.stage = StageInfo;
  PipelineInfo.layout = m_PipelineLayout;
  CheckVk(vkCreateComputePipelines(m_Device, Ctx.GetPipelineCache(), 1, &PipelineInfo, nullptr,
                                   &m_Pipeline),
          "vkCreateComputePipelines");

  if (!Buffers.empty()) {
    VkDescriptorPoolSize PoolSize{};
    PoolSize.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    PoolSize.descriptorCount = static_cast<uint32_t>(Buffers.size());

    VkDescriptorPoolCreateInfo PoolInfo{};
    PoolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    PoolInfo.maxSets = 1;
    PoolInfo.poolSizeCount = 1;
    PoolInfo.pPoolSizes = &PoolSize;
    CheckVk(vkCreateDescriptorPool(m_Device, &PoolInfo, nullptr, &m_DescriptorPool),
            "vkCreateDescriptorPool");

    VkDescriptorSetAllocateInfo SetAllocInfo{};
    SetAllocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    SetAllocInfo.descriptorPool = m_DescriptorPool;
    SetAllocInfo.descriptorSetCount = 1;
    SetAllocInfo.pSetLayouts = &m_SetLayout;
    CheckVk(vkAllocateDescriptorSets(m_Device, &SetAllocInfo, &m_DescriptorSet),
            "vkAllocateDescriptorSets");

    std::vector<VkDescriptorBufferInfo> BufferInfos(Buffers.size());
    std::vector<VkWriteDescriptorSet> Writes(Buffers.size());
    for (size_t i = 0; i < Buffers.size(); ++i) {
      BufferInfos[i] = VkDescriptorBufferInfo{Buffers[i], 0, VK_WHOLE_SIZE};

      Writes[i] = VkWriteDescriptorSet{};
      Writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      Writes[i].dstSet = m_DescriptorSet;
      Writes[i].dstBinding = static_cast<uint32_t>(i);
      Writes[i].descriptorCount = 1;
      Writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      Writes[i].pBufferInfo = &BufferInfos[i];
    }
    vkUpdateDescriptorSets(m_Device, static_cast<uint32_t>(Writes.size()), Writes.data(), 0,
                          nullptr);
  }
  Guard.pSelf = nullptr;
}

ComputePipeline::~ComputePipeline() { Destroy(); }

void ComputePipeline::Destroy() {
  if (m_DescriptorPool) vkDestroyDescriptorPool(m_Device, m_DescriptorPool, nullptr);
  if (m_Pipeline) vkDestroyPipeline(m_Device, m_Pipeline, nullptr);
  if (m_PipelineLayout) vkDestroyPipelineLayout(m_Device, m_PipelineLayout, nullptr);
  if (m_SetLayout) vkDestroyDescriptorSetLayout(m_Device, m_SetLayout, nullptr);
  m_DescriptorPool = VK_NULL_HANDLE;
  m_Pipeline = VK_NULL_HANDLE;
  m_PipelineLayout = VK_NULL_HANDLE;
  m_SetLayout = VK_NULL_HANDLE;
}

ComputePipeline::ComputePipeline(ComputePipeline &&Other) noexcept
    : m_Device(Other.m_Device),
      m_Shader(std::move(Other.m_Shader)),
      m_SetLayout(Other.m_SetLayout),
      m_PipelineLayout(Other.m_PipelineLayout),
      m_Pipeline(Other.m_Pipeline),
      m_DescriptorPool(Other.m_DescriptorPool),
      m_DescriptorSet(Other.m_DescriptorSet),
      m_PushConstantBytes(Other.m_PushConstantBytes),
      m_WorkgroupSize(Other.m_WorkgroupSize),
      m_Label(std::move(Other.m_Label)) {
  for (int i = 0; i < 3; ++i) m_MaxWorkgroupCount[i] = Other.m_MaxWorkgroupCount[i];
  Other.m_SetLayout = VK_NULL_HANDLE;
  Other.m_PipelineLayout = VK_NULL_HANDLE;
  Other.m_Pipeline = VK_NULL_HANDLE;
  Other.m_DescriptorPool = VK_NULL_HANDLE;
  Other.m_DescriptorSet = VK_NULL_HANDLE;
}

ComputePipeline &ComputePipeline::operator=(ComputePipeline &&Other) noexcept {
  if (this != &Other) {
    Destroy();
    m_Device = Other.m_Device;
    m_Shader = std::move(Other.m_Shader);
    m_SetLayout = Other.m_SetLayout;
    m_PipelineLayout = Other.m_PipelineLayout;
    m_Pipeline = Other.m_Pipeline;
    m_DescriptorPool = Other.m_DescriptorPool;
    m_DescriptorSet = Other.m_DescriptorSet;
    m_PushConstantBytes = Other.m_PushConstantBytes;
    m_WorkgroupSize = Other.m_WorkgroupSize;
    m_Label = std::move(Other.m_Label);
    for (int i = 0; i < 3; ++i) m_MaxWorkgroupCount[i] = Other.m_MaxWorkgroupCount[i];
    Other.m_SetLayout = VK_NULL_HANDLE;
    Other.m_PipelineLayout = VK_NULL_HANDLE;
    Other.m_Pipeline = VK_NULL_HANDLE;
    Other.m_DescriptorPool = VK_NULL_HANDLE;
    Other.m_DescriptorSet = VK_NULL_HANDLE;
  }
  return *this;
}

void ComputePipeline::DispatchRaw(VkCommandBuffer Cmd, uint32_t gx, uint32_t gy, uint32_t gz,
                                  const void *pPushConstants, BarrierKind BarrierType) const {
  if (gx == 0 || gy == 0 || gz == 0) return;
  if (gx > m_MaxWorkgroupCount[0] || gy > m_MaxWorkgroupCount[1] ||
      gz > m_MaxWorkgroupCount[2]) {
    throw std::runtime_error("Compute dispatch exceeds maxComputeWorkGroupCount");
  }

  vkCmdBindPipeline(Cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_Pipeline);
  if (m_DescriptorSet != VK_NULL_HANDLE) {
    vkCmdBindDescriptorSets(Cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_PipelineLayout, 0, 1,
                           &m_DescriptorSet, 0, nullptr);
  }
  if (m_PushConstantBytes > 0) {
    vkCmdPushConstants(Cmd, m_PipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                       m_PushConstantBytes, pPushConstants);
  }
  if (DispatchTrace::Active()) {
    DispatchTrace::Note("dispatch " + m_Label + " grid=" + std::to_string(gx) + "," + std::to_string(gy) + "," +
                        std::to_string(gz) + " push=" + PushHash(pPushConstants, m_PushConstantBytes));
  }
  vkCmdDispatch(Cmd, gx, gy, gz);
  Barrier(Cmd, BarrierType);
}

void ComputePipeline::DispatchIndirect(VkCommandBuffer Cmd, VkBuffer IndirectBuffer,
                                       VkDeviceSize Offset, const void *pPushConstants,
                                       BarrierKind BarrierType) const {
  vkCmdBindPipeline(Cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_Pipeline);
  if (m_DescriptorSet != VK_NULL_HANDLE) {
    vkCmdBindDescriptorSets(Cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_PipelineLayout, 0, 1,
                           &m_DescriptorSet, 0, nullptr);
  }
  if (m_PushConstantBytes > 0) {
    vkCmdPushConstants(Cmd, m_PipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                       m_PushConstantBytes, pPushConstants);
  }
  if (DispatchTrace::Active()) {
    DispatchTrace::Note("dispatch_indirect " + m_Label + " offset=" + std::to_string(Offset) +
                        " push=" + PushHash(pPushConstants, m_PushConstantBytes));
  }
  vkCmdDispatchIndirect(Cmd, IndirectBuffer, Offset);
  Barrier(Cmd, BarrierType);
}

void ComputePipeline::Dispatch1D(VkCommandBuffer Cmd, uint32_t Elements,
                                 const void *pPushConstants, BarrierKind BarrierType) const {
  if (Elements == 0) return;
  const uint32_t Groups = (Elements + m_WorkgroupSize.x - 1) / m_WorkgroupSize.x;
  DispatchRaw(Cmd, Groups, 1, 1, pPushConstants, BarrierType);
}

void ComputePipeline::Dispatch2D(VkCommandBuffer Cmd, uint32_t Width, uint32_t Height,
                                 const void *pPushConstants, BarrierKind BarrierType) const {
  if (Width == 0 || Height == 0) return;
  const uint32_t gx = (Width + m_WorkgroupSize.x - 1) / m_WorkgroupSize.x;
  const uint32_t gy = (Height + m_WorkgroupSize.y - 1) / m_WorkgroupSize.y;
  DispatchRaw(Cmd, gx, gy, 1, pPushConstants, BarrierType);
}

void ComputePipeline::Barrier(VkCommandBuffer Cmd, BarrierKind Kind) {
  if (Kind == BarrierKind::kNone) return;
  if (DispatchTrace::Active()) DispatchTrace::Note(std::string("barrier ") + BarrierName(Kind));

  VkMemoryBarrier MemBarrier{};
  MemBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;

  VkPipelineStageFlags Stages = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
  if (Kind == BarrierKind::kComputeAndTransfer ||
      Kind == BarrierKind::kComputeTransferAndPredicate) {
    Stages |= VK_PIPELINE_STAGE_TRANSFER_BIT;
    MemBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    MemBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                            VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
  } else {
    MemBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    MemBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  }
  if (Kind == BarrierKind::kComputeAndPredicate ||
      Kind == BarrierKind::kComputeTransferAndPredicate) {
    // The predicate read writes nothing, so the source side is an execution dependency only.
    Stages |= VK_PIPELINE_STAGE_CONDITIONAL_RENDERING_BIT_EXT;
    MemBarrier.dstAccessMask |= VK_ACCESS_CONDITIONAL_RENDERING_READ_BIT_EXT;
  }

  vkCmdPipelineBarrier(Cmd, Stages, Stages, 0, 1, &MemBarrier, 0, nullptr, 0, nullptr);
}

void ComputePipeline::HostReadBarrier(VkCommandBuffer Cmd) {
  if (DispatchTrace::Active()) DispatchTrace::Note("barrier host_read");
  VkMemoryBarrier MemBarrier{};
  MemBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  MemBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
  MemBarrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
  vkCmdPipelineBarrier(Cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &MemBarrier, 0, nullptr, 0, nullptr);
}

void ComputePipeline::TransferWriteBarrier(VkCommandBuffer Cmd) {
  if (DispatchTrace::Active()) DispatchTrace::Note("barrier transfer_write");
  VkMemoryBarrier MemBarrier{};
  MemBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  MemBarrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  MemBarrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  vkCmdPipelineBarrier(Cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1,
                       &MemBarrier, 0, nullptr, 0, nullptr);
}

void ComputePipeline::IndirectDispatchBarrier(VkCommandBuffer Cmd) {
  if (DispatchTrace::Active()) DispatchTrace::Note("barrier indirect");
  VkMemoryBarrier MemBarrier{};
  MemBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  MemBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
  MemBarrier.dstAccessMask = VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
  vkCmdPipelineBarrier(Cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT, 0, 1, &MemBarrier, 0, nullptr, 0,
                       nullptr);
}

}  // namespace vkat::vk
