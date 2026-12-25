#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>
#include <string>
#include <vector>

#include "vkapriltag/vk/Buffer.h"
#include "vkapriltag/vk/Context.h"
#include "vkapriltag/vk/Shader.h"

namespace vkat::vk {

// How strongly to order a dispatch against what follows it.
enum class BarrierKind {
  // No barrier.
  kNone,
  // Shader writes become visible to subsequent shader reads/writes.
  kCompute,
  // Also orders against transfer operations on either side.
  kComputeAndTransfer,
  // As Compute / ComputeAndTransfer, and also orders shader writes before a later
  // Context::CmdBeginConditionalRendering predicate read and earlier predicate reads before
  // later writes. Requires caps().has_conditional_rendering.
  kComputeAndPredicate,
  kComputeTransferAndPredicate,
};

// Workgroup dimensions, supplied to shaders as specialisation constants 0/1/2 and chosen from the
// device limits at startup.
struct WorkgroupSize {
  uint32_t x = 1;
  uint32_t y = 1;
  uint32_t z = 1;

  uint32_t Invocations() const { return x * y * z; }
};

// Records the order of the GPU work being recorded (dispatches, barriers, fills, copies, submits) as text, for tests.
struct DispatchTrace {
  static void Start();
  static std::string Stop();
  static bool Active();
  static void Note(const std::string &Line);
};

// A compute pipeline bound to a fixed list of SSBOs (in order from binding 0) plus an optional push
// constant block; the descriptor set is written once at construction.
class ComputePipeline {
 public:
  ComputePipeline() = default;
  // `ExtraSpecialisationConstants` are bound to consecutive constant IDs starting at 3.
  ComputePipeline(const Context &Ctx, const ShaderSource &Source,
                  const std::vector<VkBuffer> &Buffers, uint32_t PushConstantBytes,
                  WorkgroupSize GroupSize,
                  std::vector<uint32_t> ExtraSpecialisationConstants = {});
  ~ComputePipeline();

  ComputePipeline(const ComputePipeline &) = delete;
  ComputePipeline &operator=(const ComputePipeline &) = delete;
  ComputePipeline(ComputePipeline &&Other) noexcept;
  ComputePipeline &operator=(ComputePipeline &&Other) noexcept;

  const WorkgroupSize &GetWorkgroupSize() const { return m_WorkgroupSize; }

  // Records a dispatch of `Elements` invocations in X using the pipeline's workgroup size; a zero
  // count records nothing.
  void Dispatch1D(VkCommandBuffer Cmd, uint32_t Elements, const void *pPushConstants,
                  BarrierKind BarrierType = BarrierKind::kCompute) const;

  void Dispatch2D(VkCommandBuffer Cmd, uint32_t Width, uint32_t Height,
                  const void *pPushConstants,
                  BarrierKind BarrierType = BarrierKind::kCompute) const;

  void DispatchRaw(VkCommandBuffer Cmd, uint32_t gx, uint32_t gy, uint32_t gz,
                   const void *pPushConstants,
                   BarrierKind BarrierType = BarrierKind::kCompute) const;

  // As DispatchRaw, but the group counts (x, y, z uint32s) are read from `IndirectBuffer` at
  // `Offset`. The buffer needs VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT and must be ordered with
  // IndirectDispatchBarrier.
  void DispatchIndirect(VkCommandBuffer Cmd, VkBuffer IndirectBuffer, VkDeviceSize Offset,
                        const void *pPushConstants,
                        BarrierKind BarrierType = BarrierKind::kCompute) const;

  // Inserts a standalone buffer memory barrier.
  static void Barrier(VkCommandBuffer Cmd, BarrierKind Kind = BarrierKind::kCompute);

  // Makes preceding shader and transfer writes visible to host reads of mapped memory (required before
  // reading a readback buffer after a fence wait).
  static void HostReadBarrier(VkCommandBuffer Cmd);

  // Makes a compute shader's write to an indirect-argument buffer visible to DispatchIndirect
  // (the DRAW_INDIRECT stage is not covered by BarrierKind::Compute).
  static void IndirectDispatchBarrier(VkCommandBuffer Cmd);

  // Orders this command buffer's transfer writes after every earlier transfer on the same queue;
  // valid on a transfer-only queue.
  static void TransferWriteBarrier(VkCommandBuffer Cmd);

 private:
  void Destroy();

  VkDevice m_Device = VK_NULL_HANDLE;
  Shader m_Shader;
  VkDescriptorSetLayout m_SetLayout = VK_NULL_HANDLE;
  VkPipelineLayout m_PipelineLayout = VK_NULL_HANDLE;
  VkPipeline m_Pipeline = VK_NULL_HANDLE;
  VkDescriptorPool m_DescriptorPool = VK_NULL_HANDLE;
  VkDescriptorSet m_DescriptorSet = VK_NULL_HANDLE;
  uint32_t m_PushConstantBytes = 0;
  WorkgroupSize m_WorkgroupSize;
  std::string m_Label;
  uint32_t m_MaxWorkgroupCount[3] = {65535, 65535, 65535};
};

}  // namespace vkat::vk
