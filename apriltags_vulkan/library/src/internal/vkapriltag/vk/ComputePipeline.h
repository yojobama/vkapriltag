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
  // As kCompute / kComputeAndTransfer, and also orders shader writes before a later
  // Context::CmdBeginConditionalRendering predicate read and earlier predicate reads before
  // later writes. Requires GetCaps().HasConditionalRendering.
  kComputeAndPredicate,
  kComputeTransferAndPredicate,
};

// Workgroup dimensions, supplied to shaders as specialisation constants 0/1/2 and chosen from the
// device limits at startup.
struct WorkgroupSize {
  uint32_t x = 1;
  uint32_t y = 1;
  uint32_t z = 1;

  // Returns the number of invocations in one workgroup.
  uint32_t Invocations() const { return x * y * z; }
};

// Records the order of the GPU work being recorded (dispatches, barriers, fills, copies, submits) as text, for tests.
struct DispatchTrace {
  // Clears the text and starts recording.
  static void Start();

  // Stops recording and returns the text.
  static std::string Stop();

  // Returns true while recording.
  static bool Active();

  // Appends a line to the text while recording.
  // Line: the line, without a newline.
  static void Note(const std::string &Line);
};

// A compute pipeline bound to a fixed list of SSBOs (in order from binding 0) plus an optional push
// constant block; the descriptor set is written once at construction.
class ComputePipeline {
 public:
  ComputePipeline() = default;

  // Builds the pipeline and binds the buffers. Throws if the workgroup size exceeds the device limits or a Vulkan call
  // fails.
  // Ctx: the context.
  // Source: the shader's SPIR-V.
  // Buffers: the storage buffers, bound in order from binding 0.
  // PushConstantBytes: size of the push constant block in bytes; 0 for none.
  // GroupSize: the workgroup size.
  // ExtraSpecialisationConstants: bound to consecutive constant IDs starting at 3.
  ComputePipeline(const Context &Ctx, const ShaderSource &Source,
                  const std::vector<VkBuffer> &Buffers, uint32_t PushConstantBytes,
                  WorkgroupSize GroupSize,
                  std::vector<uint32_t> ExtraSpecialisationConstants = {});

  // Destroys the Vulkan objects.
  ~ComputePipeline();

  ComputePipeline(const ComputePipeline &) = delete;
  ComputePipeline &operator=(const ComputePipeline &) = delete;

  // Takes over the pipeline of another object, leaving it empty.
  // Other: the source.
  ComputePipeline(ComputePipeline &&Other) noexcept;

  // Destroys this pipeline and takes over that of another object.
  // Other: the source.
  ComputePipeline &operator=(ComputePipeline &&Other) noexcept;

  // Returns the workgroup size the pipeline was built with.
  const WorkgroupSize &GetWorkgroupSize() const { return m_WorkgroupSize; }

  // Records a dispatch of enough workgroups for a number of invocations in X; a zero count records nothing.
  // Cmd: command buffer being recorded.
  // Elements: number of invocations needed.
  // pPushConstants: the push constant block, of the size given at construction; not read if that is 0.
  // BarrierType: the barrier recorded after the dispatch.
  void Dispatch1D(VkCommandBuffer Cmd, uint32_t Elements, const void *pPushConstants,
                  BarrierKind BarrierType = BarrierKind::kCompute) const;

  // Records a dispatch of enough workgroups for a 2D range of invocations; a zero size records nothing.
  // Cmd: command buffer being recorded.
  // Width: invocations needed in X.
  // Height: invocations needed in Y.
  // pPushConstants: the push constant block, of the size given at construction; not read if that is 0.
  // BarrierType: the barrier recorded after the dispatch.
  void Dispatch2D(VkCommandBuffer Cmd, uint32_t Width, uint32_t Height,
                  const void *pPushConstants,
                  BarrierKind BarrierType = BarrierKind::kCompute) const;

  // Records a dispatch by workgroup counts; a zero count records nothing. Throws std::runtime_error if a count exceeds
  // the device limit.
  // Cmd: command buffer being recorded.
  // gx: workgroups in X.
  // gy: workgroups in Y.
  // gz: workgroups in Z.
  // pPushConstants: the push constant block, of the size given at construction; not read if that is 0.
  // BarrierType: the barrier recorded after the dispatch.
  void DispatchRaw(VkCommandBuffer Cmd, uint32_t gx, uint32_t gy, uint32_t gz,
                   const void *pPushConstants,
                   BarrierKind BarrierType = BarrierKind::kCompute) const;

  // As DispatchRaw, but the group counts (x, y, z uint32s) are read from a buffer, which needs
  // VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT and must be ordered with IndirectDispatchBarrier.
  // Cmd: command buffer being recorded.
  // IndirectBuffer: the buffer holding the counts.
  // Offset: byte offset of the counts in it.
  // pPushConstants: the push constant block, of the size given at construction; not read if that is 0.
  // BarrierType: the barrier recorded after the dispatch.
  void DispatchIndirect(VkCommandBuffer Cmd, VkBuffer IndirectBuffer, VkDeviceSize Offset,
                        const void *pPushConstants,
                        BarrierKind BarrierType = BarrierKind::kCompute) const;

  // Records a standalone memory barrier.
  // Cmd: command buffer being recorded.
  // Kind: what to order; kNone records nothing.
  static void Barrier(VkCommandBuffer Cmd, BarrierKind Kind = BarrierKind::kCompute);

  // Makes preceding shader and transfer writes visible to host reads of mapped memory (required before reading a
  // readback buffer after a fence wait).
  // Cmd: command buffer being recorded.
  static void HostReadBarrier(VkCommandBuffer Cmd);

  // Makes preceding shader and transfer writes to an indirect-argument buffer visible to DispatchIndirect (the
  // DRAW_INDIRECT stage is not covered by BarrierKind::kCompute).
  // Cmd: command buffer being recorded.
  static void IndirectDispatchBarrier(VkCommandBuffer Cmd);

  // Orders this command buffer's transfer writes after every earlier transfer on the same queue; valid on a
  // transfer-only queue.
  // Cmd: command buffer being recorded.
  static void TransferWriteBarrier(VkCommandBuffer Cmd);

 private:
  // Destroys the descriptor pool, pipeline and layouts.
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
