#pragma once

#include <vulkan/vulkan.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <vector>

#include "vkapriltag/RefineEdges.h"
#include "vkapriltag/Types.h"
#include "vkapriltag/gpu/DetectorConfig.h"
#include "vkapriltag/vk/Buffer.h"
#include "vkapriltag/vk/Context.h"

namespace vkat {

struct DetectedQuad;

// Refines the candidates of crowded frames on the GPU while the CPU decodes others: the whole-pixel edge pass and the
// clipped-exposure measurement of RefineEdges.cpp, sampling the full frame through the texture unit.
class GpuRefiner {
 public:
  // Null unless config.gpu_refine is set and the device and configuration allow it.
  static std::shared_ptr<GpuRefiner> Create(const vk::Context &Ctx, const vk::Lane &QueueLane, const DetectorConfig &Config);
  ~GpuRefiner();
  GpuRefiner(const GpuRefiner &) = delete;
  GpuRefiner &operator=(const GpuRefiner &) = delete;

  // Copies the frame to the GPU's image if the previous frame was crowded.
  void Upload(const uint8_t *pGrey);

  // Submits candidates from the end of the list, in batches. False if this frame is refined on the CPU alone: it has
  // few candidates, or is not the frame last uploaded.
  bool Start(const std::vector<DetectedQuad> &Quads, const Image &ImageDescriptor, int Decimation, int WidthAtBorder,
             bool ReversedBorder);

  // Tells how many candidates of the frame passed the checks before refinement. Frames after one with few of them stay
  // on the CPU.
  void SetRefined(size_t Count) { m_Crowded = Count >= kMinQuads; }

  // Candidate i's result, or null while the GPU has none. Any thread may call it.
  const GpuRefined *Result(size_t i) const;

 private:
  GpuRefiner(const vk::Context &Ctx, const vk::Lane &QueueLane, const DetectorConfig &Config);
  void CreateImage();
  void CreatePipelines();
  void Destroy();

  static constexpr uint32_t kMaxQuads = 2048;
  static constexpr uint32_t kMaxBatches = 4;
  static constexpr size_t kMinQuads = 64;     // fewer refined candidates stay on the CPU
  static constexpr size_t kBatchQuads = 400;  // every further batch wakes the driver's threads
  static constexpr float kShare = 0.75f;      // of the candidates, given to the GPU

  struct Batch {
    size_t Begin = 0, End = 0;
    VkEvent Event = VK_NULL_HANDLE;
    mutable std::atomic<bool> Done{false};
  };

  const vk::Context &m_Context;
  std::unique_ptr<vk::Lane> m_pLane;
  uint32_t m_Width, m_Height;
  vk::Buffer m_Quads, m_Sides, m_Results;
  VkImage m_Image = VK_NULL_HANDLE;
  VkDeviceMemory m_ImageMemory = VK_NULL_HANDLE;
  VkImageView m_View = VK_NULL_HANDLE;
  uint8_t *m_pTexels = nullptr;
  size_t m_RowPitch = 0;
  VkSampler m_Sampler = VK_NULL_HANDLE;
  VkDescriptorSetLayout m_SetLayout = VK_NULL_HANDLE;
  VkDescriptorPool m_Pool = VK_NULL_HANDLE;
  VkDescriptorSet m_Set = VK_NULL_HANDLE;
  VkPipelineLayout m_Layout = VK_NULL_HANDLE;
  VkPipeline m_SidesPl = VK_NULL_HANDLE, m_ClipPl = VK_NULL_HANDLE;
  Batch m_Batches[kMaxBatches];
  uint32_t m_BatchCount = 0;
  size_t m_First = 0;                 // the first candidate the GPU was given
  const uint8_t *m_pFrame = nullptr;  // the frame in the image, until Start() takes it
  bool m_Crowded = false;             // the last frame refined enough candidates
  bool m_ImageReady = false;          // the image has left its initial layout
};

}  // namespace vkat
