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
  // Returns a refiner, or null unless Config.GpuRefine is set and the device and configuration allow it.
  // Ctx: the Vulkan context, which must outlive the refiner.
  // QueueLane: the refiner submits on a sibling lane of it.
  // Config: frame size, tag width, decimation and GpuRefine.
  static std::shared_ptr<GpuRefiner> Create(const vk::Context &Ctx, const vk::Lane &QueueLane, const DetectorConfig &Config);

  // Waits for the submitted batches and frees the Vulkan objects.
  ~GpuRefiner();
  GpuRefiner(const GpuRefiner &) = delete;
  GpuRefiner &operator=(const GpuRefiner &) = delete;

  // Copies the frame to the GPU's image if the previous frame was crowded.
  // pGrey: the full-resolution frame, packed, one byte per pixel.
  void Upload(const uint8_t *pGrey);

  // Submits the last three quarters of the candidates, in batches. Returns false if this frame is refined on the CPU
  // alone: the last frame had few candidates, it is not the frame last uploaded, or it does not suit the shaders.
  // Quads: the frame's candidates.
  // FrameImage: the frame; its pixels must be the pointer given to Upload(), packed.
  // Decimation: the detector's downsampling factor, at most 3.
  // WidthAtBorder: the tag's width in cells at its border, 4 to 8.
  // ReversedBorder: whether the tags have a white border inside a black one.
  bool Start(const std::vector<DetectedQuad> &Quads, const Image &FrameImage, int Decimation, int WidthAtBorder,
             bool ReversedBorder);

  // Records how many candidates of the frame passed the checks before refinement. Frames after one with few of them
  // stay on the CPU.
  // Count: the number of candidates.
  void SetRefined(size_t Count) { m_Crowded = Count >= kMinQuads; }

  // Returns a candidate's result, or null while the GPU has none. Any thread may call it.
  // i: the candidate's index in the list given to Start().
  const GpuRefined *Result(size_t i) const;

 private:
  // Allocates the buffers, the image and the pipelines; Create() checks that they are usable.
  // Ctx: the Vulkan context.
  // QueueLane: the lane to create a sibling of.
  // Config: the frame size.
  GpuRefiner(const vk::Context &Ctx, const vk::Lane &QueueLane, const DetectorConfig &Config);

  // Creates the linear image the frame is sampled from and maps it; leaves m_pTexels null if no memory type suits.
  void CreateImage();

  // Creates the sampler, the descriptor set, the two pipelines and the batch events.
  void CreatePipelines();

  // Waits for the lane and destroys the Vulkan objects.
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
