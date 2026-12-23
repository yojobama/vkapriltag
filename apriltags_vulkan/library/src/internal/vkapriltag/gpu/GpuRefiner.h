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

namespace apriltag_vulkan {

struct DetectedQuad;

// Refines the candidates of crowded frames on the GPU while the CPU decodes others: the whole-pixel edge pass and the
// clipped-exposure measurement of RefineEdges.cpp, sampling the full frame through the texture unit.
class GpuRefiner {
 public:
  // Null unless APRILTAG_VK_GPU_REFINE is on and the device and configuration allow it.
  static std::shared_ptr<GpuRefiner> Create(const vk::Context &ctx, const vk::Lane &lane, const DetectorConfig &config);
  ~GpuRefiner();
  GpuRefiner(const GpuRefiner &) = delete;
  GpuRefiner &operator=(const GpuRefiner &) = delete;

  // Copies the frame to the GPU's image if the previous frame was crowded.
  void Upload(const uint8_t *grey);

  // Submits candidates from the end of the list, in batches. False if this frame is refined on the CPU alone: it has
  // few candidates, or is not the frame last uploaded.
  bool Start(const std::vector<DetectedQuad> &quads, const Image &image, int decimation, int width_at_border,
             bool reversed_border);

  // Tells how many candidates of the frame passed the checks before refinement. Frames after one with few of them stay
  // on the CPU.
  void SetRefined(size_t count) { crowded_ = count >= kMinQuads; }

  // Candidate i's result, or null while the GPU has none. Any thread may call it.
  const GpuRefined *Result(size_t i) const;

 private:
  GpuRefiner(const vk::Context &ctx, const vk::Lane &lane, const DetectorConfig &config);
  void CreateImage();
  void CreatePipelines();
  void Destroy();

  static constexpr uint32_t kMaxQuads = 2048;
  static constexpr uint32_t kMaxBatches = 4;
  static constexpr size_t kMinQuads = 64;     // fewer refined candidates stay on the CPU
  static constexpr size_t kBatchQuads = 400;  // every further batch wakes the driver's threads
  static constexpr float kShare = 0.75f;      // of the candidates, given to the GPU

  struct Batch {
    size_t begin = 0, end = 0;
    VkEvent event = VK_NULL_HANDLE;
    mutable std::atomic<bool> done{false};
  };

  const vk::Context &ctx_;
  std::unique_ptr<vk::Lane> lane_;
  uint32_t width_, height_;
  vk::Buffer quads_, sides_, results_;
  VkImage image_ = VK_NULL_HANDLE;
  VkDeviceMemory image_memory_ = VK_NULL_HANDLE;
  VkImageView view_ = VK_NULL_HANDLE;
  uint8_t *texels_ = nullptr;
  size_t row_pitch_ = 0;
  VkSampler sampler_ = VK_NULL_HANDLE;
  VkDescriptorSetLayout set_layout_ = VK_NULL_HANDLE;
  VkDescriptorPool pool_ = VK_NULL_HANDLE;
  VkDescriptorSet set_ = VK_NULL_HANDLE;
  VkPipelineLayout layout_ = VK_NULL_HANDLE;
  VkPipeline sides_pl_ = VK_NULL_HANDLE, clip_pl_ = VK_NULL_HANDLE;
  Batch batches_[kMaxBatches];
  uint32_t batch_count_ = 0;
  size_t first_ = 0;                 // the first candidate the GPU was given
  const uint8_t *frame_ = nullptr;   // the frame in the image, until Start() takes it
  bool crowded_ = false;             // the last frame refined enough candidates
  bool image_ready_ = false;         // the image has left its initial layout
};

}  // namespace apriltag_vulkan
