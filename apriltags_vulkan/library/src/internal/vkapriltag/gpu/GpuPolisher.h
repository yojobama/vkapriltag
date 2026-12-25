#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

#include "vkapriltag/PolishFit.h"
#include "vkapriltag/Types.h"
#include "vkapriltag/gpu/DetectorConfig.h"
#include "vkapriltag/vk/Buffer.h"
#include "vkapriltag/vk/CompletionFlag.h"
#include "vkapriltag/vk/ComputePipeline.h"
#include "vkapriltag/vk/Context.h"

namespace apriltag_vulkan {

class WorkerPool;

// Polishes the tags of frames with many of them on the GPU (shaders/polish.comp), in batches that start while the CPU
// still decodes other candidates.
class GpuPolisher {
 public:
  // Null unless config.gpu_polish is set and the device allows it.
  static std::shared_ptr<GpuPolisher> Create(const vk::Context &ctx, const vk::Lane &lane, const DetectorConfig &config);
  ~GpuPolisher();
  GpuPolisher(const GpuPolisher &) = delete;
  GpuPolisher &operator=(const GpuPolisher &) = delete;

  // Starts a frame; false if it should be polished on the CPU, because the last one had few tags.
  bool Begin();

  // Takes a decoded tag, which must stay where it is until End(); false leaves it to the caller. Any thread may call it.
  bool Add(const Image *im, Detection *det);

  // Counts a frame's tags, for the next Begin().
  void SetTags(size_t tags) { last_tags_ = tags; }

  // Submits what is left and writes all results to the detections. Call it once no thread calls Add() any more.
  void End(const Image *im, WorkerPool *pool);

 private:
  GpuPolisher(const vk::Context &ctx, const vk::Lane &lane);
  // Sets up a tag and copies its pixels; false if it does not suit the shader or the buffers are full.
  bool Fill(const Image *im, Detection *det, uint32_t *slot);
  void Submit(uint32_t end);

  static constexpr uint32_t kMaxTags = 512;
  static constexpr uint32_t kMaxPixels = 6u << 20;    // bytes of the tags' boxes
  static constexpr uint32_t kMaxPoints = 640u << 10;  // room for the pixels of all fits
  static constexpr uint32_t kMaxBatches = 4;
  static constexpr uint32_t kMinBatchTags = 24;

  std::unique_ptr<vk::Lane> lane_;
  vk::Buffer tasks_, order_, pixels_, points_, rows_, results_;
  vk::ComputePipeline pipeline_;
  std::unique_ptr<vk::CompletionFlag> flags_[kMaxBatches];
  size_t min_tags_;
  uint32_t quota_option_;  // 0: chosen per frame
  size_t last_tags_ = 0;

  struct Slot {
    PolishTask task;
    Detection *det = nullptr;
  };
  std::vector<Slot> slots_;
  float share_ = 0.6f;              // of the last frame's tags, given to the GPU
  uint32_t quota_ = 0, batch_ = 0;  // this frame's tags for the GPU, and how many make a batch
  std::atomic<uint32_t> taken_{0};
  std::atomic<uint32_t> next_slot_{0}, next_pixel_{0}, next_point_{0};
  std::mutex mutex_;  // the members below, during Add()
  uint32_t ready_ = 0, sent_ = 0, settled_ = 0, batches_ = 0;  // settled: taken tags that are ready or were refused
  uint32_t batch_end_[kMaxBatches] = {};
};

}  // namespace apriltag_vulkan
