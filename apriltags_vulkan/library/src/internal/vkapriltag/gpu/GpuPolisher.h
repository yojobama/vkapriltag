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

namespace vkat {

class WorkerPool;

// Polishes the tags of frames with many of them on the GPU (shaders/polish.comp), in batches that start while the CPU
// still decodes other candidates.
class GpuPolisher {
 public:
  // Null unless config.gpu_polish is set and the device allows it.
  static std::shared_ptr<GpuPolisher> Create(const vk::Context &Ctx, const vk::Lane &QueueLane, const DetectorConfig &Config);
  ~GpuPolisher();
  GpuPolisher(const GpuPolisher &) = delete;
  GpuPolisher &operator=(const GpuPolisher &) = delete;

  // Starts a frame; false if it should be polished on the CPU, because the last one had few tags.
  bool Begin();

  // Takes a decoded tag, which must stay where it is until End(); false leaves it to the caller. Any thread may call it.
  bool Add(const Image *pImage, Detection *pDetection);

  // Counts a frame's tags, for the next Begin().
  void SetTags(size_t Tags) { m_LastTags = Tags; }

  // Submits what is left and writes all results to the detections. Call it once no thread calls Add() any more.
  void End(const Image *pImage, WorkerPool *pPool);

 private:
  GpuPolisher(const vk::Context &Ctx, const vk::Lane &QueueLane);
  // Sets up a tag and copies its pixels; false if it does not suit the shader or the buffers are full.
  bool Fill(const Image *pImage, Detection *pDetection, uint32_t *pSlot);
  void Submit(uint32_t EndIndex);

  static constexpr uint32_t kMaxTags = 512;
  static constexpr uint32_t kMaxPixels = 6u << 20;    // bytes of the tags' boxes
  static constexpr uint32_t kMaxPoints = 640u << 10;  // room for the pixels of all fits
  static constexpr uint32_t kMaxBatches = 4;
  static constexpr uint32_t kMinBatchTags = 24;

  std::unique_ptr<vk::Lane> m_pLane;
  vk::Buffer m_Tasks, m_Order, m_Pixels, m_Points, m_Rows, m_Results;
  vk::ComputePipeline m_Pipeline;
  std::unique_ptr<vk::CompletionFlag> m_pFlags[kMaxBatches];
  size_t m_MinTags;
  uint32_t m_QuotaOption;  // 0: chosen per frame
  size_t m_LastTags = 0;

  struct Slot {
    PolishTask Task;
    Detection *pDetection = nullptr;
  };
  std::vector<Slot> m_Slots;
  float m_Share = 0.6f;               // of the last frame's tags, given to the GPU
  uint32_t m_Quota = 0, m_Batch = 0;  // this frame's tags for the GPU, and how many make a batch
  std::atomic<uint32_t> m_Taken{0};
  std::atomic<uint32_t> m_NextSlot{0}, m_NextPixel{0}, m_NextPoint{0};
  std::mutex m_Mutex;  // the members below, during Add()
  uint32_t m_Ready = 0, m_Sent = 0, m_Settled = 0, m_Batches = 0;  // settled: taken tags that are ready or were refused
  uint32_t m_BatchEnd[kMaxBatches] = {};
};

}  // namespace vkat
