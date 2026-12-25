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
  // Returns a polisher, or null unless Config.GpuPolish is set and the device allows it.
  // Ctx: the Vulkan context, which must outlive the polisher.
  // QueueLane: the polisher submits on a sibling lane of it.
  // Config: only GpuPolish is read.
  static std::shared_ptr<GpuPolisher> Create(const vk::Context &Ctx, const vk::Lane &QueueLane, const DetectorConfig &Config);

  // Waits for the submitted batches.
  ~GpuPolisher();
  GpuPolisher(const GpuPolisher &) = delete;
  GpuPolisher &operator=(const GpuPolisher &) = delete;

  // Starts a frame. Returns false if it should be polished on the CPU, because the last one had few tags.
  bool Begin();

  // Takes a decoded tag for the GPU and may submit a batch. Returns false if the tag is left to the caller. Any thread
  // may call it.
  // pImage: the full-resolution frame.
  // pDetection: the tag, which must stay where it is until End().
  bool Add(const Image *pImage, Detection *pDetection);

  // Records how many tags a frame had, for the next Begin().
  // Tags: the number of tags.
  void SetTags(size_t Tags) { m_LastTags = Tags; }

  // Submits what is left and writes all results to the detections. Call it once no thread calls Add() any more.
  // pImage: the full-resolution frame given to Add().
  // pPool: the pool that finishes the fits; must not be null.
  void End(const Image *pImage, WorkerPool *pPool);

 private:
  // Allocates the buffers and builds the pipeline; Create() checks that they are usable.
  // Ctx: the Vulkan context.
  // QueueLane: the lane to create a sibling of.
  GpuPolisher(const vk::Context &Ctx, const vk::Lane &QueueLane);

  // Sets up a tag and copies its pixels. Returns false if it does not suit the shader or the buffers are full.
  // pImage: the full-resolution frame.
  // pDetection: the tag.
  // pSlot: receives the tag's slot; meaningful only when true is returned.
  bool Fill(const Image *pImage, Detection *pDetection, uint32_t *pSlot);

  // Submits one batch of the ready tags.
  // EndIndex: the position in m_Order after the batch's last tag; the batch starts at m_Sent.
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
