#pragma once

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "vkapriltag/TagDecoder.h"
#include "vkapriltag/gpu/GpuDetector.h"
#include "vkapriltag/gpu/QuadDecode.h"

namespace vkat {

// Overlaps GPU passes with the CPU tail, one Push() late with one detector. A second detector takes
// alternate frames, so the next GPU pass does not wait for the host; results are two Push() late.
class FramePipeline {
 public:
  // Nothing is owned; everything must outlive the FramePipeline and not be used directly.
  FramePipeline(GpuDetector &Detector, QuadDecode &QuadDecoder, TagDecoder &DecodeStage);
  // `SecondDetector` must have the same DetectorConfig as `detector` and its own vk::Lane (lanes
  // are not thread-safe; both may use the same queue). It doubles the device memory. Throws
  // std::invalid_argument if the frame sizes or decimations differ.
  FramePipeline(GpuDetector &Detector, GpuDetector &SecondDetector, QuadDecode &QuadDecoder,
                TagDecoder &DecodeStage);
  ~FramePipeline();

  FramePipeline(const FramePipeline &) = delete;
  FramePipeline &operator=(const FramePipeline &) = delete;

  // Frames in flight before a Push() returns detections: 1, or 2 with a second detector.
  size_t GetDepth() const { return m_pSlots.size(); }

  // Starts the GPU pass for `pGreyFrame` and decodes the frame pushed depth() calls earlier
  // meanwhile. Returns that frame's detections (nullptr until depth() frames have been pushed),
  // owned by the TagDecoder and valid until the next Push()/Flush(). `pGreyFrame` must stay valid
  // until depth() further Push()/Flush() calls have returned. Rethrows any exception from the GPU
  // pass; throws std::invalid_argument if width or height differ from the detector's config.
  // `pDecodeFrame`, when set, is the greyscale image the CPU tail reads instead of `pGreyFrame`.
  const DetectionList *Push(const uint8_t *pGreyFrame, uint32_t Width, uint32_t Height, bool ReversedBorder,
                            const uint8_t *pDecodeFrame = nullptr);

  // Whether a frame in flight still reads this buffer.
  bool InUse(const uint8_t *pFrame) const;

  // Finishes the oldest frame in flight and returns its detections; nullptr when none is left.
  // Call it until it returns nullptr to drain every frame.
  const DetectionList *Flush();

  // Profile of the most recently completed frame (the one last returned).
  const GpuDetector::DetectProfile &GetLastProfile() const { return m_DoneProfile; }

  // Candidate quads for that same completed frame.
  const std::vector<DetectedQuad> &GetLastQuads() const { return m_Quads; }

  // Selected blob extents for that same frame.
  const std::vector<MinMaxExtentsGpu> &GetLastSelectedExtents() const { return m_DoneExtents; }

 private:
  // One detector, the thread that drives it, and the frame it is working on.
  struct Slot {
    GpuDetector *pDetector = nullptr;
    std::thread Worker;
    // Guarded by m_Mu: the worker owns the job between `Running` and `Finished` going true.
    bool Running = false;
    bool Finished = false;
    std::exception_ptr Error;

    bool InFlight = false;
    const uint8_t *pFrame = nullptr;        // read by the GPU pass
    const uint8_t *pDecodeFrame = nullptr;  // read by the CPU tail
    uint32_t Width = 0, Height = 0;
    bool ReversedBorder = false;
  };

  void Start();
  void WorkerLoop(Slot &WorkSlot);
  // Blocks until the slot's GPU pass finishes and swaps its results into done_*.
  void HarvestInFlight(Slot &WorkSlot);
  const DetectionList *DecodeHarvested();

  QuadDecode &m_QuadDecode;
  TagDecoder &m_TagDecoder;

  std::mutex m_Mu;
  std::condition_variable m_Cv;
  bool m_Stop = false;

  std::vector<std::unique_ptr<Slot>> m_pSlots;
  // The slot the next Push() uses; when every slot is in flight it holds the oldest frame.
  size_t m_Next = 0;

  bool m_HaveDone = false;
  // The frame whose results are staged in m_DoneExtents/m_DonePoints.
  const uint8_t *m_pDoneFrame = nullptr;
  uint32_t m_DoneWidth = 0, m_DoneHeight = 0;
  bool m_DoneReversedBorder = false;

  // Extents are swapped with the detector's vector; points are copied (see HarvestInFlight).
  std::vector<MinMaxExtentsGpu> m_DoneExtents;
  std::vector<RawLineFitPoint> m_DonePoints;
  GpuDetector::DetectProfile m_DoneProfile{};
  std::vector<DetectedQuad> m_Quads;
};

}  // namespace vkat
