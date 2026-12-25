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
  // Makes a pipeline of depth 1. Nothing is owned; everything must outlive the FramePipeline and not be used directly.
  // Detector: runs the GPU passes.
  // QuadDecoder: fits the quads.
  // DecodeStage: decodes the tags.
  FramePipeline(GpuDetector &Detector, QuadDecode &QuadDecoder, TagDecoder &DecodeStage);

  // Makes a pipeline of depth 2, with the ownership rules above; it doubles the device memory. Throws
  // std::invalid_argument if the two detectors' frame sizes or decimations differ.
  // Detector: runs every other GPU pass.
  // SecondDetector: runs the passes between; same DetectorConfig, but its own vk::Lane (lanes are not thread-safe; both
  // may use one queue).
  // QuadDecoder: fits the quads.
  // DecodeStage: decodes the tags.
  FramePipeline(GpuDetector &Detector, GpuDetector &SecondDetector, QuadDecode &QuadDecoder,
                TagDecoder &DecodeStage);

  // Waits for the frames in flight, dropping their results and errors, and stops the worker threads.
  ~FramePipeline();

  FramePipeline(const FramePipeline &) = delete;
  FramePipeline &operator=(const FramePipeline &) = delete;

  // Returns the number of frames in flight before a Push() returns detections: 1, or 2 with a second detector.
  size_t GetDepth() const { return m_pSlots.size(); }

  // Starts the GPU pass for a frame and meanwhile decodes the frame pushed GetDepth() calls earlier. Returns that
  // frame's detections (null until GetDepth() frames have been pushed), owned by the TagDecoder and valid until the
  // next Push() or Flush(). Rethrows an exception from the earlier frame's GPU pass, in which case this frame is not
  // started; throws std::invalid_argument if the size differs from the detector's.
  // pGreyFrame: the greyscale frame; keep it valid until GetDepth() further Push() or Flush() calls have returned.
  // Width: in pixels.
  // Height: in pixels.
  // ReversedBorder: the families' border polarity.
  // pDecodeFrame: the greyscale image the CPU tail reads instead of pGreyFrame; null uses pGreyFrame.
  const DetectionList *Push(const uint8_t *pGreyFrame, uint32_t Width, uint32_t Height, bool ReversedBorder,
                            const uint8_t *pDecodeFrame = nullptr);

  // Returns whether a frame in flight still reads this buffer.
  // pFrame: start of the buffer.
  bool InUse(const uint8_t *pFrame) const;

  // Finishes the oldest frame in flight and returns its detections, or null when none is left; call it until then to
  // drain every frame. Throws as Push() does for a failed GPU pass.
  const DetectionList *Flush();

  // Returns the GPU profile of the most recently completed frame (the one last returned).
  const GpuDetector::DetectProfile &GetLastProfile() const { return m_DoneProfile; }

  // Returns the candidate quads of that same frame.
  const std::vector<DetectedQuad> &GetLastQuads() const { return m_Quads; }

  // Returns the selected blob extents of that same frame.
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

  // Starts one worker thread per slot.
  void Start();

  // Runs the GPU passes of one slot as they are handed over, until the pipeline stops.
  // WorkSlot: the slot this thread drives.
  void WorkerLoop(Slot &WorkSlot);
  // Blocks until the slot's GPU pass finishes and moves its results into the m_Done members. Rethrows the pass's
  // exception, dropping the frame.
  // WorkSlot: a slot with a frame in flight.
  void HarvestInFlight(Slot &WorkSlot);

  // Fits and decodes the harvested frame. Returns its detections, or null if there is none.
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
  // The CPU tail's image of the frame whose results are staged in m_DoneExtents/m_DonePoints.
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
