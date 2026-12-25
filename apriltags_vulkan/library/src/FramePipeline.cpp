#include "vkapriltag/FramePipeline.h"

#include <stdexcept>
#include <utility>

#include "vkapriltag/common/Profiler.h"

namespace vkat {

FramePipeline::FramePipeline(GpuDetector &Detector, QuadDecode &QuadDecoder,
                             TagDecoder &DecodeStage)
    : m_QuadDecode(QuadDecoder), m_TagDecoder(DecodeStage) {
  m_pSlots.push_back(std::make_unique<Slot>());
  m_pSlots[0]->pDetector = &Detector;
  Start();
}

FramePipeline::FramePipeline(GpuDetector &Detector, GpuDetector &SecondDetector,
                             QuadDecode &QuadDecoder, TagDecoder &DecodeStage)
    : m_QuadDecode(QuadDecoder), m_TagDecoder(DecodeStage) {
  const DetectorConfig &a = Detector.GetConfig(), &b = SecondDetector.GetConfig();
  if (a.Width != b.Width || a.Height != b.Height || a.Decimation != b.Decimation) {
    throw std::invalid_argument(
        "FramePipeline: both detectors need the same frame size and decimation");
  }
  for (GpuDetector *d : {&Detector, &SecondDetector}) {
    m_pSlots.push_back(std::make_unique<Slot>());
    m_pSlots.back()->pDetector = d;
  }
  Start();
}

void FramePipeline::Start() {
  for (auto &WorkSlot : m_pSlots) {
    Slot *s = WorkSlot.get();
    s->Worker = std::thread([this, s] { WorkerLoop(*s); });
  }
}

FramePipeline::~FramePipeline() {
  // Drain first: joining while Detect() is running would destroy the members it uses.
  for (auto &WorkSlot : m_pSlots) {
    if (!WorkSlot->InFlight) continue;
    try {
      HarvestInFlight(*WorkSlot);
    } catch (...) {
      // A GPU error on the last frames must not escape a destructor.
    }
  }
  {
    std::lock_guard<std::mutex> Lock(m_Mu);
    m_Stop = true;
  }
  m_Cv.notify_all();
  for (auto &WorkSlot : m_pSlots) WorkSlot->Worker.join();
}

void FramePipeline::WorkerLoop(Slot &WorkSlot) {
  prof::SetThreadName("gpu-driver");
  for (;;) {
    const uint8_t *pFrame = nullptr;
    {
      std::unique_lock<std::mutex> Lock(m_Mu);
      m_Cv.wait(Lock, [&] { return WorkSlot.Running || m_Stop; });
      if (m_Stop && !WorkSlot.Running) return;
      pFrame = WorkSlot.pFrame;
    }

    std::exception_ptr Error;
    try {
      VKA_PROF_SCOPE("pipeline.gpu_pass");
      WorkSlot.pDetector->Detect(pFrame);
    } catch (...) {
      Error = std::current_exception();
    }

    {
      std::lock_guard<std::mutex> Lock(m_Mu);
      WorkSlot.Error = Error;
      WorkSlot.Running = false;
      WorkSlot.Finished = true;
    }
    m_Cv.notify_all();
  }
}

void FramePipeline::HarvestInFlight(Slot &WorkSlot) {
  std::exception_ptr Error;
  {
    // Time the CPU tail waited for the GPU pass.
    VKA_PROF_SCOPE("pipeline.wait_gpu");
    std::unique_lock<std::mutex> Lock(m_Mu);
    m_Cv.wait(Lock, [&] { return WorkSlot.Finished; });
    WorkSlot.Finished = false;
    Error = WorkSlot.Error;
    WorkSlot.Error = nullptr;
  }
  WorkSlot.InFlight = false;

  if (Error) {
    // The detector's results for this frame are undefined; drop it (m_HaveDone is unchanged).
    std::rethrow_exception(Error);
  }

  // The slot's worker is idle, so no lock is needed.
  GpuDetector &Detector = *WorkSlot.pDetector;
  std::swap(m_DoneExtents, Detector.LastSelectedExtents);
  // LastLineFitPoints is a non-owning span overwritten by the next Detect(), so it is copied.
  m_DonePoints.assign(Detector.LastLineFitPoints.begin(),
                      Detector.LastLineFitPoints.end());
  m_DoneProfile = Detector.GetLastProfile();
  m_pDoneFrame = WorkSlot.pDecodeFrame;
  m_DoneWidth = WorkSlot.Width;
  m_DoneHeight = WorkSlot.Height;
  m_DoneReversedBorder = WorkSlot.ReversedBorder;
  m_HaveDone = true;
}

const DetectionList *FramePipeline::DecodeHarvested() {
  if (!m_HaveDone) return nullptr;
  VKA_PROF_SCOPE("pipeline.cpu_tail");
  m_Quads = m_QuadDecode.Decode(m_DonePoints);
  return &m_TagDecoder.Decode(m_Quads, m_pDoneFrame, m_DoneWidth, m_DoneHeight, m_DoneReversedBorder);
}

const DetectionList *FramePipeline::Push(const uint8_t *pGreyFrame, uint32_t Width, uint32_t Height,
                                         bool ReversedBorder, const uint8_t *pDecodeFrame) {
  const DetectorConfig &Config = m_pSlots[m_Next]->pDetector->GetConfig();
  if (Width != Config.Width || Height != Config.Height) {
    throw std::invalid_argument("FramePipeline::Push: frame size differs from the detector's");
  }
  Slot &WorkSlot = *m_pSlots[m_Next];
  const bool Harvested = WorkSlot.InFlight;
  if (Harvested) HarvestInFlight(WorkSlot);

  WorkSlot.pFrame = pGreyFrame;
  WorkSlot.pDecodeFrame = pDecodeFrame != nullptr ? pDecodeFrame : pGreyFrame;
  WorkSlot.Width = Width;
  WorkSlot.Height = Height;
  WorkSlot.ReversedBorder = ReversedBorder;
  {
    std::lock_guard<std::mutex> Lock(m_Mu);
    WorkSlot.Running = true;
  }
  m_Cv.notify_all();
  WorkSlot.InFlight = true;
  m_Next = (m_Next + 1) % m_pSlots.size();

  // Runs on the caller's thread while the workers drive the GPU passes in flight.
  return Harvested ? DecodeHarvested() : nullptr;
}

bool FramePipeline::InUse(const uint8_t *pFrame) const {
  for (const auto &WorkSlot : m_pSlots) {
    if (WorkSlot->InFlight && (WorkSlot->pFrame == pFrame || WorkSlot->pDecodeFrame == pFrame)) return true;
  }
  return false;
}

const DetectionList *FramePipeline::Flush() {
  // Slots are used in turn, so the first one in flight from m_Next holds the oldest frame.
  for (size_t k = 0; k < m_pSlots.size(); ++k) {
    Slot &WorkSlot = *m_pSlots[(m_Next + k) % m_pSlots.size()];
    if (!WorkSlot.InFlight) continue;
    HarvestInFlight(WorkSlot);
    return DecodeHarvested();
  }
  m_HaveDone = false;
  return nullptr;
}

}  // namespace vkat
