#include "vkapriltag/Detector.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <iterator>
#include <stdexcept>
#include <utility>

#include "vkapriltag/FramePipeline.h"
#include "vkapriltag/PoseEstimator.h"
#include "vkapriltag/TagDecoder.h"
#include "vkapriltag/TrackingDetector.h"
#include "vkapriltag/common/Errors.h"
#include "vkapriltag/common/Profiler.h"
#include "vkapriltag/gpu/GpuDetector.h"
#include "vkapriltag/gpu/GpuPolisher.h"
#include "vkapriltag/gpu/GpuRefiner.h"
#include "vkapriltag/gpu/MultiLevelDetector.h"
#include "vkapriltag/gpu/QuadDecode.h"
#include "vkapriltag/vk/Context.h"

namespace vkat {

namespace {

using Clock = std::chrono::steady_clock;

// Returns the milliseconds from one time to another.
// a: the start.
// b: the end.
double Ms(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }

// Calls a function and returns its result; every exception it lets out is turned into an Error.
// f: the function, without arguments.
template <typename F>
auto Guard(F &&f) -> decltype(f()) {
  try {
    return f();
  } catch (const Error &) {
    throw;
  } catch (const std::invalid_argument &e) {
    throw Error(ErrorCode::kInvalidArgument, e.what());
  } catch (const DeviceError &e) {
    throw Error(ErrorCode::kDevice, e.what());
  } catch (const UnsupportedError &e) {
    throw Error(ErrorCode::kUnsupported, e.what());
  } catch (const std::exception &e) {
    throw Error(ErrorCode::kRuntime, e.what());
  }
}

// Throws an Error.
// Code: the kind of failure.
// Message: what went wrong.
[[noreturn]] void Fail(ErrorCode Code, const std::string &Message) { throw Error(Code, Message); }

}  // namespace

struct Device::Impl {
  std::unique_ptr<vk::Context> pContext;
};

// The devices that exist; the last one to go writes the trace.
static std::atomic<int> g_LiveDevices{0};

Device::Device() : m_pImpl(std::make_unique<Impl>()) { ++g_LiveDevices; }

Device::~Device() {
  m_pImpl.reset();
  if (--g_LiveDevices == 0 && !prof::EnvTracePath().empty()) prof::WriteTrace(prof::EnvTracePath());
}

std::vector<DeviceInfo> Device::List() {
  return Guard([] {
    std::vector<DeviceInfo> Out;
    for (vk::ListedDevice &d : vk::Context::ListDevices()) {
      DeviceInfo Info;
      Info.Index = d.Index;
      Info.Name = std::move(d.Name);
      Info.Uuid = std::move(d.Uuid);
      switch (d.Type) {
        case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: Info.Type = DeviceType::kDiscrete; break;
        case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: Info.Type = DeviceType::kIntegrated; break;
        case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: Info.Type = DeviceType::kVirtual; break;
        case VK_PHYSICAL_DEVICE_TYPE_CPU: Info.Type = DeviceType::kCpu; break;
        default: break;
      }
      Out.push_back(std::move(Info));
    }
    return Out;
  });
}

std::shared_ptr<Device> Device::Create(const DeviceOptions &DeviceSettings) {
  return Guard([&] {
    prof::EnableFromEnv();
    vk::ContextOptions co;
    co.DeviceIndex = DeviceSettings.DeviceIndex;
    co.AllowCpuDevice = DeviceSettings.AllowCpuDevice;
    co.ExpectedStreams = std::max(1u, DeviceSettings.ExpectedStreams);
    co.Verbose = DeviceSettings.Verbose;
    std::shared_ptr<Device> pDevice(new Device());
    pDevice->m_pImpl->pContext = std::make_unique<vk::Context>(co);
    return pDevice;
  });
}

std::string Device::Describe() const { return m_pImpl->pContext->DescribeDevice(); }

struct Detector::Impl {
  DetectorOptions DetectorSettings;
  std::shared_ptr<Device> pDevice;
  std::vector<const Family *> pFamilies;
  DetectorConfig Config;
  std::shared_ptr<WorkerPool> pPool;
  // Greyscale copies of frames; declared before the stages, whose destructors may still read them.
  std::vector<std::vector<uint8_t>> Copies;
  const uint8_t *pLastCopy = nullptr;
  std::vector<const uint8_t *> pYuyvFrames;  // keys of the imported YUYV frames
  std::unique_ptr<vk::Lane> pLane, pLaneSecond;
  std::unique_ptr<GpuDetector> pGpu, pGpuSecond;
  std::unique_ptr<QuadDecode> pQuad;
  std::unique_ptr<TagDecoder> pDecoder;
  std::unique_ptr<FramePipeline> pPipeline;
  std::unique_ptr<TrackingDetector> pTracker;
  std::unique_ptr<MultiLevelDetector> pMulti;
  std::unique_ptr<PoseEstimator> pPose;
  Result RunResult;

  // Checks the options and builds the stages the mode needs. Throws for options that are out of range or cannot be
  // combined.
  // o: the detector's options.
  // d: the device to share; null opens one.
  explicit Impl(const DetectorOptions &o, std::shared_ptr<Device> d) : DetectorSettings(o), pDevice(std::move(d)) {
    if (DetectorSettings.Width == 0 || DetectorSettings.Height == 0) Fail(ErrorCode::kInvalidArgument, "width and height must be set");
    if (DetectorSettings.Decimation == 0) Fail(ErrorCode::kInvalidArgument, "decimation must be at least 1");
    if (DetectorSettings.Families.empty() || DetectorSettings.Families.size() > 8) {
      Fail(ErrorCode::kInvalidArgument, "between 1 and 8 families are needed");
    }
    if (!std::isfinite(DetectorSettings.ProbeMargin) || DetectorSettings.ProbeMargin < 0.0f) {
      Fail(ErrorCode::kInvalidArgument, "ProbeMargin must be finite and not negative");
    }
    if (!std::isfinite(DetectorSettings.TagSize) || DetectorSettings.TagSize < 0.0) {
      Fail(ErrorCode::kInvalidArgument, "TagSize must be finite and not negative");
    }
    if (DetectorSettings.MinWhiteBlackDiff > 255) Fail(ErrorCode::kInvalidArgument, "MinWhiteBlackDiff must be at most 255");
    if (DetectorSettings.DetectionMode == Mode::kPipelined && DetectorSettings.PipelineDepth != 1 && DetectorSettings.PipelineDepth != 2) {
      Fail(ErrorCode::kInvalidArgument, "PipelineDepth must be 1 or 2");
    }
    if (!DetectorSettings.Levels.empty() && DetectorSettings.DetectionMode != Mode::kSync) {
      Fail(ErrorCode::kUnsupported, "levels need mode kSync");
    }
    for (const std::string &Name : DetectorSettings.Families) {
      const Family *f = Family::ByName(Name);
      if (f == nullptr) Fail(ErrorCode::kInvalidArgument, "unknown tag family " + Name);
      pFamilies.push_back(f);
    }
    for (const Family *f : pFamilies) {
      if (f->WidthAtBorder != pFamilies[0]->WidthAtBorder || f->ReversedBorder != pFamilies[0]->ReversedBorder) {
        Fail(ErrorCode::kUnsupported, "families in one detector must share their border width and polarity");
      }
    }
    const bool SharedDevice = pDevice != nullptr;
    if (!pDevice) pDevice = Device::Create();
    vk::Context &Ctx = pDevice->GetImpl().pContext ? *pDevice->GetImpl().pContext : throw Error(ErrorCode::kDevice, "no device");

    Config.Width = DetectorSettings.Width;
    Config.Height = DetectorSettings.Height;
    Config.Decimation = DetectorSettings.Decimation;
    Config.TagWidth = static_cast<uint32_t>(pFamilies[0]->WidthAtBorder);
    Config.ReversedBorder = pFamilies[0]->ReversedBorder;
    Config.NormalBorder = !pFamilies[0]->ReversedBorder;
    Config.SmallTagRescue = DetectorSettings.SmallTagRescue;
    Config.HullQuad = DetectorSettings.HullQuad;
    Config.MinWhiteBlackDiff = DetectorSettings.MinWhiteBlackDiff;
    Config.MinClusterPixels = DetectorSettings.MinClusterPixels;
    Config.MinTagPixels = DetectorSettings.MinTagPixels;
    Config.ProbeMargin = DetectorSettings.ProbeMargin;
    Config.CpuThreads = DetectorSettings.CpuThreads;
    Config.MaxBoundaryPoints = DetectorSettings.MaxBoundaryPoints;
    Config.CpuBigCores = DetectorSettings.PinToBigCores;
    Config.GpuRefine = DetectorSettings.GpuRefine;
    Config.GpuPolish = DetectorSettings.GpuPolish;
    Config.CpuThreshold = DetectorSettings.CpuThreshold;
    if (DetectorSettings.PollForCompletion != Toggle::kAuto) Config.PollForCompletion = DetectorSettings.PollForCompletion == Toggle::kOn;

    TagDecoderConfig DecoderConfig;
    DecoderConfig.pFamilies = pFamilies;
    DecoderConfig.RefineQuadEdges = DetectorSettings.RefineEdges;

    vk::Lane *pDefaultLane = &Ctx.GetDefaultLane();
    if (SharedDevice || DetectorSettings.Stream > 0) {
      // Detectors on a shared device never share a lane; streams beyond the queue count wrap onto the queues.
      pLane = Ctx.CreateLane(Ctx.StreamSlot(DetectorSettings.Stream));
      pDefaultLane = pLane.get();
    }

    pPool = MakeWorkerPool(Config);
    uint32_t Decimation = DetectorSettings.Decimation;
    if (!DetectorSettings.Levels.empty()) {
      std::vector<LevelSpec> Specs;
      Decimation = 1;
      for (const Level &l : DetectorSettings.Levels) {
        LevelSpec Spec;
        Spec.Decimation = l.Decimation;
        Spec.Box = l.Box;
        Spec.MinTagPixels = l.MinTagPixels != 0 ? l.MinTagPixels : DetectorSettings.MinTagPixels;
        Spec.MaxTagPixels = l.MaxTagPixels;
        Specs.push_back(Spec);
        Decimation = std::max(Decimation, l.Decimation);
      }
      pMulti = std::make_unique<MultiLevelDetector>(Ctx, Config, Specs, pDefaultLane);
    }

    if (DetectorSettings.DetectionMode == Mode::kTracking) {
      TrackingConfig Tracking;
      Tracking.Enabled = true;
      Tracking.Async = DetectorSettings.TrackingAsync;
      pTracker = std::make_unique<TrackingDetector>(Ctx, DecoderConfig, Config, Tracking, pDefaultLane);
      if (DetectorSettings.Polish) pTracker->SetPolish(true);
    } else {
      pDecoder = std::make_unique<TagDecoder>(DecoderConfig, Decimation, DetectorSettings.CpuThreads, DetectorSettings.ProbeMargin,
                                              Config.PoolOptions(), false, DetectorSettings.SmallTagRescue, pPool);
      if (DetectorSettings.Polish) pDecoder->SetPolish(true);
      if (!pMulti) {
        pGpu = std::make_unique<GpuDetector>(Ctx, *pDefaultLane, Config);
        pQuad = std::make_unique<QuadDecode>(Config, pPool);
        // A pipeline runs its stages at once, so there the pool is not free while a frame is decimated.
        if (DetectorSettings.DetectionMode != Mode::kPipelined) pGpu->SetDecimationPool(pPool);
        if (DetectorSettings.DetectionMode == Mode::kSync) {
          auto pRefiner = GpuRefiner::Create(Ctx, *pDefaultLane, Config);
          pGpu->SetRefiner(pRefiner);
          pDecoder->SetGpuRefiner(pRefiner);
          if (pDecoder->IsPolish()) pDecoder->SetGpuPolisher(GpuPolisher::Create(Ctx, *pDefaultLane, Config));
        }
        if (DetectorSettings.DetectionMode == Mode::kPipelined) {
          if (DetectorSettings.PipelineDepth == 2) {
            // A lane is used by one thread at a time, so the second detector gets its own lane on the same queue.
            pLaneSecond = Ctx.CreateSiblingLane(*pDefaultLane);
            if (!pLaneSecond) Fail(ErrorCode::kUnsupported, "PipelineDepth 2 needs a second lane");
            pGpuSecond = std::make_unique<GpuDetector>(Ctx, *pLaneSecond, Config);
            pPipeline = std::make_unique<FramePipeline>(*pGpu, *pGpuSecond, *pQuad, *pDecoder);
          } else {
            pPipeline = std::make_unique<FramePipeline>(*pGpu, *pQuad, *pDecoder);
          }
        }
      }
    }
    if (DetectorSettings.TagSize > 0.0) {
      pPose = std::make_unique<PoseEstimator>(DetectorSettings.Intrinsics, DetectorSettings.TagSize, DetectorSettings.CpuThreads,
                                              PoseEstimator::kDefaultConvergenceTol, pPool);
    }
  }

  // Returns the GPU stage that frames are imported into. Fails in multi-level mode, which has none.
  GpuDetector &AnyGpu() {
    if (pGpu) return *pGpu;
    if (pTracker) return pTracker->GetGpu();
    Fail(ErrorCode::kUnsupported, "frames cannot be imported in multi-level mode");
  }

  // Fails if a buffer to import is null or smaller than the frame.
  // pKey: the pointer Detect() will be given.
  // Bytes: size of the buffer.
  // BytesPerPixel: 1 for greyscale, 2 for YUYV.
  void CheckImport(const uint8_t *pKey, size_t Bytes, size_t BytesPerPixel) const {
    if (pKey == nullptr) Fail(ErrorCode::kInvalidArgument, "the frame is null");
    if (Bytes < BytesPerPixel * DetectorSettings.Width * DetectorSettings.Height) {
      Fail(ErrorCode::kInvalidArgument, "the imported buffer is smaller than the frame");
    }
  }

  // Puts a frame's detections into RunResult, estimates the poses if pose is on and records the times.
  // List: the frame's detections.
  // Start: when the call on the detector began.
  void Publish(const DetectionList &List, Clock::time_point Start) {
    RunResult.Detections.assign(List.begin(), List.end());
    RunResult.Ready = true;
    RunResult.Poses.clear();
    const auto Pose = Clock::now();
    if (pPose && !RunResult.Detections.empty()) pPose->EstimateAll(RunResult.Detections, RunResult.Poses);
    const auto End = Clock::now();
    RunResult.FrameTiming.PoseMs = pPose ? Ms(Pose, End) : 0.0;
    RunResult.FrameTiming.TotalMs = Ms(Start, End);
  }

  // Publishes the frame the pipeline just finished, or an empty result when there is none.
  // pList: its detections, or null.
  // Start: when the call on the detector began.
  void PublishPipelined(const DetectionList *pList, Clock::time_point Start) {
    RunResult.FrameTiming.GpuMs = pPipeline->GetLastProfile().TotalMs;
    RunResult.FrameTiming.Submits = pPipeline->GetLastProfile().Submits;
    RunResult.FrameTiming.Candidates = static_cast<uint32_t>(pPipeline->GetLastQuads().size());
    if (pList != nullptr) {
      Publish(*pList, Start);
      return;
    }
    RunResult.Ready = false;
    RunResult.Detections.clear();
    RunResult.Poses.clear();
    RunResult.FrameTiming = Timing();
    RunResult.FrameTiming.TotalMs = Ms(Start, Clock::now());
  }

  // Returns a Width * Height buffer that no frame in flight reads, adding one if all are in use.
  uint8_t *AcquireCopy() {
    const auto Busy = [&](const uint8_t *p) {
      return pPipeline ? pPipeline->InUse(p) : pTracker != nullptr && p == pLastCopy;
    };
    auto it = std::find_if(Copies.begin(), Copies.end(), [&](const auto &c) { return !Busy(c.data()); });
    if (it == Copies.end()) {
      Copies.emplace_back(static_cast<size_t>(DetectorSettings.Width) * DetectorSettings.Height);
      it = std::prev(Copies.end());
    }
    pLastCopy = it->data();
    return it->data();
  }

  // Returns whether a stage goes on reading the caller's frame after Detect() has returned.
  bool KeepsFrame() const { return pPipeline || (pTracker && pTracker->IsAsync() && !pTracker->GetTracking().AsyncCopy); }

  // Detects one frame with whatever stages the mode uses and returns RunResult. Fails for a bad stride.
  // pGrey: the caller's frame, or the key of an imported one.
  // Stride: bytes between rows; 0 means tightly packed.
  // Copy: the caller may change the frame once the call returns.
  const Result &Run(const uint8_t *pGrey, size_t Stride, bool Copy) {
    const auto Start = Clock::now();
    RunResult.FrameTiming = Timing();
    const size_t Width = DetectorSettings.Width;
    const bool Yuyv = std::find(pYuyvFrames.begin(), pYuyvFrames.end(), pGrey) != pYuyvFrames.end();
    if (Yuyv && Stride != 0) Fail(ErrorCode::kInvalidArgument, "an imported YUYV frame has no stride");
    if (Stride == 0) Stride = Width;
    if (Stride < Width) Fail(ErrorCode::kInvalidArgument, "the stride is smaller than the width");
    Copy = Copy && KeepsFrame();
    const uint8_t *pFrame = pGrey;   // what the GPU reads
    const uint8_t *pDecode = pGrey;  // what the CPU reads
    if (Yuyv) {
      uint8_t *pLuma = AcquireCopy();
      const size_t Pixels = Width * DetectorSettings.Height;
      for (size_t i = 0; i < Pixels; ++i) pLuma[i] = pGrey[2 * i];
      pDecode = pLuma;
      if (Copy) pFrame = pLuma;
    } else if (Stride != Width || Copy) {
      uint8_t *pPacked = AcquireCopy();
      for (uint32_t y = 0; y < DetectorSettings.Height; ++y) std::memcpy(pPacked + y * Width, pGrey + y * Stride, Width);
      pFrame = pDecode = pPacked;
    }

    if (pTracker) {
      Publish(pTracker->Detect(pFrame), Start);
    } else if (pPipeline) {
      PublishPipelined(pPipeline->Push(pFrame, DetectorSettings.Width, DetectorSettings.Height, Config.ReversedBorder, pDecode), Start);
    } else if (pMulti) {
      const auto t0 = Clock::now();
      const std::vector<DetectedQuad> Quads = pMulti->Detect(pFrame);
      const auto t1 = Clock::now();
      RunResult.FrameTiming.GpuMs = pMulti->GetLastGpuMs();
      RunResult.FrameTiming.QuadMs = Ms(t0, t1) - RunResult.FrameTiming.GpuMs;
      RunResult.FrameTiming.Candidates = static_cast<uint32_t>(Quads.size());
      const DetectionList &List = pDecoder->Decode(Quads, pFrame, DetectorSettings.Width, DetectorSettings.Height, Config.ReversedBorder);
      RunResult.FrameTiming.DecodeMs = Ms(t1, Clock::now());
      Publish(List, Start);
    } else {
      pGpu->Detect(pFrame);
      const auto t1 = Clock::now();
      RunResult.FrameTiming.GpuMs = pGpu->GetLastProfile().TotalMs;
      RunResult.FrameTiming.Submits = pGpu->GetLastProfile().Submits;
      const std::vector<DetectedQuad> Quads = pQuad->Decode(pGpu->LastLineFitPoints);
      const auto t2 = Clock::now();
      RunResult.FrameTiming.QuadMs = Ms(t1, t2);
      RunResult.FrameTiming.Candidates = static_cast<uint32_t>(Quads.size());
      const DetectionList &List = pDecoder->Decode(Quads, pDecode, DetectorSettings.Width, DetectorSettings.Height, Config.ReversedBorder);
      RunResult.FrameTiming.DecodeMs = Ms(t2, Clock::now());
      Publish(List, Start);
    }
    return RunResult;
  }
};

Detector::Detector(const DetectorOptions &DetectorSettings) : Detector(DetectorSettings, nullptr) {}

Detector::Detector(const DetectorOptions &DetectorSettings, std::shared_ptr<Device> pDevice)
    : m_pImpl(Guard([&] { return std::make_unique<Impl>(DetectorSettings, std::move(pDevice)); })) {}

Detector::~Detector() = default;

const Result &Detector::Detect(const uint8_t *pGrey, size_t Stride) {
  if (pGrey == nullptr) throw Error(ErrorCode::kInvalidArgument, "the frame is null");
  return Guard([&]() -> const Result & { return m_pImpl->Run(pGrey, Stride, false); });
}

const Result &Detector::DetectCopy(const uint8_t *pGrey, size_t Stride) {
  if (pGrey == nullptr) throw Error(ErrorCode::kInvalidArgument, "the frame is null");
  return Guard([&]() -> const Result & { return m_pImpl->Run(pGrey, Stride, true); });
}

const Result &Detector::Flush() {
  return Guard([&]() -> const Result & {
    if (m_pImpl->pPipeline) {
      const auto Start = Clock::now();
      m_pImpl->RunResult.FrameTiming = Timing();
      m_pImpl->PublishPipelined(m_pImpl->pPipeline->Flush(), Start);
    }
    return m_pImpl->RunResult;
  });
}

void Detector::ImportHostFrame(const uint8_t *pMemory, size_t Bytes) {
  Guard([&] {
    m_pImpl->CheckImport(pMemory, Bytes, 1);
    m_pImpl->AnyGpu().ImportHostFrame(pMemory, Bytes);
    if (m_pImpl->pGpuSecond) m_pImpl->pGpuSecond->ImportHostFrame(pMemory, Bytes);
  });
}

void Detector::ImportDmaBufFrame(const uint8_t *pKey, int DmabufFd, size_t Bytes, bool Yuyv) {
  Guard([&] {
    m_pImpl->CheckImport(pKey, Bytes, Yuyv ? 2 : 1);
    if (Yuyv && m_pImpl->pTracker) Fail(ErrorCode::kUnsupported, "YUYV frames cannot be imported in mode kTracking");
    m_pImpl->AnyGpu().ImportDmaBufFrame(pKey, DmabufFd, Bytes, Yuyv);
    if (m_pImpl->pGpuSecond) m_pImpl->pGpuSecond->ImportDmaBufFrame(pKey, DmabufFd, Bytes, Yuyv);
    if (Yuyv) m_pImpl->pYuyvFrames.push_back(pKey);
  });
}

void Detector::Reset() {
  if (m_pImpl->pTracker) m_pImpl->pTracker->Reset();
}

uint32_t Detector::GetWidth() const { return m_pImpl->DetectorSettings.Width; }
uint32_t Detector::GetHeight() const { return m_pImpl->DetectorSettings.Height; }

std::string Detector::Describe() const {
  std::string s = m_pImpl->pDevice->Describe();
  if (m_pImpl->pGpu) s += "; " + m_pImpl->pGpu->DescribeSizing();
  return s;
}

}  // namespace vkat
