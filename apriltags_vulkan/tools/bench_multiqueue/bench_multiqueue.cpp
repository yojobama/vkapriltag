// Simulates several cameras sharing one GPU: one Context (one VkDevice), and per stream a Lane
// (queue), GpuDetector, QuadDecode, TagDecoder and FramePipeline, fed by its own thread.
// Usage: bench_multiqueue --pgm <file> [--streams N] [--mode single|per-stream|alternate|auto]
//   [--iterations N] [--decimation N] [--cpu-threads N] [--fps N] [--family N] [--probe-margin G] [--import]
//   [--async-upload] [--depth 1|2]
// single: every stream shares queue 0. per-stream: one queue per stream on the primary family.
// alternate: queues interleaved across both compute families; auto: ContextOptions::ExpectedStreams
// with Context::StreamSlot. --fps paces each stream like a camera (0 = free-running). --depth 2
// gives each stream's FramePipeline a second detector on the same queue (two frames in flight).
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#ifdef _WIN32
#include <malloc.h>
#endif
#include <chrono>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "vkapriltag/FramePipeline.h"
#include "vkapriltag/TagDecoder.h"
#include "vkapriltag/apriltag_family.h"
#include "vkapriltag/common/pgm_io.h"
#include "vkapriltag/gpu/GpuDetector.h"
#include "vkapriltag/gpu/QuadDecode.h"
#include "vkapriltag/vk/Context.h"

namespace {

// Returns a new aligned block, or null on failure; free it with AlignedFree().
// Alignment: in bytes, a power of two.
// Bytes: the size, a multiple of Alignment.
void *AlignedAlloc(size_t Alignment, size_t Bytes) {
#ifdef _WIN32
  return _aligned_malloc(Bytes, Alignment);
#else
  return std::aligned_alloc(Alignment, Bytes);
#endif
}

// Frees a block from AlignedAlloc().
// p: the block; may be null.
void AlignedFree(void *p) {
#ifdef _WIN32
  _aligned_free(p);
#else
  std::free(p);
#endif
}

using Clock = std::chrono::steady_clock;
using Ms = std::chrono::duration<double, std::milli>;

struct Stream {
  std::unique_ptr<vkat::vk::Lane> pLane;
  std::unique_ptr<vkat::vk::Lane> pTransferLane;
  // The second detector's own lanes on the same queues (a Lane is not thread-safe).
  std::unique_ptr<vkat::vk::Lane> pLane2, pTransferLane2;
  std::unique_ptr<vkat::GpuDetector> pDetector, pDetector2;
  std::unique_ptr<vkat::QuadDecode> pQuadDecode;
  vkat::TagDecoderConfig DecoderConfig;
  std::unique_ptr<vkat::TagDecoder> pTagDecoder;
  std::unique_ptr<vkat::FramePipeline> pPipeline;
  // Aligned so they can be imported; depth + 1 of them are used in turn.
  uint8_t *pFrames[3] = {nullptr, nullptr, nullptr};
  size_t FrameAlloc = 0;
  std::vector<double> LatencyMs;
  int Late = 0;

  // Releases users before what they use: pipeline and decoders, detector (and its imports), frames.
  ~Stream() {
    pPipeline.reset();
    pTagDecoder.reset();
    pDetector2.reset();
    pDetector.reset();
    for (uint8_t *pFrame : pFrames) AlignedFree(pFrame);
  }
};

std::mutex g_ExpectedMutex;
std::vector<int> g_ExpectedIds;
bool g_HaveExpected = false;
std::atomic<int> g_Mismatches{0};

// Returns the detections' tag ids in ascending order.
// Detections: the detections of one frame.
std::vector<int> SortedIds(const vkat::DetectionList &Detections) {
  std::vector<int> Ids;
  for (const vkat::Detection &d : Detections) Ids.push_back(d.Id);
  std::sort(Ids.begin(), Ids.end());
  return Ids;
}

// Keeps the first call's tag ids as the expected ones and counts later calls that differ in g_Mismatches. Thread-safe.
// Detections: the detections of one frame.
void CheckResult(const vkat::DetectionList &Detections) {
  const std::vector<int> Ids = SortedIds(Detections);
  std::lock_guard<std::mutex> Lock(g_ExpectedMutex);
  if (!g_HaveExpected) {
    g_ExpectedIds = Ids;
    g_HaveExpected = true;
  } else if (Ids != g_ExpectedIds) {
    g_Mismatches.fetch_add(1);
  }
}

}  // namespace

// Runs the streams and prints throughput and latency. Returns 0, 1 on an error or 2 if the detections ever differed.
// Argc: the number of command line arguments.
// pArgv: the options listed at the top of the file.
int main(int Argc, char **pArgv) {
  std::string PgmPath, Mode = "per-stream";
  int Streams = 1, Iterations = 300, CpuThreads = 0, QueueFamily = -1;
  double Fps = 0.0;
  bool AsyncUpload = false;  // stage-copy the frame on a transfer-only queue
  bool ImportFrames = false;  // zero-copy host-pointer import of the frame buffers
  uint32_t Decimation = 2;
  float ProbeMargin = 0.0f;  // TagDecoder margin gate, grey levels (0 = off)
  int Depth = 1;  // frames in flight per stream's FramePipeline

  for (int i = 1; i < Argc; ++i) {
    const std::string Arg = pArgv[i];
    auto Next = [&]() -> std::string { return i + 1 < Argc ? pArgv[++i] : std::string(); };
    if (Arg == "--pgm") {
      PgmPath = Next();
    } else if (Arg == "--streams") {
      Streams = std::max(1, std::stoi(Next()));
    } else if (Arg == "--mode") {
      Mode = Next();
    } else if (Arg == "--iterations") {
      Iterations = std::max(1, std::stoi(Next()));
    } else if (Arg == "--decimation") {
      Decimation = static_cast<uint32_t>(std::max(1, std::stoi(Next())));
    } else if (Arg == "--cpu-threads") {
      CpuThreads = std::max(1, std::stoi(Next()));
    } else if (Arg == "--fps") {
      Fps = std::stod(Next());
    } else if (Arg == "--family") {
      QueueFamily = std::stoi(Next());
    } else if (Arg == "--import") {
      ImportFrames = true;
    } else if (Arg == "--probe-margin") {
      ProbeMargin = std::stof(Next());
    } else if (Arg == "--async-upload") {
      AsyncUpload = true;
    } else if (Arg == "--depth") {
      Depth = std::min(2, std::max(1, std::stoi(Next())));
    } else {
      std::cerr << "Unknown argument: " << Arg << std::endl;
      return 1;
    }
  }
  if (PgmPath.empty() || (Mode != "single" && Mode != "per-stream" && Mode != "alternate" && Mode != "auto")) {
    std::cerr << "Usage: bench_multiqueue --pgm <file> [--streams N] "
                 "[--mode single|per-stream|alternate|auto] [--iterations N] [--decimation N] "
                 "[--cpu-threads N] [--fps N] [--family N] [--probe-margin G] [--import] "
                 "[--async-upload] [--depth 1|2]\n";
    return 1;
  }
  if (CpuThreads == 0) {
    CpuThreads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()) / Streams);
  }

  std::vector<uint8_t> Grey;
  uint32_t Width = 0, Height = 0;
  if (!vkat::LoadGreyPgm(PgmPath, &Grey, &Width, &Height)) {
    std::cerr << "Failed to load PGM: " << PgmPath << std::endl;
    return 1;
  }
  const vkat::Family *tf = nullptr;
  if (!SetupTagFamily(&tf, "tag36h11")) return 1;

  vkat::DetectorConfig Config;
  Config.Width = Width;
  Config.Height = Height;
  Config.Decimation = Decimation;
  Config.TagWidth = static_cast<uint32_t>(tf->WidthAtBorder);
  Config.ReversedBorder = tf->ReversedBorder;
  Config.NormalBorder = !tf->ReversedBorder;

  int ExitStatus = 0;
  try {
    vkat::vk::ContextOptions Opts;
    Opts.QueueFamily = QueueFamily;
    Opts.QueuesPerFamily = (Mode == "auto") ? 1u : static_cast<uint32_t>(Streams);
    Opts.UseTransferFamily = AsyncUpload;
    Opts.UseSecondaryComputeFamily = (Mode == "alternate");
    if (Mode == "auto") Opts.ExpectedStreams = static_cast<uint32_t>(Streams);
    vkat::vk::Context Ctx(Opts);
    const size_t QueueCount = Ctx.GetQueueCount();
    if (ImportFrames && !Ctx.GetCaps().HasExternalMemoryHost) {
      std::cerr << "warning: VK_EXT_external_memory_host unavailable; --import ignored\n";
      ImportFrames = false;
    }
    // Declared after the Context so the streams are destroyed first, also when an exception unwinds.
    std::vector<Stream> Pool(static_cast<size_t>(Streams));

    // Queue slot per stream.
    std::vector<size_t> Slots;
    for (size_t q = 0; q < Ctx.GetQueueCount(); ++q) {
      if (Mode == "alternate" || Mode == "auto" || Ctx.GetQueueSlotFamily(q) == Ctx.GetQueueFamily())
        Slots.push_back(q);
    }

    for (int s = 0; s < Streams; ++s) {
      Stream &st = Pool[static_cast<size_t>(s)];
      const size_t Slot = (Mode == "single") ? 0
                          : (Mode == "auto")  ? Ctx.StreamSlot(static_cast<size_t>(s))
                                              : Slots[static_cast<size_t>(s) % Slots.size()];
      st.pLane = Ctx.CreateLane(Slot);
      if (AsyncUpload) {
        if (Ctx.GetTransferQueueCount() == 0) {
          std::cerr << "warning: no transfer-only queue family; --async-upload ignored\n";
          AsyncUpload = false;
        } else {
          st.pTransferLane = Ctx.CreateTransferLane(static_cast<size_t>(s));
        }
      }
      st.pDetector = std::make_unique<vkat::GpuDetector>(
          Ctx, *st.pLane, st.pTransferLane.get(), Config);
      st.pQuadDecode = std::make_unique<vkat::QuadDecode>(Config);
      st.DecoderConfig.pFamilies = {tf};
      st.DecoderConfig.RefineQuadEdges = true;
      st.pTagDecoder = std::make_unique<vkat::TagDecoder>(
          st.DecoderConfig, Decimation, static_cast<uint32_t>(CpuThreads), ProbeMargin);
      if (Depth == 2) {
        st.pLane2 = Ctx.CreateLane(Slot);
        if (st.pTransferLane) st.pTransferLane2 = Ctx.CreateTransferLane(static_cast<size_t>(s));
        st.pDetector2 = std::make_unique<vkat::GpuDetector>(
            Ctx, *st.pLane2, st.pTransferLane2.get(), Config);
        st.pPipeline = std::make_unique<vkat::FramePipeline>(
            *st.pDetector, *st.pDetector2, *st.pQuadDecode, *st.pTagDecoder);
      } else {
        st.pPipeline = std::make_unique<vkat::FramePipeline>(
            *st.pDetector, *st.pQuadDecode, *st.pTagDecoder);
      }
      const size_t Align = std::max<size_t>(4096, Ctx.GetCaps().MinHostPointerAlignment);
      st.FrameAlloc = (Grey.size() + Align - 1) / Align * Align;
      for (int b = 0; b <= Depth; ++b) {
        st.pFrames[b] = static_cast<uint8_t *>(AlignedAlloc(Align, st.FrameAlloc));
        std::memset(st.pFrames[b], 0, st.FrameAlloc);
        std::memcpy(st.pFrames[b], Grey.data(), Grey.size());
        if (ImportFrames) st.pDetector->ImportHostFrame(st.pFrames[b], st.FrameAlloc);
        if (ImportFrames && st.pDetector2) st.pDetector2->ImportHostFrame(st.pFrames[b], st.FrameAlloc);
      }
      st.LatencyMs.reserve(static_cast<size_t>(Iterations));
    }

    for (Stream &st : Pool) {  // warm-up, serial
      for (int i = 0; i < 20; ++i) {
        const vkat::DetectionList *r = st.pPipeline->Push(st.pFrames[i % (Depth + 1)], Width, Height,
                                                          Config.ReversedBorder);
        if (r != nullptr) CheckResult(*r);
      }
      while (const vkat::DetectionList *r = st.pPipeline->Flush()) CheckResult(*r);
    }

    std::atomic<int> Ready{0};
    std::atomic<bool> go{false};
    Clock::time_point Start;
    std::vector<std::thread> Threads;
    const double PeriodMs = Fps > 0.0 ? 1000.0 / Fps : 0.0;
    for (Stream &st : Pool) {
      Threads.emplace_back([&, sp = &st] {
        Ready.fetch_add(1);
        while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
        std::vector<Clock::time_point> Pushed(static_cast<size_t>(Iterations));
        for (int k = 0; k < Iterations; ++k) {
          if (PeriodMs > 0.0) {
            const auto Due = Start + std::chrono::duration_cast<Clock::duration>(Ms(PeriodMs * k));
            std::this_thread::sleep_until(Due);
            if (Ms(Clock::now() - Due).count() > 0.5 * PeriodMs) ++sp->Late;
          }
          Pushed[static_cast<size_t>(k)] = Clock::now();
          const vkat::DetectionList *r = sp->pPipeline->Push(sp->pFrames[k % (Depth + 1)], Width, Height,
                                                             Config.ReversedBorder);
          if (r != nullptr && k >= Depth) {
            sp->LatencyMs.push_back(
                Ms(Clock::now() - Pushed[static_cast<size_t>(k - Depth)]).count());
            CheckResult(*r);
          }
        }
        // The frames still in flight finish in push order.
        size_t Drained = static_cast<size_t>(std::max(0, Iterations - Depth));
        while (const vkat::DetectionList *r = sp->pPipeline->Flush()) {
          sp->LatencyMs.push_back(Ms(Clock::now() - Pushed[Drained++]).count());
          CheckResult(*r);
        }
      });
    }
    while (Ready.load() < Streams) std::this_thread::yield();
    Start = Clock::now();
    go.store(true, std::memory_order_release);
    for (std::thread &t : Threads) t.join();
    const double WallS = std::chrono::duration<double>(Clock::now() - Start).count();

    std::vector<double> All;
    int Late = 0;
    for (const Stream &st : Pool) {
      All.insert(All.end(), st.LatencyMs.begin(), st.LatencyMs.end());
      Late += st.Late;
    }
    std::sort(All.begin(), All.end());
    const double TotalFps = static_cast<double>(Streams) * Iterations / WallS;
    std::cout << "mode=" << Mode << " streams=" << Streams << " queues=" << QueueCount
              << " cpu_threads=" << CpuThreads << " target_fps=" << Fps
              << " import=" << ImportFrames << " async_upload=" << AsyncUpload
              << " depth=" << Depth
              << " total_fps=" << TotalFps
              << " per_stream_fps=" << TotalFps / Streams
              << " latency_med_ms=" << All[All.size() / 2]
              << " latency_p99_ms=" << All[static_cast<size_t>(All.size() * 0.99)]
              << " late=" << Late << " mismatches=" << g_Mismatches.load() << std::endl;
    ExitStatus = g_Mismatches.load() == 0 ? 0 : 2;
  } catch (const std::exception &e) {
    std::cerr << "Failed: " << e.what() << std::endl;
    ExitStatus = 1;
  }
  TeardownTagFamily(&tf, "tag36h11");
  return ExitStatus;
}
