// The public Detector: every mode, pose, strided input, a shared device and the errors.
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifdef __linux__
#include <fcntl.h>
#include <linux/dma-buf.h>
#include <linux/dma-heap.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

#define STB_IMAGE_IMPLEMENTATION
#include "eval_common.h"
#include "test_check.h"
#include "vkapriltag/Detector.h"
#include "vkapriltag/Types.h"
#include "vkapriltag/common/Options.h"
#include "vkapriltag/vk/Context.h"

namespace av = vkat;

namespace {

std::string g_Corpus;
bool g_GpuOptions = false;  // --gpu-options

// Returns the PNG files of one scenario of the corpus as grey images, in name order.
// pScenario: the directory below the corpus.
std::vector<eval::Image> Frames(const char *pScenario) {
  std::vector<std::filesystem::path> Files;
  for (const auto &e : std::filesystem::directory_iterator(std::filesystem::path(g_Corpus) / pScenario)) {
    if (e.path().extension() == ".png") Files.push_back(e.path());
  }
  std::sort(Files.begin(), Files.end());
  std::vector<eval::Image> InputFrames;
  for (const auto &f : Files) InputFrames.push_back(eval::LoadGrey(f.string()));
  return InputFrames;
}

// Returns detector options for the size of an image, with the GPU options on under --gpu-options.
// Im: the image whose size the frames have.
av::DetectorOptions Options(const eval::Image &Im) {
  av::DetectorOptions o;
  o.Width = static_cast<uint32_t>(Im.Width);
  o.Height = static_cast<uint32_t>(Im.Height);
  o.GpuRefine = g_GpuOptions;
  o.GpuPolish = g_GpuOptions;
  o.Polish = g_GpuOptions;
  return o;
}

// Returns the ids of the detections of a result.
// r: the result.
std::multiset<int> Ids(const av::Result &r) {
  std::multiset<int> FoundIds;
  for (const av::Detection &d : r.Detections) FoundIds.insert(d.Id);
  return FoundIds;
}

// Returns whether a call throws av::Error with the given code; false when it returns. Other exceptions pass through.
// Code: the error code expected.
// f: the call.
bool Throws(av::ErrorCode Code, const std::function<void()> &f) {
  try {
    f();
  } catch (const av::Error &e) {
    return e.GetCode() == Code;
  }
  return false;
}

// Checks a synchronous detection: the id, family, timing and corner order of the one-tag scenario.
void TestSync() {
  const auto InputFrames = Frames("one-tag");
  av::Detector TagDetector(Options(InputFrames[0]));
  const av::Result &r = TagDetector.Detect(InputFrames[0].Grey.data());
  CHECK(r.Ready);
  CHECK(Ids(r) == std::multiset<int>({316}));
  CHECK(!r.Detections.empty() && r.Detections[0].pFamily != nullptr && std::string(r.Detections[0].pFamily->pName) == "tag36h11");
  CHECK(r.FrameTiming.TotalMs > 0.0 && r.FrameTiming.GpuMs > 0.0 && r.FrameTiming.Candidates >= 1);
  CHECK(!TagDetector.Describe().empty());
  // The corners' documented order: H at (-1, 1), (1, 1), (1, -1), (-1, -1).
  const double Tag[4][2] = {{-1, 1}, {1, 1}, {1, -1}, {-1, -1}};
  for (const av::Detection &d : r.Detections) {
    for (int k = 0; k < 4; ++k) {
      const double x = Tag[k][0], y = Tag[k][1], w = d.H[6] * x + d.H[7] * y + d.H[8];
      CHECK(std::hypot((d.H[0] * x + d.H[1] * y + d.H[2]) / w - d.p[k][0], (d.H[3] * x + d.H[4] * y + d.H[5]) / w - d.p[k][1]) < 0.01);
    }
  }
}

// Checks that pipelined mode gives the synchronous results, lagged by the depth and drained by Flush().
// Depth: the pipeline depth.
void TestPipelined(uint32_t Depth) {
  const auto InputFrames = Frames("many-tags");
  av::DetectorOptions SyncOptions = Options(InputFrames[0]);
  av::Detector Sync(SyncOptions);
  std::vector<std::multiset<int>> Expected;
  for (const auto &f : InputFrames) Expected.push_back(Ids(Sync.Detect(f.Grey.data())));

  av::DetectorOptions o = Options(InputFrames[0]);
  o.DetectionMode = av::Mode::kPipelined;
  o.PipelineDepth = Depth;
  av::Detector TagDetector(o);
  std::vector<std::multiset<int>> Got;
  for (const auto &f : InputFrames) {
    const av::Result &r = TagDetector.Detect(f.Grey.data());
    if (r.Ready) Got.push_back(Ids(r));
  }
  CHECK(Got.size() == InputFrames.size() - Depth);
  for (uint32_t i = 0; i < Depth; ++i) {
    const av::Result &r = TagDetector.Flush();
    CHECK(r.Ready);
    Got.push_back(Ids(r));
  }
  const av::Result &Drained = TagDetector.Flush();
  CHECK(!Drained.Ready && Drained.Detections.empty());
  CHECK(Got.size() == InputFrames.size());
  for (size_t i = 0; i < Got.size() && i < Expected.size(); ++i) {
    if (Got[i] != Expected[i]) {
      std::printf("pipelined depth %u result %zu: ", Depth, i);
      for (int Id : Got[i]) std::printf("%d ", Id);
      std::printf("expected: ");
      for (int Id : Expected[i]) std::printf("%d ", Id);
      std::printf("\n");
    }
    CHECK(Got[i] == Expected[i]);
  }
}

// Checks pipelined results for frames whose buffer changes between the calls, and destruction with frames in flight.
// Depth: the pipeline depth.
// Strided: frames are passed with a row stride to Detect(), otherwise to DetectCopy().
void TestPipelinedLifetime(uint32_t Depth, bool Strided) {
  const auto InputFrames = Frames("many-tags");
  const size_t Width = static_cast<size_t>(InputFrames[0].Width), Height = static_cast<size_t>(InputFrames[0].Height);
  const size_t Stride = Strided ? Width + 32 : Width;
  av::Detector Sync(Options(InputFrames[0]));
  std::vector<std::multiset<int>> Expected;
  for (const auto &f : InputFrames) Expected.push_back(Ids(Sync.Detect(f.Grey.data())));

  av::DetectorOptions o = Options(InputFrames[0]);
  o.DetectionMode = av::Mode::kPipelined;
  o.PipelineDepth = Depth;
  av::Detector TagDetector(o);
  std::vector<uint8_t> Buffer(Stride * Height);
  std::vector<std::multiset<int>> Got;
  const size_t Calls = 4 * InputFrames.size();
  for (size_t i = 0; i < Calls; ++i) {
    for (size_t y = 0; y < Height; ++y) {
      std::memcpy(Buffer.data() + y * Stride, InputFrames[i % InputFrames.size()].Grey.data() + y * Width, Width);
    }
    const av::Result &r = Strided ? TagDetector.Detect(Buffer.data(), Stride) : TagDetector.DetectCopy(Buffer.data());
    if (r.Ready) Got.push_back(Ids(r));
    std::fill(Buffer.begin(), Buffer.end(), uint8_t{0});
  }
  for (;;) {
    const av::Result &r = TagDetector.Flush();
    if (!r.Ready) break;
    Got.push_back(Ids(r));
  }
  CHECK(Got.size() == Calls);
  int Wrong = 0;
  for (size_t i = 0; i < Got.size(); ++i) Wrong += Got[i] != Expected[i % InputFrames.size()] ? 1 : 0;
  if (Wrong != 0) std::printf("depth %u strided %d: %d of %zu frames wrong\n", Depth, Strided ? 1 : 0, Wrong, Got.size());
  CHECK(Wrong == 0);

  // A detector destroyed with strided frames in flight still owns the memory they are read from.
  for (int i = 0; i < 5; ++i) {
    av::Detector Dropped(o);
    Dropped.Detect(Buffer.data(), Stride);
    Dropped.Detect(Buffer.data(), Stride);
  }
}

// Returns the largest distance in pixels between corresponding corners of two detections.
// a: one detection.
// b: the other detection.
double LargestCornerGap(const av::Detection &a, const av::Detection &b) {
  double Gap = 0.0;
  for (int k = 0; k < 4; ++k) Gap = std::max(Gap, std::hypot(a.p[k][0] - b.p[k][0], a.p[k][1] - b.p[k][1]));
  return Gap;
}

// Checks that tracking reports the polished corners of a synchronous detector, on keyframes and tracked frames.
void TestTrackingPolish() {
  const auto InputFrames = Frames("blur");
  double Effect = 0.0, PositionError = 0.0;
  for (const auto &f : InputFrames) {
    av::DetectorOptions o = Options(f);
    const std::vector<av::Detection> Plain = av::Detector(o).Detect(f.Grey.data()).Detections;
    o.Polish = true;
    const std::vector<av::Detection> Polished = av::Detector(o).Detect(f.Grey.data()).Detections;
    o.DetectionMode = av::Mode::kTracking;
    av::Detector Tracker(o);
    for (int Round = 0; Round < 3; ++Round) {
      for (const av::Detection &d : Tracker.Detect(f.Grey.data()).Detections) {
        for (const av::Detection &p : Polished) {
          if (p.Id == d.Id) PositionError = std::max(PositionError, LargestCornerGap(p, d));
        }
      }
    }
    for (const av::Detection &d : Plain) {
      for (const av::Detection &p : Polished) {
        if (p.Id == d.Id) Effect = std::max(Effect, LargestCornerGap(p, d));
      }
    }
  }
  std::printf("polish moves corners by up to %.4f px; tracking differs from sync by up to %.4f px\n", Effect, PositionError);
  CHECK(Effect > 0.02);
  CHECK(PositionError < 0.5 * Effect);
}

constexpr int kSkipped = 77;

// Checks that an imported YUYV frame gives the tag of the grey frame. Returns 0, or kSkipped other than on Linux or
// without a usable dma-heap.
int TestYuyvImport() {
#ifdef __linux__
  const auto InputFrames = Frames("one-tag");
  const eval::Image &Im = InputFrames[0];
  const size_t Pixels = Im.Grey.size();
  const size_t Bytes = (2 * Pixels + 4095) / 4096 * 4096;
  const int Heap = open("/dev/dma_heap/system", O_RDWR | O_CLOEXEC);
  dma_heap_allocation_data Alloc{};
  Alloc.len = Bytes;
  Alloc.fd_flags = O_RDWR | O_CLOEXEC;
  const bool Allocated = Heap >= 0 && ioctl(Heap, DMA_HEAP_IOCTL_ALLOC, &Alloc) >= 0;
  if (Heap >= 0) close(Heap);
  if (!Allocated) {
    std::printf("skipped: no usable /dev/dma_heap/system\n");
    return kSkipped;
  }
  const int fd = static_cast<int>(Alloc.fd);
  void *pMap = mmap(nullptr, Bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  CHECK(pMap != MAP_FAILED);
  if (pMap == MAP_FAILED) return 0;
  uint8_t *pYuyv = static_cast<uint8_t *>(pMap);
  dma_buf_sync Sync{};
  Sync.flags = DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE;
  ioctl(fd, DMA_BUF_IOCTL_SYNC, &Sync);
  for (size_t i = 0; i < Pixels; ++i) {
    pYuyv[2 * i] = Im.Grey[i];
    pYuyv[2 * i + 1] = static_cast<uint8_t>(i * 37);
  }
  Sync.flags = DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE;
  ioctl(fd, DMA_BUF_IOCTL_SYNC, &Sync);

  const av::Detection Expected = av::Detector(Options(Im)).Detect(Im.Grey.data()).Detections.at(0);
  for (uint32_t Depth : {0u, 1u, 2u}) {
    av::DetectorOptions o = Options(Im);
    if (Depth > 0) {
      o.DetectionMode = av::Mode::kPipelined;
      o.PipelineDepth = Depth;
    }
    av::Detector TagDetector(o);
    CHECK(Throws(av::ErrorCode::kInvalidArgument, [&] { TagDetector.ImportDmaBufFrame(pYuyv, fd, Pixels, true); }));
    TagDetector.ImportDmaBufFrame(pYuyv, fd, Bytes, true);
    for (int Round = 0; Round < 6; ++Round) {
      const av::Result &r = Round % 2 == 0 ? TagDetector.Detect(pYuyv) : TagDetector.DetectCopy(pYuyv);
      if (!r.Ready) continue;
      CHECK(r.Detections.size() == 1);
      if (r.Detections.size() == 1) {
        CHECK(r.Detections[0].Id == Expected.Id);
        CHECK(LargestCornerGap(r.Detections[0], Expected) < 0.2);
      }
    }
    CHECK(Throws(av::ErrorCode::kInvalidArgument, [&] { TagDetector.Detect(pYuyv, 2 * static_cast<size_t>(Im.Width)); }));
  }
  av::DetectorOptions Tracking = Options(Im);
  Tracking.DetectionMode = av::Mode::kTracking;
  av::Detector Tracker(Tracking);
  CHECK(Throws(av::ErrorCode::kUnsupported, [&] { Tracker.ImportDmaBufFrame(pYuyv, fd, Bytes, true); }));
  munmap(pMap, Bytes);
  close(fd);
  return 0;
#else
  std::printf("skipped: dma-buf import needs Linux\n");
  return kSkipped;
#endif
}

// Draws a turned tag36h11 tag, black 40 on white 200, into a grey image whose background is 200.
// pPixels: the image; the tag and one cell around it must lie inside.
// Width: its width and row stride.
// Id: the tag's id.
// cx, cy: the tag's centre in pixels.
// Angle: its rotation in radians.
// Cell: side of one cell in pixels.
void DrawTag(std::vector<uint8_t> *pPixels, int Width, int Id, double cx, double cy, double Angle, double Cell) {
  constexpr int kFine = 8;
  const av::Family *pFamily = av::Family::ByName("tag36h11");
  const int Cells = static_cast<int>(pFamily->WidthAtBorder);
  std::vector<uint8_t> White(size_t(Cells) * Cells, 0);
  for (uint32_t b = 0; b < pFamily->NumBits; ++b) {
    if ((pFamily->pCodes[Id] >> (pFamily->NumBits - 1 - b)) & 1u) White[size_t(pFamily->pBitY[b]) * Cells + pFamily->pBitX[b]] = 1;
  }
  const double ca = std::cos(Angle), sa = std::sin(Angle);
  const int Reach = static_cast<int>(std::ceil(Cell * Cells * 0.71)) + 1;
  for (int y = int(cy) - Reach; y < int(cy) + Reach; ++y) {
    for (int x = int(cx) - Reach; x < int(cx) + Reach; ++x) {
      int Sum = 0;
      for (int k = 0; k < kFine * kFine; ++k) {
        const double dx = x + (k % kFine + 0.5) / kFine - cx, dy = y + (k / kFine + 0.5) / kFine - cy;
        const double u = (dx * ca + dy * sa) / Cell + Cells / 2.0, v = (dy * ca - dx * sa) / Cell + Cells / 2.0;
        const bool Inside = u >= 0 && v >= 0 && u < Cells && v < Cells;
        Sum += !Inside || White[size_t(v) * Cells + size_t(u)] ? 200 : 40;
      }
      (*pPixels)[size_t(y) * Width + x] = static_cast<uint8_t>(Sum / (kFine * kFine));
    }
  }
}

constexpr int kCrowdAcross = 10, kCrowdDown = 8;

// Returns a 1280 x 960 grey frame of 80 turned tag36h11 tags, ids 0 to 79.
// Shift: pixels by which all tags are moved to the right.
// pCentres: receives the tag centres in pixels, indexed by id.
std::vector<uint8_t> DrawCrowd(int Shift, std::vector<std::array<double, 2>> *pCentres) {
  constexpr int kWidth = 1280, kHeight = 960;
  std::vector<uint8_t> ImagePixels(size_t(kWidth) * kHeight, 200);
  pCentres->clear();
  for (int Id = 0; Id < kCrowdAcross * kCrowdDown; ++Id) {
    const double cx = 66.3 + 126.0 * (Id % kCrowdAcross) + Shift, cy = 62.7 + 118.0 * (Id / kCrowdAcross);
    pCentres->push_back({cx, cy});
    DrawTag(&ImagePixels, kWidth, Id, cx, cy, 0.02 * (Id % 20) - 0.19, 7.0 + 0.1 * (Id % 13));
  }
  return ImagePixels;
}

// Checks that GPU corner refinement and polish give the CPU's tags and corners in frames with many tags, after a
// crowded first frame and with a share of work that changes from frame to frame.
void TestCrowded() {
  const struct {
    bool Refine, Polish, Polished;
  } kCases[] = {{true, false, false}, {false, true, true}, {true, true, true}};
  constexpr int kFrames = 4;
  std::vector<std::array<double, 2>> Centres[kFrames];
  std::vector<uint8_t> InputFrames[kFrames];
  for (int f = 0; f < 2; ++f) InputFrames[f] = InputFrames[f + 2] = DrawCrowd(f, &Centres[f]);
  Centres[2] = Centres[0];
  Centres[3] = Centres[1];
  if (!av::vk::Context().GetCaps().UnifiedMemory) {
    std::printf("  the GPU options have no effect without unified memory: CPU is compared with CPU\n");
  }
  av::DetectorOptions DetectorSettings;
  DetectorSettings.Width = 1280;
  DetectorSettings.Height = 960;
  for (const auto &c : kCases) {
    DetectorSettings.Polish = c.Polished;
    DetectorSettings.GpuRefine = false;
    DetectorSettings.GpuPolish = false;
    av::Detector Cpu(DetectorSettings);
    DetectorSettings.GpuRefine = c.Refine;
    DetectorSettings.GpuPolish = c.Polish;
    av::Detector Gpu(DetectorSettings);
    double Worst = 0;
    for (int f = 0; f < kFrames; ++f) {
      const std::vector<av::Detection> a = Cpu.Detect(InputFrames[f].data()).Detections, b = Gpu.Detect(InputFrames[f].data()).Detections;
      CHECK(a.size() == size_t(kCrowdAcross * kCrowdDown) && b.size() == a.size());
      for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
        CHECK(a[i].Id == b[i].Id);
        CHECK(std::hypot(b[i].c[0] - Centres[f][size_t(b[i].Id)][0], b[i].c[1] - Centres[f][size_t(b[i].Id)][1]) < 0.05);
        for (int k = 0; k < 4; ++k) Worst = std::max(Worst, std::hypot(a[i].p[k][0] - b[i].p[k][0], a[i].p[k][1] - b[i].p[k][1]));
      }
    }
    std::printf("  refine %d polish %d: corners within %.4f px of the CPU's\n", c.Refine, c.Polish, Worst);
    CHECK(Worst < 0.02);
  }
}

// Checks that opening a device without a Vulkan driver is a device error, and that poses need no driver.
void TestNoDevice() {
  CHECK(Throws(av::ErrorCode::kDevice, [] { av::Device::Create(); }));
  CHECK(av::Device::List().empty());
  const double Corners[4][2] = {{270, 290}, {370, 290}, {370, 190}, {270, 190}};
  const av::TagPose Pose = av::PoseEstimator({600.0, 600.0, 320.0, 240.0, {}}, 0.1).Estimate(Corners).BestPose;
  CHECK(Pose.Valid && std::fabs(Pose.t[2] - 0.6) < 1e-4);
}

// Checks the list of devices: each entry opens by its index, the first is the automatic choice, and listing does not
// disturb a detector at work.
void TestDevices() {
  const std::vector<av::DeviceInfo> List = av::Device::List();
  CHECK(!List.empty());
  std::set<int> Indices;
  const av::DeviceInfo *pAutomatic = nullptr;
  for (const av::DeviceInfo &Info : List) {
    std::printf("device %d: %s, type %d, uuid %s\n", Info.Index, Info.Name.c_str(), static_cast<int>(Info.Type), Info.Uuid.c_str());
    CHECK(Info.Index >= 0 && Indices.insert(Info.Index).second && !Info.Name.empty());
    CHECK(Info.Uuid.empty() || (Info.Uuid.size() == 32 && Info.Uuid.find_first_not_of("0123456789abcdef") == std::string::npos));
    if (pAutomatic == nullptr && Info.Type != av::DeviceType::kCpu) pAutomatic = &Info;
    av::DeviceOptions o;
    o.DeviceIndex = Info.Index;
    o.AllowCpuDevice = Info.Type == av::DeviceType::kCpu;
    CHECK(av::Device::Create(o)->Describe().find(Info.Name) != std::string::npos);
  }
  if (pAutomatic != nullptr) CHECK(av::Device::Create()->Describe().find(pAutomatic->Name) != std::string::npos);

  const auto InputFrames = Frames("one-tag");
  av::Detector TagDetector(Options(InputFrames[0]));
  std::atomic<bool> Stop{false};
  std::atomic<int> Different{0};
  std::thread Lister([&] {
    do {
      const std::vector<av::DeviceInfo> Again = av::Device::List();
      bool Same = Again.size() == List.size();
      for (size_t i = 0; Same && i < List.size(); ++i) {
        Same = Again[i].Index == List[i].Index && Again[i].Name == List[i].Name && Again[i].Uuid == List[i].Uuid && Again[i].Type == List[i].Type;
      }
      if (!Same) ++Different;
    } while (!Stop);
  });
  int Found = 0;
  for (int i = 0; i < 20; ++i) Found += static_cast<int>(Ids(TagDetector.Detect(InputFrames[0].Grey.data())).count(316));
  Stop = true;
  Lister.join();
  CHECK(Found == 20 && Different == 0);
}

// Checks that tracking mode keeps finding the tag over repeated frames.
// Async: the value of TrackingAsync.
void TestTracking(bool Async) {
  const auto InputFrames = Frames("one-tag");
  av::DetectorOptions o = Options(InputFrames[0]);
  o.DetectionMode = av::Mode::kTracking;
  o.TrackingAsync = Async;
  av::Detector TagDetector(o);
  int Found = 0;
  for (int Round = 0; Round < 3; ++Round) {
    for (const auto &f : InputFrames) Found += Ids(TagDetector.Detect(f.Grey.data())).count(316) > 0 ? 1 : 0;
  }
  CHECK(Found >= 3);
  TagDetector.Reset();
}

// Checks that two decimation levels report the tag once.
void TestLevels() {
  const auto InputFrames = Frames("one-tag");
  av::DetectorOptions o = Options(InputFrames[0]);
  av::Level a, b;
  a.Decimation = 2;
  b.Decimation = 1;
  o.Levels = {a, b};
  av::Detector TagDetector(o);
  CHECK(Ids(TagDetector.Detect(InputFrames[0].Grey.data())).count(316) == 1);
}

// Checks that intrinsics and a tag size give a valid pose in front of the camera.
void TestPose() {
  const auto InputFrames = Frames("one-tag");
  av::DetectorOptions o = Options(InputFrames[0]);
  o.Intrinsics.fx = o.Intrinsics.fy = 600.0;
  o.Intrinsics.cx = 320.0;
  o.Intrinsics.cy = 240.0;
  o.TagSize = 0.1;
  av::Detector TagDetector(o);
  const av::Result &r = TagDetector.Detect(InputFrames[0].Grey.data());
  CHECK(r.Detections.size() == 1 && r.Poses.size() == 1);
  CHECK(!r.Poses.empty() && r.Poses[0].BestPose.Valid && r.Poses[0].BestPose.t[2] > 0.0);
  if (r.Poses.empty()) return;
  // The estimator on its own agrees, from the detection and from its corners.
  const double z = r.Poses[0].BestPose.t[2];
  const av::PoseEstimator Estimator(o.Intrinsics, o.TagSize);
  CHECK(Estimator.Estimate(r.Detections[0]).BestPose.t[2] == z);
  CHECK(std::fabs(Estimator.Estimate(r.Detections[0].p).BestPose.t[2] - z) < 1e-4 * z);
  // The detector applies the lens distortion as well.
  o.Intrinsics.Distortion.k1 = -0.3;
  av::Detector Distorted(o);
  const av::Result &d = Distorted.Detect(InputFrames[0].Grey.data());
  CHECK(d.Poses.size() == 1 && d.Poses[0].BestPose.Valid && d.Poses[0].BestPose.t[2] != z);
  if (!d.Detections.empty() && !d.Poses.empty()) {
    CHECK(d.Poses[0].BestPose.t[2] == av::PoseEstimator(o.Intrinsics, o.TagSize).Estimate(d.Detections[0]).BestPose.t[2]);
  }
  o.Intrinsics.Distortion.k1 = std::numeric_limits<double>::quiet_NaN();
  CHECK(Throws(av::ErrorCode::kInvalidArgument, [&] { av::Detector Unused(o); }));
}

// Checks that a frame with row padding gives the detections of the packed frame.
void TestStride() {
  const auto InputFrames = Frames("one-tag");
  const eval::Image &Im = InputFrames[0];
  const size_t Stride = static_cast<size_t>(Im.Width) + 24;
  std::vector<uint8_t> Padded(Stride * Im.Height, 0xAB);
  for (int y = 0; y < Im.Height; ++y) {
    std::memcpy(Padded.data() + y * Stride, Im.Grey.data() + static_cast<size_t>(y) * Im.Width, Im.Width);
  }
  av::Detector TagDetector(Options(Im));
  const std::multiset<int> a = Ids(TagDetector.Detect(Im.Grey.data()));
  const std::multiset<int> b = Ids(TagDetector.Detect(Padded.data(), Stride));
  CHECK(a == b && !a.empty());
}

// Checks that two detectors on one shared device both find the tag.
void TestSharedDevice() {
  const auto InputFrames = Frames("one-tag");
  av::DeviceOptions d;
  d.ExpectedStreams = 2;
  auto pDevice = av::Device::Create(d);
  av::DetectorOptions o0 = Options(InputFrames[0]), o1 = Options(InputFrames[0]);
  o1.Stream = 1;
  av::Detector First(o0, pDevice), Second(o1, pDevice);
  CHECK(Ids(First.Detect(InputFrames[0].Grey.data())).count(316) == 1);
  CHECK(Ids(Second.Detect(InputFrames[0].Grey.data())).count(316) == 1);
}

// One mode of the threaded test: how a detector is configured and what its results are compared with.
struct ThreadMode {
  const char *pName;

  // Sets the options of the mode.
  std::function<void(av::DetectorOptions &)> Configure;
  bool Tracking;   // results are checked for the tag of the one-tag scenario, not frame by frame
  bool Pipelined;  // results arrive in order and lag the calls
  int Calls;
};

// Checks detectors on one shared device, each driven by its own thread, while others are made and destroyed.
// ThreadSetting: the mode to run.
void RunThreadMode(const ThreadMode &ThreadSetting) {
  auto InputFrames = Frames(ThreadSetting.Tracking ? "one-tag" : "many-tags");
  InputFrames.resize(ThreadSetting.Tracking ? 1 : std::min<size_t>(InputFrames.size(), 3));
  av::DeviceOptions d;
  d.ExpectedStreams = 2;
  auto pDevice = av::Device::Create(d);
  av::DetectorOptions Base = Options(InputFrames[0]);
  ThreadSetting.Configure(Base);
  std::vector<std::multiset<int>> Expected;
  {
    av::DetectorOptions ro = Base;
    ro.DetectionMode = av::Mode::kSync;
    av::Detector Reference(ro);
    for (const eval::Image &Im : InputFrames) Expected.push_back(Ids(Reference.Detect(Im.Grey.data())));
  }
  const std::vector<uint32_t> Streams = {0, 0, 1, 3};
  std::vector<std::unique_ptr<av::Detector>> pOwned;
  for (uint32_t s : Streams) {
    av::DetectorOptions o = Base;
    o.Stream = s;
    pOwned.push_back(std::make_unique<av::Detector>(o, pDevice));
  }
  std::atomic<bool> go{false};
  std::atomic<int> Bad{0}, Errors{0}, Hits{0}, Calls{0};
  const auto Drive = [&](av::Detector &OneDetector, int n) {
    size_t Ready = 0;
    const auto Check = [&](const av::Result &r) {
      if (!r.Ready) return;
      if (ThreadSetting.Tracking) {
        const std::multiset<int> FoundIds = Ids(r);
        if (FoundIds.count(316) == 1) ++Hits;
        if (FoundIds.size() > 1) ++Bad;
      } else if (Ids(r) != Expected[Ready++ % InputFrames.size()]) {
        ++Bad;
      }
    };
    for (int i = 0; i < n; ++i) {
      Check(OneDetector.Detect(InputFrames[static_cast<size_t>(i) % InputFrames.size()].Grey.data()));
      ++Calls;
    }
    if (ThreadSetting.Pipelined) Check(OneDetector.Flush());
  };
  std::vector<std::thread> Threads;
  for (auto &pOneDetector : pOwned) {
    Threads.emplace_back([&, p = pOneDetector.get()] {
      while (!go) std::this_thread::yield();
      try {
        Drive(*p, ThreadSetting.Calls);
      } catch (const std::exception &) {
        ++Errors;
      }
    });
  }
  Threads.emplace_back([&] {
    while (!go) std::this_thread::yield();
    try {
      for (int i = 0; i < 6; ++i) {
        av::DetectorOptions o = Base;
        o.Stream = static_cast<uint32_t>(i % 3);
        av::Detector Extra(o, pDevice);
        Drive(Extra, 3);
      }
    } catch (const std::exception &) {
      ++Errors;
    }
  });
  go = true;
  for (std::thread &t : Threads) t.join();
  if (Bad != 0 || Errors != 0) std::printf("threads %s: %d wrong, %d errors\n", ThreadSetting.pName, Bad.load(), Errors.load());
  CHECK(Bad == 0);
  CHECK(Errors == 0);
  if (ThreadSetting.Tracking) {
    CHECK(Hits * 2 >= Calls);
  }
}

// Checks the threaded use of a shared device in each mode.
// Only: the name of the single mode to run; empty runs all.
void TestSharedDeviceThreads(const std::string &Only) {
  const std::vector<ThreadMode> Modes = {
      {"sync", [](av::DetectorOptions &) {}, false, false, 300},
      {"pipelined1", [](av::DetectorOptions &o) { o.DetectionMode = av::Mode::kPipelined; o.PipelineDepth = 1; }, false, true, 200},
      {"pipelined2", [](av::DetectorOptions &o) { o.DetectionMode = av::Mode::kPipelined; o.PipelineDepth = 2; }, false, true, 200},
      {"tracking", [](av::DetectorOptions &o) { o.DetectionMode = av::Mode::kTracking; }, true, false, 200},
      {"trackingasync", [](av::DetectorOptions &o) { o.DetectionMode = av::Mode::kTracking; o.TrackingAsync = true; }, true, false, 200},
      {"levels",
       [](av::DetectorOptions &o) {
         av::Level a, b;
         a.Decimation = 2;
         b.Decimation = 1;
         o.Levels = {a, b};
       },
       false, false, 100},
  };
  for (const ThreadMode &m : Modes) {
    if (Only.empty() || Only == m.pName) RunThreadMode(m);
  }
}

// Checks the error codes of invalid and unsupported options and calls.
void TestErrors() {
  const auto InputFrames = Frames("one-tag");
  const av::DetectorOptions Base = Options(InputFrames[0]);
  CHECK(Throws(av::ErrorCode::kInvalidArgument, [&] { av::DetectorOptions o = Base; o.Width = 0; av::Detector d(o); }));
  CHECK(Throws(av::ErrorCode::kInvalidArgument, [&] { av::DetectorOptions o = Base; o.Families = {"tagNope"}; av::Detector d(o); }));
  CHECK(Throws(av::ErrorCode::kInvalidArgument, [&] { av::DetectorOptions o = Base; o.Families = {}; av::Detector d(o); }));
  CHECK(Throws(av::ErrorCode::kInvalidArgument, [&] {
    av::DetectorOptions o = Base;
    o.DetectionMode = av::Mode::kPipelined;
    o.PipelineDepth = 3;
    av::Detector d(o);
  }));
  CHECK(Throws(av::ErrorCode::kUnsupported, [&] {
    av::DetectorOptions o = Base;
    o.DetectionMode = av::Mode::kTracking;
    o.Levels = {av::Level()};
    av::Detector d(o);
  }));
  CHECK(Throws(av::ErrorCode::kUnsupported, [&] {
    av::DetectorOptions o = Base;
    o.Families = {"tag36h11", "tag16h5"};
    av::Detector d(o);
  }));
  CHECK(Throws(av::ErrorCode::kInvalidArgument, [&] {
    av::Detector d(Base);
    d.Detect(nullptr);
  }));
  CHECK(Throws(av::ErrorCode::kInvalidArgument, [&] { av::DetectorOptions o = Base; o.ProbeMargin = -1.0f; av::Detector d(o); }));
  for (const double Size : {-0.1, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
    CHECK(Throws(av::ErrorCode::kInvalidArgument, [&] { av::DetectorOptions o = Base; o.TagSize = Size; av::Detector d(o); }));
  }
  CHECK(Throws(av::ErrorCode::kInvalidArgument, [&] {
    av::DetectorOptions o = Base;
    o.ProbeMargin = std::numeric_limits<float>::quiet_NaN();
    av::Detector d(o);
  }));
  CHECK(Throws(av::ErrorCode::kInvalidArgument, [&] {
    av::DetectorOptions o = Base;
    o.ProbeMargin = std::numeric_limits<float>::infinity();
    av::Detector d(o);
  }));
  CHECK(Throws(av::ErrorCode::kInvalidArgument, [&] { av::DetectorOptions o = Base; o.MinWhiteBlackDiff = 256; av::Detector d(o); }));
  // A cluster minimum below 2 is raised, not rejected.
  CHECK(!Throws(av::ErrorCode::kInvalidArgument, [&] { av::DetectorOptions o = Base; o.MinClusterPixels = 0; av::Detector d(o); }));
  CHECK(Throws(av::ErrorCode::kInvalidArgument, [&] {
    av::Detector d(Base);
    d.Detect(InputFrames[0].Grey.data(), Base.Width - 1);
  }));
  CHECK(Throws(av::ErrorCode::kInvalidArgument, [&] {
    av::Detector d(Base);
    d.ImportHostFrame(InputFrames[0].Grey.data(), 16);
  }));
  CHECK(Throws(av::ErrorCode::kInvalidArgument, [&] {
    av::DeviceOptions o;
    o.DeviceIndex = 1000;
    av::Device::Create(o);
  }));
  // The frame size must divide by the decimation.
  CHECK(Throws(av::ErrorCode::kInvalidArgument, [&] { av::DetectorOptions o = Base; o.Width = 642; o.Decimation = 4; av::Detector d(o); }));
}

// Checks that PollForCompletion and PinToBigCores do not change what is detected.
void TestOptions() {
  const auto InputFrames = Frames("many-tags");
  const auto Run = [&](const std::function<void(av::DetectorOptions &)> &Set) {
    av::DetectorOptions o = Options(InputFrames[0]);
    Set(o);
    av::Detector TagDetector(o);
    std::vector<std::vector<av::Detection>> Results;
    for (const auto &f : InputFrames) Results.push_back(TagDetector.Detect(f.Grey.data()).Detections);
    return Results;
  };
  const auto Same = [&](const std::vector<std::vector<av::Detection>> &a, const std::vector<std::vector<av::Detection>> &b) {
    CHECK(a.size() == b.size());
    for (size_t f = 0; f < std::min(a.size(), b.size()); ++f) {
      CHECK(!a[f].empty() && a[f].size() == b[f].size());
      for (size_t i = 0; i < std::min(a[f].size(), b[f].size()); ++i) {
        CHECK(a[f][i].Id == b[f][i].Id);
        CHECK(LargestCornerGap(a[f][i], b[f][i]) < 0.02);
      }
    }
  };
  const auto Automatic = Run([](av::DetectorOptions &o) { o.PollForCompletion = av::Toggle::kAuto; });
  Same(Automatic, Run([](av::DetectorOptions &o) { o.PollForCompletion = av::Toggle::kOff; }));
  Same(Automatic, Run([](av::DetectorOptions &o) { o.PollForCompletion = av::Toggle::kOn; }));
  Same(Run([](av::DetectorOptions &o) { o.PinToBigCores = true; }),
       Run([](av::DetectorOptions &o) { o.PinToBigCores = false; }));

  // A cap on the boundary points above what the frames have saves memory and changes nothing.
  constexpr uint32_t kCap = 60000;
  Same(Automatic, Run([](av::DetectorOptions &o) { o.MaxBoundaryPoints = kCap; }));
  av::DetectorOptions Capped = Options(InputFrames[0]);
  Capped.MaxBoundaryPoints = kCap;
  CHECK(av::Detector(Capped).Describe().find("capped") != std::string::npos);
}

// Checks that APRILTAG_VK_TRACE makes the library write a trace when the last device is closed.
void TestTrace() {
  const auto InputFrames = Frames("one-tag");
  const std::string Path = "facade_test_trace.json";
  std::remove(Path.c_str());
  av::Options::Override("APRILTAG_VK_TRACE", Path.c_str());
  {
    av::Detector TagDetector(Options(InputFrames[0]));
    CHECK(TagDetector.Detect(InputFrames[0].Grey.data()).Detections.size() == 1);
    CHECK(!std::ifstream(Path).good());
  }
  av::Options::Override("APRILTAG_VK_TRACE", nullptr);
  std::stringstream Text;
  Text << std::ifstream(Path).rdbuf();
  CHECK(Text.str().find("traceEvents") != std::string::npos);
  CHECK(Text.str().find("tag.quad") != std::string::npos);
  std::remove(Path.c_str());
}

// Returns the ids detected with changed candidate filters. Grey-margin frame 0 holds ids 551 (largest tag), 134 and 340
// (smallest).
// Im: the frame.
// Set: changes the detector options.
// pCandidates: receives the number of candidates; null skips it.
std::multiset<int> FilteredIds(const eval::Image &Im, const std::function<void(av::DetectorOptions &)> &Set,
                               uint32_t *pCandidates = nullptr) {
  av::DetectorOptions o = Options(Im);
  Set(o);
  av::Detector TagDetector(o);
  const av::Result &r = TagDetector.Detect(Im.Grey.data());
  if (pCandidates != nullptr) *pCandidates = r.FrameTiming.Candidates;
  return Ids(r);
}

// Checks what each candidate filter drops, in every mode.
void TestFilters() {
  const auto InputFrames = Frames("grey-margin");
  const eval::Image &Im = InputFrames[0];
  const std::multiset<int> All = {551, 134, 340};
  const std::multiset<int> Big = {551};
  CHECK(FilteredIds(Im, [](av::DetectorOptions &) {}) == All);

  // Untouched and explicitly default options agree.
  CHECK(FilteredIds(Im, [](av::DetectorOptions &o) {
          o.MinWhiteBlackDiff = 5;
          o.MinClusterPixels = 24;
          o.MinTagPixels = 0;
          o.ProbeMargin = 0.0f;
        }) == All);

  CHECK(FilteredIds(Im, [](av::DetectorOptions &o) { o.MinWhiteBlackDiff = 255; }).empty());
  CHECK(FilteredIds(Im, [](av::DetectorOptions &o) { o.MinTagPixels = 400; }) == Big);
  CHECK(FilteredIds(Im, [](av::DetectorOptions &o) { o.MinClusterPixels = 100000; }).empty());
  CHECK(FilteredIds(Im, [](av::DetectorOptions &o) { o.MinClusterPixels = 800; }) == Big);
  // Below 2 is raised to 2, so the run still detects.
  CHECK(FilteredIds(Im, [](av::DetectorOptions &o) { o.MinClusterPixels = 0; }).count(551) == 1);

  // The margin gate drops a candidate before refinement, so every quad is still handed to the decoder but none
  // decodes; it needs edge refinement and, as here, one family.
  uint32_t Plain = 0, Gated = 0;
  CHECK(FilteredIds(Im, [](av::DetectorOptions &) {}, &Plain) == All);
  CHECK(FilteredIds(Im, [](av::DetectorOptions &o) { o.ProbeMargin = 1.0e6f; }, &Gated).empty());
  CHECK(Plain >= 3 && Gated == Plain);
  CHECK(FilteredIds(Im, [](av::DetectorOptions &o) { o.ProbeMargin = 1.0e6f; o.RefineEdges = false; }) ==
        FilteredIds(Im, [](av::DetectorOptions &o) { o.RefineEdges = false; }));
  CHECK(FilteredIds(Im, [](av::DetectorOptions &o) { o.ProbeMargin = 1.0f; }) == All);

  // The other modes take the same fields.
  for (uint32_t Depth : {1u, 2u}) {
    av::DetectorOptions o = Options(Im);
    o.DetectionMode = av::Mode::kPipelined;
    o.PipelineDepth = Depth;
    o.MinWhiteBlackDiff = 255;
    av::Detector TagDetector(o);
    TagDetector.Detect(Im.Grey.data());
    TagDetector.Detect(Im.Grey.data());
    const av::Result &r = TagDetector.Flush();
    CHECK(r.Ready && r.Detections.empty());
  }
  for (bool Async : {false, true}) {
    av::DetectorOptions o = Options(Im);
    o.DetectionMode = av::Mode::kTracking;
    o.TrackingAsync = Async;
    o.ProbeMargin = 1.0e6f;
    av::Detector TagDetector(o);
    CHECK(TagDetector.Detect(Im.Grey.data()).Detections.empty());
    o.ProbeMargin = 0.0f;
    o.MinTagPixels = 400;
    av::Detector Sized(o);
    const av::Result &r = Sized.Detect(Im.Grey.data());
    CHECK(Ids(r).count(134) == 0 && Ids(r).count(340) == 0);
  }
}

// Checks that a level's own MinTagPixels wins and that the detector-wide value fills the levels without one.
void TestFilterLevels() {
  const auto InputFrames = Frames("grey-margin");
  const eval::Image &Im = InputFrames[0];
  av::Level a, b;
  a.Decimation = 2;
  b.Decimation = 1;
  const auto Run = [&](const av::Level &Second) {
    return FilteredIds(Im, [&](av::DetectorOptions &o) {
      o.MinTagPixels = 400;
      o.Levels = {a, Second};
    });
  };
  CHECK(Run(b) == std::multiset<int>({551}));
  av::Level Own = b;
  Own.MinTagPixels = 40;
  CHECK(Run(Own) == std::multiset<int>({551, 134, 340}));
}

}  // namespace

// Checks that the small-tag rescue finds eight 10 pixel tags in one frame at decimation 2, which are lost without it.
// That takes more than four refits.
void TestRescue() {
  constexpr int kWidth = 640, kHeight = 480, kTags = 8;
  std::vector<uint8_t> ImagePixels(size_t(kWidth) * kHeight, 200);
  for (int Id = 0; Id < kTags; ++Id) DrawTag(&ImagePixels, kWidth, Id, 80.3 + 150.0 * (Id % 4), 120.6 + 200.0 * (Id / 4), 0.2, 1.25);
  av::DetectorOptions DetectorSettings;
  DetectorSettings.Width = kWidth;
  DetectorSettings.Height = kHeight;
  DetectorSettings.Decimation = 2;
  const size_t Without = av::Detector(DetectorSettings).Detect(ImagePixels.data()).Detections.size();
  DetectorSettings.SmallTagRescue = true;
  const std::multiset<int> Found = Ids(av::Detector(DetectorSettings).Detect(ImagePixels.data()));
  std::printf("  %zu of %d small tags without the rescue, %zu with it\n", Without, kTags, Found.size());
  CHECK(Without == 0);
  CHECK(Found == (std::multiset<int>{0, 1, 2, 3, 4, 5, 6, 7}));
}

// Runs one test group or all of them. Returns 0 on success, 1 on a failure, 2 without a corpus directory and kSkipped
// when the yuyv group cannot run.
// Argc: number of command-line arguments.
// pArgv: the program name, the corpus directory, optionally a group and after it --gpu-options.
int main(int Argc, char **pArgv) {
  if (Argc < 2) {
    std::printf("usage: facade_test CORPUS_DIR [group] [--gpu-options]\n");
    return 2;
  }
  g_Corpus = pArgv[1];
  const std::string Which = Argc > 2 ? pArgv[2] : "all";
  const bool All = Which == "all";
  g_GpuOptions = Argc > 3 && std::string(pArgv[3]) == "--gpu-options";
  if (g_GpuOptions) av::Options::Override("gpu_polish_tags", "1");
  try {
    if (Which == "yuyv") {
      const int Code = TestYuyvImport();
      if (Code != 0) return Code;
    }
    if (Which == "nodevice") TestNoDevice();
    if (All || Which == "sync") TestSync();
    if (All || Which == "pipelined") TestPipelined(1), TestPipelined(2);
    if (All || Which == "tracking") TestTracking(false), TestTracking(true), TestTrackingPolish();
    if (All || Which == "lifetime") {
      for (uint32_t Depth : {1u, 2u}) TestPipelinedLifetime(Depth, true), TestPipelinedLifetime(Depth, false);
    }
    if (All || Which == "crowded") TestCrowded();
    if (All || Which == "rescue") TestRescue();
    if (All || Which == "levels") TestLevels();
    if (All || Which == "pose") TestPose();
    if (All || Which == "stride") TestStride();
    if (All || Which == "device") TestSharedDevice();
    if (All || Which.rfind("threads", 0) == 0) TestSharedDeviceThreads(Which.size() > 8 ? Which.substr(8) : "");
    if (All || Which == "filters") TestFilters(), TestFilterLevels();
    if (All || Which == "errors") TestErrors();
    if (All || Which == "devices") TestDevices();
    if (All || Which == "options") TestOptions();
    if (Which == "trace") TestTrace();
  } catch (const std::exception &e) {
    std::printf("FAIL: unexpected exception: %s\n", e.what());
    return 1;
  }
  if (testcheck::Failures() != 0) {
    std::printf("%d check(s) failed\n", testcheck::Failures());
    return 1;
  }
  std::printf("ok\n");
  return 0;
}
