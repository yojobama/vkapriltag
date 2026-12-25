// The public Detector: every mode, pose, strided input, a shared device and the errors.
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <set>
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

namespace av = apriltag_vulkan;

namespace {

std::string g_corpus;
bool g_gpu_options = false;  // --gpu-options

std::vector<eval::Image> Frames(const char *scenario) {
  std::vector<std::filesystem::path> files;
  for (const auto &e : std::filesystem::directory_iterator(std::filesystem::path(g_corpus) / scenario)) {
    if (e.path().extension() == ".png") files.push_back(e.path());
  }
  std::sort(files.begin(), files.end());
  std::vector<eval::Image> frames;
  for (const auto &f : files) frames.push_back(eval::LoadGrey(f.string()));
  return frames;
}

av::DetectorOptions Options(const eval::Image &im) {
  av::DetectorOptions o;
  o.width = static_cast<uint32_t>(im.width);
  o.height = static_cast<uint32_t>(im.height);
  o.gpu_refine = g_gpu_options;
  o.gpu_polish = g_gpu_options;
  o.polish = g_gpu_options;
  return o;
}

std::multiset<int> Ids(const av::Result &r) {
  std::multiset<int> ids;
  for (const av::Detection &d : r.detections) ids.insert(d.id);
  return ids;
}

bool Throws(av::ErrorCode code, const std::function<void()> &f) {
  try {
    f();
  } catch (const av::Error &e) {
    return e.code() == code;
  }
  return false;
}

void TestSync() {
  const auto frames = Frames("one-tag");
  av::Detector detector(Options(frames[0]));
  const av::Result &r = detector.Detect(frames[0].grey.data());
  CHECK(r.ready);
  CHECK(Ids(r) == std::multiset<int>({316}));
  CHECK(!r.detections.empty() && r.detections[0].family != nullptr && std::string(r.detections[0].family->name) == "tag36h11");
  CHECK(r.timing.total_ms > 0.0 && r.timing.gpu_ms > 0.0 && r.timing.candidates >= 1);
  CHECK(!detector.Describe().empty());
  // The corners' documented order: H at (-1, 1), (1, 1), (1, -1), (-1, -1).
  const double tag[4][2] = {{-1, 1}, {1, 1}, {1, -1}, {-1, -1}};
  for (const av::Detection &d : r.detections) {
    for (int k = 0; k < 4; ++k) {
      const double x = tag[k][0], y = tag[k][1], w = d.H[6] * x + d.H[7] * y + d.H[8];
      CHECK(std::hypot((d.H[0] * x + d.H[1] * y + d.H[2]) / w - d.p[k][0], (d.H[3] * x + d.H[4] * y + d.H[5]) / w - d.p[k][1]) < 0.01);
    }
  }
}

void TestPipelined(uint32_t depth) {
  const auto frames = Frames("many-tags");
  av::DetectorOptions sync_options = Options(frames[0]);
  av::Detector sync(sync_options);
  std::vector<std::multiset<int>> expected;
  for (const auto &f : frames) expected.push_back(Ids(sync.Detect(f.grey.data())));

  av::DetectorOptions o = Options(frames[0]);
  o.mode = av::Mode::kPipelined;
  o.pipeline_depth = depth;
  av::Detector detector(o);
  std::vector<std::multiset<int>> got;
  for (const auto &f : frames) {
    const av::Result &r = detector.Detect(f.grey.data());
    if (r.ready) got.push_back(Ids(r));
  }
  CHECK(got.size() == frames.size() - depth);
  for (uint32_t i = 0; i < depth; ++i) {
    const av::Result &r = detector.Flush();
    CHECK(r.ready);
    got.push_back(Ids(r));
  }
  const av::Result &drained = detector.Flush();
  CHECK(!drained.ready && drained.detections.empty());
  CHECK(got.size() == frames.size());
  for (size_t i = 0; i < got.size() && i < expected.size(); ++i) {
    if (got[i] != expected[i]) {
      std::printf("pipelined depth %u result %zu: ", depth, i);
      for (int id : got[i]) std::printf("%d ", id);
      std::printf("expected: ");
      for (int id : expected[i]) std::printf("%d ", id);
      std::printf("\n");
    }
    CHECK(got[i] == expected[i]);
  }
}

// Pipelined results for frames whose buffer changes between the calls: with a stride, or through DetectCopy().
void TestPipelinedLifetime(uint32_t depth, bool strided) {
  const auto frames = Frames("many-tags");
  const size_t width = static_cast<size_t>(frames[0].width), height = static_cast<size_t>(frames[0].height);
  const size_t stride = strided ? width + 32 : width;
  av::Detector sync(Options(frames[0]));
  std::vector<std::multiset<int>> expected;
  for (const auto &f : frames) expected.push_back(Ids(sync.Detect(f.grey.data())));

  av::DetectorOptions o = Options(frames[0]);
  o.mode = av::Mode::kPipelined;
  o.pipeline_depth = depth;
  av::Detector detector(o);
  std::vector<uint8_t> buffer(stride * height);
  std::vector<std::multiset<int>> got;
  const size_t calls = 4 * frames.size();
  for (size_t i = 0; i < calls; ++i) {
    for (size_t y = 0; y < height; ++y) {
      std::memcpy(buffer.data() + y * stride, frames[i % frames.size()].grey.data() + y * width, width);
    }
    const av::Result &r = strided ? detector.Detect(buffer.data(), stride) : detector.DetectCopy(buffer.data());
    if (r.ready) got.push_back(Ids(r));
    std::fill(buffer.begin(), buffer.end(), uint8_t{0});
  }
  for (;;) {
    const av::Result &r = detector.Flush();
    if (!r.ready) break;
    got.push_back(Ids(r));
  }
  CHECK(got.size() == calls);
  int wrong = 0;
  for (size_t i = 0; i < got.size(); ++i) wrong += got[i] != expected[i % frames.size()] ? 1 : 0;
  if (wrong != 0) std::printf("depth %u strided %d: %d of %zu frames wrong\n", depth, strided ? 1 : 0, wrong, got.size());
  CHECK(wrong == 0);

  // A detector destroyed with strided frames in flight still owns the memory they are read from.
  for (int i = 0; i < 5; ++i) {
    av::Detector dropped(o);
    dropped.Detect(buffer.data(), stride);
    dropped.Detect(buffer.data(), stride);
  }
}

double LargestCornerGap(const av::Detection &a, const av::Detection &b) {
  double gap = 0.0;
  for (int k = 0; k < 4; ++k) gap = std::max(gap, std::hypot(a.p[k][0] - b.p[k][0], a.p[k][1] - b.p[k][1]));
  return gap;
}

// Tracking reports the same polished corners as a synchronous detector, on keyframes and tracked frames.
void TestTrackingPolish() {
  const auto frames = Frames("blur");
  double effect = 0.0, error = 0.0;
  for (const auto &f : frames) {
    av::DetectorOptions o = Options(f);
    const std::vector<av::Detection> plain = av::Detector(o).Detect(f.grey.data()).detections;
    o.polish = true;
    const std::vector<av::Detection> polished = av::Detector(o).Detect(f.grey.data()).detections;
    o.mode = av::Mode::kTracking;
    av::Detector tracker(o);
    for (int round = 0; round < 3; ++round) {
      for (const av::Detection &d : tracker.Detect(f.grey.data()).detections) {
        for (const av::Detection &p : polished) {
          if (p.id == d.id) error = std::max(error, LargestCornerGap(p, d));
        }
      }
    }
    for (const av::Detection &d : plain) {
      for (const av::Detection &p : polished) {
        if (p.id == d.id) effect = std::max(effect, LargestCornerGap(p, d));
      }
    }
  }
  std::printf("polish moves corners by up to %.4f px; tracking differs from sync by up to %.4f px\n", effect, error);
  CHECK(effect > 0.02);
  CHECK(error < 0.5 * effect);
}

constexpr int kSkipped = 77;

// An imported YUYV frame gives the tag of the greyscale frame. Returns kSkipped without a usable dma-heap.
int TestYuyvImport() {
#ifdef __linux__
  const auto frames = Frames("one-tag");
  const eval::Image &im = frames[0];
  const size_t pixels = im.grey.size();
  const size_t bytes = (2 * pixels + 4095) / 4096 * 4096;
  const int heap = open("/dev/dma_heap/system", O_RDWR | O_CLOEXEC);
  dma_heap_allocation_data alloc{};
  alloc.len = bytes;
  alloc.fd_flags = O_RDWR | O_CLOEXEC;
  const bool allocated = heap >= 0 && ioctl(heap, DMA_HEAP_IOCTL_ALLOC, &alloc) >= 0;
  if (heap >= 0) close(heap);
  if (!allocated) {
    std::printf("skipped: no usable /dev/dma_heap/system\n");
    return kSkipped;
  }
  const int fd = static_cast<int>(alloc.fd);
  void *map = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  CHECK(map != MAP_FAILED);
  if (map == MAP_FAILED) return 0;
  uint8_t *yuyv = static_cast<uint8_t *>(map);
  dma_buf_sync sync{};
  sync.flags = DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE;
  ioctl(fd, DMA_BUF_IOCTL_SYNC, &sync);
  for (size_t i = 0; i < pixels; ++i) {
    yuyv[2 * i] = im.grey[i];
    yuyv[2 * i + 1] = static_cast<uint8_t>(i * 37);
  }
  sync.flags = DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE;
  ioctl(fd, DMA_BUF_IOCTL_SYNC, &sync);

  const av::Detection expected = av::Detector(Options(im)).Detect(im.grey.data()).detections.at(0);
  for (uint32_t depth : {0u, 1u, 2u}) {
    av::DetectorOptions o = Options(im);
    if (depth > 0) {
      o.mode = av::Mode::kPipelined;
      o.pipeline_depth = depth;
    }
    av::Detector detector(o);
    CHECK(Throws(av::ErrorCode::kInvalidArgument, [&] { detector.ImportDmaBufFrame(yuyv, fd, pixels, true); }));
    detector.ImportDmaBufFrame(yuyv, fd, bytes, true);
    for (int round = 0; round < 6; ++round) {
      const av::Result &r = round % 2 == 0 ? detector.Detect(yuyv) : detector.DetectCopy(yuyv);
      if (!r.ready) continue;
      CHECK(r.detections.size() == 1);
      if (r.detections.size() == 1) {
        CHECK(r.detections[0].id == expected.id);
        CHECK(LargestCornerGap(r.detections[0], expected) < 0.2);
      }
    }
    CHECK(Throws(av::ErrorCode::kInvalidArgument, [&] { detector.Detect(yuyv, 2 * static_cast<size_t>(im.width)); }));
  }
  av::DetectorOptions tracking = Options(im);
  tracking.mode = av::Mode::kTracking;
  av::Detector tracker(tracking);
  CHECK(Throws(av::ErrorCode::kUnsupported, [&] { tracker.ImportDmaBufFrame(yuyv, fd, bytes, true); }));
  munmap(map, bytes);
  close(fd);
  return 0;
#else
  std::printf("skipped: dma-buf import needs Linux\n");
  return kSkipped;
#endif
}

constexpr int kCrowdAcross = 10, kCrowdDown = 8;

// A 1280x960 frame of 80 turned tags, ids 0 to 79; `centres` receives where they are.
std::vector<uint8_t> DrawCrowd(int shift, std::vector<std::array<double, 2>> *centres) {
  constexpr int kWidth = 1280, kHeight = 960, kFine = 8;
  const av::Family *family = av::Family::ByName("tag36h11");
  const int cells = static_cast<int>(family->width_at_border);
  std::vector<uint8_t> image(size_t(kWidth) * kHeight, 200);
  centres->clear();
  for (int id = 0; id < kCrowdAcross * kCrowdDown; ++id) {
    std::vector<uint8_t> white(size_t(cells) * cells, 0);
    for (uint32_t b = 0; b < family->nbits; ++b) {
      if ((family->codes[id] >> (family->nbits - 1 - b)) & 1u) white[size_t(family->bit_y[b]) * cells + family->bit_x[b]] = 1;
    }
    const double cx = 66.3 + 126.0 * (id % kCrowdAcross) + shift, cy = 62.7 + 118.0 * (id / kCrowdAcross), a = 0.02 * (id % 20) - 0.19;
    const double ca = std::cos(a), sa = std::sin(a), cell = 7.0 + 0.1 * (id % 13);
    centres->push_back({cx, cy});
    for (int y = int(cy) - 58; y < int(cy) + 58; ++y) {
      for (int x = int(cx) - 58; x < int(cx) + 58; ++x) {
        int sum = 0;
        for (int k = 0; k < kFine * kFine; ++k) {
          const double dx = x + (k % kFine + 0.5) / kFine - cx, dy = y + (k / kFine + 0.5) / kFine - cy;
          const double u = (dx * ca + dy * sa) / cell + cells / 2.0, v = (dy * ca - dx * sa) / cell + cells / 2.0;
          const bool inside = u >= 0 && v >= 0 && u < cells && v < cells;
          sum += !inside || white[size_t(v) * cells + size_t(u)] ? 200 : 40;
        }
        image[size_t(y) * kWidth + x] = static_cast<uint8_t>(sum / (kFine * kFine));
      }
    }
  }
  return image;
}

// Corner refinement and polish on the GPU give the CPU's tags and corners in frames with many tags. The GPU gets its first
// frame after a crowded one, and its share changes from frame to frame.
void TestCrowded() {
  const struct {
    bool refine, polish, polished;
  } kCases[] = {{true, false, false}, {false, true, true}, {true, true, true}};
  constexpr int kFrames = 4;
  std::vector<std::array<double, 2>> centres[kFrames];
  std::vector<uint8_t> frames[kFrames];
  for (int f = 0; f < 2; ++f) frames[f] = frames[f + 2] = DrawCrowd(f, &centres[f]);
  centres[2] = centres[0];
  centres[3] = centres[1];
  if (!av::vk::Context().caps().unified_memory) {
    std::printf("  the GPU options have no effect without unified memory: CPU is compared with CPU\n");
  }
  av::DetectorOptions options;
  options.width = 1280;
  options.height = 960;
  for (const auto &c : kCases) {
    options.polish = c.polished;
    options.gpu_refine = false;
    options.gpu_polish = false;
    av::Detector cpu(options);
    options.gpu_refine = c.refine;
    options.gpu_polish = c.polish;
    av::Detector gpu(options);
    double worst = 0;
    for (int f = 0; f < kFrames; ++f) {
      const std::vector<av::Detection> a = cpu.Detect(frames[f].data()).detections, b = gpu.Detect(frames[f].data()).detections;
      CHECK(a.size() == size_t(kCrowdAcross * kCrowdDown) && b.size() == a.size());
      for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
        CHECK(a[i].id == b[i].id);
        CHECK(std::hypot(b[i].c[0] - centres[f][size_t(b[i].id)][0], b[i].c[1] - centres[f][size_t(b[i].id)][1]) < 0.05);
        for (int k = 0; k < 4; ++k) worst = std::max(worst, std::hypot(a[i].p[k][0] - b[i].p[k][0], a[i].p[k][1] - b[i].p[k][1]));
      }
    }
    std::printf("  refine %d polish %d: corners within %.4f px of the CPU's\n", c.refine, c.polish, worst);
    CHECK(worst < 0.02);
  }
}

// Run without a Vulkan driver: opening a device is a device error.
void TestNoDevice() {
  CHECK(Throws(av::ErrorCode::kDevice, [] { av::Device::Create(); }));
}

void TestTracking(bool async) {
  const auto frames = Frames("one-tag");
  av::DetectorOptions o = Options(frames[0]);
  o.mode = av::Mode::kTracking;
  o.tracking_async = async;
  av::Detector detector(o);
  int found = 0;
  for (int round = 0; round < 3; ++round) {
    for (const auto &f : frames) found += Ids(detector.Detect(f.grey.data())).count(316) > 0 ? 1 : 0;
  }
  CHECK(found >= 3);
  detector.Reset();
}

void TestLevels() {
  const auto frames = Frames("one-tag");
  av::DetectorOptions o = Options(frames[0]);
  av::Level a, b;
  a.decimation = 2;
  b.decimation = 1;
  o.levels = {a, b};
  av::Detector detector(o);
  CHECK(Ids(detector.Detect(frames[0].grey.data())).count(316) == 1);
}

void TestPose() {
  const auto frames = Frames("one-tag");
  av::DetectorOptions o = Options(frames[0]);
  o.intrinsics.fx = o.intrinsics.fy = 600.0;
  o.intrinsics.cx = 320.0;
  o.intrinsics.cy = 240.0;
  o.tag_size = 0.1;
  av::Detector detector(o);
  const av::Result &r = detector.Detect(frames[0].grey.data());
  CHECK(r.detections.size() == 1 && r.poses.size() == 1);
  CHECK(!r.poses.empty() && r.poses[0].valid && r.poses[0].t[2] > 0.0);
}

void TestStride() {
  const auto frames = Frames("one-tag");
  const eval::Image &im = frames[0];
  const size_t stride = static_cast<size_t>(im.width) + 24;
  std::vector<uint8_t> padded(stride * im.height, 0xAB);
  for (int y = 0; y < im.height; ++y) {
    std::memcpy(padded.data() + y * stride, im.grey.data() + static_cast<size_t>(y) * im.width, im.width);
  }
  av::Detector detector(Options(im));
  const std::multiset<int> a = Ids(detector.Detect(im.grey.data()));
  const std::multiset<int> b = Ids(detector.Detect(padded.data(), stride));
  CHECK(a == b && !a.empty());
}

void TestSharedDevice() {
  const auto frames = Frames("one-tag");
  av::DeviceOptions d;
  d.expected_streams = 2;
  auto device = av::Device::Create(d);
  av::DetectorOptions o0 = Options(frames[0]), o1 = Options(frames[0]);
  o1.stream = 1;
  av::Detector first(o0, device), second(o1, device);
  CHECK(Ids(first.Detect(frames[0].grey.data())).count(316) == 1);
  CHECK(Ids(second.Detect(frames[0].grey.data())).count(316) == 1);
}

// One mode of the threaded test: how a detector is configured and what its results are compared with.
struct ThreadMode {
  const char *name;
  std::function<void(av::DetectorOptions &)> configure;
  bool tracking;   // results are checked for the tag of the one-tag scenario, not frame by frame
  bool pipelined;  // results arrive in order and lag the calls
  int calls;
};

// Detectors on one shared device, each driven by its own thread, with another made and destroyed meanwhile.
void RunThreadMode(const ThreadMode &mode) {
  auto frames = Frames(mode.tracking ? "one-tag" : "many-tags");
  frames.resize(mode.tracking ? 1 : std::min<size_t>(frames.size(), 3));
  av::DeviceOptions d;
  d.expected_streams = 2;
  auto device = av::Device::Create(d);
  av::DetectorOptions base = Options(frames[0]);
  mode.configure(base);
  std::vector<std::multiset<int>> expected;
  {
    av::DetectorOptions ro = base;
    ro.mode = av::Mode::kSync;
    av::Detector reference(ro);
    for (const eval::Image &im : frames) expected.push_back(Ids(reference.Detect(im.grey.data())));
  }
  const std::vector<uint32_t> streams = {0, 0, 1, 3};
  std::vector<std::unique_ptr<av::Detector>> owned;
  for (uint32_t s : streams) {
    av::DetectorOptions o = base;
    o.stream = s;
    owned.push_back(std::make_unique<av::Detector>(o, device));
  }
  std::atomic<bool> go{false};
  std::atomic<int> bad{0}, errors{0}, hits{0}, calls{0};
  const auto drive = [&](av::Detector &det, int n) {
    size_t ready = 0;
    const auto check = [&](const av::Result &r) {
      if (!r.ready) return;
      if (mode.tracking) {
        const std::multiset<int> ids = Ids(r);
        if (ids.count(316) == 1) ++hits;
        if (ids.size() > 1) ++bad;
      } else if (Ids(r) != expected[ready++ % frames.size()]) {
        ++bad;
      }
    };
    for (int i = 0; i < n; ++i) {
      check(det.Detect(frames[static_cast<size_t>(i) % frames.size()].grey.data()));
      ++calls;
    }
    if (mode.pipelined) check(det.Flush());
  };
  std::vector<std::thread> threads;
  for (auto &det : owned) {
    threads.emplace_back([&, p = det.get()] {
      while (!go) std::this_thread::yield();
      try {
        drive(*p, mode.calls);
      } catch (const std::exception &) {
        ++errors;
      }
    });
  }
  threads.emplace_back([&] {
    while (!go) std::this_thread::yield();
    try {
      for (int i = 0; i < 6; ++i) {
        av::DetectorOptions o = base;
        o.stream = static_cast<uint32_t>(i % 3);
        av::Detector extra(o, device);
        drive(extra, 3);
      }
    } catch (const std::exception &) {
      ++errors;
    }
  });
  go = true;
  for (std::thread &t : threads) t.join();
  if (bad != 0 || errors != 0) std::printf("threads %s: %d wrong, %d errors\n", mode.name, bad.load(), errors.load());
  CHECK(bad == 0);
  CHECK(errors == 0);
  if (mode.tracking) {
    CHECK(hits * 2 >= calls);
  }
}

void TestSharedDeviceThreads(const std::string &only) {
  const std::vector<ThreadMode> modes = {
      {"sync", [](av::DetectorOptions &) {}, false, false, 300},
      {"pipelined1", [](av::DetectorOptions &o) { o.mode = av::Mode::kPipelined; o.pipeline_depth = 1; }, false, true, 200},
      {"pipelined2", [](av::DetectorOptions &o) { o.mode = av::Mode::kPipelined; o.pipeline_depth = 2; }, false, true, 200},
      {"tracking", [](av::DetectorOptions &o) { o.mode = av::Mode::kTracking; }, true, false, 200},
      {"trackingasync", [](av::DetectorOptions &o) { o.mode = av::Mode::kTracking; o.tracking_async = true; }, true, false, 200},
      {"levels",
       [](av::DetectorOptions &o) {
         av::Level a, b;
         a.decimation = 2;
         b.decimation = 1;
         o.levels = {a, b};
       },
       false, false, 100},
  };
  for (const ThreadMode &m : modes) {
    if (only.empty() || only == m.name) RunThreadMode(m);
  }
}

void TestErrors() {
  const auto frames = Frames("one-tag");
  const av::DetectorOptions base = Options(frames[0]);
  CHECK(Throws(av::ErrorCode::kInvalidArgument, [&] { av::DetectorOptions o = base; o.width = 0; av::Detector d(o); }));
  CHECK(Throws(av::ErrorCode::kInvalidArgument, [&] { av::DetectorOptions o = base; o.families = {"tagNope"}; av::Detector d(o); }));
  CHECK(Throws(av::ErrorCode::kInvalidArgument, [&] { av::DetectorOptions o = base; o.families = {}; av::Detector d(o); }));
  CHECK(Throws(av::ErrorCode::kInvalidArgument, [&] {
    av::DetectorOptions o = base;
    o.mode = av::Mode::kPipelined;
    o.pipeline_depth = 3;
    av::Detector d(o);
  }));
  CHECK(Throws(av::ErrorCode::kUnsupported, [&] {
    av::DetectorOptions o = base;
    o.mode = av::Mode::kTracking;
    o.levels = {av::Level()};
    av::Detector d(o);
  }));
  CHECK(Throws(av::ErrorCode::kUnsupported, [&] {
    av::DetectorOptions o = base;
    o.families = {"tag36h11", "tag16h5"};
    av::Detector d(o);
  }));
  CHECK(Throws(av::ErrorCode::kInvalidArgument, [&] {
    av::Detector d(base);
    d.Detect(nullptr);
  }));
  CHECK(Throws(av::ErrorCode::kInvalidArgument, [&] { av::DetectorOptions o = base; o.probe_margin = -1.0f; av::Detector d(o); }));
  for (const double size : {-0.1, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
    CHECK(Throws(av::ErrorCode::kInvalidArgument, [&] { av::DetectorOptions o = base; o.tag_size = size; av::Detector d(o); }));
  }
  CHECK(Throws(av::ErrorCode::kInvalidArgument, [&] {
    av::DetectorOptions o = base;
    o.probe_margin = std::numeric_limits<float>::quiet_NaN();
    av::Detector d(o);
  }));
  CHECK(Throws(av::ErrorCode::kInvalidArgument, [&] {
    av::DetectorOptions o = base;
    o.probe_margin = std::numeric_limits<float>::infinity();
    av::Detector d(o);
  }));
  CHECK(Throws(av::ErrorCode::kInvalidArgument, [&] { av::DetectorOptions o = base; o.min_white_black_diff = 256; av::Detector d(o); }));
  // A cluster minimum below 2 is raised, not rejected.
  CHECK(!Throws(av::ErrorCode::kInvalidArgument, [&] { av::DetectorOptions o = base; o.min_cluster_pixels = 0; av::Detector d(o); }));
  // The frame size must divide by the decimation.
  CHECK(Throws(av::ErrorCode::kInvalidArgument, [&] {
    av::Detector d(base);
    d.Detect(frames[0].grey.data(), base.width - 1);
  }));
  CHECK(Throws(av::ErrorCode::kInvalidArgument, [&] {
    av::Detector d(base);
    d.ImportHostFrame(frames[0].grey.data(), 16);
  }));
  CHECK(Throws(av::ErrorCode::kInvalidArgument, [&] {
    av::DeviceOptions o;
    o.device_index = 1000;
    av::Device::Create(o);
  }));
  CHECK(Throws(av::ErrorCode::kInvalidArgument, [&] { av::DetectorOptions o = base; o.width = 642; o.decimation = 4; av::Detector d(o); }));
}

// poll_for_completion and pin_to_big_cores change how a frame is waited for and worked on, not what is detected.
void TestOptions() {
  const auto frames = Frames("many-tags");
  const auto run = [&](const std::function<void(av::DetectorOptions &)> &set) {
    av::DetectorOptions o = Options(frames[0]);
    set(o);
    av::Detector detector(o);
    std::vector<std::vector<av::Detection>> results;
    for (const auto &f : frames) results.push_back(detector.Detect(f.grey.data()).detections);
    return results;
  };
  const auto same = [&](const std::vector<std::vector<av::Detection>> &a, const std::vector<std::vector<av::Detection>> &b) {
    CHECK(a.size() == b.size());
    for (size_t f = 0; f < std::min(a.size(), b.size()); ++f) {
      CHECK(!a[f].empty() && a[f].size() == b[f].size());
      for (size_t i = 0; i < std::min(a[f].size(), b[f].size()); ++i) {
        CHECK(a[f][i].id == b[f][i].id);
        CHECK(LargestCornerGap(a[f][i], b[f][i]) < 0.02);
      }
    }
  };
  const auto automatic = run([](av::DetectorOptions &o) { o.poll_for_completion = av::Toggle::kAuto; });
  same(automatic, run([](av::DetectorOptions &o) { o.poll_for_completion = av::Toggle::kOff; }));
  same(automatic, run([](av::DetectorOptions &o) { o.poll_for_completion = av::Toggle::kOn; }));
  same(run([](av::DetectorOptions &o) { o.pin_to_big_cores = true; }),
       run([](av::DetectorOptions &o) { o.pin_to_big_cores = false; }));
}

// The candidate filters, on grey-margin frame 0: ids 551 (largest tag), 134 and 340 (smallest).
std::multiset<int> FilteredIds(const eval::Image &im, const std::function<void(av::DetectorOptions &)> &set,
                               uint32_t *candidates = nullptr) {
  av::DetectorOptions o = Options(im);
  set(o);
  av::Detector detector(o);
  const av::Result &r = detector.Detect(im.grey.data());
  if (candidates != nullptr) *candidates = r.timing.candidates;
  return Ids(r);
}

void TestFilters() {
  const auto frames = Frames("grey-margin");
  const eval::Image &im = frames[0];
  const std::multiset<int> all = {551, 134, 340};
  const std::multiset<int> big = {551};
  CHECK(FilteredIds(im, [](av::DetectorOptions &) {}) == all);

  // Untouched and explicitly default options agree.
  CHECK(FilteredIds(im, [](av::DetectorOptions &o) {
          o.min_white_black_diff = 5;
          o.min_cluster_pixels = 24;
          o.min_tag_pixels = 0;
          o.probe_margin = 0.0f;
        }) == all);

  CHECK(FilteredIds(im, [](av::DetectorOptions &o) { o.min_white_black_diff = 255; }).empty());
  CHECK(FilteredIds(im, [](av::DetectorOptions &o) { o.min_tag_pixels = 400; }) == big);
  CHECK(FilteredIds(im, [](av::DetectorOptions &o) { o.min_cluster_pixels = 100000; }).empty());
  CHECK(FilteredIds(im, [](av::DetectorOptions &o) { o.min_cluster_pixels = 800; }) == big);
  // Below 2 is raised to 2, so the run still detects.
  CHECK(FilteredIds(im, [](av::DetectorOptions &o) { o.min_cluster_pixels = 0; }).count(551) == 1);

  // The margin gate drops a candidate before refinement, so every quad is still handed to the decoder but none
  // decodes; it needs edge refinement and, as here, one family.
  uint32_t plain = 0, gated = 0;
  CHECK(FilteredIds(im, [](av::DetectorOptions &) {}, &plain) == all);
  CHECK(FilteredIds(im, [](av::DetectorOptions &o) { o.probe_margin = 1.0e6f; }, &gated).empty());
  CHECK(plain >= 3 && gated == plain);
  CHECK(FilteredIds(im, [](av::DetectorOptions &o) { o.probe_margin = 1.0e6f; o.refine_edges = false; }) ==
        FilteredIds(im, [](av::DetectorOptions &o) { o.refine_edges = false; }));
  CHECK(FilteredIds(im, [](av::DetectorOptions &o) { o.probe_margin = 1.0f; }) == all);

  // The other modes take the same fields.
  for (uint32_t depth : {1u, 2u}) {
    av::DetectorOptions o = Options(im);
    o.mode = av::Mode::kPipelined;
    o.pipeline_depth = depth;
    o.min_white_black_diff = 255;
    av::Detector detector(o);
    detector.Detect(im.grey.data());
    detector.Detect(im.grey.data());
    const av::Result &r = detector.Flush();
    CHECK(r.ready && r.detections.empty());
  }
  for (bool async : {false, true}) {
    av::DetectorOptions o = Options(im);
    o.mode = av::Mode::kTracking;
    o.tracking_async = async;
    o.probe_margin = 1.0e6f;
    av::Detector detector(o);
    CHECK(detector.Detect(im.grey.data()).detections.empty());
    o.probe_margin = 0.0f;
    o.min_tag_pixels = 400;
    av::Detector sized(o);
    const av::Result &r = sized.Detect(im.grey.data());
    CHECK(Ids(r).count(134) == 0 && Ids(r).count(340) == 0);
  }
}

// A level's own min_tag_pixels wins for that level; the detector-wide value fills the levels that have none.
void TestFilterLevels() {
  const auto frames = Frames("grey-margin");
  const eval::Image &im = frames[0];
  av::Level a, b;
  a.decimation = 2;
  b.decimation = 1;
  const auto run = [&](const av::Level &second) {
    return FilteredIds(im, [&](av::DetectorOptions &o) {
      o.min_tag_pixels = 400;
      o.levels = {a, second};
    });
  };
  CHECK(run(b) == std::multiset<int>({551}));
  av::Level own = b;
  own.min_tag_pixels = 40;
  CHECK(run(own) == std::multiset<int>({551, 134, 340}));
}

}  // namespace

int main(int argc, char **argv) {
  if (argc < 2) {
    std::printf("usage: facade_test CORPUS_DIR [group] [--gpu-options]\n");
    return 2;
  }
  g_corpus = argv[1];
  const std::string which = argc > 2 ? argv[2] : "all";
  const bool all = which == "all";
  g_gpu_options = argc > 3 && std::string(argv[3]) == "--gpu-options";
  if (g_gpu_options) av::Options::Override("gpu_polish_tags", "1");
  try {
    if (which == "yuyv") {
      const int code = TestYuyvImport();
      if (code != 0) return code;
    }
    if (which == "nodevice") TestNoDevice();
    if (all || which == "sync") TestSync();
    if (all || which == "pipelined") TestPipelined(1), TestPipelined(2);
    if (all || which == "tracking") TestTracking(false), TestTracking(true), TestTrackingPolish();
    if (all || which == "lifetime") {
      for (uint32_t depth : {1u, 2u}) TestPipelinedLifetime(depth, true), TestPipelinedLifetime(depth, false);
    }
    if (all || which == "crowded") TestCrowded();
    if (all || which == "levels") TestLevels();
    if (all || which == "pose") TestPose();
    if (all || which == "stride") TestStride();
    if (all || which == "device") TestSharedDevice();
    if (all || which.rfind("threads", 0) == 0) TestSharedDeviceThreads(which.size() > 8 ? which.substr(8) : "");
    if (all || which == "filters") TestFilters(), TestFilterLevels();
    if (all || which == "errors") TestErrors();
    if (all || which == "options") TestOptions();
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
