// Tests zero-copy input through dma-buf import (Linux).
//   dmabuf_import_test --pgm <file> [--iterations N] [--decimation N]  (dma-heap buffer from a PGM)
//   dmabuf_import_test --camera /dev/video0 [--width W --height H] [--frames N]
// Each path runs Detect() on a normal copied frame and on the imported buffer, and requires the
// resulting line-fit points to be identical; timings are host wall time per Detect() including the
// work needed to make the frame available (the luma extraction for the camera's YUYV).
#include <fcntl.h>
#include <linux/dma-buf.h>
#include <linux/dma-heap.h>
#include <linux/videodev2.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "vkapriltag/apriltag_family.h"
#include "vkapriltag/common/pgm_io.h"
#include "vkapriltag/gpu/GpuDetector.h"
#include "vkapriltag/gpu/QuadDecode.h"
#include "vkapriltag/vk/Context.h"

namespace {

using Clock = std::chrono::steady_clock;

// Returns the milliseconds elapsed since a time.
// t0: the start time.
double MsSince(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// Cleans and invalidates the CPU data cache for a range down to DRAM (arm64 EL0 `dc civac`), for producers that fill a
// buffer through the CPU (such as uvcvideo) whose dma-buf exporter does not implement begin/end_cpu_access.
// Does nothing on other architectures.
// p: the start of the range.
// Bytes: the length of the range.
void FlushCpuCache(const void *p, size_t Bytes) {
#if defined(__aarch64__)
  const uintptr_t Line = 64;
  uintptr_t a = reinterpret_cast<uintptr_t>(p) & ~(Line - 1);
  const uintptr_t End = reinterpret_cast<uintptr_t>(p) + Bytes;
  for (; a < End; a += Line) asm volatile("dc civac, %0" : : "r"(a) : "memory");
  asm volatile("dsb sy" : : : "memory");
#else
  (void)p;
  (void)Bytes;
#endif
}

// Issues DMA_BUF_IOCTL_SYNC on a dma-buf, ignoring failure.
// fd: the dma-buf file descriptor.
// Flags: the DMA_BUF_SYNC_* flags.
void SyncDmaBuf(int fd, uint64_t Flags) {
  dma_buf_sync Sync{};
  Sync.flags = Flags;
  ioctl(fd, DMA_BUF_IOCTL_SYNC, &Sync);
}

// Point append order varies between runs, so paths are compared by their fitted quads, which do
// not depend on it.
using Quads = std::vector<vkat::DetectedQuad>;

// Returns a copy of the quads sorted by the first corner's x, then y.
// q: the quads.
Quads SortedQuads(const Quads &q) {
  Quads Out = q;
  std::sort(Out.begin(), Out.end(), [](const auto &a, const auto &b) {
    return a.p[0][0] != b.p[0][0] ? a.p[0][0] < b.p[0][0] : a.p[0][1] < b.p[0][1];
  });
  return Out;
}

// Returns whether two sets hold the same quads, in any order, with corners equal to within 0.001.
// x: one set.
// y: the other set.
bool SameQuads(const Quads &x, const Quads &y) {
  if (x.size() != y.size()) return false;
  const Quads a = SortedQuads(x), b = SortedQuads(y);
  for (size_t i = 0; i < a.size(); ++i) {
    for (int k = 0; k < 4; ++k) {
      for (int c = 0; c < 2; ++c) {
        if (std::abs(a[i].p[k][c] - b[i].p[k][c]) > 1e-3) return false;
      }
    }
  }
  return true;
}

// Decimation for every detector this tool creates (--decimation).
uint32_t g_Decimation = 2;

// Returns the detector configuration for a frame size and tag family, with g_Decimation.
// w: the frame width in pixels.
// h: the frame height in pixels.
// tf: the tag family.
vkat::DetectorConfig MakeConfig(uint32_t w, uint32_t h, const vkat::Family *tf) {
  vkat::DetectorConfig Config;
  Config.Width = w;
  Config.Height = h;
  Config.Decimation = g_Decimation;
  Config.TagWidth = static_cast<uint32_t>(tf->WidthAtBorder);
  Config.ReversedBorder = tf->ReversedBorder;
  Config.NormalBorder = !tf->ReversedBorder;
  return Config;
}

// Returns the file descriptor of a new dma-buf from the system dma-heap, or -1 on failure.
// Bytes: the buffer's size.
int AllocHeap(size_t Bytes) {
  int Heap = open("/dev/dma_heap/system", O_RDWR | O_CLOEXEC);
  if (Heap < 0) return -1;
  dma_heap_allocation_data Alloc{};
  Alloc.len = Bytes;
  Alloc.fd_flags = O_RDWR | O_CLOEXEC;
  const int r = ioctl(Heap, DMA_HEAP_IOCTL_ALLOC, &Alloc);
  close(Heap);
  return r < 0 ? -1 : static_cast<int>(Alloc.fd);
}

// Compares Detect() on a copied frame with Detect() on an imported dma-heap buffer holding the same image, and prints
// timings. Returns 0 if the quads always match, 2 if not and 1 on a failure.
// Pgm: the image to load.
// Iterations: the number of timed iterations, after 5 untimed ones.
// tf: the tag family.
// Yuyv: whether the dma-buf holds the image as YUYV rather than grey.
int RunHeap(const std::string &Pgm, int Iterations, const vkat::Family *tf, bool Yuyv) {
  std::vector<uint8_t> Grey;
  uint32_t w = 0, h = 0;
  if (!vkat::LoadGreyPgm(Pgm, &Grey, &w, &h)) {
    std::cerr << "Failed to load " << Pgm << std::endl;
    return 1;
  }
  const size_t Bytes = ((Yuyv ? 2 : 1) * Grey.size() + 4095) / 4096 * 4096;
  const int fd = AllocHeap(Bytes);
  if (fd < 0) {
    std::cerr << "dma-heap allocation failed\n";
    return 1;
  }
  auto *pMapped = static_cast<uint8_t *>(mmap(nullptr, Bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0));
  if (pMapped == MAP_FAILED) {
    std::cerr << "mmap of the dma-buf failed\n";
    return 1;
  }
  SyncDmaBuf(fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
  if (Yuyv) {
    for (size_t p = 0; p < Grey.size(); ++p) {
      pMapped[2 * p] = Grey[p];
      pMapped[2 * p + 1] = 128;
    }
  } else {
    std::memcpy(pMapped, Grey.data(), Grey.size());
  }
  SyncDmaBuf(fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);

  vkat::vk::Context Ctx;
  const vkat::DetectorConfig Config = MakeConfig(w, h, tf);
  vkat::GpuDetector Detector(Ctx, Config);
  const vkat::QuadDecode QuadDecoder(Config);
  if (!Ctx.GetCaps().HasExternalMemoryDmaBuf) {
    std::cerr << "device lacks dma-buf import\n";
    return 1;
  }
  Detector.ImportDmaBufFrame(pMapped, fd, Bytes, Yuyv);

  std::vector<double> CopyMs, ImportMs;
  bool Identical = true;
  for (int i = 0; i < Iterations + 5; ++i) {
    auto t0 = Clock::now();
    Detector.Detect(Grey.data());
    const double c = MsSince(t0);
    const Quads Ref = QuadDecoder.Decode(Detector.LastLineFitPoints);
    t0 = Clock::now();
    Detector.Detect(pMapped);
    const double m = MsSince(t0);
    Identical = Identical && SameQuads(Ref, QuadDecoder.Decode(Detector.LastLineFitPoints));
    if (i >= 5) {
      CopyMs.push_back(c);
      ImportMs.push_back(m);
    }
  }
  std::sort(CopyMs.begin(), CopyMs.end());
  std::sort(ImportMs.begin(), ImportMs.end());
  std::cout << "heap dma-buf: line-fit points identical to the copy path: "
            << (Identical ? "YES" : "NO") << "\n  Detect() median: copy=" << CopyMs[CopyMs.size() / 2]
            << " ms, import=" << ImportMs[ImportMs.size() / 2] << " ms ("
            << Detector.LastLineFitPoints.size() << " points)\n";
  return Identical ? 0 : 2;
}

struct CamBuf {
  uint8_t *pStart = nullptr;
  size_t Length = 0;
  int Dmabuf = -1;
};

// Compares Detect() on copied luma with Detect() on the imported capture buffer of each camera frame, and prints
// timings. Returns 0 if the quads always match, 2 if not, 3 if the import fails and 1 on other failures.
// Dev: the camera's device path.
// WantW: the requested width in pixels.
// WantH: the requested height in pixels.
// Frames: the number of timed frames, after 5 untimed ones.
// tf: the tag family.
// SyncMode: before the GPU reads a buffer: 1 ends a dma-buf sync, 2 starts and ends one, 3 flushes the CPU cache; other
// values do nothing.
int RunCamera(const std::string &Dev, uint32_t WantW, uint32_t WantH, int Frames,
              const vkat::Family *tf, int SyncMode) {
  const int fd = open(Dev.c_str(), O_RDWR);
  if (fd < 0) {
    std::cerr << "cannot open " << Dev << std::endl;
    return 1;
  }
  v4l2_format Fmt{};
  Fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
  Fmt.fmt.pix.width = WantW;
  Fmt.fmt.pix.height = WantH;
  Fmt.fmt.pix.pixelformat = V4L2_PIX_FMT_YUYV;
  Fmt.fmt.pix.field = V4L2_FIELD_NONE;
  if (ioctl(fd, VIDIOC_S_FMT, &Fmt) < 0 || Fmt.fmt.pix.pixelformat != V4L2_PIX_FMT_YUYV) {
    std::cerr << "camera does not provide YUYV at the requested size\n";
    return 1;
  }
  const uint32_t w = Fmt.fmt.pix.width, h = Fmt.fmt.pix.height;
  std::cout << "camera format: YUYV " << w << "x" << h << " stride " << Fmt.fmt.pix.bytesperline
            << std::endl;
  if (Fmt.fmt.pix.bytesperline != w * 2 || w % 2 != 0 || h % 2 != 0) {
    std::cerr << "row padding or odd size not supported by this test\n";
    return 1;
  }

  v4l2_requestbuffers Req{};
  Req.count = 4;
  Req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
  Req.memory = V4L2_MEMORY_MMAP;
  if (ioctl(fd, VIDIOC_REQBUFS, &Req) < 0) {
    std::cerr << "REQBUFS failed\n";
    return 1;
  }
  std::vector<CamBuf> Buffers(Req.count);
  for (uint32_t i = 0; i < Req.count; ++i) {
    v4l2_buffer b{};
    b.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    b.memory = V4L2_MEMORY_MMAP;
    b.index = i;
    if (ioctl(fd, VIDIOC_QUERYBUF, &b) < 0) {
      std::cerr << "VIDIOC_QUERYBUF failed: " << std::strerror(errno) << std::endl;
      return 1;
    }
    void *pStart = mmap(nullptr, b.length, PROT_READ | PROT_WRITE, MAP_SHARED, fd, b.m.offset);
    if (pStart == MAP_FAILED) {
      std::cerr << "mmap of camera buffer " << i << " failed: " << std::strerror(errno) << std::endl;
      return 1;
    }
    Buffers[i].Length = b.length;
    Buffers[i].pStart = static_cast<uint8_t *>(pStart);
    v4l2_exportbuffer ex{};
    ex.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    ex.index = i;
    ex.flags = O_RDWR | O_CLOEXEC;
    if (ioctl(fd, VIDIOC_EXPBUF, &ex) < 0) {
      std::cerr << "VIDIOC_EXPBUF failed: " << std::strerror(errno) << std::endl;
      return 1;
    }
    Buffers[i].Dmabuf = ex.fd;
  }

  vkat::vk::Context Ctx;
  const vkat::DetectorConfig Config = MakeConfig(w, h, tf);
  vkat::GpuDetector Detector(Ctx, Config);
  const vkat::QuadDecode QuadDecoder(Config);
  if (!Ctx.GetCaps().HasExternalMemoryDmaBuf) {
    std::cerr << "device lacks dma-buf import\n";
    return 1;
  }
  try {
    for (CamBuf &b : Buffers) Detector.ImportDmaBufFrame(b.pStart, b.Dmabuf, b.Length, /*yuyv=*/true);
  } catch (const std::exception &e) {
    std::cerr << "dma-buf import of a V4L2 capture buffer failed: " << e.what() << std::endl;
    return 3;
  }
  std::cout << "imported " << Buffers.size() << " capture buffers as Vulkan buffers\n";

  for (uint32_t i = 0; i < Req.count; ++i) {
    v4l2_buffer b{};
    b.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    b.memory = V4L2_MEMORY_MMAP;
    b.index = i;
    ioctl(fd, VIDIOC_QBUF, &b);
  }
  int Type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
  ioctl(fd, VIDIOC_STREAMON, &Type);

  std::vector<uint8_t> Grey(static_cast<size_t>(w) * h);
  std::vector<double> CopyMs, ImportMs, FlushMs;
  int Identical = 0, Differing = 0;
  double CornerPointCount = 0;
  for (int i = 0; i < Frames + 5; ++i) {
    v4l2_buffer b{};
    b.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    b.memory = V4L2_MEMORY_MMAP;
    if (ioctl(fd, VIDIOC_DQBUF, &b) < 0) {
      std::cerr << "DQBUF failed: " << std::strerror(errno) << std::endl;
      return 1;
    }
    CamBuf &cb = Buffers[b.index];
    // The kernel filled the buffer through the CPU cache; flush it for the GPU (which is not
    // cache-coherent with the CPU).
    if (SyncMode == 3) {
      const auto tf0 = Clock::now();
      FlushCpuCache(cb.pStart, cb.Length);
      if (i >= 5) FlushMs.push_back(MsSince(tf0));
    }
    if (SyncMode == 1) SyncDmaBuf(cb.Dmabuf, DMA_BUF_SYNC_END | DMA_BUF_SYNC_RW);
    if (SyncMode == 2) {
      SyncDmaBuf(cb.Dmabuf, DMA_BUF_SYNC_START | DMA_BUF_SYNC_RW);
      SyncDmaBuf(cb.Dmabuf, DMA_BUF_SYNC_END | DMA_BUF_SYNC_RW);
    }

    auto t0 = Clock::now();  // current path: CPU luma extraction + copy upload
    for (size_t p = 0; p < Grey.size(); ++p) Grey[p] = cb.pStart[2 * p];
    Detector.Detect(Grey.data());
    const double c = MsSince(t0);
    const Quads Ref = QuadDecoder.Decode(Detector.LastLineFitPoints);
    t0 = Clock::now();  // zero-copy path: the GPU reads the capture buffer in place
    Detector.Detect(cb.pStart);
    const double m = MsSince(t0);
    if (i >= 5) {
      CopyMs.push_back(c);
      ImportMs.push_back(m);
      CornerPointCount += static_cast<double>(Ref.size());
      (SameQuads(Ref, QuadDecoder.Decode(Detector.LastLineFitPoints)) ? Identical : Differing)++;
    }
    ioctl(fd, VIDIOC_QBUF, &b);
  }
  ioctl(fd, VIDIOC_STREAMOFF, &Type);
  std::sort(CopyMs.begin(), CopyMs.end());
  std::sort(ImportMs.begin(), ImportMs.end());
  std::cout << "camera dma-buf import: frames identical to the copy path: " << Identical << " / "
            << Identical + Differing << " (mean " << CornerPointCount / std::max(1, Identical + Differing)
            << " line-fit points per frame)\n  host time per frame (median): copy path (luma + upload + Detect)="
            << CopyMs[CopyMs.size() / 2] << " ms, import path (Detect)="
            << ImportMs[ImportMs.size() / 2] << " ms";
  if (!FlushMs.empty()) {
    std::sort(FlushMs.begin(), FlushMs.end());
    std::cout << "; cache flush before import (median)=" << FlushMs[FlushMs.size() / 2] << " ms";
  }
  std::cout << "\n";
  return Differing == 0 ? 0 : 2;
}

}  // namespace

// Runs the camera test or, without --camera, the dma-heap test. Returns the test's result, or 1 on a usage error.
// Argc: the number of command line arguments.
// pArgv: the options listed at the top of the file, and --yuyv and --sync.
int main(int Argc, char **pArgv) {
  std::string Pgm, Camera;
  int Iterations = 200, Frames = 60, SyncMode = 1;
  bool YuyvHeap = false;
  uint32_t Width = 640, Height = 480;
  try {
    for (int i = 1; i < Argc; ++i) {
      const std::string Arg = pArgv[i];
      auto Next = [&]() -> std::string {
        if (i + 1 >= Argc) throw std::invalid_argument("missing value for " + Arg);
        return pArgv[++i];
      };
      // A count of at least 1; std::stoi throws on text that is not a number.
      auto Count = [&]() {
        const int v = std::stoi(Next());
        if (v < 1) throw std::invalid_argument(Arg + " must be at least 1");
        return v;
      };
      if (Arg == "--pgm") Pgm = Next();
      else if (Arg == "--camera") Camera = Next();
      else if (Arg == "--iterations") Iterations = Count();
      else if (Arg == "--decimation") g_Decimation = static_cast<uint32_t>(Count());
      else if (Arg == "--yuyv") YuyvHeap = true;
      else if (Arg == "--frames") Frames = Count();
      else if (Arg == "--sync") SyncMode = std::stoi(Next());
      else if (Arg == "--width") Width = static_cast<uint32_t>(Count());
      else if (Arg == "--height") Height = static_cast<uint32_t>(Count());
      else throw std::invalid_argument("unknown argument: " + Arg);
    }
  } catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return 1;
  }
  const vkat::Family *tf = nullptr;
  if (!SetupTagFamily(&tf, "tag36h11")) return 1;
  struct FamilyOwner {
    const vkat::Family *tf;

    // Tears down the tag family.
    ~FamilyOwner() { TeardownTagFamily(&tf, "tag36h11"); }
  } Owner{tf};
  try {
    if (!Camera.empty()) return RunCamera(Camera, Width, Height, Frames, tf, SyncMode);
    if (!Pgm.empty()) return RunHeap(Pgm, Iterations, tf, YuyvHeap);
  } catch (const std::exception &e) {
    std::cerr << "Failed: " << e.what() << std::endl;
    return 1;
  }
  std::cerr << "Usage: dmabuf_import_test --pgm <file> | --camera /dev/video0 [--width W --height H]\n";
  return 1;
}
