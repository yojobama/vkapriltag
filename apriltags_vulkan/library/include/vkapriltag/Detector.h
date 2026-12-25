#pragma once

// The detector's public interface: one object that owns the Vulkan device, the GPU stages and the CPU tail.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "vkapriltag/Detection.h"
#include "vkapriltag/Pose.h"
#include "vkapriltag/Version.h"

namespace vkat {

enum class ErrorCode {
  kInvalidArgument,  // an option or an argument is out of range
  kUnsupported,      // the combination of options or the device cannot do it
  kDevice,           // Vulkan or the driver failed
  kRuntime,          // anything else
};

// Every failure the library reports.
class Error : public std::runtime_error {
 public:
  Error(ErrorCode Code, const std::string &Message) : std::runtime_error(Message), m_Code(Code) {}
  ErrorCode GetCode() const { return m_Code; }

 private:
  ErrorCode m_Code;
};

// How frames are processed.
enum class Mode {
  kSync,       // Detect() returns the detections of the frame it was given
  kPipelined,  // Detect() returns the frame given `PipelineDepth` calls earlier while the GPU works on this one
  kTracking,   // slow scenes skip the GPU: tags found on keyframes are followed on the frames between
};

// A choice that the detector can make itself from the device.
enum class Toggle { kAuto, kOff, kOn };

// One decimation level of a multi-level detector (levels run one after another and their candidates merge).
struct Level {
  uint32_t Decimation = 1;
  bool Box = false;           // average each block instead of copying its top-left pixel
  uint32_t MinTagPixels = 0;  // smallest tag side this level looks for (0: no limit)
  uint32_t MaxTagPixels = 0;  // largest tag side this level looks for (0: no limit)
};

// The GPU the detectors run on. Several detectors (cameras) can share one.
struct DeviceOptions {
  int DeviceIndex = -1;          // -1 picks the best device (discrete before integrated)
  bool AllowCpuDevice = false;   // permit a software rasteriser such as lavapipe
  uint32_t ExpectedStreams = 1;  // detectors that will run at the same time on this device
  bool Verbose = false;          // print the device and its limits when it is opened
};

class Device {
 public:
  static std::shared_ptr<Device> Create(const DeviceOptions &DeviceSettings = DeviceOptions());
  ~Device();
  Device(const Device &) = delete;
  Device &operator=(const Device &) = delete;

  // The device's name and type, for example "AMD Radeon RX 9060 XT (discrete GPU, Vulkan 1.4.359)".
  std::string Describe() const;

  struct Impl;
  Impl &GetImpl() { return *m_pImpl; }

 private:
  Device();
  std::unique_ptr<Impl> m_pImpl;
};

// What a detector does.
struct DetectorOptions {
  uint32_t Width = 0;  // frame size in pixels; each must divide by `Decimation`
  uint32_t Height = 0;
  std::vector<std::string> Families = {"tag36h11"};  // tag36h11, tag25h9, tag16h5, tagCircle21h7, tagCircle49h12,
                                                      // tagStandard41h12, tagStandard52h13, tagCustom48h12
  uint32_t Decimation = 2;  // the GPU works on the frame reduced by this factor; 1 reads every pixel
  Mode DetectionMode = Mode::kSync;
  uint32_t PipelineDepth = 1;  // kPipelined: frames in flight, 1 or 2
  bool TrackingAsync = false;  // kTracking: find new tags on a background thread
  std::vector<Level> Levels;   // several decimations at once; empty uses `Decimation` alone (kSync only)

  // Accuracy and recall features.
  bool RefineEdges = true;      // refine each candidate's corners before decoding
  bool SmallTagRescue = false;  // find tags below about 24 pixels that the decimated image loses
  bool HullQuad = false;        // recover tags whose border is partly covered
  bool Polish = false;          // fit the whole tag's appearance for the most precise corners (slower)

  // Candidate filters. Small-tag rescue adjusts the first two on top of these.
  uint32_t MinWhiteBlackDiff = 5;  // smallest grey-level contrast of a block that is labelled, 0 to 255 (rescue: at least 8)
  uint32_t MinClusterPixels = 24;  // fewest boundary points of a blob in the decimated image (below 2: 2; rescue: at most 8)
  uint32_t MinTagPixels = 0;       // smallest tag side in full-resolution pixels; raises the cluster minimum (0: off)
  float ProbeMargin = 0.0f;        // drops a candidate whose unrefined decision margin (grey levels) is below this (0: off)

  // Pose, from the detections' homographies, when `TagSize` is positive (in the unit you want the pose in; 0: no pose).
  CameraIntrinsics Intrinsics;
  double TagSize = 0.0;

  uint32_t CpuThreads = 0;  // threads for the CPU stages including the caller's; 0 uses the whole CPU
  uint32_t Stream = 0;      // queue of a shared device (wraps past the queue count); every detector has its own lane

  // Speed choices: the same tags are found; `GpuPolish` can move a corner by a few ten-thousandths of a pixel.
  bool GpuRefine = false;     // refine part of the candidates of crowded frames on the GPU (integrated GPUs, kSync)
  bool GpuPolish = false;     // polish the tags of crowded frames on the GPU (integrated GPUs, kSync, with `Polish`)
  bool CpuThreshold = false;  // threshold on the CPU together with the decimation
  Toggle PollForCompletion = Toggle::kAuto;  // poll for the GPU's completion instead of waiting on a fence
  bool PinToBigCores = true;  // pin CPU threads to the big cores where core capacities differ
};

// Per-frame times in milliseconds. The GPU figure is a wall-clock time from upload to readback.
struct Timing {
  double GpuMs = 0.0;
  double QuadMs = 0.0;    // quad fit on the CPU (kSync and multi-level)
  double DecodeMs = 0.0;  // refine and decode on the CPU (kSync and multi-level)
  double PoseMs = 0.0;
  double TotalMs = 0.0;     // the whole Detect() call
  uint32_t Candidates = 0;  // quads handed to the decoder
  uint32_t Submits = 0;     // GPU queue submissions
};

struct Result {
  bool Ready = false;  // false for the first `PipelineDepth` calls in kPipelined mode
  std::vector<Detection> Detections;
  std::vector<TagPose> Poses;  // one per detection when pose is on
  Timing FrameTiming;
};

// One detector is used by one thread at a time; detectors sharing a device may run on different threads at once,
// each with its own or a shared queue.
class Detector {
 public:
  // Opens its own device.
  explicit Detector(const DetectorOptions &Options);
  // Runs on a device that other detectors share.
  Detector(const DetectorOptions &Options, std::shared_ptr<Device> pDevice);
  ~Detector();
  Detector(const Detector &) = delete;
  Detector &operator=(const Detector &) = delete;

  // Detects the tags of one frame of tightly packed 8-bit greyscale (width * height bytes), or of rows `Stride`
  // bytes apart when `Stride` is not 0 (at least `width`; they are copied). The result stays valid until the next call.
  // kPipelined reads a tightly packed frame in place: keep it unchanged until `PipelineDepth` further calls of
  // Detect() or Flush() have returned, or the detector is destroyed. The other modes are done with it on return.
  const Result &Detect(const uint8_t *pGrey, size_t Stride = 0);
  // The same, but the frame may be changed or freed as soon as the call returns, in every mode.
  const Result &DetectCopy(const uint8_t *pGrey, size_t Stride = 0);

  // kPipelined: finishes the oldest frame in flight and returns its detections; with none left the result is empty and
  // not `Ready`, so call it until then to drain every frame. Other modes: the last result.
  const Result &Flush();

  // Experimental: on a device whose imported memory is not coherent the GPU may read old pixels; use Detect() if in doubt.
  // Reads this frame buffer in place instead of copying it: `Bytes` at least width * height, and `pMemory` and `Bytes`
  // aligned as the device requires. Later calls to Detect() with the same pointer use the import. The buffer must
  // outlive the detector.
  void ImportHostFrame(const uint8_t *pMemory, size_t Bytes);
  // The same for a dma-buf file descriptor; `pKey` is the buffer's mapping, readable by the CPU, later passed to Detect().
  // `Yuyv` marks packed YUYV frames without row padding (`Bytes` at least 2 * width * height), of which only the luma is
  // read; kTracking does not take them.
  void ImportDmaBufFrame(const uint8_t *pKey, int DmabufFd, size_t Bytes, bool Yuyv = false);

  // Forgets the tracks of kTracking mode (for example after a scene cut).
  void Reset();

  // The frame size this detector was made for.
  uint32_t GetWidth() const;
  uint32_t GetHeight() const;

  // A one-line description of the device and the buffers.
  std::string Describe() const;

  struct Impl;

 private:
  std::unique_ptr<Impl> m_pImpl;
};

}  // namespace vkat
