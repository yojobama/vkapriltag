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
  // Makes an error with a code and a text; what() returns the text.
  // Code: the kind of failure.
  // Message: what went wrong, for a person to read.
  Error(ErrorCode Code, const std::string &Message) : std::runtime_error(Message), m_Code(Code) {}

  // Returns the kind of failure.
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
  uint32_t MinTagPixels = 0;  // smallest tag side this level looks for (0: DetectorOptions::MinTagPixels)
  uint32_t MaxTagPixels = 0;  // largest tag side this level looks for (0: no limit)
};

enum class DeviceType { kDiscrete, kIntegrated, kVirtual, kCpu, kOther };

// A device that detectors can run on, as listed by Device::List().
struct DeviceInfo {
  int Index = -1;                        // for DeviceOptions::DeviceIndex; may change with drivers, GPUs or a restart
  std::string Name;                      // as the driver reports it
  DeviceType Type = DeviceType::kOther;  // kCpu is a software device, which needs DeviceOptions::AllowCpuDevice

  // 32 hexadecimal digits that stay the same across restarts, to store in settings and look up at the next start; empty
  // if the driver gives none. Some drivers build them from the slot the GPU is in, and two drivers for one GPU can report
  // the same digits: compare `Name` as well.
  std::string Uuid;
};

// The GPU the detectors run on. Several detectors (cameras) can share one.
struct DeviceOptions {
  int DeviceIndex = -1;          // from Device::List(); -1 picks the best device (discrete before integrated)
  bool AllowCpuDevice = false;   // permit a software rasteriser such as lavapipe
  uint32_t ExpectedStreams = 1;  // detectors that will run at the same time on this device
  bool Verbose = false;          // print the device and its limits when it is opened
};

class Device {
 public:
  // Lists the devices that can be opened, best first: the first that is not kCpu is the one DeviceIndex -1 picks. Empty
  // if there is none or no Vulkan driver is installed. Opens no device; throws Error (kDevice) if Vulkan fails.
  // The variable APRILTAG_VK_DEVICE, if set, overrides DeviceIndex in Create() but does not change this list.
  static std::vector<DeviceInfo> List();

  // Opens a Vulkan device. Detectors share it through the returned pointer, and it is closed when the last owner lets
  // go. Throws Error if no suitable device can be opened.
  // DeviceSettings: which device to take and how it will be used.
  static std::shared_ptr<Device> Create(const DeviceOptions &DeviceSettings = DeviceOptions());

  // Closes the Vulkan device.
  ~Device();
  Device(const Device &) = delete;
  Device &operator=(const Device &) = delete;

  // Returns the device's name, type and limits, for example "AMD Radeon RX 9060 XT (discrete GPU, Vulkan 1.4.359)".
  std::string Describe() const;

  struct Impl;

  // Returns the device's internal state, for the library's own use. The reference is valid as long as the Device.
  Impl &GetImpl() { return *m_pImpl; }

 private:
  // Makes a device with no Vulkan context yet; use Create().
  Device();
  std::unique_ptr<Impl> m_pImpl;
};

// What a detector does.
struct DetectorOptions {
  uint32_t Width = 0;  // frame size in pixels; each must divide by `Decimation` (with `Levels`, by each level's)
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

  // Candidate filters. With `Decimation` above 1, small-tag rescue adjusts the first two on top of these.
  uint32_t MinWhiteBlackDiff = 5;  // smallest grey-level contrast of a block that is labelled, 0 to 255 (rescue: at least 8)
  uint32_t MinClusterPixels = 24;  // fewest boundary points of a blob in the decimated image (below 2: 2; rescue: at most 8)
  uint32_t MinTagPixels = 0;       // smallest tag side in full-resolution pixels; raises the cluster minimum (0: off)
  float ProbeMargin = 0.0f;        // drops a candidate whose unrefined decision margin (grey levels) is below this (0: off)

  // Pose, from the detections' homographies, when `TagSize` is positive (in the unit you want the pose in; 0: no pose).
  CameraIntrinsics Intrinsics;
  double TagSize = 0.0;

  uint32_t CpuThreads = 0;  // threads for the CPU stages including the caller's; 0 uses the whole CPU
  uint32_t Stream = 0;      // queue of a shared device (wraps past the queue count); every detector has its own lane

  // Most boundary points kept per frame, which sets most of the device memory; 0 sizes it for the worst case. Points
  // beyond it are dropped and tags can be lost: use about twice what the busiest scene has.
  uint32_t MaxBoundaryPoints = 0;

  // Speed choices: the same tags are found; `GpuPolish` can move a corner by a few ten-thousandths of a pixel.
  bool GpuRefine = false;     // refine part of the candidates of crowded frames on the GPU (integrated GPUs, kSync)
  bool GpuPolish = false;     // polish the tags of crowded frames on the GPU (integrated GPUs, kSync, with `Polish`)
  bool CpuThreshold = false;  // threshold on the CPU together with the decimation
  Toggle PollForCompletion = Toggle::kAuto;  // poll for the GPU's completion instead of waiting on a fence
  bool PinToBigCores = true;  // pin CPU threads to the big cores where core capacities differ
};

// Per-frame times in milliseconds and counts. The GPU figure is a wall-clock time from upload to readback. kTracking
// fills only `PoseMs` and `TotalMs`; a multi-level detector does not count `Submits`.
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
  // Makes a detector on a device of its own. Throws Error: kInvalidArgument for an option out of range, kUnsupported
  // for a combination the library or the device cannot do, kDevice if Vulkan fails.
  // Options: the frame size, tag families and features; they are copied.
  explicit Detector(const DetectorOptions &Options);

  // Makes a detector on a device that other detectors may share. Throws as the constructor above.
  // Options: the frame size, tag families and features; they are copied.
  // pDevice: the shared device, which the detector keeps alive; null opens one.
  Detector(const DetectorOptions &Options, std::shared_ptr<Device> pDevice);

  // Finishes any work in flight and frees the detector. The Result references it returned become invalid.
  ~Detector();
  Detector(const Detector &) = delete;
  Detector &operator=(const Detector &) = delete;

  // Detects the tags of one frame of 8-bit greyscale. The returned reference lasts as long as the detector; its
  // contents are replaced by the next Detect(), DetectCopy() or Flush(). Throws Error: kInvalidArgument for a null
  // frame or a bad stride, otherwise the kind of the failure; in kPipelined a failure on an earlier frame is thrown by
  // a later call.
  // kPipelined reads a tightly packed frame in place: keep it unchanged until `PipelineDepth` further calls of Detect()
  // or Flush() have returned, or the detector is destroyed. The other modes are done with it on return.
  // pGrey: the first pixel of the top row, or the pointer or key of an imported frame.
  // Stride: bytes from one row to the next, at least `Width`; 0 means tightly packed (Width * Height bytes). Rows with
  // another stride are copied. Must be 0 for an imported YUYV frame.
  const Result &Detect(const uint8_t *pGrey, size_t Stride = 0);

  // The same as Detect(), but the frame may be changed or freed as soon as the call returns, in every mode.
  // pGrey: as for Detect().
  // Stride: as for Detect().
  const Result &DetectCopy(const uint8_t *pGrey, size_t Stride = 0);

  // In kPipelined, finishes the oldest frame in flight and returns its detections; with none left the result is empty
  // and not `Ready`, so call it until then to drain every frame. In the other modes returns the last result. The
  // reference is as for Detect(). Throws Error if the frame fails.
  const Result &Flush();

  // Imports a frame buffer so that later calls of Detect() with the same pointer read it in place instead of copying
  // it. The buffer must outlive the detector. Throws Error: kInvalidArgument if it is null or too small, kUnsupported
  // in a multi-level detector or if the device cannot import it.
  // This is experimental: on a device whose imported memory is not coherent the GPU may read old pixels; use Detect()
  // without importing if in doubt.
  // pMemory: the first pixel of a tightly packed greyscale frame, aligned as the device requires.
  // Bytes: size of the buffer, at least Width * Height and a multiple of the device's alignment.
  void ImportHostFrame(const uint8_t *pMemory, size_t Bytes);

  // The same for a dma-buf, which the GPU reads through its file descriptor. Also throws Error (kUnsupported) for a
  // YUYV frame in kTracking.
  // pKey: the CPU-readable mapping of the buffer, later passed to Detect(); keep it mapped while it is used.
  // DmabufFd: the dma-buf's file descriptor; the library duplicates it, so the caller still owns and closes it.
  // Bytes: size of the buffer, at least Width * Height, or 2 * Width * Height for YUYV.
  // Yuyv: the buffer holds packed YUYV without row padding, of which only the luma is read.
  void ImportDmaBufFrame(const uint8_t *pKey, int DmabufFd, size_t Bytes, bool Yuyv = false);

  // Forgets the tracks of kTracking mode (for example after a scene cut). Does nothing in the other modes.
  void Reset();

  // Returns the frame width, in pixels, this detector was made for.
  uint32_t GetWidth() const;

  // Returns the frame height, in pixels, this detector was made for.
  uint32_t GetHeight() const;

  // Returns a description of the device and, in kSync without levels and in kPipelined, of the frame and buffer sizes.
  std::string Describe() const;

  struct Impl;

 private:
  std::unique_ptr<Impl> m_pImpl;
};

}  // namespace vkat
