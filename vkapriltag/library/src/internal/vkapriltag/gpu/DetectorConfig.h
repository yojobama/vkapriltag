#pragma once

#include <cstdint>
#include <optional>

#include "vkapriltag/common/WorkerPool.h"

namespace vkat {

// Detector configuration.
struct DetectorConfig {
  uint32_t Width = 0;
  uint32_t Height = 0;

  // Integer downsampling factor (1 disables): one pixel per NxN block, see BoxDecimate. width and height
  // must be divisible by it and at least 3 times it.
  uint32_t Decimation = 2;

  uint32_t MinWhiteBlackDiff = 5;

  // Raises the block contrast floor above MinWhiteBlackDiff to this many times the frame's median
  // 4x4 block range (its sensor noise), so noise blocks are not labelled; 0 keeps the fixed floor.
  // Needs 8-bit storage (the fused threshold). Blocks with a range under the raised floor are dropped,
  // so a tag whose edge contrast is that low is lost.
  // Setting override: adaptive_floor=<scale>
  float AdaptiveFloorScale = 2.0f;

  // Dispatches the labelling and boundary passes over only the 64 x 4 pixel cells that hold contrast,
  // so flat regions launch nothing. Used where a launch is costly (integrated GPUs, which also use
  // uf_count_runs) and with the fused threshold and subgroup arithmetic; elsewhere the dense passes run.
  // Same detections either way. Setting override: sparse=0|1
  bool SparseLabelling = true;
  uint32_t MinClusterPixels = 24;
  uint32_t MaxClusterPixels = 100000;
  uint32_t TagWidth = 8;  // in "bit squares"; matches quick_decode TagWidth usage
  bool ReversedBorder = false;
  bool NormalBorder = true;

  // Smallest tag side in full-resolution pixels; 0 disables. Otherwise MinClusterPixels is
  // raised to the boundary-point count of a square tag of that size.
  uint32_t MinTagPixels = 0;

  // Small-tag rescue (decimation above 1): lowers MinClusterPixels to at most 8, hands the small blobs that
  // fit no quad to TagDecoder as boxes, and refits them from the full-resolution image.
  bool SmallTagRescue = false;

  // Grey-level decision margin below which TagDecoder drops a candidate before refining it; 0 disables.
  float ProbeMargin = 0.0f;

  // Largest tag side in full-resolution pixels; 0 disables. Otherwise MaxClusterPixels is lowered
  // to twice the boundary-point count of a square tag of that size.
  uint32_t MaxTagPixels = 0;

  // Averages each decimation block instead of copying its top-left pixel (decimation above 1).
  // Setting override: box_decimate=0|1
  bool BoxDecimate = true;

  // Milliseconds between the one-thread dispatches that keep the GPU awake between frames while
  // frames are arriving; 0 disables, a negative value picks 6 on integrated GPUs and 0 elsewhere.
  // Setting override: keepalive_ms=<ms>
  int KeepaliveMs = -1;

  // Predictive pre-warm: learns the frame period from Detect() calls and submits a short burst of
  // trivial dispatches this many microseconds before the next frame is due, only while the cadence
  // is regular. 0 disables; a negative value picks 3000. Prewarm()
  // works whenever this is non-zero or KeepaliveMs is positive.
  // Setting override: prewarm_lead_us=<us>
  int PrewarmLeadUs = -1;

  // Bounding-box aspect ratio cap (max(w,h)/min(w,h)) applied in select_blobs.comp; 0 disables.
  float AspectMax = 8.0f;

  // Bounds on boundary-point count / bounding-box perimeter 2*(w+h), w and h in half decimated pixels; 0/0 disables.
  float FillMin = 0.5f;
  float FillMax = 2.5f;

  float MaxLineFitMse = 10.0f;
  double CosCriticalRad = 0.98;  // ~cos(11 degrees), matches typical apriltag default

  // Corner seeding for the per-blob quad fit. kPeaks: windowed error, peak detection and
  // combinatorial search. kDp: seeds 4 corners geometrically, falling back to kPeaks per blob
  // when the segments fail the MaxLineFitMse gate.
  // Setting override: quadfit=peaks|dp
  enum class QuadFitMethod { kPeaks, kDp };
  QuadFitMethod FitMethod = QuadFitMethod::kDp;

  // Retries a blob whose quad fit failed on the convex hull of its boundary points, for a tag whose
  // border is partly covered.
  bool HullQuad = false;

  // Caps on the raw (pre-selection) blob count.
  uint32_t MaxRawBlobs = 65536;
  // Ceiling on blobs surviving selection. 0 sizes it from the frame (scaled with
  // width*height/decimation^2, clamped to MaxRawBlobs). Too small a value makes detections
  // depend on GPU scheduling (DetectProfile::SelectedBlobDrops).
  uint32_t MaxBlobs = 0;

  // Upper bound on boundary points kept per frame. 0 sizes for the dense worst case (4 points
  // per interior decimated pixel); points beyond the cap are dropped by the compaction shaders.
  uint32_t MaxBoundaryPoints = 0;

  // Labelling iterates to convergence; the convergence flag is read back once per chunk.
  uint32_t MaxUfIterations = 64;

  // Degree of parallelism for the CPU tail (QuadDecode), counting the calling
  // thread. 0 = std::thread::hardware_concurrency(), 1 = fully serial.
  uint32_t CpuThreads = 0;

  // The BigCores option of the CPU tail worker pool (see WorkerPoolOptions).
  bool CpuBigCores = true;

  // Refines part of the candidates of crowded frames on the GPU (integrated GPUs, synchronous mode).
  bool GpuRefine = false;
  // Polishes the tags of frames with many of them on the GPU (integrated GPUs, synchronous mode, with polish).
  bool GpuPolish = false;
  // Thresholds on the CPU together with the decimation (needs bit runs and CPU decimation).
  bool CpuThreshold = false;
  // Detects completion by polling a flag or an event instead of waiting on a fence; unset picks from the device.
  std::optional<bool> PollForCompletion;

  // Returns the options of the CPU tail worker pool that this configuration asks for.
  WorkerPoolOptions PoolOptions() const {
    WorkerPoolOptions o;
    o.BigCores = CpuBigCores;
    return o;
  }
};

}  // namespace vkat
