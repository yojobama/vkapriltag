#pragma once

#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "vkapriltag/common/WorkerPool.h"
#include "vkapriltag/gpu/GpuDetector.h"
#include "vkapriltag/gpu/QuadFitF32.h"
#include "vkapriltag/gpu/Types.h"

namespace vkat {

// Reusable per-blob-fit scratch. One instance per
// WorkerPool slot, indexed by the slot ParallelFor passes to each task.
struct QuadFitScratch {
  std::vector<int32_t> px, py, pw;
  std::vector<std::pair<int32_t, int32_t>> HullPoints;
  std::vector<std::pair<int32_t, int32_t>> Hull;
  std::vector<uint32_t> HullKeys;
  quadf32::Scratch f32;
  quadf32::HullGeom Geom;
  // The blob (first point index and length) whose points px, py, pw hold; SIZE_MAX when none.
  size_t UnpackedBegin = 0, UnpackedN = SIZE_MAX;
};

// Returns a worker pool sized and pinned as QuadDecode(Config) would build its own.
// Config: CpuThreads and CpuBigCores.
std::shared_ptr<WorkerPool> MakeWorkerPool(const DetectorConfig &Config);

// CPU tail of the detector pipeline: cumulative sums, peak finding and the
// per-blob quad fit over the GPU's raw line-fit points. Blobs are fitted in
// parallel on a worker pool; results are returned in blob order, any small-tag rescue boxes after them.
class QuadDecode {
 public:
  // Builds the decoder; the quadfit setting overrides Config.FitMethod.
  // Config: the detector's configuration.
  // pPool: a pool (see MakeWorkerPool) shared with other stages that run one after another with this one; null builds
  // its own.
  explicit QuadDecode(const DetectorConfig &Config, std::shared_ptr<WorkerPool> pPool = nullptr);

  // Fits quads to the line-fit points and returns their corners in full-resolution pixel coordinates, in blob order
  // with any small-tag rescue boxes last.
  // LineFitPoints: the GPU's points, grouped by blob with ascending blob index.
  std::vector<DetectedQuad> Decode(std::span<const RawLineFitPoint> LineFitPoints) const;

  // Returns the pool's thread count.
  unsigned GetThreads() const { return m_pPool->GetThreads(); }

  // DP corner-seeding outcomes from the last Decode() (both 0 unless FitMethod == kDp).
  struct DpStats {
    uint32_t Attempts = 0;
    uint32_t Fallbacks = 0;
  };

  // Returns the DP corner-seeding outcomes of the last Decode(), both 0 unless FitMethod == kDp.
  DpStats GetLastDpStats() const { return m_LastDpStats; }

 private:
  DetectorConfig m_Config;
  std::shared_ptr<WorkerPool> m_pPool;
  // One entry per pool slot.
  mutable std::vector<QuadFitScratch> m_Scratch;
  mutable DpStats m_LastDpStats;
};

}  // namespace vkat
