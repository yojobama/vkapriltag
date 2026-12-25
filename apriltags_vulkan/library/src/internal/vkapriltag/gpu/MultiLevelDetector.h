#pragma once

#include <memory>
#include <vector>

#include "vkapriltag/gpu/GpuDetector.h"
#include "vkapriltag/gpu/QuadDecode.h"

namespace vkat {

// One level of a multi-level detection: its decimation, whether it averages blocks, and the band of
// tag sides (full-resolution pixels; 0 leaves an end open) it proposes quads for.
struct LevelSpec {
  uint32_t Decimation = 1;
  bool Box = false;
  uint32_t MinTagPixels = 0;
  uint32_t MaxTagPixels = 0;
};

// Runs a GpuDetector and QuadDecode per level, coarsest to finest, and merges their quads: a tag
// found at a coarse level is not proposed again by a finer one, which only looks for smaller tags.
class MultiLevelDetector {
 public:
  MultiLevelDetector(vk::Context &Ctx, const DetectorConfig &Base, std::vector<LevelSpec> Levels,
                     vk::Lane *pLane = nullptr);

  // Quads from every level, in full-resolution pixel coordinates, without duplicates.
  std::vector<DetectedQuad> Detect(const uint8_t *pGrey);

  // Time inside the GPU stages of the last Detect(), summed over the levels.
  double GetLastGpuMs() const { return m_LastGpuMs; }

 private:
  struct Level {
    LevelSpec Spec;
    std::unique_ptr<GpuDetector> pDetector;
    std::unique_ptr<QuadDecode> pQuadDecode;
  };
  std::shared_ptr<WorkerPool> m_pPool;  // the levels run one after another
  std::vector<Level> m_Levels;
  double m_LastGpuMs = 0.0;
};

}  // namespace vkat
