#pragma once

#include <cstdint>
#include <string>

#include "vkapriltag/common/Options.h"
#include "vkapriltag/gpu/DetectorConfig.h"
#include "vkapriltag/vk/ComputePipeline.h"
#include "vkapriltag/vk/Context.h"

namespace vkat {

// Every variant choice of the GPU frame, resolved once from the device, the configuration and the options.
struct PipelinePlan {
  // Launch geometry from the device.
  vk::WorkgroupSize Wg1d;
  vk::WorkgroupSize Wg2d;
  uint32_t ScanWg = 128;

  // Sort workgroup size, whole-blob limit and single-pass ranking limit.
  uint32_t LocalSortCap = 0;
  uint32_t LocalSortSplit = 0;
  uint32_t SortRankAll = 256u;
  // Blobs of more than kSortCountMin points are sorted by counting, whole, in one workgroup each.
  bool SortCounting = false;

  // Shader family and decimation.
  bool U8 = false;
  bool AliasDecimated = false;
  bool BoxDecimate = false;
  bool BoxDot = false;
  bool ThresholdBlock = false;
  bool MinmaxDecimate = false;
  bool WantCpuDecimate = false;
  bool WantCpuThreshold = false;
  bool AdaptiveFloor = false;
  uint32_t FloorScaleTenths = 0;

  // Labelling.
  bool UfVerify = false;
  bool PredicatedCompress = false;
  bool UfInitScan = false;
  bool CountRuns = false;
  bool Sparse = false;
  bool BitRuns = false;  // labelling and boundary points on bit masks (BitRuns.glsl), needs sparse
  uint32_t BoundaryThreads = 1;  // threads per 16 pixels in blob_diff_runs: 1 or 2
  bool InitOneSubgroup = false;  // UfInitScan's workgroup is one subgroup: no shared memory or barrier
  uint32_t MergeFlagMode = 0;
  bool MergeX4 = false;
  uint32_t MergeBand = 0;

  // Boundary reduction.
  bool Subgroup = false;
  bool ExtentsAtomic64 = false;
  bool ReduceX4 = false;

  // Resolved after the buffers exist (FinalisePlan).
  bool GreyDirectWrite = false;
  bool CpuDecimate = false;
  bool CpuThreshold = false;  // the host also thresholds, into the bit masks and the cell list
  bool LinefitDirectRead = false;
  bool ExtentsDirectRead = false;
  bool FusedSubmits = false;
  bool Prerecord = false;
  uint32_t LeanTail = 0;

  // One "name value" line per choice, in declaration order.
  std::string Describe() const;
};

// The choices that depend only on the device, the (normalised) configuration and the options.
PipelinePlan ResolvePlan(const vk::DeviceCaps &Caps, const DetectorConfig &Config, const Options &Env);

// What the allocation of the frame and readback buffers actually returned.
struct BufferOutcome {
  bool GreyDirectWrite = false;
  bool LinefitDirectRead = false;
  bool ExtentsDirectRead = false;
  bool DecimatedDirectWrite = false;
  bool MasksDirectWrite = false;  // the thresholded buffer, the cell list and its arguments
};

// The choices that depend on the buffers: fused submits, pre-recording and the lean tail.
void FinalisePlan(PipelinePlan &Plan, const vk::DeviceCaps &Caps, const Options &Env, bool HasTransferLane,
                  const BufferOutcome &Outcome);

uint32_t NextPow2(uint32_t v);
uint32_t PrevPow2(uint32_t v);

}  // namespace vkat
