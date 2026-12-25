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

  // Sort workgroup size; the largest blob sorted whole in shared memory (a power of two, larger ones go in runs of this
  // length); the largest blob ranked in one pass (0 disables, setting sort_rank_all).
  uint32_t LocalSortCap = 0;
  uint32_t LocalSortSplit = 0;
  uint32_t SortRankAll = 256u;
  // Blobs of more than kSortCountMin points are sorted by counting, whole, in one workgroup each.
  bool SortCounting = false;

  // Shader family and decimation.
  bool U8 = false;
  bool AliasDecimated = false;  // the threshold and sort stages read the grey buffer as the decimated image
  bool BoxDecimate = false;
  bool BoxDot = false;
  bool ThresholdBlock = false;  // block_filter and threshold in one pass (8-bit storage)
  bool MinmaxDecimate = false;  // decimate and block_minmax in one pass (uploaded frames)
  bool WantCpuDecimate = false;
  bool WantCpuThreshold = false;
  bool AdaptiveFloor = false;
  uint32_t FloorScaleTenths = 0;

  // Labelling.
  bool UfVerify = false;  // a second uf_merge checks that the labelling converged; one merge pass joins every component
  // Each labelling chunk's last uf_compress is predicated on the convergence flag with VK_EXT_conditional_rendering;
  // otherwise the guard in uf_compress.comp applies.
  bool PredicatedCompress = false;
  bool UfInitScan = false;  // runs start from a workgroup max-scan, so no compression precedes a single merge
  // uf_count_runs counts blob sizes per run piece and points piece starts at their roots, so blob_diff finds a root in
  // two hops.
  bool CountRuns = false;
  bool Sparse = false;
  bool BitRuns = false;  // labelling and boundary points on bit masks (bit_runs.glsl), needs sparse
  uint32_t BoundaryThreads = 1;  // threads per 16 pixels in blob_diff_runs: 1 or 2
  bool InitOneSubgroup = false;  // UfInitScan's workgroup is one subgroup: no shared memory or barrier
  uint32_t MergeFlagMode = 0;
  bool MergeX4 = false;  // uf_merge_x4_u8, 4 pixels per thread
  uint32_t MergeBand = 0;  // rows per band of a two-phase merge; 0 merges in one pass

  // Boundary reduction.
  bool Subgroup = false;
  bool ExtentsAtomic64 = false;  // 64-bit atomic reduction; select_blobs then unbiases GxSum and GySum
  bool ReduceX4 = false;         // the extents reduction takes 4 points per thread

  // Resolved after the buffers exist (FinalisePlan).
  bool GreyDirectWrite = false;
  bool CpuDecimate = false;
  bool CpuThreshold = false;  // the host also thresholds, into the bit masks and the cell list
  bool LinefitDirectRead = false;  // the line-fit buffer is host-visible and cached, so it is read in place
  bool ExtentsDirectRead = false;
  bool FusedSubmits = false;  // the last three submissions are recorded as one; needs both direct reads
  bool Prerecord = false;
  uint32_t LeanTail = 0;

  // Returns one "name value" line per choice.
  std::string Describe() const;
};

// Returns the choices that depend only on the device, the configuration and the options.
// Caps: the device's capabilities.
// Config: the normalised configuration.
// Env: the settings.
PipelinePlan ResolvePlan(const vk::DeviceCaps &Caps, const DetectorConfig &Config, const Options &Env);

// What the allocation of the frame and readback buffers actually returned.
struct BufferOutcome {
  bool GreyDirectWrite = false;
  bool LinefitDirectRead = false;
  bool ExtentsDirectRead = false;
  bool DecimatedDirectWrite = false;
  bool MasksDirectWrite = false;  // the thresholded buffer, the cell list and its arguments
};

// Makes the choices that depend on the buffers: direct reads, CPU stages, fused submits, pre-recording, the lean tail.
// Plan: the plan from ResolvePlan(), completed in place.
// Caps: the device's capabilities.
// Env: the settings.
// HasTransferLane: whether frames are uploaded on a transfer queue.
// Outcome: what the buffer allocation returned.
void FinalisePlan(PipelinePlan &Plan, const vk::DeviceCaps &Caps, const Options &Env, bool HasTransferLane,
                  const BufferOutcome &Outcome);

// Returns the smallest power of two that is at least v, and 1 for 0.
// v: at most 2^31.
uint32_t NextPow2(uint32_t v);

// Returns the largest power of two that is at most v, with v raised to 1.
// v: the bound.
uint32_t PrevPow2(uint32_t v);

}  // namespace vkat
