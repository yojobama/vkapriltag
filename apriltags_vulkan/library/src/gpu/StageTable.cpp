#include "vkapriltag/gpu/StageTable.h"

#include <array>

namespace vkat {

namespace {

using Ctx = StageContext;

// Returns true: the stage is always built.
bool Always(const Ctx &) { return true; }

// Returns whether large blobs are sorted in runs, which is without the counting sort.
// c: the plan and configuration.
bool SortsInRuns(const Ctx &c) { return !c.Plan.SortCounting; }

// Returns the 8-bit-storage variant's name when the plan has it, else the base name.
// c: the plan and configuration.
// pBase: the shader's name.
// pU8: the name of its 8-bit-storage variant.
std::string Pick(const Ctx &c, const char *pBase, const char *pU8) { return c.Plan.U8 ? pU8 : pBase; }

// Returns the plan's 1-D workgroup size.
// c: the plan and configuration.
vk::WorkgroupSize Wg1d(const Ctx &c) { return c.Plan.Wg1d; }

// Returns the plan's 2-D workgroup size.
// c: the plan and configuration.
vk::WorkgroupSize Wg2d(const Ctx &c) { return c.Plan.Wg2d; }

// Returns a workgroup of one thread.
vk::WorkgroupSize Single(const Ctx &) { return vk::WorkgroupSize{1, 1, 1}; }

// Returns no specialisation constants.
std::vector<uint32_t> NoSpec(const Ctx &) { return {}; }

// Returns the shader of one of the sort pipelines.
// c: the plan and configuration.
// Mode: 0 whole blobs, 1 runs of large blobs, 2 merge.
std::string SortShader(const Ctx &c, uint32_t Mode) {
  return Mode == 0 ? Pick(c, "sort_points_local", "sort_points_local_u8") : Pick(c, "sort_points_large", "sort_points_large_u8");
}

// Returns the specialisation constants of one of the three sort pipelines.
// c: the plan and configuration.
// Mode: as for SortShader.
std::vector<uint32_t> SortSpec(const Ctx &c, uint32_t Mode) {
  return {c.Plan.LocalSortSplit, kSortChunk, Mode, kLargeSortCap,
          Mode == 0u ? c.Plan.SortRankAll : 0u, (c.Plan.LeanTail & 2u) != 0 ? 0u : 1u,
          c.Plan.SortCounting ? kSortCountMin : UINT32_MAX};
}

const std::vector<Buf> kSortBindings = {Buf::kSelectedExtents,   Buf::kBlobPointOffsets,     Buf::kIndexPoints,
                                        Buf::kDecimatedView,     Buf::kLineFitPoints,        Buf::kOversizedSortCounter,
                                        Buf::kSelectedCounter,   Buf::kLargeSort,            Buf::kSortScratch,
                                        Buf::kSortBins};

// Returns the stage table, in the order of Stage.
const std::array<StageDesc, kNumStages> &Table() {
  static const std::array<StageDesc, kNumStages> s_Table = {{
      {Stage::kDecimate, "decimate", Always,
       [](const Ctx &c) -> std::string {
         return c.Plan.BoxDot ? "decimate_box_dot_u8"
                : c.Plan.BoxDecimate ? Pick(c, "decimate_box", "decimate_box_u8")
                                      : Pick(c, "decimate", "decimate_u8");
       },
       {Buf::kGrey, Buf::kDecimated}, 8, Wg2d, [](const Ctx &c) { return std::vector<uint32_t>{c.Config.Decimation}; }},
      {Stage::kBlockMinmax, "block_minmax", Always, [](const Ctx &c) { return Pick(c, "block_minmax", "block_minmax_u8"); },
       {Buf::kDecimatedView, Buf::kMinMaxUnfiltered}, 16, Wg2d, NoSpec},
      {Stage::kBlockFilter, "block_filter", Always, [](const Ctx &) -> std::string { return "block_filter"; },
       {Buf::kMinMaxUnfiltered, Buf::kMinMaxFiltered}, 8, Wg2d, NoSpec},
      {Stage::kThreshold, "threshold", Always, [](const Ctx &c) { return Pick(c, "threshold", "threshold_u8"); },
       {Buf::kDecimatedView, Buf::kMinMaxFiltered, Buf::kThresholded}, 16, Wg2d,
       [](const Ctx &) { return std::vector<uint32_t>{kThresholdRun}; }},
      {Stage::kBlockMinmaxDecimate, "block_minmax_decimate", [](const Ctx &c) { return c.Plan.MinmaxDecimate; },
       [](const Ctx &) -> std::string { return "block_minmax_decimate_u8"; },
       {Buf::kGrey, Buf::kDecimated, Buf::kMinMaxUnfiltered}, 16, Wg2d,
       [](const Ctx &c) { return std::vector<uint32_t>{c.Config.Decimation}; }},
      {Stage::kThresholdBlock, "threshold_block", [](const Ctx &c) { return c.Plan.ThresholdBlock; },
       [](const Ctx &) -> std::string { return "threshold_block_u8"; },
       {Buf::kDecimatedView, Buf::kMinMaxUnfiltered, Buf::kThresholded, Buf::kContrastFloor, Buf::kActiveCells, Buf::kCellList,
        Buf::kCellArgs},
       20, Wg2d,
       [](const Ctx &c) { return std::vector<uint32_t>{c.Plan.AdaptiveFloor ? 1u : 0u, c.Plan.Sparse ? 1u : 0u, c.Plan.BitRuns ? 1u : 0u}; }},
      {Stage::kNoiseFloor, "noise_floor", [](const Ctx &c) { return c.Plan.ThresholdBlock && c.Plan.AdaptiveFloor; },
       [](const Ctx &) -> std::string { return "noise_floor"; }, {Buf::kMinMaxUnfiltered, Buf::kContrastFloor}, 12, Wg1d,
       NoSpec},
      {Stage::kUfInit, "uf_init", Always, [](const Ctx &c) { return Pick(c, "uf_init", "uf_init_u8"); },
       {Buf::kParent, Buf::kThresholded}, 8, Wg2d, [](const Ctx &) { return std::vector<uint32_t>{kUfInitRun}; }},
      {Stage::kUfInitScan, "uf_init_scan", [](const Ctx &c) { return c.Plan.UfInitScan; },
       [](const Ctx &c) { return c.Plan.BitRuns ? std::string("uf_runs_init") : Pick(c, "uf_init_scan", "uf_init_scan_u8"); },
       {Buf::kParent, Buf::kThresholded, Buf::kBlobSize, Buf::kCellList}, 12,
       [](const Ctx &c) { return vk::WorkgroupSize{c.Plan.Sparse ? 16u : c.Plan.Wg1d.x, 1, 1}; },
       [](const Ctx &c) {
         if (c.Plan.BitRuns) return std::vector<uint32_t>{};
         return std::vector<uint32_t>{c.Plan.CountRuns ? 1u : 0u, c.Plan.Sparse ? 1u : 0u, c.Plan.InitOneSubgroup ? 1u : 0u};
       }},
      {Stage::kUfCountRuns, "uf_count_runs", [](const Ctx &c) { return c.Plan.CountRuns; },
       [](const Ctx &c) { return c.Plan.BitRuns ? std::string("uf_runs_count") : Pick(c, "uf_count_runs", "uf_count_runs_u8"); },
       {Buf::kParent, Buf::kThresholded, Buf::kBlobSize, Buf::kCellList}, 16,
       [](const Ctx &c) { return vk::WorkgroupSize{c.Plan.BitRuns ? 32u : c.Plan.Sparse ? 16u : c.Plan.Wg1d.x, 1, 1}; },
       [](const Ctx &c) { return c.Plan.BitRuns ? std::vector<uint32_t>{} : std::vector<uint32_t>{c.Plan.Sparse ? 1u : 0u}; }},
      {Stage::kUfMerge, "uf_merge", Always,
       [](const Ctx &c) {
         return c.Plan.BitRuns   ? std::string("uf_runs_merge")
                : c.Plan.MergeX4 ? std::string("uf_merge_x4_u8")
                                  : Pick(c, "uf_merge", "uf_merge_u8");
       },
       {Buf::kParent, Buf::kThresholded, Buf::kUfChanged, Buf::kCellList}, 16,
       [](const Ctx &c) {
         return vk::WorkgroupSize{c.Plan.Sparse ? (c.Plan.MergeX4 || c.Plan.BitRuns ? 16u : 64u) : c.Plan.Wg1d.x, 1, 1};
       },
       [](const Ctx &c) {
         if (c.Plan.BitRuns) return std::vector<uint32_t>{};
         return std::vector<uint32_t>{c.Plan.MergeFlagMode, c.Plan.Sparse ? 1u : 0u};
       }},
      {Stage::kUfCompress, "uf_compress", Always, [](const Ctx &) -> std::string { return "uf_compress"; },
       {Buf::kParent, Buf::kUfChanged}, 12, Wg1d, NoSpec},
      {Stage::kUfCompressCount, "uf_compress_count", Always,
       [](const Ctx &c) { return Pick(c, "uf_compress_count", "uf_compress_count_u8"); },
       {Buf::kParent, Buf::kUfChanged, Buf::kThresholded, Buf::kBlobSize}, 16, Wg1d, NoSpec},
      {Stage::kUfFinal, "uf_final", Always, [](const Ctx &c) { return Pick(c, "uf_final", "uf_final_u8"); },
       {Buf::kParent, Buf::kBlobSize, Buf::kThresholded}, 12, Wg1d, NoSpec},
      {Stage::kBlobDiff, "blob_diff", Always,
       [](const Ctx &c) { return c.Plan.BitRuns ? std::string("blob_diff_runs") : Pick(c, "blob_diff", "blob_diff_u8"); },
       {Buf::kParent, Buf::kQbpCompacted, Buf::kQbpCounter, Buf::kQbpKeys, Buf::kUfChanged, Buf::kBlobSize,
        Buf::kThresholded, Buf::kCellList},
       20,
       [](const Ctx &c) {
         if (c.Plan.BitRuns) return vk::WorkgroupSize{16u * c.Plan.BoundaryThreads, 1, 1};
         return c.Plan.Sparse ? vk::WorkgroupSize{16, 4, 1} : c.Plan.Wg2d;
       },
       [](const Ctx &c) {
         if (c.Plan.BitRuns) return std::vector<uint32_t>{};
         return std::vector<uint32_t>{c.Plan.CountRuns ? 1u : 0u, c.Plan.Sparse ? 1u : 0u};
       }},
      {Stage::kBuildQbpArgs, "build_indirect_args", Always, [](const Ctx &) -> std::string { return "build_indirect_args"; },
       {Buf::kQbpCounter, Buf::kIndirectArgs}, 20, Single, NoSpec},
      {Stage::kHashGroup, "hash_group", Always, [](const Ctx &) -> std::string { return "hash_group"; },
       {Buf::kQbpKeys, Buf::kHashOwner, Buf::kPointSlot, Buf::kSlotDense, Buf::kRawBlobCounter, Buf::kHashDropCounter,
        Buf::kQbpCounter, Buf::kExtents},
       20, Wg1d, NoSpec},
      {Stage::kBuildBlobArgs, "build_indirect_args", Always, [](const Ctx &) -> std::string { return "build_indirect_args"; },
       {Buf::kRawBlobCounter, Buf::kBlobArgs}, 20, Single, NoSpec},
      {Stage::kReduceExtents, "reduce_extents_hash", Always,
       [](const Ctx &c) -> std::string {
         return c.Plan.Subgroup           ? "reduce_extents_hash_subgroup"
                : c.Plan.ExtentsAtomic64 ? "reduce_extents_hash_atomic64_x4"
                                          : "reduce_extents_hash_x4";
       },
       {Buf::kQbpCompacted, Buf::kPointSlot, Buf::kSlotDense, Buf::kExtents, Buf::kExtents, Buf::kQbpCounter}, 12, Wg1d, NoSpec},
      {Stage::kSelectBlobs, "select_blobs", Always, [](const Ctx &) -> std::string { return "select_blobs"; },
       {Buf::kExtents, Buf::kSelectedExtents, Buf::kSelectedCounter, Buf::kRemap, Buf::kRawBlobCounter,
        Buf::kBlobPointOffsets, Buf::kPointsTotal, Buf::kBlobArgs, Buf::kLargeSort},
       44, Wg1d,
       [](const Ctx &c) {
         return std::vector<uint32_t>{(c.Plan.LeanTail & 2u) != 0 ? 1u : 0u, c.Plan.LocalSortSplit,
                                      c.Plan.SortCounting ? 0u : kLargeSortCap, c.Plan.LocalSortCap,
                                      c.Config.SmallTagRescue ? 0u : 1u};
       }},
      {Stage::kScanBlobCounts, "scan_blob_counts", Always, [](const Ctx &) -> std::string { return "scan_blob_counts"; },
       {Buf::kSelectedExtents, Buf::kSelectedCounter, Buf::kBlobPointOffsets, Buf::kBlobArgs}, 8,
       [](const Ctx &c) { return vk::WorkgroupSize{c.Plan.ScanWg, 1, 1}; }, NoSpec},
      {Stage::kScatterIndexPoints, "scatter_index_points", Always, [](const Ctx &) -> std::string { return "scatter_index_points"; },
       {Buf::kQbpCompacted, Buf::kPointSlot, Buf::kSlotDense, Buf::kRemap, Buf::kSelectedExtents, Buf::kBlobPointOffsets,
        Buf::kBlobCursor, Buf::kIndexPoints, Buf::kQbpCounter},
       16, Wg1d, NoSpec},
      {Stage::kSortLocal, "sort_points_local", Always, [](const Ctx &c) { return SortShader(c, 0); }, kSortBindings, 20,
       [](const Ctx &c) { return vk::WorkgroupSize{c.Plan.LocalSortCap, 1, 1}; },
       [](const Ctx &c) { return SortSpec(c, 0); }},
      {Stage::kSortLargeRuns, "sort_points_large_runs", SortsInRuns, [](const Ctx &c) { return SortShader(c, 1); }, kSortBindings, 20,
       [](const Ctx &c) { return vk::WorkgroupSize{c.Plan.LocalSortCap, 1, 1}; },
       [](const Ctx &c) { return SortSpec(c, 1); }},
      {Stage::kSortLargeMerge, "sort_points_large_merge", SortsInRuns, [](const Ctx &c) { return SortShader(c, 2); }, kSortBindings, 20,
       [](const Ctx &c) { return vk::WorkgroupSize{c.Plan.LocalSortCap, 1, 1}; },
       [](const Ctx &c) { return SortSpec(c, 2); }},
  }};
  return s_Table;
}

}  // namespace

const StageDesc &StageInfo(Stage StageId) {
  const StageDesc &d = Table()[static_cast<size_t>(StageId)];
  return d;
}

}  // namespace vkat
