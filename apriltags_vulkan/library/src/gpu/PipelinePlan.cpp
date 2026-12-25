#include "vkapriltag/gpu/PipelinePlan.h"

#include <algorithm>
#include <sstream>

#include "vkapriltag/gpu/StageTable.h"

namespace vkat {

uint32_t NextPow2(uint32_t v) {
  if (v < 1) return 1;
  v--;
  v |= v >> 1; v |= v >> 2; v |= v >> 4; v |= v >> 8; v |= v >> 16;
  return v + 1;
}

// Largest power of two <= v (v is raised to 1).
uint32_t PrevPow2(uint32_t v) {
  v = std::max(v, 1u);
  return NextPow2(v / 2 + 1);
}

PipelinePlan ResolvePlan(const vk::DeviceCaps &Caps, const DetectorConfig &Config, const Options &Env) {
  PipelinePlan p;
  const bool Integrated = Caps.Type == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
  const uint32_t DecimatedWidth = Config.Width / Config.Decimation;

  // Launch geometry comes from the device, never from a literal.
  p.Wg1d = vk::WorkgroupSize{Caps.Wg1d, 1, 1};
  p.Wg2d = vk::WorkgroupSize{Caps.Wg2dX, Caps.Wg2dY, 1};
  p.ScanWg = Caps.ScanWg;

  // sort_points_local.comp workgroup size: the device's maximum invocation count rounded down to a
  // power of two, limited to 256 threads on integrated GPUs and 1,024 on others.
  p.LocalSortCap = PrevPow2(std::max(Caps.MaxWorkgroupInvocations, 1u));
  p.LocalSortCap = std::min(p.LocalSortCap, Integrated ? 256u : 1024u);
  if (const auto v = Env.ULong("sort_wg")) {
    const uint32_t Wanted = static_cast<uint32_t>(*v);
    if (Wanted >= 1u) {
      p.LocalSortCap = std::min(PrevPow2(Wanted), PrevPow2(std::max(Caps.MaxWorkgroupInvocations, 1u)));
    }
  }

  // Blobs of up to LocalSortSplit points sort whole in shared memory, larger ones in runs of that
  // length; at most 4096 (the 12-bit packed index) and bounded by shared memory.
  const uint32_t SharedCap = std::min(4096u, PrevPow2(std::max(Caps.MaxSharedMemoryBytes / 4u, 1u)));
  p.LocalSortSplit = std::min(1024u, SharedCap);
  if (const auto v = Env.ULong("sort_split")) {
    const uint32_t Wanted = static_cast<uint32_t>(*v);
    if (Wanted >= 1u) p.LocalSortSplit = PrevPow2(Wanted);
  }
  p.LocalSortSplit = std::min(p.LocalSortSplit, SharedCap);
  if (const auto v = Env.ULong("sort_rank_all")) {
    p.SortRankAll = static_cast<uint32_t>(*v) & ~3u;
  }
  // The shared memory of sort_points_local (two arrays of LocalSortSplit words and the ranking array) must fit.
  p.SortRankAll = std::min(p.SortRankAll, p.LocalSortSplit);
  const uint32_t SharedWords = Caps.MaxSharedMemoryBytes / 4u;
  while (p.LocalSortSplit > 1u && p.LocalSortSplit * 2u + p.SortRankAll > SharedWords) {
    p.LocalSortSplit /= 2u;
    p.SortRankAll = std::min(p.SortRankAll, p.LocalSortSplit) & ~3u;
  }

  // The counting sort's sums (1,024 + 64 words, for at most 1,024 threads) must also fit; the smaller blobs
  // must sort whole.
  p.SortCounting = Env.Bool("sort_counting", Integrated && !Env.Has("sort_split")) &&
                    p.LocalSortSplit >= kSortCountMin && p.LocalSortCap <= 1024u &&
                    p.LocalSortSplit * 2u + p.SortRankAll + 1088u <= SharedWords;

  p.UfVerify = Env.Bool("uf_verify", false);
  p.PredicatedCompress = Caps.HasConditionalRendering;

  // The 8-bit-storage shader family; the decimated and thresholded buffers switch together.
  p.U8 = Caps.Has8bitStorage;
  // At decimation 1 with one byte per pixel the decimated image is the grey buffer itself.
  p.AliasDecimated = p.U8 && Config.Decimation == 1;

  // Subgroup aggregation is used only for the extents reduction, and not on integrated GPUs.
  p.Subgroup = Caps.HasSubgroupBallot && Caps.HasSubgroupArithmetic && Caps.HasSubgroupShuffle && !Integrated;

  p.BoxDecimate = Env.Bool("box_decimate", Config.BoxDecimate) && Config.Decimation > 1;
  const bool DotOff = Env.Has("dot") && !Env.Bool("dot", true);
#ifdef VKAPRILTAG_HAVE_DOT_SHADER
  p.BoxDot = p.BoxDecimate && p.U8 && Caps.HasIntegerDotProduct &&
              (Config.Decimation == 2 || Config.Decimation == 4) && !DotOff;
#else
  (void)DotOff;
  p.BoxDot = false;
#endif

  // One thread per 4x4 block; the adaptive contrast floor is set per frame on the device and needs it.
  p.ThresholdBlock =
      p.U8 && !(Env.Has("fused_threshold") && !Env.Bool("fused_threshold", true));
  // The host decimates into a mapped decimated buffer; FinalisePlan confirms it once the buffer exists.
  p.WantCpuDecimate = (Config.Decimation == 2 || Config.Decimation == 4) && Env.Bool("cpu_decimate", true);
  p.MinmaxDecimate = p.ThresholdBlock && !p.AliasDecimated && !p.BoxDecimate && !p.WantCpuDecimate;
  const double FloorScale = Env.Float("adaptive_floor", Config.AdaptiveFloorScale);
  p.FloorScaleTenths = static_cast<uint32_t>(std::max(0.0, FloorScale * 10.0 + 0.5));
  p.AdaptiveFloor = p.ThresholdBlock && p.FloorScaleTenths > 0;

  // Needs subgroup arithmetic and at most 64 subgroups per workgroup.
  p.UfInitScan = !p.UfVerify && Caps.HasSubgroupArithmetic && Caps.SubgroupSize > 0 &&
                   p.Wg1d.x / Caps.SubgroupSize <= 64u;
  if (Env.Has("uf_init_scan")) {
    p.UfInitScan = p.UfInitScan && Env.Bool("uf_init_scan", true);
  }
  // Blob sizes counted per run piece on integrated GPUs with UfInitScan.
  p.CountRuns = p.UfInitScan && Integrated;
  if (Env.Has("count_runs")) {
    p.CountRuns = p.UfInitScan && Env.Bool("count_runs", true);
  }
  const bool WantSparse = Env.Bool("sparse", Config.SparseLabelling);
  p.Sparse = p.ThresholdBlock && p.UfInitScan && p.CountRuns && WantSparse;

  // The masks take 4 bytes per 16 pixels in the thresholded buffer.
  p.BitRuns = p.Sparse && DecimatedWidth >= 4u && Env.Bool("bit_runs", Integrated);
  p.WantCpuThreshold = p.BitRuns && p.WantCpuDecimate && Config.CpuThreshold;
  // A small frame has too few words to fill the device with one thread each.
  const uint64_t Pixels = uint64_t(DecimatedWidth) * (Config.Height / Config.Decimation);
  p.BoundaryThreads = Pixels < 150000u ? 2u : 1u;
  // 16 threads per sparse workgroup.
  p.InitOneSubgroup = p.Sparse && Caps.SubgroupSize >= 16u;

  // Convergence-flag write mode: none where no frame reads it, a read-guarded global atomic on unified memory,
  // else shared-memory aggregation.
  p.MergeFlagMode = Integrated && !p.UfVerify ? 2u : Caps.UnifiedMemory ? 1u : 0u;
  // Four pixels per thread on integrated GPUs, with 8-bit storage and a width that is a multiple of 4.
  const bool MergeX4Possible = p.U8 && DecimatedWidth % 4u == 0u;
  p.MergeX4 = MergeX4Possible && Integrated;
  if (Env.Has("merge_x4")) {
    p.MergeX4 = MergeX4Possible && Env.Bool("merge_x4", true);
  }
  // Rows merged in bands of this many (a power of two) before the band boundaries, on discrete GPUs.
  p.MergeBand = Integrated || p.Sparse ? 0u : 8u;
  if (const auto v = Env.ULong("merge_band")) {
    const uint32_t Wanted = static_cast<uint32_t>(*v);
    p.MergeBand = Wanted >= 2u ? PrevPow2(Wanted) : 0u;
  }

  // Reduction variant priority: subgroup, then 64-bit atomic, then plain 32-bit; the atomic variants take 4 points per thread.
  p.ExtentsAtomic64 = !p.Subgroup && Caps.HasInt64Atomics;
  p.ReduceX4 = !p.Subgroup;
  return p;
}

void FinalisePlan(PipelinePlan &Plan, const vk::DeviceCaps &Caps, const Options &Env, bool HasTransferLane,
                  const BufferOutcome &Outcome) {
  Plan.GreyDirectWrite = Outcome.GreyDirectWrite;
  Plan.LinefitDirectRead = Outcome.LinefitDirectRead;
  Plan.ExtentsDirectRead = Outcome.ExtentsDirectRead;

  // Not with the transfer-queue upload, which keeps the staged full frame.
  Plan.CpuDecimate = Plan.WantCpuDecimate && Outcome.DecimatedDirectWrite && !HasTransferLane;
  Plan.MinmaxDecimate = Plan.ThresholdBlock && !Plan.AliasDecimated && !Plan.BoxDecimate && !Plan.CpuDecimate;

  // With both readbacks in place, the last three submissions record as one.
  Plan.FusedSubmits = Outcome.LinefitDirectRead && Outcome.ExtentsDirectRead;
  if (Env.Has("fuse_submits")) {
    Plan.FusedSubmits = Env.Bool("fuse_submits", true) && Plan.FusedSubmits;
  }

  Plan.CpuThreshold = Plan.WantCpuThreshold && Plan.CpuDecimate && Plan.FusedSubmits && Outcome.MasksDirectWrite;

  // Replays pre-recorded command buffers on the fused path; not used with the transfer-queue upload.
  Plan.Prerecord = Plan.FusedSubmits && !HasTransferLane;
  if (Env.Has("prerecord")) {
    Plan.Prerecord = Plan.Prerecord && Env.Bool("prerecord", true);
  }

  // A leaner tail where a dispatch is costly (bit 1: fixed-grid kernels, bit 2: offsets from select).
  Plan.LeanTail = Caps.Type == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 3u : 0u;
  if (const auto v = Env.ULong("lean_tail")) Plan.LeanTail = static_cast<uint32_t>(*v);
  if (!Plan.FusedSubmits) Plan.LeanTail &= ~2u;
  // The fixed-grid kernels need the 4-point reduction and the fused path, not the subgroup reduction.
  if (!(Plan.FusedSubmits && Plan.ReduceX4 && !Plan.Subgroup)) Plan.LeanTail &= ~1u;
}

std::string PipelinePlan::Describe() const {
  std::ostringstream os;
  auto Line = [&os](const char *pName, const auto &Value) { os << pName << ' ' << Value << '\n'; };
  Line("wg1d", Wg1d.x);
  Line("wg2d", std::to_string(Wg2d.x) + "x" + std::to_string(Wg2d.y));
  Line("scan_wg", ScanWg);
  Line("local_sort_cap", LocalSortCap);
  Line("local_sort_split", LocalSortSplit);
  Line("sort_rank_all", SortRankAll);
  Line("sort_counting", SortCounting);
  Line("u8", U8);
  Line("alias_decimated", AliasDecimated);
  Line("box_decimate", BoxDecimate);
  Line("box_dot", BoxDot);
  Line("threshold_block", ThresholdBlock);
  Line("minmax_decimate", MinmaxDecimate);
  Line("cpu_decimate", CpuDecimate);
  Line("cpu_threshold", CpuThreshold);
  Line("adaptive_floor", AdaptiveFloor);
  Line("floor_scale_tenths", FloorScaleTenths);
  Line("uf_verify", UfVerify);
  Line("predicated_compress", PredicatedCompress);
  Line("uf_init_scan", UfInitScan);
  Line("count_runs", CountRuns);
  Line("sparse", Sparse);
  Line("bit_runs", BitRuns);
  Line("boundary_threads", BoundaryThreads);
  Line("init_one_subgroup", InitOneSubgroup);
  Line("merge_flag_mode", MergeFlagMode);
  Line("merge_x4", MergeX4);
  Line("merge_band", MergeBand);
  Line("subgroup", Subgroup);
  Line("extents_atomic64", ExtentsAtomic64);
  Line("reduce_x4", ReduceX4);
  Line("grey_direct_write", GreyDirectWrite);
  Line("linefit_direct_read", LinefitDirectRead);
  Line("extents_direct_read", ExtentsDirectRead);
  Line("fused_submits", FusedSubmits);
  Line("prerecord", Prerecord);
  Line("lean_tail", LeanTail);
  return os.str();
}

}  // namespace vkat
