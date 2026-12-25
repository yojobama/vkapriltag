#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "vkapriltag/gpu/DetectorConfig.h"
#include "vkapriltag/gpu/PipelinePlan.h"
#include "vkapriltag/vk/ComputePipeline.h"

namespace vkat {

// Every compute pipeline of the frame, one entry per shader instance.
enum class Stage : uint8_t {
  kDecimate,
  kBlockMinmax,
  kBlockFilter,
  kThreshold,
  kBlockMinmaxDecimate,
  kThresholdBlock,
  kNoiseFloor,
  kUfInit,
  kUfInitScan,
  kUfCountRuns,
  kUfMerge,
  kUfCompress,
  kUfCompressCount,
  kUfFinal,
  kBlobDiff,
  kBuildQbpArgs,
  kHashGroup,
  kBuildBlobArgs,
  kReduceExtents,
  kSelectBlobs,
  kScanBlobCounts,
  kScatterIndexPoints,
  kSortLocal,
  kSortLargeRuns,
  kSortLargeMerge,
  kCount,
};
constexpr size_t kNumStages = static_cast<size_t>(Stage::kCount);

// The buffers a stage binds, by role; the detector maps a role to its buffer.
enum class Buf : uint8_t {
  kGrey,
  kDecimated,
  kDecimatedView,
  kMinMaxUnfiltered,
  kMinMaxFiltered,
  kContrastFloor,
  kActiveCells,
  kCellList,
  kCellArgs,
  kThresholded,
  kParent,
  kBlobSize,
  kUfChanged,
  kQbpCompacted,
  kQbpCounter,
  kQbpKeys,
  kExtents,
  kSelectedExtents,
  kSelectedCounter,
  kRemap,
  kPointsTotal,
  kIndexPoints,
  kBlobPointOffsets,
  kLineFitPoints,
  kHashOwner,
  kPointSlot,
  kSlotDense,
  kBlobCursor,
  kRawBlobCounter,
  kHashDropCounter,
  kOversizedSortCounter,
  kLargeSort,
  kSortScratch,
  kSortBins,
  kIndirectArgs,
  kBlobArgs,
  kCount,
};

// Pixels of a row covered per thread by the threshold and uf_init shaders, and the sort's constants.
constexpr uint32_t kThresholdRun = 4;
constexpr uint32_t kUfInitRun = 4;
constexpr uint32_t kSortChunk = 16;
// Largest blob the sort orders (larger ones pass through unsorted); it also bounds the cost of sort mode 2. A tag
// border at the largest frame (8191 decimated pixels a side) is about 50,000 points.
constexpr uint32_t kLargeSortCap = 65536;
// The counting sort takes the blobs of more than this many points; a power of two.
constexpr uint32_t kSortCountMin = 256;

struct StageContext {
  const PipelinePlan &Plan;
  const DetectorConfig &Config;
};

// What a pipeline is built from: which shader the plan selects, its buffers, push-constant size, workgroup
// size and specialisation constants.
struct StageDesc {
  Stage Id;
  const char *pLabel;
  bool (*Enabled)(const StageContext &);
  std::string (*ShaderFor)(const StageContext &);
  std::vector<Buf> Bindings;
  uint32_t PushBytes;
  vk::WorkgroupSize (*Workgroup)(const StageContext &);
  std::vector<uint32_t> (*Spec)(const StageContext &);
};

// Returns the description of a stage's pipeline.
// StageId: the stage, not kCount.
const StageDesc &StageInfo(Stage StageId);

}  // namespace vkat
