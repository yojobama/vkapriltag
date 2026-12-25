#pragma once

#include <vulkan/vulkan.h>

#include <array>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <span>
#include <vector>

#include "vkapriltag/common/Options.h"
#include "vkapriltag/common/WorkerPool.h"
#include "vkapriltag/gpu/CpuThreshold.h"
#include "vkapriltag/gpu/DetectorConfig.h"
#include "vkapriltag/gpu/KeepAlive.h"
#include "vkapriltag/gpu/PipelinePlan.h"
#include "vkapriltag/gpu/StageTable.h"
#include "vkapriltag/gpu/Types.h"
#include "vkapriltag/vk/CompletionFlag.h"
#include "vkapriltag/vk/Buffer.h"
#include "vkapriltag/vk/ComputePipeline.h"
#include "vkapriltag/vk/Context.h"
#include "vkapriltag/vk/QueryPool.h"

namespace vkat {

class GpuRefiner;


// A detected quad's corners in full-resolution pixel coordinates.
struct DetectedQuad {
  double p[4][2];
  // Only the bounding box of a small blob that did not fit a quad; TagDecoder refits it at full resolution.
  bool Coarse = false;
  // Mean edge gradient of the blob; set only with small_tag_rescue.
  float Gradient = 0.0f;
};

// Vulkan compute pipeline for decimation, thresholding, connected-component labelling,
// boundary extraction, blob selection and line-fit moments. Peak finding and quad fitting
// run on the CPU (see QuadDecode.h). Stages after boundary compaction are sized from
// device-side counts read back at two points in the frame.
class GpuDetector {
 public:
  // Number of named GPU timestamp spans; sizes GpuStageMs, GpuGapMs (one fewer),
  // kGpuStageNames and kGpuGapCrossesSubmit.
  static constexpr size_t kNumGpuStages = 12;
  static constexpr size_t kNumGpuGaps = kNumGpuStages - 1;

  struct DetectProfile {
    // Wall-clock, host side.
    // Which inter-span gaps crossed a queue submission this frame.
    std::array<bool, kNumGpuGaps> GapCrossesSubmit = kGpuGapCrossesSubmit;
    double UploadMs = 0.0;
    double ThresholdLabelMs = 0.0;  // submits up to and including labelling
    double BoundaryMs = 0.0;        // blob_diff + compaction
    double SortGroupMs = 0.0;       // qbp sort, grouping, blob selection
    double LinefitMs = 0.0;         // ipoint sort + line fit moments
    double ReadbackMs = 0.0;        // payload readback + host copies
    double GpuMs = 0.0;             // sum of the GPU-work phases above
    double TotalMs = 0.0;

    uint64_t UploadBytes = 0;
    uint64_t ReadbackBytes = 0;

    uint32_t SelectedBlobs = 0;
    uint32_t Points = 0;

    // Work dispatched this frame.
    uint32_t BoundaryPoints = 0;  // compacted QBPoints this frame
    uint32_t RawBlobs = 0;        // distinct (rep0, rep1) pairs this frame
    // Boundary points hash_group.comp could not place within max_probes; dropped from grouping.
    uint32_t HashProbeDrops = 0;
    // Blobs that passed select_blobs.comp but found no slot because more than max_blobs qualified.
    // Which are dropped depends on GPU scheduling, so detections are then not reproducible.
    uint32_t SelectedBlobDrops = 0;
    // Selected blobs of more than 65,536 points (kLargeSortCap); they stay unsorted, so their quads
    // are meaningless. No tag border at a supported frame size is that large.
    uint32_t OversizedSortBlobs = 0;
    uint32_t UfIterations = 0;  // labelling passes until convergence
    uint32_t Submits = 0;       // queue submissions this frame
    bool UfConverged = true;    // false if max_uf_iterations was hit

    // Per-span GPU timing from vkCmdWriteTimestamp pairs; populated only when timestamps are
    // supported and enabled. GpuStageMs[i] is 0 for a span skipped this frame.
    bool HasGpuStageBreakdown = false;
    std::array<double, kNumGpuStages> GpuStageMs = {};

    // GPU-clock gap between the end of span i and the start of span i+1. Gaps that cross a
    // submit boundary include submit/fence overhead.
    std::array<double, kNumGpuGaps> GpuGapMs = {};

    // Host-side cost of driving the GPU; CpuSubmitWaitMs includes the GPU execution it waits on.
    double CpuBeginMs = 0.0;        // BeginCommands: ring fence wait + resets
    double CpuSubmitWaitMs = 0.0;   // EndCommandBuffer + QueueSubmit + WaitForFences
    double CpuCounterReadMs = 0.0;  // ReadCounterSlot invalidate + read

    // Fused path only: host time spent recording, and whether the frame only replayed buffers.
    double RecordMs = 0.0;
    bool Replayed = false;
  };

  // Names for DetectProfile::GpuStageMs, in index order (one timestamp pair per span).
  static constexpr std::array<const char *, kNumGpuStages> kGpuStageNames = {
      "clear",          // per-frame buffer fills + grey upload copy
      "threshold",      // decimate + block_minmax + block_filter + threshold
      "labelling",      // uf_init + uf_compress + the uf_merge/uf_compress loop
      "uf_final",       // uf_final.comp - per-blob pixel-count histogram
      "boundary",       // blob_diff (blob-size test, append + compaction)
      "hash_group",     // hash_group.comp (also assigns dense raw blob ids)
      "extents",        // reduce_extents_hash*.comp
      "select",         // select_blobs.comp
      "blob_scan",      // scan_blob_counts.comp
      "scatter",        // scatter_index_points.comp
      "sort",           // sort_points_local.comp (fused with line-fit moments)
      "readback_copy",  // device->staging copies of the extents and line-fit payloads
  };

  // Whether the gap after kGpuStageNames[g] crosses a queue submit in the four-submit layout.
  // DetectProfile::GapCrossesSubmit holds the layout that actually ran.
  static constexpr std::array<bool, kNumGpuGaps> kGpuGapCrossesSubmit = {
      false,  // clear -> threshold (submit 1)
      false,  // threshold -> labelling (submit 1)
      true,   // labelling -> uf_final (submit 1 -> 2)
      false,  // uf_final -> boundary (submit 2)
      true,   // boundary -> hash_group (submit 2 -> 3)
      false,  // hash_group -> extents (submit 3)
      false,  // extents -> select (submit 3)
      false,  // select -> blob_scan (submit 3)
      false,  // blob_scan -> scatter (submit 3)
      true,   // scatter -> sort (submit 3 -> 4)
      false,  // sort -> readback_copy (submit 4)
  };

  GpuDetector(vk::Context &Ctx, const DetectorConfig &Config);
  // As above, submitting through `lane`, which must outlive the detector.
  GpuDetector(vk::Context &Ctx, vk::Lane &QueueLane, const DetectorConfig &Config);
  // As above, and when the frame is staged (discrete GPUs) the upload copy runs on `pTransferLane`
  // (a transfer-only queue) and the first compute submission waits for it.
  GpuDetector(vk::Context &Ctx, vk::Lane &QueueLane, vk::Lane *pTransferLane,
              const DetectorConfig &Config);
  ~GpuDetector();

  // Runs the GPU pipeline on one greyscale frame; results land in LastSelectedExtents and
  // LastLineFitPoints.
  void Detect(const uint8_t *pGreyFrame);

  // Submits a short burst of trivial dispatches now, so the GPU is awake for a frame about to
  // arrive. Safe to call from any thread; does nothing unless the pre-warm helper exists (see
  // prewarm_lead_us and keepalive_ms).
  void Prewarm();
  // For callers that skip Detect() on some frames (see TrackingDetector): NoteFrame() records the
  // arrival of a frame that does not use the GPU, ExpectGpuFrame() arms the predictive burst for the
  // next frame, and SetAutoPrewarm(false) stops Detect() arming it.
  void NoteFrame();
  void ExpectGpuFrame();
  // Threads that share the host's decimation of a large frame; without a pool Detect()'s caller does it alone.
  // The pool must be free whenever Detect() runs. Call it before the first frame.
  vk::Lane &GetLane() const { return m_Lane; }
  void SetDecimationPool(std::shared_ptr<WorkerPool> pPool) { m_pDecimationPool = std::move(pPool); }
  // Hands each frame to `pRefiner` while the GPU works on it (see TagDecoder::SetGpuRefiner).
  void SetRefiner(std::shared_ptr<GpuRefiner> pRefiner) { m_pRefiner = std::move(pRefiner); }
  void SetAutoPrewarm(bool Enabled) { m_AutoPrewarm.store(Enabled, std::memory_order_relaxed); }

  // Registers an external frame buffer so Detect(key) reads it in place, without the upload copy.
  // The buffer holds the packed 8-bit frame, `Bytes` >= width * height, and must outlive the
  // detector. Host pointer: `pMemory` and `Bytes` aligned to caps().min_host_pointer_alignment (the
  // pointer is also the key). dma-buf: `pKey` is any unique pointer the caller later passes to
  // Detect; the descriptor is duplicated.
  void ImportHostFrame(const uint8_t *pMemory, size_t Bytes);
  // With `Yuyv`, the buffer is a packed YUYV frame (2 bytes per pixel, no row padding) and only its
  // luma is read.
  void ImportDmaBufFrame(const uint8_t *pKey, int DmabufFd, size_t Bytes, bool Yuyv = false);

  const DetectorConfig &GetConfig() const { return m_Config; }
  const DetectProfile &GetLastProfile() const { return m_LastProfile; }

  // Total device memory allocated for the pipeline's buffers, and a one-line sizing summary.
  uint64_t GetDeviceBytes() const { return m_DeviceBytes; }
  std::string DescribeSizing() const;

 private:
  void CreateBuffers();
  void CreatePipelines();


  // Copies a device counter into the shared counter staging buffer and reads
  // it back after the submission retires.
  void RecordCounterCopy(VkCommandBuffer Cmd, const vk::Buffer &Counter, uint32_t Slot);
  // Non-const: adds its cost to m_LastProfile.
  // Marks every slot as not written; called before each submission.
  void ArmCounterSlots();
  // A slot the last submission wrote; throws DeviceError if it did not.
  uint32_t ReadCounterSlot(uint32_t Slot);

  // Wrappers for m_Lane.BeginCommands()/SubmitAndWait() that add host-side cost to m_LastProfile.
  VkCommandBuffer BeginTimedCommands();
  void SubmitTimedAndWait(VkCommandBuffer Cmd);
  // Detect() without its cleanup; after a throw, DropPendingWait() consumes a signalled upload
  // semaphore so the next frame's copy can signal it again.
  void DetectFrame(const uint8_t *pGreyFrame);
  void UploadThresholded(const uint8_t *pGreyFrame);
  void UploadDecimated(const uint8_t *pGreyFrame);
  std::shared_ptr<GpuRefiner> m_pRefiner;
  const uint8_t *m_pRefinerFrame = nullptr;  // the frame to hand over at the next submission
  std::shared_ptr<WorkerPool> m_pDecimationPool;
  std::unique_ptr<CpuThreshold> m_pCpuThreshold;  // with m_Plan.cpu_threshold
  void DropPendingWait() noexcept;

  // Grows the readback staging buffer if needed (never shrinks, so steady
  // state performs no allocation).
  void EnsureReadbackCapacity(VkDeviceSize Bytes);

  vk::Context &m_Context;
  vk::Lane &m_Lane;
  vk::Lane *m_pTransferLane = nullptr;
  VkSemaphore m_UploadSemaphore = VK_NULL_HANDLE;
  VkSemaphore m_PendingWait = VK_NULL_HANDLE;
  DetectorConfig m_Config;
  PipelinePlan m_Plan;
  Options m_Env;  // the settings, read once at construction

  // Launch geometry, taken from the device's limits.
  uint32_t m_DecimatedWidth = 0;
  uint32_t m_DecimatedHeight = 0;
  uint32_t m_BlockWidth = 0;
  uint32_t m_BlockHeight = 0;
  uint32_t m_InteriorWidth = 0;   // decimated_width - 2
  uint32_t m_InteriorHeight = 0;  // decimated_height - 2
  uint32_t m_DenseQbpCount = 0;   // 4 * interior_width * interior_height
  uint32_t m_QbpCapacity = 0;     // upper bound after compaction
  uint32_t m_IpointCapacity = 0;  // upper bound on selected points

  uint32_t m_GreyWords = 0;  // packed 4 pixels per uint32

  // --- Buffers (device-local, long-lived, sized once at construction) ---
  vk::Buffer m_GreyBuffer, m_DecimatedBuffer;
  // True when the threshold and sort stages read m_GreyBuffer as the decimated image.
  vk::Buffer m_MinmaxUnfilteredBuffer, m_MinmaxFilteredBuffer;
  vk::Buffer m_ContrastFloorBuffer, m_ActiveCellsBuffer, m_CellListBuffer, m_CellArgsBuffer;
  vk::Buffer m_ThresholdedBuffer;
  // Reused as the per-pixel label (1 + root, or 0 if too small) once labelling converges.
  vk::Buffer m_ParentBuffer, m_BlobSizeBuffer, m_UfChangedBuffer;
  vk::Buffer m_QbpCompactedBuffer, m_QbpCounterBuffer;
  vk::Buffer m_QbpKeysBuffer;
  // Holds kExtentsCopies-1 extra copies of the first kPrivateExtentsBlobs entries behind the
  // canonical array (see common.glsl's ExtentsSlot).
  static constexpr uint32_t kExtentsCopies = 8;
  static constexpr uint32_t kPrivateExtentsBlobs = 4096;
  static uint32_t ExtentsSlotCount(uint32_t MaxRawBlobs) {
    return MaxRawBlobs +
           (kExtentsCopies - 1) * std::min(kPrivateExtentsBlobs, MaxRawBlobs);
  }
  vk::Buffer m_ExtentsBuffer;
  vk::Buffer m_SelectedExtentsBuffer, m_SelectedCounterBuffer, m_RemapBuffer, m_PointsTotalBuffer;
  vk::Buffer m_IndexPointsBuffer;
  // Inclusive scan of per-blob point counts (max_blobs entries): each blob's base offset into m_IndexPointsBuffer.
  vk::Buffer m_BlobPointOffsetsBuffer;
  // Written by sort_points_local.comp (sort fused with line-fit moments).
  vk::Buffer m_LineFitPointsBuffer;

  // --- Hash grouping (replaces the global (rep0, rep1) sort) ---
  // m_HashOwnerBuffer[slot]: 0 if free, else 1 + index of the claiming point; m_PointSlotBuffer[i]: point i's slot.
  // m_SlotDenseBuffer[slot]: 1-based raw blob id; m_RawBlobCounterBuffer: raw blob count after hash_group.comp.
  // m_BlobCursorBuffer: per-selected-blob output cursor for scatter_index_points.comp.
  vk::Buffer m_HashOwnerBuffer, m_PointSlotBuffer, m_SlotDenseBuffer, m_BlobCursorBuffer;
  vk::Buffer m_RawBlobCounterBuffer;
  // Points hash_group.comp couldn't place within max_probes - see
  // DetectProfile::HashProbeDrops.
  vk::Buffer m_HashDropCounterBuffer;
  // Blobs sort_points_local.comp had to pass through unsorted - see
  // DetectProfile::OversizedSortBlobs.
  vk::Buffer m_OversizedSortCounterBuffer;
  // Blobs of more than local_sort_split_ points and their indirect dispatch args (see
  // sort_points_local_body.glsl), and their sorted runs.
  vk::Buffer m_LargeSortBuffer, m_SortScratchBuffer, m_SortBinsBuffer;
  uint32_t m_HashTableSize = 0;

  // Indirect dispatch args built on the device: the boundary-point count's (slot 1) here, the raw and
  // selected blob counts' (slots 0 and 1) in m_BlobArgsBuffer, so no dispatch writes a buffer that a
  // later indirect dispatch reads before the barrier that orders them.
  vk::Buffer m_IndirectArgsBuffer;
  vk::Buffer m_BlobArgsBuffer;

  // --- Host-visible staging, allocated once and permanently mapped ---
  // m_UploadStaging is unused when m_GreyBuffer is host-visible and written directly.
  vk::Buffer m_UploadStaging;
  vk::Buffer m_CounterStaging;
  vk::Buffer m_ReadbackStaging;
  VkDeviceSize m_ReadbackCapacity = 0;
  // True when m_LineFitPointsBuffer is host-visible and cached, so it is read in place.
  // True when the last three submissions are recorded as one (requires both direct-read paths).
  // True when each labelling chunk's last uf_compress is predicated on m_UfChangedBuffer with
  // VK_EXT_conditional_rendering; otherwise uf_compress.comp's honour_changed_flag guard applies.
  // True when a second uf_merge checks that the labelling converged (the uf_verify setting); one
  // merge pass joins every component, so by default the frame trusts it.
  // True when reduce_extents_hash_atomic64_x4.comp is the reduction shader; select_blobs.comp then
  // unbiases gx_sum/gy_sum.
  // True when the extents reduction takes 4 points per thread (reduce_extents_hash_x4.comp, reduce_extents_hash_atomic64_x4.comp).
  // Backs LastLineFitPoints only on the staging path.
  std::vector<RawLineFitPoint> m_LinefitScratch;

  // Scan chain for the per-blob point-offset assignment (sized to m_Config.max_blobs).
  // sort_points_local.comp's workgroup thread count.
  // Blobs of up to this many points (a power of two) are sorted whole in shared memory; larger
  // ones in runs of this length by several workgroups, then placed by one ranking pass.
  // Rank-merge run length (a power of two) and the largest blob ranked in one pass (0 disables);
  // The sort_rank_all setting overrides the latter.

  // --- Pipelines (one per Stage, built from the stage table) ---
  std::array<vk::ComputePipeline, kNumStages> m_Pl;
  vk::ComputePipeline &Pl(Stage StageId) { return m_Pl[static_cast<size_t>(StageId)]; }
  const vk::ComputePipeline &Pl(Stage StageId) const { return m_Pl[static_cast<size_t>(StageId)]; }
  VkBuffer Handle(Buf Role) const;
  struct ImportedFrame {
    const uint8_t *pKey = nullptr;
    vk::Buffer HostBuffer;
    vk::ComputePipeline Decimate;
  };
  std::vector<ImportedFrame> m_ImportedFrames;
  void AddImportedFrame(const uint8_t *pKey, vk::Buffer HostBuffer, bool Yuyv);
  // With 8-bit storage: decimate and block_minmax in one pass (uploaded frames, decimation above 1),
  // and block_filter and threshold in one pass.
  // Run starts from a workgroup max-scan, so no compression precedes the merge (single-merge only).
  // With count_runs_: counts blob sizes per run piece and points piece starts at their roots, in
  // place of uf_compress_count; blob_diff then finds a root in two hops.
  // True when uf_merge_pl_ is uf_merge_x4_u8.comp (4 pixels per thread).
  // Rows per band for a two-phase merge (see RecordMerge); 0 merges in one pass.
  // Records uf_init_scan and uf_count_runs.
  void RecordInitScan(VkCommandBuffer Cmd);
  void RecordCountRuns(VkCommandBuffer Cmd);
  // Records uf_merge, in one pass or in two with merge_band_.
  void RecordMerge(VkCommandBuffer Cmd, vk::BarrierKind Barrier = vk::BarrierKind::kCompute);
  // Also performs the atomic compaction of boundary points.
  // uf_compress plus uf_final's count, for the last real compression of the first attempt.
  // Builds m_IndirectArgsBuffer from m_RawBlobCounterBuffer.



  // Per-blob point base-offset assignment and the segmented local sort.

  DetectProfile m_LastProfile;
  uint64_t m_DeviceBytes = 0;

  // Seeds the first labelling chunk.
  uint32_t m_LastUfIterations = 0;

  // --- GPU timestamp profiling (see kGpuStageNames) ---
  // Constructed only when timestamps are supported and APRILTAG_VK_TIMESTAMPS=1; otherwise
  // WriteTimestamp() is a no-op.
  vk::QueryPool m_TimestampPool;
  bool m_TimestampsEnabled = false;
  // Tracing: the "GPU" track id, and the first submission time that anchors GPU timestamps.
  uint32_t m_GpuTrack = 0;
  int64_t m_FrameFirstSubmitNs = 0;

  // --- Fused-path recording and pre-recording (on by default; the prerecord setting 0 disables) ---
  // The Record* functions only record, so their buffers can be cached and replayed; the unfused
  // path always records.
  enum class RecordingKind : uint8_t {
    kFirstAttempt,  // head + speculative tail; keyed by (input buffer, labelling chunk)
    kContinuation,  // `n` more labelling iterations plus the convergence-flag copy
    kTailRerun,     // zero the tail's counters and rerun the tail non-speculatively
  };
  struct RecordedFrame {
    RecordingKind Kind = RecordingKind::kFirstAttempt;
    const uint8_t *pKey = nullptr;  // imported frame's key, or null for the staged copy path
    uint32_t n = 0;                 // chunk size (kFirstAttempt) or iteration count (kContinuation)
    VkCommandBuffer Cmd = VK_NULL_HANDLE;
  };
  std::vector<RecordedFrame> m_RecordedFrames;
  // The lean_tail setting (bit mask; 3 on integrated GPUs, 0 elsewhere): bit 1 dispatches the tail's point and blob kernels over
  // a fixed number of workgroups instead of sizing each from a count on the device.
  // Bit 2 takes the selected blobs' point offsets and the sort's group count in select_blobs.comp,
  // without scan_blob_counts.comp.
  uint32_t m_LeanPointGroups = 0;
  uint32_t m_LeanSelectGroups = 0;
  // Set by the last command of a frame's tail; the host polls it instead of waiting on the fence.
  std::unique_ptr<vk::CompletionFlag> m_pCompletionFlag;
  // Declared last of the members it uses, so it stops before they are destroyed.
  vk::Buffer m_KeepaliveBuffer;
  vk::ComputePipeline m_KeepalivePl;
  std::unique_ptr<KeepAlive> m_pKeepalive;
  std::atomic<bool> m_AutoPrewarm{true};
  // Whether this frame recorded anything (false when every submission was a cached replay).
  bool m_RecordedThisFrame = false;

  // A command buffer ready to submit, and whether it is a persistent (pre-recorded) one.
  struct Submission {
    VkCommandBuffer Cmd = VK_NULL_HANDLE;
    bool Persistent = false;
    bool Flagged = false;  // ends by setting m_pCompletionFlag
  };
  // Detect() is the shared prologue (upload) followed by one of the two flows below.
  struct FrameStart;
  void DetectFused(const FrameStart &Frame, uint32_t Chunk);
  void DetectUnfused(const uint8_t *pGreyFrame);

  // Pure recording. The head is shared by every flow: timestamp reset, upload copy, counter clears,
  // decimate and threshold, the first labelling chunk, and the convergence-flag copy.
  void RecordFrameHead(VkCommandBuffer Cmd, const ImportedFrame *pImported, uint32_t Chunk);
  // Decimation, block min/max, block filter and threshold.
  void RecordThreshold(VkCommandBuffer Cmd, const ImportedFrame *pImported);
  void RecordUfChunk(VkCommandBuffer Cmd, uint32_t Iterations, bool TrailingCompress = true);
  // The fused tail: blob sizes through line-fit moments; `Speculative` stops blob_diff acting on
  // unconverged labels.
  // How the group, extents, select and scatter dispatches are sized: fixed grids, indirect from device counts,
  // or by the host from the boundary-point count.
  enum class TailGrid { kLean, kIndirect, kHost };
  void RecordGroupSelectScatter(VkCommandBuffer Cmd, TailGrid Grid, uint32_t QbpCount);
  void RecordFusedTail(VkCommandBuffer Cmd, bool Speculative);
  void RecordLeanOffsetsClear(VkCommandBuffer Cmd);
  void RecordFlatten(VkCommandBuffer Cmd);
  // Records the per-blob sort and, when split, the run sort and merge rounds for large blobs.
  void RecordSort(VkCommandBuffer Cmd, uint32_t NumSelectedBlobs, bool CountFromBuffer);
  void RecordUfContinuation(VkCommandBuffer Cmd, uint32_t Iterations);
  void RecordTailRerun(VkCommandBuffer Cmd);

  // Return the command buffer for each kind: replayed from the cache, or recorded now.
  Submission FirstAttempt(const ImportedFrame *pImported, uint32_t Chunk);
  // A persistent command buffer filled by `RecordCommands`, freed again if recording throws.
  VkCommandBuffer RecordPersistent(const std::function<void(VkCommandBuffer)> &RecordCommands);
  Submission Continuation(uint32_t Iterations);
  Submission TailRerun();
  VkCommandBuffer FindRecorded(RecordingKind Kind, const uint8_t *pKey, uint32_t n) const;
  // Submits and waits; adds the host-side cost to m_LastProfile.
  void SubmitTimed(const Submission &s);

  // Everything after the last submission of a fused frame: counter reads, host views of the
  // readback buffers, the profile and the GPU-timestamp spans.
  void FinishFused(const FrameStart &Frame, std::chrono::steady_clock::time_point Submitted);
  void CollectGpuTimings();
  enum GpuStageSpan {
    kSpanClear = 0,
    kSpanThreshold,
    kSpanLabelling,
    kSpanUfFinal,
    kSpanBoundary,
    kSpanHashGroup,
    kSpanExtents,
    kSpanSelect,
    kSpanBlobScan,
    kSpanScatter,
    kSpanSort,
    kSpanReadbackCopy,
    kNumGpuStageSpans,
  };
  // kNumGpuStageSpans must equal kNumGpuStages.
  static_assert(static_cast<size_t>(kNumGpuStageSpans) == kNumGpuStages,
                "GpuStageSpan and kNumGpuStages disagree about the span count");

  // WriteTimestamp() index for a span's start/end - 2 slots per span.
  static constexpr uint32_t SpanStart(GpuStageSpan s) { return static_cast<uint32_t>(s) * 2; }
  static constexpr uint32_t SpanEnd(GpuStageSpan s) { return static_cast<uint32_t>(s) * 2 + 1; }

 public:
  // Readback results after Detect(), sized to the frame's actual counts.
  std::vector<MinMaxExtentsGpu> LastSelectedExtents;
  // Non-owning view, valid until the next Detect(). Points into device memory when it is
  // host-visible and cached, otherwise into an internal scratch vector.
  std::span<const RawLineFitPoint> LastLineFitPoints;
};

}  // namespace vkat
