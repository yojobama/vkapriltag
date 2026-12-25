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
  // Mean edge gradient of the blob; set only with SmallTagRescue.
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
    // Which inter-span gaps crossed a queue submission this frame.
    std::array<bool, kNumGpuGaps> GapCrossesSubmit = kGpuGapCrossesSubmit;
    // Wall-clock, host side. A frame recorded as one submission reports its recording as ThresholdLabelMs and its
    // submission as LinefitMs, with BoundaryMs and SortGroupMs 0.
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
    // Boundary points hash_group.comp could not place within MaxProbes; dropped from grouping.
    uint32_t HashProbeDrops = 0;
    // Blobs that passed select_blobs.comp but found no slot because more than MaxBlobs qualified.
    // Which are dropped depends on GPU scheduling, so detections are then not reproducible.
    uint32_t SelectedBlobDrops = 0;
    // Selected blobs of more than 65,536 points (kLargeSortCap); they stay unsorted, so their quads
    // are meaningless. No tag border at a supported frame size is that large.
    uint32_t OversizedSortBlobs = 0;
    uint32_t UfIterations = 0;  // labelling passes until convergence
    uint32_t Submits = 0;       // queue submissions this frame
    bool UfConverged = true;    // false if MaxUfIterations was hit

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
      "clear",          // per-frame buffer fills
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
  // DetectProfile::GapCrossesSubmit has the boundary and scatter gaps cleared when the tail was one submission.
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

  // Builds the pipeline for one frame geometry, submitting on the context's default lane. Throws std::invalid_argument
  // on a configuration that cannot work and UnsupportedError on a frame the device cannot dispatch.
  // Ctx: the Vulkan context, which must outlive the detector.
  // Config: the detector's configuration.
  GpuDetector(vk::Context &Ctx, const DetectorConfig &Config);

  // The same, submitting through a given lane.
  // Ctx: the Vulkan context, which must outlive the detector.
  // QueueLane: the lane to submit on; it must outlive the detector.
  // Config: the detector's configuration.
  GpuDetector(vk::Context &Ctx, vk::Lane &QueueLane, const DetectorConfig &Config);

  // The same, and when the frame is staged (discrete GPUs) the upload copy runs on a transfer-only queue and the first
  // compute submission waits for it.
  // Ctx: the Vulkan context, which must outlive the detector.
  // QueueLane: the compute lane; it must outlive the detector.
  // pTransferLane: the transfer lane, or null to copy on the compute lane.
  // Config: the detector's configuration.
  GpuDetector(vk::Context &Ctx, vk::Lane &QueueLane, vk::Lane *pTransferLane,
              const DetectorConfig &Config);

  // Stops the keep-alive thread and frees the recorded command buffers and the upload semaphore.
  ~GpuDetector();

  // Runs the GPU pipeline on one greyscale frame; results land in LastSelectedExtents and LastLineFitPoints.
  // pGreyFrame: the packed 8-bit frame of width * height bytes, or the pointer or key of an imported buffer.
  void Detect(const uint8_t *pGreyFrame);

  // Submits a short burst of trivial dispatches now, so the GPU is awake for a frame about to arrive. Safe to call from
  // any thread; does nothing unless the pre-warm helper exists (see PrewarmLeadUs and KeepaliveMs).
  void Prewarm();

  // Records the arrival of a frame that does not use the GPU, for callers that skip Detect() on some frames (see
  // TrackingDetector).
  void NoteFrame();

  // Arms the predictive pre-warm burst for the next frame.
  void ExpectGpuFrame();

  // Returns the lane the detector submits its compute work on.
  vk::Lane &GetLane() const { return m_Lane; }

  // Sets the threads that share the host's decimation of a large frame; without a pool Detect()'s caller does it alone.
  // Call it before the first frame.
  // pPool: the pool, which must be free whenever Detect() runs.
  void SetDecimationPool(std::shared_ptr<WorkerPool> pPool) { m_pDecimationPool = std::move(pPool); }

  // Sets the refiner that each frame is handed to while the GPU works on it (see TagDecoder::SetGpuRefiner).
  // pRefiner: the refiner, or null for none.
  void SetRefiner(std::shared_ptr<GpuRefiner> pRefiner) { m_pRefiner = std::move(pRefiner); }

  // Sets whether Detect() arms the predictive pre-warm burst.
  // Enabled: false stops Detect() arming it.
  void SetAutoPrewarm(bool Enabled) { m_AutoPrewarm.store(Enabled, std::memory_order_relaxed); }

  // Registers an external frame buffer so that Detect(pMemory) reads it in place, without the upload copy.
  // pMemory: the packed 8-bit frame, aligned to GetCaps().MinHostPointerAlignment; it is also the key and must outlive
  // the detector.
  // Bytes: the buffer's size, at least width * height, with the same alignment.
  void ImportHostFrame(const uint8_t *pMemory, size_t Bytes);

  // Registers a dma-buf as a frame buffer that Detect(pKey) reads in place.
  // pKey: any unique pointer the caller later passes to Detect().
  // DmabufFd: the dma-buf's descriptor, which is duplicated.
  // Bytes: the buffer's size, at least width * height, or twice that with Yuyv; the buffer must outlive the detector.
  // Yuyv: the buffer is a packed YUYV frame (2 bytes per pixel, no row padding) and only its luma is read.
  void ImportDmaBufFrame(const uint8_t *pKey, int DmabufFd, size_t Bytes, bool Yuyv = false);

  // Returns the configuration with automatic and derived values filled in.
  const DetectorConfig &GetConfig() const { return m_Config; }

  // Returns the timings and counts of the last Detect().
  const DetectProfile &GetLastProfile() const { return m_LastProfile; }

  // Returns the bytes of device memory allocated for the pipeline's buffers.
  uint64_t GetDeviceBytes() const { return m_DeviceBytes; }

  // Returns a one-line summary of the sizing: frame, capacities, memory and upload and readback paths.
  std::string DescribeSizing() const;

 private:
  // Allocates every buffer and completes the plan from where the buffers ended up.
  void CreateBuffers();

  // Builds the pipeline of every stage the plan enables.
  void CreatePipelines();

  // Records a copy of a 4-byte device counter into the shared counter staging buffer, to be read after the submission
  // retires.
  // Cmd: the command buffer being recorded.
  // Counter: the buffer whose first word is copied.
  // Slot: the destination slot, in 4-byte units.
  void RecordCounterCopy(VkCommandBuffer Cmd, const vk::Buffer &Counter, uint32_t Slot);

  // Marks every counter slot as not written; called before each submission.
  void ArmCounterSlots();

  // Returns a counter the last submission wrote, adding the cost to m_LastProfile. Throws DeviceError if it was not
  // written.
  // Slot: the slot, in 4-byte units.
  uint32_t ReadCounterSlot(uint32_t Slot);

  // Returns m_Lane.BeginCommands(), adding the host-side cost to m_LastProfile.
  VkCommandBuffer BeginTimedCommands();

  // Submits and waits, adding the host-side cost to m_LastProfile.
  // Cmd: the recorded command buffer.
  void SubmitTimedAndWait(VkCommandBuffer Cmd);

  // Does the work of Detect() without its cleanup; after a throw, DropPendingWait() consumes a signalled upload
  // semaphore so the next frame's copy can signal it again.
  // pGreyFrame: as for Detect().
  void DetectFrame(const uint8_t *pGreyFrame);

  // Decimates and thresholds the frame on the CPU into mapped device memory.
  // pGreyFrame: the full-resolution frame.
  void UploadThresholded(const uint8_t *pGreyFrame);

  // Decimates the frame on the CPU into the mapped decimated buffer.
  // pGreyFrame: the full-resolution frame.
  void UploadDecimated(const uint8_t *pGreyFrame);
  std::shared_ptr<GpuRefiner> m_pRefiner;
  const uint8_t *m_pRefinerFrame = nullptr;  // the frame to hand over at the next submission
  std::shared_ptr<WorkerPool> m_pDecimationPool;
  std::unique_ptr<CpuThreshold> m_pCpuThreshold;  // with m_Plan.CpuThreshold

  // Consumes the upload semaphore if a submission still has to wait for it.
  void DropPendingWait() noexcept;

  // Grows the readback staging buffer if needed; it never shrinks, so steady state performs no allocation.
  // Bytes: the size required.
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
  uint32_t m_InteriorWidth = 0;   // m_DecimatedWidth - 2
  uint32_t m_InteriorHeight = 0;  // m_DecimatedHeight - 2
  uint32_t m_DenseQbpCount = 0;   // 4 * m_InteriorWidth * m_InteriorHeight
  uint32_t m_QbpCapacity = 0;     // upper bound after compaction
  uint32_t m_IpointCapacity = 0;  // upper bound on selected points

  uint32_t m_GreyWords = 0;  // packed 4 pixels per uint32

  // --- Buffers (device-local, long-lived, sized once at construction) ---
  vk::Buffer m_GreyBuffer, m_DecimatedBuffer;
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

  // Returns the number of entries of the extents buffer, private copies included.
  // MaxRawBlobs: the cap on the raw blob count.
  static uint32_t ExtentsSlotCount(uint32_t MaxRawBlobs) {
    return MaxRawBlobs +
           (kExtentsCopies - 1) * std::min(kPrivateExtentsBlobs, MaxRawBlobs);
  }
  vk::Buffer m_ExtentsBuffer;
  vk::Buffer m_SelectedExtentsBuffer, m_SelectedCounterBuffer, m_RemapBuffer, m_PointsTotalBuffer;
  vk::Buffer m_IndexPointsBuffer;
  // Inclusive scan of per-blob point counts (MaxBlobs entries): each blob's base offset into m_IndexPointsBuffer.
  vk::Buffer m_BlobPointOffsetsBuffer;
  // Written by sort_points_local.comp (sort fused with line-fit moments).
  vk::Buffer m_LineFitPointsBuffer;

  // --- Hash grouping (replaces the global (rep0, rep1) sort) ---
  // m_HashOwnerBuffer[slot]: 0 if free, else 1 + index of the claiming point; m_PointSlotBuffer[i]: point i's slot.
  // m_SlotDenseBuffer[slot]: 1-based raw blob id; m_RawBlobCounterBuffer: raw blob count after hash_group.comp.
  // m_BlobCursorBuffer: per-selected-blob output cursor for scatter_index_points.comp.
  vk::Buffer m_HashOwnerBuffer, m_PointSlotBuffer, m_SlotDenseBuffer, m_BlobCursorBuffer;
  vk::Buffer m_RawBlobCounterBuffer;
  // Points hash_group.comp couldn't place within MaxProbes - see
  // DetectProfile::HashProbeDrops.
  vk::Buffer m_HashDropCounterBuffer;
  // Blobs sort_points_local.comp had to pass through unsorted - see
  // DetectProfile::OversizedSortBlobs.
  vk::Buffer m_OversizedSortCounterBuffer;
  // Blobs of more than LocalSortSplit points and their indirect dispatch args (see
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
  // Backs LastLineFitPoints only on the staging path.
  std::vector<RawLineFitPoint> m_LinefitScratch;

  // --- Pipelines (one per Stage, built from the stage table) ---
  std::array<vk::ComputePipeline, kNumStages> m_Pl;

  // Returns the pipeline of a stage.
  // StageId: the stage.
  vk::ComputePipeline &Pl(Stage StageId) { return m_Pl[static_cast<size_t>(StageId)]; }

  // The same for a const detector.
  // StageId: the stage.
  const vk::ComputePipeline &Pl(Stage StageId) const { return m_Pl[static_cast<size_t>(StageId)]; }

  // Returns the buffer that plays a role in the stage table, or a null handle for kCount.
  // Role: the role.
  VkBuffer Handle(Buf Role) const;
  struct ImportedFrame {
    const uint8_t *pKey = nullptr;
    vk::Buffer HostBuffer;
    vk::ComputePipeline Decimate;
  };
  std::vector<ImportedFrame> m_ImportedFrames;

  // Builds the decimation pipeline that reads an imported buffer and keeps both.
  // pKey: the pointer Detect() recognises the frame by.
  // HostBuffer: the imported buffer.
  // Yuyv: it holds packed YUYV rather than grey.
  void AddImportedFrame(const uint8_t *pKey, vk::Buffer HostBuffer, bool Yuyv);

  // Records uf_init_scan.
  // Cmd: the command buffer being recorded.
  void RecordInitScan(VkCommandBuffer Cmd);

  // Records uf_count_runs.
  // Cmd: the command buffer being recorded.
  void RecordCountRuns(VkCommandBuffer Cmd);

  // Records uf_merge, in one pass or, with MergeBand, in two.
  // Cmd: the command buffer being recorded.
  // Barrier: the barrier after the last dispatch.
  void RecordMerge(VkCommandBuffer Cmd, vk::BarrierKind Barrier = vk::BarrierKind::kCompute);

  DetectProfile m_LastProfile;
  uint64_t m_DeviceBytes = 0;

  // Seeds the first labelling chunk.
  uint32_t m_LastUfIterations = 0;

  // --- GPU timestamp profiling (see kGpuStageNames) ---
  // Constructed only when timestamps are supported and either tracing is on or APRILTAG_VK_TIMESTAMPS is non-zero;
  // otherwise WriteTimestamp() is a no-op.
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

  // Runs the frame as one submission, then continues the labelling and reruns the tail if it had not converged.
  // Frame: what DetectFrame() learnt about the frame.
  // Chunk: labelling iterations of the first attempt.
  void DetectFused(const FrameStart &Frame, uint32_t Chunk);

  // Runs the frame for devices without host-visible, cached readbacks: dispatches are sized from counts read between
  // submissions, so it records every frame.
  // pGreyFrame: as for Detect().
  void DetectUnfused(const uint8_t *pGreyFrame);

  // Records the start of a frame, shared by every flow: timestamp reset, upload copy, counter clears, decimate and
  // threshold, the first labelling chunk and the convergence-flag copy.
  // Cmd: the command buffer being recorded.
  // pImported: the imported frame to read, or null for the uploaded one.
  // Chunk: labelling iterations of the chunk.
  void RecordFrameHead(VkCommandBuffer Cmd, const ImportedFrame *pImported, uint32_t Chunk);

  // Records decimation, block minima and maxima, block filter and threshold; nothing when the CPU thresholded the
  // frame.
  // Cmd: the command buffer being recorded.
  // pImported: the imported frame to read, or null for the uploaded one.
  void RecordThreshold(VkCommandBuffer Cmd, const ImportedFrame *pImported);

  // Records some labelling iterations, clearing the convergence flag before the last merge.
  // Cmd: the command buffer being recorded.
  // Iterations: the number of merge passes.
  // TrailingCompress: false makes the last merge a verification merge with nothing after it.
  void RecordUfChunk(VkCommandBuffer Cmd, uint32_t Iterations, bool TrailingCompress = true);
  // How the group, extents, select and scatter dispatches are sized: fixed grids, indirect from device counts,
  // or by the host from the boundary-point count.
  enum class TailGrid { kLean, kIndirect, kHost };

  // Records the passes that group the boundary points by (rep0, rep1), reduce the extents, select the blobs, assign the
  // point offsets and scatter the points.
  // Cmd: the command buffer being recorded.
  // Grid: how the dispatches are sized: fixed grids, indirect from device counts, or by the host.
  // QbpCount: the boundary-point count; read only with TailGrid::kHost.
  void RecordGroupSelectScatter(VkCommandBuffer Cmd, TailGrid Grid, uint32_t QbpCount);

  // Records the fused tail: blob sizes through line-fit moments.
  // Cmd: the command buffer being recorded.
  // Speculative: the labels may be unconverged, which stops blob_diff acting on them.
  void RecordFusedTail(VkCommandBuffer Cmd, bool Speculative);

  // Records the zeroing of the running point total and the sort's group count, setting its y and z to 1, for
  // select_blobs' offsets (lean tail bit 2); nothing without that bit.
  // Cmd: the command buffer being recorded.
  void RecordLeanOffsetsClear(VkCommandBuffer Cmd);

  // Records an unconditional flattening of Parent[]; the retry path needs a flat forest after a discarded attempt.
  // Cmd: the command buffer being recorded.
  void RecordFlatten(VkCommandBuffer Cmd);

  // Records the sort of each blob's points by angle (sort_points_local_body.glsl). Without the counting sort, large
  // blobs (sort_runs.glsl) are sorted in runs by several workgroups, then each point is placed by one thread.
  // Cmd: the command buffer being recorded.
  // NumSelectedBlobs: the blob count; used only without CountFromBuffer.
  // CountFromBuffer: dispatches indirectly from the count on the device.
  void RecordSort(VkCommandBuffer Cmd, uint32_t NumSelectedBlobs, bool CountFromBuffer);

  // Records more labelling iterations and the copy of the convergence flag.
  // Cmd: the command buffer being recorded.
  // Iterations: the number of merge passes.
  void RecordUfContinuation(VkCommandBuffer Cmd, uint32_t Iterations);

  // Records the zeroing of the buffers the discarded tail dirtied and reruns the tail; the head has no per-span
  // timestamps on this frame.
  // Cmd: the command buffer being recorded.
  void RecordTailRerun(VkCommandBuffer Cmd);

  // Returns the command buffer of the first attempt, replayed from the cache or recorded now.
  // pImported: the imported frame to read, or null for the uploaded one.
  // Chunk: labelling iterations.
  Submission FirstAttempt(const ImportedFrame *pImported, uint32_t Chunk);

  // Returns a new persistent command buffer, freeing it again if recording throws.
  // RecordCommands: records its contents.
  VkCommandBuffer RecordPersistent(const std::function<void(VkCommandBuffer)> &RecordCommands);

  // Returns the command buffer that continues the labelling, replayed or recorded now.
  // Iterations: the number of merge passes.
  Submission Continuation(uint32_t Iterations);

  // Returns the command buffer that reruns the tail, replayed or recorded now.
  Submission TailRerun();

  // Returns a cached command buffer, or a null handle.
  // Kind: what it records.
  // pKey: the imported frame's key, or null.
  // n: chunk size or iteration count.
  VkCommandBuffer FindRecorded(RecordingKind Kind, const uint8_t *pKey, uint32_t n) const;

  // Submits and waits, adding the host-side cost to m_LastProfile; hands the frame to the refiner with a persistent
  // buffer.
  // s: the command buffer to submit.
  void SubmitTimed(const Submission &s);

  // Completes a fused frame after its last submission: counter reads, host views of the readback buffers, the profile
  // and the GPU timestamp spans.
  // Frame: what DetectFrame() learnt about the frame.
  // Submitted: when the last submission returned.
  void FinishFused(const FrameStart &Frame, std::chrono::steady_clock::time_point Submitted);

  // Reads the frame's GPU timestamps into m_LastProfile and the trace; nothing without timestamps.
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

  // Returns the WriteTimestamp() index of a span's start; there are two slots per span.
  // s: the span.
  static constexpr uint32_t SpanStart(GpuStageSpan s) { return static_cast<uint32_t>(s) * 2; }

  // Returns the WriteTimestamp() index of a span's end.
  // s: the span.
  static constexpr uint32_t SpanEnd(GpuStageSpan s) { return static_cast<uint32_t>(s) * 2 + 1; }

 public:
  // Readback results after Detect(), sized to the frame's actual counts.
  std::vector<MinMaxExtentsGpu> LastSelectedExtents;
  // Non-owning view, valid until the next Detect(). Points into device memory when it is
  // host-visible and cached, otherwise into an internal scratch vector.
  std::span<const RawLineFitPoint> LastLineFitPoints;
};

}  // namespace vkat
