# Architecture

The pipeline as it is now (after the 2026-11 restructuring), verified against the code. This is the single
current-truth page: [DESIGN.md](DESIGN.md) says why it is built this way, [DECISIONS.md](DECISIONS.md) records what was
tried and what was dropped, [PERFORMANCE.md](PERFORMANCE.md) holds the numbers, the generated options reference and the
measuring notes.

Every statement below is checkable in the code; files are named relative to `apriltags_vulkan/library/` unless a path
starts with `tests/`, `tools/` or `apps/`, and functions are named instead of line numbers.

## 1. Overview

```
grey frame (8-bit, width x height, tightly packed)
  |
  v   GpuDetector            GPU: decimate, threshold, label, boundary points, group, select, sort
  |     LastLineFitPoints (a view of host-cached device memory: 8 bytes per point, in blob and angle order)
  v   QuadDecode             CPU: per-blob quad fit (DP seeding, peaks fallback, optional hull and small-tag rescue)
  |     std::vector<DetectedQuad>
  v   TagDecoder             CPU: per-candidate steps (reject, refine, decode, recover), reconcile, stable sort by id
  |     const DetectionList &   (std::vector<Detection>)
  v   PoseEstimator          CPU, optional: 6-DoF pose per detection
```

- The stages are independent classes the caller composes (section 9.3 shows the sequence). Three composites wrap them:
  `FramePipeline` (overlap the GPU pass with the previous frame's CPU tail), `TrackingDetector` (skip the GPU on most
  frames of a slow scene) and `MultiLevelDetector` (several decimations).
- The GPU front end does the per-pixel work and ends with a few thousand sorted boundary points; everything after that
  is scalar, branchy CPU code over a handful of candidates (see `DESIGN.md`).
- Nothing from AprilRobotics' library is used at build or run time: the decode is the in-house `OwnDecode`, the family
  tables are generated sources (section 6.5).
- One worker pool serves the quad fit, the decode and the pose estimator of a pipeline (section 8.1).

## 2. File map

| Area | Files |
| --- | --- |
| GPU front end | `gpu/GpuDetector.cpp`, `src/internal/vkapriltag/gpu/GpuDetector.h` and `DetectorConfig.h` (`DetectorConfig`, `GpuDetector`, `DetectProfile`), `shaders/*.comp`, `shaders/*.glsl`, `src/internal/vkapriltag/gpu/Types.h` (host mirrors of the GLSL structs) |
| Vulkan layer | `vk/Context.cpp` (device selection, `DeviceCaps`, lanes), `vk/Buffer.cpp` (`MemoryKind`), `vk/ComputePipeline.cpp` (pipelines, barriers, indirect dispatch), `vk/PipelineCache.cpp`, `vk/QueryPool.cpp`, `vk/CompletionFlag.cpp`, `vk/Shader.cpp`, embedded SPIR-V (`cmake/GenerateEmbeddedShaders.cmake`) |
| Pre-warm | `gpu/KeepAlive.cpp`, `shaders/keepalive.comp` |
| Quad fit | `gpu/QuadDecode.cpp`, `SmallQuad.cpp` (small-tag rescue refit) |
| Decode | `TagDecoder.cpp` (candidate steps), `RefineEdges.cpp`, `BorderSample.cpp`, `PolishFit.cpp`, `OwnDecode.cpp` (sampling, lookup, reconcile), `Family.cpp` and `src/families/*.cpp` (generated tables, `tools/gen_families.py`), `Geometry.h` (shared CPU geometry), `DecodeSwitches.h` |
| Composites | `FramePipeline.cpp`, `TrackingDetector.cpp`, `gpu/MultiLevelDetector.cpp`, `PoseEstimator.cpp`, `PoseSolver.cpp` |
| Support | `common/WorkerPool.cpp`, `common/Options.cpp` (the options registry), `common/Profiler.cpp`, `common/pgm_io.cpp` |
| Public headers | `include/vkapriltag/` (`Detector.h`, `Detection.h`, `Error.h`, `Family.h`, `Pose.h`, `Version.h`); the facade is `src/Detector.cpp`, the stages are in `src/internal/vkapriltag/` |
| Harness and tests | `tools/vk_eval`, `tools/eval.sh`, `tools/track_eval`, `tools/napa_corpus/`, `tests/` |

## 3. GPU frame flow

`GpuDetector::Detect(pGreyFrame)` runs the stages below. The sizes: `m_DecimatedWidth = Width / Decimation` (width and height
must each divide by the decimation and the decimated frame must be at least 3 pixels each way; the constructor
throws otherwise); a 4x4 block grid on the decimated frame; one pixel of the decimated frame is one labelling cell.

### 3.1 Stages in order

`GpuDetector::RecordFrameHead` records the first five, `RecordFusedTail` the rest. The shader names are the files in
`shaders/`; a `_u8` file is the 8-bit-storage variant of the same shader (section 4.2).

| # | Stage | Shader(s) | What it does |
| --- | --- | --- | --- |
| 0 | Clears | buffer fills (not dispatches) | Zero the counters, the convergence flag, the hash table, the cursors and (without count runs) the blob sizes; one compute-and-transfer barrier |
| 1 | Decimate | `decimate_box(_dot)_u8` (default, decimation above 1), `decimate_u8` (copy a block's top-left pixel, `DetectorConfig::BoxDecimate` off), none at decimation 1 with 8-bit storage (the grey buffer is read in place: `PipelinePlan::AliasDecimated`) | Reduce the frame by the decimation; box decimation averages each block (the dot variant sums a row with one integer dot product on devices that have it) |
| 2 | Block min and max | `block_minmax_u8` (or `block_minmax_decimate_u8`, which also decimates, when box decimation is off) | Min and max of each 4x4 block of the decimated frame |
| 3 | Noise floor | `noise_floor` (one workgroup) | Median block range times `AdaptiveFloorScale` (2.0) gives the frame's contrast floor, at least `MinWhiteBlackDiff` (5) |
| 4 | Threshold | `threshold_block_u8` (fused block filter plus threshold), or `block_filter` and `threshold` without 8-bit storage | 3x3 min/max over blocks, then each pixel becomes 0, 255 or 127 (ambiguous); with sparse labelling it also lists the 64 x 4 pixel cells that hold contrast and adds up the indirect arguments of the passes over them |
| 5 | Labelling | Integrated: `uf_runs_init`, `uf_runs_merge`, `uf_runs_count` on bit masks (section 4.1, "Bit-mask runs"). Otherwise: `uf_init_scan` (each pixel points at its run start), `uf_merge` (one pass; `uf_merge_x4_u8` on integrated GPUs), then `uf_count_runs` (integrated) or `uf_compress_count` (discrete) | Union-find over the thresholded image; blob sizes are counted here, capped at `MinClusterPixels` |
| 6 | Boundary points | `blob_diff(_u8)`; `blob_diff_runs` with the bit masks | Up to 4 boundary points per interior pixel (E, SE, S, SW) between a black and a white pixel whose blobs are at least `MinClusterPixels` large, appended to one compacted buffer with an atomic counter; each point carries the two region roots (rep0, rep1) |
| 7 | Group | `hash_group` | An open-addressing hash table on the (rep0, rep1) pair gives each distinct pair a dense id |
| 8 | Extents | `reduce_extents_hash_subgroup` (discrete with subgroup ballot, arithmetic and shuffle) or `reduce_extents_hash_atomic64_x4` or `reduce_extents_hash_x4` | Per pair: bounding box, point count, gradient moments |
| 9 | Select | `select_blobs` | Keeps pairs whose size, bounding-box aspect (`AspectMax` 8), fill ratio (0.5 to 2.5) and border polarity fit a tag, and whose sums fit a closed outline (`OutlineTest`; off with `SmallTagRescue`); at most `MaxBlobs` survive |
| 10 | Offsets | `scan_blob_counts` (not run with the lean tail's bit 2: `select_blobs` writes the offsets) | Prefix sum of the selected blobs' point counts, and the sort's indirect arguments |
| 11 | Scatter | `scatter_index_points` | Each surviving point goes to the next free slot of its blob's contiguous range |
| 12 | Sort | `sort_points_local`: up to 256 points ranked in one pass. Integrated GPUs sort larger blobs in the same dispatch by counting: one workgroup per blob counts points per angle bin (a power of two of bins, at most the point count), places them, then ranks each within its bin. Other GPUs sort blobs up to `LocalSortSplit` = 1024 points whole in shared memory and larger ones with `sort_points_large`, runs then merge. Both up to `kLargeSortCap` = 65,536 points | Order each blob's points by angle around its centre and write the 8-byte `RawLineFitPoint` records (x2, y2 in doubled decimated coordinates, gradient weight W, blob index); a blob over the cap is written unsorted and counted in `DetectProfile::OversizedSortBlobs` |
| 13 | Host read | none | `HostReadBarrier`; the host reads `LastLineFitPoints` and `LastSelectedExtents` from host-cached memory |

`uf_final` (a separate blob-size pass) exists but the default frame does not run it: blob sizes are counted inside stage 5
(`RecordFusedTail(Speculative=true)` skips it; only the retry path's `TailRerun` runs it). `uf_compress` and `uf_init`
serve the verification path and the devices without subgroup arithmetic (section 4.1).

### 3.2 Dispatch counts

Counted from `RecordFrameHead` and `RecordFusedTail` for the default configuration (box decimation, adaptive floor,
`uf_verify` off, decimation 2); fills and copies are not dispatches.

| Device class | Dispatches | Composition |
| --- | --- | --- |
| Discrete (RX 9060 XT) | 19 | threshold 4 (decimate, block min/max, noise floor, threshold), labelling 4 (`uf_init_scan`, `uf_merge` twice for the banded merge, `uf_compress_count`), argument builders 2 (`build_indirect_args` twice), then boundary, hash, extents, select, scan, scatter and three sorts (9) |
| Integrated (Mali-G610) | 13 | threshold 4, labelling 3 (`uf_runs_init`, `uf_runs_merge`, `uf_runs_count`), then boundary, hash, extents, select, scatter and one sort (6; the counting sort needs no runs or merge, and the lean tail drops both argument builders and the scan) |

At decimation 1 with 8-bit storage the decimate dispatch disappears (18 and 12). The large-blob sort
dispatches of discrete GPUs are always recorded; they are indirect and run zero groups when no blob needs more than one run.

### 3.3 Submit structure

- **Fused flow (the default where both readbacks are host-visible and host-cached).** `PipelinePlan::FusedSubmits` is true
  when `m_LineFitPointsBuffer` and `m_SelectedExtentsBuffer` are `HostVisibleCached` (`GpuDetector::CreateBuffers`,
  `FinalisePlan`; the setting `fuse_submits=0` forces the unfused flow). The whole frame is one command buffer and one queue
  submission: `DetectFused` calls `FirstAttempt`, which records `RecordFrameHead` plus `RecordFusedTail`. Counts that
  size later dispatches never leave the device (`build_indirect_args` writes indirect arguments; the lean tail uses
  fixed-grid kernels instead). The host then reads the counters and the two payloads in place (`FinishFused`).
- **Pre-recorded command buffers.** With `PipelinePlan::Prerecord` (fused, no transfer-queue upload; `prerecord=0` turns it
  off for capture) the command buffer is recorded once per (kind, imported-frame key, chunk)
  and replayed (`FindRecorded`, `RecordPersistent`).
- **Completion.** `vk::Lane::SubmitPersistentAndWait` waits on a fence, or polls a flag the last command sets
  (`vk::CompletionFlag`, `RecordSet`): a word where the device has device-coherent host memory (AMD), a `VkEvent` on Arm GPUs or
  elsewhere. `DetectorOptions::PollForCompletion` chooses: `Toggle::kAuto` polls on AMD with that memory and on Arm,
  `kOn` and `kOff` force it. Polling needs the fused, pre-recorded flow. After 2 ms without the flag it waits on the fence.
- **Verification and retry (off by default).** One merge pass joins every component, so the default frame does not
  verify the labelling and always completes in one submission. With `uf_verify=1` the frame ends its labelling
  with a verification merge that sets `m_UfChangedBuffer`; if the flag is set, `DetectFused` submits continuation chunks
  (`Continuation`, up to `MaxUfIterations` = 64) and then `TailRerun`. The `conditional rendering` predicate on
  `uf_compress` (`PipelinePlan::PredicatedCompress`) is used only in this verification path.
- **Unfused flow (`DetectUnfused`, the fallback for devices without host-cached readback memory).** Four submissions
  with a host readback between them, recorded every frame: (1) clears, threshold and the first labelling chunk, (2)
  extra labelling chunks if verifying, then blob sizes and boundary extraction (reads the boundary point count), (3)
  hash group, extents, select, scan and scatter (reads the blob and point counts that size the readback), (4) sort and the
  staging copies. It records the same stages with host-sized dispatches.
- **Transfer-queue upload.** With a second `vk::Lane` (a transfer-only queue), the staged frame is copied there and the
  first compute submission waits on a semaphore (`m_UploadSemaphore`); this path does not pre-record.
- **Extra submissions.** The pre-warm and keep-alive helper (section 8.3) submits trivial dispatches on a sibling lane
  of the same queue; they are not part of the frame.

### 3.4 Capacities and failure modes

`CreateBuffers` sizes everything from the configuration. Boundary points: `m_QbpCapacity` is the dense worst case (4 per
interior decimated pixel) unless `MaxBoundaryPoints` (setting `max_points`) caps it; blobs: `MaxRawBlobs` 65,536
pairs (hash table size is the next power of two) and `MaxBlobs` (auto: 2048 at 1080p and decimation 2, scaled with the
decimated pixel count). When a limit is hit nothing throws: `DetectProfile` reports `HashProbeDrops`,
`SelectedBlobDrops` and `OversizedSortBlobs`. Which blobs are dropped when `SelectedBlobDrops` is non-zero depends on
GPU scheduling, so detections are then not reproducible.

## 4. Device-class forks

`ResolvePlan` and `FinalisePlan` (`gpu/PipelinePlan.cpp`) resolve every fork from `vk::DeviceCaps` (`vk/Context.cpp`), the
configuration and the internal settings into one `PipelinePlan` (printed by `PipelinePlan::Describe`); the second step runs once
the readback buffers exist. `CreatePipelines` then builds each pipeline from its `StageDesc` in `gpu/StageTable.cpp` (shader
chosen by the plan, buffers by `Buf` role, push-constant size, workgroup size, specialisation constants). The
startup line printed by `vk::Context` reports the device, its limits and the launch geometry. Only two combinations
are measured as a class: discrete (RX 9060 XT, RADV) and integrated (Mali-G610, libmali); the other combinations are
reached through the `force_no_*` settings, which the `gpu_trace_*` tests set (section 10).

### 4.1 The table

| Fork | Discrete default | Integrated default | Condition and setting or option |
| --- | --- | --- | --- |
| Shader family | `_u8` | `_u8` | `storageBuffer8BitAccess`; `force_no_8bit` selects the 32-bit family (section 4.2) |
| Fused threshold, adaptive floor | on | on | needs the `_u8` family; `fused_threshold=0`, `adaptive_floor=0` |
| Box decimation with integer dot product | on | on | `box_decimate` and decimation 2 or 4, device has integer dot product, the build has the shader (`VKAPRILTAG_DOT_SHADER`); `dot=0` |
| `uf_init_scan` | on | on | subgroup arithmetic, at most 64 subgroups per workgroup, not `uf_verify`; `uf_init_scan=0` falls back to `uf_init` plus `uf_compress` |
| Count runs (`uf_count_runs`) | off | on | integrated and `uf_init_scan`; `count_runs` |
| Sparse (compacted) labelling | off | on | `SparseLabelling` and fused threshold, `uf_init_scan`, count runs; `sparse` |
| CPU thresholding | off | off | `cpu_decimate`, bit runs, fused submits, mapped coherent buffers; `DetectorOptions::CpuThreshold` |
| Bit-mask runs | off | on | needs sparse labelling and a decimated width of at least 4; `bit_runs`. `threshold_block_u8` stores a white and a black bit per pixel in the thresholded buffer in place of a byte, and the union-find nodes are the runs within each 16-pixel word (`bit_runs.glsl`), numbered cell by cell; `Parent[]` and `BlobSize[]` hold the first runs of all words, then the second ones, and so on, which keeps the entries in use together. `blob_diff_runs` finds the boundary pixels by bit operations and writes each word's points as one block (2 threads per word below 150,000 pixels, else 1). Replaces the init scan, merge and count shaders named in the rows above and below |
| Merge | banded: 8-row bands, then across them (2 dispatches) | 4 pixels per thread (`uf_merge_x4_u8`), one pass | `merge_band`; `merge_x4` (needs `_u8` and width divisible by 4); the convergence flag uses a read-guarded global `atomicOr` on unified memory (`MergeFlagMode`) |
| Extents reduction | subgroup variant | `atomic64_x4` if 64-bit atomics, else `x4` (32-bit) | subgroup ballot, arithmetic and shuffle, not integrated; `force_no_subgroup`, `force_no_int64_atomic` |
| Lean tail | 0 | 3 | bit 1: fixed-grid kernels instead of `build_indirect_args` (needs fused flow and the x4 reduction); bit 2: `select_blobs` writes the offsets, no `scan_blob_counts`; `lean_tail` |
| Sort workgroup | up to 1024 | 256 | `sort_wg`; split size 1024, rank-all 256 (`sort_split`, `sort_rank_all`); counting sort above 256 points on integrated (`sort_counting`) |
| Fused submits, pre-recording | on | on | both readbacks host-visible and cached; `fuse_submits`, `prerecord` |
| Completion flag | on (AMD), a word | on (Arm), an event | device-coherent host memory or an Arm GPU; `DetectorOptions::PollForCompletion` |
| Keep-alive | off | 6 ms | `KeepaliveMs` negative selects 6 on integrated, 0 elsewhere (`keepalive_ms`) |
| Pre-warm | on | on | `PrewarmLeadUs` negative selects 3000 (`prewarm_lead_us=0` off) |
| Grey frame memory | `DeviceLocalMapped` if the device has a mappable window, else staged | `DeviceLocalMapped` (unified) | `PipelinePlan::GreyDirectWrite`; staging fallback `m_UploadStaging` |
| Workgroups | 1D 256, 2D 16x16 (RX 9060 XT) | 1D 128, 2D 8x8 (Mali) | from device limits in `Context.cpp`; `wg`, `wg2d`, `max_invocations` |

The other forks are not device-class dependent: the retry path, the transfer-queue upload and host-pointer and dma-buf
import (`ImportHostFrame`, `ImportDmaBufFrame`, with `decimate_yuyv` reading the luma of a YUYV frame) depend on API
use or on extensions.

### 4.2 The two shader families

With `storageBuffer8BitAccess` the decimated and thresholded images are one byte per pixel and the `_u8` shaders read them
as bytes or as words. Without it they are 4 bytes per pixel in the plain shaders, and the following are unavailable: the
adaptive floor, the fused threshold, sparse labelling, count runs, `uf_merge_x4` and the aliasing of the decimated image
at decimation 1. The 32-bit family is therefore a different pipeline, not only a different encoding; detections can
differ on noisy frames because the contrast floor is the fixed one. Both test devices have 8-bit storage; the 32-bit
family is exercised only through `force_no_8bit`.

## 5. Memory, buffers and ingest

`vk::MemoryKind` (`vk/Buffer.h`) names where a buffer lives. `GpuDetector::CreateBuffers` uses:

| Buffer | Kind | Size |
| --- | --- | --- |
| `m_GreyBuffer` | `DeviceLocalMapped` (written by the host directly); `m_UploadStaging` (`HostVisible`) only when the device-local memory is not host-visible | width x height bytes, rounded to words |
| `m_CounterStaging` | `HostVisibleCached` | 64 bytes (seven 4-byte counter slots: the labelling flag, boundary count, selected count, point count, raw blobs, hash drops, oversized sort blobs) |
| `m_SelectedExtentsBuffer`, `m_LineFitPointsBuffer` | `HostVisibleCached` (read in place by the host) | `MaxBlobs` x 32 bytes; `m_IpointCapacity` x 8 bytes |
| `m_ReadbackStaging` | `HostVisibleCached`, grows on demand | used only by the unfused flow when a payload buffer is not host-visible |
| decimated, thresholded images | `DeviceLocal` | 1 byte per pixel with 8-bit storage, else 4 |
| `m_ParentBuffer`, `m_BlobSizeBuffer` | `DeviceLocal` | 4 bytes per decimated pixel each |
| boundary points, keys, hash table, extents, indices, scratch | `DeviceLocal` | `m_QbpCapacity` x 4 and x 8, hash table 4 bytes per slot, `IPoint` 12 bytes per point |
| indirect-argument buffers | `DeviceLocal` with the indirect usage | 12 to 36 bytes |
| completion flag | `DeviceCoherentHost` (else `HostVisible`) | one word |

`GpuDetector::DescribeSizing()` reports the total. Frames must be tightly packed; a stride is supported in the CPU stages
(`Image`) but not in the GPU upload or the tracking crops.

Ingest paths: `Detect(pGreyFrame)` copies into `m_GreyBuffer` (or staging, or the transfer lane); `ImportHostFrame` registers
host memory aligned to `MinHostPointerAlignment` so the GPU reads it in place (the pointer is the key later passed to
`Detect`); `ImportDmaBufFrame` does the same with a dma-buf descriptor, optionally a YUYV frame.

## 6. CPU tail

### 6.1 QuadDecode (`gpu/QuadDecode.cpp`)

`QuadDecode::Decode(LineFitPoints)` groups the points into per-blob spans (sorted by blob index and angle) and fits each
blob in parallel on the worker pool; results are collected in span order so the output does not depend on thread
scheduling.

- **DP seeding (`FitMethod = kDp`, the default).** Four corner seeds from the two mutually farthest points and the
  point of maximum perpendicular deviation on each arc; each segment's line is fitted from its float32 centred moments. If a
  segment exceeds `MaxLineFitMse` (10) the blob falls back to **peaks** (`kPeaks`): windowed line-fit error, a 7-tap
  Gaussian filter, peak detection and a combinatorial search over the 10 best peaks. The setting `quadfit=peaks`
  forces peaks. Both paths run in float32 (`gpu/QuadFitF32.cpp`): centred moments in eight fixed float lanes, parallel-axis merges of the arcs between peaks, and a chunked windowed error. The hull fit (per-side support vote and band moments) and `HasOutliers` also run in float32; the hull geometry is shared and exact: the convex hull is taken over the lowest and highest point of each column (no sort), the farthest vertex and the Douglas-Peucker simplification use integer distances, and the edge choice memoises its corner tests.
- **`UpdateFitQuad`** refits the four lines, intersects neighbours (rejects a determinant below 0.001), checks the area
  (at least `0.95 * max(3, TagWidth / Decimation)^2`), convexity and winding (`CosCriticalRad` 0.98), and scales the corners
  to full resolution.
- **Hull quad (opt-in `HullQuad`).** For a blob with no valid quad, or whose quad leaves more than 2% of its
  points farther than 2 decimated pixels from every side, and that passes `WorthHullFit` (points, extent of at least 20 decimated
  pixels, aspect), `FindHullEdges` takes the convex hull, Douglas-Peucker and the four long edges; then `FitJobSide` finds per side
  the line of greatest support. At most 6 blobs are tried per frame (`kMaxHullAttempts`, the largest first); the edges are found in
  one parallel pass over the blobs and the lines in another over all their sides. It exists for tags with a partly covered border.
- **Small-tag rescue (opt-in `SmallTagRescue`, decimation above 1).** The GPU lowers `MinClusterPixels`
  to 8 and the contrast floor to at least 8; `QuadDecode` turns blobs with no quad, a mean gradient of at least 60 and a
  box up to 40 px into `DetectedQuad::Coarse` boxes (merged within 8 px, at most 64, dropped if inside a fitted quad), scores
  boxes and small undecoded quads by distance from a 14 px side, and lets only the best 4 per frame (`kMaxRescueRefits`)
  reach the refit in `TagDecoder`. `GpuDetector`, `QuadDecode` and `TagDecoder` all read `SmallTagRescue`.

### 6.2 TagDecoder candidate steps (`TagDecoder.cpp`)

`TagDecoder::Decode(Quads, GreyImage, ReversedBorder)` builds a `DecodeEnv` once (switches, the first family's border width,
the third-bit index), runs `ProcessCandidate` for every quad in parallel, merges the per-quad lists in quad order,
then `own::Reconcile` and `own::SortById` (stable: equal ids keep reconcile's order). `RunSteps` runs these steps:

| Step | What | Default | Option |
| --- | --- | --- | --- |
| `NormaliseCandidate` | a coarse box is refitted by `FitSmallQuad` (Otsu, largest dark component, minimum-area rectangle of its hull); without the rescue it is dropped | n/a | `SmallTagRescue` |
| `MarginGateRejects` | skip quads whose unrefined decision margin is below `ProbeMargin` grey levels; with one family only | off (0) | `ProbeMargin` |
| `PreRefineRejects` | reject quads whose border is not mostly dark (fewer than 22/28 of its cells darker than the midpoint) or whose payload has fewer white cells than any code (less two cells of correction), on the unrefined quad, and only if the inner W cells fail too; kept: coarse boxes, quads under 1.5 px per cell, quads the small rescue would refit | on | none |
| `RefineCandidate` | edge refinement (section 6.3) | on | `RefineEdges` (`TagDecoderConfig::RefineQuadEdges`) |
| `DecodeCandidate` | sample the cells through the homography, look the code up | n/a | none |
| `TryInnerSquare` | if undecoded and the inner W cells of the (W+2)-cell outline (a grey quiet zone) decode unrefined, refine that inner quad and decode it | on | none |
| `TrySideOneOut` | refit a side whose border cells read white one cell further in; keep it if the same id decodes with a darker border | on | none |
| `TryThirdBit` | accept a third corrected bit when the three wrong cells touch (`MatchThreeTouchingBits`), families with minimum distance 9 or more | on | none |
| `TrySmallRescue` | refit an undecoded small quad (side up to 40 px, gradient at least 60) from the full-resolution image, then decode | off | `SmallTagRescue` |
| `ApplyFamilyLimits` | drop detections that needed more corrected bits than the family tolerates (`MaxCorrectedBits`), except the third-bit match | on | none |
| `PolishFound` | whole-tag photometric refit of each detection (section 6.4) | off | `Polish` |

Grey margin, side-one-out, third bit and the margin gate read the first family only; the pre-refine checks run only with
exactly one family. A single border polarity per run (`ReversedBorder`) applies to every family.

### 6.3 RefineEdges (`RefineEdges.cpp`)

`RefineEdges` runs the profile fit. Upstream's gradient search in double precision is only the fallback when the first
profile pass fails (more than 96 taps, or a degenerate side fit).

The profile fit (`RefineEdgesProfile`) first tries `PixelPass`, which needs no interpolation: a profile per pixel row
or column crossing the side (at most 512), up to 4 px or 0.45 cell either side; the edge is the centre of mass of the differences
between neighbouring pixels. Cells of 6 px or more are smoothed over three rows. When more than 10% of the profiles touch a
window end, or the mean ramp is wider than 0.6 cell, the quad is taken as blurred, is left as it was and gets the bilinear passes.

The bilinear passes (`ProfilePass`): along each side a profile of bilinear taps (0.25 px apart, from
`decimation + 1` px either side) is taken every 1.5 px; the edge is the centre of mass of the gradient lobe around the
strongest step; a strength-weighted total-least-squares line is fitted through the points (`FitSide`). The refinements are:
outlier drop, coarse-to-fine passes (narrower windows, up to three), halfway-crossing placement for ramps wider than 0.6 cell,
clip bias (`ClipBias`, `GrowQuad`; only when the payload's own edges have moved too, `PayloadShrink`) and the level pass
(`LevelPass`) which, when more than 25% of the first-pass profiles touch a window end (a blurred quad), refits each side from
half a cell outside to half a cell inside at the mid grey level.
The inner loops are vector code (SSE2 or NEON, both baseline, with a scalar form as reference): `LobeKernels.h` for `PixelPass` and
`TapKernels.h` (`SampleLine`, `GradientPeak`) for everything sampled between pixels.

### 6.4 PolishFit (opt-in)

`PolishDetection` (`PolishFit.cpp`) refits a decoded tag's homography to every cell edge of its known code: Gaussian blur per
axis, fitted black, white and outside levels, clipping, optional motion blur segment, Gauss-Newton with a 16-column normal
system, in float. The working set is capped (`kMaxFitPixels`, 8000 pixels); a larger tag keeps its profile fit unless it is
blurred or clipped. It runs after decode on decoded tags only. Its tuning values are constants in `PolishFit.cpp`.

The inner loops use a four-lane vector type `V4` (SSE2, AArch64 NEON or plain C++). `BuildFit` clips each image row to the tag and
puts first the "plain" pixels, whose window holds at most one cell boundary per axis; `PlainModel` evaluates those four at a time.
`ModelPass` handles larger windows and motion blur (four taps at a time). `Evaluate` works in blocks of 128 pixels, so that the
model, the weights and the normal equations of a block stay in the L1 cache.

With `DetectorOptions::GpuPolish`, `GpuPolisher` (`gpu/GpuPolisher.cpp`, `shaders/polish.comp`) fits part of the tags of a crowded frame on the GPU, one
workgroup per tag, from the frame's mapped buffer. `PreparePolish` keeps tags with small cells or wide blur on the CPU, and `FinishPolish` hands back
results that turn out to need the CPU's larger windows. The tags go out in two batches while the CPU decodes and polishes the rest; the GPU's share
follows the time the CPU waited for it in the last frame. It needs unified memory, subgroups of at least 16 and mode `kSync`. The shader sorts a tag's pixels by whether
their classes change along u, v or both, as the CPU does, and sums the normal equations as 4 by 4 tiles, each subgroup taking an equal share. `GpuRefiner`
(`DetectorOptions::GpuRefine`) does the same for corner refinement. Both are submissions of their own, because the quads they work on come from
the CPU's fit after the detection submission.

### 6.5 Decode, families and reconcile (`OwnDecode.cpp`, `Family.cpp`)

`own::Decoder` samples a quad against every family of its border polarity: a homography solved by Gaussian elimination, a
grid of cell samples with a sharpening kernel (`TagDecoderConfig::DecodeSharpening`, 0.25) and a grey model fitted from
the border, the decision margin, then a code lookup through a four-block index that returns the lowest code within
`MaxHamming` (default 2, 0 to 3) over the first rotation that has one. `own::Reconcile` removes the lesser of two
overlapping detections of one tag. The families (`Family::ByName`: `tag36h11`, `tag25h9`, `tag16h5`, `tagCircle21h7`,
`tagCircle49h12`, `tagStandard41h12`, `tagStandard52h13`, `tagCustom48h12`) are generated into `src/families/*.cpp` by
`tools/gen_families.py`; a decoder takes at most 8 families, at most 32 cells wide and 63 bits, else `Decode()` throws
`std::invalid_argument`. The code derives from AprilRobotics' `apriltag` v3.4.5 (BSD-2-Clause, see `NOTICE`) and is checked
bit for bit against the results recorded from upstream (section 10).

### 6.6 Shared helpers

`Geometry.h` (namespace `geom`): bilinear sampling, side sampler taps, line and corner intersection, homography
projection, 3x3 inverse and Gaussian solve, monotone-chain hull, side and bounds helpers. `BorderSample.cpp` reads the
border and quiet-ring grey levels from a homography. `SmallQuad.cpp` is the rescue refit. These are deliberately not
shared with the float32 moment arithmetic of `QuadFitF32` (`FitLine`) or the float inner loops of `PolishFit`, whose
rounding they would change.

## 7. Composites and pose

### 7.1 FramePipeline

`FramePipeline(Detector, QuadDecoder, DecodeStage)` overlaps the GPU pass of frame N with the CPU tail of frame N-1: each
slot owns a thread that runs `GpuDetector::Detect`; `Push` hands over a frame and decodes the one before it on the caller's
thread. Results arrive one `Push` late (two with a second `GpuDetector` that has its own `vk::Lane`, which doubles the device
memory). The line-fit records are copied out of the in-place view before the next `Detect`. Each `Flush()` finishes the oldest
frame in flight. The frame buffer must stay valid until as many further calls as the pipeline is deep have returned; `Detector` gives strided and
`DetectCopy` frames a buffer that no frame in flight reads (`InUse`).

### 7.2 TrackingDetector (opt-in)

`TrackingDetector(Ctx, DecoderConfig, Config, Tracking)` owns a `GpuDetector`, a `QuadDecode` and
decoders. With `TrackingConfig::Enabled` (`Mode::kTracking`, default off), `Detect` runs the full GPU pipeline on a
keyframe and, on the frames between (up to `KeyframeInterval` = 8 consecutive), re-detects the previous frame's tags on
the CPU alone: the corners are predicted by constant velocity and fed through `TagDecoder` (refine and decode, up to
`MaxIterations` = 3 until they move less than `ConvergePx`); a track is accepted if the same id decodes with a margin of
at least `MinMargin` (10) and 0.3 of its previous margin, its centre moved at most half a side and its side changed at
most 1.4x. A failure sends the frame to the full detector and backs off (`m_Skip`). New tags appear only on full frames.
`TrackingConfig::Async` (`DetectorOptions::TrackingAsync`) instead runs the full detector on a background thread while
tracked frames return at the tracked cost; background results join as tentative tracks, measured on the current frame from a
box-decimated start (`CoarseStart`) before they are reported, and a lost track stays out of the output until the background
finds it again. Tracked frames never reach `GpuDetector::Detect`, so the detector calls `NoteFrame()` and
`ExpectGpuFrame()` to keep the pre-warm's cadence (section 8.3). Not thread-safe: call `Detect` from one thread.

### 7.3 MultiLevelDetector

`MultiLevelDetector(Ctx, Base, Levels)` runs a `GpuDetector` and `QuadDecode` per `LevelSpec` (decimation, box or copy,
minimum and maximum tag side in pixels), coarsest first, and merges their quads: a quad of a finer level is dropped if
its centre is within a third of a side and its side within a quarter of one already taken (`SameTag`). It returns quads, not
detections. It is kept as a class; measured slower than decimation 2 (`DECISIONS.md`).

### 7.4 PoseEstimator and PoseSolver

`PoseEstimator(Intrinsics, TagSize)` is public (`Pose.h`). It undistorts the corners if the camera has lens distortion, solves, and ranks the two
solutions (`RankPoses`: smaller error first, solution 1 on a tie, ambiguity = smaller error / larger error, 1 when both are zero).

- Undistortion inverts OpenCV's standard model with a damped Newton iteration. It refuses corners beyond the radius where the model folds over.
- With distortion, or given only corners, the seed homography is computed from the (undistorted) corners. Otherwise the detection's own is used.
- Every loop has a fixed limit, so no input can make it hang.

`PoseSolver` (internal) is the pinhole solver behind it: homography seed, orthogonal iteration and the planar-ambiguity second minimum, in
fixed-size arithmetic, ported from libapriltag's `apriltag_pose.c`. Iteration stops early at relative change 1e-8 (0 restores the full 50
iterations). `EstimatePoses` runs a frame's detections in parallel on the detector's pool.

## 8. Threading, keep-alive and pre-warm

### 8.1 One worker pool

`WorkerPool` (`common/WorkerPool.cpp`) is a persistent pool; work is handed out by an atomic index and the caller drains
batches too. `ParallelFor(Count, fn(i, Slot))` returns when all items are done; `Slot` indexes per-thread scratch. Once every
item is claimed the caller withdraws the places no worker has taken, so it never waits for a worker that has yet to wake. The
pool is shared by `std::shared_ptr` among stages that run one after another: `MakeWorkerPool(Config)` builds it and passes it
to `QuadDecode`, `TagDecoder` and `EstimatePoses` (`TrackingDetector` and `MultiLevelDetector` do this internally). A call from
inside the pool's own task throws `std::logic_error`; calls from two threads serialise. The
asynchronous tracking background gives its quad fit and decoder pools of their own, because the tracked frame and the
background run concurrently. Thread count: a non-zero `CpuThreads`, else the hardware count, or on a CPU with unequal core
capacities (Linux `/sys/devices/system/cpu/cpu*/cpu_capacity`) the number of the highest-capacity cores. There the workers are
pinned to those cores (`DetectorOptions::PinToBigCores`, default on; the background tracking decoder never pins). There is no
spinning, no inline batches and no process-wide pool registry. The pool is used by the CPU tail and pose only; the GPU and
the driver threads are separate.

### 8.2 The Vulkan lanes

`vk::Context` creates the device, the compute queue(s) and a pipeline cache; a `vk::Lane` is one queue's submission state
(a command pool, a ring of command buffers and their fences) and is used by one thread at a time. A detector on a device it opened submits through `vk::Context::GetDefaultLane()`; a detector on a shared `Device` always creates its own lane, `CreateLane(StreamSlot(Stream))`, in every mode (sync, pipelined, tracking, multi-level), so detectors on different threads never share a command pool or ring. `ContextOptions::ExpectedStreams`
and `Context::StreamSlot` spread several streams over two compute families where the device has them (discrete only; one
shared queue is faster on the Mali). `CreateSiblingLane` gives the pre-warm helper its own lane on the same queue.

### 8.3 Keep-alive and pre-warm (`gpu/KeepAlive.cpp`)

A GPU idle for a few milliseconds is slow to start the next frame. `KeepAlive` is a thread that submits one-thread
dispatches (`keepalive.comp`) on its own lane: periodically every `KeepaliveMs` while frames arrive (stops 100 ms after the
last `Touch`; default 6 ms on integrated GPUs, off elsewhere), and predictively, a burst of `kPrewarmBurst` (2) dispatches
`PrewarmLeadUs` (3000) before the next frame is due, armed only when the last four or more inter-frame intervals are within 25% of
their median and the median is below 200 ms. `Detect()` calls `Touch`; `Prewarm()` submits a burst at once (for an
application that knows a frame is coming). On Windows the wait uses a high-resolution waitable timer.

## 9. Options, public API and build

### 9.1 The options registry

The seven environment variables, the three platform variables the cache directory reads and the 32 internal settings are
rows of `OptionTable()` in `common/Options.cpp` (42 rows) with type, default text, category (environment, platform,
internal), precedence and the configuration field it overrides. `Options::Current()` returns the environment variables with
the overrides applied. `Options::Override(name, value)` sets a row for the whole process; the tests and `vk_eval --set` use
it for the internal settings, which are never read from the environment. A detector or context takes one copy at
construction. A set value overrides the configuration field, except for switches that can only enable or only disable, and
rows with no field. Using an unregistered name throws. When a device context is created, one line on stderr names the
`APRILTAG_VK_*` and `APRILTAG_CPU_*` variables in the environment that are not registered. The reference table is generated
(`vk_eval --list-options`) into `PERFORMANCE.md` section 2; the `options_lint` test fails on a `getenv` elsewhere in the
library, on an unregistered variable name in the sources, or if the table drifts.

### 9.2 The public interface (`include/vkapriltag/`)

Only these headers are installed (`deps_lint` enforces it, and that they include no Vulkan header):

| Header | Contents |
| --- | --- |
| `Detector.h` | `Detector` (pimpl; `Detect`, `DetectCopy`, `Flush`, `ImportHostFrame`, `ImportDmaBufFrame`, `Reset`, `Describe`), `DetectorOptions`, `Mode`, `Toggle`, `Level`, `Result`, `Timing`, `Device` (`Create`, `List`), `DeviceInfo`, `DeviceType`, `DeviceOptions` |
| `Detection.h` | `Detection` (`pFamily`, `Id`, `Hamming`, `DecisionMargin`, `H[9]`, centre `c`, corners `p`), `DetectionList` |
| `Family.h` | `Family` (`ByName`, `All`) |
| `Error.h` | `Error`, `ErrorCode` |
| `Pose.h` | `PoseEstimator`, `TagPoseEstimate`, `TagPose`, `CameraIntrinsics`, `LensDistortion` |
| `Version.h` | `VKAPRILTAG_VERSION_*` (2.0.0; CMake checks it against the project version) |

The stages (`GpuDetector`, `QuadDecode`, `TagDecoder`, `FramePipeline`, `TrackingDetector`, `MultiLevelDetector`, `PoseSolver`,
the Vulkan layer in `vk/`, `common/`) live in `library/src/internal/vkapriltag/`. They are not installed; in-tree tools and tests
reach them through the `vkapriltag::internal` target. `facade_test` and the installed-package consumer link only
`vkapriltag::vkapriltag`.

The corner order of a `Detection` is the order the decode reports. A `Result` is owned by the `Detector` and valid until the next
call; the Python binding returns copies.

### 9.3 The per-frame call sequence

```cpp
vkat::DetectorOptions Options;
Options.Width = Width;  Options.Height = Height;
vkat::Detector TagDetector(Options);                          // family names, decimation, mode, features and pose are options
const vkat::Result &FrameResult = TagDetector.Detect(pGrey);  // detections, poses (when Options.TagSize > 0), timing
```

`Detector::Impl` (`src/Detector.cpp`) composes the internal stages by mode:

| Mode | Stages |
| --- | --- |
| `kSync` | `GpuDetector` then `QuadDecode` then `TagDecoder` |
| `kPipelined`, depth 1 or 2 | `FramePipeline` over the same three (depth 2 gives the second `GpuDetector` its own `Lane` on the same queue: a lane is used by one thread at a time) |
| `kTracking` (keyframe or `TrackingAsync`) | `TrackingDetector` |
| `Levels` set (kSync only) | `MultiLevelDetector` then `TagDecoder` |

One `WorkerPool` serves the quad fit, the decode and the pose estimator. `PoseEstimator` runs on the result when `TagSize` is positive.
Combinations the stages cannot do (levels with tracking or pipelining, families of different border width) throw
`Error(ErrorCode::kUnsupported)`. Internal `DeviceError` and `UnsupportedError` (`common/Errors.h`) become `kDevice` and
`kUnsupported`, `std::invalid_argument` becomes `kInvalidArgument` and anything else `kRuntime`. The candidate filters `MinWhiteBlackDiff` (block contrast, at most 255), `MinClusterPixels` (raised to 2),
`MinTagPixels` (a level's own non-zero value wins for that level) and `ProbeMargin` (finite, not negative) reach `DetectorConfig` and the
`TagDecoder` of every mode, and small-tag rescue still adjusts the first two on top
(`ProbeMargin` drops a candidate whose unrefined margin is below it, only with edge refinement and one family).
`DetectorOptions::Stream` picks a queue of a shared `Device`; a device with fewer queues than
streams shares its first queue.

### 9.4 Build and dependencies

CMake 3.16, C++20, Vulkan headers and loader, `glslangValidator` (the integer dot product shader needs glslang 15.2 or later;
`VKAPRILTAG_DOT_SHADER=AUTO|ON|OFF`). A default configure fetches nothing and needs no C compiler. Options: `VKAPRILTAG_BUILD_APPS`,
`VKAPRILTAG_BUILD_TOOLS`, `VKAPRILTAG_BUILD_TESTS` (default on), `VKAPRILTAG_EMBED_SHADERS` (SPIR-V compiled into the library, default
on), `VKAPRILTAG_UPSTREAM_VALIDATION` (default off: fetches stock libapriltag v3.4.5 into `tools/upstream` for the reference tools;
excluded from `all`, install and packages) and `VKAPRILTAG_REGEN_VECTORS` (also patches it to rewrite the decode test vectors).
Compiler tuning (`cmake/BuildTuning.cmake`), all off by default so the default build is portable and bit-identical: `VKAPRILTAG_LTO`
(`-flto -ffat-lto-objects`; MSVC `/GL` `/LTCG`, which ties consumers of the installed `.lib` to the same MSVC version),
`VKAPRILTAG_TUNE` (flags such as `-mcpu=cortex-a76`, `-march=x86-64-v3`, `/arch:AVX2`; the binary then needs that CPU, so never for the generic `.deb`),
`VKAPRILTAG_CODEGEN` (extra flags) and `VKAPRILTAG_PGO=GENERATE|USE` (`VKAPRILTAG_PGO_DIR`; train with `tools/pgo/train.sh`; GCC needs the same build directory for both steps).
Measured: `/arch:AVX2` is the only measurable gain (desktop cpu part -9% to -17%, pipeline 0 to -5%); the Pi gains under 1%.
`find_package(vkapriltag)` needs only Vulkan and Threads. `.github/workflows/release.yml` builds the `.deb` packages (glslang 16.2.0)
and checks they contain the dot product shader and nothing from upstream; `vkapriltag-parity.yml` runs the default `ctest` on
lavapipe, then the upstream parity gate.

## 10. Tests

`ctest --test-dir <build> --output-on-failure` (`tests/CMakeLists.txt`):

| Test | What it checks | Needs a GPU |
| --- | --- | --- |
| `unit_decode`, `unit_geometry`, `unit_geom`, `unit_edges`, `unit_quadfit`, `unit_quadfit32`, `unit_options`, `unit_steps`, `unit_pool`, `unit_decimate`, `unit_threshold`, `unit_polish`, `unit_kernels` | `tests/unit_tests.cpp` groups: third-bit matching and error connectivity; helper known values; edge locators on rendered squares; quad fit on rasterised rings (dp and peaks); registry parsing and overrides; the candidate steps; the worker pool contract; CPU decimation, thresholding, polish and the vector kernels | no |
| `own_decode_random`, `own_decode_reconcile`, `own_decode_corpus`, `families_match_upstream` | the decode bit for bit against upstream's results recorded in `tests/own_decode_vectors.bin` (3120 random and 2974 corpus quads, 2500 reconcile sets, family table hashes) | no |
| `own_decode_comparison_can_fail` | the comparison fails when the decode is sabotaged (`WILL_FAIL`) | no |
| `golden_detections` | `tests/golden_test.py`: `vk_eval` over the committed subset (`tests/corpus`, 10 scenarios x 5 frames, 640x480 PNG) in four profiles (`tests/profiles.json`: d1, d2, `rescue-hull`, `polish`) against `tests/golden/<profile>/`: same ids and Hamming distances per frame, corners within 0.02 px, at most 2 differing frames per profile | yes |
| `golden_detections_*` | the same profiles with `bit_runs=0`, with `sort_counting=0`, through `vk_eval --facade`, and with GPU refinement and polish (`_gpu_options`, `_gpu_options_facade`) | yes |
| `gpu_trace_*` | `tests/gpu_trace_test.cpp`: the recorded GPU work of the first frame (every dispatch with its grid or indirect offset and a hash of its push constants, barriers, fills, copies, submits) per device and profile, compared with `tests/gpu_trace/<device>/<profile>.txt` (RX 9060 XT and Mali-G610 committed; other devices skip). `GPU_TRACE_UPDATE=1 ctest -R gpu_trace` rewrites them | yes |
| `facade_*` | `tests/facade_test.cpp`: every mode, pose, strided input, a shared device and the errors; `facade_gpu_*` repeats several groups with GPU refinement and polish | yes |
| `swig_python` | `bindings/swig/swig_test.py` (when built with `VKAPRILTAG_BUILD_SWIG=ON`): a corpus frame through the Python module, numpy and bytes input, stride, pose, pipelined mode and the exceptions | yes |
| `unit_plan` | `tests/unit_tests.cpp` group `plan`: the resolved `PipelinePlan` of a discrete and an integrated device class under variations against `tests/plan/<class>.txt`, and the stage table's consistency | no |
| `style_lint` | `tests/style_lint.py`: function comments, names and British spelling (section 12) | no |
| `options_lint` | the environment is read through the registry only, and `PERFORMANCE.md`'s table equals `vk_eval --list-options` (needs `vk_eval` built) | no |
| `deps_lint` | no upstream types or includes outside the validation files, `VKAPRILTAG_UPSTREAM_VALIDATION` defaults off | no |
| `installed_package_consumer` | installs to a temporary prefix, checks nothing from upstream is in it, builds a `find_package(vkapriltag)` consumer and runs it on a corpus frame (id 316) | yes |

Regenerate the goldens after an intended behaviour change, from a build of that change:
`python tests/golden_test.py --vk-eval <build>/tools/vk_eval --update`. Regenerate the decode vectors with
`-DVKAPRILTAG_UPSTREAM_VALIDATION=ON -DVKAPRILTAG_REGEN_VECTORS=ON` in a separate build directory
(`tools/upstream/gen_decode_vectors.cpp`). Regenerate the options table with `vk_eval --list-options` between the
`options:begin`/`end` markers of `PERFORMANCE.md`. Score a corpus with `tools/eval.sh` and the harness described in
`PERFORMANCE.md` section 5. The optional validation tools (`apriltag_vulkan_validate`, `apriltag_pose_validate`,
`apriltag_pose_e2e_validate`, `apriltag_synth_ground_truth`, `vk_eval --ref`) need `-DVKAPRILTAG_UPSTREAM_VALIDATION=ON`.
`tools/check_links.py` checks every relative link in the Markdown files.

## 11. Invariants and gotchas

- **What is deterministic.** The CPU tail is deterministic for equal input: candidates are decoded in parallel but merged in quad order
  and ordered by id with a stable sort, so thread count does not change the output. The GPU front end is not bit-stable: boundary
  points are appended with an atomic counter, so run to run a marginal detection can differ by one dump line and corners by about
  1e-3 px (observed in every A/B of 2026-11, also base against base); ids and Hamming distances do not change in practice. This is why
  the golden test has a tolerance and a noise allowance and why dumps cannot be required to be byte-identical across runs.
- **Async tracking is not reproducible.** Which frame a background result lands on depends on thread timing, so recall of
  `TrackingConfig::Async` is bimodal on some sequences (for example 84% or 95% on the same input, `track_eval`); `full` and `key`
  modes are reproducible.
- **Floating point.** `QuadDecode.cpp` and `OwnDecode.cpp` are compiled with `-ffp-contract=off` on GCC and Clang, so their results do not
  depend on which multiply-adds a compiler fuses; MSVC does not fuse by default. The other CPU files (`RefineEdges.cpp`, `PolishFit.cpp`)
  are not pinned. `own_decode_*` passed on aarch64 with GCC.
- **One border polarity per run**, one decimation per detector (a specialisation constant), width and height divisible by the decimation,
  tightly packed frames, and the decoded image for `TagDecoder` must be the same full-resolution frame the GPU saw.
- **The unrefined paths read the first family only** (section 6.2): a multi-family detector gets fewer of the early rejects.
- **Labelling connectivity.** `uf_init_scan` and `uf_merge` join left and down neighbours, so white regions are 4-connected; upstream
  unions white diagonally. The corpus agrees tag for tag; no one has measured the difference
  on adversarial images.
- **Sparse and dense paths give the same detections** (golden set with `sparse=0`), as do the other fallbacks on the golden set; the 32-bit
  shader family can differ on noisy frames (section 4.2).
- **Environment variables are read at construction.** Change nothing in the environment after creating the detector.
- **Large frames.** `2 * (Width / Decimation)` must be at most 16383 (packed point coordinates); `MaxRawBlobs` at most 2^22.

## 12. Code style

| Kind | Name |
| --- | --- |
| Namespace | `vkat`; nested ones `vk`, `own`, `geom` |
| Types, functions, methods | Pascal case. A method that only returns a member has `Get` (`GetWidth()`), or `Is` for a yes or no |
| Public data members, locals, parameters | Pascal case (`Decimation`) |
| Private and protected members | `m_` + Pascal case (`m_LastTouchNs`) |
| Global and thread-local variables | `g_` + Pascal case |
| Static locals and static data members | `s_` + Pascal case |
| Pointers, raw or smart | `p` after the scope prefix (`pDetector`, `m_pPool`); references and function pointers have none |
| Constants and enum values | `k` + Pascal case (`kMaxHullAttempts`) |
| Macros | `UPPER_CASE` |
| Shaders | globals and `shared` variables `g_` + Pascal case; block members, struct fields, functions and locals Pascal case |

Loop counters and formula symbols stay short (`i`, `x0`, `H`, `Mxx`). Names that come from outside (C++ standard names,
Vulkan, SWIG, libapriltag, the operating system) are kept. Text is in British English.

Every function has a comment above it: what it does, then one line per parameter. Comment the declaration if there is
one. For example:

```cpp
// Restricts a value to a range.
// Value: what to restrict.
// Low: the smallest result.
// High: the largest result.
int Clamp(int Value, int Low, int High);
```

`python tests/style_lint.py` (the `style_lint` test) checks the comments, snake_case names and American spellings of the
C++ and shader sources. It does not check the prefixes.
