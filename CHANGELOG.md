# Changelog

All notable changes to vkapriltag. The current measurements are in
[vkapriltag/PERFORMANCE.md](vkapriltag/PERFORMANCE.md), and the decision log is
[vkapriltag/DECISIONS.md](vkapriltag/DECISIONS.md).

## 2.0.0 (2026-12-25)

One `Detector` class replaces the separate stages of 1.x, and the library no longer depends on libapriltag. It is faster than 1.10 and places
corners more accurately. Code for 1.x has to be changed: the README has a guide ("Moving from 1.x").

### Since 1.10

- **One public class.** `Detector` handles synchronous, pipelined and tracking detection, several decimation levels and poses. A `Device` can be
  shared by several detectors, and `Device::List()` shows the GPUs. Failures throw `Error` with a code.
- **No libapriltag.** Building fetches nothing, and the packages need only Vulkan. The decoding step matches libapriltag's bit for bit in our
  tests.
- **Faster than 1.10.1**, median frame time at decimation 1 / 2: 1.329 / 0.833 to 0.875 / 0.516 ms on the Orange Pi 5 Plus (34% and 38% less), and
  0.372 / 0.345 to 0.296 / 0.230 ms on the RX 9060 XT (20% and 33% less).
- **More accurate.** The median worst-corner error falls from 0.018 to 0.012 px, with the same share of tags found (97.0% / 97.3%). Motion-blurred
  tags gain most.
- **Pose estimator** (`PoseEstimator`), usable without a GPU or a detector: lens distortion (OpenCV's standard model), both possible poses and how
  hard they are to tell apart.
- **Fewer surprises.** A GPU reset is reported as an error instead of "no tags", options are set in code, and only 7 environment variables are left.
- **Python bindings**, tested; Java and C# are experimental.
- **Optional, off by default:** corner polish, the small-tag rescue, the hull fit, and refinement and polish on integrated GPUs.

The sections of the four pre-releases below have the details.

### Known limits

- Tested on an ARM Mali-G610 and an AMD RX 9060 XT. NVIDIA and Intel GPUs are untested with this version.
- Lens distortion is corrected in the pose, not in the detection, and fisheye lenses are not supported.
- `ImportHostFrame` and the Java and C# bindings are experimental.

### Changed since 2.0.0-pre4

- **The source folder is `vkapriltag/`** (was `apriltags_vulkan/`). Builds from source use `cmake -S vkapriltag`; packages and include paths are
  unchanged.
- **Small-tag rescue** (`SmallTagRescue`, off by default) tries 8 candidates per frame instead of 4 and ranks them by size alone. In our test it
  found 2 to 7% more small tags in cluttered images, without new false detections, for at most 0.03 ms more on the Orange Pi 5 Plus. The same frame now always gives
  the same tags; before, a few could differ from run to run.

## 2.0.0-pre4 (2026-12-25)

New names throughout, a public pose estimator with lens distortion, and a list of the GPUs. The new names cost
nothing: the default settings find the same tags at the same speed as before them. Tested on the Orange Pi 5 Plus and the RX 9060 XT. The README has a guide for moving from an earlier pre-release.

### Changed (breaking for users of 2.0 pre-releases)

- **C++ names.** The namespace is `vkat` (was `apriltag_vulkan`). Types, functions, data members and parameters are in Pascal case. Enum values
  keep their `k` names. `c`, `p`, `H`, `R`, `t`, `fx`, `fy`, `cx`, `cy`, `h` and the methods `Detect`, `DetectCopy`, `Flush`, `Reset`,
  `Describe`, `Create`, `ByName`, `All`, `ImportHostFrame` and `ImportDmaBufFrame` are unchanged.

| Type | Old name -> new name |
| --- | --- |
| `DetectorOptions` | `width` -> `Width`, `height` -> `Height`, `families` -> `Families`, `decimation` -> `Decimation`, `mode` -> `DetectionMode`, `pipeline_depth` -> `PipelineDepth`, `tracking_async` -> `TrackingAsync`, `levels` -> `Levels`, `refine_edges` -> `RefineEdges`, `small_tag_rescue` -> `SmallTagRescue`, `hull_quad` -> `HullQuad`, `polish` -> `Polish`, `min_white_black_diff` -> `MinWhiteBlackDiff`, `min_cluster_pixels` -> `MinClusterPixels`, `min_tag_pixels` -> `MinTagPixels`, `probe_margin` -> `ProbeMargin`, `intrinsics` -> `Intrinsics`, `tag_size` -> `TagSize`, `cpu_threads` -> `CpuThreads`, `stream` -> `Stream` |
| `Level` | `decimation` -> `Decimation`, `box` -> `Box`, `min_tag_pixels` -> `MinTagPixels`, `max_tag_pixels` -> `MaxTagPixels` |
| `DeviceOptions` | `device_index` -> `DeviceIndex`, `allow_cpu_device` -> `AllowCpuDevice`, `expected_streams` -> `ExpectedStreams`, `verbose` -> `Verbose` |
| `Detector`, `Device`, `Error` | `width()` -> `GetWidth()`, `height()` -> `GetHeight()`, `impl()` -> `GetImpl()`, `code()` -> `GetCode()` |
| `Result` | `ready` -> `Ready`, `detections` -> `Detections`, `poses` -> `Poses`, `timing` -> `FrameTiming` |
| `Timing` | `gpu_ms` -> `GpuMs`, `quad_ms` -> `QuadMs`, `decode_ms` -> `DecodeMs`, `pose_ms` -> `PoseMs`, `total_ms` -> `TotalMs`, `candidates` -> `Candidates`, `submits` -> `Submits` |
| `Detection` | `family` -> `pFamily`, `id` -> `Id`, `hamming` -> `Hamming`, `decision_margin` -> `DecisionMargin` |
| `Family` | `name` -> `pName`, `ncodes` -> `NumCodes`, `codes` -> `pCodes`, `width_at_border` -> `WidthAtBorder`, `total_width` -> `TotalWidth`, `reversed_border` -> `ReversedBorder`, `nbits` -> `NumBits`, `bit_x` -> `pBitX`, `bit_y` -> `pBitY`, `max_hamming` -> `MaxHamming` |
| `TagPose` | `error` -> `Error`, `valid` -> `Valid`, `iterations` -> `Iterations` |

- **Python names** follow the C++ ones: `options.width` is `options.Width`, `result.detections` is `result.Detections`, `tag.id` is `tag.Id`.
  The accessors are renamed: `family_name()` -> `GetFamilyName()`, `centre_x()`, `centre_y()` -> `GetCentreX()`, `GetCentreY()`,
  `corner_x(i)`, `corner_y(i)` -> `GetCornerX(i)`, `GetCornerY(i)`, `homography(i)` -> `GetHomography(i)`, `rotation(i, j)` ->
  `GetRotation(i, j)`, `translation(i)` -> `GetTranslation(i)`, `detector.width()`, `height()` -> `GetWidth()`, `GetHeight()`.
- **Environment variables: 7 are read instead of 89.** A variable that is no longer read has no effect and is named in one warning line on
  stderr when a device is opened. Names below are without the `APRILTAG_VK_` prefix unless they start with `APRILTAG_`. The internal settings
  are for tests and measurements (`vk_eval --set name=value`); an application cannot set them.

| Variable | Use now |
| --- | --- |
| `ALLOW_CPU`, `DEVICE`, `PIPELINE_CACHE`, `CACHE_DIR`, `VALIDATION`, `TIMESTAMPS`, `TRACE` | unchanged |
| `SMALL_RESCUE`, `HULL_QUAD`, `POLISH` | `DetectorOptions::SmallTagRescue`, `HullQuad`, `Polish` |
| `MIN_DIFF`, `MIN_TAG_PX`, `PROBE_MARGIN` | `DetectorOptions::MinWhiteBlackDiff`, `MinTagPixels`, `ProbeMargin` |
| `TRACKING`, `TRACKING_ASYNC` | `DetectorOptions::DetectionMode = Mode::kTracking`, `TrackingAsync` |
| `APRILTAG_CPU_THREADS` | `DetectorOptions::CpuThreads` |
| `GPU_REFINE`, `GPU_POLISH`, `CPU_THRESHOLD`, `FLAG_POLL`, `APRILTAG_CPU_BIG_CORES`, `MAX_POINTS` | the new options below |
| `QUADFIT`, `BOX_DECIMATE`, `ADAPTIVE_FLOOR`, `SORT_WG`, `SORT_SPLIT`, `SORT_COUNTING`, `SORT_RANK_ALL`, `KEEPALIVE_MS`, `PREWARM_LEAD_US`, `FUSE_SUBMITS`, `UF_VERIFY`, `PRERECORD`, `CPU_DECIMATE`, `DOT`, `FUSED_THRESHOLD`, `UF_INIT_SCAN`, `COUNT_RUNS`, `BIT_RUNS`, `SPARSE`, `MERGE_X4`, `MERGE_BAND`, `LEAN_TAIL`, `WG`, `WG2D`, `FORCE_NO_8BIT`, `FORCE_NO_SUBGROUP`, `FORCE_NO_INT64_ATOMIC`, `FORCE_NO_CONDITIONAL_RENDERING`, `MAX_INVOCATIONS`, `GPU_POLISH_TAGS`, `GPU_POLISH_QUOTA` | internal setting of the same name in lower case, for example `bit_runs=0` |
| `REFINE`, `PROFILE_FEATURES`, `REFINE_ABORT` | removed: the profile refinement with all its parts |
| `GREY_MARGIN`, `SIDE_ONE_OUT`, `THIRD_BIT`, `FAMILY_LIMITS`, `BORDER_PRECHECK`, `DARK_REJECT`, `EARLY_REJECT` | removed: always on |
| `POLISH_N`, `POLISH_BLUREXTRA`, `POLISH_WINMULT`, `POLISH_MINWIN`, `POLISH_SMAXM`, `POLISH_TOL`, `POLISH_ITERS`, `POLISH_REACH`, `POLISH_DEV`, `GPU_POLISH_BATCH` | removed: fixed values |
| `TRACKING_KEYFRAME`, `TRACKING_MIN_MARGIN`, `TRACKING_CONVERGE`, `TRACKING_ITERATIONS`, `TRACKING_ASYNC_INTERVAL`, `TRACKING_ASYNC_COPY`, `TRACKING_ASYNC_DROP`, `TRACKING_ASYNC_THREADS` | removed: fixed values |
| `UF_CHUNK`, `SPIN_WAIT`, `PREWARM_BURST`, `PREWARM_GAP_US`, `PREWARM_GROUPS`, `DISPATCH_TIMES`, `PROBE_STATS`, `PROBE_CSV` | removed |

- **New `DetectorOptions` fields**, replacing variables; the defaults behave as before.

| Field | Default | Effect |
| --- | --- | --- |
| `GpuRefine` | `false` | refine part of the candidates of crowded frames on the GPU |
| `GpuPolish` | `false` | polish the tags of crowded frames on the GPU (with `Polish`) |
| `CpuThreshold` | `false` | threshold on the CPU together with the decimation |
| `PollForCompletion` | `Toggle::kAuto` | poll for the GPU's completion instead of waiting on a fence (`kAuto`, `kOff`, `kOn`) |
| `PinToBigCores` | `true` | pin CPU threads to the big cores where core capacities differ |
| `MaxBoundaryPoints` | `0` | most boundary points kept per frame, which sets most of the device memory; 0 sizes it for the worst case |

- **`Result::Poses` holds `TagPoseEstimate`** instead of `TagPose`: `Poses[i].t` is now `Poses[i].BestPose.t`. `TagPosePair`, which nothing
  returned, is gone from the public headers.

### Added

- **`PoseEstimator` is public again** (`Pose.h`). It needs only a tag's four corners, from any detector, and no GPU. It returns both possible poses
  and how hard they are to tell apart (`BestPose`, `AltPose`, `PoseAmbiguity`).
- **Lens distortion in poses** (`CameraIntrinsics::Distortion`): OpenCV's standard model with 4, 5 or 8 coefficients. Poses without distortion are
  unchanged.
- **Polish on the GPU** (`DetectorOptions::GpuPolish`, off by default): with `Polish` on, frames of 16 or more tags are polished by the GPU and the CPU
  together. For integrated GPUs with subgroups of at least 16 in mode `kSync`; elsewhere the CPU does all of it. Orange Pi 5 Plus, about 110 tags, decimation 2, four threads:
  15.5 to 8.9 ms per frame. Which tags the GPU takes depends on timing, so corners differ between runs: usually by a few ten-thousandths of
  a pixel, rarely by up to 0.04.
- **Corner refinement on the GPU** (`DetectorOptions::GpuRefine`, off by default), for crowded frames on integrated GPUs: 10 to 17% less time per
  frame with one to three CPU threads, at most 2% with four.
- **`Device::List()`** lists the GPUs that can be opened, best first, with the index for `DeviceOptions::DeviceIndex`, name, type and UUID. The sample
  app has `--list-gpus` and `--gpu`.

### Changed

- **Polish takes four steps instead of six**, with the same accuracy: 17.6 to 15.5 ms on the frames above.
- **Polish finds its starting blur in half the time**, with vector code.

### Fixed

- `APRILTAG_VK_TRACE` works in every program that uses `Detector`; only `vk_eval` read it before.
- An exception while the CPU works during a GPU submission no longer lets the next frame reuse a fence that is still in use.

### Tests

- `style_lint` checks function comments, names and British spelling in the sources.
- `facade_gpu_*` run the detector tests with refinement and polish on the GPU.
- The GPU trace tests turn prewarming off, whose submissions appeared in the trace now and then. The RX 9060 XT passes all tests again, and its
  traces are up to date.

## 2.0.0-pre3 (2026-12-23)

Tested on the Orange Pi 5 Plus. The RX 9060 XT has not been tested since 2.0.0-pre2.

### Fixed

- **A hung GPU was reported as "no tags".** Some drivers signal the fence of work that a reset has dropped, and the counters then read as zero or as
  the previous frame's. A frame the GPU did not finish is now a device error (`kDevice`).
- **The 8-bit shaders used `shaderInt8` without enabling it.** It is now enabled; devices without it use the 32-bit shaders.
- **Pipelined mode with a stride decoded frames on the wrong pixels.** Every strided frame was packed into one buffer, which the next call
  overwrote while the frame was still in flight; the buffer was also freed before the pipeline when the detector was destroyed. Each frame in
  flight now has its own buffer.
- **Pipelined mode from Python and the other bindings could read a freed frame.** The bindings now use the new `Detector::DetectCopy`, which copies
  the frame in the modes that keep reading it. `Detector.h` states how long `Detect` needs the frame.
- **Imported YUYV frames** (`ImportDmaBufFrame` with `yuyv`) were decoded as if they were greyscale. The CPU stages now read their luma. Mode
  `kTracking` rejects them with `kUnsupported`.
- **Error codes match their documentation.** Vulkan and driver failures are `kDevice` (they were `kRuntime`); a frame size that does not suit the
  decimation and a device index out of range are `kInvalidArgument`; an import the device cannot do is `kUnsupported`.
- **`polish` works in mode `kTracking`**, where it was ignored.
- **`Flush()`** returns an empty result, not the previous detections, when no frame is in flight. It returns the oldest frame in flight, so
  `pipeline_depth` 2 needs two calls to drain; `Detector.h` now says so.
- A stride below the width, and an imported buffer smaller than the frame, are rejected with `kInvalidArgument`.
- **Corners were up to 0.3 px too far out on clean, high-contrast tags whose border is not exactly one cell wide.** The correction for clipped
  exposure judged from the border alone. It now also needs the payload's edges to have moved. On a third of the ICRA 2020 images the median
  worst-corner error falls from 0.31 to 0.02 px (random) and from 0.26 to 0.02 px (rotation).
- **Crash on Arm when a candidate quad lay far outside the image**: the bounds check of the corner refinement overflowed.
- The barrier before the host reads the results also covers shader writes.
- **A detector could hang for ever in its CPU part.** With a batch smaller than the worker pool, the caller waited for a helper thread whose
  wake-up had been lost. It now withdraws the places that no helper has taken once all items are handed out. Present since 2.0.0-pre1.

### Changed

- **Faster polish**: 17 to 25% less time in the polish step on the Orange Pi 5 Plus. The same tags are found with the same accuracy; about 1% of the
  polished tags move by more than 0.02 px. The hull fallback costs 35 to 45% less on frames with many tags.
- **Faster labelling on integrated GPUs**: the labelling tables hold the runs in use side by side instead of one entry per pixel. Orange Pi 5
  Plus, total per frame: 2448x2048 images of about 100 tags 7.5% less at decimation 2 and 13.4% less at decimation 1, VGA and 1280x720 2 to 5%
  less. The detections are the same.
- **Better use of the caches and cheaper thread wake-ups.** Worker threads sleep on a counter instead of a mutex and condition variable, the
  corner refinement asks for pixels ahead of use, and frames from 256 KB (was 1 MB) are decimated by several threads in whole cache lines.
  Orange Pi 5 Plus, four threads: 4% less per frame at 1280x720 and decimation 2, 0.4 to 1% less elsewhere. The detections are the same.
- **Faster CPU part with vector code (NEON and SSE2)** in the corner refinement, the clip check and the line fit, and large frames are decimated
  by several threads. Orange Pi 5 Plus, 2448x2048 images of about 100 tags: 11.5% less per frame at decimation 2 and 4% less at decimation 1;
  single small tags at VGA are unchanged. The tags found and the accuracy are the same.
- **Faster on Arm Mali GPUs**: the end of a frame is detected by polling a Vulkan event. Orange Pi 5 Plus, total per frame: 3 to 4% less back to
  back, 9% less at camera rate. The calling thread is busy while it waits; `APRILTAG_VK_FLAG_POLL=0` restores the blocking wait.
- **Faster sort and labelling on integrated GPUs**: a further 4 to 6% less per frame at decimation 2 and 3 to 8% at decimation 1 on the same board;
  frames with hundreds of candidate blobs are unchanged. The detections are the same.
- **Counting sort on integrated GPUs**: blobs of more than 256 points are sorted by counting points per angle bin, in one dispatch instead of
  three. Orange Pi 5 Plus, total per frame: 2 to 6% less. The detections are the same. `APRILTAG_VK_SORT_COUNTING=0` restores runs and merges.
- **New labelling on integrated GPUs**: connected components are found on runs held as bit masks, 16 pixels at a time, and so are the boundary
  points. Orange Pi 5 Plus, total per frame: 1 to 7% less at decimation 2 and 10 to 15% less at decimation 1. The detections are the same.
  `APRILTAG_VK_BIT_RUNS=0` restores the per-pixel labelling.
- **Faster and more accurate corner refinement on sharp images**: edges are located on whole pixels, one profile per pixel row or column; blurred
  tags keep the previous method. Orange Pi 5 Plus, total per frame: 3 to 11% less at decimation 2, 2% less at decimation 1 (720p). The p95 corner error
  is about halved on most sharp scenarios of the corpus; the same tags are found. Corners move by hundredths of a pixel.
  `APRILTAG_VK_PROFILE_FEATURES=31` restores the previous refinement.
- **Fewer candidate blobs reach the sort and the quad fit**: blobs whose gradients or point count do not fit a closed outline are rejected on the
  GPU. Orange Pi 5 Plus, total per frame: 0.5 to 3% less. The detections are the same on the test corpus. Not applied with
  `small_tag_rescue`.
- **Cheaper `hull_quad`**: the sides are fitted in parallel, on the points beside them only, and hopeless line angles are skipped; the six attempts
  per frame go only to blobs of a suitable size and shape. Orange Pi 5 Plus, added time per frame with four threads: 1 to 3% instead of 2 to 6% on
  cluttered images, 10% instead of 16 to 22% on images of partly covered tags. The detections are the same.
- **Faster `polish`**: the fit works on four pixels at a time and in small blocks. Orange Pi 5 Plus, added time per frame: 1.5 to 1.9 times less
  in most scenarios, 1.2 to 1.3 times on defocus blur and 1.1 times on a single large tag. The same tags are found and the corner errors are
  unchanged.
- **Faster corner refinement with clipped exposure**: Orange Pi 5 Plus, total per frame: 3 to 7% less on images with about a hundred clipped tags.

### Added

- **Thresholding on the CPU** (`APRILTAG_VK_CPU_THRESHOLD=1`, off by default), together with the CPU decimation. Orange Pi 5 Plus at decimation 2
  with four threads: VGA 9% and 1280x720 7% less time per frame, no gain at 2448x2048. The detections are the same.
- `Detector::DetectCopy`: `Detect` for a buffer that changes or is freed as soon as the call returns.
- The packages contain `LICENSE` and `NOTICE` and depend on `libvulkan-dev`. The README has guides for installing and for moving from 1.x.

### API clarified

- A `tag_size` that is negative, NaN or infinite is `kInvalidArgument`; it silently turned the pose off.
- The headers describe the corner order, the pixel coordinates, `TagPosePair` and that `APRILTAG_VK_*` variables override the options.
- `ImportHostFrame` is experimental: the GPU may read old pixels on devices whose imported memory is not coherent. So are the Java and C# bindings.

## 2.0.0-pre2 (2026-11-19)

### Added

- **Candidate filters in `DetectorOptions`**: `min_white_black_diff` (default 5), `min_cluster_pixels` (24), `min_tag_pixels` (0, which a `Level`'s own
  non-zero value overrides) and `probe_margin` (0, off), for every mode. The defaults reproduce the previous behaviour. The environment variables
  `APRILTAG_VK_MIN_DIFF`, `APRILTAG_VK_MIN_TAG_PX` and `APRILTAG_VK_PROBE_MARGIN` still override them; `min_cluster_pixels` has no variable.

## 2.0.0-pre1 (2026-11-19)

- **Quad fit in float32** (the only fit; see Removed): the four sides are fitted from centred moments summed in eight fixed float lanes, so the compilers vectorise the sums; the corners differ from the integer fit by 0.002 px at the 99th percentile and the corpus scores are unchanged. The fit stage is 24 to 31% cheaper on the desktop (MSVC; SSE2 kernels on x86-64, portable lanes elsewhere); frame times are unchanged within noise. With `APRILTAG_VK_HULL_QUAD=1` the hull fit (per-side support, band moments) and the outlier test that picks its candidates run in float32 too (SSE2 on x86-64): the outlier test is 2.2 to 2.9 times faster, the side selection about 2 times, the vote 1.4 times, the moments 2 times, and the cpu median with the hull on is about 5 to 8% lower. The hull geometry is cheaper with identical output: the convex hull is built from the lowest and highest point of each column instead of a sort, the far vertex, the simplification and the edge choice avoid repeated square roots and repeated evaluation (hull preparation 4 to 5.5 times cheaper on the hull-heavy scenarios, p95 frame time with the hull on about 3 to 7% lower). On the Orange Pi 5 Plus (gcc 14, NEON through the portable lanes) the corpus scores are the same as before at decimation 1 and 2 in every mode, the default frame time is unchanged (0.751 ms both, four interleaved rounds) and with the hull on it is 2.2% lower (0.785 to 0.768 ms).
- **CPU decimation while uploading** (decimation 2 and 4): the host writes the decimated image into a mapped buffer (NEON / SSE2 kernels), so the
  full-frame copy and the GPU decimate dispatch are gone; detections are bit-identical. `APRILTAG_VK_CPU_DECIMATE=0` restores the GPU decimation.

### Fixed

- **The float32 quad fit is compiled without floating-point contraction on gcc and clang.** The scalar and SSE2 line fits now agree, and results match across x86-64 levels and ARM. Found when the CI runner moved to Ubuntu 26.04 (x86-64-v3, FMA).
- **Detectors on a shared `Device` no longer share a lane.** Two detectors with the same `stream`, or with a `stream` beyond the queue count (every stream on a device with one compute queue), used the device's default lane and raced on its command pool and command buffer ring when driven from different threads. A detector on a shared device now always creates its own lane on the queue its stream maps to (streams wrap onto the existing queues), in every mode including tracking and multi-level; the new `facade_threads` test runs four detectors on four threads. On the Orange Pi's Mali-G610 (one compute queue) the old code hung, aborted or returned wrong tags in five of the six threaded modes; the fixed code passes them all, with no ThreadSanitizer report and no validation-layer error.

### Breaking: version 2.0.0, one public `Detector`

- **`vkapriltag/Detector.h` is the public interface.** One `Detector` owns the device, the GPU stages, the CPU tail, the worker pool and
  the pose estimator; `DetectorOptions` selects families, decimation, `Mode` (sync, pipelined depth 1 or 2, tracking keyframe or async),
  `levels`, the accuracy features and pose. Failures throw `Error` with an `ErrorCode`. `Device` lets several detectors (cameras) share a GPU.
- **The stage classes are no longer installed.** `GpuDetector`, `QuadDecode`, `TagDecoder`, `FramePipeline`, `TrackingDetector`,
  `MultiLevelDetector`, `PoseEstimator` (its `CameraIntrinsics` and `TagPose` are now in `Pose.h`), `RefineEdges`, `PolishFit`, the Vulkan layer,
  `WorkerPool`, the options registry and the profiler moved to `library/src/internal`; in-tree tools and tests link `vkapriltag::internal`.
  The installed headers are `Detector.h`, `Detection.h`, `Family.h`, `Pose.h` and `Version.h`, and none includes a Vulkan header.
- **SWIG bindings** (`VKAPRILTAG_BUILD_SWIG=ON`): Python is built and tested (numpy and buffer input, no copy), Java and C# are generated from the same interface.
- Migration: construct a `Detector` from `DetectorOptions` instead of `Context` + `DetectorConfig` + `GpuDetector` + `QuadDecode` + `TagDecoder`
  (`options.width/height/families/decimation`, `refine_edges`, `small_tag_rescue`, `hull_quad`, `polish`, `cpu_threads`); call `Detect(grey)` and read
  `result.detections`; `FramePipeline` is `Mode::kPipelined`, `TrackingDetector` is `Mode::kTracking`, `MultiLevelDetector` is `options.levels`,
  `PoseEstimator` is `options.tag_size` with `options.intrinsics` (`result.poses`). Environment overrides are unchanged.

### Changed (GPU internals)

- Quad fit: integer point arrays for the corner seeding and a two-stage windowed error on the peaks path (bit-identical; the fit is about a third cheaper on candidate-rich frames on the Pi).

- `WorkerPool::ParallelFor` wakes only as many workers as the batch has items to spare (desktop corpus median -3.7%, Pi neutral).

- `PipelinePlan` resolves every GPU variant choice once from the device, the configuration and the options (`ResolvePlan`, `FinalisePlan`);
  `DetectorConfig` has its own header; a stage table (`StageDesc`) builds each of the 26 pipelines; one recorder serves the group, extents,
  select, scan and scatter stages of the fused, lean and unfused flows. Detections and the recorded GPU work are unchanged
  (`gpu_trace_*` and `unit_plan` guard them). `MemoryKind::DeviceLocalReadback` removed.

### Documentation

- `ARCHITECTURE.md` and `DECISIONS.md` added; `DESIGN.md` is now a short rationale page; the older notes are no longer part of the
  documents; `tools/check_links.py` checks the Markdown links.

### Changed (API)

- **The library no longer uses libapriltag's types.** `Detection` (id, hamming, decision margin, centre, corners,
  `double H[9]`, `const Family *`), `Family` (the built-in tag tables plus an explicit `max_hamming`; `Family::ByName`),
  `Image` (data, width, height, stride) and `Quad` replace `apriltag_detection_t`, `apriltag_family_t`, `image_u8_t`
  and `struct quad`. `TagDecoder` and `TrackingDetector` take a `TagDecoderConfig` (families, `refine_edges`,
  `decode_sharpening`) instead of an `apriltag_detector_t *`; `Decode()`, `FramePipeline::Push()/Flush()` and
  `TrackingDetector::Detect()` return `DetectionList` (`std::vector<Detection>`), valid until the next call;
  `PoseEstimator::EstimateAll` takes a `std::span<const Detection>`; `setup_tag_family` returns a `const Family *`.
  Output is unchanged. The patched-upstream decode (`APRILTAG_VK_OWN_DECODE=0`) is removed; upstream is only needed by
  the differential test and the reference validation tools (`VKAPRILTAG_UPSTREAM_VALIDATION`).

### Changed (build)

- **Opt-in compiler tuning** (`cmake/BuildTuning.cmake`, all off by default, so the default build is unchanged and portable): `VKAPRILTAG_LTO`
  (`-flto` with fat objects on GCC, `/GL` `/LTCG` on MSVC), `VKAPRILTAG_TUNE` (target flags such as `-mcpu=cortex-a76` or `/arch:AVX2`),
  `VKAPRILTAG_CODEGEN` (extra flags) and `VKAPRILTAG_PGO=GENERATE|USE` with `tools/pgo/train.sh`. Measured on the desktop only `/arch:AVX2`
  helps (cpu part -9% to -17%, corpus median 0 to -5%); on the Orange Pi nothing moves the pipeline by more than 1%. See `ARCHITECTURE.md` 9.4.
- **The project no longer depends on libapriltag.** A default configure fetches nothing (no network, no C
  compiler needed), applies no patches, and the library, the tests, the install tree and the `.deb` packages hold
  nothing from AprilRobotics' library; `find_package(vkapriltag)` needs only Vulkan and Threads. The decode is the
  in-house `OwnDecode` and the family tables are generated into `library/src/families/`; both derive from upstream
  and `NOTICE` says so and carries upstream's BSD-2-Clause licence.
- `VKAPRILTAG_UPSTREAM_VALIDATION` now defaults to `OFF`. With `ON`, stock upstream v3.4.5 is fetched (excluded from the
  `all` target and the install rules) for the reference validation tools (`apriltag_vulkan_validate`,
  `apriltag_pose_validate`, `apriltag_pose_e2e_validate`, `apriltag_synth_ground_truth`, `vk_eval --ref`), which are no
  longer installed. The parity workflow turns it on for the parity gate and runs the default `ctest` first.
- The differential decode test (`own_decode_*`, `families_match_upstream`) compares the library with upstream's results
  recorded in `tests/own_decode_vectors.bin` (4.8 MB: 3120 random and 2974 corpus quads, 2500 reconcile sets and the
  family table hashes), still bit for bit and with the `comparison_can_fail` self-test. `-DVKAPRILTAG_REGEN_VECTORS=ON`
  (with the validation option) patches upstream and builds `gen_decode_vectors` to rewrite the file.
- New tests: `installed_package_consumer` (installs to a temporary prefix, checks it holds nothing from upstream, builds
  and runs a `find_package(vkapriltag)` consumer on a corpus frame) and a stricter `deps_lint`.

- Detections with equal ids are now ordered stably (reconcile's surviving order); the output used to order them as the C
  library's `qsort` happened to, which differs between MSVC and glibc. Other output is unchanged.

### Removed (build)

- The FetchContent of upstream in the default build, `cmake/patches/` (the decode patches and `ApplyPatches.cmake` now
  live in `tools/upstream/patches/` and are used only to regenerate the test vectors; the decode no-alloc patch and the
  `-std=gnu17` / `-ffp-contract=off` pins for the apriltag target are gone from the default build), and the project's
  C language.

### Added

- **Pre-warm for frames that arrive at camera rate.** A GPU idle for a few milliseconds takes about 0.5 ms
  longer to start the next frame (640x480 one tag at 16 ms gaps: 0.83 ms per frame against 0.21 back to
  back). `Detect()` now learns the frame period and a helper thread submits two trivial dispatches 3 ms before
  the next frame is due, giving 0.36 to 0.42 ms; back-to-back frames and irregular cadences are unaffected.
  `DetectorConfig::prewarm_lead_us`, `prewarm_burst`, `prewarm_gap_us` (`APRILTAG_VK_PREWARM_LEAD_US=0` turns it
  off), and `GpuDetector::Prewarm()` for an application that knows a frame is about to arrive.
  `TrackingDetector` pre-warms before each keyframe (Orange Pi, keyframe 1.11 -> 0.87 ms at 16 ms gaps).

### Performance

- **Profile refinement samples four taps at once.** `ProfilePass` blends and differences its taps with SSE2 (x86-64) and NEON (aarch64)
  kernels in `TapKernels.h` (scalar fallback unchanged). Output is bit-identical on x86; on aarch64 the blend uses fused
  multiply-add as gcc already did, so corners may move by about 1e-5 px. Orange Pi 5 Plus `perf`: `ProfilePass` events -13% (one-tag),
  -19% (many-tags), -20% (dense-tags); CPU part of the corpus median 0.148 -> 0.129 ms. New option `APRILTAG_VK_REFINE_ABORT`
  (off by default) gives up a quad whose first pass finds too few usable profiles.
- **Early reject of non-tag candidates with grey margin on.** The border pre-check and the dark reject were
  skipped whenever grey margin was on (the default), so every candidate was refined. They now run on the
  unrefined quad and reject it only if its inner W cells (what the grey margin retry decodes) fail them too;
  quads under 1.5 pixels per cell, coarse boxes and quads the small rescue would refit are kept. No tag is lost
  on the corpus (decimation 1 and 2, with and without the rescue and polish options) or the ten sequences; the
  CPU part of the frame falls 5 to 22% on clutter, busy background and jpeg frames and rises 0 to 6% on
  frames full of real tags. `tag16h5` false detections fall (3 to 1 at decimation 2).
  `APRILTAG_VK_EARLY_REJECT=0` restores the previous behaviour.

### Accuracy

- **Motion-blurred edges are placed by the halfway crossing.** When more than a quarter of the profile fit's
  first-pass profiles run into the window ends, each side is refitted from half a cell outside to half a cell
  inside, at the mid level between its white and black (exact for any symmetric blur). Worst-corner error on
  the fast `napa-seq` sequences (decimation 2, median / p95): fast-1tag-1280 0.360 / 1.463 to 0.059 / 0.114
  px (NAPA 0.047 / 0.117), fast-2tag-640 0.537 / 1.747 to 0.138 / 0.701; corpus `blur` p95 0.162 to 0.068,
  `motion-blur` 0.456 to 0.181; no other scenario changes. Costs about 0.07 ms on blurred frames, nothing
  measurable on sharp ones. `APRILTAG_VK_PROFILE_FEATURES=15` (bit 16 off) restores the previous output.

### Removed

- **The integer quad fit and `APRILTAG_VK_QUADFIT_F32`.** The float32 fit is the only fit; the integer fit (int64 moments with a 128-bit fallback), its integer hull fit and outlier test, and the switch are gone. It had the same found, false and error scores in every mode at decimation 1 and 2 on the desktop (RX 9060 XT, MSVC) and the Orange Pi 5 Plus (gcc 14); the fit stage was 24 to 31% cheaper on the desktop and the Pi frame time equal.
- **The `fast`, `ultrafast` and `upstream` edge-refinement methods.** `APRILTAG_VK_REFINE` now accepts only
  `exact` and `profile`; any other value is ignored and the default (`profile`) runs. The `refine_edges`
  export in the upstream patch is gone with `upstream`.
- **A/B-only environment switches whose choice is settled.** `APRILTAG_VK_FIND_MODE`,
  `APRILTAG_VK_MERGE_FLAG_MODE`, `APRILTAG_VK_DEC1_ALIAS`, `APRILTAG_VK_UF_INIT_RUN`, `APRILTAG_VK_THRESH_RUN`,
  `APRILTAG_VK_SORT_CHUNK`, `APRILTAG_VK_REDUCE_X4` and `APRILTAG_VK_GRAY_MAPPED` are ignored; each keeps the
  behaviour it had by default on its device. The naive union-find walk, the sorting-network path of
  `sort_points_local`, and the one-point-per-thread extents shaders `reduce_extents_hash.comp` and
  `reduce_extents_hash_atomic64.comp` (with `reduce_extents_hash_body.glsl`) are deleted.

- **Tracking experiments that lost.** `TrackingConfig::roi_search`, `capture`, `capture_speed_px` and
  `max_speed_px` (`APRILTAG_VK_TRACKING_SEARCH`, `_CAPTURE`, `_CAPTURE_SPEED`, `_MAX_SPEED`) are gone, with
  `Path::kSearch` and `kCapture`, the matching `Stats` fields and the `keycap` and `asynccap` modes of
  `track_eval`. The keyframe and asynchronous modes are unchanged; the decimated start of background tracks
  (`coarse_pad_frac`, `coarse_converge_px`, formerly `capture_pad_frac`, `capture_converge_px`) stays.
- **Worker spinning, cold inline batches and caller pinning.** `cpu_spin_us`, `cpu_inline_max`,
  `cpu_inline_idle_us`, `cpu_pin_caller` and `APRILTAG_CPU_SPIN_US`, `_SPIN_YIELD`, `_SPIN_WORKERS`,
  `APRILTAG_CPU_INLINE`, `_INLINE_IDLE_US`, `APRILTAG_CPU_PIN_CALLER` are ignored; none beat the default on the
  Orange Pi or the desktop. `WorkerPool::Warm`/`WarmAll`, `KeepAlive::Options::on_warm` and the `warm_pool`
  argument of `NoteFrame` (which only served spinning) are removed. Big-core pinning
  (`cpu_big_cores`, `APRILTAG_CPU_BIG_CORES`) and `APRILTAG_CPU_THREADS` stay.
- **Dead code.** The unused `QuadCorners` type, and the dead `fuse` branches and duplicated timestamp
  post-processing in the unfused GPU flow (the flow itself stays, as the fallback for devices without
  host-cached memory).

### Changed

- **One options registry.** Every `APRILTAG_*` variable is a row of `library/src/common/Options.cpp` and is read
  once, where the detector, decoder or context is constructed; the switch reference in `PERFORMANCE.md` is
  generated from it (`vk_eval --list-options`) and a test fails if the library reads the environment elsewhere.
  Precedence is one rule, the environment overrides the configuration, with `cpu_threads` (a configured value
  wins) and the switches that can only enable or only disable listed in the table. No behaviour changes with
  the environment as it was.

### Fixed

- **Setting `DetectorConfig::small_tag_rescue` in code enables the whole rescue.** `TagDecoder` had no
  configuration input for it and discarded the boxes; it now takes the configured value through a new
  trailing constructor argument (`TrackingDetector` passes it; other callers construct `TagDecoder` as before).
- **The keep-alive works on Windows.** Its wait rounded up to the 15.6 ms timer tick; it now uses a
  high-resolution waitable timer, so `APRILTAG_VK_KEEPALIVE_MS=1` to `4` keeps a discrete GPU awake.

## 1.10.1 (2026-11-04)

Release packaging only; the library is unchanged from 1.10.0.

### Fixed

- **The `.deb` packages include the integer dot product decimation shader.** The 1.10.0 packages were
  built with Ubuntu 24.04's `glslang-tools` 15.1, which cannot compile `GL_EXT_integer_dot_product`, so
  they ran the plain decimation shader (identical detections, about 30 us slower per frame on the Mali
  with box decimation at decimation 2 or 4). The release workflow now builds glslang 16.2.0 on both
  runners (amd64 and arm64, Ubuntu 24.04 so the packages still install on Debian 13 and Ubuntu 24.04 and
  later), configures with `-DVKAPRILTAG_DOT_SHADER=ON` so a missing shader fails the build, and checks
  that the package contains `decimate_box_dot_u8.comp.spv`.

## 1.10.0 (2026-11-04)

Output changes at the defaults: detections, corner positions and the work per frame differ from 1.9.0.
Every new default has an environment switch (and, where one exists, a `DetectorConfig` field) that
turns it off; see "Upgrading" below.

### Accuracy

- **Edge refinement uses a profile fit by default.** `RefineEdgesMethod::kProfile` measures each side of a
  quad every ~1.5 px with a dense edge profile and fits a strength-weighted line, with outlier dropping,
  coarse-to-fine passes, a halfway-crossing locator for blurred edges and a clipped-exposure bias
  correction (`APRILTAG_VK_PROFILE_FEATURES`, all four on). Median worst-corner error on the 24-scenario
  corpus falls from 0.041 to 0.018 px (decimation 1) and from 0.043 to 0.017 px (decimation 2).
  `APRILTAG_VK_REFINE=exact` (or `fast`, `ultrafast`) restores the 1.9.0 refinement.
- **The decoder retries more and rejects more.** A quad that fails to decode is retried as its inner
  square when a grey quiet zone fooled the border (`APRILTAG_VK_GREY_MARGIN`), a side fitted one cell
  too far out is refitted (`SIDE_ONE_OUT`), a third corrected bit is accepted when the three wrong cells
  touch (`THIRD_BIT`, with a block-split lookup), correction limits apply per family (`FAMILY_LIMITS`),
  and quads whose border is not mostly dark (`BORDER_PRECHECK`) or whose payload is darker than any valid
  code (`DARK_REJECT`) are dropped before refinement. Each switch set to `0` turns one off.
- **Tags found on the corpus rise** from 94.4% to 97.0% (decimation 1) and from 92.5% to 97.3% (decimation
  2); wrong IDs in the tag16h5 set fall from 1,739 to 0 and from 779 to 3. Tags with a grey margin
  (98%+ from 88% / 48%), tags partly covered and low-contrast tags gain most.
- **Decimation 2 and above averages each block** instead of taking its top-left pixel
  (`DetectorConfig::box_decimate`, `APRILTAG_VK_BOX_DECIMATE=0` restores it): small tags at decimation 4
  are found 71.8% -> 84.2% of the time and blur costs less corner error. It adds wrong IDs in a tag16h5
  scene unless the family limits (now on) are kept.
- **A noise-adaptive contrast floor** (`DetectorConfig::adaptive_floor_scale = 2`,
  `APRILTAG_VK_ADAPTIVE_FLOOR=0` off) raises the 4x4-block contrast threshold to twice the frame's median
  block range, so sensor noise is not labelled. A tag whose edge contrast is under about twice the noise's
  block range is lost (1 to 3 of about 700 degraded tags in the harshest synthetic sets, none in the real
  images). It needs 8-bit storage; without it the fixed floor applies.
- **Fixes found by an edge-case audit** that 1.9.0 does not have: blobs above the shared-memory sort split
  are sorted at any size up to 65,536 points, line-fit moments are taken relative to the blob's first point
  in 64 bits, the fused tail bounds its point threads by the buffer capacity, odd frame sizes upload,
  oversized or zero-iteration configurations are rejected, dispatches stay within
  `maxComputeWorkGroupCount`, a throw in `Detect` leaks nothing, `FramePipeline` checks the frame size,
  `PoseEstimator` rejects a non-positive or non-finite tag size or focal length and an SVD of rank below
  2 gives no pose, `WorkerPool` serialises callers, carries exceptions to the caller and bounds its size,
  `LoadGrayPgm` checks the header against the file, and the V4L2 capture and dma-buf test no longer busy
  wait.

### Performance

Median per-frame total over the corpus (4,003 frames on the RX 9060 XT, 1,116 on the Orange Pi 5 Plus), 1.9.0
-> 1.10.0 at the defaults: desktop 0.923 -> 0.356 ms at decimation 1 and 0.556 -> 0.299 ms at decimation 2;
Orange Pi 2.549 -> 1.058 ms and 1.230 -> 0.743 ms. At 1,920 x 1,080 the desktop median is 2.014 -> 0.570 ms.

- **Labelling and boundary passes run over compacted active cells** on integrated GPUs
  (`DetectorConfig::sparse_labelling`, `APRILTAG_VK_SPARSE`): flat regions launch nothing.
- **A leaner tail on integrated GPUs** (`APRILTAG_VK_LEAN_TAIL`, 3 there, 0 elsewhere): the point and blob
  kernels are grid-stride loops dispatched over a fixed grid, `select_blobs` places each blob's points and
  sets the sort's group count, so three dispatches (two argument kernels and the scan) are gone.
- **A GPU keep-alive on integrated GPUs** (`DetectorConfig::keepalive_ms`, `APRILTAG_VK_KEEPALIVE_MS`): a
  one-thread dispatch every 6 ms while frames arrive keeps the GPU out of its low-power state between camera
  frames (Orange Pi at 33 ms gaps: 0.89 to 1.02 -> 0.66 to 0.69 ms); it stops 100 ms after the last frame.
- **Completion by polling a flag** the last command sets, instead of waiting on the fence
  (`APRILTAG_VK_FLAG_POLL`): on by default with `VK_AMD_device_coherent_memory` (the RX 9060 XT: 0.194 ->
  0.145 ms on a one-tag 640x480 frame); `=1` forces it elsewhere (Orange Pi: 68 to 88 us per frame),
  outside the specification there.
- **Integer dot product in box decimation** (`VK_KHR_shader_integer_dot_product`, enabled when present,
  `APRILTAG_VK_DOT=0` disables): the pass takes 93 -> 62 us on the Mali at decimation 2.
- **Faster decode:** quad refits run in the parallel loop, decode has no per-quad heap allocations, the
  profile fit's tap positions are computed in one vectorisable loop (28% faster), and the third-bit match
  looks codes up by bit block.
- **Known slower case:** candidate-rich frames (JPEG-compressed scenes) at decimation 2 are slower than in
  1.9.0 at the defaults, by 14% (`fast` + margin gate 4) and 8% (`ultrafast`) on the RX 9060 XT and within
  5% either way on the Orange Pi, from the profile fit and the extra candidates the contrast floor and box
  decimation expose. With the old refinement the frames are level with 1.9.0.

### Added

- `RefineEdgesMethod::kProfile`, `MultiLevelDetector` (strided levels with size bands; measured slower
  than decimation 2, kept as a class), `BorderSample`, `vk::CompletionFlag`,
  `Context::CreateSiblingLane`, the `has_integer_dot_product` and `has_device_coherent_memory` caps, and
  `DetectorConfig` fields `adaptive_floor_scale`, `sparse_labelling`, `box_decimate`, `keepalive_ms`,
  `max_tag_pixels`.
- Environment switches: `APRILTAG_VK_ADAPTIVE_FLOOR`, `BOX_DECIMATE`, `DOT`, `FLAG_POLL`, `GREY_MARGIN`,
  `KEEPALIVE_MS`, `LEAN_TAIL`, `PROFILE_FEATURES`, `SIDE_ONE_OUT`, `SPARSE`, `SPIN_WAIT`, `THIRD_BIT`,
  `FAMILY_LIMITS`, `BORDER_PRECHECK`, `DARK_REJECT`, `MIN_DIFF`.
- `tools/napa_corpus`: a labelled 24-scenario test corpus generator (`gen_corpus.py`), a scorer
  (`score_corpus.py`), a runner and a NAPA comparison runner (`napa_run.py`); the benchmark harness takes a
  frame gap (`--gap-ms` / `VK_EVAL_GAP_MS`) to time at a camera rate.

### Build

- The integer dot product decimation shader is compiled only when `glslangValidator` supports
  `GL_EXT_integer_dot_product` (glslang 15.2 or later; Ubuntu 24.04's `glslang-tools` 15.1 does not).
  `VKAPRILTAG_DOT_SHADER=AUTO` (default) probes, `ON` requires it, `OFF` leaves it out; without it the
  plain decimation shader runs and detections are identical. The `.deb` packages are built on Ubuntu
  24.04 (glibc 2.39) so they install on Debian 13 and Ubuntu 24.04 and later, and so they use the plain
  shader.

### Upgrading

To approximate 1.9.0's behaviour set `APRILTAG_VK_REFINE=exact APRILTAG_VK_PROFILE_FEATURES=0
APRILTAG_VK_THIRD_BIT=0 APRILTAG_VK_FAMILY_LIMITS=0 APRILTAG_VK_BORDER_PRECHECK=0 APRILTAG_VK_DARK_REJECT=0
APRILTAG_VK_GREY_MARGIN=0 APRILTAG_VK_SIDE_ONE_OUT=0 APRILTAG_VK_BOX_DECIMATE=0 APRILTAG_VK_ADAPTIVE_FLOOR=0
APRILTAG_VK_SPARSE=0 APRILTAG_VK_LEAN_TAIL=0 APRILTAG_VK_KEEPALIVE_MS=0 APRILTAG_VK_FLAG_POLL=0
APRILTAG_VK_DOT=0`. The output is not byte-identical to 1.9.0's even then, because the audit fixes above
change which tags are found (about 3% of dump lines on the corpus, all extra correct detections).
Library users set the matching `DetectorConfig` fields.

### Tried and not kept

Persistent-kernel tail, calling-thread CPU tail, shuffle and shared-memory variants of the labelling kernels,
fused threshold and init scan, fused dispatch arguments, multi-level detection as a default, and four device
extensions (subgroup size control, uniform control flow, scheduling controls, subgroup shuffle) gave no gain
or a loss on the Mali.

### Release checks

Both machines (RX 9060 XT, Windows, MSVC; Orange Pi 5 Plus, Linux, GCC): the library, apps and tools build
in Release; the validation tools against upstream libapriltag, the pose tools and the synthetic ground truth
pass (21 of 21 checks on each; there are no `ctest` tests); the Khronos validation layer with
synchronisation validation reports nothing in 75 runs on each; AddressSanitizer on the desktop (75 runs) and
AddressSanitizer with UBSan and ThreadSanitizer on the Orange Pi (75 runs each) report nothing.
