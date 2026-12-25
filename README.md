# vkapriltag

A Vulkan-compute AprilTag detector for embedded and mobile GPUs. The per-pixel work (decimate, threshold,
connected-component labelling, boundary points, grouping, selection, sorting) runs on the GPU in one queue submission;
the quad fit, edge refinement and tag decode run on the CPU. Developed and tuned on an ARM Mali-G610 (Orange Pi 5,
RK3588) and verified on a discrete AMD GPU (RX 9060 XT). It is a port of
[frc971's CUDA `GpuDetector`](https://github.com/Team766/apriltags_cuda), itself built on AprilRobotics'
[`apriltag`](https://github.com/AprilRobotics/apriltag), to Vulkan compute. The library does not link, fetch or install
upstream `apriltag`.

## Documents

| Document | What it is |
| --- | --- |
| [vkapriltag/ARCHITECTURE.md](vkapriltag/ARCHITECTURE.md) | The pipeline as built: GPU stages, submit structure, device-class forks, CPU tail, composites, tests, gotchas |
| [vkapriltag/DECISIONS.md](vkapriltag/DECISIONS.md) | Every idea tried, kept or dropped, with the key number and what superseded it |
| [vkapriltag/PERFORMANCE.md](vkapriltag/PERFORMANCE.md) | Environment variables and settings (generated), current numbers, per-device guidance, how to measure |
| [vkapriltag/DESIGN.md](vkapriltag/DESIGN.md) | Why it is built this way |
| [CHANGELOG.md](CHANGELOG.md) | Per-version changes |

## Pipeline

1. **`GpuDetector`**: the Vulkan compute pipeline. Where readback memory is host-cached a frame is one pre-recorded command
   buffer and one submission; otherwise a four-submit fallback runs. Device-class forks (discrete versus integrated GPU,
   8-bit versus 32-bit storage) are chosen automatically.
2. **`QuadDecode`**: fits a quad to each blob's boundary points (DP corner seeding with a peaks fallback; optional hull and
   small-tag rescue).
3. **`TagDecoder`**: per-candidate steps (early reject, edge refinement, decode, recoveries, family limits), then reconcile. Edge
   refinement is the dense-profile fit; the older gradient search is only its fallback. The decode is
   the in-house `OwnDecode`, with family tables generated into the library.
4. **`PoseEstimator`** (optional): 6-DoF pose from the four corners, about 50 times faster than upstream's solver.

Composites: `FramePipeline` (overlap the GPU pass with the previous frame's CPU tail), `TrackingDetector` (opt-in; skips the GPU on
most frames of a slow scene), `MultiLevelDetector` (several decimations; slower than decimation 2, kept as a class).

## Scope

- No lens-distortion handling: undistort corners before pose. Pose needs intrinsics and the physical tag size (translation scales
  linearly with the size).
- Decimation is fixed per detector (default 2); width and height must each divide by it. One border polarity per run. Frames are
  8-bit grey, tightly packed or with a row stride (such frames are copied).
- Defaults favour accuracy: dense-profile refinement, grey-margin and third-bit recoveries, per-family correction limits, early
  reject, block-averaging decimation and a noise-adaptive contrast floor (the last needs 8-bit storage). Opt-in accuracy features:
  `SmallTagRescue`, `HullQuad`, `Polish` (`DetectorOptions`). `PERFORMANCE.md` section 2 lists the environment variables and
  internal settings.

## Requirements

- A Vulkan 1.1+ compute GPU and driver. No optional feature is required; 8-bit storage, 64-bit atomics, subgroup operations,
  conditional rendering, integer dot product and host-pointer import are used when present and each has a fallback. Run on an AMD
  RX 9060 XT and an ARM Mali-G610; other vendors are untested at this revision.
- CMake 3.16+, a C++20 compiler, and `glslangValidator` (Vulkan SDK or `glslang-tools`). The integer dot product decimation shader
  needs glslang 15.2 or later; with an older one it is left out and the plain shader runs (identical detections).
  `-DVKAPRILTAG_DOT_SHADER=ON` makes that an error, `=OFF` leaves it out.
- Nothing is fetched at configure time and no C compiler or AprilTag library is needed. OpenCV is optional (richer validation tool);
  V4L2 is needed only for the sample app (Linux).

## Build and test

```sh
cmake -S vkapriltag -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

| Option | Default | Effect |
| --- | --- | --- |
| `VKAPRILTAG_BUILD_APPS` | `ON` | The V4L2 camera sample app (Linux only) |
| `VKAPRILTAG_BUILD_TOOLS` | `ON` | Evaluation, benchmark and validation tools |
| `VKAPRILTAG_BUILD_TESTS` | `ON` | Unit, golden-detection, decode-differential and lint tests (`ARCHITECTURE.md` section 10) |
| `VKAPRILTAG_EMBED_SHADERS` | `ON` | Compile SPIR-V into the library so a deployed build needs no files beside it |
| `VKAPRILTAG_UPSTREAM_VALIDATION` | `OFF` | Fetch stock libapriltag v3.4.5 and build the reference validation tools (`apriltag_vulkan_validate`, the pose tools, `vk_eval --ref`) |
| `VKAPRILTAG_REGEN_VECTORS` | `OFF` | With the option above: rebuild the recorded decode test vectors |
| `VKAPRILTAG_LTO` | `OFF` | Link-time optimisation of the library and the in-tree tools (`-flto` with fat objects, MSVC `/GL` `/LTCG`) |
| `VKAPRILTAG_TUNE` | empty | Target flags for the library, for example `-mcpu=cortex-a76`, `-march=x86-64-v3` or `/arch:AVX2`; the binary then runs only on that CPU |
| `VKAPRILTAG_CODEGEN` | empty | Extra code generation flags for the library (`;`-separated) |
| `VKAPRILTAG_PGO` | `OFF` | `GENERATE` builds an instrumented library, `USE` rebuilds with the profile in `VKAPRILTAG_PGO_DIR` (`tools/pgo/train.sh` trains it; same build directory for both steps) |

The golden and consumer tests need a Vulkan device (`APRILTAG_VK_ALLOW_CPU=1` runs them on lavapipe). Score a corpus with
`vkapriltag/tools/eval.sh` and measure with `vk_eval` (`PERFORMANCE.md` section 5). If no GPU driver is installed the loader
hands back a software device that is 50 to 500 times slower; the detector refuses it unless `APRILTAG_VK_ALLOW_CPU=1`.

## Quick start

```cpp
#include "vkapriltag/Detector.h"

vkat::DetectorOptions Options;
Options.Width = Width;  Options.Height = Height;       // tag36h11, decimation 2, refinement on by default
vkat::Detector TagDetector(Options);                   // opens the GPU

// Per frame (pGrey: Width * Height tightly packed bytes, or pass the row stride as a second argument):
const vkat::Result &FrameResult = TagDetector.Detect(pGrey);  // valid until the next call
for (const vkat::Detection &Tag : FrameResult.Detections) {
  // Tag.Id, Tag.Hamming, Tag.DecisionMargin, Tag.c (centre), Tag.p[4][2] (corners), Tag.H (homography)
}
```

Everything else is an option: `Options.DetectionMode` is `vkat::Mode::kSync`, `kPipelined` (the GPU works on this frame while
the CPU decodes the previous one; keep each frame unchanged until its result is back, or call `DetectCopy`) or `kTracking`
(slow scenes skip the GPU on most frames); `Options.Levels` runs several decimations; `Options.SmallTagRescue`, `HullQuad`
and `Polish` trade time for recall and precision; `Options.MinWhiteBlackDiff`, `MinClusterPixels`, `MinTagPixels` and
`ProbeMargin` filter candidates; `Options.TagSize` with `Options.Intrinsics` adds a pose per detection
(`FrameResult.Poses`); several cameras share one `Device`. Failures throw `vkat::Error` with a code.
`apps/apriltag_vulkan/main.cpp` is a complete V4L2 example.

### Poses

`PoseEstimator` (`vkapriltag/Pose.h`) works on its own, without a GPU, on corners from any detector:

```cpp
#include "vkapriltag/Pose.h"

vkat::CameraIntrinsics Camera{fx, fy, cx, cy, {k1, k2, p1, p2, k3}};  // lens distortion in OpenCV's order, up to k6
vkat::PoseEstimator Estimator(Camera, 0.165);                         // tag size; the pose has the same unit
const vkat::TagPoseEstimate Pose = Estimator.Estimate(Corners);       // double[4][2], or a vkat::Detection
if (Pose.BestPose.Valid) {
  // Pose.BestPose.R, .t; Pose.AltPose if there is a second one; Pose.PoseAmbiguity from 0 (certain) to 1 (either)
}
```

A detector with `Options.TagSize` and `Options.Intrinsics` set does the same for every tag (`FrameResult.Poses`).

- Four corners of a flat tag often fit two poses. Near ambiguity 1, noise decides which one is `BestPose`: compare both with
  the previous pose or another sensor.
- The corner order is that of `Detection::p`. With this library's corners, add 0.5 to `cx` and `cy` of an OpenCV calibration.
- Fisheye calibrations (`cv::fisheye`) are not supported.
- Only the pose accounts for the lens; detection expects straight tag edges. On rendered frames with a strong lens (`k1` -0.35),
  the corners of tags of 100 pixels were off by 0.3 pixels and those of 250 pixels by 2, and the position by at most 0.6% of
  the distance. Ignoring the lens gave errors of 9 to 33%.

Corners, pixel coordinates and ids are described in `vkapriltag/Detection.h`. A frame that the GPU did not finish, for example after a
driver reset, throws `Error` with `ErrorCode::kDevice`; make a new `Detector` then. `ImportHostFrame` is experimental.

To choose a GPU, list them and open one by its index:

```cpp
for (const vkat::DeviceInfo &Gpu : vkat::Device::List()) std::cout << Gpu.Index << ": " << Gpu.Name << "\n";  // best first
vkat::DeviceOptions Settings;
Settings.DeviceIndex = 1;
vkat::Detector TagDetector(Options, vkat::Device::Create(Settings));
```

An index can change when drivers or GPUs do. To remember a choice, store `Gpu.Uuid` and `Gpu.Name` and look the index up at the next start.

Python, and through the same SWIG interface Java and C# (experimental), are in [vkapriltag/bindings/swig](vkapriltag/bindings/swig/README.md).

## Install and use from CMake

Packages for Debian and Ubuntu (amd64 and arm64) are on the [releases page](https://github.com/yojobama/vkapriltag/releases):

```sh
sudo apt install ./vkapriltag_<version>_<arch>.deb
```

or install a build with `cmake --install build --prefix <dir>`. Then, in your project (C++20):

```cmake
cmake_minimum_required(VERSION 3.16)
project(my_app CXX)
set(CMAKE_CXX_STANDARD 20)
find_package(vkapriltag 2 REQUIRED)
add_executable(my_app main.cpp)
target_link_libraries(my_app PRIVATE vkapriltag::vkapriltag)
```

## Moving from 1.x

One `Detector` replaces the separate stages, and libapriltag's types are gone.

| 1.x | 2.0 |
| --- | --- |
| `vk::Context`, `DetectorConfig`, `GpuDetector`, `QuadDecode`, `TagDecoder` | `Detector` with `DetectorOptions` (`Detector.h`) |
| `apriltag_detector_t` with families added | `Options.Families = {"tag36h11"}` |
| `config.tag_width`, `reversed_border`, `normal_border` | taken from the family |
| `td->refine_edges` | `Options.RefineEdges` (now on by default) |
| `Detect()`, then two `Decode()` calls | `TagDetector.Detect(pGrey)`, then `FrameResult.Detections` |
| `zarray_t *` of `apriltag_detection_t *` | `std::vector<vkat::Detection>`; `Id`, `Hamming` and `DecisionMargin` for `id`, `hamming` and `decision_margin`, the same `c` and `p`, with `H` as `double[9]` |
| `PoseEstimator` | `vkat::PoseEstimator` (`Pose.h`), also without a detector; or `Options.TagSize` and `Options.Intrinsics`, then `FrameResult.Poses` |
| `EstimateBoth()`, `TagPosePair` | `Estimate()`, `TagPoseEstimate`: `BestPose`, `AltPose`, `PoseAmbiguity` |
| `FramePipeline`, `TrackingDetector`, `MultiLevelDetector` | `Mode::kPipelined`, `Mode::kTracking`, `Options.Levels` |
| several cameras on one `Context` | one `Device` passed to each `Detector` |

Failures throw `vkat::Error`. Options are set in code: no environment variable overrides `DetectorOptions`
(`PERFORMANCE.md` section 2 lists the few that are read).

## Moving from a 2.0.0 pre-release

From 2.0.0-pre4 only building from source changes: the source folder is `vkapriltag/` (was `apriltags_vulkan/`), so use
`cmake -S vkapriltag`. The rest of this section is for 2.0.0-pre1, pre2 and pre3.

The namespace is now `vkat` (was `apriltag_vulkan`). Names are in Pascal case, so `pipeline_depth` is `PipelineDepth`,
`decision_margin` is `DecisionMargin` and so on. These do not follow that rule mechanically:

| Before | Now |
| --- | --- |
| `DetectorOptions::mode` | `DetectionMode` |
| `Result::timing` | `FrameTiming` |
| `Result::poses[i]`, a `TagPose` | `Poses[i].BestPose`; `Poses[i]` is a `TagPoseEstimate` |
| `Detector::width()`, `height()` | `GetWidth()`, `GetHeight()` |
| `Error::code()` | `GetCode()` |
| `Device::impl()` | `GetImpl()` |
| `Detection::family` | `pFamily` |
| `Family::name`, `codes`, `bit_x`, `bit_y` | `pName`, `pCodes`, `pBitX`, `pBitY` |
| `Family::ncodes`, `nbits` | `NumCodes`, `NumBits` |
| Python `family_name()`, `centre_x()`, `corner_x(i)` and the other accessors | `GetFamilyName()`, `GetCentreX()`, `GetCornerX(i)` and so on |

Most environment variables are gone. The [changelog](CHANGELOG.md) has the complete tables of names and variables.

## Performance

Medians over the 26-scenario corpus at the defaults, both versions timed in turn on the same frames:

| | v1.10.1 | 2.0.0 |
| --- | --- | --- |
| Tags found, decimation 1 / 2 | 97.0% / 97.3% | 97.0% / 97.3% |
| Median corner error (worst corner), decimation 1 | 0.018 px | 0.012 px |
| Frame total, RX 9060 XT, decimation 1 / 2 | 0.372 / 0.345 ms | 0.296 / 0.230 ms |
| Frame total, Orange Pi 5 Plus, decimation 1 / 2 | 1.329 / 0.833 ms | 0.875 / 0.516 ms |

A good CPU detector can be faster on small frames; the GPU path pays off on large frames and at decimation 1. On the Orange Pi set the A76 CPU governors to `performance` (`PERFORMANCE.md` section 4). Per-version detail is in the
[changelog](CHANGELOG.md).

## Verifying correctness

The default `ctest` needs no upstream: it compares the in-house decode bit for bit with upstream's results recorded in
`tests/own_decode_vectors.bin`, runs the golden detections and the unit tests. The tools built with
`-DVKAPRILTAG_UPSTREAM_VALIDATION=ON` compare against live upstream: `apriltag_vulkan_validate --data <images>` (tag ids and corner
RMS), `apriltag_pose_validate` (pose solver against upstream at four levels), `apriltag_pose_e2e_validate` and
`apriltag_synth_ground_truth` (end-to-end pose against a known pose). `vk_eval --list-options` prints the reference of
environment variables and settings.

## Project layout

```
vkapriltag/
  library/     GpuDetector, QuadDecode, TagDecoder, RefineEdges, OwnDecode, PolishFit, PoseEstimator, FramePipeline,
               TrackingDetector, MultiLevelDetector, the options registry; shaders/ (GLSL), include/ (public headers)
  apps/        interactive V4L2 sample app (Linux)
  tools/       vk_eval, eval.sh, track_eval, the corpus generators and scorers, validation tools, benchmarks, Mali counters
  tests/       unit, golden, differential and lint tests, the committed corpus subset
  cmake/       shader compilation and embedding
  ARCHITECTURE.md  DECISIONS.md  PERFORMANCE.md  DESIGN.md
```

## Licence

Licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for attribution: this project is based on frc971's
`apriltags_cuda` and contains code derived from AprilRobotics' `apriltag` (BSD-2-Clause): the tag family code tables and the decode
(`library/src/OwnDecode.*`). Upstream is used only by the optional validation tools, and its licence text is reproduced in NOTICE.
