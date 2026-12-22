# Corner refinement on whole pixels (branch perf/2026-12-axis-refine, 2026-12-22)

Orange Pi 5 Plus (RK3588, Mali-G610, gcc 14.2, Release), lumenvision stopped and governors at `performance` for timings, configurations interleaved.
"Before" is commit 845fb20, measured as `APRILTAG_VK_PROFILE_FEATURES=31` on the same build. Not built with MSVC, not run on x86 or a desktop GPU.

## The method

The bilinear passes read 27 or more interpolated taps per profile and repeat with narrower windows. `PixelPass` reads each pixel once.

1. A profile follows the pixel row or column nearest the side's normal, one per row or column (at most 512 per side).
2. The edge is the centre of mass of the differences between neighbouring pixels, which is exact for an area-sampled edge.
3. The window is up to 4 px, or 0.45 cell, either side. Cells of 6 px or more are smoothed over three rows (1 2 1), against noise and JPEG.
4. If more than 10% of the profiles touch a window end, or the mean ramp is wider than 0.6 cell, the quad is blurred: it is left as it was
   and gets the bilinear passes.

## Time

Median ms per frame, before -> after:

| Images | CPU part | Total |
|---|---|---|
| VGA d2 | 0.130 -> 0.087 (-33%) | 0.550 -> 0.510 (-7.3%) |
| one per scenario d2 | 0.235 -> 0.213 (-9%) | 0.804 -> 0.783 (-2.6%) |
| one per scenario d1 | 0.207 -> 0.185 (-11%) | 1.380 -> 1.356 (-1.7%) |
| ICRA 2020 boards d2 | 5.466 -> 4.343 (-21%) | 10.422 -> 9.323 (-10.6%) |

## Accuracy

The full corpus finds the same tags in every frame: 7129 at d1 (0 false), 7146 at d2 (1 false), before and after. p95 worst-corner error at d2:
large-tags 0.043 -> 0.017 px, many-tags 0.041 -> 0.020, noise-free 0.043 -> 0.021, steep-angle 0.055 -> 0.028, one-tag 0.038 -> 0.017,
jpeg 0.070 -> 0.064, noise 0.079 -> 0.071, underexposed 0.136 -> 0.124.

Worse: border-occlusion median 0.204 -> 0.238 at d2 (p95 unchanged; 0.448 -> 0.189 at d1), range p95 0.100 -> 0.102 at d2, blur p95
0.068 -> 0.070 at d1, underexposed p95 0.128 -> 0.129 at d1.

ICRA 2020 subset: all 12860 and 18634 fully visible tags found; median 0.016 -> 0.014 px (random) and 0.023 -> 0.021 px (rotation).
Detections with wrong corners, all on tags cut by the frame: 16 -> 14 at d1, 13 -> 11 at d2.

## Tried and left out

- 96 profiles per side: large-tags p95 0.060, worse than before; the number of profiles is what makes long sides accurate.
- A second, narrower whole-pixel pass: 5 to 10% of the CPU part for no gain in accuracy.
- Lobe cut of 10% or 20%, squared weights: worse on sharp images.
- The bilinear passes' 25% limit for touching profiles: border-occlusion p95 1.08 -> 2.91 px.
- Smoothing at every size: dense-tags and small-tags lose part of the gain.

## A crash found on the way

`geom::BlockInside` computed `xi + 1`. On Arm a coordinate far outside the image converts to INT_MAX, the sum wraps, the check passes and the
bilinear passes read outside the image. It predates this branch. Fixed; `TestHostileQuads` (unit_edges) covers it, also built with the address and
undefined-behaviour sanitizers.

## Checks

ctest 52/52; goldens of d1, d2, polish and rescue-hull regenerated, features15 unchanged; polish and rescue + hull on the full corpus: same tags;
15,000 stress frames 0 wrong (before the last two fixes to bounds and overflow).
