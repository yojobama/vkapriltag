# Corner refinement on the GPU (2026-12-23)

Branch `research/2026-12-gpu-refine`, from `main` af9c7bf. Orange Pi 5 Plus, driver g24p0, Lumenvision stopped,
frequencies fixed. ICRA = 11 boards of 2448x2048 with about 100 tags and 286 to 372 candidates per frame.

## What could be saved

Refinement results were recorded and replayed, so a step cost nothing. Total per frame, four threads:

| Replayed | VGA d2 | 720p d2 | ICRA d2 | ICRA d1 |
| --- | --- | --- | --- | --- |
| Everything in `RefineEdges` | -7.2% | -18.2% | -24.4% (1.77 ms) | -10.4% (1.75 ms) |
| `PixelPass` and `ClipBias` | -4.0% | -2.7% | -13.3% (0.97 ms) | -5.9% (0.99 ms) |
| `PixelPass` alone | -3.6% | -2.1% | -6.2% | -2.5% |
| `ClipBias` alone | +0.8% | -0.1% | -6.6% | -3.1% |

The rest is `ProfilePass`, `LevelPass` and their repeats, for the half of the candidates whose whole-pixel pass fails.
`ClipBias` needs the refined corners and `ProfilePass` needs to know that `PixelPass` failed. On the GPU the first two
passes follow each other in one submission, so nothing returns to the CPU in between.

## What it costs on the GPU

`tools/gpu_refine_probe` runs `refine_sides.comp` (the whole-pixel pass and line fit, a workgroup per side) and
`refine_clip.comp` (corners and clipped exposure, a workgroup per quad) on recorded candidates.

| Per ICRA frame, 232 to 421 candidates | Time |
| --- | --- |
| Empty submission, polled, 0.5 ms after the last | 0.10 ms |
| Frame read from a storage buffer, whole call | 1.01 to 1.52 ms |
| Linear R8 image through the texture unit, whole call | 0.79 to 1.18 ms |
| Tiled image, whole call | 2.44 to 2.83 ms, of which the copy into it is 1.63 |
| Writing the frame to the linear image (CPU) | 0.55 ms; 0.10 ms at 1280x720 |

At 1280x720 with 1 to 17 candidates a call takes 0.13 to 0.15 ms, against 0.02 ms to save: small frames always lose.
Corners agree with the CPU: median 0.0002 to 0.0004 px, at most 0.001 px.

Run one after the other, the call costs as much as it saves. It has to overlap with work on the CPU.

## Integrated version

`APRILTAG_VK_GPU_REFINE` (off by default), `gpu/GpuRefiner.*`. The frame is written to the image while the first GPU
phase runs. The GPU takes the last 75% of the candidates; the CPU starts at the front, uses a GPU result where there is
one and computes the rest itself, so it never waits. Frames with fewer than 64 candidates, and the first frame after
one, stay on the CPU. Synchronous mode only.

Median total, ms per frame, process not pinned:

| Set | Threads | off | on | | Without the upload (bound) |
| --- | --- | --- | --- | --- | --- |
| ICRA d2 | 4 | 7.303 | 6.949 | -4.8% | -6.5% |
| ICRA d2, two earlier runs | 4 | 7.323, 7.260 | 6.975, 7.023 | -4.7%, -3.3% | |
| ICRA d2 | 3 | 8.223 | 7.635 | -7.1% | -10.1% |
| ICRA d2 | 2 | 10.068 | 8.982 | -10.8% | -12.8% |
| ICRA d1 | 4 | 16.906 | 16.943 | +0.2% (-0.9% in an earlier run) | -0.6% |

- The CPU part falls by 12 to 15% at four threads, but writing the frame slows the first GPU phase by 2.5%.
- With the whole process pinned to the four big cores the gain disappears (+0.4 to +5%): the driver's own threads then
  compete with the workers. Each further batch wakes them again, so the candidates go in one batch.
- Shares of 60 to 100% and two batches performed alike or worse.

Final version, four interleaved rounds, four threads: ICRA d2 7.374 to 7.054 ms (-4.3%), VGA d2 unchanged (0.4805,
0.4797), **720p d2 0.710 to 0.722 ms (+1.6%)**. The 64-candidate switch is thus not enough at 720p. The likely cause,
not confirmed, is cluttered images with many candidates that are not tags.

## Checks

- Option on against off, corpus and ICRA at both decimations: the same tags in 77,569, the same scores (ICRA all found,
  wrong 11 at d2 and 14 at d1, median and p95 0.014 and 0.059, rotation 0.021 and 0.078). Two tags moved by more than
  0.01 px, both at d1, the largest by 0.17 px; not looked into. Which candidates the GPU refines depends on timing, so
  corners can differ slightly between runs.
- `ctest` 54 of 54 with the option off and on. No test has a crowded frame, so the suite does not reach the GPU path;
  the ICRA comparison does.

## Decision

Below the 5% set as the limit at four threads (-3.3 to -4.8% at d2 in four runs, nothing at d1), and 720p loses with
the option on. Not proposed for `main`; the code stays on this branch. It is worth more where the detector may use only
two or three threads (-7 to -11%, one run each).

What could change that:

- A camera buffer the GPU can sample directly (dma-buf) removes the upload: up to -6.5% at four threads, by the bound.
- `ProfilePass` on the GPU as well: about as much CPU time again, but with several dependent repeats.
- Leaving a cluttered frame on the CPU by the share of candidates that succeeded in the last one.

Not measured: driver g29p1, a 16 ms gap between frames, other GPUs, sanitisers, energy.
