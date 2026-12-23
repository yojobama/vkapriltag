# Polish and corner refinement on the GPU (2026-12-23)

Branch `perf/2026-12-gpu-refine-2`, from `main` 3d24092 (2.0.0-pre3) with the prototype `research/2026-12-gpu-refine` merged. Orange Pi 5 Plus,
Lumenvision stopped, frequencies fixed, A76 cores. ICRA = 11 boards with about 110 tags, decimation 2.

## Polish (`APRILTAG_VK_GPU_POLISH`, off by default)

`shaders/polish.comp` runs the whole fit of a tag in one workgroup; `gpu/GpuPolisher.*` gives the GPU a balanced share of the tags while the CPU
decodes. Tags with wide blur, motion blur or small cells stay on the CPU.

| ms per frame, polish on | 2.0.0-pre3 | CPU, four steps | with the GPU |
| --- | --- | --- | --- |
| ICRA d2, 4 threads | 17.6 | 15.5 | 10.2 |
| ICRA d2, 2 threads | not measured | 26.8 | 13.5 |
| ICRA d2, 1 thread | 58.1 | 49.7 | 21.1 |
| ICRA d1, 4 threads | 24.7 | 22.7 | 17.3 |
| dense-tags d2 (30 tags), 4 threads | 2.56 | 2.50 | 2.16 |

- Frames with few tags stay on the CPU and take the same time as before (within 1%); on the GPU they were 2 to 20% slower, hence the limit of 16.
- Four steps instead of six: same corpus errors, ICRA medians unchanged. Three steps raise the ICRA rotation median by 0.005 px.
- Accuracy: the whole corpus gives the CPU's percentiles, with the balanced share and with every suitable tag on the GPU (7,146 found, median
  0.0106 px, p95 0.0548 px); ICRA too (medians 0.276 and 0.192 px, p95 within 0.001 px).
- Shared memory limits how many workgroups run at once: less of it and 128 threads per workgroup took the fit from 10.8 to 5.5 ms.
- Not kept: reusing the normal matrix in later steps (0.3 ms less, overexposed median 0.018 to 0.024 px).

## Corner refinement (`APRILTAG_VK_GPU_REFINE`, off by default)

ICRA total: -0.3 to -2.3% at 4 threads, -10% at 3, -13% at 2, -17% at 1; decimation 1 at 4 threads +1.7%. The gate now counts candidates that
reach refinement, which removes the 1.7% loss at 1280x720. Together with GPU polish: +5% at 4 threads, -4% at 2.

## Hull: stays on the CPU

It adds 0.06 to 0.11 ms per frame; an empty submission costs about 0.10 ms.

## Checks

Orange Pi: ctest 57 of 57, 18 of 18 GPU tests with the options forced on, thread and address/undefined sanitisers clean, new test `facade_crowded`.
Default output against pre3: same tags in 77,569, largest move 0.0015 px.

RX 9060 XT (Windows, MSVC), after the restart: all tests pass, one skipped (DMA-BUF). The GPU polish and refinement need unified memory, so they do
not run there. Full corpus against pre3: same tags in 14,276, largest move 0.0025 px, and the same time.

Three trace tests first differed there; none was a detection bug:
- `unfused_*`: the prewarm thread's submission landed in the trace in 13 of 40 runs (pre2 as well). The test now turns it off.
- `integrated_like_d2`: the expected trace had the counting sort, which the profile did not switch on. It does now.
- `unfused_no_8bit_d2`: one blob fewer, rejected by the outline test (dd176af). Without that test the old trace matches. Recorded again.

## Open

- Whether the GPU polish should be on by default with polish. Untested on integrated GPUs other than the Mali-G610.
