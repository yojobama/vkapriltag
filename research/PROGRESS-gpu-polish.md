# Polish and corner refinement on the GPU (2026-12-23, in progress)

Branch `perf/2026-12-gpu-refine-2`, from `main` 3d24092 (2.0.0-pre3) with the prototype `research/2026-12-gpu-refine` merged. Orange Pi 5 Plus,
Lumenvision stopped, frequencies fixed, A76 cores. ICRA = 11 boards with about 110 tags, decimation 2. Not merged, not pushed.

## Polish (`APRILTAG_VK_GPU_POLISH`, off by default)

`shaders/polish.comp` runs the whole fit of a tag in one workgroup; `gpu/GpuPolisher.*` gives the GPU a balanced share of the tags while the CPU
decodes. Tags with wide blur, motion blur or small cells stay on the CPU.

| ICRA total, polish on | 2.0.0-pre3 | CPU, four steps | with the GPU |
| --- | --- | --- | --- |
| 4 threads | 17.6 | 15.5 | 10.2 ms |
| 2 threads | not measured | 26.8 | 13.5 ms |
| 1 thread | not measured | 49.9 | 20.8 ms |

- dense-tags (30 tags per frame, 4 threads): 2.40 to 2.12 ms. Frames with 1 to 3 tags were slower on the GPU, hence the limit of 16 tags. These
  were measured before the balancing was fixed.
- Four steps instead of six: same corpus errors, ICRA medians unchanged. Three steps raise the ICRA rotation median by 0.005 px.
- Accuracy with every suitable tag on the GPU: as the CPU on ICRA and the corpus, except overexposed (p95 0.209 px), which was a 16-bit overflow.
  After the fix five sets including overexposed match; the whole corpus was not scored again.
- Shared memory limits how many workgroups run at once: less of it and 128 threads per workgroup took the fit from 10.8 to 5.5 ms.
- Not kept: reusing the normal matrix in later steps (0.3 ms less, overexposed median 0.018 to 0.024 px).

## Corner refinement (`APRILTAG_VK_GPU_REFINE`, off by default)

ICRA total: -0.3 to -2.3% at 4 threads, -10% at 3, -13% at 2, -17% at 1; decimation 1 at 4 threads +1.7%. The gate now counts candidates that
reach refinement, which removes the 1.7% loss at 1280x720. Together with GPU polish: +5% at 4 threads, -4% at 2.

## Hull: stays on the CPU

It adds 0.06 to 0.11 ms per frame; an empty submission costs about 0.10 ms.

## Checks

ctest 57 of 57, 18 of 18 GPU tests with the options forced on, thread and address/undefined sanitisers clean, new test `facade_crowded`. Default
output against pre3: same tags in 77,569, largest move 0.0015 px. MSVC builds; its GPU tests need a PC restart (hung driver).

## Open

- Final timing table and ICRA scores with the balanced share (`fg.sh`) were interrupted by the PC restart: run again.
- Score the whole corpus again with all tags on the GPU, after the overflow fix.
- CHANGELOG, ARCHITECTURE 6.4 and DECISIONS entries; whether the GPU polish should be on by default with polish.
- After the restart: GPU tests on the RX 9060 XT, pre2 against main, desktop figures for the README.
