# Thresholding on the CPU (2026-12-23)

Branch `perf/2026-12-cpu-threshold`, from `main` 058e9bd. Orange Pi 5 Plus (Mali-G610, g24p0), Lumenvision stopped,
frequencies fixed, pinned to the A76 cores. ICRA = 11 boards of 2448x2048 with about 100 tags.

## The change

`APRILTAG_VK_CPU_THRESHOLD=1` (off by default). The CPU already decimates the frame during the upload. `CpuThreshold` keeps a cached copy
of that image and also computes the block minima and maxima, the contrast floor, the bit masks and the list of cells with
contrast. It writes them into mapped buffers, and the GPU skips `block_minmax`, `noise_floor` and `threshold_block`.

It needs decimation 2 or 4, bit runs, CPU decimation and mapped coherent memory. Imported frames keep the shaders.
Without NEON the code is scalar.

## CPU cost of the step itself

Median time in ordinary memory, decimation 2:

| Frame | Threads | Decimation | With thresholding |
| --- | --- | --- | --- |
| VGA | 1 | 17.2 us | 34.4 us |
| VGA | 4 | 9.3 us | 21.9 us |
| 1280x720 | 1 | 75.2 us | 96.8 us |
| 1280x720 | 4 | 41.1 us | 50.2 us |

After a pause of 16 ms the step adds 5 to 27 us. The GPU stage takes 64 us (VGA) and 80 us (1280x720).

## Whole frames

Total per frame in ms, median of five interleaved rounds, option off and on:

| Frames | Threads | Off | On | Change |
| --- | --- | --- | --- | --- |
| VGA | 4 | 0.477 | 0.436 | -8.7% |
| VGA, 16 ms between frames | 4 | 0.484 | 0.443 | -8.3% |
| VGA | 1 | 0.549 | 0.514 | -6.4% |
| 1280x720 | 4 | 0.689 | 0.644 | -6.6% |
| 1280x720, 16 ms between frames | 4 | 0.706 | 0.657 | -6.9% |
| 1280x720 | 1 | 0.938 | 0.919 | -2.1% |
| 1920x1080, enlarged 1280x720 images | 4 | 0.817 | 0.759 | -7.2% |
| 1920x1080, enlarged 1280x720 images | 1 | 0.937 | 1.001 | +6.9% |
| 1920x1080, crops of ICRA | 4 | 3.256 | 3.230 | -0.8% |
| 1920x1080, crops of ICRA | 1 | 7.769 | 7.856 | +1.1% |
| ICRA | 4 | 6.746 | 6.766 | +0.3% |
| ICRA | 1 | 15.338 | 15.691 | +2.3% |
| ICRA, decimation 4 | 4 | 3.122 | 3.108 | -0.5% |

CPU time used per frame, over all threads: VGA 649 to 646 us, 1280x720 1,091 to 1,122 us (+3%).

The gain falls with the pixels each thread has to handle: thresholding is a small part of a large frame's GPU time, while
the CPU's cost grows with the frame. Without the option, times match `main`.

## Checks

- Unit test `threshold`: the four outputs equal the shaders' steps written out pixel by pixel, for seven sizes.
- Tags equal to `main` on VGA, 1280x720, ICRA (decimation 2 and 4), odd widths and worst-case patterns.
- Corpus and ICRA at decimation 2, 43,251 lines: one line differs, by less than 0.0001 px.
- Stress: 9,540 frames in three processes at once, no run with other tags.
- `ctest` 55 of 55 with the option off, 37 of 37 with it on (without the recorded GPU traces and plans, which describe
  the default). Thread, address and undefined-behaviour sanitisers clean with it on. x86-64 CPU tests pass in the emulator.

Not measured: other GPUs, the desktop, and the timing of pipelined mode, where the step runs on one thread.

## If it became the default

A limit on pixels per thread would be needed. The measurements suggest on up to about 0.5 million pixels per thread, on
integrated Arm GPUs only.
