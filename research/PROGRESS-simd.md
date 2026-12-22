# Vector code in the CPU part (2026-12-23)

Branch `perf/2026-12-simd`, against `main` 09992b2. Orange Pi 5 Plus, A76 cores pinned to their highest clock, lumenvision stopped.

## Profile before (`perf`, one thread, share of all user cycles; the ICRA column includes about 40% PNG decoding by `vk_eval`)

| Function | 720p subset d2 | ICRA d2 | ICRA d1 |
|---|---|---|---|
| `ProfilePass` | 20.1 | 10.2 | 7.3 |
| `PixelPass` | 3.7 | 7.0 | 6.0 |
| `ClipBias` with `PayloadShrink` | 0.6 | 12.8 | 10.4 |
| `SampleFamily` | 3.5 | 5.5 | 4.3 |
| `LevelPass` | 5.3 | - | - |
| `CpuDecimate` | 5.2 | 1.7 | - |
| `SegmentMomentsAbout` | 1.2 | 1.6 | 3.6 |
| grouping and fit lambda in `QuadDecode::Decode` | 1.1 | 1.4 | 3.1 |

At VGA the CPU mostly waits for the GPU, so nothing here shows in its total.

## Changes

- `BlendTaps` stored four separate 32-bit words and loaded them as one vector, a pattern that cannot be forwarded from the store buffer.
  `SampleLine` joins them in general registers and keeps positions and weights in vectors. `LevelPass` samples each profile once, not twice.
- `ClipBias` mapped each of 33 taps through the homography (a division each). It now maps the ends and samples evenly in pixels.
  `PayloadShrink` sampled every payload cell once per direction; it now does so once.
- `PixelPass`: `LobeKernels.h`. Same integers as the scalar form.
- `QuadFitF32`: NEON `Pass1`, `Pass2`, `Unpack`, bit-equal to the scalar lanes.
- Blob spans: doubling steps and a binary search, not a read of every point.
- `SampleFamily`: the white and black border sums run side by side. Bit-exact.
- `CpuDecimate` shared by the pool from 1 MB, except in pipelined and asynchronous tracking modes, where the pool may be busy.

## Total per frame (median of five interleaved rounds, ms)

| Set | Threads | main | branch | |
|---|---|---|---|---|
| ICRA boards d2 | 4 | 8.270 | 7.323 | -11.5% |
| ICRA boards d2 | 1 | 19.067 | 16.683 | -12.5% |
| ICRA boards d1 | 4 | 17.135 | 16.425 | -4.1% |
| ICRA boards d1 | 1 | 29.609 | 27.003 | -8.8% |
| 720p subset d2 | 4 | 0.752 | 0.739 | -1.8% |
| 720p subset d2 | 1 | 0.809 | 0.760 | -6.0% |
| VGA d2 | 4 | 0.460 | 0.460 | -0.2% |
| VGA d1 | 4 | 0.656 | 0.652 | -0.7% |

## Checks

- Corpus and ICRA: the same tags in every frame (38,776 at d1, 38,793 at d2). Corner error of ICRA unchanged (median/p95 0.014/0.059 and
  0.021/0.078 px). 41 and 43 tags move by more than 0.01 px, the largest by 0.58 px: overexposed tags at the threshold of the clip correction,
  which now falls on the other side. Overexposed median error 0.059 to 0.060 px, underexposed p95 0.124 to 0.122 (d2) and 0.129 to 0.124 (d1).
- `ctest` 54 of 54 on the Pi, with a new group `unit_kernels` (vector against scalar forms).
- Address and undefined-behaviour sanitisers: unit tests, ICRA boards and the 720p subset at d1 and d2 without a report.
- SSE2: library and unit tests cross-compiled for x86-64 and the CPU groups run in qemu, all pass. Not timed; MSVC not built.

## Tried, not kept

- Splitting the full-frame copy at decimation 1 over the pool: no gain.
- `-mcpu=cortex-a76` (via `VKAPRILTAG_TUNE`) on top of this code: a further 1 to 3%. Stays opt-in, as the binary then needs that CPU.
