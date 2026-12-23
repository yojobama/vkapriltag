# Faster thresholding, hull and polish code (2026-12-23)

Branch `perf/2026-12-vector-2`, on top of `perf/2026-12-cpu-threshold` (e9892b7). Orange Pi 5 Plus, Lumenvision stopped, frequencies
fixed, pinned to the A76 cores. ICRA = 11 boards of 2448x2048 with about 100 tags.

## CPU thresholding (`APRILTAG_VK_CPU_THRESHOLD=1`)

- Four rows are decimated, copied and reduced to block minima at a time, while they are in the L1 cache.
- The contrast floor's histogram is counted by each thread, in four parts: most blocks have the same range, and every increment waited
  for the one before.
- The 3x3 fold keeps the columns of the previous cell in registers: 6 loads per 16 blocks instead of 18.
- No allocations per frame.

| Total, decimation 2 | Threads | GPU | CPU before | CPU now |
| --- | --- | --- | --- | --- |
| VGA | 4 | 0.479 | 0.435 | 0.430 ms |
| 1280x720 | 4 | 0.691 | 0.644 | 0.640 ms |
| 1920x1080, few tags | 4 | 0.842 | 0.774 | 0.764 ms |
| ICRA | 4 | 6.773 | 6.844 | 6.812 ms |
| VGA | 1 | 0.550 | 0.516 | 0.513 ms |
| 1280x720 | 1 | 0.942 | 0.924 | 0.912 ms |
| 1920x1080, few tags | 1 | 0.947 | 1.016 | 0.981 ms |
| ICRA | 1 | 15.402 | 15.733 | 15.552 ms |

Large frames on one thread are still slower than with the shaders.

## Hull (`HULL_QUAD=1`)

- Outlier test: starts with the side that the points before lay at, and stops once all four points are near it.
- Points beside an edge are packed with a table lookup, the angle vote takes eight bins from one register, the angles' sines are tabulated.

Time the hull adds per frame: ICRA 0.203 to 0.129 ms (4 threads) and 0.44 to 0.25 ms (1 thread); border-occlusion 0.065 to 0.062 ms and
0.152 to 0.147 ms, where most of it is the refinement of the extra tags.

## Polish (`APRILTAG_VK_POLISH=1`)

- Pixels are sorted by whether the classes in their window change along u, along v or both. On ICRA tags 83% change along one axis only: they need one
  normal distribution instead of two, and 4 of the 16 columns of the normal equations are zero.
- `BuildFit` first collects the pixels near a boundary without branches (9,600 looked at, 1,060 kept on ICRA), then treats those densely.
- `Evaluate`: large residuals are listed and weighted afterwards instead of in a branch; running sums in named variables, which the compiler
  kept in memory when they were an array; array pointers in locals; blocks of 256 pixels instead of 128.
- Motion blur: coverage from the boundaries between cells instead of from the cells; the taps' steps are worked out once per pass.

Time polish adds per frame (ms, decimation 2):

| Set | Threads | Before | Now | Change |
| --- | --- | --- | --- | --- |
| ICRA | 4 | 15.38 | 11.71 | -24% |
| ICRA | 1 | 60.75 | 45.73 | -25% |
| ICRA, decimation 1 | 4 | 15.36 | 11.68 | -24% |
| motion-blur | 4 | 1.80 | 1.43 | -20% |
| motion-blur | 1 | 2.93 | 2.25 | -23% |
| blur | 1 | 1.49 | 1.18 | -21% |
| 1280x720 | 1 | 0.39 | 0.32 | -17% |

## Accuracy

Corpus and ICRA, decimation 1 and 2, about 38,800 tags each: the same tags in every frame.

- Default and hull: the largest corner move is 0.003 px (run-to-run noise).
- Polish: 1.1% of the tags move by more than 0.02 px, at most 0.69 px. Found and false detections, and the ICRA medians and p95, are as before
  (one p95 is 0.002 px lower). One corpus median changes by more than 0.001 px: border-occlusion, 0.123 to 0.127 px.

Checks: `ctest` with the new unit tests `threshold` and `polish`; thread, address and undefined-behaviour sanitisers with thresholding,
polish and hull on; x86-64 CPU tests in the emulator. With polish forced on, `golden_detections*` and `facade_tracking` fail in the old code
too: they compare with unpolished corners.

## Tried, not kept

- Reciprocal and square root estimates with two refinement steps instead of divisions: 5% more CPU time on ICRA with polish. The A76 divides faster.
- Weighting all residuals without a branch: 10% slower with the estimates, 6% with divisions.
- One division for two reciprocals: no difference. Blocks of 64 pixels: 6% slower; 512: 1% faster on ICRA, slower on 1280x720.
- Leaving out the test for boundaries out of reach with motion blur: 8% slower.
