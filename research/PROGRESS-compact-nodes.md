# Dense node tables for the bit-run labelling (2026-12-23)

Branch `perf/2026-12-compact-nodes`, from `main` af9c7bf. Orange Pi 5 Plus (Mali-G610, g24p0), Lumenvision stopped,
frequencies fixed. ICRA = 11 boards of 2448x2048 with about 100 tags; 720p = 60 images; VGA = 99 images.

## The change

`parent[]` and `blob_size[]` had an entry per pixel, although a node is a run within a 16-pixel word and most words hold
one or two. Every word therefore took up a 64-byte cache line of each table for 4 to 8 useful bytes.

1. A node is now numbered by the position of its run among the runs of its word (a bit count) instead of by pixel.
2. The tables hold the first runs of all words, then all second runs, and so on, so the entries in use lie together.
3. Words are numbered cell by cell (4 by 4 words), so the first runs of a cell share one cache line.
4. The shaders use additions and carries in place of shifts where they can (see the costs below).

Links still only go to lower numbers, so the union-find works as before and finds the same blobs. The worst case needs as
many entries as there are pixels, as before (rounded up to whole cells).

## What operations cost on the Mali-G610

Cycle estimates of the driver (`VK_KHR_pipeline_executable_properties`, only in libmali g29p1), for 64 operations:

| Operation | Cycles |
| --- | --- |
| add, subtract, compare, select | 1 |
| and, or, xor, shift, 32-bit multiply, bit field extract | 4 |
| bitCount, bitfieldReverse, findMSB | 4 |
| findLSB | 8 |

An `and` with an inverted operand, and a shift followed by a logic operation, count once.

## GPU stages, ms

| Set | Labelling | Boundary | All stages |
| --- | --- | --- | --- |
| VGA d2 | 0.067 -> 0.063 | 0.059 -> 0.056 | 0.359 -> 0.353 |
| 720p d2 | 0.096 -> 0.083 | 0.081 -> 0.077 | 0.448 -> 0.430 |
| VGA d1 | 0.143 -> 0.125 | 0.098 -> 0.091 | 0.532 -> 0.506 |
| 720p d1 | 0.325 -> 0.279 | 0.207 -> 0.185 | 1.002 -> 0.933 |
| ICRA d2 | 1.159 -> 0.724 | 0.842 -> 0.704 | 3.803 -> 3.243 |
| ICRA d1 | 4.131 -> 2.404 | 2.977 -> 2.442 | 12.255 -> 10.002 |

## Whole frame, ms, four threads, median of five interleaved rounds

| Set | main | new | |
| --- | --- | --- | --- |
| VGA d2 | 0.4846 | 0.4749 | -2.0% |
| 720p d2 | 0.7133 | 0.6887 | -3.4% |
| ICRA d2 | 7.270 | 6.728 | -7.5% |
| VGA d1 | 0.6965 | 0.6691 | -3.9% |
| 720p d1 | 1.2818 | 1.2135 | -5.3% |
| ICRA d1 | 16.893 | 14.637 | -13.4% |
| VGA d2, 16 ms gap | 0.4921 | 0.4843 | -1.6% |
| 720p d2, 16 ms gap | 0.7253 | 0.7062 | -2.6% |

Synthetic 1280x720 patterns at decimation 1 without the adaptive floor (three rounds): noise -19%, one-pixel columns
-29%, one-pixel rows -24%, checkerboard -51%, two-pixel columns -30%, comb -42%, serpentine -25%.

## Tried and dropped

- Dense tables with the old bit arithmetic: ICRA faster, but the boundary stage 10 to 20% slower and 720p d1 4.6% slower
  in total.
- 1, 4 or 8 of a word's first runs side by side, row by row: 2 and 4 were best of 2, 4, 8 and 16; one per word with the
  words of a cell together beats them all.
- `findLSB` as `findMSB(v & -v)`, and branches in place of a multiply: slower.
- The boundary shader in 32 registers instead of 46, which lets Mali run twice as many threads: the stage got 12 to 22%
  slower, because each point then reads its root again. Memory is the limit there, not threads.
- Points written direction by direction instead of pixel by pixel: later stages merge fewer neighbours, slower.

## Checks

- Corpus and ICRA at both decimations: the same tags in about 86,500 lines; five lines differ slightly, the usual
  run-to-run noise.
- Widths and heights off the 16 and 64 pixel grid, and the synthetic patterns with a tag inside, with and without the
  adaptive floor: no difference.
- 14,310 frames in three processes at once: the same tags in every run.
- `ctest` on the Pi: 54 of 54.
- Not run on the desktop GPU, other integrated GPUs or with the validation layers. Bit runs are off by default on
  discrete GPUs.
