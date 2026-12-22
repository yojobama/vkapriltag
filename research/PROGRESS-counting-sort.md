# Counting sort of each blob's points by angle (branch perf/2026-12-counting-sort, 2026-12-22)

Orange Pi 5 Plus (Mali-G610 g24p0, gcc 14.2, Release), lumenvision stopped and governors at `performance` for timings, builds interleaved. "Before" is commit 845fb20.
Not built with MSVC, not run on a desktop or any other integrated GPU, validation layers not run.

## Where the sort's time went

Share of selected points by blob size:

| Images | up to 256 | 257 to 1,024 | above 1,024 |
|---|---|---|---|
| 99 VGA, decimation 2 / 1 | 26% / 22% | 61% / 35% | 13% / 44% |
| 60 at 1280x720, decimation 2 / 1 | 24% / 27% | 53% / 21% | 23% / 52% |
| 11 ICRA boards, decimation 2 / 1 | 39% / 35% | 45% / 49% | 16% / 15% |

Blobs of up to 256 points are ranked in one pass. The others took runs, merges and, for the first 64, two more dispatches.

## What was built

Blobs above 256 points, one workgroup each, in the dispatch that ranks the small ones:

1. count the points per angle bin (the largest power of two of bins that is at most the point count; the top bits of the 20-bit key),
2. prefix sum over the bins (per thread, then per 16 threads),
3. place each key and index in its bin,
4. rank each point among the keys of its bin and write its record there.

Equal keys keep the order of the input, as before. Bins and keys are in ordinary buffers, a blob's bins in the range of its points. The two
large-blob dispatches are not recorded, and the short runs of 9022990 are removed. On for integrated GPUs; `APRILTAG_VK_SORT_COUNTING=0` or a set
`APRILTAG_VK_SORT_SPLIT` gives runs and merges, 1,024 points long. One more buffer of 4 bytes per point of capacity.

## Results

GPU stages in ms, before -> after:

| Images | sort, decimation 2 | sort, decimation 1 | GPU sum, decimation 2 | GPU sum, decimation 1 |
|---|---|---|---|---|
| 99 VGA | 0.064 -> 0.050 | 0.091 -> 0.065 | 0.373 -> 0.359 | 0.558 -> 0.530 |
| 60 at 1280x720 | 0.082 -> 0.060 | 0.128 -> 0.082 | 0.475 -> 0.449 | 1.057 -> 1.008 |
| 13 crowded | 0.087 -> 0.069 | 0.158 -> 0.102 | 0.508 -> 0.488 | 1.141 -> 1.084 |
| 11 ICRA boards | 1.049 -> 0.618 | 2.638 -> 1.524 | 4.317 -> 3.869 | 13.585 -> 12.477 |
| rings (blobs of 15,000 / 29,000 points) | 0.766 -> 0.365 | 2.326 -> 0.882 | 2.391 -> 1.985 | 6.227 -> 4.775 |

The scatter stage is unchanged. Total ms per frame, CPU included:

| Images | decimation 2 | | decimation 1 | |
|---|---|---|---|---|
| 33 VGA | 0.568 -> 0.551 | -3.0% | 0.799 -> 0.769 | -3.8% |
| 60 at 1280x720 | 0.802 -> 0.781 | -2.7% | 1.378 -> 1.324 | -3.9% |
| mixed | 0.878 -> 0.837 | -4.7% | 1.688 -> 1.595 | -5.5% |
| 11 ICRA boards | 10.424 -> 9.987 | -4.2% | 20.499 -> 19.356 | -5.6% |

At 16 ms gaps the mixed set gains about 5% too (measured with the slightly slower first layout, see below).

Worst case, points crowded into few bins: long thin blobs are cut by the aspect limit, so the test is an L whose far corner carries a comb.

| Images | sort, decimation 2 | sort, decimation 1 |
|---|---|---|
| one such blob, 3840x2160 (14,800 / 29,600 points) | 0.390 -> 0.587 | 1.212 -> 1.188 |
| eight smaller ones, 3840x2160 | 0.863 -> 0.353 | 2.352 -> 0.705 |

The first is the only slowdown found.

## Tried and not kept

- Counting in the scatter pass (an atomic per point there, one loop fewer in the sort): sort about 3 us less, scatter 1 us more on small frames;
  ICRA boards at decimation 1: scatter 0.75 -> 0.84, sort 1.43 -> 1.36, no gain.
- Bins and keys in shared memory for blobs of up to 1,024 points: slower (ICRA, decimation 2: 0.669 against 0.574).
- Half as many bins: slower (0.695 against 0.617). Counting from 128 or 64 points: no gain on small frames, slower on ICRA (0.629 and 0.677).
- The sums in the merge sort's shared arrays instead of their own: ICRA 0.70 against 0.63.
- The prefix sum with subgroup operations: at most 0.004 ms on small frames in separate runs, not worth a second shader.

## Checks

- Every blob holds the same points as with the build of 845fb20 (a hash per frame), and a CPU recomputation of the angle finds no point out of
  order (tolerance 2 key units of 1,000,000), on 189 images and 5 synthetic ones at both decimations. The order within equal keys is not compared.
- Corpus (4,203 frames): the same tags in every frame at both decimations, 7,129 found and 0 false, 7,146 and 1. ICRA (255 images): the same tags.
  Largest corner change 0.0029 px, the usual run-to-run variation.
- 20,000 stress frames, two processes at once: 0 wrong. `ctest` 53/53; `golden_detections_sort_counting_off` is new.
- The trace golden `integrated_like_d2` of the RX 9060 XT was edited by hand and not run.
