# Rejecting more blobs before the sort (branch perf/2026-12-blob-filter, 2026-12-22)

Orange Pi 5 Plus (Mali-G610, gcc 14.2, Release), lumenvision stopped and governors at `performance` for timings, builds interleaved. "Before" is
commit 845fb20. Not built with MSVC, not run on a desktop GPU, validation layers not run.

## What is wasted

Share of the sorted points in blobs that lead to a tag, each blob fitted and decoded on its own: ICRA 2020 27-28% at decimation 1 and 34-38% at
decimation 2; most tag scenarios 70-95%; `jpeg` 3-4%. About 80% of the wasted ICRA points at decimation 1 are in blobs that give no quad.

Features of every selected blob were dumped for the whole corpus and a quarter of ICRA 2020, with its outcome, before any shader was written.

| Feature | Range over blobs that lead to a tag (decimation 1 / 2) | Limit used |
| --- | --- | --- |
| points / bounding-box perimeter | 0.725-2.204 / 0.723-1.803 | at least 0.6 (upper limit stays 2.5) |
| net gradient per point | up to 0.455 / 0.597 | at most 0.7 |
| mean outward distance / (w h / (w + h)) | up to 1.033 / 1.074 (a whole outline: at most 1) | at most 1.2 |
| trace of the covariance / (w^2 + h^2) | from 0.079 / 0.079 (simulated outlines, whole: 0.085; up to a quarter covered: 0.073) | not used |
| sqrt(determinant) / trace | from 0.365 / 0.273 | not used |

The last one cuts most (48% of the ICRA points at decimation 1, at 0.365), but only because the corpus has no steeper tags: it would reject views foreshortened
beyond about 2.3:1, which the detector accepts. The defensible limit, 0.19 (about 5:1), cuts 10-15%.

## Variants timed

Total ms per frame, change against 845fb20:

| Set | Tight limits (0.65, 2.3, 0.65, 1.1) | Tight limits and moments | Committed limits |
| --- | --- | --- | --- |
| VGA d2 / d1 | -0.4% / -1.5% | 0.0% / -0.2% | -1.3% / -0.9% (0.528->0.521 / 0.710->0.704) |
| 720p d2 / d1 | -8.6% / -5.5% | -9.0% / -4.5% | -3.4% / -2.1% (0.864->0.835 / 1.402->1.372) |
| Mixed d2 / d1 | -1.4% / -1.8% | -4.0% / -3.1% | -1.5% / -0.9% (0.884->0.871 / 1.696->1.681) |
| ICRA 2020 d2 / d1 | -2.7% / -2.4% | -3.7% / -4.3% | -1.7% / -0.8% (10.139->9.962 / 19.503->19.350) |

- The tight limits lost no tag in the dump either, but real tags came within 4% of the upper fill limit and within 3% of the distance limit.
- The moments need three more 64-bit atomics per group of points: extents 1.31->1.82 ms, sort 2.65->1.93 ms at ICRA decimation 1. Their gain over
  the free sums is on the CPU, from fewer quad fits, and they cost time on VGA frames.
- GPU stages with the committed limits, ICRA 2020 decimation 1: sort 2.64->2.59 ms, scatter 0.745->0.730 ms, select unchanged at 0.069 ms.

## Checks

- Per-frame tag sets equal to 845fb20: corpus 4,203 frames at decimation 1, 2 and 4, and at decimation 2 with `HULL_QUAD` and `SMALL_RESCUE`; ICRA
  2020 all 255 frames at decimation 1 and 2. Found / false: 7129 / 0 and 7146 / 1, unchanged. Largest corner move 0.015 px, on 31 tags in all.
- ctest on the board: 52 of 52, after regenerating the Mali trace `unfused_no_8bit_d2` (its direct sort dispatch covers 7 blobs, not 8). The AMD trace
  of that name has the same line and was not regenerated: expect it to fail on that GPU until `GPU_TRACE_UPDATE=1` is run there.
- The limits come from the same images the check uses, except three quarters of ICRA 2020. Real footage of heavily covered tags was not tried.

## On top of the counting sort (branch perf/2026-12-sort-filter)

The sort is cheaper now, so the filter was timed again on it. Builds interleaved, order reversed every other round, medians of five rounds; total
ms per frame, change against `main` (6f3e94b, with the whole-pixel refinement):

| Images | main | counting sort | and filter | filter alone |
| --- | --- | --- | --- | --- |
| VGA d2 | 0.506 | 0.497 (-1.7%) | 0.494 (-2.4%) | -0.7% |
| VGA d1 | 0.734 | 0.705 (-4.0%) | 0.701 (-4.5%) | -0.5% |
| one per scenario d2 | 0.782 | 0.760 (-2.9%) | 0.746 (-4.7%) | -1.9% |
| one per scenario d1 | 1.351 | 1.301 (-3.7%) | 1.285 (-4.9%) | -1.2% |
| ICRA 2020 d2 | 9.279 | 8.850 (-4.6%) | 8.612 (-7.2%) | -2.7% |
| ICRA 2020 d1 | 19.570 | 18.457 (-5.7%) | 18.061 (-7.7%) | -2.1% |

The filter was faster in 29 of 30 paired rounds; most of its gain is now on the CPU, from fewer quad fits. Tag sets equal to `main` on the corpus at
decimation 1 and 2, with hull and rescue at 2, and on ICRA at 1 and 2; largest corner move 0.003 px. 15,000 stress frames 0 wrong, `ctest` 53 of 53.
