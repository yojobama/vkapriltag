# Hull quad speed (2026-12-23)

Branch `perf/2026-12-hull`, on 8a793dd. Orange Pi 5 Plus, four A76 cores, `HULL_QUAD=1`.

## Changes

- `OutlineTest` in `select_blobs` stays on with `hull_quad`. It had been switched off as a precaution and never measured.
- `WorthHullFit` (points, extent, aspect) runs before the cap of 6. Before, on ICRA only 1.9 to 2.5 of the 6 tries passed it.
- Edges are found in one parallel pass, the sides fitted in a second (one task per side). Most frames have one or two such blobs, so one task per
  blob was in effect serial.
- `FitHullSide` keeps the points beside the edge once; the vote, the band and the moments read only those.
- The angle vote tries 0, +-1, +-3, +-6 and +-9 degrees, and the two angles beside +-3, +-6 and +-9 only if the points within reach could beat the
  best so far. The bound is exact: the winner is the one the full sweep of 21 finds.
- NEON for the point selection and `HasOutliers`. The outlier test did not get measurably faster.

## Total time per frame (ms, median of 3 interleaved runs of the per-image median)

| Decimation / threads | Set | hull off | before | after |
|---|---|---|---|---|
| 2 / 4 | border-occlusion | 0.623 | 0.725 (+16.4%) | 0.684 (+9.9%) |
| 2 / 4 | jpeg | 1.905 | 2.000 (+4.9%) | 1.960 (+2.8%) |
| 2 / 4 | busy-background | 0.826 | 0.874 (+5.8%) | 0.841 (+1.7%) |
| 2 / 4 | ICRA boards | 8.254 | 8.719 (+5.6%) | 8.369 (+1.4%) |
| 1 / 4 | border-occlusion | 1.063 | 1.294 (+21.7%) | 1.171 (+10.1%) |
| 1 / 4 | jpeg | 5.154 | 5.237 (+1.6%) | 5.212 (+1.1%) |
| 1 / 4 | busy-background | 1.491 | 1.585 (+6.4%) | 1.524 (+2.2%) |
| 1 / 4 | ICRA boards | 17.064 | 17.866 (+4.7%) | 17.213 (+0.9%) |
| 2 / 1 | border-occlusion | 0.621 | 0.802 (+29.1%) | 0.771 (+24.1%) |
| 1 / 1 | border-occlusion | 1.058 | 1.345 (+27.1%) | 1.276 (+20.6%) |

On border-occlusion part of what is left is the refinement of the extra tags the hull finds (157 instead of 99 at decimation 2).

## Checks

Corpus and ICRA at decimation 1 and 2 with the hull on: 38,880 and 38,851 tags, the same tags in every frame, largest corner move 0.0001 px.
`ctest` 53 of 53. The x86 paths were changed too but not built or run.

## Tried, not kept

- Stopping the vote once a line holds 90% of the points: never happens on covered borders, where the inner outline lies in the strip too.
- Four tries per frame instead of six: same tags, no clear difference in time.
