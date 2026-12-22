# Profile of 280b9ae and four experiments (2026-12-22)

Orange Pi 5 Plus (Mali-G610, gcc 14.2, Release), lumenvision stopped and governors at `performance` for timings, configurations interleaved.
Not built with MSVC, not run on a desktop GPU.

## Where the time goes

ms per frame; GPU stages from timestamps, CPU for the quad fit, refinement and decoding on four threads.

| Stage | VGA d2 | 720p d2 | 720p d1 | ICRA 2020 d2 | ICRA 2020 d1 |
| --- | --- | --- | --- | --- | --- |
| threshold | 0.064 | 0.080 | 0.196 | 0.270 | 0.862 |
| labelling | 0.066 | 0.096 | 0.322 | 1.132 | 4.007 |
| boundary | 0.059 | 0.081 | 0.207 | 0.840 | 2.962 |
| hash and extents | 0.042 | 0.052 | 0.099 | 0.670 | 2.129 |
| scatter and sort | 0.080 | 0.093 | 0.121 | 0.792 | 2.014 |
| the rest | 0.045 | 0.046 | 0.052 | 0.068 | 0.100 |
| GPU sum | 0.356 | 0.448 | 0.996 | 3.771 | 12.074 |
| CPU | 0.083 | 0.201 | 0.174 | 4.181 | 5.217 |

Refinement is about 70 to 80% of the work per candidate quad. On ICRA d1, 1.40 million boundary points are written and 0.28 million are in selected blobs.

## Kept: the projective map of the clip-bias test is set up once per quad

`ClipBias` and `PayloadShrink` worked out the map's eight coefficients again for every sample. ICRA 2020: CPU 4.184 -> 3.613 ms (-14%) at
decimation 2 and 5.231 -> 4.670 (-11%) at 1; total -6.6% and -3.2%. No change on VGA and 720p, where little is clipped. The same tags in every
corpus and ICRA frame, corners within 0.0015 px; `ctest` 53 of 53.

## Not kept (prototypes on research/2026-12-profile-2, 4c9abb0)

- **Inner edges left out in the boundary pass.** A white blob around a black one has the smaller root, as roots are the smallest pixel index; pairs
  the other way round are inner edges, which `select_blobs` rejects later. By roots alone: ICRA total -7.4% / -12.0% (d2 / d1), small frames
  within about 1%, but one tag of border-occlusion is lost: a strip over its top edge joins the black border and starts above the quiet zone.
  With the leftmost column as a second sign no tag is lost on the corpus at decimation 1 and 2, but tracking it costs small frames time:

  | Images | root and column, against main | of that, the map change |
  | --- | --- | --- |
  | VGA d2 / d1 | +1.5% / +1.8% | 0% |
  | one per scenario d2 / d1 | +1.6% / +3.0% | 0% |
  | ICRA 2020 d2 / d1 | -10.7% / -10.6% | -6.6% / -3.2% |

  Whether it pays depends on the number of boundary points, which is not known when the commands are recorded.
- **Ending refinement early** when the quad after the first bilinear pass fails the border and dark checks: no gain (-0.2 to +1.3% total).

## For a decision: polish of blurred tags only

`polish` for every tag adds 75 to 100% to a VGA or 720p frame at decimation 2, and 336% on ICRA. Limited to tags that the level pass refined
(blurred), at decimation 2:

| Scenario | p95 now | blurred only | every tag |
| --- | --- | --- | --- |
| motion-blur | 0.189 | 0.073 | 0.073 |
| blur | 0.070 | 0.042 | 0.039 |
| range | 0.102 | 0.102 | 0.045 |
| overexposed | 0.291 | 0.291 | 0.047 |
| underexposed | 0.124 | 0.124 | 0.102 |

ICRA frames, which have no blurred tags, take the same time; the VGA set takes 22% longer (8 of its tags are polished, about 1.4 ms of wall time each)
and the 720p set 52%. Including every tag that the bilinear passes refined also brings range to 0.045, at 27 to 55% more time on these sets.
Adding clipped tags halves the median of overexposed (0.059 -> 0.027) but not its p95 (0.281).

Recall with the options that exist, decimation 2: `hull_quad` and `small_tag_rescue` find 7228 tags against 7146 (border-occlusion 157 against 99, range
375 against 351) with 0 false against 1. Their cost was not timed again.
