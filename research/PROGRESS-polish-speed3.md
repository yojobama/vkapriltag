# Polish speed, third round (2026-12-22)

Branch `perf/2026-12-polish`. Orange Pi 5 Plus (RK3588, four A76 cores), GCC 14.2. Baseline: 9dbfda9 with the worker pool fix.

## What changed in `PolishFit.cpp`

- Four-lane vector type `V4`. The normal distribution is computed (series and Abramowitz-Stegun 26.2.17), not looked up.
- Pixels whose window holds at most one boundary per axis come first and are evaluated four at a time without branches: the class
  coverage is a bilinear polynomial whose coefficients come from a table of the four corner classes.
- `BuildFit` clips each row to the tag, discards with one floor per axis, and reads window classes from a table.
- `Evaluate` works in blocks of 128 pixels; the normal equations use 4 x 4 column tiles on AArch64.
- Motion blur: four taps at a time; boundaries out of reach of all four skip the distribution.
- The last allowed iteration computes only its cost.

## Time inside polish (us per tag, one thread, d2, instrumented builds)

| Set | before | after |
|---|---|---|
| one-tag | 314 | 202 |
| dense-tags | 370 | 242 |
| range | 466 | 306 |
| overexposed | 683 | 432 |
| ICRA boards | 821 | 480 |
| blur | 1210 | 742 |
| motion-blur | 3215 | 1446 |

## Time added per frame (ms, d2, median of 3 interleaved runs of the per-image median)

| Set | 1 thread | | 4 threads | |
|---|---|---|---|---|
| one-tag | 0.257 -> 0.231 | 1.12x | 0.268 -> 0.233 | 1.15x |
| dense-tags | 11.05 -> 7.02 | 1.58x | 3.04 -> 2.06 | 1.48x |
| small-tags | 0.818 -> 0.552 | 1.48x | 0.381 -> 0.253 | 1.50x |
| range | 0.411 -> 0.262 | 1.57x | 0.414 -> 0.263 | 1.58x |
| overexposed | 1.296 -> 0.818 | 1.58x | 0.761 -> 0.474 | 1.61x |
| blur | 0.977 -> 0.758 | 1.29x | 0.473 -> 0.382 | 1.24x |
| motion-blur | 2.129 -> 1.172 | 1.82x | 1.647 -> 0.871 | 1.89x |
| ICRA boards | 90.3 -> 52.9 | 1.71x | 23.1 -> 13.6 | 1.69x |

## Accuracy

Corpus at d1 and d2: the same number of tags found and false in all 23 scenarios, median and p95 corner error equal to within 0.001 px.
ICRA: 12860/12860 and 18634/18634 found, medians and p95 equal to within 0.001 px. `ctest` 53/53.

Polish makes the ICRA corners worse, before and after this change; by a wide margin; the cause was not looked into:

| ICRA set, d2 | without polish, median / p95 (px) | with polish |
|---|---|---|
| random | 0.014 / 0.059 | 0.276 / 0.588 |
| rotation | 0.021 / 0.078 | 0.192 / 0.338 |

## Not done

- Motion blur is still 60% model evaluation. A closed form for a segment-blurred single edge would save the taps, but changes the model.
- ICRA tags need 8 evaluations each.
- Desktop (SSE2, MSVC) was not built or timed.

## Also tried: reject candidates at the frame edge

All wrong ICRA detections are on tags cut by the frame. Rejecting quads within 2 px (d1) or 4 px (d2) of the edge would remove all 14 and
11 of them, and also 92 and 106 correct tags. Not done.
