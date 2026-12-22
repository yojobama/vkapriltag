# Clip bias, Pi false detections and Mali speed (branch fix/2026-12-facade-defects, 2026-12-22)

All on the Orange Pi 5 Plus (Mali-G610 g24p0, gcc 14.2, Release). Timings with lumenvision stopped, all CPU governors at `performance`,
configurations interleaved. Not built with MSVC, not run on the desktop, no CI run.

## Clip bias

ICRA 2020 (evaluation only, licence unknown, not in the repository): every third image, 134 of 400 random and 121 of 361 rotation.
Median / p95 worst-corner error in px; both decimations agree to 0.003 px, decimation 1 shown. Every fully visible tag was found in all runs.

| Set | Before | Correction off | Now |
|---|---|---|---|
| random | 0.312 / 0.668 | 0.016 / 0.056 | 0.016 / 0.059 |
| rotation | 0.257 / 0.307 | 0.023 / 0.083 | 0.023 / 0.083 |

`PayloadShrink` measures how far the payload's edges moved. Payload shrink over border shrink: p2 to p98 -0.16 to 0.16 on ICRA, 0.50 to 1.48
on `overexposed`; the threshold is 1/3. Corpus: tags found and false detections unchanged at decimation 1 and 2, `overexposed` unchanged,
`underexposed` p95 0.136 -> 0.128 (d1). Averaging both estimates gained under 0.005 px and was dropped.
"Wrong" on random (corner over 8 px off): 16 (d1), 13 (d2); the listed ones (first 12 of each) are all real tags cut by the frame.
Unit test `edges` (`TestClipBias`): fails on the old library for borders of 0.93 and 1.07 cells, and with the correction off for clipping.

## False detections on the Pi

Clean corpus copy: decimation 1 finds 7129 with 0 false, decimation 2 finds 7146 with 1 false (`family16h5`), equal to the desktop.
The earlier 35 / 23 came with an older corpus copy that had more frames than its lists; how it arose was not traced.
`hull_quad` at decimation 2: `border-occlusion` 99 -> 157 found, no new false detection. Its time was not measured.

## Mali speed

Total ms per frame, 9 mixed images, original library against this one:

| | Before | After | |
|---|---|---|---|
| decimation 2, back to back | 1.023 | 0.984 | -3.8% |
| decimation 1, back to back | 2.099 | 2.031 | -3.2% |
| decimation 2, 16 ms gaps | 1.091 | 0.991 | -9.2% |

- Event against word polling: equal within 1%. Stress at decimation 2 against fence-made results: 50,000 frames alone and 3 x 17,000 at once,
  0 wrong, largest corner move 0.0000 px. The Vulkan validation layers were not run.
- Dumps at decimation 1 differ in 14 to 19 of 1188 frames between any two runs, also of the old wait; at most 0.002 px, same tags.
- `SPIN_WAIT`: about -1% back to back, -7% with gaps. `KEEPALIVE_MS=0` and pinning the caller: no clear gain.
- `REFINE_ABORT=0.25`: about -1% total, corpus counts unchanged, but ICRA random wrong corners 16 -> 18 (d1), 13 -> 18 (d2). Left off.

GPU time per stage in ms (timestamps on; 99 VGA images):

| | threshold | labelling | boundary | sort | rest | sum |
|---|---|---|---|---|---|---|
| decimation 2 | 0.067 | 0.085 | 0.053 | 0.098 | 0.119 | 0.422 |
| decimation 1 | 0.092 | 0.196 | 0.131 | 0.154 | 0.137 | 0.710 |

Thresholding on the CPU could save at most the threshold column, less its own cost. Sort is the largest stage at decimation 2, labelling at 1.
