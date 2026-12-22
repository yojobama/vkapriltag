# Labelling on bit-mask runs (branch research/2026-12-labelling, 2026-12-22)

Orange Pi 5 Plus (Mali-G610 g24p0, gcc 14.2, Release), lumenvision stopped and governors at `performance` for timings, configurations interleaved.
"Before" is commit 9022990. Not built with MSVC, not run on the desktop GPU or any other integrated GPU, validation layers not run.

## The algorithm

The old labelling keeps a union-find node per pixel and writes, merges and flattens every one. The new one has a node per run.

1. `threshold_block_u8` stores two bits per pixel, white and black, in place of a byte. Neither bit: ambiguous.
2. A node is the first pixel of a run within a 16-pixel word. A pixel's node follows from its word with `findMSB`, so inner pixels are never
   written.
3. `uf_runs_init`: a run points at the run it continues to the left, else at the first run it touches in the row above (inside the cell).
4. `uf_runs_merge`: `top & bottom` gives the overlaps of two rows; one union per overlap, leaving out those step 3 linked.
5. `uf_runs_count`: each node is pointed at its root and adds its length.
6. `blob_diff_runs`: shifts and ANDs give the boundary pixels of a word; blob sizes are looked up once per run.

Roots are still the smallest pixel index of the component, so the blobs are identical to the old ones.

## Sources

Read for ideas; no code was taken.

- BMRS, Lee, Allegretti, Bolelli, Grana 2021 (CPU, runs in bit masks):
  https://iris.unimore.it/bitstream/11380/1247510/6/2021_IVPR_Fast_Run_Based_Connected_Components_Labeling_for_Bitonal_Images.pdf
- FLSL on GPUs, Lemaitre, Hennequin, Lacassagne (runs per line, warp masks): https://largo.lip6.fr/~lacas/Publications/ICASSP21_CCA_GPU.pdf
- HA4, GTC 2019 (run-based, 4-connected):
  https://developer.download.nvidia.com/video/gputechconf/gtc/2019/presentation/s9111-a-new-direct-connected-component-labeling-and-analysis-algorithm-for-gpus.pdf
- Review by Bolelli et al. (block-based methods win, for 8-connected binary images, which this is not):
  https://iris.unimore.it/retrieve/a031cde1-6b22-43db-b3c7-45a5a254c791/A_State-of-the-Art_Review_With_Code_About_Connected_Components_Labeling_on_GPUs.pdf

## Results

Total ms per frame (`vk_eval`, frames back to back), before -> after:

| Images | Decimation 2 | Decimation 1 |
|---|---|---|
| VGA | 0.531 -> 0.525 (-1.2%) | 0.791 -> 0.708 (-10.5%) |
| VGA, 33 ms between frames | 0.538 -> 0.531 (-1.4%) | 0.800 -> 0.715 (-10.6%) |
| one per scenario (9) | 0.925 -> 0.878 (-5.1%) | 1.993 -> 1.694 (-15.0%) |
| ICRA boards (4) | 10.77 -> 10.05 (-6.7%) | 21.96 -> 19.25 (-12.3%) |

GPU stages in ms (timestamps on), before -> after:

| Images | Labelling | Boundary | All stages |
|---|---|---|---|
| 99 VGA, decimation 2 | 0.083 -> 0.067 | 0.053 -> 0.059 | 0.380 -> 0.372 |
| 99 VGA, decimation 1 | 0.190 -> 0.141 | 0.132 -> 0.097 | 0.642 -> 0.557 |
| 60 at 1280x720, decimation 2 | 0.123 -> 0.097 | 0.086 -> 0.082 | 0.509 -> 0.473 |
| 60 at 1280x720, decimation 1 | 0.507 -> 0.327 | 0.327 -> 0.206 | 1.351 -> 1.056 |
| 13 crowded, decimation 1 | 0.627 -> 0.377 | 0.403 -> 0.229 | 1.559 -> 1.142 |
| 11 ICRA boards, decimation 1 | 4.99 -> 4.12 | 4.61 -> 2.97 | 16.38 -> 13.61 |

## Where it is slower

Synthetic 1280x720 images at decimation 1 with the adaptive contrast floor turned off; with it on, the floor removes them. Sum of the stages,
before -> after: noise 5.8 -> 6.3, one-pixel columns 12.2 -> 16.9, one-pixel rows 6.0 -> 7.3, comb 6.1 -> 6.8, serpentine 3.6 -> 4.3.
"Before" and "after" come from two runs. Runs this short leave a word nothing to skip.

The boundary pass is also slower on the smallest frames (320x240), where the longest word decides its time.

## Tried and dropped

- 4, 8 or 16 threads per word in the boundary pass: 2 is best at 320x240, 1 from about 640x360 up.
- Linking to the run up to 16 words to the left: no change.
- Reusing the last looked-up root, one counter update per subgroup, loading a pixel's roots side by side: all slower.
- One counter update per pixel in the boundary pass: the pass itself was fine, but neighbouring points were scattered over the list and the
  extents pass went from 1.58 to 2.85 ms on ICRA, which cancelled the gain.

## Checks (Pi)

- `ctest`: 52 of 52 (one new: the goldens with `BIT_RUNS=0`).
- Corpus, 4,203 frames per decimation: 7,129 / 7,146 tags found and 0 / 1 false at decimation 1 / 2, as before; the same tags in every frame.
- ICRA, 255 images: the same tags, misses and wrong detections.
- Widths that are not a multiple of 16 (8 crops, 176 images per decimation) and 17 crowded images: the same tags.
- Corners at most 0.007 px apart, in at most 17 tags per run; two runs of the old build also differ in a few lines.
- 51,000 stress frames, three processes at once for 36,000 of them: 0 wrong.
