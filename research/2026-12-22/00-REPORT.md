# vkapriltag 2.0: what is left, what NAPA 1.0.0 offers, and new papers

22 December 2026. Desk research only: nothing was built, run or measured, and the Orange Pi was not contacted.

Evidence labels: **checked** = confirmed in our code or on the primary source during consolidation; **traced** = one
reviewer followed it in the code or records; **claimed** = the author's own figure, not reproduced. Sizes: S, M, L.

## 1. Summary

**2.0.0 is not ready to tag.** `v2.0.0-pre2` (19 November) builds and CI on `main` is green, but these stand in the way:

1. **Licence provenance of the "NAPA ideas" code is undocumented**, and that code is on by default (section 2).
2. **The public `Detector` has real defects**, including frames decoded from the wrong pixels (section 3.1).
3. **A default correction may damage corner accuracy** on tags that are not our own renders (section 3.2).
4. **False detections on the Orange Pi are unexplained**: 35 / 23 at decimation 2 / 1, against 1 / 0 published (section 3.3).
5. **Packages lack licence files and dependencies, and headline timings are from v1.10.0** (sections 3.4, 3.5).

NAPA's most useful lessons are in testing, then accuracy; its speed-ups mostly act on work our GPU does. The two-month
paper window is thin: one paper bears directly on our corner accuracy, and none improves a GPU stage.

## 2. Licence provenance: settle first

**Answered on 22 December, after this report was written:** the project's author states that NAPA's source was not read during the session of
2 November. This is recorded in `DECISIONS.md`. The text below is the state before that answer.

NAPA is GPL-3.0; we ship under Apache-2.0. Facts, not a legal conclusion:

- NAPA's repository was cloned to `ext/NAPA` on 2 November at 17:28 (**checked**, reflog).
- The profile corner fit was committed at 18:27 (702d47f) and ten more NAPA items by 18:55 the same evening (**checked**).
- Our record calls them "Ideas from NAPA" and "NAPA-derived items" (archive 8ac, 201decd). It never says whether they came
  from documentation or source. For another GPL project it does say the code was not read.
- NAPA's report of 11 November says our "corner refinement is adapted from Napa's" (**checked**; its author's statement).
- `napa_eval.c` sets `min_border_cells = 22`; our border pre-check uses 22 of 28. Origin not recorded.
- No wording was found saying code was ported. The two sources were **not** compared.
- Local logs of that session no longer exist. The commits link to it:
  <https://claude.ai/code/session_016t8kDsAKt9xg4xgFMK2YZj>

Affected and on by default: profile refinement and its features (including clip bias), grey margin, third bit, family limits,
border pre-check, dark reject, side-one-out.

**Recommended:** (a) establish from memory or that session what was read; (b) if only documentation was, record it in
`DECISIONS.md`; (c) if source was read, or it stays unknown, take legal advice and choose between a licence or written
statement from NAPA's author and an independent rewrite by someone who has not seen the source. Releases since 1.10
probably contain the same code. NAPA's QuestNav licence covers that project only and gives us nothing.

Also: `tools/napa_corpus/napa_eval` compiles NAPA into a local tool. It is outside the normal build and packages, but its
files carry no licence note. Add one and do not distribute the binary.

**How this research was kept clean:** only NAPA's release notes, PR text, docs, issues and benchmark reports were read; no
source, diffs, local clone, or its code review document. Some PR prose contains thresholds and function names; none are repeated
here. Implement from this report and the independent sources, not from NAPA's PRs.

## 3. Required for 2.0

### 3.1 Defects in the public API

| # | Defect | Evidence | Size |
|---|---|---|---|
| 1 | Pipelined mode with a custom stride packs every frame into one buffer, which the next call overwrites before the earlier frame is decoded | `Detector.cpp` `Run`, `FramePipeline.cpp`; **checked** | S-M |
| 2 | Pipelined mode keeps the caller's pointer after `Detect()` returns; the public header does not say so. Python releases the buffer on return, so use-after-free is possible | `Detector.h`, `vkapriltag.i`; **checked** | S document, M copy |
| 3 | `ImportDmaBufFrame(yuyv=true)`: the CPU decoder reads the YUYV buffer as packed grey | `Detector.cpp`; **traced** | M, or remove `yuyv` |
| 4 | Vulkan failures, including device lost, give `kRuntime`, not `kDevice`; an indivisible frame size also gives `kRuntime` | `Guard`, `CheckVk`; **checked** (frame size **traced**) | M |
| 5 | `polish` is silently ignored in tracking mode | `Detector.cpp`; **checked** | S |
| 6 | `Flush()` at depth 2 returns the oldest frame, not the last, and leaves old detections when empty | `Detector.cpp`; empty case **checked**, depth 2 **traced** | S |

Each needs a regression test; the current tests miss 1, 2, 3 and 6.

**Decide before the API freezes:** reject `stride < width` and a negative or NaN `tag_size` (now it just turns pose off); allow
a custom `max_hamming`; document corner order, pixel convention and duplicate-ID behaviour; expose or remove `TagPosePair`;
list devices; release imported frames; whether environment variables should still override explicit options.

### 3.2 Clip-bias correction: possible accuracy defect

NAPA's published run of our **v1.10.1** on ICRA 2020 (**claimed**; report text **checked**):

| Set | Our worst-corner median | NAPA | Our "wrong" detections, d1 / d2 |
|---|---|---|---|
| Random | 0.320 / 0.321 px | 0.023 px | 80 / 72 (NAPA 0) |
| Rotation | 0.256 / 0.256 px | 0.033 px | 1 / 0 |

It blames a correction that assumes a border exactly one cell wide. Our `ClipBias` makes that assumption, is on by default, and
runs whenever white reaches 250 **or** black falls to 4 (**checked**), so clean synthetic images trigger it. Our corpus cannot
show the fault because its borders are exact. "Wrong" there includes corners over 8 px off, so not all are false IDs.

**Outcome (later on 2026-12-22): confirmed and fixed**, see `research/PROGRESS-clip-bias-event-poll.md`. The "wrong" detections in our run
were all real tags cut by the frame edge, none a false ID.

**Test:** ICRA random and rotation on the current head with `APRILTAG_VK_PROFILE_FEATURES` at 31 and 23, and classify the wrong
detections. **If confirmed:** require payload edges to show the same shrink, or turn the correction off by default. Turning it off
costs accuracy on overexposed frames (0.07 back towards 0.22 px).

### 3.3 False detections on the Orange Pi

**Outcome (later on 2026-12-22): stale test data.** With a clean copy of the corpus the Pi gives 1 / 0, as published, and `hull_quad`
finds 58 more tags at d2 with no more false ones.

The Pi scores 35 false at d2 and 23 at d1, also in baseline builds; 34 of the 35 are in `obstruction` (**traced**). The Pi's corpus
copy differs, so this may be a truth mismatch or a real ARM/Mali fault. Copy the desktop corpus and truth across, compare
hashes, and rerun. This also blocks turning on `hull_quad`, which raises the Pi's count to 63 / 61.

### 3.4 Packaging, CI and documentation

- **Must:** install `LICENSE` and `NOTICE` (no install rule, **checked**); declare package dependencies including the Vulkan
  development package; write a `## 2.0.0` changelog section; add install, `find_package` and 1.x migration guides to the README.
- **Should:** run tests in the release workflow; export the C++20 requirement; add CI for Windows, SWIG, sanitizers and ARM; test
  Java and C# or call them experimental; correct the README's test count and its stride contradiction.
- **Limits to state plainly:** CI uses a software Vulkan driver, and only an RX 9060 XT and a Mali-G610 have been measured.

### 3.5 Measurements

- README timings are v1.10.0: desktop 0.356 / 0.299 ms and Pi 1.058 / 0.743 ms (d1 / d2). Newer partial results exist (desktop d2
  0.243 ms), but no complete 2.0 run at both decimations was found.
- "NAPA is 3.6 times faster" (README, `PERFORMANCE.md`, `DESIGN.md`) compares NAPA 0.5.1 with our old 0.328 ms. Re-measure or remove.
- No repeat of the full 1.10 validation-layer and upstream-tool checks is recorded for a 2.0 tag.
- White regions are 4-connected here and 8-connected upstream; the effect on touching-tag boards was never measured.

### 3.6 Defaults

- `hull_quad`: strongest candidate (border-occlusion d2 43.0 to 68.3%, about +2% Pi time), once 3.3 is resolved.
- `small_tag_rescue` and `polish`: keep opt-in. Polish takes the Pi from 0.73 to 1.32 ms.
- `side_one_out`: never triggered on the corpus and once marked "drop"; justify or remove.

Unmerged branches: nothing valuable was found that is not already rejected or superseded.

## 4. NAPA 0.6.0 to 1.0.0

Version 1.0.0 was released on 21 December. All figures are NAPA's claims on its own benchmarks. PR n is
`https://github.com/zwatx/NAPA/pull/n`.

### 4.1 Worth taking, best first

| # | Idea | Their evidence | Ours today | Size, risk | Independent source |
|---|---|---|---|---|---|
| 1 | Gate regressions per tag and per scenario | PR 51: found 2 lost tags that totals hid | Strict check gates overall figures only | S-M, low | Paired testing (McNemar) |
| 2 | Check for corners shrinking evenly | PR 73: 0.5 px shrink had passed | Mean offset cancels it | S, low | Similarity fit (Umeyama 1991) |
| 3 | Third-party images; blur in linear light; near-miss codes | PR 20, 73, 82 | Own renderer, no gamma | M, low | ICRA 2020 set |
| 4 | Cross-check exposure shrink with payload edges | See 3.2 | No payload check | S, low | Own derivation |
| 5 | Fuzzing, sanitizers and planted faults in CI | PR 50: 44 of 48 faults had passed | Partial, manual | M, low | libFuzzer |
| 6 | Pose covariance and an ambiguity measure | `docs/poses.md` | Second pose internal only | S-M, none for detection | IPPE; Jacobian propagation |
| 7 | Correct blur with camera gamma | PR 85: gamma 2.2 streaks 0.845 to 0.202 px | Absent | M-L, low | Lin and Zhang, CVPR 2005 |
| 8 | Tags touching at corners (AprilGrid) | PR 21: 81.8 to 96.9% | Unmeasured | S to measure, M-L to fix | AprilTag 3 (BSD) |
| 9 | Find missing board tags from decoded neighbours | PR 69: +1,101 tags, 0 new wrong IDs | Absent | M, moderate | Reprojection of a known board |
| 10 | Tags cut by the frame edge | PR 22: +38 over 9,535 frames | Absent | M, moderate | None found |
| 11 | Work cap and "work skipped" counter | PR 63: p95 2.62 to 1.79 ms on clutter | Partial caps, not reported | S counter, M cap | Anytime algorithms |
| 12 | Largest job first across workers | PR 29, 35 | Proposed in October, not built | S, gain unproven | Graham 1969 |

**Later, with care:** using cell reliability to correct bits (PR 61) found 585 more tags but has the highest false-ID risk. Build
random and near-miss code sets first.

**Skip:** labelling, threshold and row-reading speed-ups (our GPU does these); overlapping pyramid levels (no CPU pyramid); worker
spinning (already rejected here); whole-picture soft decoding (their docs warn it can invent tags); shadow pass (a second GPU pass).

### 4.2 Where we stand

- On our corpus, NAPA 1.0.0 claims 98.56% recall and 0.0188 / 0.0794 px median / p95. That set has 9,991 tags; ours in
  `PERFORMANCE.md` has 7,348 (97.0 / 97.3%), so **the figures cannot be compared directly**.
- In its November same-set run, v1.10.1 found 97.8 / 98.0% against NAPA's 98.2%. Our median error was equal or lower in every
  scenario except blur, motion blur and border occlusion. Blur handling has since improved.
- NAPA claims 20% less time on one core and 46% less on four threads since 0.6.2 on a Raspberry Pi 5. Expect it to stay ahead on
  ordinary frames; dense, noisy and large frames are our best ground (inference).

**A fair rerun needs:** the same 9,991-tag set; NAPA at 1 and 4 threads and minimum sizes 32, 22 (its new default) and 16; our d1 and
d2; continuous and camera-rate timing; p95, p99 and CPU time; and a fix to our runner, which lacks a thread option and a compiler
flag NAPA's docs require.

## 5. Papers, 22 October to 22 December 2026

| Paper | Date | Use for us | Size |
|---|---|---|---|
| Shi, Chen, [Subpixel marker refinement with edge spread functions](https://doi.org/10.1109/cisp-bmei72961.2026.11818812), CISP-BMEI 2026 | Registered 15 Dec | **Most relevant.** Fits all marker pixels with a nearest-edge blur model; claims 0.029 px mean, simulated. Close to our `polish`; may be a cheaper formulation. Abstract only read | M |
| Lardinoit et al., [SteinPnP](https://arxiv.org/abs/2611.15437) | 11 Nov | Represents both planar poses with weights; supports adding covariance and likelihood to our output | S-M |
| Zeng et al., [Motion-blurred QR decoding](https://arxiv.org/abs/2610.34788) (code MIT) | 26 Oct | Curved, per-corner motion model; 5.8 s per photo, so an idea only | M-L |
| Quesada Conejero et al., [Marker dictionary generation](https://doi.org/10.3390/jimaging12110538) (code **GPL-3.0**) | 29 Oct | Only for users who choose new tags | S-M |
| Chen et al., [PnP*](https://arxiv.org/abs/2610.31797) (code MIT) | 22 Oct | Offline reference for pose tests | S |

A borderline sixth is [multi-AprilTag fusion](https://doi.org/10.1109/crc71048.2026.11809666): conference in September, registered on
8 December. No GPU paper in the window improves a stage we have.

**Gaps:** Semantic Scholar was rate-limited, IROS and CVPR 2026 were not browsed in full, and paywalled papers were judged on abstracts.

### Software released in the same window

- **[apriltags-fast](https://github.com/bouk/apriltags-fast)** (9 Nov): CPU detector, claims 24.19 to 12.88 ms at 1080p on one thread.
  BSD-2-Clause (its LICENSE.md, **checked**). A safer reference than NAPA for a CPU path on
  small frames. No ARM timings.
- **[apriltag-bench](https://github.com/mcarbonne/apriltag-bench)** (20 Dec, MIT): 43 scenes with truth, all 9 families. Good for 2.0 validation.
- **Upstream AprilTag [PR 450](https://github.com/AprilRobotics/apriltag/pull/450)** (merged 13 Dec): about 12% faster, same output. Name
  the commit in any comparison.
- **[Kraid](https://www.collabora.com/news-and-blog/news-and-events/panfrost-is-now-using-kraid.html)**, Mesa's new default Mali compiler
  (26 Oct): grounds to retest PanVK. No integer or atomic results published, and `ImportHostFrame` would not work there.
- **Arm GPU Best Practices 4.0** (26 Oct): contents could not be read automatically; our notes cite 3.4.

## 6. Suggested order

1. Settle provenance (section 2). It decides whether refinement work is a fix or a rewrite.
2. Fix the six API defects, with tests, and take the API decisions.
3. Test clip bias on ICRA, and trace the Pi false detections.
4. Add the per-tag gate and scale check, `apriltag-bench`, ICRA and AprilGrid scenes.
5. Fix packaging and documentation; publish pre3.
6. Time pre3 on both machines and against NAPA 1.0.0, repeat the validation-layer runs, update the figures, and tag 2.0.0.

After 2.0: covariance, gamma-aware blur, board recovery, frame-edge tags, a CPU path for small frames, PanVK.

**For the Orange Pi 5 Plus runs:** stop `lumenvision.service` and restart it afterwards; set governors to `performance` and restore
them; interleave runs; log temperature; put a timeout on every remote test; add 1080p frames, which its corpus lacks.
