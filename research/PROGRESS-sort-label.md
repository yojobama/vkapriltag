# hull_quad cost, and the sort and labelling stages on the Mali (branch perf/2026-12-sort-label, 2026-12-22)

Orange Pi 5 Plus (Mali-G610 g24p0, gcc 14.2, Release), lumenvision stopped and governors at `performance` for timings, configurations interleaved.
Not built with MSVC, not run on the desktop GPU, validation layers not run. "Before" is commit 7190cfc.

## hull_quad

Total ms per frame, off -> on. All of it is CPU time.

| Images | Off | On | |
|---|---|---|---|
| one per scenario, decimation 2 | 0.851 | 0.883 | +3.7% |
| one per scenario, decimation 1 | 1.654 | 1.703 | +3.0% |
| clutter-only, decimation 2 | 0.974 | 1.024 | +5.1% |
| busy-background, decimation 2 | 1.201 | 1.257 | +4.7% |
| border-occlusion, decimation 2 | 0.689 | 0.776 | +12.7% |
| many-tags, decimation 2 | 0.926 | 0.939 | +1.4% |

It finds 58 more tags at decimation 2 (all in `border-occlusion`), no new false ones. It exceeds the 5% / 0.02 ms gate that kept
small-tag rescue off. The default was not changed.

## What was changed

1. Sort: runs of 256 points for the first 64 selected blobs of up to 4,096 points. One workgroup sorting 1,024 points held up the stage while
   other cores were idle.
2. Sort: `select_blobs` lists the blobs of more than one run (lean tail), so their runs no longer wait for the small blobs.
3. Threshold: the `cell_args` dispatch is gone; the threshold pass writes the labelling arguments.
4. Labelling: `uf_merge` does not write the convergence flag when nothing reads it (integrated GPUs, `UF_VERIFY` off).
5. Labelling: `uf_init_scan` needs no shared memory or barrier in 16-thread groups; if the driver splits the group, a thread walks left instead.
6. The retry path (`UF_VERIFY`) clears the large-blob list, and the barrier before indirect dispatches also covers the clears.

## Results

GPU stages in ms, 99 VGA images (timestamps on):

| | threshold | labelling | sort | sum |
|---|---|---|---|---|
| decimation 2, before | 0.0669 | 0.0840 | 0.0978 | 0.4207 |
| decimation 2, after | 0.0595 | 0.0835 | 0.0637 | 0.3794 |
| decimation 1, before | 0.0920 | 0.1966 | 0.1539 | 0.7101 |
| decimation 1, after | 0.0907 | 0.1887 | 0.0909 | 0.6381 |

Total ms per frame:

| Images | Before | After | |
|---|---|---|---|
| VGA, decimation 2 | 0.552 | 0.530 | -4.1% |
| VGA, decimation 1 | 0.855 | 0.786 | -8.0% |
| mixed, decimation 2 | 0.979 | 0.923 | -5.8% |
| mixed, decimation 1 | 2.029 | 1.979 | -2.5% |
| mixed, decimation 2, 16 ms gaps | 0.996 | 0.936 | -6.0% |
| ICRA boards, decimation 2 / 1 | 10.763 / 22.086 | 10.768 / 22.022 | 0% |

## Checks

- Corpus at decimation 1 and 2: the same tags in every frame, corners within 0.0025 px (the usual run-to-run variation). ICRA subset unchanged. A
  synthetic frame with blobs of up to 30,000 points gives the same dump.
- 45,000 stress frames against fence-made results, alone and two at once: 0 wrong.
- `ctest` 51/51, also under GPU load. The `unfused` trace tests failed under load before this change too (45 of 45), as the keep-alive thread's
  submissions landed in the trace; the test now switches the keep-alive off.
- `tests/gpu_trace/AMD-Radeon-RX-9060-XT/integrated_like_d2.txt` was edited by hand and has not been checked on that GPU.

## Open

- **One `ctest` run did not finish within 200 s** under GPU load, with its output lost. It did not come back in more than 60 rounds of the suite or
  its GPU tests under load, and the kernel logged no GPU fault. Cause unknown; the build before this change was tested for 19 rounds only.
- Labelling at decimation 1 is still the largest stage (0.19 ms), then the boundary points (0.13 ms).
