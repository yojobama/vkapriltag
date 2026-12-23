# Memory layout, alignment and cache behaviour (2026-12-23)

Branch `perf/2026-12-memory`, from `main` de8d0ad. Orange Pi 5 Plus (Cortex-A76, Mali-G610), Lumenvision stopped,
frequencies fixed. ICRA = 11 boards of 2448x2048 with about 100 tags; 720p = 60 images; VGA = 99 images.

## What the measurements showed

- **Cache invalidation is cheap.** One call takes about 0.4 us for a counter, 0.6 to 0.9 us for 14 to 22 KB, 13 us (median)
  for 0.8 MB and 37 us for 2.3 MB. The largest is 0.2% of an ICRA frame.
- **TLB misses are negligible** (under 1 walk per 1000 cycles everywhere), so huge pages would not help.
- **Page faults**: none per frame after warm-up.
- **Unaligned loads** are common in the sampling code, which reads at arbitrary pixels; they cannot be aligned away.
- **Stalls**: the sampling functions spend 45 to 60% of their cycles in back-end stalls, but miss the L2 only 0.2 to 3
  times per 1000 cycles. Most of the stalls are therefore waits on arithmetic, not on memory.
- **System calls**: an ICRA frame made about 50 futex calls, most of them workers handing the pool's mutex to each other.
- **GPU rows**: widths of 2304 to 2448 cost the same per column whether or not rows start on a 64-byte line (GPU time per
  column within about 2%, with no pattern). A padded row stride is not worth building. Measured by width and GPU time,
  not with the Mali hardware counters.

## Kept

| Change | Effect on its own, four threads |
| --- | --- |
| Pool sleeps on 32-bit atomics (`std::atomic::wait`) instead of a mutex and two condition variables; hot counters on lines of their own | CPU part -6% at VGA, -3% at 720p; ICRA within noise |
| `PixelPass` prefetches 8 profiles (or 64 columns) ahead | ICRA CPU part -1.3 to -2%; distances 4 to 32 perform alike |
| `BoxRow2` stores whole 64-byte lines and prefetches 512 bytes ahead (NEON only) | 720p -1.1%, single-threaded ICRA -0.6% |
| Decimation shared by the pool from 256 KB instead of 1 MB | 720p -3.4%, VGA -1.5% |

## Dropped

| Idea | Result |
| --- | --- |
| One invalidate for all counters | -0.7% at VGA, within the spread; nothing elsewhere |
| Reused storage in `QuadDecode` | nothing |
| Candidates handed out in image order | nothing to +0.4% |
| Prefetching in `SampleFamily` | nothing |
| Prefetching in `ReadBorder` | ICRA CPU part +1.4%: slower |
| Points invalidated by the workers; extents copied only when needed | not built: the bounds are 0.2% and under 1 us |

## Result against `main`

Median of five interleaved rounds, total ms per frame.

| Set | Threads | main | new | |
| --- | --- | --- | --- | --- |
| VGA d2 | 4 | 0.4887 | 0.4852 | -0.7% |
| 720p d2 | 4 | 0.7424 | 0.7126 | -4.0% |
| ICRA d2 | 4 | 7.265 | 7.210 | -0.8% |
| VGA d1 | 4 | 0.6975 | 0.6942 | -0.5% |
| 720p d1 | 4 | 1.2804 | 1.2747 | -0.4% |
| ICRA d1 | 4 | 16.798 | 16.739 | -0.4% |
| VGA d2 | 1 | 0.5543 | 0.5535 | -0.1% |
| 720p d2 | 1 | 0.9672 | 0.9596 | -0.8% |
| ICRA d2 | 1 | 16.129 | 15.710 | -2.6% |
| VGA d2, 16 ms gap | 4 | 0.4957 | 0.4910 | -1.0% |
| 720p d2, 16 ms gap | 4 | 0.7554 | 0.7253 | -4.0% |

Differences under about 1% are close to the spread between rounds.

## Checks

- Corpus and ICRA at both decimations: the same tags in about 86,500 lines. Five lines differ, by under 0.002 px; `main`
  differs from itself in the same way on two of the three sets concerned.
- `ctest` on the Pi 54 of 54. Unit and facade tests clean under the thread sanitiser and the address and
  undefined-behaviour sanitisers.
- Pool: 52 million small batches in 45 s with correct sums (0.86 us each, was 0.99), also with several copies competing
  for the cores.
- x86-64: the CPU test groups pass in the emulator. Not built with MSVC, and not timed on x86.
