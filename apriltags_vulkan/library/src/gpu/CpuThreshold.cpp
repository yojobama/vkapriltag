#include "vkapriltag/gpu/CpuThreshold.h"

#include "vkapriltag/common/WorkerPool.h"
#include "vkapriltag/gpu/CpuDecimate.h"

#include <algorithm>
#include <array>
#include <cstring>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define VKA_THRESHOLD_NEON 1
#else
#define VKA_THRESHOLD_NEON 0
#endif

namespace apriltag_vulkan {

CpuThreshold::CpuThreshold(const Settings &settings) : s_(settings) {
  dw_ = s_.width / s_.decimation;
  dh_ = s_.height / s_.decimation;
  bw_ = (dw_ + 3) / 4;
  bh_ = (dh_ + 3) / 4;
  stride_ = (dw_ + 63) / 64 * 64;
  block_stride_ = stride_ / 4 + 2 * kBorder;
  pixels_.resize(size_t(stride_) * bh_ * 4);
  mins_.assign(size_t(block_stride_) * (bh_ + 2), 255);
  maxs_.assign(size_t(block_stride_) * (bh_ + 2), 0);
  cells_.resize(size_t(stride_ / 64) * bh_);
}

void CpuThreshold::DecimateRows(const uint8_t *grey, uint8_t *decimated, uint32_t y0, uint32_t y1) {
  if (y0 >= y1) return;
  uint8_t *rows = pixels_.data() + size_t(y0) * stride_;
  CpuDecimate(grey + size_t(y0) * s_.decimation * s_.width, s_.width, (y1 - y0) * s_.decimation, s_.decimation, s_.box,
              false, rows, stride_);
  if (stride_ == dw_) {
    std::memcpy(decimated + size_t(y0) * dw_, rows, size_t(y1 - y0) * dw_);
    return;
  }
  for (uint32_t y = y0; y < y1; ++y) {
    uint8_t *row = pixels_.data() + size_t(y) * stride_;
    std::memcpy(decimated + size_t(y) * dw_, row, dw_);
    // The last block of a row repeats the edge pixel.
    std::memset(row + dw_, row[dw_ - 1], bw_ * 4 - dw_);
  }
}

void CpuThreshold::DecimateBand(const uint8_t *grey, uint8_t *decimated, uint32_t first, uint32_t last) {
  const uint32_t y1 = std::min(last * 4, dh_);
  if (y1 < last * 4) {
    // The last row of blocks repeats the last row of pixels, which DecimateRows writes first.
    DecimateRows(grey, decimated, y1 / 4 * 4, y1);
    for (uint32_t y = y1; y < last * 4; ++y) {
      std::memcpy(pixels_.data() + size_t(y) * stride_, pixels_.data() + size_t(dh_ - 1) * stride_, stride_);
    }
  }
  for (uint32_t by = first; by < last; ++by) {
    // Four rows at a time, so that the minima are taken while the pixels are in the L1 cache.
    if (by * 4 + 4 <= y1) DecimateRows(grey, decimated, by * 4, by * 4 + 4);
    const uint8_t *p = pixels_.data() + size_t(by) * 4 * stride_;
    uint8_t *mins = mins_.data() + BlockRow(by), *maxs = maxs_.data() + BlockRow(by);
    uint32_t bx = 0;
#if VKA_THRESHOLD_NEON
    for (; bx + 16 <= bw_; bx += 16) {
      uint8x16_t lo[4], hi[4];
      for (int k = 0; k < 4; ++k) {
        const uint8_t *q = p + bx * 4 + k * 16;
        const uint8x16_t a = vld1q_u8(q), b = vld1q_u8(q + stride_), c = vld1q_u8(q + 2 * stride_), d = vld1q_u8(q + 3 * stride_);
        lo[k] = vminq_u8(vminq_u8(a, b), vminq_u8(c, d));
        hi[k] = vmaxq_u8(vmaxq_u8(a, b), vmaxq_u8(c, d));
      }
      vst1q_u8(mins + bx, vpminq_u8(vpminq_u8(lo[0], lo[1]), vpminq_u8(lo[2], lo[3])));
      vst1q_u8(maxs + bx, vpmaxq_u8(vpmaxq_u8(hi[0], hi[1]), vpmaxq_u8(hi[2], hi[3])));
    }
#endif
    for (; bx < bw_; ++bx) {
      uint8_t lo = 255, hi = 0;
      for (uint32_t y = 0; y < 4; ++y) {
        for (uint32_t x = 0; x < 4; ++x) {
          const uint8_t v = p[size_t(y) * stride_ + bx * 4 + x];
          lo = std::min(lo, v);
          hi = std::max(hi, v);
        }
      }
      mins[bx] = lo;
      maxs[bx] = hi;
    }
  }
}

void CpuThreshold::CountRanges(uint32_t first, uint32_t last, uint32_t *histogram) const {
  const uint32_t step = std::max(1u, bw_ * bh_ / 2048u);
  // Most blocks have one of a few ranges, so neighbours count in different histograms and do not wait for each other.
  uint32_t part[4][256] = {};
  uint32_t turn = 0;
  uint32_t bx = (step - first * bw_ % step) % step;
  for (uint32_t by = first; by < last; ++by) {
    const uint8_t *mins = mins_.data() + BlockRow(by), *maxs = maxs_.data() + BlockRow(by);
    for (; bx < bw_; bx += step) ++part[turn++ & 3][maxs[bx] - mins[bx]];
    bx -= bw_;
  }
  for (uint32_t b = 0; b < 256; ++b) histogram[b] = part[0][b] + part[1][b] + part[2][b] + part[3][b];
}

uint32_t CpuThreshold::ContrastFloor(uint32_t bands) const {
  if (s_.floor_scale_tenths == 0) return s_.min_white_black_diff;
  const uint32_t blocks = bw_ * bh_, step = std::max(1u, blocks / 2048u), sampled = (blocks + step - 1) / step;
  std::array<uint32_t, 256> histogram{};
  for (uint32_t k = 0; k < bands; ++k) {
    for (uint32_t b = 0; b < 256; ++b) histogram[b] += histograms_[size_t(k) * 256 + b];
  }
  uint32_t seen = 0, median = 0;
  for (uint32_t b = 0; b < 256; ++b) {
    seen += histogram[b];
    if (2 * seen >= sampled) {
      median = b;
      break;
    }
  }
  return std::min(255u, std::max(s_.min_white_black_diff, (median * s_.floor_scale_tenths + 9) / 10));
}

uint32_t CpuThreshold::ThresholdBand(const Output &out, uint32_t floor, uint32_t first, uint32_t last,
                                     uint32_t *cells, uint8_t *masks) const {
  const uint32_t mask_bytes = (dw_ + 15) / 16 * 4, cells_x = stride_ / 64;
  uint32_t listed = 0;
  // The pixels of the last block of a row that lie in the frame.
  const uint8_t last_block = dw_ % 4 == 0 ? 0xFF : static_cast<uint8_t>(((1u << (dw_ % 4)) - 1) * 0x11);
  for (uint32_t by = first; by < last; ++by) {
    const uint8_t *p = pixels_.data() + size_t(by) * 4 * stride_;
    const uint8_t *mins = mins_.data() + BlockRow(by), *maxs = maxs_.data() + BlockRow(by);
    const uint32_t bs = block_stride_, ms = stride_ / 4;
#if VKA_THRESHOLD_NEON
    // Minima and maxima over three rows of blocks: the 16 blocks before the current cell, its own and the next 16.
    const auto low = [&](uint32_t b) {
      const uint8_t *c = mins + b;
      return vminq_u8(vminq_u8(vld1q_u8(c - bs), vld1q_u8(c)), vld1q_u8(c + bs));
    };
    const auto high = [&](uint32_t b) {
      const uint8_t *c = maxs + b;
      return vmaxq_u8(vmaxq_u8(vld1q_u8(c - bs), vld1q_u8(c)), vld1q_u8(c + bs));
    };
    uint8x16_t lo0 = vdupq_n_u8(255), lo1 = low(0), hi0 = vdupq_n_u8(0), hi1 = high(0);
#endif
    for (uint32_t cx = 0; cx < cells_x; ++cx) {
      const uint32_t b0 = cx * 16, b1 = std::min(b0 + 16, bw_);
#if VKA_THRESHOLD_NEON
      uint8_t *m = masks + b0;
      // The border beyond the last cell is wide enough for a whole vector.
      const uint8x16_t lo2 = low(b0 + 16), hi2 = high(b0 + 16);
      const uint8x16_t lo = vminq_u8(vminq_u8(vextq_u8(lo0, lo1, 15), lo1), vextq_u8(lo1, lo2, 1));
      const uint8x16_t hi = vmaxq_u8(vmaxq_u8(vextq_u8(hi0, hi1, 15), hi1), vextq_u8(hi1, hi2, 1));
      lo0 = lo1, lo1 = lo2, hi0 = hi1, hi1 = hi2;
      const uint8x16_t range = vqsubq_u8(hi, lo);
      static const uint8_t kIndex[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
      const uint8x16_t used = vandq_u8(vcgeq_u8(range, vdupq_n_u8(static_cast<uint8_t>(std::min(floor, 255u)))),
                                       vcltq_u8(vld1q_u8(kIndex), vdupq_n_u8(static_cast<uint8_t>(b1 - b0))));
      const bool any = floor <= 255u && vmaxvq_u8(used) != 0;
      if (!any) {
        for (uint32_t y = 0; y < 4; ++y) vst1q_u8(m + y * ms, vdupq_n_u8(0));
        continue;
      }
      const uint8x16_t mid = vaddq_u8(lo, vshrq_n_u8(range, 1));
      const uint8x16x2_t pairs = vzipq_u8(mid, mid);
      const uint8x16x2_t t01 = vzipq_u8(pairs.val[0], pairs.val[0]), t23 = vzipq_u8(pairs.val[1], pairs.val[1]);
      const uint8x16_t bit = vreinterpretq_u8_u32(vdupq_n_u32(0x08040201u));
      for (uint32_t y = 0; y < 4; ++y) {
        const uint8_t *q = p + size_t(y) * stride_ + b0 * 4;
        auto white = [&](int k, uint8x16_t t) { return vandq_u8(vcgtq_u8(vld1q_u8(q + k * 16), t), bit); };
        const uint8x16_t w = vpaddq_u8(vpaddq_u8(white(0, t01.val[0]), white(1, t01.val[1])),
                                       vpaddq_u8(white(2, t23.val[0]), white(3, t23.val[1])));
        // White in the low half, its complement in the high half.
        vst1q_u8(m + y * ms, vandq_u8(veorq_u8(vsliq_n_u8(w, w, 4), vdupq_n_u8(0xF0)), used));
      }
#else
      bool any = false;
      for (uint32_t bx = b0; bx < b0 + 16; ++bx) {
        for (uint32_t y = 0; y < 4; ++y) masks[y * ms + bx] = 0;
        if (bx >= b1) continue;
        uint32_t lo = 255, hi = 0;
        for (int j = -1; j <= 1; ++j) {
          for (int i = -1; i <= 1; ++i) {
            lo = std::min<uint32_t>(lo, mins[ptrdiff_t(bx) + i + j * ptrdiff_t(bs)]);
            hi = std::max<uint32_t>(hi, maxs[ptrdiff_t(bx) + i + j * ptrdiff_t(bs)]);
          }
        }
        if (hi - lo < floor) continue;
        any = true;
        const uint32_t mid = lo + (hi - lo) / 2;
        for (uint32_t y = 0; y < 4; ++y) {
          uint32_t bits = 0;
          for (uint32_t x = 0; x < 4; ++x) bits |= (p[size_t(y) * stride_ + bx * 4 + x] > mid ? 1u : 16u) << x;
          masks[y * ms + bx] = static_cast<uint8_t>(bits);
        }
      }
      if (!any) continue;
#endif
      cells[listed++] = by * cells_x + cx;
    }
    for (uint32_t y = 0; y < 4 && by * 4 + y < dh_; ++y) {
      uint8_t *row = masks + y * ms;
      row[bw_ - 1] &= last_block;
      std::memcpy(out.masks + size_t(by * 4 + y) * mask_bytes, row, mask_bytes);
    }
  }
  return listed;
}

void CpuThreshold::Run(const uint8_t *grey, const Output &out, WorkerPool *pool, uint32_t bands) {
  bands = pool == nullptr ? 1u : std::clamp(bands, 1u, bh_);
  auto each = [&](auto &&fn) {
    if (bands == 1) return fn(0u);
    pool->ParallelFor(bands, [&](size_t k, unsigned) { fn(static_cast<uint32_t>(k)); });
  };
  auto start = [&](uint32_t k) { return static_cast<uint32_t>(uint64_t(bh_) * k / bands); };
  histograms_.resize(size_t(bands) * 256);
  masks_.resize(size_t(bands) * stride_);
  each([&](uint32_t k) {
    DecimateBand(grey, out.decimated, start(k), start(k + 1));
    if (s_.floor_scale_tenths != 0) CountRanges(start(k), start(k + 1), histograms_.data() + size_t(k) * 256);
  });
  const uint32_t floor = ContrastFloor(bands), cells_x = stride_ / 64;
  listed_.assign(bands, 0);
  each([&](uint32_t k) {
    listed_[k] = ThresholdBand(out, floor, start(k), start(k + 1), cells_.data() + size_t(start(k)) * cells_x,
                               masks_.data() + size_t(k) * stride_);
  });
  uint32_t total = 0;
  for (uint32_t k = 0; k < bands; ++k) {
    std::memcpy(out.cell_list + total, cells_.data() + size_t(start(k)) * cells_x, size_t(listed_[k]) * 4);
    total += listed_[k];
  }
  // As the shader leaves them: all zero without a cell.
  out.cell_args[0] = total;
  out.cell_args[1] = out.cell_args[2] = total != 0 ? 1u : 0u;
}

}  // namespace apriltag_vulkan
