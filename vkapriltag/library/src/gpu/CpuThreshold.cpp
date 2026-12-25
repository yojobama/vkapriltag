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

namespace vkat {

CpuThreshold::CpuThreshold(const Settings &ThresholdSettings) : m_Settings(ThresholdSettings) {
  m_Dw = m_Settings.Width / m_Settings.Decimation;
  m_Dh = m_Settings.Height / m_Settings.Decimation;
  m_Bw = (m_Dw + 3) / 4;
  m_Bh = (m_Dh + 3) / 4;
  m_Stride = (m_Dw + 63) / 64 * 64;
  m_BlockStride = m_Stride / 4 + 2 * kBorder;
  m_Pixels.resize(size_t(m_Stride) * m_Bh * 4);
  m_Mins.assign(size_t(m_BlockStride) * (m_Bh + 2), 255);
  m_Maxs.assign(size_t(m_BlockStride) * (m_Bh + 2), 0);
  m_Cells.resize(size_t(m_Stride / 64) * m_Bh);
}

void CpuThreshold::DecimateRows(const uint8_t *pGrey, uint8_t *pDecimated, uint32_t y0, uint32_t y1) {
  if (y0 >= y1) return;
  uint8_t *pRows = m_Pixels.data() + size_t(y0) * m_Stride;
  CpuDecimate(pGrey + size_t(y0) * m_Settings.Decimation * m_Settings.Width, m_Settings.Width, (y1 - y0) * m_Settings.Decimation, m_Settings.Decimation, m_Settings.Box,
              false, pRows, m_Stride);
  if (m_Stride == m_Dw) {
    std::memcpy(pDecimated + size_t(y0) * m_Dw, pRows, size_t(y1 - y0) * m_Dw);
    return;
  }
  for (uint32_t y = y0; y < y1; ++y) {
    uint8_t *pRow = m_Pixels.data() + size_t(y) * m_Stride;
    std::memcpy(pDecimated + size_t(y) * m_Dw, pRow, m_Dw);
    // The last block of a row repeats the edge pixel.
    std::memset(pRow + m_Dw, pRow[m_Dw - 1], m_Bw * 4 - m_Dw);
  }
}

void CpuThreshold::DecimateBand(const uint8_t *pGrey, uint8_t *pDecimated, uint32_t First, uint32_t Last) {
  const uint32_t y1 = std::min(Last * 4, m_Dh);
  if (y1 < Last * 4) {
    // The last row of blocks repeats the last row of pixels, which DecimateRows writes first.
    DecimateRows(pGrey, pDecimated, y1 / 4 * 4, y1);
    for (uint32_t y = y1; y < Last * 4; ++y) {
      std::memcpy(m_Pixels.data() + size_t(y) * m_Stride, m_Pixels.data() + size_t(m_Dh - 1) * m_Stride, m_Stride);
    }
  }
  for (uint32_t by = First; by < Last; ++by) {
    // Four rows at a time, so that the minima are taken while the pixels are in the L1 cache.
    if (by * 4 + 4 <= y1) DecimateRows(pGrey, pDecimated, by * 4, by * 4 + 4);
    const uint8_t *p = m_Pixels.data() + size_t(by) * 4 * m_Stride;
    uint8_t *pMins = m_Mins.data() + BlockRow(by), *pMaxs = m_Maxs.data() + BlockRow(by);
    uint32_t bx = 0;
#if VKA_THRESHOLD_NEON
    for (; bx + 16 <= m_Bw; bx += 16) {
      uint8x16_t lo[4], hi[4];
      for (int k = 0; k < 4; ++k) {
        const uint8_t *q = p + bx * 4 + k * 16;
        const uint8x16_t a = vld1q_u8(q), b = vld1q_u8(q + m_Stride), c = vld1q_u8(q + 2 * m_Stride), d = vld1q_u8(q + 3 * m_Stride);
        lo[k] = vminq_u8(vminq_u8(a, b), vminq_u8(c, d));
        hi[k] = vmaxq_u8(vmaxq_u8(a, b), vmaxq_u8(c, d));
      }
      vst1q_u8(pMins + bx, vpminq_u8(vpminq_u8(lo[0], lo[1]), vpminq_u8(lo[2], lo[3])));
      vst1q_u8(pMaxs + bx, vpmaxq_u8(vpmaxq_u8(hi[0], hi[1]), vpmaxq_u8(hi[2], hi[3])));
    }
#endif
    for (; bx < m_Bw; ++bx) {
      uint8_t lo = 255, hi = 0;
      for (uint32_t y = 0; y < 4; ++y) {
        for (uint32_t x = 0; x < 4; ++x) {
          const uint8_t v = p[size_t(y) * m_Stride + bx * 4 + x];
          lo = std::min(lo, v);
          hi = std::max(hi, v);
        }
      }
      pMins[bx] = lo;
      pMaxs[bx] = hi;
    }
  }
}

void CpuThreshold::CountRanges(uint32_t First, uint32_t Last, uint32_t *pHistogram) const {
  const uint32_t Step = std::max(1u, m_Bw * m_Bh / 2048u);
  // Most blocks have one of a few ranges, so neighbours count in different histograms and do not wait for each other.
  uint32_t Part[4][256] = {};
  uint32_t Turn = 0;
  uint32_t bx = (Step - First * m_Bw % Step) % Step;
  for (uint32_t by = First; by < Last; ++by) {
    const uint8_t *pMins = m_Mins.data() + BlockRow(by), *pMaxs = m_Maxs.data() + BlockRow(by);
    for (; bx < m_Bw; bx += Step) ++Part[Turn++ & 3][pMaxs[bx] - pMins[bx]];
    bx -= m_Bw;
  }
  for (uint32_t b = 0; b < 256; ++b) pHistogram[b] = Part[0][b] + Part[1][b] + Part[2][b] + Part[3][b];
}

uint32_t CpuThreshold::ContrastFloor(uint32_t Bands) const {
  if (m_Settings.FloorScaleTenths == 0) return m_Settings.MinWhiteBlackDiff;
  const uint32_t Blocks = m_Bw * m_Bh, Step = std::max(1u, Blocks / 2048u), Sampled = (Blocks + Step - 1) / Step;
  std::array<uint32_t, 256> Histogram{};
  for (uint32_t k = 0; k < Bands; ++k) {
    for (uint32_t b = 0; b < 256; ++b) Histogram[b] += m_Histograms[size_t(k) * 256 + b];
  }
  uint32_t Seen = 0, Median = 0;
  for (uint32_t b = 0; b < 256; ++b) {
    Seen += Histogram[b];
    if (2 * Seen >= Sampled) {
      Median = b;
      break;
    }
  }
  return std::min(255u, std::max(m_Settings.MinWhiteBlackDiff, (Median * m_Settings.FloorScaleTenths + 9) / 10));
}

uint32_t CpuThreshold::ThresholdBand(const Output &Out, uint32_t Floor, uint32_t First, uint32_t Last,
                                     uint32_t *pCells, uint8_t *pMasks) const {
  const uint32_t MaskBytes = (m_Dw + 15) / 16 * 4, CellsX = m_Stride / 64;
  uint32_t Listed = 0;
  // The pixels of the last block of a row that lie in the frame.
  const uint8_t LastBlock = m_Dw % 4 == 0 ? 0xFF : static_cast<uint8_t>(((1u << (m_Dw % 4)) - 1) * 0x11);
  for (uint32_t by = First; by < Last; ++by) {
    const uint8_t *p = m_Pixels.data() + size_t(by) * 4 * m_Stride;
    const uint8_t *pMins = m_Mins.data() + BlockRow(by), *pMaxs = m_Maxs.data() + BlockRow(by);
    const uint32_t bs = m_BlockStride, ms = m_Stride / 4;
#if VKA_THRESHOLD_NEON
    // Minima and maxima over three rows of blocks: the 16 blocks before the current cell, its own and the next 16.
    const auto Low = [&](uint32_t b) {
      const uint8_t *c = pMins + b;
      return vminq_u8(vminq_u8(vld1q_u8(c - bs), vld1q_u8(c)), vld1q_u8(c + bs));
    };
    const auto High = [&](uint32_t b) {
      const uint8_t *c = pMaxs + b;
      return vmaxq_u8(vmaxq_u8(vld1q_u8(c - bs), vld1q_u8(c)), vld1q_u8(c + bs));
    };
    uint8x16_t lo0 = vdupq_n_u8(255), lo1 = Low(0), hi0 = vdupq_n_u8(0), hi1 = High(0);
#endif
    for (uint32_t cx = 0; cx < CellsX; ++cx) {
      const uint32_t b0 = cx * 16, b1 = std::min(b0 + 16, m_Bw);
#if VKA_THRESHOLD_NEON
      uint8_t *m = pMasks + b0;
      // The border beyond the last cell is wide enough for a whole vector.
      const uint8x16_t lo2 = Low(b0 + 16), hi2 = High(b0 + 16);
      const uint8x16_t lo = vminq_u8(vminq_u8(vextq_u8(lo0, lo1, 15), lo1), vextq_u8(lo1, lo2, 1));
      const uint8x16_t hi = vmaxq_u8(vmaxq_u8(vextq_u8(hi0, hi1, 15), hi1), vextq_u8(hi1, hi2, 1));
      lo0 = lo1, lo1 = lo2, hi0 = hi1, hi1 = hi2;
      const uint8x16_t Range = vqsubq_u8(hi, lo);
      static const uint8_t kIndex[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
      const uint8x16_t Used = vandq_u8(vcgeq_u8(Range, vdupq_n_u8(static_cast<uint8_t>(std::min(Floor, 255u)))),
                                       vcltq_u8(vld1q_u8(kIndex), vdupq_n_u8(static_cast<uint8_t>(b1 - b0))));
      const bool Any = Floor <= 255u && vmaxvq_u8(Used) != 0;
      if (!Any) {
        for (uint32_t y = 0; y < 4; ++y) vst1q_u8(m + y * ms, vdupq_n_u8(0));
        continue;
      }
      const uint8x16_t Mid = vaddq_u8(lo, vshrq_n_u8(Range, 1));
      const uint8x16x2_t Pairs = vzipq_u8(Mid, Mid);
      const uint8x16x2_t t01 = vzipq_u8(Pairs.val[0], Pairs.val[0]), t23 = vzipq_u8(Pairs.val[1], Pairs.val[1]);
      const uint8x16_t Bit = vreinterpretq_u8_u32(vdupq_n_u32(0x08040201u));
      for (uint32_t y = 0; y < 4; ++y) {
        const uint8_t *q = p + size_t(y) * m_Stride + b0 * 4;
        auto White = [&](int k, uint8x16_t t) { return vandq_u8(vcgtq_u8(vld1q_u8(q + k * 16), t), Bit); };
        const uint8x16_t w = vpaddq_u8(vpaddq_u8(White(0, t01.val[0]), White(1, t01.val[1])),
                                       vpaddq_u8(White(2, t23.val[0]), White(3, t23.val[1])));
        // White in the low half, its complement in the high half.
        vst1q_u8(m + y * ms, vandq_u8(veorq_u8(vsliq_n_u8(w, w, 4), vdupq_n_u8(0xF0)), Used));
      }
#else
      bool Any = false;
      for (uint32_t bx = b0; bx < b0 + 16; ++bx) {
        for (uint32_t y = 0; y < 4; ++y) pMasks[y * ms + bx] = 0;
        if (bx >= b1) continue;
        uint32_t lo = 255, hi = 0;
        for (int j = -1; j <= 1; ++j) {
          for (int i = -1; i <= 1; ++i) {
            lo = std::min<uint32_t>(lo, pMins[ptrdiff_t(bx) + i + j * ptrdiff_t(bs)]);
            hi = std::max<uint32_t>(hi, pMaxs[ptrdiff_t(bx) + i + j * ptrdiff_t(bs)]);
          }
        }
        if (hi - lo < Floor) continue;
        Any = true;
        const uint32_t Mid = lo + (hi - lo) / 2;
        for (uint32_t y = 0; y < 4; ++y) {
          uint32_t Bits = 0;
          for (uint32_t x = 0; x < 4; ++x) Bits |= (p[size_t(y) * m_Stride + bx * 4 + x] > Mid ? 1u : 16u) << x;
          pMasks[y * ms + bx] = static_cast<uint8_t>(Bits);
        }
      }
      if (!Any) continue;
#endif
      pCells[Listed++] = by * CellsX + cx;
    }
    for (uint32_t y = 0; y < 4 && by * 4 + y < m_Dh; ++y) {
      uint8_t *pRow = pMasks + y * ms;
      pRow[m_Bw - 1] &= LastBlock;
      std::memcpy(Out.pMasks + size_t(by * 4 + y) * MaskBytes, pRow, MaskBytes);
    }
  }
  return Listed;
}

void CpuThreshold::Run(const uint8_t *pGrey, const Output &Out, WorkerPool *pPool, uint32_t Bands) {
  Bands = pPool == nullptr ? 1u : std::clamp(Bands, 1u, m_Bh);
  auto Each = [&](auto &&fn) {
    if (Bands == 1) return fn(0u);
    pPool->ParallelFor(Bands, [&](size_t k, unsigned) { fn(static_cast<uint32_t>(k)); });
  };
  auto Start = [&](uint32_t k) { return static_cast<uint32_t>(uint64_t(m_Bh) * k / Bands); };
  m_Histograms.resize(size_t(Bands) * 256);
  m_Masks.resize(size_t(Bands) * m_Stride);
  Each([&](uint32_t k) {
    DecimateBand(pGrey, Out.pDecimated, Start(k), Start(k + 1));
    if (m_Settings.FloorScaleTenths != 0) CountRanges(Start(k), Start(k + 1), m_Histograms.data() + size_t(k) * 256);
  });
  const uint32_t Floor = ContrastFloor(Bands), CellsX = m_Stride / 64;
  m_Listed.assign(Bands, 0);
  Each([&](uint32_t k) {
    m_Listed[k] = ThresholdBand(Out, Floor, Start(k), Start(k + 1), m_Cells.data() + size_t(Start(k)) * CellsX,
                                m_Masks.data() + size_t(k) * m_Stride);
  });
  uint32_t Total = 0;
  for (uint32_t k = 0; k < Bands; ++k) {
    std::memcpy(Out.pCellList + Total, m_Cells.data() + size_t(Start(k)) * CellsX, size_t(m_Listed[k]) * 4);
    Total += m_Listed[k];
  }
  // As the shader leaves them: all zero without a cell.
  Out.pCellArgs[0] = Total;
  Out.pCellArgs[1] = Out.pCellArgs[2] = Total != 0 ? 1u : 0u;
}

}  // namespace vkat
