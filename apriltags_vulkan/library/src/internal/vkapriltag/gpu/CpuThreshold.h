#pragma once

#include <cstdint>
#include <vector>

namespace vkat {

class WorkerPool;

// Decimates and thresholds a frame on the CPU, with the results of decimate, block_minmax_u8, noise_floor and
// threshold_block_u8 in its bit-mask form.
class CpuThreshold {
 public:
  struct Settings {
    uint32_t Width = 0, Height = 0, Decimation = 2;
    bool Box = true;
    uint32_t MinWhiteBlackDiff = 5;
    uint32_t FloorScaleTenths = 0;  // 0: no adaptive contrast floor
  };
  // Where the results go; written only, so mapped device memory will do.
  struct Output {
    uint8_t *pDecimated = nullptr;  // a byte per pixel, packed
    uint8_t *pMasks = nullptr;      // 4 bytes per 16 pixels of a row, see bit_runs.glsl
    uint32_t *pCellList = nullptr;  // the cells of 64 by 4 pixels that hold a block with contrast
    uint32_t *pCellArgs = nullptr;  // one workgroup per listed cell
  };

  explicit CpuThreshold(const Settings &ThresholdSettings);
  // Shares the work with `pPool` in `Bands` parts; a null pool or 1 band runs on the calling thread.
  void Run(const uint8_t *pGrey, const Output &Out, WorkerPool *pPool, uint32_t Bands);

 private:
  // The rows y0 to y1 - 1 of the decimated image, into m_Pixels and `pDecimated`.
  void DecimateRows(const uint8_t *pGrey, uint8_t *pDecimated, uint32_t y0, uint32_t y1);
  void DecimateBand(const uint8_t *pGrey, uint8_t *pDecimated, uint32_t First, uint32_t Last);
  // Adds the block ranges of the rows first to last - 1 that the contrast floor samples to a band's histogram.
  void CountRanges(uint32_t First, uint32_t Last, uint32_t *pHistogram) const;
  uint32_t ContrastFloor(uint32_t Bands) const;
  // Returns how many cells it listed.
  uint32_t ThresholdBand(const Output &Out, uint32_t Floor, uint32_t First, uint32_t Last, uint32_t *pCells,
                         uint8_t *pMasks) const;

  // Where a row of blocks starts in m_Mins and m_Maxs.
  size_t BlockRow(uint32_t by) const { return size_t(by + 1) * m_BlockStride + kBorder; }

  static constexpr uint32_t kBorder = 16;
  Settings m_S;
  uint32_t m_Dw, m_Dh, m_Bw, m_Bh;
  uint32_t m_Stride;       // of m_Pixels, a multiple of 64
  uint32_t m_BlockStride;  // of m_Mins and m_Maxs, which have a border that never changes a minimum or maximum
  std::vector<uint8_t> m_Pixels, m_Mins, m_Maxs;
  std::vector<uint32_t> m_Cells, m_Listed, m_Histograms;  // by band
  std::vector<uint8_t> m_Masks;                           // four rows for each band
};

}  // namespace vkat
