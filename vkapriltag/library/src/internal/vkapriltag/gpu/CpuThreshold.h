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

  // Sizes the working buffers for one frame geometry.
  // ThresholdSettings: frame size, decimation and contrast settings.
  explicit CpuThreshold(const Settings &ThresholdSettings);

  // Decimates and thresholds one frame and writes the images, the cell list and its dispatch arguments.
  // pGrey: the full-resolution frame, packed, one byte per pixel.
  // Out: where the results go; all four pointers must be set.
  // pPool: the pool that shares the work; null runs on the calling thread.
  // Bands: the number of parts the work is shared in, clamped to the number of block rows; 1 runs on the calling
  // thread.
  void Run(const uint8_t *pGrey, const Output &Out, WorkerPool *pPool, uint32_t Bands);

 private:
  // Decimates some rows into m_Pixels and pDecimated, repeating each row's edge pixel in m_Pixels to fill the last
  // block.
  // pGrey: the full-resolution frame.
  // pDecimated: the whole packed decimated image.
  // y0: first decimated row.
  // y1: decimated row after the last; nothing happens unless it is above y0.
  void DecimateRows(const uint8_t *pGrey, uint8_t *pDecimated, uint32_t y0, uint32_t y1);

  // Decimates a band of block rows and takes the minimum and maximum of each of its 4x4 blocks.
  // pGrey: the full-resolution frame.
  // pDecimated: the whole packed decimated image.
  // First: first row of blocks.
  // Last: row of blocks after the last.
  void DecimateBand(const uint8_t *pGrey, uint8_t *pDecimated, uint32_t First, uint32_t Last);

  // Counts the block ranges (maximum minus minimum) that the contrast floor samples in a band.
  // First: first row of blocks.
  // Last: row of blocks after the last.
  // pHistogram: 256 counts, overwritten.
  void CountRanges(uint32_t First, uint32_t Last, uint32_t *pHistogram) const;

  // Returns the least range a block needs to be thresholded: MinWhiteBlackDiff, or with the adaptive floor the larger
  // of it and the scaled median range, capped at 255.
  // Bands: the number of band histograms CountRanges() filled.
  uint32_t ContrastFloor(uint32_t Bands) const;

  // Thresholds a band of block rows into bit masks and lists the cells that hold contrast. Returns how many cells it
  // listed.
  // Out: its pMasks receives the masks.
  // Floor: the least range for a block to be thresholded.
  // First: first row of blocks.
  // Last: row of blocks after the last.
  // pCells: receives the indices of the listed cells.
  // pMasks: working space for four rows of masks.
  uint32_t ThresholdBand(const Output &Out, uint32_t Floor, uint32_t First, uint32_t Last, uint32_t *pCells,
                         uint8_t *pMasks) const;

  // Returns where a row of blocks starts in m_Mins and m_Maxs.
  // by: the row of blocks.
  size_t BlockRow(uint32_t by) const { return size_t(by + 1) * m_BlockStride + kBorder; }

  static constexpr uint32_t kBorder = 16;
  Settings m_Settings;
  uint32_t m_Dw, m_Dh, m_Bw, m_Bh;
  uint32_t m_Stride;       // of m_Pixels, a multiple of 64
  uint32_t m_BlockStride;  // of m_Mins and m_Maxs, which have a border that never changes a minimum or maximum
  std::vector<uint8_t> m_Pixels, m_Mins, m_Maxs;
  std::vector<uint32_t> m_Cells, m_Listed, m_Histograms;  // by band
  std::vector<uint8_t> m_Masks;                           // four rows for each band
};

}  // namespace vkat
