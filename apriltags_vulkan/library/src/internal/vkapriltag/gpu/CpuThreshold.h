#pragma once

#include <cstdint>
#include <vector>

namespace apriltag_vulkan {

class WorkerPool;

// Decimates and thresholds a frame on the CPU, with the results of decimate, block_minmax_u8, noise_floor and
// threshold_block_u8 in its bit-mask form.
class CpuThreshold {
 public:
  struct Settings {
    uint32_t width = 0, height = 0, decimation = 2;
    bool box = true;
    uint32_t min_white_black_diff = 5;
    uint32_t floor_scale_tenths = 0;  // 0: no adaptive contrast floor
  };
  // Where the results go; written only, so mapped device memory will do.
  struct Output {
    uint8_t *decimated = nullptr;    // a byte per pixel, packed
    uint8_t *masks = nullptr;        // 4 bytes per 16 pixels of a row, see bit_runs.glsl
    uint32_t *cell_list = nullptr;   // the cells of 64 by 4 pixels that hold a block with contrast
    uint32_t *cell_args = nullptr;   // one workgroup per listed cell
  };

  explicit CpuThreshold(const Settings &settings);
  // Shares the work with `pool` in `bands` parts; a null pool or 1 band runs on the calling thread.
  void Run(const uint8_t *grey, const Output &out, WorkerPool *pool, uint32_t bands);

 private:
  // The rows y0 to y1 - 1 of the decimated image, into pixels_ and `decimated`.
  void DecimateRows(const uint8_t *grey, uint8_t *decimated, uint32_t y0, uint32_t y1);
  void DecimateBand(const uint8_t *grey, uint8_t *decimated, uint32_t first, uint32_t last);
  // Adds the block ranges of the rows first to last - 1 that the contrast floor samples to a band's histogram.
  void CountRanges(uint32_t first, uint32_t last, uint32_t *histogram) const;
  uint32_t ContrastFloor(uint32_t bands) const;
  // Returns how many cells it listed.
  uint32_t ThresholdBand(const Output &out, uint32_t floor, uint32_t first, uint32_t last, uint32_t *cells,
                         uint8_t *masks) const;

  // Where a row of blocks starts in mins_ and maxs_.
  size_t BlockRow(uint32_t by) const { return size_t(by + 1) * block_stride_ + kBorder; }

  static constexpr uint32_t kBorder = 16;
  Settings s_;
  uint32_t dw_, dh_, bw_, bh_;
  uint32_t stride_;        // of pixels_, a multiple of 64
  uint32_t block_stride_;  // of mins_ and maxs_, which have a border that never changes a minimum or maximum
  std::vector<uint8_t> pixels_, mins_, maxs_;
  std::vector<uint32_t> cells_, listed_, histograms_;  // by band
  std::vector<uint8_t> masks_;                         // four rows for each band
};

}  // namespace apriltag_vulkan
