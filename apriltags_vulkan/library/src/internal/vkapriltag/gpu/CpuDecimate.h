#pragma once

#include <cstdint>

namespace vkat {

// Decimates a tightly packed 8-bit frame into pDst (Width / Decimation by Height / Decimation), bit-identical to
// decimate_box_u8.comp (box) or decimate_u8.comp (top-left).
// pSrc: the frame, Width bytes to a row.
// Width: of the frame in pixels.
// Height: of the frame in pixels.
// Decimation: the downsampling factor, at least 1.
// Box: averages each block; false copies its top-left pixel.
// Wide: writes one uint32 per pixel (the layout without 8-bit storage), else one byte.
// pDst: receives the decimated image.
// DstStride: pixels from one row of pDst to the next; 0 means packed.
void CpuDecimate(const uint8_t *pSrc, uint32_t Width, uint32_t Height, uint32_t Decimation, bool Box, bool Wide,
                 void *pDst, uint32_t DstStride = 0);

}  // namespace vkat
