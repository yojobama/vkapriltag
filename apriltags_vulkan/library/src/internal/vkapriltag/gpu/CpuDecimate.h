#pragma once

#include <cstdint>

namespace vkat {

// Decimates a tightly packed 8-bit frame by `Decimation` into `pDst` (width / decimation by
// height / decimation), bit-identical to decimate_box_u8.comp (box) or decimate_u8.comp (top-left).
// `Wide` writes one uint32 per pixel (the layout without 8-bit storage), else one byte. Rows of `pDst` are `DstStride`
// pixels apart, packed if 0.
void CpuDecimate(const uint8_t *pSrc, uint32_t Width, uint32_t Height, uint32_t Decimation, bool Box, bool Wide,
                 void *pDst, uint32_t DstStride = 0);

}  // namespace vkat
