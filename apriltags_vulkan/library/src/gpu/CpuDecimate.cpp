#include "vkapriltag/gpu/CpuDecimate.h"

#include "Geometry.h"

#include <algorithm>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#define VKA_DECIMATE_NEON 1
#elif defined(__SSE2__) || defined(_M_X64) || defined(_M_AMD64)
#include <emmintrin.h>
#define VKA_DECIMATE_SSE2 1
#endif

namespace vkat {

namespace {

// Writes one output row of box means for any decimation: column sums first, then each output's row of sums.
// pSrc: the first source row of the block row.
// Stride: bytes from one source row to the next.
// d: the decimation; used when D is 0.
// Count: number of output pixels.
// pCols: working space for Count * d column sums.
// pOut: receives Count bytes.
template <uint32_t D>
void BoxRowSums(const uint8_t *pSrc, uint32_t Stride, uint32_t d, uint32_t Count, uint16_t *pCols, uint8_t *pOut) {
  const uint32_t n = Count * d;
  const uint32_t dd = D != 0 ? D : d;
  for (uint32_t x = 0; x < n; ++x) pCols[x] = pSrc[x];
  for (uint32_t y = 1; y < dd; ++y) {
    const uint8_t *r = pSrc + y * Stride;
    for (uint32_t x = 0; x < n; ++x) pCols[x] = static_cast<uint16_t>(pCols[x] + r[x]);
  }
  const uint32_t Area = dd * dd;
  for (uint32_t i = 0; i < Count; ++i) {
    uint32_t Sum = 0;
    for (uint32_t x = 0; x < dd; ++x) Sum += pCols[i * dd + x];
    pOut[i] = static_cast<uint8_t>((Sum + Area / 2u) / Area);
  }
}

#if VKA_DECIMATE_NEON
constexpr size_t kPrefetchBytes = 512;  // how far ahead of the source rows BoxRow2 reads
#endif

// Writes the start of one row of 2x2 box means with SIMD. Returns how many outputs it wrote, 0 without SIMD.
// pSrc: the first of the two source rows.
// Stride: bytes from one source row to the next.
// Count: number of output pixels.
// pOut: receives the means.
uint32_t BoxRow2(const uint8_t *pSrc, uint32_t Stride, uint32_t Count, uint8_t *pOut) {
  uint32_t i = 0;
#if VKA_DECIMATE_NEON
  auto Mean = [&](uint32_t at) {
    const uint8_t *p = pSrc + at * 2;
    const uint16x8_t a0 = vpadalq_u8(vpaddlq_u8(vld1q_u8(p)), vld1q_u8(p + Stride));
    const uint16x8_t a1 = vpadalq_u8(vpaddlq_u8(vld1q_u8(p + 16)), vld1q_u8(p + Stride + 16));
    return vcombine_u8(vrshrn_n_u16(a0, 2), vrshrn_n_u16(a1, 2));
  };
  if (Count >= 128) {
    // Whole cache lines of output at once: the destination is usually mapped, uncached memory. The stores
    // before the first full line may overlap it.
    const uint32_t Head = static_cast<uint32_t>((64 - (reinterpret_cast<uintptr_t>(pOut) & 63)) & 63);
    for (; i < Head; i += 16) vst1q_u8(pOut + i, Mean(i));
    for (i = Head; i + 64 <= Count; i += 64) {
      for (const size_t Ahead : {kPrefetchBytes, kPrefetchBytes + 64}) {
        geom::Prefetch(pSrc, static_cast<ptrdiff_t>(i * 2 + Ahead));
        geom::Prefetch(pSrc, static_cast<ptrdiff_t>(i * 2 + Ahead + Stride));
      }
      const uint8x16x4_t Line = {{Mean(i), Mean(i + 16), Mean(i + 32), Mean(i + 48)}};
      vst1q_u8_x4(pOut + i, Line);
    }
  }
  for (; i + 16 <= Count; i += 16) vst1q_u8(pOut + i, Mean(i));
#elif VKA_DECIMATE_SSE2
  const __m128i Low = _mm_set1_epi16(0x00FF);
  const __m128i Two = _mm_set1_epi16(2);
  auto Sums = [&](const uint8_t *p) {
    const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p));
    const __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p + Stride));
    __m128i s = _mm_add_epi16(_mm_add_epi16(_mm_and_si128(r0, Low), _mm_srli_epi16(r0, 8)),
                              _mm_add_epi16(_mm_and_si128(r1, Low), _mm_srli_epi16(r1, 8)));
    return _mm_srli_epi16(_mm_add_epi16(s, Two), 2);
  };
  for (; i + 16 <= Count; i += 16) {
    const uint8_t *p = pSrc + i * 2;
    _mm_storeu_si128(reinterpret_cast<__m128i *>(pOut + i), _mm_packus_epi16(Sums(p), Sums(p + 16)));
  }
#endif
  return i;
}

// The same for 4x4 box means.
// pSrc: the first of the four source rows.
// Stride: bytes from one source row to the next.
// Count: number of output pixels.
// pOut: receives the means.
uint32_t BoxRow4(const uint8_t *pSrc, uint32_t Stride, uint32_t Count, uint8_t *pOut) {
  uint32_t i = 0;
#if VKA_DECIMATE_NEON
  for (; i + 8 <= Count; i += 8) {
    const uint8_t *p = pSrc + i * 4;
    uint16x8_t a0 = vpaddlq_u8(vld1q_u8(p));
    uint16x8_t a1 = vpaddlq_u8(vld1q_u8(p + 16));
    for (uint32_t y = 1; y < 4; ++y) {
      a0 = vpadalq_u8(a0, vld1q_u8(p + y * Stride));
      a1 = vpadalq_u8(a1, vld1q_u8(p + y * Stride + 16));
    }
    const uint16x4_t m0 = vrshrn_n_u32(vpaddlq_u16(a0), 4);
    const uint16x4_t m1 = vrshrn_n_u32(vpaddlq_u16(a1), 4);
    vst1_u8(pOut + i, vmovn_u16(vcombine_u16(m0, m1)));
  }
#elif VKA_DECIMATE_SSE2
  const __m128i Low = _mm_set1_epi16(0x00FF);
  const __m128i Ones = _mm_set1_epi16(1);
  const __m128i Eight = _mm_set1_epi32(8);
  auto Sums = [&](const uint8_t *p) {
    __m128i s = _mm_setzero_si128();
    for (uint32_t y = 0; y < 4; ++y) {
      const __m128i r = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p + y * Stride));
      s = _mm_add_epi16(s, _mm_add_epi16(_mm_and_si128(r, Low), _mm_srli_epi16(r, 8)));
    }
    return _mm_srli_epi32(_mm_add_epi32(_mm_madd_epi16(s, Ones), Eight), 4);
  };
  for (; i + 8 <= Count; i += 8) {
    const uint8_t *p = pSrc + i * 4;
    const __m128i m = _mm_packs_epi32(Sums(p), Sums(p + 16));
    _mm_storel_epi64(reinterpret_cast<__m128i *>(pOut + i), _mm_packus_epi16(m, m));
  }
#endif
  return i;
}

// Writes one output row of box means for any decimation.
// pSrc: the first source row of the block row.
// Stride: bytes from one source row to the next.
// d: the decimation.
// Count: number of output pixels.
// pOut: receives Count bytes.
// Sums: working space, resized as needed.
void BoxRow(const uint8_t *pSrc, uint32_t Stride, uint32_t d, uint32_t Count, uint8_t *pOut, std::vector<uint16_t> &Sums) {
  uint32_t Done = 0;
  if (d == 2u) {
    Done = BoxRow2(pSrc, Stride, Count, pOut);
  } else if (d == 4u) {
    Done = BoxRow4(pSrc, Stride, Count, pOut);
  }
  if (Done == Count) return;
  Sums.resize(static_cast<size_t>(Count - Done) * d);
  uint16_t *pCols = Sums.data();
  // The rows before `Done` are written; the sums cover the remaining outputs only.
  pSrc += static_cast<size_t>(Done) * d;
  switch (d) {
    case 2: BoxRowSums<2>(pSrc, Stride, d, Count - Done, pCols, pOut + Done); break;
    case 3: BoxRowSums<3>(pSrc, Stride, d, Count - Done, pCols, pOut + Done); break;
    case 4: BoxRowSums<4>(pSrc, Stride, d, Count - Done, pCols, pOut + Done); break;
    default: BoxRowSums<0>(pSrc, Stride, d, Count - Done, pCols, pOut + Done); break;
  }
}

// Writes one output row by taking every d-th pixel of a source row.
// pSrc: the source row.
// d: the decimation.
// Count: number of output pixels.
// pOut: receives Count bytes.
void CopyRow(const uint8_t *pSrc, uint32_t d, uint32_t Count, uint8_t *pOut) {
  uint32_t i = 0;
#if VKA_DECIMATE_NEON
  if (d == 2u) {
    for (; i + 16 <= Count; i += 16) {
      vst1q_u8(pOut + i, vuzp1q_u8(vld1q_u8(pSrc + i * 2), vld1q_u8(pSrc + i * 2 + 16)));
    }
  }
#elif VKA_DECIMATE_SSE2
  if (d == 2u) {
    const __m128i Low = _mm_set1_epi16(0x00FF);
    for (; i + 16 <= Count; i += 16) {
      const __m128i a = _mm_and_si128(_mm_loadu_si128(reinterpret_cast<const __m128i *>(pSrc + i * 2)), Low);
      const __m128i c = _mm_and_si128(_mm_loadu_si128(reinterpret_cast<const __m128i *>(pSrc + i * 2 + 16)), Low);
      _mm_storeu_si128(reinterpret_cast<__m128i *>(pOut + i), _mm_packus_epi16(a, c));
    }
  }
#endif
  for (; i < Count; ++i) pOut[i] = pSrc[i * d];
}

}  // namespace

void CpuDecimate(const uint8_t *pSrc, uint32_t Width, uint32_t Height, uint32_t Decimation, bool Box, bool Wide,
                 void *pDst, uint32_t DstStride) {
  const uint32_t dw = Width / Decimation;
  const uint32_t dh = Height / Decimation;
  if (DstStride == 0) DstStride = dw;
  std::vector<uint8_t> Row(Wide ? dw : 0);
  std::vector<uint16_t> Cols;
  for (uint32_t dy = 0; dy < dh; ++dy) {
    const uint8_t *s = pSrc + static_cast<size_t>(dy) * Decimation * Width;
    uint8_t *pOut = Wide ? Row.data() : static_cast<uint8_t *>(pDst) + static_cast<size_t>(dy) * DstStride;
    if (Box) {
      BoxRow(s, Width, Decimation, dw, pOut, Cols);
    } else {
      CopyRow(s, Decimation, dw, pOut);
    }
    if (Wide) {
      uint32_t *o = static_cast<uint32_t *>(pDst) + static_cast<size_t>(dy) * DstStride;
      for (uint32_t i = 0; i < dw; ++i) o[i] = Row[i];
    }
  }
}

}  // namespace vkat
