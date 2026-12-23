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

namespace apriltag_vulkan {

namespace {

// Box mean of one output row for any decimation: column sums first, then each output's row of sums.
template <uint32_t D>
void BoxRowSums(const uint8_t *src, uint32_t stride, uint32_t d, uint32_t count, uint16_t *cols, uint8_t *out) {
  const uint32_t n = count * d;
  const uint32_t dd = D != 0 ? D : d;
  for (uint32_t x = 0; x < n; ++x) cols[x] = src[x];
  for (uint32_t y = 1; y < dd; ++y) {
    const uint8_t *r = src + y * stride;
    for (uint32_t x = 0; x < n; ++x) cols[x] = static_cast<uint16_t>(cols[x] + r[x]);
  }
  const uint32_t area = dd * dd;
  for (uint32_t i = 0; i < count; ++i) {
    uint32_t sum = 0;
    for (uint32_t x = 0; x < dd; ++x) sum += cols[i * dd + x];
    out[i] = static_cast<uint8_t>((sum + area / 2u) / area);
  }
}

#if VKA_DECIMATE_NEON
constexpr size_t kPrefetchBytes = 512;  // how far ahead of the source rows BoxRow2 reads
#endif

uint32_t BoxRow2(const uint8_t *src, uint32_t stride, uint32_t count, uint8_t *out) {
  uint32_t i = 0;
#if VKA_DECIMATE_NEON
  auto mean = [&](uint32_t at) {
    const uint8_t *p = src + at * 2;
    const uint16x8_t a0 = vpadalq_u8(vpaddlq_u8(vld1q_u8(p)), vld1q_u8(p + stride));
    const uint16x8_t a1 = vpadalq_u8(vpaddlq_u8(vld1q_u8(p + 16)), vld1q_u8(p + stride + 16));
    return vcombine_u8(vrshrn_n_u16(a0, 2), vrshrn_n_u16(a1, 2));
  };
  if (count >= 128) {
    // Whole cache lines of output at once: the destination is usually mapped, uncached memory. The stores
    // before the first full line may overlap it.
    const uint32_t head = static_cast<uint32_t>((64 - (reinterpret_cast<uintptr_t>(out) & 63)) & 63);
    for (; i < head; i += 16) vst1q_u8(out + i, mean(i));
    for (i = head; i + 64 <= count; i += 64) {
      for (const size_t ahead : {kPrefetchBytes, kPrefetchBytes + 64}) {
        geom::Prefetch(src, static_cast<ptrdiff_t>(i * 2 + ahead));
        geom::Prefetch(src, static_cast<ptrdiff_t>(i * 2 + ahead + stride));
      }
      const uint8x16x4_t line = {{mean(i), mean(i + 16), mean(i + 32), mean(i + 48)}};
      vst1q_u8_x4(out + i, line);
    }
  }
  for (; i + 16 <= count; i += 16) vst1q_u8(out + i, mean(i));
#elif VKA_DECIMATE_SSE2
  const __m128i low = _mm_set1_epi16(0x00FF);
  const __m128i two = _mm_set1_epi16(2);
  auto sums = [&](const uint8_t *p) {
    const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p));
    const __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p + stride));
    __m128i s = _mm_add_epi16(_mm_add_epi16(_mm_and_si128(r0, low), _mm_srli_epi16(r0, 8)),
                              _mm_add_epi16(_mm_and_si128(r1, low), _mm_srli_epi16(r1, 8)));
    return _mm_srli_epi16(_mm_add_epi16(s, two), 2);
  };
  for (; i + 16 <= count; i += 16) {
    const uint8_t *p = src + i * 2;
    _mm_storeu_si128(reinterpret_cast<__m128i *>(out + i), _mm_packus_epi16(sums(p), sums(p + 16)));
  }
#endif
  return i;
}

uint32_t BoxRow4(const uint8_t *src, uint32_t stride, uint32_t count, uint8_t *out) {
  uint32_t i = 0;
#if VKA_DECIMATE_NEON
  for (; i + 8 <= count; i += 8) {
    const uint8_t *p = src + i * 4;
    uint16x8_t a0 = vpaddlq_u8(vld1q_u8(p));
    uint16x8_t a1 = vpaddlq_u8(vld1q_u8(p + 16));
    for (uint32_t y = 1; y < 4; ++y) {
      a0 = vpadalq_u8(a0, vld1q_u8(p + y * stride));
      a1 = vpadalq_u8(a1, vld1q_u8(p + y * stride + 16));
    }
    const uint16x4_t m0 = vrshrn_n_u32(vpaddlq_u16(a0), 4);
    const uint16x4_t m1 = vrshrn_n_u32(vpaddlq_u16(a1), 4);
    vst1_u8(out + i, vmovn_u16(vcombine_u16(m0, m1)));
  }
#elif VKA_DECIMATE_SSE2
  const __m128i low = _mm_set1_epi16(0x00FF);
  const __m128i ones = _mm_set1_epi16(1);
  const __m128i eight = _mm_set1_epi32(8);
  auto sums = [&](const uint8_t *p) {
    __m128i s = _mm_setzero_si128();
    for (uint32_t y = 0; y < 4; ++y) {
      const __m128i r = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p + y * stride));
      s = _mm_add_epi16(s, _mm_add_epi16(_mm_and_si128(r, low), _mm_srli_epi16(r, 8)));
    }
    return _mm_srli_epi32(_mm_add_epi32(_mm_madd_epi16(s, ones), eight), 4);
  };
  for (; i + 8 <= count; i += 8) {
    const uint8_t *p = src + i * 4;
    const __m128i m = _mm_packs_epi32(sums(p), sums(p + 16));
    _mm_storel_epi64(reinterpret_cast<__m128i *>(out + i), _mm_packus_epi16(m, m));
  }
#endif
  return i;
}

void BoxRow(const uint8_t *src, uint32_t stride, uint32_t d, uint32_t count, uint8_t *out, std::vector<uint16_t> &sums) {
  uint32_t done = 0;
  if (d == 2u) {
    done = BoxRow2(src, stride, count, out);
  } else if (d == 4u) {
    done = BoxRow4(src, stride, count, out);
  }
  if (done == count) return;
  sums.resize(static_cast<size_t>(count - done) * d);
  uint16_t *cols = sums.data();
  // The rows before `done` are written; the sums cover the remaining outputs only.
  src += static_cast<size_t>(done) * d;
  switch (d) {
    case 2: BoxRowSums<2>(src, stride, d, count - done, cols, out + done); break;
    case 3: BoxRowSums<3>(src, stride, d, count - done, cols, out + done); break;
    case 4: BoxRowSums<4>(src, stride, d, count - done, cols, out + done); break;
    default: BoxRowSums<0>(src, stride, d, count - done, cols, out + done); break;
  }
}

void CopyRow(const uint8_t *src, uint32_t d, uint32_t count, uint8_t *out) {
  uint32_t i = 0;
#if VKA_DECIMATE_NEON
  if (d == 2u) {
    for (; i + 16 <= count; i += 16) {
      vst1q_u8(out + i, vuzp1q_u8(vld1q_u8(src + i * 2), vld1q_u8(src + i * 2 + 16)));
    }
  }
#elif VKA_DECIMATE_SSE2
  if (d == 2u) {
    const __m128i low = _mm_set1_epi16(0x00FF);
    for (; i + 16 <= count; i += 16) {
      const __m128i a = _mm_and_si128(_mm_loadu_si128(reinterpret_cast<const __m128i *>(src + i * 2)), low);
      const __m128i c = _mm_and_si128(_mm_loadu_si128(reinterpret_cast<const __m128i *>(src + i * 2 + 16)), low);
      _mm_storeu_si128(reinterpret_cast<__m128i *>(out + i), _mm_packus_epi16(a, c));
    }
  }
#endif
  for (; i < count; ++i) out[i] = src[i * d];
}

}  // namespace

void CpuDecimate(const uint8_t *src, uint32_t width, uint32_t height, uint32_t decimation, bool box, bool wide,
                 void *dst, uint32_t dst_stride) {
  const uint32_t dw = width / decimation;
  const uint32_t dh = height / decimation;
  if (dst_stride == 0) dst_stride = dw;
  std::vector<uint8_t> row(wide ? dw : 0);
  std::vector<uint16_t> cols;
  for (uint32_t dy = 0; dy < dh; ++dy) {
    const uint8_t *s = src + static_cast<size_t>(dy) * decimation * width;
    uint8_t *out = wide ? row.data() : static_cast<uint8_t *>(dst) + static_cast<size_t>(dy) * dst_stride;
    if (box) {
      BoxRow(s, width, decimation, dw, out, cols);
    } else {
      CopyRow(s, decimation, dw, out);
    }
    if (wide) {
      uint32_t *o = static_cast<uint32_t *>(dst) + static_cast<size_t>(dy) * dst_stride;
      for (uint32_t i = 0; i < dw; ++i) o[i] = row[i];
    }
  }
}

}  // namespace apriltag_vulkan
