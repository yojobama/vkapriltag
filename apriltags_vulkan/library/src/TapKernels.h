#pragma once

// Bilinear samples along a line, and the steepest step in them (internal, not installed). The scalar loops are
// the reference; the SSE2 and NEON kernels take four samples per step and agree with them to rounding.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "Geometry.h"

#if defined(__SSE2__) || defined(_M_X64)
#include <emmintrin.h>
#define VKAPRILTAG_TAP_SSE2 1
#elif defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#define VKAPRILTAG_TAP_NEON 1
#endif

namespace apriltag_vulkan::geom {

// out[m] = the bilinear sample at distance u0 + step * m along (nx, ny) from (x0, y0), in pixel-edge
// coordinates, for m in [0, n). Returns false, with `out` unset, if either end lies outside the image.
template <typename Img>
inline bool SampleLine(const Img *im, float x0, float y0, float u0, float step, float nx, float ny, int n, float *out) {
  auto locate = [&](int m, int *xi, int *yi, float *fx, float *fy) {
    TapAlong<float, false>(x0, y0, u0 + step * static_cast<float>(m), nx, ny, xi, yi, fx, fy);
    return BlockInside(im, *xi, *yi);
  };
  int xi, yi;
  float fx, fy;
  // The positions move along a line, so the first and last taps bound every tap's pixel.
  if (!locate(0, &xi, &yi, &fx, &fy) || !locate(n - 1, &xi, &yi, &fx, &fy)) return false;
#if defined(VKAPRILTAG_TAP_SSE2) || defined(VKAPRILTAG_TAP_NEON)
  if (n >= 4) {
    const uint8_t *data = im->data;
    const ptrdiff_t stride = im->stride;
    // The 2x2 block at offset `at`, its upper row in the low half.
    auto block = [&](int32_t at) {
      uint16_t a, b;
      std::memcpy(&a, data + at, 2);
      std::memcpy(&b, data + at + stride, 2);
      return static_cast<uint32_t>(a) | (static_cast<uint32_t>(b) << 16);
    };
    // Four taps per step; the last step starts at n - 4, as the taps do not depend on their neighbours.
    for (int m = 0;; m = std::min(m + 4, n - 4)) {
#if defined(VKAPRILTAG_TAP_SSE2)
      const __m128 k = _mm_add_ps(_mm_set1_ps(static_cast<float>(m)), _mm_setr_ps(0.0f, 1.0f, 2.0f, 3.0f));
      const __m128 u = _mm_add_ps(_mm_set1_ps(u0), _mm_mul_ps(_mm_set1_ps(step), k));
      const __m128 half = _mm_set1_ps(0.5f);
      const __m128 x = _mm_sub_ps(_mm_add_ps(_mm_set1_ps(x0), _mm_mul_ps(u, _mm_set1_ps(nx))), half);
      const __m128 y = _mm_sub_ps(_mm_add_ps(_mm_set1_ps(y0), _mm_mul_ps(u, _mm_set1_ps(ny))), half);
      __m128i xs = _mm_cvttps_epi32(x), ys = _mm_cvttps_epi32(y);
      xs = _mm_add_epi32(xs, _mm_castps_si128(_mm_cmplt_ps(x, _mm_cvtepi32_ps(xs))));
      ys = _mm_add_epi32(ys, _mm_castps_si128(_mm_cmplt_ps(y, _mm_cvtepi32_ps(ys))));
      const __m128 wx = _mm_sub_ps(x, _mm_cvtepi32_ps(xs)), wy = _mm_sub_ps(y, _mm_cvtepi32_ps(ys));
      int32_t xl[4], yl[4];
      _mm_storeu_si128(reinterpret_cast<__m128i *>(xl), xs);
      _mm_storeu_si128(reinterpret_cast<__m128i *>(yl), ys);
      auto at = [&](int l) { return static_cast<int>(block(static_cast<int32_t>(yl[l] * stride + xl[l]))); };
      const __m128i v = _mm_set_epi32(at(3), at(2), at(1), at(0)), low = _mm_set1_epi32(0xFF);
      const __m128i p00 = _mm_and_si128(v, low), p01 = _mm_and_si128(_mm_srli_epi32(v, 8), low);
      const __m128i p10 = _mm_and_si128(_mm_srli_epi32(v, 16), low), p11 = _mm_srli_epi32(v, 24);
      const __m128 top = _mm_add_ps(_mm_cvtepi32_ps(p00), _mm_mul_ps(wx, _mm_cvtepi32_ps(_mm_sub_epi32(p01, p00))));
      const __m128 bottom = _mm_add_ps(_mm_cvtepi32_ps(p10), _mm_mul_ps(wx, _mm_cvtepi32_ps(_mm_sub_epi32(p11, p10))));
      _mm_storeu_ps(out + m, _mm_add_ps(top, _mm_mul_ps(wy, _mm_sub_ps(bottom, top))));
#else
      static constexpr float kLane[4] = {0.0f, 1.0f, 2.0f, 3.0f};
      const float32x4_t k = vaddq_f32(vdupq_n_f32(static_cast<float>(m)), vld1q_f32(kLane));
      const float32x4_t u = vfmaq_n_f32(vdupq_n_f32(u0), k, step);
      const float32x4_t half = vdupq_n_f32(0.5f);
      const float32x4_t x = vsubq_f32(vfmaq_n_f32(vdupq_n_f32(x0), u, nx), half);
      const float32x4_t y = vsubq_f32(vfmaq_n_f32(vdupq_n_f32(y0), u, ny), half);
      const float32x4_t xf = vrndmq_f32(x), yf = vrndmq_f32(y);
      const float32x4_t wx = vsubq_f32(x, xf), wy = vsubq_f32(y, yf);
      const uint64x2_t at = vreinterpretq_u64_s32(vmlaq_n_s32(vcvtq_s32_f32(xf), vcvtq_s32_f32(yf), static_cast<int32_t>(stride)));
      const uint64_t a = vgetq_lane_u64(at, 0), b = vgetq_lane_u64(at, 1);
      // Joined in general registers: a vector load of four separate stores would wait for them.
      auto pair = [&](uint64_t o) {
        return static_cast<uint64_t>(block(static_cast<int32_t>(o))) |
               (static_cast<uint64_t>(block(static_cast<int32_t>(o >> 32))) << 32);
      };
      const uint32x4_t v = vreinterpretq_u32_u64(vcombine_u64(vcreate_u64(pair(a)), vcreate_u64(pair(b))));
      const uint32x4_t low = vdupq_n_u32(0xFF);
      const int32x4_t p00 = vreinterpretq_s32_u32(vandq_u32(v, low));
      const int32x4_t p01 = vreinterpretq_s32_u32(vandq_u32(vshrq_n_u32(v, 8), low));
      const int32x4_t p10 = vreinterpretq_s32_u32(vandq_u32(vshrq_n_u32(v, 16), low));
      const int32x4_t p11 = vreinterpretq_s32_u32(vshrq_n_u32(v, 24));
      const float32x4_t top = vfmaq_f32(vcvtq_f32_s32(p00), wx, vcvtq_f32_s32(vsubq_s32(p01, p00)));
      const float32x4_t bottom = vfmaq_f32(vcvtq_f32_s32(p10), wx, vcvtq_f32_s32(vsubq_s32(p11, p10)));
      vst1q_f32(out + m, vfmaq_f32(top, wy, vsubq_f32(bottom, top)));
#endif
      if (m + 4 >= n) return true;
    }
  }
#endif
  for (int m = 0; m < n; ++m) {
    locate(m, &xi, &yi, &fx, &fy);
    out[m] = BilinearAt<float>(im, xi, yi, fx, fy);
  }
  return true;
}

// g[j] = prof[j + 1] - prof[j - 1] for j in [1, taps - 2]; *best is the largest g above zero (0 if none) and
// *bj the first j reaching it (-1 if none).
inline void GradientPeak(const float *prof, int taps, float *g, float *best, int *bj) {
  float top = 0;
  int j = 1;
#if defined(VKAPRILTAG_TAP_SSE2)
  __m128 vmax = _mm_setzero_ps();
  for (; j + 4 <= taps - 1; j += 4) {
    const __m128 v = _mm_sub_ps(_mm_loadu_ps(prof + j + 1), _mm_loadu_ps(prof + j - 1));
    _mm_storeu_ps(g + j, v);
    vmax = _mm_max_ps(vmax, v);
  }
  float lanes[4];
  _mm_storeu_ps(lanes, vmax);
  for (int k = 0; k < 4; ++k) top = std::max(top, lanes[k]);
#elif defined(VKAPRILTAG_TAP_NEON)
  float32x4_t vmax = vdupq_n_f32(0.0f);
  for (; j + 4 <= taps - 1; j += 4) {
    const float32x4_t v = vsubq_f32(vld1q_f32(prof + j + 1), vld1q_f32(prof + j - 1));
    vst1q_f32(g + j, v);
    vmax = vmaxq_f32(vmax, v);
  }
  top = vmaxvq_f32(vmax);
#endif
  for (; j < taps - 1; ++j) {
    g[j] = prof[j + 1] - prof[j - 1];
    top = std::max(top, g[j]);
  }
  *best = top;
  *bj = -1;
  if (top > 0) {
    int k = 1;
    while (g[k] != top) ++k;
    *bj = k;
  }
}

}  // namespace apriltag_vulkan::geom
