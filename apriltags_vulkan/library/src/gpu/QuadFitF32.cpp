#include "vkapriltag/gpu/QuadFitF32.h"

#include "Geometry.h"
#include "PackLanes.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>

#if (defined(__SSE2__) || defined(_M_X64) || defined(_M_AMD64)) && !defined(VKAPRILTAG_NO_SSE2)
#define VKA_HAVE_SSE2 1
#include <emmintrin.h>
#else
#define VKA_HAVE_SSE2 0
#endif
#if defined(__aarch64__) || defined(_M_ARM64)
#define VKA_HAVE_NEON 1
#include <arm_neon.h>
#else
#define VKA_HAVE_NEON 0
#endif

#if defined(_MSC_VER)
#define VKA_RESTRICT __restrict
#else
#define VKA_RESTRICT __restrict__
#endif

namespace vkat::quadf32 {
namespace {

constexpr int kLanes = 8;
constexpr size_t kNMaxima = 10;

// Gaussian filter taps applied to the windowed error.
constexpr std::array<float, 7> kTaps = {
    0.01110899634659290314f, 0.13533528149127960205f, 0.60653066635131835938f, 1.0f,
    0.60653066635131835938f, 0.13533528149127960205f, 0.01110899634659290314f,
};

// Returns the sum of eight lanes, added in a fixed order.
// a: the eight values.
inline float Sum8(const float *a) { return ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7])); }

#if VKA_HAVE_SSE2

// Returns four values less an origin, as floats.
// p: the values.
// Origin: subtracted from each.
inline __m128 LoadF(const int32_t *p, __m128i Origin) { return _mm_cvtepi32_ps(_mm_sub_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p)), Origin)); }

// Returns four values as floats.
// p: the values.
inline __m128 LoadW(const int32_t *p) { return _mm_cvtepi32_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p))); }
#endif

#if VKA_HAVE_SSE2

// Returns a mask that keeps the lanes of a block below Rem.
// Base: the block lane of the mask's first lane.
// Rem: the number of lanes in use.
inline __m128i LaneMask(int Base, int Rem) {
  return _mm_cmplt_epi32(_mm_setr_epi32(Base, Base + 1, Base + 2, Base + 3), _mm_set1_epi32(Rem));
}
#endif

#if VKA_HAVE_SSE2

// Returns the number of set bits.
// m: a mask of four bits.
inline int Popcount4(int m) { return (m & 1) + ((m >> 1) & 1) + ((m >> 2) & 1) + ((m >> 3) & 1); }
#endif

#if VKA_HAVE_NEON

// Returns four values less an origin, as floats.
// p: the values.
// Origin: subtracted from each.
inline float32x4_t LoadF(const int32_t *p, int32x4_t Origin) { return vcvtq_f32_s32(vsubq_s32(vld1q_s32(p), Origin)); }

// Returns four weights as floats; lanes of the block below Rem keep theirs, the others get zero.
// p: the weights.
// Base: the block lane of the first value.
// Rem: the number of lanes in use.
inline float32x4_t LoadW(const int32_t *p, int Base, int Rem) {
  static constexpr int32_t kLane[4] = {0, 1, 2, 3};
  const uint32x4_t Keep = vcltq_s32(vld1q_s32(kLane), vdupq_n_s32(Rem - Base));
  return vcvtq_f32_s32(vandq_s32(vld1q_s32(p), vreinterpretq_s32_u32(Keep)));
}
#endif

// First pass over two segments of points: weight and first moments about (ox, oy). With kSimd the blocks of eight and
// the tail run in SSE2 or NEON (the arrays need 7 readable elements past the end), adding in the same lanes and order
// as the scalar loop.
// p: the points.
// s: the segments [s[0], s[1]) and [s[2], s[3]).
// ox: x origin of the sums.
// oy: y origin of the sums.
// W: receives the total weight.
// sx: receives the weighted sum of x.
// sy: receives the weighted sum of y.
template <bool kSimd>
void Pass1(const Points &p, const size_t s[4], int32_t ox, int32_t oy, float &W, float &sx, float &sy) {
  float aw[kLanes] = {}, ax[kLanes] = {}, ay[kLanes] = {};
  for (int g = 0; g < 2; ++g) {
    size_t k = s[2 * g];
    const size_t to = s[2 * g + 1];
#if VKA_HAVE_SSE2
    if constexpr (kSimd) {
      const __m128i Vox = _mm_set1_epi32(ox), Voy = _mm_set1_epi32(oy);
      __m128 w0 = _mm_loadu_ps(aw), w1 = _mm_loadu_ps(aw + 4), x0 = _mm_loadu_ps(ax), x1 = _mm_loadu_ps(ax + 4),
             y0 = _mm_loadu_ps(ay), y1 = _mm_loadu_ps(ay + 4);
      for (; k < to; k += kLanes) {
        const int Rem = to - k < kLanes ? static_cast<int>(to - k) : kLanes;
        const __m128 fw0 = _mm_cvtepi32_ps(_mm_and_si128(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p.w + k)), LaneMask(0, Rem)));
        const __m128 fw1 = _mm_cvtepi32_ps(_mm_and_si128(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p.w + k + 4)), LaneMask(4, Rem)));
        w0 = _mm_add_ps(w0, fw0);
        w1 = _mm_add_ps(w1, fw1);
        x0 = _mm_add_ps(x0, _mm_mul_ps(fw0, LoadF(p.x + k, Vox)));
        x1 = _mm_add_ps(x1, _mm_mul_ps(fw1, LoadF(p.x + k + 4, Vox)));
        y0 = _mm_add_ps(y0, _mm_mul_ps(fw0, LoadF(p.y + k, Voy)));
        y1 = _mm_add_ps(y1, _mm_mul_ps(fw1, LoadF(p.y + k + 4, Voy)));
      }
      _mm_storeu_ps(aw, w0), _mm_storeu_ps(aw + 4, w1), _mm_storeu_ps(ax, x0), _mm_storeu_ps(ax + 4, x1);
      _mm_storeu_ps(ay, y0), _mm_storeu_ps(ay + 4, y1);
    }
#elif VKA_HAVE_NEON
    if constexpr (kSimd) {
      const int32x4_t Vox = vdupq_n_s32(ox), Voy = vdupq_n_s32(oy);
      float32x4_t w[2], x[2], y[2];
      for (int h = 0; h < 2; ++h) w[h] = vld1q_f32(aw + 4 * h), x[h] = vld1q_f32(ax + 4 * h), y[h] = vld1q_f32(ay + 4 * h);
      for (; k < to; k += kLanes) {
        const int Rem = to - k < kLanes ? static_cast<int>(to - k) : kLanes;
        for (int h = 0; h < 2; ++h) {
          const float32x4_t fw = LoadW(p.w + k + 4 * h, 4 * h, Rem);
          w[h] = vaddq_f32(w[h], fw);
          x[h] = vaddq_f32(x[h], vmulq_f32(fw, LoadF(p.x + k + 4 * h, Vox)));
          y[h] = vaddq_f32(y[h], vmulq_f32(fw, LoadF(p.y + k + 4 * h, Voy)));
        }
      }
      for (int h = 0; h < 2; ++h) vst1q_f32(aw + 4 * h, w[h]), vst1q_f32(ax + 4 * h, x[h]), vst1q_f32(ay + 4 * h, y[h]);
    }
#endif
    if constexpr (!kSimd || !(VKA_HAVE_SSE2 || VKA_HAVE_NEON)) {
      for (; k + kLanes <= to; k += kLanes) {
        for (int l = 0; l < kLanes; ++l) {
          const float w = static_cast<float>(p.w[k + l]);
          aw[l] += w;
          ax[l] += w * static_cast<float>(p.x[k + l] - ox);
          ay[l] += w * static_cast<float>(p.y[k + l] - oy);
        }
      }
      for (int l = 0; k < to; ++k, ++l) {
        const float w = static_cast<float>(p.w[k]);
        aw[l] += w;
        ax[l] += w * static_cast<float>(p.x[k] - ox);
        ay[l] += w * static_cast<float>(p.y[k] - oy);
      }
    }
  }
  W = Sum8(aw);
  sx = Sum8(ax);
  sy = Sum8(ay);
}

// Second pass: second moments and residual first moments about the offset mean.
// p: the points.
// s: the segments [s[0], s[1]) and [s[2], s[3]).
// ox: x origin of the sums.
// oy: y origin of the sums.
// Mux: x of the mean, relative to ox.
// Muy: y of the mean, relative to oy.
// Out: receives the xx, xy and yy moments and the x and y residuals.
template <bool kSimd>
void Pass2(const Points &p, const size_t s[4], int32_t ox, int32_t oy, float Mux, float Muy, float Out[5]) {
  float Axx[kLanes] = {}, Axy[kLanes] = {}, Ayy[kLanes] = {}, Arx[kLanes] = {}, Ary[kLanes] = {};
  for (int g = 0; g < 2; ++g) {
    size_t k = s[2 * g];
    const size_t to = s[2 * g + 1];
#if VKA_HAVE_SSE2
    if constexpr (kSimd) {
      const __m128i Vox = _mm_set1_epi32(ox), Voy = _mm_set1_epi32(oy);
      const __m128 Vmx = _mm_set1_ps(Mux), Vmy = _mm_set1_ps(Muy);
      __m128 xx0 = _mm_loadu_ps(Axx), xx1 = _mm_loadu_ps(Axx + 4), xy0 = _mm_loadu_ps(Axy), xy1 = _mm_loadu_ps(Axy + 4),
             yy0 = _mm_loadu_ps(Ayy), yy1 = _mm_loadu_ps(Ayy + 4), rx0 = _mm_loadu_ps(Arx), rx1 = _mm_loadu_ps(Arx + 4),
             ry0 = _mm_loadu_ps(Ary), ry1 = _mm_loadu_ps(Ary + 4);
      for (; k < to; k += kLanes) {
        const int Rem = to - k < kLanes ? static_cast<int>(to - k) : kLanes;
        const __m128 w0 = _mm_cvtepi32_ps(_mm_and_si128(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p.w + k)), LaneMask(0, Rem)));
        const __m128 w1 = _mm_cvtepi32_ps(_mm_and_si128(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p.w + k + 4)), LaneMask(4, Rem)));
        const __m128 dx0 = _mm_sub_ps(LoadF(p.x + k, Vox), Vmx), dx1 = _mm_sub_ps(LoadF(p.x + k + 4, Vox), Vmx);
        const __m128 dy0 = _mm_sub_ps(LoadF(p.y + k, Voy), Vmy), dy1 = _mm_sub_ps(LoadF(p.y + k + 4, Voy), Vmy);
        const __m128 wx0 = _mm_mul_ps(w0, dx0), wx1 = _mm_mul_ps(w1, dx1);
        const __m128 wy0 = _mm_mul_ps(w0, dy0), wy1 = _mm_mul_ps(w1, dy1);
        xx0 = _mm_add_ps(xx0, _mm_mul_ps(wx0, dx0));
        xx1 = _mm_add_ps(xx1, _mm_mul_ps(wx1, dx1));
        xy0 = _mm_add_ps(xy0, _mm_mul_ps(wx0, dy0));
        xy1 = _mm_add_ps(xy1, _mm_mul_ps(wx1, dy1));
        yy0 = _mm_add_ps(yy0, _mm_mul_ps(wy0, dy0));
        yy1 = _mm_add_ps(yy1, _mm_mul_ps(wy1, dy1));
        rx0 = _mm_add_ps(rx0, wx0);
        rx1 = _mm_add_ps(rx1, wx1);
        ry0 = _mm_add_ps(ry0, wy0);
        ry1 = _mm_add_ps(ry1, wy1);
      }
      _mm_storeu_ps(Axx, xx0), _mm_storeu_ps(Axx + 4, xx1), _mm_storeu_ps(Axy, xy0), _mm_storeu_ps(Axy + 4, xy1);
      _mm_storeu_ps(Ayy, yy0), _mm_storeu_ps(Ayy + 4, yy1), _mm_storeu_ps(Arx, rx0), _mm_storeu_ps(Arx + 4, rx1);
      _mm_storeu_ps(Ary, ry0), _mm_storeu_ps(Ary + 4, ry1);
    }
#elif VKA_HAVE_NEON
    if constexpr (kSimd) {
      const int32x4_t Vox = vdupq_n_s32(ox), Voy = vdupq_n_s32(oy);
      const float32x4_t Vmx = vdupq_n_f32(Mux), Vmy = vdupq_n_f32(Muy);
      float *const pSums[5] = {Axx, Axy, Ayy, Arx, Ary};
      float32x4_t Acc[5][2];
      for (int i = 0; i < 5; ++i) Acc[i][0] = vld1q_f32(pSums[i]), Acc[i][1] = vld1q_f32(pSums[i] + 4);
      for (; k < to; k += kLanes) {
        const int Rem = to - k < kLanes ? static_cast<int>(to - k) : kLanes;
        for (int h = 0; h < 2; ++h) {
          const float32x4_t w = LoadW(p.w + k + 4 * h, 4 * h, Rem);
          const float32x4_t dx = vsubq_f32(LoadF(p.x + k + 4 * h, Vox), Vmx), dy = vsubq_f32(LoadF(p.y + k + 4 * h, Voy), Vmy);
          const float32x4_t wx = vmulq_f32(w, dx), wy = vmulq_f32(w, dy);
          Acc[0][h] = vaddq_f32(Acc[0][h], vmulq_f32(wx, dx));
          Acc[1][h] = vaddq_f32(Acc[1][h], vmulq_f32(wx, dy));
          Acc[2][h] = vaddq_f32(Acc[2][h], vmulq_f32(wy, dy));
          Acc[3][h] = vaddq_f32(Acc[3][h], wx);
          Acc[4][h] = vaddq_f32(Acc[4][h], wy);
        }
      }
      for (int i = 0; i < 5; ++i) vst1q_f32(pSums[i], Acc[i][0]), vst1q_f32(pSums[i] + 4, Acc[i][1]);
    }
#endif
    if constexpr (!kSimd || !(VKA_HAVE_SSE2 || VKA_HAVE_NEON)) {
      for (; k + kLanes <= to; k += kLanes) {
        for (int l = 0; l < kLanes; ++l) {
          const float w = static_cast<float>(p.w[k + l]);
          const float dx = static_cast<float>(p.x[k + l] - ox) - Mux;
          const float dy = static_cast<float>(p.y[k + l] - oy) - Muy;
          const float wx = w * dx, wy = w * dy;
          Axx[l] += wx * dx;
          Axy[l] += wx * dy;
          Ayy[l] += wy * dy;
          Arx[l] += wx;
          Ary[l] += wy;
        }
      }
      for (int l = 0; k < to; ++k, ++l) {
        const float w = static_cast<float>(p.w[k]);
        const float dx = static_cast<float>(p.x[k] - ox) - Mux;
        const float dy = static_cast<float>(p.y[k] - oy) - Muy;
        const float wx = w * dx, wy = w * dy;
        Axx[l] += wx * dx;
        Axy[l] += wx * dy;
        Ayy[l] += wy * dy;
        Arx[l] += wx;
        Ary[l] += wy;
      }
    }
  }
  Out[0] = Sum8(Axx);
  Out[1] = Sum8(Axy);
  Out[2] = Sum8(Ayy);
  Out[3] = Sum8(Arx);
  Out[4] = Sum8(Ary);
}

// Fits a line to one set, branch free so the batch loop vectorises.
// W: total weight.
// N: point count.
// sxx: second moment in x.
// sxy: mixed second moment.
// syy: second moment in y.
// Err: receives the summed squared error.
// Mse: receives the mean squared error, infinite without weight.
// nx: receives x of the unit normal.
// ny: receives y of the unit normal.
inline void LineKernel(float W, float N, float sxx, float sxy, float syy, float &Err, float &Mse, float &nx,
                       float &ny) {
  const float Inv = 1.0f / W;
  const float Vxx = sxx * Inv, Vxy = sxy * Inv, Vyy = syy * Inv;
  const float Diff = Vxx - Vyy, Sum = Vxx + Vyy;
  const float Hyp = std::sqrt(Diff * Diff + 4.0f * Vxy * Vxy);
  const float Eig = (Sum - Hyp) * 0.125f;
  const float nx1 = Diff - Hyp, ny1 = 2.0f * Vxy;
  const float nx2 = 2.0f * Vxy, ny2 = (0.0f - Diff) - Hyp;
  const float m1 = nx1 * nx1 + ny1 * ny1, m2 = nx2 * nx2 + ny2 * ny2;
  const bool First = m1 > m2;
  const float ax = First ? nx1 : nx2, ay = First ? ny1 : ny2;
  const float Length = std::sqrt(ax * ax + ay * ay);
  nx = ax / Length;
  ny = ay / Length;
  Err = N * Eig;
  Mse = W > 0.0f ? Eig : std::numeric_limits<float>::infinity();
}

}  // namespace

// Implements SegmentMomentsAbout.
// p: the points.
// a0: start of the first range.
// a1: end of the first range.
// b0: start of the second range.
// b1: end of the second range.
// ox: x the sums are taken about.
// oy: y the sums are taken about.
// BlobX0: x of the blob's origin.
// BlobY0: y of the blob's origin.
template <bool kSimd>
Centred SegmentMomentsAboutImpl(const Points &p, size_t a0, size_t a1, size_t b0, size_t b1, int32_t ox, int32_t oy,
                                int32_t BlobX0, int32_t BlobY0) {
  Centred c;
  c.N = static_cast<float>((a1 - a0) + (b1 - b0));
  if (c.N == 0) return c;
  const size_t s[4] = {a0, a1, b0, b1};
  float W, sx, sy;
  Pass1<kSimd>(p, s, ox, oy, W, sx, sy);
  c.W = W;
  if (!(W > 0.0f)) return c;
  const float Inv = 1.0f / W;
  const float Mux = sx * Inv, Muy = sy * Inv;
  float m[5];
  Pass2<kSimd>(p, s, ox, oy, Mux, Muy, m);
  const float rx = m[3] * Inv, ry = m[4] * Inv;
  c.sxx = m[0] - m[3] * rx;
  c.sxy = m[1] - m[3] * ry;
  c.syy = m[2] - m[4] * ry;
  c.mx = static_cast<float>(ox - BlobX0) + (Mux + rx);
  c.my = static_cast<float>(oy - BlobY0) + (Muy + ry);
  return c;
}

// Implements SegmentMoments, taking the sums about the first point of the ranges.
// p: the points.
// a0: start of the first range.
// a1: end of the first range.
// b0: start of the second range.
// b1: end of the second range.
// BlobX0: x of the blob's origin.
// BlobY0: y of the blob's origin.
template <bool kSimd>
Centred SegmentMomentsImpl(const Points &p, size_t a0, size_t a1, size_t b0, size_t b1, int32_t BlobX0,
                          int32_t BlobY0) {
  const size_t First = a0 < a1 ? a0 : b0;
  return SegmentMomentsAboutImpl<kSimd>(p, a0, a1, b0, b1, p.x[First], p.y[First], BlobX0, BlobY0);
}

Centred SegmentMomentsAbout(const Points &p, size_t a0, size_t a1, size_t b0, size_t b1, int32_t ox, int32_t oy,
                            int32_t BlobX0, int32_t BlobY0) {
  return SegmentMomentsAboutImpl<true>(p, a0, a1, b0, b1, ox, oy, BlobX0, BlobY0);
}

Centred SegmentMomentsAboutScalar(const Points &p, size_t a0, size_t a1, size_t b0, size_t b1, int32_t ox, int32_t oy,
                                  int32_t BlobX0, int32_t BlobY0) {
  return SegmentMomentsAboutImpl<false>(p, a0, a1, b0, b1, ox, oy, BlobX0, BlobY0);
}

Centred SegmentMoments(const Points &p, size_t a0, size_t a1, size_t b0, size_t b1, int32_t BlobX0,
                       int32_t BlobY0) {
  return SegmentMomentsImpl<true>(p, a0, a1, b0, b1, BlobX0, BlobY0);
}

void Unpack(const RawLineFitPoint *pPts, size_t n, int32_t *x, int32_t *y, int32_t *w) {
  size_t k = 0;
#if VKA_HAVE_SSE2
  const __m128i m14 = _mm_set1_epi32(0x3FFF), m10 = _mm_set1_epi32(0x3FF);
  for (; k + 4 <= n; k += 4) {
    const __m128 a = _mm_castsi128_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(pPts + k)));
    const __m128 b = _mm_castsi128_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(pPts + k + 2)));
    const __m128i xy = _mm_castps_si128(_mm_shuffle_ps(a, b, _MM_SHUFFLE(2, 0, 2, 0)));
    const __m128i wb = _mm_castps_si128(_mm_shuffle_ps(a, b, _MM_SHUFFLE(3, 1, 3, 1)));
    _mm_storeu_si128(reinterpret_cast<__m128i *>(x + k), _mm_and_si128(xy, m14));
    _mm_storeu_si128(reinterpret_cast<__m128i *>(y + k), _mm_and_si128(_mm_srli_epi32(xy, 14), m14));
    _mm_storeu_si128(reinterpret_cast<__m128i *>(w + k), _mm_and_si128(wb, m10));
  }
#elif VKA_HAVE_NEON
  const uint32x4_t m14 = vdupq_n_u32(0x3FFF), m10 = vdupq_n_u32(0x3FF);
  for (; k + 4 <= n; k += 4) {
    const uint32x4x2_t v = vld2q_u32(reinterpret_cast<const uint32_t *>(pPts + k));
    vst1q_s32(x + k, vreinterpretq_s32_u32(vandq_u32(v.val[0], m14)));
    vst1q_s32(y + k, vreinterpretq_s32_u32(vandq_u32(vshrq_n_u32(v.val[0], 14), m14)));
    vst1q_s32(w + k, vreinterpretq_s32_u32(vandq_u32(v.val[1], m10)));
  }
#endif
  for (; k < n; ++k) {
    x[k] = pPts[k].X2();
    y[k] = pPts[k].Y2();
    w[k] = pPts[k].W();
  }
}

Centred SegmentMomentsScalar(const Points &p, size_t a0, size_t a1, size_t b0, size_t b1, int32_t BlobX0,
                             int32_t BlobY0) {
  return SegmentMomentsImpl<false>(p, a0, a1, b0, b1, BlobX0, BlobY0);
}

Centred RangeMoments(const Points &p, size_t n, size_t i0, size_t i1, int32_t BlobX0, int32_t BlobY0) {
  if (i0 < i1) return SegmentMoments(p, i0, i1 + 1, 0, 0, BlobX0, BlobY0);
  return SegmentMoments(p, i0, n, 0, i1 + 1, BlobX0, BlobY0);
}

Centred SinglePoint(float x, float y, float w) {
  Centred c;
  c.W = w;
  c.N = 1;
  c.mx = x;
  c.my = y;
  return c;
}

Centred Merge(const Centred &a, const Centred &b) {
  Centred c;
  c.N = a.N + b.N;
  c.W = a.W + b.W;
  if (!(c.W > 0.0f)) return c;
  const float Inv = 1.0f / c.W;
  const float dx = b.mx - a.mx, dy = b.my - a.my;
  const float f = a.W * b.W * Inv;
  c.mx = a.mx + dx * (b.W * Inv);
  c.my = a.my + dy * (b.W * Inv);
  c.sxx = a.sxx + b.sxx + dx * dx * f;
  c.sxy = a.sxy + b.sxy + dx * dy * f;
  c.syy = a.syy + b.syy + dy * dy * f;
  return c;
}

LineFit FitLine(const Centred &c) {
  LineFit f;
  LineKernel(c.W, c.N, c.sxx, c.sxy, c.syy, f.Err, f.Mse, f.nx, f.ny);
  return f;
}

void FitLines(const float *VKA_RESTRICT W, const float *VKA_RESTRICT N, const float *VKA_RESTRICT sxx,
              const float *VKA_RESTRICT sxy, const float *VKA_RESTRICT syy, size_t Count, float *VKA_RESTRICT pErr,
              float *VKA_RESTRICT pMse, float *VKA_RESTRICT nx, float *VKA_RESTRICT ny) {
  size_t i = 0;
#if VKA_HAVE_SSE2
  // The same operations in the same order as LineKernel, four sets at a time.
  const __m128 One = _mm_set1_ps(1.0f), Four = _mm_set1_ps(4.0f), Two = _mm_set1_ps(2.0f), Eighth = _mm_set1_ps(0.125f);
  const __m128 Zero = _mm_setzero_ps(), Inf = _mm_set1_ps(std::numeric_limits<float>::infinity());
  for (; i + 4 <= Count; i += 4) {
    const __m128 w = _mm_loadu_ps(W + i), n = _mm_loadu_ps(N + i);
    const __m128 Inv = _mm_div_ps(One, w);
    const __m128 Vxx = _mm_mul_ps(_mm_loadu_ps(sxx + i), Inv), Vxy = _mm_mul_ps(_mm_loadu_ps(sxy + i), Inv);
    const __m128 Vyy = _mm_mul_ps(_mm_loadu_ps(syy + i), Inv);
    const __m128 Diff = _mm_sub_ps(Vxx, Vyy), Sum = _mm_add_ps(Vxx, Vyy);
    const __m128 Hyp = _mm_sqrt_ps(_mm_add_ps(_mm_mul_ps(Diff, Diff), _mm_mul_ps(_mm_mul_ps(Four, Vxy), Vxy)));
    const __m128 Eig = _mm_mul_ps(_mm_sub_ps(Sum, Hyp), Eighth);
    const __m128 nx1 = _mm_sub_ps(Diff, Hyp), ny1 = _mm_mul_ps(Two, Vxy);
    const __m128 nx2 = _mm_mul_ps(Two, Vxy), ny2 = _mm_sub_ps(_mm_sub_ps(Zero, Diff), Hyp);
    const __m128 m1 = _mm_add_ps(_mm_mul_ps(nx1, nx1), _mm_mul_ps(ny1, ny1));
    const __m128 m2 = _mm_add_ps(_mm_mul_ps(nx2, nx2), _mm_mul_ps(ny2, ny2));
    const __m128 First = _mm_cmpgt_ps(m1, m2);
    const __m128 ax = _mm_or_ps(_mm_and_ps(First, nx1), _mm_andnot_ps(First, nx2));
    const __m128 ay = _mm_or_ps(_mm_and_ps(First, ny1), _mm_andnot_ps(First, ny2));
    const __m128 Length = _mm_sqrt_ps(_mm_add_ps(_mm_mul_ps(ax, ax), _mm_mul_ps(ay, ay)));
    _mm_storeu_ps(nx + i, _mm_div_ps(ax, Length));
    _mm_storeu_ps(ny + i, _mm_div_ps(ay, Length));
    _mm_storeu_ps(pErr + i, _mm_mul_ps(n, Eig));
    const __m128 Positive = _mm_cmpgt_ps(w, Zero);
    _mm_storeu_ps(pMse + i, _mm_or_ps(_mm_and_ps(Positive, Eig), _mm_andnot_ps(Positive, Inf)));
  }
#endif
  for (; i < Count; ++i) LineKernel(W[i], N[i], sxx[i], sxy[i], syy[i], pErr[i], pMse[i], nx[i], ny[i]);
}

void LineParams(const Centred &c, int32_t BlobX0, int32_t BlobY0, double Out[4]) {
  const LineFit f = FitLine(c);
  Out[0] = (static_cast<double>(BlobX0) + static_cast<double>(c.mx)) * 0.5;
  Out[1] = (static_cast<double>(BlobY0) + static_cast<double>(c.my)) * 0.5;
  Out[2] = f.nx;
  Out[3] = f.ny;
}

namespace {

constexpr size_t kMaxWindow = 48;

// Exclusive prefix sums, within one chunk of the extended contour, of the per-point terms about the
// chunk's first point; tot holds the sums over the whole chunk.
struct Chunk {
  float P[6][kMaxWindow];
  float Tot[6];
  int32_t ox, oy;
};

// Fills a chunk of the extended contour, whose element e is point (e - k) of the contour, wrapping.
// p: the points.
// n: their number.
// k: half the window.
// L: the chunk length, 2k + 1.
// c: the chunk's index; it covers extended elements [c * L, (c + 1) * L).
// ch: receives the chunk.
void BuildChunk(const Points &p, size_t n, size_t k, size_t L, size_t c, Chunk &ch) {
  int32_t lx[kMaxWindow], ly[kMaxWindow], lw[kMaxWindow];
  const size_t Src = (c * L + n - k) % n;
  const size_t Head = std::min(L, n - Src);
  for (size_t j = 0; j < Head; ++j) {
    lx[j] = p.x[Src + j];
    ly[j] = p.y[Src + j];
    lw[j] = p.w[Src + j];
  }
  for (size_t j = Head; j < L; ++j) {
    lx[j] = p.x[j - Head];
    ly[j] = p.y[j - Head];
    lw[j] = p.w[j - Head];
  }
  ch.ox = lx[0];
  ch.oy = ly[0];
  float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0;
  for (size_t j = 0; j < L; ++j) {
    const float w = static_cast<float>(lw[j]);
    const float dx = static_cast<float>(lx[j] - ch.ox), dy = static_cast<float>(ly[j] - ch.oy);
    const float wx = w * dx, wy = w * dy;
    ch.P[0][j] = a0;
    ch.P[1][j] = a1;
    ch.P[2][j] = a2;
    ch.P[3][j] = a3;
    ch.P[4][j] = a4;
    ch.P[5][j] = a5;
    a0 += w;
    a1 += wx;
    a2 += wy;
    a3 += wx * dx;
    a4 += wx * dy;
    a5 += wy * dy;
  }
  ch.Tot[0] = a0;
  ch.Tot[1] = a1;
  ch.Tot[2] = a2;
  ch.Tot[3] = a3;
  ch.Tot[4] = a4;
  ch.Tot[5] = a5;
}

// Computes the errors of the windows starting in a chunk: the rest of the chunk (its total less its prefix) plus the
// prefix of the next chunk moved to this chunk's origin.
// Cur: the chunk the windows start in.
// Next: the chunk after it.
// L: the chunk length.
// Rows: the number of windows.
// pError: receives Rows errors.
void CombineChunk(const Chunk &Cur, const Chunk &Next, size_t L, size_t Rows, float *VKA_RESTRICT pError) {
  const float dx = static_cast<float>(Next.ox - Cur.ox), dy = static_cast<float>(Next.oy - Cur.oy);
  const float Lf = static_cast<float>(L);
  const float t0 = Cur.Tot[0], t1 = Cur.Tot[1], t2 = Cur.Tot[2], t3 = Cur.Tot[3], t4 = Cur.Tot[4], t5 = Cur.Tot[5];
  const float *VKA_RESTRICT c0 = Cur.P[0], *VKA_RESTRICT c1 = Cur.P[1], *VKA_RESTRICT c2 = Cur.P[2],
                            *VKA_RESTRICT c3 = Cur.P[3], *VKA_RESTRICT c4 = Cur.P[4], *VKA_RESTRICT c5 = Cur.P[5];
  const float *VKA_RESTRICT n0 = Next.P[0], *VKA_RESTRICT n1 = Next.P[1], *VKA_RESTRICT n2 = Next.P[2],
                            *VKA_RESTRICT n3 = Next.P[3], *VKA_RESTRICT n4 = Next.P[4], *VKA_RESTRICT n5 = Next.P[5];
  for (int r = 0; r < static_cast<int>(Rows); ++r) {
    const float W = (t0 - c0[r]) + n0[r];
    const float Mx = (t1 - c1[r]) + (n1[r] + dx * n0[r]);
    const float My = (t2 - c2[r]) + (n2[r] + dy * n0[r]);
    const float Mxx = (t3 - c3[r]) + (n3[r] + 2.0f * dx * n1[r] + dx * dx * n0[r]);
    const float Mxy = (t4 - c4[r]) + (n4[r] + dx * n2[r] + dy * n1[r] + dx * dy * n0[r]);
    const float Myy = (t5 - c5[r]) + (n5[r] + 2.0f * dy * n2[r] + dy * dy * n0[r]);
    const float Inv = 1.0f / W;
    const float Vxx = (Mxx - Mx * Mx * Inv) * Inv, Vxy = (Mxy - Mx * My * Inv) * Inv;
    const float Vyy = (Myy - My * My * Inv) * Inv;
    const float Diff = Vxx - Vyy;
    const float Hyp = std::sqrt(Diff * Diff + 4.0f * Vxy * Vxy);
    pError[r] = Lf * 0.125f * ((Vxx + Vyy) - Hyp);
  }
}

}  // namespace

void WindowErrors(const Points &p, size_t n, size_t k, float *pError) {
  const size_t L = 2 * k + 1;
  Chunk Store[2];
  int Cur = 0;
  BuildChunk(p, n, k, L, 0, Store[Cur]);
  for (size_t c = 0; c * L < n; ++c) {
    BuildChunk(p, n, k, L, c + 1, Store[Cur ^ 1]);
    CombineChunk(Store[Cur], Store[Cur ^ 1], L, std::min(L, n - c * L), pError + c * L);
    Cur ^= 1;
  }
}

bool FitArcs(const Points &p, size_t n, const uint32_t Idx[4], float MaxMse, Sides *pOut) {
  pOut->x0 = p.x[0];
  pOut->y0 = p.y[0];
  for (int k = 0; k < 4; ++k) {
    pOut->Side[k] = RangeMoments(p, n, Idx[k], Idx[(k + 1) % 4], pOut->x0, pOut->y0);
    if (FitLine(pOut->Side[k]).Mse > MaxMse) return false;
  }
  return true;
}

bool FitPeaks(const DetectorConfig &Config, const Points &p, size_t n, Scratch &HullWork, uint32_t Indices[4],
              Sides *pOut) {
  const int32_t x0 = p.x[0], y0 = p.y[0];
  pOut->x0 = x0;
  pOut->y0 = y0;
  const size_t k = std::min<size_t>(20, n / 12);
  HullWork.Error.resize(n);
  float *pError = HullWork.Error.data();
  if (k >= 1 && n > 2 * k + 1) {
    WindowErrors(p, n, k, pError);
  } else {
    const Centred Total = SegmentMoments(p, 0, n, 0, 0, x0, y0);
    for (size_t i = 0; i < n; ++i) {
      const Centred One = SinglePoint(static_cast<float>(p.x[i] - x0), static_cast<float>(p.y[i] - y0),
                                      static_cast<float>(p.w[i]));
      pError[i] = FitLine(Merge(Total, One)).Err;
    }
  }

  // 7-tap filter over the errors padded with their wrap-around.
  constexpr size_t kHalf = kTaps.size() / 2;
  std::vector<float> &Padded = HullWork.Padded;
  Padded.resize(n + 2 * kHalf);
  for (size_t j = 0; j < kHalf; ++j) {
    Padded[j] = pError[(j + n - kHalf) % n];
    Padded[n + kHalf + j] = pError[j % n];
  }
  std::copy(pError, pError + n, Padded.begin() + kHalf);
  std::vector<float> &Filtered = HullWork.Filtered;
  Filtered.resize(n + 2);
  {
    const float *VKA_RESTRICT e = Padded.data();
    float *VKA_RESTRICT f = Filtered.data() + 1;
    for (size_t i = 0; i < n; ++i) {
      f[i] = e[i] * kTaps[0] + e[i + 1] * kTaps[1] + e[i + 2] * kTaps[2] + e[i + 3] * kTaps[3] +
             e[i + 4] * kTaps[4] + e[i + 5] * kTaps[5] + e[i + 6] * kTaps[6];
    }
    Filtered[0] = f[n - 1];
    Filtered[n + 1] = f[0];
  }

  // Peaks are strict local maxima, stored negated so an ascending sort puts the strongest first.
  HullWork.Mask.resize(n);
  {
    const float *VKA_RESTRICT f = Filtered.data();
    int32_t *VKA_RESTRICT m = HullWork.Mask.data();
    for (size_t i = 0; i < n; ++i) m[i] = static_cast<int32_t>(f[i + 1] > f[i]) & static_cast<int32_t>(f[i + 1] > f[i + 2]);
  }
  auto &Peaks = HullWork.Peaks;
  Peaks.clear();
  for (size_t i = 0; i < n; ++i) {
    if (HullWork.Mask[i]) Peaks.emplace_back(-Filtered[i + 1], static_cast<uint32_t>(i));
  }
  const size_t K = std::min<size_t>(Peaks.size(), kNMaxima);
  if (K < 4) return false;
  std::partial_sort(Peaks.begin(), Peaks.begin() + static_cast<std::ptrdiff_t>(K), Peaks.end(),
                    [](const auto &a, const auto &b) { return a.first != b.first ? a.first < b.first : a.second < b.second; });
  std::array<uint32_t, kNMaxima> pk{};
  for (size_t j = 0; j < K; ++j) pk[j] = Peaks[j].second;
  std::sort(pk.begin(), pk.begin() + K);

  // Arcs between consecutive peaks, then every segment by merging arcs: (a, b) with a < b above the
  // diagonal of the K x K tables, the closing segment (b, a) below it.
  Centred Arc[kNMaxima], pt[kNMaxima];
  for (size_t j = 0; j < K; ++j) {
    Arc[j] = j + 1 < K ? SegmentMoments(p, pk[j], pk[j + 1], 0, 0, x0, y0)
                       : SegmentMoments(p, pk[j], n, 0, pk[0], x0, y0);
    pt[j] = SinglePoint(static_cast<float>(p.x[pk[j]] - x0), static_cast<float>(p.y[pk[j]] - y0),
                        static_cast<float>(p.w[pk[j]]));
  }
  constexpr size_t kCells = kNMaxima * (kNMaxima - 1) / 2;
  float sW[kCells], sN[kCells], sxx[kCells], sxy[kCells], syy[kCells];
  float Smx[kCells], Smy[kCells];
  float Err[kCells], Mse[kCells], nx[kCells], ny[kCells];
  const size_t Cells = K * (K - 1) / 2;
  // Forward segments (a, b), a < b, in row order.
  auto Fwd = [K](size_t a, size_t b) { return a * K - a * (a + 1) / 2 + (b - a - 1); };
  auto Put = [&](size_t Cell, const Centred &c) {
    sW[Cell] = c.W;
    sN[Cell] = c.N;
    sxx[Cell] = c.sxx;
    sxy[Cell] = c.sxy;
    syy[Cell] = c.syy;
    Smx[Cell] = c.mx;
    Smy[Cell] = c.my;
  };
  auto Get = [&](size_t Cell) {
    Centred c;
    c.W = sW[Cell];
    c.N = sN[Cell];
    c.mx = Smx[Cell];
    c.my = Smy[Cell];
    c.sxx = sxx[Cell];
    c.sxy = sxy[Cell];
    c.syy = syy[Cell];
    return c;
  };
  for (size_t a = 0; a + 1 < K; ++a) {
    Centred Run = Arc[a];
    for (size_t b = a + 1; b < K; ++b) {
      Put(Fwd(a, b), Merge(Run, pt[b]));
      Run = Merge(Run, Arc[b]);
    }
  }
  Centred Tail[kNMaxima], Head[kNMaxima];
  Tail[K - 1] = Arc[K - 1];
  for (size_t b = K - 1; b-- > 1;) Tail[b] = Merge(Arc[b], Tail[b + 1]);
  Head[1] = Arc[0];
  for (size_t a = 2; a < K; ++a) Head[a] = Merge(Head[a - 1], Arc[a - 1]);
  FitLines(sW, sN, sxx, sxy, syy, Cells, Err, Mse, nx, ny);
  // The closing segment (b, a), b > a, from the arcs b.. and ..a plus the end point; fitted when first reached.
  auto ClosingSet = [&](size_t b, size_t a) {
    const Centred Joined = a == 0 ? Tail[b] : Merge(Tail[b], Head[a]);
    return Merge(Joined, pt[a]);
  };
  float Cerr[kNMaxima][kNMaxima], Cmse[kNMaxima][kNMaxima];
  bool Cdone[kNMaxima][kNMaxima] = {};
  auto Closing = [&](size_t b, size_t a) {
    if (!Cdone[b][a]) {
      Cdone[b][a] = true;
      const LineFit f = FitLine(ClosingSet(b, a));
      Cerr[b][a] = f.Err;
      Cmse[b][a] = f.Mse;
    }
  };

  const float MaxMse = Config.MaxLineFitMse;
  float BestError = std::numeric_limits<float>::max();
  size_t Best[4] = {0, 0, 0, 0};
  for (size_t m0 = 0; m0 + 3 < K; ++m0) {
    for (size_t m1 = m0 + 1; m1 + 2 < K; ++m1) {
      const size_t c01 = Fwd(m0, m1);
      if (Mse[c01] > MaxMse) continue;
      const float e01 = Err[c01];
      const float n01x = nx[c01], n01y = ny[c01];
      for (size_t m2 = m1 + 1; m2 + 1 < K; ++m2) {
        const size_t c12 = Fwd(m1, m2);
        if (Mse[c12] > MaxMse) continue;
        const float e12 = Err[c12];
        const double Dot = static_cast<double>(n01x) * nx[c12] + static_cast<double>(n01y) * ny[c12];
        if (std::fabs(Dot) > Config.CosCriticalRad) continue;
        for (size_t m3 = m2 + 1; m3 < K; ++m3) {
          const size_t c23 = Fwd(m2, m3);
          if (Mse[c23] > MaxMse) continue;
          Closing(m3, m0);
          if (Cmse[m3][m0] > MaxMse) continue;
          const float Total = e01 + e12 + Err[c23] + Cerr[m3][m0];
          if (Total < BestError) {
            BestError = Total;
            Best[0] = m0, Best[1] = m1, Best[2] = m2, Best[3] = m3;
          }
        }
      }
    }
  }
  if (BestError == std::numeric_limits<float>::max()) return false;
  if (!(static_cast<double>(BestError) < Config.MaxLineFitMse * static_cast<double>(n))) return false;

  for (int j = 0; j < 4; ++j) {
    Indices[j] = pk[Best[j]];
    const size_t From = Best[j], to = Best[(j + 1) % 4];
    pOut->Side[j] = From < to ? Get(Fwd(From, to)) : ClosingSet(From, to);
  }
  return true;
}

void BoundsAndKeys(const Points &p, size_t n, int32_t PointBounds[4], uint32_t *pKeys) {
  int32_t Lox = INT32_MAX, Hix = 0, Loy = INT32_MAX, Hiy = 0;
  size_t i = 0;
#if VKA_HAVE_SSE2
  __m128i Vlx = _mm_set1_epi32(INT32_MAX), Vhx = _mm_setzero_si128(), Vly = Vlx, Vhy = Vhx;
  for (; i + 4 <= n; i += 4) {
    const __m128i x = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p.x + i));
    const __m128i y = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p.y + i));
    __m128i m = _mm_cmplt_epi32(x, Vlx);
    Vlx = _mm_or_si128(_mm_and_si128(m, x), _mm_andnot_si128(m, Vlx));
    m = _mm_cmpgt_epi32(x, Vhx);
    Vhx = _mm_or_si128(_mm_and_si128(m, x), _mm_andnot_si128(m, Vhx));
    m = _mm_cmplt_epi32(y, Vly);
    Vly = _mm_or_si128(_mm_and_si128(m, y), _mm_andnot_si128(m, Vly));
    m = _mm_cmpgt_epi32(y, Vhy);
    Vhy = _mm_or_si128(_mm_and_si128(m, y), _mm_andnot_si128(m, Vhy));
    if (pKeys != nullptr) _mm_storeu_si128(reinterpret_cast<__m128i *>(pKeys + i), _mm_or_si128(_mm_slli_epi32(x, 14), y));
  }
  int32_t t[4];
  _mm_storeu_si128(reinterpret_cast<__m128i *>(t), Vlx);
  for (int l = 0; l < 4; ++l) Lox = std::min(Lox, t[l]);
  _mm_storeu_si128(reinterpret_cast<__m128i *>(t), Vhx);
  for (int l = 0; l < 4; ++l) Hix = std::max(Hix, t[l]);
  _mm_storeu_si128(reinterpret_cast<__m128i *>(t), Vly);
  for (int l = 0; l < 4; ++l) Loy = std::min(Loy, t[l]);
  _mm_storeu_si128(reinterpret_cast<__m128i *>(t), Vhy);
  for (int l = 0; l < 4; ++l) Hiy = std::max(Hiy, t[l]);
#endif
  for (; i < n; ++i) {
    const int32_t x = p.x[i], y = p.y[i];
    Lox = std::min(Lox, x);
    Hix = std::max(Hix, x);
    Loy = std::min(Loy, y);
    Hiy = std::max(Hiy, y);
    if (pKeys != nullptr) pKeys[i] = static_cast<uint32_t>(x) << 14 | static_cast<uint32_t>(y);
  }
  PointBounds[0] = Lox, PointBounds[1] = Hix, PointBounds[2] = Loy, PointBounds[3] = Hiy;
}

bool FitHullSide(const Points &p, size_t n, int32_t BlobX0, int32_t BlobY0, const HullEdge &e, double Band,
                 HullScratch &h, Centred *pOut, bool Simd) {
  const float ux = static_cast<float>(e.ux), uy = static_cast<float>(e.uy);
  const float Len = static_cast<float>(e.Len), Window = static_cast<float>(e.Window), Fband = static_cast<float>(Band);
  const float lo = -Fband, hi = Len + Fband;
  h.nx.resize(n + 4);
  h.ny.resize(n + 4);
  h.Idx.resize(n + 4);
  h.px.resize(n + 8);
  h.py.resize(n + 8);
  h.pw.resize(n + 8);
  h.wm.resize(n + 8);
  // The points beside the edge, which are all that the rest of the fit reads.
  float *VKA_RESTRICT pNearx = h.nx.data(), *VKA_RESTRICT pNeary = h.ny.data();
  int32_t *VKA_RESTRICT px = h.px.data(), *VKA_RESTRICT py = h.py.data(), *VKA_RESTRICT pw = h.pw.data();
  size_t Count = 0;
  const auto Take = [&](size_t i, int Keep) {
    pNearx[Count] = static_cast<float>(p.x[i] - e.p0x);
    pNeary[Count] = static_cast<float>(p.y[i] - e.p0y);
    px[Count] = p.x[i];
    py[Count] = p.y[i];
    pw[Count] = p.w[i];
    Count += static_cast<size_t>(Keep);
  };
  {
    size_t i = 0;
#if VKA_HAVE_SSE2
    if (Simd) {
      const __m128i Opx = _mm_set1_epi32(e.p0x), Opy = _mm_set1_epi32(e.p0y);
      const __m128 Vux = _mm_set1_ps(ux), Vuy = _mm_set1_ps(uy), Vwin = _mm_set1_ps(Window), Vlo = _mm_set1_ps(lo),
                   Vhi = _mm_set1_ps(hi), Vabs = _mm_castsi128_ps(_mm_set1_epi32(0x7FFFFFFF));
      for (; i + 4 <= n; i += 4) {
        const __m128 dx = LoadF(p.x + i, Opx), dy = LoadF(p.y + i, Opy);
        const __m128 Along = _mm_add_ps(_mm_mul_ps(dx, Vux), _mm_mul_ps(dy, Vuy));
        const __m128 Across = _mm_sub_ps(_mm_mul_ps(dx, Vuy), _mm_mul_ps(dy, Vux));
        const int Keep = _mm_movemask_ps(_mm_and_ps(
            _mm_and_ps(_mm_cmple_ps(_mm_and_ps(Across, Vabs), Vwin), _mm_cmpge_ps(Along, Vlo)), _mm_cmple_ps(Along, Vhi)));
        if (Keep == 0) continue;
        for (int l = 0; l < 4; ++l) Take(i + static_cast<size_t>(l), (Keep >> l) & 1);
      }
    }
#elif VKA_HAVE_NEON
    if (Simd) {
      const int32x4_t Opx = vdupq_n_s32(e.p0x), Opy = vdupq_n_s32(e.p0y);
      const float32x4_t Vwin = vdupq_n_f32(Window), Vlo = vdupq_n_f32(lo), Vhi = vdupq_n_f32(hi);
      for (; i + 4 <= n; i += 4) {
        const float32x4_t dx = vcvtq_f32_s32(vsubq_s32(vld1q_s32(p.x + i), Opx)), dy = vcvtq_f32_s32(vsubq_s32(vld1q_s32(p.y + i), Opy));
        const float32x4_t Along = vaddq_f32(vmulq_n_f32(dx, ux), vmulq_n_f32(dy, uy));
        const float32x4_t Across = vsubq_f32(vmulq_n_f32(dx, uy), vmulq_n_f32(dy, ux));
        const uint32x4_t Keep = vandq_u32(vandq_u32(vcleq_f32(vabsq_f32(Across), Vwin), vcgeq_f32(Along, Vlo)), vcleq_f32(Along, Vhi));
        static constexpr uint32_t kBit[4] = {1, 2, 4, 8};
        const uint32_t Bits = vaddvq_u32(vandq_u32(Keep, vld1q_u32(kBit)));
        if (Bits == 0) continue;
        const uint8x16_t Order = vld1q_u8(kPack.Order[Bits]);
        const auto Pack = [Order](int32x4_t v) { return vreinterpretq_s32_u8(vqtbl1q_u8(vreinterpretq_u8_s32(v), Order)); };
        vst1q_f32(pNearx + Count, vreinterpretq_f32_s32(Pack(vreinterpretq_s32_f32(dx))));
        vst1q_f32(pNeary + Count, vreinterpretq_f32_s32(Pack(vreinterpretq_s32_f32(dy))));
        vst1q_s32(px + Count, Pack(vld1q_s32(p.x + i)));
        vst1q_s32(py + Count, Pack(vld1q_s32(p.y + i)));
        vst1q_s32(pw + Count, Pack(vld1q_s32(p.w + i)));
        Count += kPack.Count[Bits];
      }
    }
#endif
    for (; i < n; ++i) {
      const float dx = static_cast<float>(p.x[i] - e.p0x), dy = static_cast<float>(p.y[i] - e.p0y);
      const float Along = dx * ux + dy * uy, Across = dx * uy - dy * ux;
      Take(i, static_cast<int>(std::fabs(Across) <= Window) & static_cast<int>(Along >= lo) & static_cast<int>(Along <= hi));
    }
  }

  // The line of greatest support within 10 degrees of the edge, in steps of one degree; ties go to the smaller angle.
  const size_t Bins = static_cast<size_t>(e.Window) + 2;
  const unsigned Ubins = static_cast<unsigned>(Bins);
  const size_t Stride = Bins + 1;
  h.Hist.resize(4 * Stride);
  int32_t *VKA_RESTRICT pIdx = h.Idx.data();
  int32_t *VKA_RESTRICT h0 = h.Hist.data();
  int BestSupport = -1, BestDeg = 0;
  double BestOffset = 0;
  const float Shift = static_cast<float>(e.Window * 0.5);
  constexpr double kDegree = 0.017453292519943295;
  struct Turns {
    double Cosine[21], Sine[21];

    // Fills the cosines and sines of -10 to 10 degrees.
    Turns() {
      for (int k = 0; k <= 20; ++k) Cosine[k] = std::cos((k - 10) * kDegree), Sine[k] = std::sin((k - 10) * kDegree);
    }
  };
  static const Turns s_Turns;
  // Leaves the points per 2-unit bin of distance from the edge, turned by deg, in h0[0..Bins).
  const auto Vote = [&](int Deg) {
    const double ca = s_Turns.Cosine[Deg + 10], sa = s_Turns.Sine[Deg + 10];
    const float Fnx = static_cast<float>((e.uy * ca + e.ux * sa) * 0.5), Fny = static_cast<float>(-(e.ux * ca - e.uy * sa) * 0.5);
    // Four histograms, so that neighbouring increments of one bin do not wait for each other.
    std::fill(h.Hist.begin(), h.Hist.end(), 0);
    int32_t *h1 = h0 + Stride, *h2 = h1 + Stride, *h3 = h2 + Stride;
    size_t j = 0;
#if VKA_HAVE_NEON
    if (Simd && Bins < 256) {
      // Eight bins at a time in one register, a byte each; as unsigned numbers the negative ones are out of range too.
      const uint32x4_t Most = vdupq_n_u32(Ubins);
      const float32x4_t Vshift = vdupq_n_f32(Shift);
      const auto Bin = [&](size_t at) {
        const float32x4_t d = vaddq_f32(vaddq_f32(vmulq_n_f32(vld1q_f32(pNearx + at), Fnx), vmulq_n_f32(vld1q_f32(pNeary + at), Fny)), Vshift);
        return vmovn_u32(vminq_u32(vreinterpretq_u32_s32(vcvtq_s32_f32(d)), Most));
      };
      for (; j + 8 <= Count; j += 8) {
        const uint64_t v = vget_lane_u64(vreinterpret_u64_u8(vmovn_u16(vcombine_u16(Bin(j), Bin(j + 4)))), 0);
        ++h0[v & 255];
        ++h1[(v >> 8) & 255];
        ++h2[(v >> 16) & 255];
        ++h3[(v >> 24) & 255];
        ++h0[(v >> 32) & 255];
        ++h1[(v >> 40) & 255];
        ++h2[(v >> 48) & 255];
        ++h3[v >> 56];
      }
    }
#endif
    for (int k = static_cast<int>(j); k < static_cast<int>(Count); ++k) {
      const int b = static_cast<int>(pNearx[k] * Fnx + pNeary[k] * Fny + Shift);
      const int InRange = static_cast<int>(static_cast<unsigned>(b) < Ubins);
      pIdx[k] = (b & -InRange) | (static_cast<int>(Bins) & ~-InRange);
    }
    for (; j + 4 <= Count; j += 4) {
      ++h0[pIdx[j]];
      ++h1[pIdx[j + 1]];
      ++h2[pIdx[j + 2]];
      ++h3[pIdx[j + 3]];
    }
    for (; j < Count; ++j) ++h0[pIdx[j]];
    for (size_t b = 0; b <= Bins; ++b) h0[b] += h1[b] + h2[b] + h3[b];
    for (size_t b = 0; b + 1 < Bins; ++b) {
      const int Support = h0[b] + h0[b + 1];
      if (Support < BestSupport) continue;
      const bool Earlier = std::abs(Deg) != std::abs(BestDeg) ? std::abs(Deg) < std::abs(BestDeg) : Deg > BestDeg;
      if (Support == BestSupport && !Earlier) continue;
      BestSupport = Support;
      BestDeg = Deg;
      BestOffset = static_cast<double>(b) * 2.0 - e.Window + 2.0;
    }
  };
  // A turn by one degree moves a point by at most `Reach` bins, so two bins then hold no more than the points now in
  // 2 + 2 * reach bins, or fewer with those that left the histogram.
  const size_t Reach = static_cast<size_t>(std::ceil((e.Len + Band + 0.2 * e.Window) * kDegree * 0.5)) + 1;
  const auto NeighbourLimit = [&] {
    const size_t Span = std::min(2 + 2 * Reach, Bins);
    int Sum = 0, Most = 0;
    for (size_t b = 0; b < Bins; ++b) {
      Sum += h0[b] - (b >= Span ? h0[b - Span] : 0);
      Most = std::max(Most, Sum);
    }
    return Most + h0[Bins];
  };
  for (const int Deg : {0, 1, -1}) Vote(Deg);
  // The other angles in groups of three: the middle one tells whether the two beside it can win.
  for (const int Middle : {3, -3, 6, -6, 9, -9}) {
    Vote(Middle);
    if (NeighbourLimit() < BestSupport) continue;
    Vote(Middle - 1);
    Vote(Middle + 1);
  }
  const double BestCos = s_Turns.Cosine[BestDeg + 10], BestSin = s_Turns.Sine[BestDeg + 10];

  // The points within the band of the winning line, as a weight array for the masked moments.
  const float Nxf = static_cast<float>(e.uy * BestCos + e.ux * BestSin);
  const float Nyf = static_cast<float>(-(e.ux * BestCos - e.uy * BestSin));
  const float Offf = static_cast<float>(BestOffset);
  int32_t *VKA_RESTRICT wm = h.wm.data();
  int32_t Inside = 0;
  for (int i = 0; i < static_cast<int>(Count); ++i) {
    const int32_t Keep = static_cast<int32_t>(std::fabs(pNearx[i] * Nxf + pNeary[i] * Nyf - Offf) <= Fband);
    wm[i] = pw[i] & -Keep;
    Inside += Keep;
  }
  if (Inside < 6) return false;
  const Points Masked{px, py, wm};
  *pOut = Simd ? SegmentMomentsAbout(Masked, 0, Count, 0, 0, e.p0x, e.p0y, BlobX0, BlobY0)
              : SegmentMomentsAboutScalar(Masked, 0, Count, 0, 0, e.p0x, e.p0y, BlobX0, BlobY0);
  pOut->N = static_cast<float>(Inside);
  return true;
}

bool HasOutliers(const Points &p, size_t n, const double Corners[4][2], double Tolerance, double Fraction, bool Simd) {
  float cx[4], cy[4], dx[4], dy[4], il[4];
  for (int i = 0; i < 4; ++i) {
    const double Ddx = Corners[(i + 1) & 3][0] - Corners[i][0], Ddy = Corners[(i + 1) & 3][1] - Corners[i][1];
    const double l2 = Ddx * Ddx + Ddy * Ddy;
    cx[i] = static_cast<float>(Corners[i][0]);
    cy[i] = static_cast<float>(Corners[i][1]);
    dx[i] = static_cast<float>(Ddx);
    dy[i] = static_cast<float>(Ddy);
    il[i] = l2 > 0 ? static_cast<float>(1.0 / l2) : 0.0f;
  }
  const float Limit = static_cast<float>(Tolerance * Tolerance);
  const size_t Allowed = static_cast<size_t>(Fraction * static_cast<double>(n));
  size_t Outliers = 0;
  constexpr size_t kBlock = 64;
  [[maybe_unused]] int NearSide = 0;
  for (size_t Base = 0; Base < n; Base += kBlock) {
    const size_t Stop = std::min(Base + kBlock, n);
    size_t i = Base;
    int Block = 0;
#if VKA_HAVE_SSE2
    if (Simd) {
      const __m128 Vlimit = _mm_set1_ps(Limit), Zero = _mm_setzero_ps(), One = _mm_set1_ps(1.0f);
      __m128 Vcx[4], Vcy[4], Vdx[4], Vdy[4], Vil[4];
      for (int s = 0; s < 4; ++s) {
        Vcx[s] = _mm_set1_ps(cx[s]);
        Vcy[s] = _mm_set1_ps(cy[s]);
        Vdx[s] = _mm_set1_ps(dx[s]);
        Vdy[s] = _mm_set1_ps(dy[s]);
        Vil[s] = _mm_set1_ps(il[s]);
      }
      for (; i + 4 <= Stop; i += 4) {
        const __m128 x = LoadW(p.x + i), y = LoadW(p.y + i);
        __m128 Hit = Zero;
        // Neighbouring points mostly lie at the side of the ones before.
        for (int k = 0; k < 4; ++k) {
          const int s = (NearSide + k) & 3;
          const __m128 ex = _mm_sub_ps(x, Vcx[s]), ey = _mm_sub_ps(y, Vcy[s]);
          const __m128 Raw = _mm_mul_ps(_mm_add_ps(_mm_mul_ps(ex, Vdx[s]), _mm_mul_ps(ey, Vdy[s])), Vil[s]);
          const __m128 t = _mm_min_ps(_mm_max_ps(Raw, Zero), One);
          const __m128 rx = _mm_sub_ps(ex, _mm_mul_ps(t, Vdx[s])), ry = _mm_sub_ps(ey, _mm_mul_ps(t, Vdy[s]));
          Hit = _mm_or_ps(Hit, _mm_cmple_ps(_mm_add_ps(_mm_mul_ps(rx, rx), _mm_mul_ps(ry, ry)), Vlimit));
          if (_mm_movemask_ps(Hit) == 15) {
            NearSide = s;
            break;
          }
        }
        Block += 4 - Popcount4(_mm_movemask_ps(Hit));
      }
    }
#elif VKA_HAVE_NEON
    if (Simd) {
      const float32x4_t Vlimit = vdupq_n_f32(Limit), One = vdupq_n_f32(1.0f), Zero = vdupq_n_f32(0.0f);
      uint32x4_t Hits = vdupq_n_u32(0);
      const size_t First = i;
      for (; i + 4 <= Stop; i += 4) {
        const float32x4_t x = vcvtq_f32_s32(vld1q_s32(p.x + i)), y = vcvtq_f32_s32(vld1q_s32(p.y + i));
        uint32x4_t Hit = vdupq_n_u32(0);
        // Neighbouring points mostly lie at the side of the ones before.
        for (int k = 0; k < 4; ++k) {
          const int s = (NearSide + k) & 3;
          const float32x4_t ex = vsubq_f32(x, vdupq_n_f32(cx[s])), ey = vsubq_f32(y, vdupq_n_f32(cy[s]));
          const float32x4_t Raw = vmulq_n_f32(vaddq_f32(vmulq_n_f32(ex, dx[s]), vmulq_n_f32(ey, dy[s])), il[s]);
          const float32x4_t t = vminq_f32(vmaxq_f32(Raw, Zero), One);
          const float32x4_t rx = vsubq_f32(ex, vmulq_n_f32(t, dx[s])), ry = vsubq_f32(ey, vmulq_n_f32(t, dy[s]));
          Hit = vorrq_u32(Hit, vcleq_f32(vaddq_f32(vmulq_f32(rx, rx), vmulq_f32(ry, ry)), Vlimit));
          if (vminvq_u32(Hit) != 0) {
            NearSide = s;
            break;
          }
        }
        Hits = vsubq_u32(Hits, Hit);
      }
      Block += static_cast<int>(i - First) - static_cast<int>(vaddvq_u32(Hits));
    }
#endif
    {
      const float cx0 = cx[0], cx1 = cx[1], cx2 = cx[2], cx3 = cx[3], cy0 = cy[0], cy1 = cy[1], cy2 = cy[2], cy3 = cy[3];
      const float dx0 = dx[0], dx1 = dx[1], dx2 = dx[2], dx3 = dx[3], dy0 = dy[0], dy1 = dy[1], dy2 = dy[2], dy3 = dy[3];
      const float il0 = il[0], il1 = il[1], il2 = il[2], il3 = il[3];
      const int32_t *VKA_RESTRICT px = p.x, *VKA_RESTRICT py = p.y;
      auto SideHit = [Limit](float x, float y, float Cxs, float Cys, float Dxs, float Dys, float Ils) {
        const float ex = x - Cxs, ey = y - Cys;
        float t = (ex * Dxs + ey * Dys) * Ils;
        t = std::min(std::max(t, 0.0f), 1.0f);
        const float rx = ex - t * Dxs, ry = ey - t * Dys;
        return static_cast<int>(rx * rx + ry * ry <= Limit);
      };
      int Tail = 0;
      for (int k = static_cast<int>(i); k < static_cast<int>(Stop); ++k) {
        const float x = static_cast<float>(px[k]), y = static_cast<float>(py[k]);
        const int Hit = SideHit(x, y, cx0, cy0, dx0, dy0, il0) | SideHit(x, y, cx1, cy1, dx1, dy1, il1) |
                        SideHit(x, y, cx2, cy2, dx2, dy2, il2) | SideHit(x, y, cx3, cy3, dx3, dy3, il3);
        Tail += 1 - Hit;
      }
      Block += Tail;
    }
    Outliers += static_cast<size_t>(Block);
    if (Outliers > Allowed) return true;
  }
  return false;
}

void ColumnCandidates(const Points &p, size_t n, int32_t lo_x, int32_t hi_x, HullGeom &g,
                      std::vector<std::pair<int32_t, int32_t>> &Out) {
  const size_t Width = static_cast<size_t>(hi_x - lo_x) + 1;
  g.Colmin.assign(Width, INT32_MAX);
  g.Colmax.assign(Width, -1);
  int32_t *VKA_RESTRICT pCmin = g.Colmin.data(), *VKA_RESTRICT pCmax = g.Colmax.data();
  for (size_t i = 0; i < n; ++i) {
    const size_t c = static_cast<size_t>(p.x[i] - lo_x);
    const int32_t y = p.y[i];
    pCmin[c] = std::min(pCmin[c], y);
    pCmax[c] = std::max(pCmax[c], y);
  }
  Out.clear();
  for (size_t c = 0; c < Width; ++c) {
    if (pCmin[c] == INT32_MAX) continue;
    const int32_t x = lo_x + static_cast<int32_t>(c);
    Out.emplace_back(x, pCmin[c]);
    if (pCmax[c] != pCmin[c]) Out.emplace_back(x, pCmax[c]);
  }
}

size_t FarVertex(const int32_t *hx, const int32_t *hy, size_t m) {
  int32_t Top = -1;
  for (size_t i = 1; i < m; ++i) {
    const int32_t dx = hx[i] - hx[0], dy = hy[i] - hy[0];
    Top = std::max(Top, dx * dx + dy * dy);
  }
  size_t i = 1;
  while (i + 1 < m && (hx[i] - hx[0]) * (hx[i] - hx[0]) + (hy[i] - hy[0]) * (hy[i] - hy[0]) != Top) ++i;
  return i;
}

void SimplifyHull(const int32_t *hx, const int32_t *hy, size_t i, size_t j, double Eps, char *pKeep) {
  if (j <= i + 1) return;
  const int32_t ax = hx[i], ay = hy[i], dx = hx[j] - ax, dy = hy[j] - ay;
  size_t BestK = i;
  double Best;
  if (dx == 0 && dy == 0) {
    // Coincident ends: the distance to the point itself.
    Best = -1;
    for (size_t k = i + 1; k < j; ++k) {
      const double d = std::hypot(static_cast<double>(hx[k] - ax), static_cast<double>(hy[k] - ay));
      if (d > Best) {
        Best = d;
        BestK = k;
      }
    }
  } else {
    int32_t Top = -1;
    for (size_t k = i + 1; k < j; ++k) {
      const int32_t c = dx * (hy[k] - ay) - dy * (hx[k] - ax);
      const int32_t a = c < 0 ? -c : c;
      if (a > Top) {
        Top = a;
        BestK = k;
      }
    }
    const double Ddx = dx, Ddy = dy;
    Best = static_cast<double>(Top) / std::sqrt(Ddx * Ddx + Ddy * Ddy);
  }
  if (Best <= Eps) return;
  pKeep[BestK] = 1;
  SimplifyHull(hx, hy, i, BestK, Eps, pKeep);
  SimplifyHull(hx, hy, BestK, j, Eps, pKeep);
}

double ChooseEdges(const std::pair<double, double> *v, size_t k, const double *pLen, const double *ux,
                   const double *uy, size_t Best[4]) {
  constexpr double kMaxCos = 0.8, kReach = 0.4;
  signed char Memo[16][16];
  std::memset(Memo, -1, sizeof Memo);
  auto CornerOk = [&](size_t a, size_t b) {
    signed char &m = Memo[a][b];
    if (m >= 0) return m != 0;
    bool ok = false;
    if (!(std::fabs(ux[a] * ux[b] + uy[a] * uy[b]) > kMaxCos)) {
      const auto &pa = v[a], &pb = v[b];
      double cx, cy;
      if (geom::IntersectDirected(pa.first, pa.second, ux[a], uy[a], pb.first, pb.second, ux[b], uy[b], &cx, &cy)) {
        const auto &ea = v[(a + 1) % k];
        ok = std::hypot(cx - ea.first, cy - ea.second) <= kReach * pLen[a] &&
             std::hypot(cx - pb.first, cy - pb.second) <= kReach * pLen[b];
      }
    }
    m = ok ? 1 : 0;
    return ok;
  };
  double BestLen = 0;
  for (size_t a = 0; a < k; ++a)
    for (size_t b = a + 1; b < k; ++b) {
      if (!CornerOk(a, b)) continue;
      for (size_t c = b + 1; c < k; ++c) {
        if (!CornerOk(b, c)) continue;
        for (size_t d = c + 1; d < k; ++d) {
          if (!CornerOk(c, d) || !CornerOk(d, a)) continue;
          const double Total = pLen[a] + pLen[b] + pLen[c] + pLen[d];
          if (Total > BestLen) {
            BestLen = Total;
            Best[0] = a, Best[1] = b, Best[2] = c, Best[3] = d;
          }
        }
      }
    }
  return BestLen;
}

}  // namespace vkat::quadf32
