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

namespace apriltag_vulkan::quadf32 {
namespace {

constexpr int kLanes = 8;
constexpr size_t kNMaxima = 10;

// Gaussian filter taps applied to the windowed error.
constexpr std::array<float, 7> kTaps = {
    0.01110899634659290314f, 0.13533528149127960205f, 0.60653066635131835938f, 1.0f,
    0.60653066635131835938f, 0.13533528149127960205f, 0.01110899634659290314f,
};

// The eight lanes summed in a fixed order.
inline float Sum8(const float *a) { return ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7])); }

#if VKA_HAVE_SSE2
inline __m128 LoadF(const int32_t *p, __m128i origin) { return _mm_cvtepi32_ps(_mm_sub_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p)), origin)); }
inline __m128 LoadW(const int32_t *p) { return _mm_cvtepi32_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p))); }
#endif

#if VKA_HAVE_SSE2
// Lanes below rem keep their weight, the others get zero.
inline __m128i LaneMask(int base, int rem) {
  return _mm_cmplt_epi32(_mm_setr_epi32(base, base + 1, base + 2, base + 3), _mm_set1_epi32(rem));
}
#endif

#if VKA_HAVE_SSE2
inline int Popcount4(int m) { return (m & 1) + ((m >> 1) & 1) + ((m >> 2) & 1) + ((m >> 3) & 1); }
#endif

#if VKA_HAVE_NEON
inline float32x4_t LoadF(const int32_t *p, int32x4_t origin) { return vcvtq_f32_s32(vsubq_s32(vld1q_s32(p), origin)); }
// The weights at p; lanes base.. below rem keep theirs, the others get zero.
inline float32x4_t LoadW(const int32_t *p, int base, int rem) {
  static constexpr int32_t kLane[4] = {0, 1, 2, 3};
  const uint32x4_t keep = vcltq_s32(vld1q_s32(kLane), vdupq_n_s32(rem - base));
  return vcvtq_f32_s32(vandq_s32(vld1q_s32(p), vreinterpretq_s32_u32(keep)));
}
#endif

// First pass over the segments [s[0], s[1]) and [s[2], s[3]): weight and first moments about (ox, oy).
// With kSimd the blocks of eight and the tail run in SSE2 or NEON (the arrays need 7 readable elements past the
// end), adding in the same lanes and order as the scalar loop.
template <bool kSimd>
void Pass1(const Points &p, const size_t s[4], int32_t ox, int32_t oy, float &W, float &sx, float &sy) {
  float aw[kLanes] = {}, ax[kLanes] = {}, ay[kLanes] = {};
  for (int g = 0; g < 2; ++g) {
    size_t k = s[2 * g];
    const size_t to = s[2 * g + 1];
#if VKA_HAVE_SSE2
    if constexpr (kSimd) {
      const __m128i vox = _mm_set1_epi32(ox), voy = _mm_set1_epi32(oy);
      __m128 w0 = _mm_loadu_ps(aw), w1 = _mm_loadu_ps(aw + 4), x0 = _mm_loadu_ps(ax), x1 = _mm_loadu_ps(ax + 4),
             y0 = _mm_loadu_ps(ay), y1 = _mm_loadu_ps(ay + 4);
      for (; k < to; k += kLanes) {
        const int rem = to - k < kLanes ? static_cast<int>(to - k) : kLanes;
        const __m128 fw0 = _mm_cvtepi32_ps(_mm_and_si128(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p.w + k)), LaneMask(0, rem)));
        const __m128 fw1 = _mm_cvtepi32_ps(_mm_and_si128(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p.w + k + 4)), LaneMask(4, rem)));
        w0 = _mm_add_ps(w0, fw0);
        w1 = _mm_add_ps(w1, fw1);
        x0 = _mm_add_ps(x0, _mm_mul_ps(fw0, LoadF(p.x + k, vox)));
        x1 = _mm_add_ps(x1, _mm_mul_ps(fw1, LoadF(p.x + k + 4, vox)));
        y0 = _mm_add_ps(y0, _mm_mul_ps(fw0, LoadF(p.y + k, voy)));
        y1 = _mm_add_ps(y1, _mm_mul_ps(fw1, LoadF(p.y + k + 4, voy)));
      }
      _mm_storeu_ps(aw, w0), _mm_storeu_ps(aw + 4, w1), _mm_storeu_ps(ax, x0), _mm_storeu_ps(ax + 4, x1);
      _mm_storeu_ps(ay, y0), _mm_storeu_ps(ay + 4, y1);
    }
#elif VKA_HAVE_NEON
    if constexpr (kSimd) {
      const int32x4_t vox = vdupq_n_s32(ox), voy = vdupq_n_s32(oy);
      float32x4_t w[2], x[2], y[2];
      for (int h = 0; h < 2; ++h) w[h] = vld1q_f32(aw + 4 * h), x[h] = vld1q_f32(ax + 4 * h), y[h] = vld1q_f32(ay + 4 * h);
      for (; k < to; k += kLanes) {
        const int rem = to - k < kLanes ? static_cast<int>(to - k) : kLanes;
        for (int h = 0; h < 2; ++h) {
          const float32x4_t fw = LoadW(p.w + k + 4 * h, 4 * h, rem);
          w[h] = vaddq_f32(w[h], fw);
          x[h] = vaddq_f32(x[h], vmulq_f32(fw, LoadF(p.x + k + 4 * h, vox)));
          y[h] = vaddq_f32(y[h], vmulq_f32(fw, LoadF(p.y + k + 4 * h, voy)));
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

// Second pass: second moments and residual first moments about the offset mean (mux, muy).
template <bool kSimd>
void Pass2(const Points &p, const size_t s[4], int32_t ox, int32_t oy, float mux, float muy, float out[5]) {
  float axx[kLanes] = {}, axy[kLanes] = {}, ayy[kLanes] = {}, arx[kLanes] = {}, ary[kLanes] = {};
  for (int g = 0; g < 2; ++g) {
    size_t k = s[2 * g];
    const size_t to = s[2 * g + 1];
#if VKA_HAVE_SSE2
    if constexpr (kSimd) {
      const __m128i vox = _mm_set1_epi32(ox), voy = _mm_set1_epi32(oy);
      const __m128 vmx = _mm_set1_ps(mux), vmy = _mm_set1_ps(muy);
      __m128 xx0 = _mm_loadu_ps(axx), xx1 = _mm_loadu_ps(axx + 4), xy0 = _mm_loadu_ps(axy), xy1 = _mm_loadu_ps(axy + 4),
             yy0 = _mm_loadu_ps(ayy), yy1 = _mm_loadu_ps(ayy + 4), rx0 = _mm_loadu_ps(arx), rx1 = _mm_loadu_ps(arx + 4),
             ry0 = _mm_loadu_ps(ary), ry1 = _mm_loadu_ps(ary + 4);
      for (; k < to; k += kLanes) {
        const int rem = to - k < kLanes ? static_cast<int>(to - k) : kLanes;
        const __m128 w0 = _mm_cvtepi32_ps(_mm_and_si128(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p.w + k)), LaneMask(0, rem)));
        const __m128 w1 = _mm_cvtepi32_ps(_mm_and_si128(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p.w + k + 4)), LaneMask(4, rem)));
        const __m128 dx0 = _mm_sub_ps(LoadF(p.x + k, vox), vmx), dx1 = _mm_sub_ps(LoadF(p.x + k + 4, vox), vmx);
        const __m128 dy0 = _mm_sub_ps(LoadF(p.y + k, voy), vmy), dy1 = _mm_sub_ps(LoadF(p.y + k + 4, voy), vmy);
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
      _mm_storeu_ps(axx, xx0), _mm_storeu_ps(axx + 4, xx1), _mm_storeu_ps(axy, xy0), _mm_storeu_ps(axy + 4, xy1);
      _mm_storeu_ps(ayy, yy0), _mm_storeu_ps(ayy + 4, yy1), _mm_storeu_ps(arx, rx0), _mm_storeu_ps(arx + 4, rx1);
      _mm_storeu_ps(ary, ry0), _mm_storeu_ps(ary + 4, ry1);
    }
#elif VKA_HAVE_NEON
    if constexpr (kSimd) {
      const int32x4_t vox = vdupq_n_s32(ox), voy = vdupq_n_s32(oy);
      const float32x4_t vmx = vdupq_n_f32(mux), vmy = vdupq_n_f32(muy);
      float *const sums[5] = {axx, axy, ayy, arx, ary};
      float32x4_t acc[5][2];
      for (int i = 0; i < 5; ++i) acc[i][0] = vld1q_f32(sums[i]), acc[i][1] = vld1q_f32(sums[i] + 4);
      for (; k < to; k += kLanes) {
        const int rem = to - k < kLanes ? static_cast<int>(to - k) : kLanes;
        for (int h = 0; h < 2; ++h) {
          const float32x4_t w = LoadW(p.w + k + 4 * h, 4 * h, rem);
          const float32x4_t dx = vsubq_f32(LoadF(p.x + k + 4 * h, vox), vmx), dy = vsubq_f32(LoadF(p.y + k + 4 * h, voy), vmy);
          const float32x4_t wx = vmulq_f32(w, dx), wy = vmulq_f32(w, dy);
          acc[0][h] = vaddq_f32(acc[0][h], vmulq_f32(wx, dx));
          acc[1][h] = vaddq_f32(acc[1][h], vmulq_f32(wx, dy));
          acc[2][h] = vaddq_f32(acc[2][h], vmulq_f32(wy, dy));
          acc[3][h] = vaddq_f32(acc[3][h], wx);
          acc[4][h] = vaddq_f32(acc[4][h], wy);
        }
      }
      for (int i = 0; i < 5; ++i) vst1q_f32(sums[i], acc[i][0]), vst1q_f32(sums[i] + 4, acc[i][1]);
    }
#endif
    if constexpr (!kSimd || !(VKA_HAVE_SSE2 || VKA_HAVE_NEON)) {
      for (; k + kLanes <= to; k += kLanes) {
        for (int l = 0; l < kLanes; ++l) {
          const float w = static_cast<float>(p.w[k + l]);
          const float dx = static_cast<float>(p.x[k + l] - ox) - mux;
          const float dy = static_cast<float>(p.y[k + l] - oy) - muy;
          const float wx = w * dx, wy = w * dy;
          axx[l] += wx * dx;
          axy[l] += wx * dy;
          ayy[l] += wy * dy;
          arx[l] += wx;
          ary[l] += wy;
        }
      }
      for (int l = 0; k < to; ++k, ++l) {
        const float w = static_cast<float>(p.w[k]);
        const float dx = static_cast<float>(p.x[k] - ox) - mux;
        const float dy = static_cast<float>(p.y[k] - oy) - muy;
        const float wx = w * dx, wy = w * dy;
        axx[l] += wx * dx;
        axy[l] += wx * dy;
        ayy[l] += wy * dy;
        arx[l] += wx;
        ary[l] += wy;
      }
    }
  }
  out[0] = Sum8(axx);
  out[1] = Sum8(axy);
  out[2] = Sum8(ayy);
  out[3] = Sum8(arx);
  out[4] = Sum8(ary);
}

// The line fit of one set, branch free so the batch loop below vectorises.
inline void LineKernel(float W, float N, float sxx, float sxy, float syy, float &err, float &mse, float &nx,
                       float &ny) {
  const float inv = 1.0f / W;
  const float vxx = sxx * inv, vxy = sxy * inv, vyy = syy * inv;
  const float diff = vxx - vyy, sum = vxx + vyy;
  const float hyp = std::sqrt(diff * diff + 4.0f * vxy * vxy);
  const float eig = (sum - hyp) * 0.125f;
  const float nx1 = diff - hyp, ny1 = 2.0f * vxy;
  const float nx2 = 2.0f * vxy, ny2 = (0.0f - diff) - hyp;
  const float m1 = nx1 * nx1 + ny1 * ny1, m2 = nx2 * nx2 + ny2 * ny2;
  const bool first = m1 > m2;
  const float ax = first ? nx1 : nx2, ay = first ? ny1 : ny2;
  const float length = std::sqrt(ax * ax + ay * ay);
  nx = ax / length;
  ny = ay / length;
  err = N * eig;
  mse = W > 0.0f ? eig : std::numeric_limits<float>::infinity();
}

}  // namespace

template <bool kSimd>
Centred SegmentMomentsAboutImpl(const Points &p, size_t a0, size_t a1, size_t b0, size_t b1, int32_t ox, int32_t oy,
                                int32_t blob_x0, int32_t blob_y0) {
  Centred c;
  c.N = static_cast<float>((a1 - a0) + (b1 - b0));
  if (c.N == 0) return c;
  const size_t s[4] = {a0, a1, b0, b1};
  float W, sx, sy;
  Pass1<kSimd>(p, s, ox, oy, W, sx, sy);
  c.W = W;
  if (!(W > 0.0f)) return c;
  const float inv = 1.0f / W;
  const float mux = sx * inv, muy = sy * inv;
  float m[5];
  Pass2<kSimd>(p, s, ox, oy, mux, muy, m);
  const float rx = m[3] * inv, ry = m[4] * inv;
  c.sxx = m[0] - m[3] * rx;
  c.sxy = m[1] - m[3] * ry;
  c.syy = m[2] - m[4] * ry;
  c.mx = static_cast<float>(ox - blob_x0) + (mux + rx);
  c.my = static_cast<float>(oy - blob_y0) + (muy + ry);
  return c;
}

template <bool kSimd>
Centred SegmentMomentsImpl(const Points &p, size_t a0, size_t a1, size_t b0, size_t b1, int32_t blob_x0,
                          int32_t blob_y0) {
  const size_t first = a0 < a1 ? a0 : b0;
  return SegmentMomentsAboutImpl<kSimd>(p, a0, a1, b0, b1, p.x[first], p.y[first], blob_x0, blob_y0);
}

Centred SegmentMomentsAbout(const Points &p, size_t a0, size_t a1, size_t b0, size_t b1, int32_t ox, int32_t oy,
                            int32_t blob_x0, int32_t blob_y0) {
  return SegmentMomentsAboutImpl<true>(p, a0, a1, b0, b1, ox, oy, blob_x0, blob_y0);
}

Centred SegmentMomentsAboutScalar(const Points &p, size_t a0, size_t a1, size_t b0, size_t b1, int32_t ox, int32_t oy,
                                  int32_t blob_x0, int32_t blob_y0) {
  return SegmentMomentsAboutImpl<false>(p, a0, a1, b0, b1, ox, oy, blob_x0, blob_y0);
}

Centred SegmentMoments(const Points &p, size_t a0, size_t a1, size_t b0, size_t b1, int32_t blob_x0,
                       int32_t blob_y0) {
  return SegmentMomentsImpl<true>(p, a0, a1, b0, b1, blob_x0, blob_y0);
}

void Unpack(const RawLineFitPoint *pts, size_t n, int32_t *x, int32_t *y, int32_t *w) {
  size_t k = 0;
#if VKA_HAVE_SSE2
  const __m128i m14 = _mm_set1_epi32(0x3FFF), m10 = _mm_set1_epi32(0x3FF);
  for (; k + 4 <= n; k += 4) {
    const __m128 a = _mm_castsi128_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(pts + k)));
    const __m128 b = _mm_castsi128_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(pts + k + 2)));
    const __m128i xy = _mm_castps_si128(_mm_shuffle_ps(a, b, _MM_SHUFFLE(2, 0, 2, 0)));
    const __m128i wb = _mm_castps_si128(_mm_shuffle_ps(a, b, _MM_SHUFFLE(3, 1, 3, 1)));
    _mm_storeu_si128(reinterpret_cast<__m128i *>(x + k), _mm_and_si128(xy, m14));
    _mm_storeu_si128(reinterpret_cast<__m128i *>(y + k), _mm_and_si128(_mm_srli_epi32(xy, 14), m14));
    _mm_storeu_si128(reinterpret_cast<__m128i *>(w + k), _mm_and_si128(wb, m10));
  }
#elif VKA_HAVE_NEON
  const uint32x4_t m14 = vdupq_n_u32(0x3FFF), m10 = vdupq_n_u32(0x3FF);
  for (; k + 4 <= n; k += 4) {
    const uint32x4x2_t v = vld2q_u32(reinterpret_cast<const uint32_t *>(pts + k));
    vst1q_s32(x + k, vreinterpretq_s32_u32(vandq_u32(v.val[0], m14)));
    vst1q_s32(y + k, vreinterpretq_s32_u32(vandq_u32(vshrq_n_u32(v.val[0], 14), m14)));
    vst1q_s32(w + k, vreinterpretq_s32_u32(vandq_u32(v.val[1], m10)));
  }
#endif
  for (; k < n; ++k) {
    x[k] = pts[k].x2();
    y[k] = pts[k].y2();
    w[k] = pts[k].W();
  }
}

Centred SegmentMomentsScalar(const Points &p, size_t a0, size_t a1, size_t b0, size_t b1, int32_t blob_x0,
                             int32_t blob_y0) {
  return SegmentMomentsImpl<false>(p, a0, a1, b0, b1, blob_x0, blob_y0);
}

Centred RangeMoments(const Points &p, size_t n, size_t i0, size_t i1, int32_t blob_x0, int32_t blob_y0) {
  if (i0 < i1) return SegmentMoments(p, i0, i1 + 1, 0, 0, blob_x0, blob_y0);
  return SegmentMoments(p, i0, n, 0, i1 + 1, blob_x0, blob_y0);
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
  const float inv = 1.0f / c.W;
  const float dx = b.mx - a.mx, dy = b.my - a.my;
  const float f = a.W * b.W * inv;
  c.mx = a.mx + dx * (b.W * inv);
  c.my = a.my + dy * (b.W * inv);
  c.sxx = a.sxx + b.sxx + dx * dx * f;
  c.sxy = a.sxy + b.sxy + dx * dy * f;
  c.syy = a.syy + b.syy + dy * dy * f;
  return c;
}

LineFit FitLine(const Centred &c) {
  LineFit f;
  LineKernel(c.W, c.N, c.sxx, c.sxy, c.syy, f.err, f.mse, f.nx, f.ny);
  return f;
}

void FitLines(const float *VKA_RESTRICT W, const float *VKA_RESTRICT N, const float *VKA_RESTRICT sxx,
              const float *VKA_RESTRICT sxy, const float *VKA_RESTRICT syy, size_t count, float *VKA_RESTRICT err,
              float *VKA_RESTRICT mse, float *VKA_RESTRICT nx, float *VKA_RESTRICT ny) {
  size_t i = 0;
#if VKA_HAVE_SSE2
  // The same operations in the same order as LineKernel, four sets at a time.
  const __m128 one = _mm_set1_ps(1.0f), four = _mm_set1_ps(4.0f), two = _mm_set1_ps(2.0f), eighth = _mm_set1_ps(0.125f);
  const __m128 zero = _mm_setzero_ps(), inf = _mm_set1_ps(std::numeric_limits<float>::infinity());
  for (; i + 4 <= count; i += 4) {
    const __m128 w = _mm_loadu_ps(W + i), n = _mm_loadu_ps(N + i);
    const __m128 inv = _mm_div_ps(one, w);
    const __m128 vxx = _mm_mul_ps(_mm_loadu_ps(sxx + i), inv), vxy = _mm_mul_ps(_mm_loadu_ps(sxy + i), inv);
    const __m128 vyy = _mm_mul_ps(_mm_loadu_ps(syy + i), inv);
    const __m128 diff = _mm_sub_ps(vxx, vyy), sum = _mm_add_ps(vxx, vyy);
    const __m128 hyp = _mm_sqrt_ps(_mm_add_ps(_mm_mul_ps(diff, diff), _mm_mul_ps(_mm_mul_ps(four, vxy), vxy)));
    const __m128 eig = _mm_mul_ps(_mm_sub_ps(sum, hyp), eighth);
    const __m128 nx1 = _mm_sub_ps(diff, hyp), ny1 = _mm_mul_ps(two, vxy);
    const __m128 nx2 = _mm_mul_ps(two, vxy), ny2 = _mm_sub_ps(_mm_sub_ps(zero, diff), hyp);
    const __m128 m1 = _mm_add_ps(_mm_mul_ps(nx1, nx1), _mm_mul_ps(ny1, ny1));
    const __m128 m2 = _mm_add_ps(_mm_mul_ps(nx2, nx2), _mm_mul_ps(ny2, ny2));
    const __m128 first = _mm_cmpgt_ps(m1, m2);
    const __m128 ax = _mm_or_ps(_mm_and_ps(first, nx1), _mm_andnot_ps(first, nx2));
    const __m128 ay = _mm_or_ps(_mm_and_ps(first, ny1), _mm_andnot_ps(first, ny2));
    const __m128 length = _mm_sqrt_ps(_mm_add_ps(_mm_mul_ps(ax, ax), _mm_mul_ps(ay, ay)));
    _mm_storeu_ps(nx + i, _mm_div_ps(ax, length));
    _mm_storeu_ps(ny + i, _mm_div_ps(ay, length));
    _mm_storeu_ps(err + i, _mm_mul_ps(n, eig));
    const __m128 positive = _mm_cmpgt_ps(w, zero);
    _mm_storeu_ps(mse + i, _mm_or_ps(_mm_and_ps(positive, eig), _mm_andnot_ps(positive, inf)));
  }
#endif
  for (; i < count; ++i) LineKernel(W[i], N[i], sxx[i], sxy[i], syy[i], err[i], mse[i], nx[i], ny[i]);
}

void LineParams(const Centred &c, int32_t blob_x0, int32_t blob_y0, double out[4]) {
  const LineFit f = FitLine(c);
  out[0] = (static_cast<double>(blob_x0) + static_cast<double>(c.mx)) * 0.5;
  out[1] = (static_cast<double>(blob_y0) + static_cast<double>(c.my)) * 0.5;
  out[2] = f.nx;
  out[3] = f.ny;
}

namespace {

constexpr size_t kMaxWindow = 48;

// Exclusive prefix sums, within one chunk of the extended contour, of the per-point terms about the
// chunk's first point; tot holds the sums over the whole chunk.
struct Chunk {
  float P[6][kMaxWindow];
  float tot[6];
  int32_t ox, oy;
};

// Chunk c covers extended elements [c*L, (c+1)*L); element e is point (e - k) of the contour, wrapping.
void BuildChunk(const Points &p, size_t n, size_t k, size_t L, size_t c, Chunk &ch) {
  int32_t lx[kMaxWindow], ly[kMaxWindow], lw[kMaxWindow];
  const size_t src = (c * L + n - k) % n;
  const size_t head = std::min(L, n - src);
  for (size_t j = 0; j < head; ++j) {
    lx[j] = p.x[src + j];
    ly[j] = p.y[src + j];
    lw[j] = p.w[src + j];
  }
  for (size_t j = head; j < L; ++j) {
    lx[j] = p.x[j - head];
    ly[j] = p.y[j - head];
    lw[j] = p.w[j - head];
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
  ch.tot[0] = a0;
  ch.tot[1] = a1;
  ch.tot[2] = a2;
  ch.tot[3] = a3;
  ch.tot[4] = a4;
  ch.tot[5] = a5;
}

// Errors of the `rows` windows starting in chunk `cur`: the rest of the chunk (its total less its
// prefix) plus the prefix of the next chunk moved to this chunk's origin.
void CombineChunk(const Chunk &cur, const Chunk &next, size_t L, size_t rows, float *VKA_RESTRICT error) {
  const float dx = static_cast<float>(next.ox - cur.ox), dy = static_cast<float>(next.oy - cur.oy);
  const float Lf = static_cast<float>(L);
  const float t0 = cur.tot[0], t1 = cur.tot[1], t2 = cur.tot[2], t3 = cur.tot[3], t4 = cur.tot[4], t5 = cur.tot[5];
  const float *VKA_RESTRICT c0 = cur.P[0], *VKA_RESTRICT c1 = cur.P[1], *VKA_RESTRICT c2 = cur.P[2],
                            *VKA_RESTRICT c3 = cur.P[3], *VKA_RESTRICT c4 = cur.P[4], *VKA_RESTRICT c5 = cur.P[5];
  const float *VKA_RESTRICT n0 = next.P[0], *VKA_RESTRICT n1 = next.P[1], *VKA_RESTRICT n2 = next.P[2],
                            *VKA_RESTRICT n3 = next.P[3], *VKA_RESTRICT n4 = next.P[4], *VKA_RESTRICT n5 = next.P[5];
  for (int r = 0; r < static_cast<int>(rows); ++r) {
    const float W = (t0 - c0[r]) + n0[r];
    const float Mx = (t1 - c1[r]) + (n1[r] + dx * n0[r]);
    const float My = (t2 - c2[r]) + (n2[r] + dy * n0[r]);
    const float Mxx = (t3 - c3[r]) + (n3[r] + 2.0f * dx * n1[r] + dx * dx * n0[r]);
    const float Mxy = (t4 - c4[r]) + (n4[r] + dx * n2[r] + dy * n1[r] + dx * dy * n0[r]);
    const float Myy = (t5 - c5[r]) + (n5[r] + 2.0f * dy * n2[r] + dy * dy * n0[r]);
    const float inv = 1.0f / W;
    const float vxx = (Mxx - Mx * Mx * inv) * inv, vxy = (Mxy - Mx * My * inv) * inv;
    const float vyy = (Myy - My * My * inv) * inv;
    const float diff = vxx - vyy;
    const float hyp = std::sqrt(diff * diff + 4.0f * vxy * vxy);
    error[r] = Lf * 0.125f * ((vxx + vyy) - hyp);
  }
}

}  // namespace

void WindowErrors(const Points &p, size_t n, size_t k, float *error) {
  const size_t L = 2 * k + 1;
  Chunk store[2];
  int cur = 0;
  BuildChunk(p, n, k, L, 0, store[cur]);
  for (size_t c = 0; c * L < n; ++c) {
    BuildChunk(p, n, k, L, c + 1, store[cur ^ 1]);
    CombineChunk(store[cur], store[cur ^ 1], L, std::min(L, n - c * L), error + c * L);
    cur ^= 1;
  }
}

bool FitArcs(const Points &p, size_t n, const uint32_t idx[4], float max_mse, Sides *out) {
  out->x0 = p.x[0];
  out->y0 = p.y[0];
  for (int k = 0; k < 4; ++k) {
    out->side[k] = RangeMoments(p, n, idx[k], idx[(k + 1) % 4], out->x0, out->y0);
    if (FitLine(out->side[k]).mse > max_mse) return false;
  }
  return true;
}

bool FitPeaks(const DetectorConfig &config, const Points &p, size_t n, Scratch &scratch, uint32_t indices[4],
              Sides *out) {
  const int32_t x0 = p.x[0], y0 = p.y[0];
  out->x0 = x0;
  out->y0 = y0;
  const size_t k = std::min<size_t>(20, n / 12);
  scratch.error.resize(n);
  float *error = scratch.error.data();
  if (k >= 1 && n > 2 * k + 1) {
    WindowErrors(p, n, k, error);
  } else {
    const Centred total = SegmentMoments(p, 0, n, 0, 0, x0, y0);
    for (size_t i = 0; i < n; ++i) {
      const Centred one = SinglePoint(static_cast<float>(p.x[i] - x0), static_cast<float>(p.y[i] - y0),
                                      static_cast<float>(p.w[i]));
      error[i] = FitLine(Merge(total, one)).err;
    }
  }

  // 7-tap filter over the errors padded with their wrap-around.
  constexpr size_t kHalf = kTaps.size() / 2;
  std::vector<float> &padded = scratch.padded;
  padded.resize(n + 2 * kHalf);
  for (size_t j = 0; j < kHalf; ++j) {
    padded[j] = error[(j + n - kHalf) % n];
    padded[n + kHalf + j] = error[j % n];
  }
  std::copy(error, error + n, padded.begin() + kHalf);
  std::vector<float> &filtered = scratch.filtered;
  filtered.resize(n + 2);
  {
    const float *VKA_RESTRICT e = padded.data();
    float *VKA_RESTRICT f = filtered.data() + 1;
    for (size_t i = 0; i < n; ++i) {
      f[i] = e[i] * kTaps[0] + e[i + 1] * kTaps[1] + e[i + 2] * kTaps[2] + e[i + 3] * kTaps[3] +
             e[i + 4] * kTaps[4] + e[i + 5] * kTaps[5] + e[i + 6] * kTaps[6];
    }
    filtered[0] = f[n - 1];
    filtered[n + 1] = f[0];
  }

  // Peaks are strict local maxima, stored negated so an ascending sort puts the strongest first.
  scratch.mask.resize(n);
  {
    const float *VKA_RESTRICT f = filtered.data();
    int32_t *VKA_RESTRICT m = scratch.mask.data();
    for (size_t i = 0; i < n; ++i) m[i] = static_cast<int32_t>(f[i + 1] > f[i]) & static_cast<int32_t>(f[i + 1] > f[i + 2]);
  }
  auto &peaks = scratch.peaks;
  peaks.clear();
  for (size_t i = 0; i < n; ++i) {
    if (scratch.mask[i]) peaks.emplace_back(-filtered[i + 1], static_cast<uint32_t>(i));
  }
  const size_t K = std::min<size_t>(peaks.size(), kNMaxima);
  if (K < 4) return false;
  std::partial_sort(peaks.begin(), peaks.begin() + static_cast<std::ptrdiff_t>(K), peaks.end(),
                    [](const auto &a, const auto &b) { return a.first != b.first ? a.first < b.first : a.second < b.second; });
  std::array<uint32_t, kNMaxima> pk{};
  for (size_t j = 0; j < K; ++j) pk[j] = peaks[j].second;
  std::sort(pk.begin(), pk.begin() + K);

  // Arcs between consecutive peaks, then every segment by merging arcs: (a, b) with a < b above the
  // diagonal of the K x K tables, the closing segment (b, a) below it.
  Centred arc[kNMaxima], pt[kNMaxima];
  for (size_t j = 0; j < K; ++j) {
    arc[j] = j + 1 < K ? SegmentMoments(p, pk[j], pk[j + 1], 0, 0, x0, y0)
                       : SegmentMoments(p, pk[j], n, 0, pk[0], x0, y0);
    pt[j] = SinglePoint(static_cast<float>(p.x[pk[j]] - x0), static_cast<float>(p.y[pk[j]] - y0),
                        static_cast<float>(p.w[pk[j]]));
  }
  constexpr size_t kCells = kNMaxima * (kNMaxima - 1) / 2;
  float sW[kCells], sN[kCells], sxx[kCells], sxy[kCells], syy[kCells];
  float smx[kCells], smy[kCells];
  float err[kCells], mse[kCells], nx[kCells], ny[kCells];
  const size_t cells = K * (K - 1) / 2;
  // Forward segments (a, b), a < b, in row order.
  auto fwd = [K](size_t a, size_t b) { return a * K - a * (a + 1) / 2 + (b - a - 1); };
  auto put = [&](size_t cell, const Centred &c) {
    sW[cell] = c.W;
    sN[cell] = c.N;
    sxx[cell] = c.sxx;
    sxy[cell] = c.sxy;
    syy[cell] = c.syy;
    smx[cell] = c.mx;
    smy[cell] = c.my;
  };
  auto get = [&](size_t cell) {
    Centred c;
    c.W = sW[cell];
    c.N = sN[cell];
    c.mx = smx[cell];
    c.my = smy[cell];
    c.sxx = sxx[cell];
    c.sxy = sxy[cell];
    c.syy = syy[cell];
    return c;
  };
  for (size_t a = 0; a + 1 < K; ++a) {
    Centred run = arc[a];
    for (size_t b = a + 1; b < K; ++b) {
      put(fwd(a, b), Merge(run, pt[b]));
      run = Merge(run, arc[b]);
    }
  }
  Centred tail[kNMaxima], head[kNMaxima];
  tail[K - 1] = arc[K - 1];
  for (size_t b = K - 1; b-- > 1;) tail[b] = Merge(arc[b], tail[b + 1]);
  head[1] = arc[0];
  for (size_t a = 2; a < K; ++a) head[a] = Merge(head[a - 1], arc[a - 1]);
  FitLines(sW, sN, sxx, sxy, syy, cells, err, mse, nx, ny);
  // The closing segment (b, a), b > a, from the arcs b.. and ..a plus the end point; fitted when first reached.
  auto closing_set = [&](size_t b, size_t a) {
    const Centred joined = a == 0 ? tail[b] : Merge(tail[b], head[a]);
    return Merge(joined, pt[a]);
  };
  float cerr[kNMaxima][kNMaxima], cmse[kNMaxima][kNMaxima];
  bool cdone[kNMaxima][kNMaxima] = {};
  auto closing = [&](size_t b, size_t a) {
    if (!cdone[b][a]) {
      cdone[b][a] = true;
      const LineFit f = FitLine(closing_set(b, a));
      cerr[b][a] = f.err;
      cmse[b][a] = f.mse;
    }
  };

  const float max_mse = config.max_line_fit_mse;
  float best_error = std::numeric_limits<float>::max();
  size_t best[4] = {0, 0, 0, 0};
  for (size_t m0 = 0; m0 + 3 < K; ++m0) {
    for (size_t m1 = m0 + 1; m1 + 2 < K; ++m1) {
      const size_t c01 = fwd(m0, m1);
      if (mse[c01] > max_mse) continue;
      const float e01 = err[c01];
      const float n01x = nx[c01], n01y = ny[c01];
      for (size_t m2 = m1 + 1; m2 + 1 < K; ++m2) {
        const size_t c12 = fwd(m1, m2);
        if (mse[c12] > max_mse) continue;
        const float e12 = err[c12];
        const double dot = static_cast<double>(n01x) * nx[c12] + static_cast<double>(n01y) * ny[c12];
        if (std::fabs(dot) > config.cos_critical_rad) continue;
        for (size_t m3 = m2 + 1; m3 < K; ++m3) {
          const size_t c23 = fwd(m2, m3);
          if (mse[c23] > max_mse) continue;
          closing(m3, m0);
          if (cmse[m3][m0] > max_mse) continue;
          const float total = e01 + e12 + err[c23] + cerr[m3][m0];
          if (total < best_error) {
            best_error = total;
            best[0] = m0, best[1] = m1, best[2] = m2, best[3] = m3;
          }
        }
      }
    }
  }
  if (best_error == std::numeric_limits<float>::max()) return false;
  if (!(static_cast<double>(best_error) < config.max_line_fit_mse * static_cast<double>(n))) return false;

  for (int j = 0; j < 4; ++j) {
    indices[j] = pk[best[j]];
    const size_t from = best[j], to = best[(j + 1) % 4];
    out->side[j] = from < to ? get(fwd(from, to)) : closing_set(from, to);
  }
  return true;
}

void BoundsAndKeys(const Points &p, size_t n, int32_t bounds[4], uint32_t *keys) {
  int32_t lox = INT32_MAX, hix = 0, loy = INT32_MAX, hiy = 0;
  size_t i = 0;
#if VKA_HAVE_SSE2
  __m128i vlx = _mm_set1_epi32(INT32_MAX), vhx = _mm_setzero_si128(), vly = vlx, vhy = vhx;
  for (; i + 4 <= n; i += 4) {
    const __m128i x = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p.x + i));
    const __m128i y = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p.y + i));
    __m128i m = _mm_cmplt_epi32(x, vlx);
    vlx = _mm_or_si128(_mm_and_si128(m, x), _mm_andnot_si128(m, vlx));
    m = _mm_cmpgt_epi32(x, vhx);
    vhx = _mm_or_si128(_mm_and_si128(m, x), _mm_andnot_si128(m, vhx));
    m = _mm_cmplt_epi32(y, vly);
    vly = _mm_or_si128(_mm_and_si128(m, y), _mm_andnot_si128(m, vly));
    m = _mm_cmpgt_epi32(y, vhy);
    vhy = _mm_or_si128(_mm_and_si128(m, y), _mm_andnot_si128(m, vhy));
    if (keys != nullptr) _mm_storeu_si128(reinterpret_cast<__m128i *>(keys + i), _mm_or_si128(_mm_slli_epi32(x, 14), y));
  }
  int32_t t[4];
  _mm_storeu_si128(reinterpret_cast<__m128i *>(t), vlx);
  for (int l = 0; l < 4; ++l) lox = std::min(lox, t[l]);
  _mm_storeu_si128(reinterpret_cast<__m128i *>(t), vhx);
  for (int l = 0; l < 4; ++l) hix = std::max(hix, t[l]);
  _mm_storeu_si128(reinterpret_cast<__m128i *>(t), vly);
  for (int l = 0; l < 4; ++l) loy = std::min(loy, t[l]);
  _mm_storeu_si128(reinterpret_cast<__m128i *>(t), vhy);
  for (int l = 0; l < 4; ++l) hiy = std::max(hiy, t[l]);
#endif
  for (; i < n; ++i) {
    const int32_t x = p.x[i], y = p.y[i];
    lox = std::min(lox, x);
    hix = std::max(hix, x);
    loy = std::min(loy, y);
    hiy = std::max(hiy, y);
    if (keys != nullptr) keys[i] = static_cast<uint32_t>(x) << 14 | static_cast<uint32_t>(y);
  }
  bounds[0] = lox, bounds[1] = hix, bounds[2] = loy, bounds[3] = hiy;
}

bool FitHullSide(const Points &p, size_t n, int32_t blob_x0, int32_t blob_y0, const HullEdge &e, double band,
                 HullScratch &h, Centred *out, bool simd) {
  const float ux = static_cast<float>(e.ux), uy = static_cast<float>(e.uy);
  const float len = static_cast<float>(e.len), window = static_cast<float>(e.window), fband = static_cast<float>(band);
  const float lo = -fband, hi = len + fband;
  h.nx.resize(n + 4);
  h.ny.resize(n + 4);
  h.idx.resize(n + 4);
  h.px.resize(n + 8);
  h.py.resize(n + 8);
  h.pw.resize(n + 8);
  h.wm.resize(n + 8);
  // The points beside the edge, which are all that the rest of the fit reads.
  float *VKA_RESTRICT nearx = h.nx.data(), *VKA_RESTRICT neary = h.ny.data();
  int32_t *VKA_RESTRICT px = h.px.data(), *VKA_RESTRICT py = h.py.data(), *VKA_RESTRICT pw = h.pw.data();
  size_t count = 0;
  const auto take = [&](size_t i, int keep) {
    nearx[count] = static_cast<float>(p.x[i] - e.p0x);
    neary[count] = static_cast<float>(p.y[i] - e.p0y);
    px[count] = p.x[i];
    py[count] = p.y[i];
    pw[count] = p.w[i];
    count += static_cast<size_t>(keep);
  };
  {
    size_t i = 0;
#if VKA_HAVE_SSE2
    if (simd) {
      const __m128i opx = _mm_set1_epi32(e.p0x), opy = _mm_set1_epi32(e.p0y);
      const __m128 vux = _mm_set1_ps(ux), vuy = _mm_set1_ps(uy), vwin = _mm_set1_ps(window), vlo = _mm_set1_ps(lo),
                   vhi = _mm_set1_ps(hi), vabs = _mm_castsi128_ps(_mm_set1_epi32(0x7FFFFFFF));
      for (; i + 4 <= n; i += 4) {
        const __m128 dx = LoadF(p.x + i, opx), dy = LoadF(p.y + i, opy);
        const __m128 along = _mm_add_ps(_mm_mul_ps(dx, vux), _mm_mul_ps(dy, vuy));
        const __m128 across = _mm_sub_ps(_mm_mul_ps(dx, vuy), _mm_mul_ps(dy, vux));
        const int keep = _mm_movemask_ps(_mm_and_ps(
            _mm_and_ps(_mm_cmple_ps(_mm_and_ps(across, vabs), vwin), _mm_cmpge_ps(along, vlo)), _mm_cmple_ps(along, vhi)));
        if (keep == 0) continue;
        for (int l = 0; l < 4; ++l) take(i + static_cast<size_t>(l), (keep >> l) & 1);
      }
    }
#elif VKA_HAVE_NEON
    if (simd) {
      const int32x4_t opx = vdupq_n_s32(e.p0x), opy = vdupq_n_s32(e.p0y);
      const float32x4_t vwin = vdupq_n_f32(window), vlo = vdupq_n_f32(lo), vhi = vdupq_n_f32(hi);
      for (; i + 4 <= n; i += 4) {
        const float32x4_t dx = vcvtq_f32_s32(vsubq_s32(vld1q_s32(p.x + i), opx)), dy = vcvtq_f32_s32(vsubq_s32(vld1q_s32(p.y + i), opy));
        const float32x4_t along = vaddq_f32(vmulq_n_f32(dx, ux), vmulq_n_f32(dy, uy));
        const float32x4_t across = vsubq_f32(vmulq_n_f32(dx, uy), vmulq_n_f32(dy, ux));
        const uint32x4_t keep = vandq_u32(vandq_u32(vcleq_f32(vabsq_f32(across), vwin), vcgeq_f32(along, vlo)), vcleq_f32(along, vhi));
        static constexpr uint32_t kBit[4] = {1, 2, 4, 8};
        const uint32_t bits = vaddvq_u32(vandq_u32(keep, vld1q_u32(kBit)));
        if (bits == 0) continue;
        const uint8x16_t order = vld1q_u8(kPack.order[bits]);
        const auto pack = [order](int32x4_t v) { return vreinterpretq_s32_u8(vqtbl1q_u8(vreinterpretq_u8_s32(v), order)); };
        vst1q_f32(nearx + count, vreinterpretq_f32_s32(pack(vreinterpretq_s32_f32(dx))));
        vst1q_f32(neary + count, vreinterpretq_f32_s32(pack(vreinterpretq_s32_f32(dy))));
        vst1q_s32(px + count, pack(vld1q_s32(p.x + i)));
        vst1q_s32(py + count, pack(vld1q_s32(p.y + i)));
        vst1q_s32(pw + count, pack(vld1q_s32(p.w + i)));
        count += kPack.count[bits];
      }
    }
#endif
    for (; i < n; ++i) {
      const float dx = static_cast<float>(p.x[i] - e.p0x), dy = static_cast<float>(p.y[i] - e.p0y);
      const float along = dx * ux + dy * uy, across = dx * uy - dy * ux;
      take(i, static_cast<int>(std::fabs(across) <= window) & static_cast<int>(along >= lo) & static_cast<int>(along <= hi));
    }
  }

  // The line of greatest support within 10 degrees of the edge, in steps of one degree; ties go to the smaller angle.
  const size_t bins = static_cast<size_t>(e.window) + 2;
  const unsigned ubins = static_cast<unsigned>(bins);
  const size_t stride = bins + 1;
  h.hist.resize(4 * stride);
  int32_t *VKA_RESTRICT idx = h.idx.data();
  int32_t *VKA_RESTRICT h0 = h.hist.data();
  int best_support = -1, best_deg = 0;
  double best_offset = 0;
  const float shift = static_cast<float>(e.window * 0.5);
  constexpr double kDegree = 0.017453292519943295;
  struct Turns {
    double cosine[21], sine[21];
    Turns() {
      for (int k = 0; k <= 20; ++k) cosine[k] = std::cos((k - 10) * kDegree), sine[k] = std::sin((k - 10) * kDegree);
    }
  };
  static const Turns turns;
  // Leaves the points per 2-unit bin of distance from the edge, turned by deg, in h0[0..bins).
  const auto vote = [&](int deg) {
    const double ca = turns.cosine[deg + 10], sa = turns.sine[deg + 10];
    const float fnx = static_cast<float>((e.uy * ca + e.ux * sa) * 0.5), fny = static_cast<float>(-(e.ux * ca - e.uy * sa) * 0.5);
    // Four histograms, so that neighbouring increments of one bin do not wait for each other.
    std::fill(h.hist.begin(), h.hist.end(), 0);
    int32_t *h1 = h0 + stride, *h2 = h1 + stride, *h3 = h2 + stride;
    size_t j = 0;
#if VKA_HAVE_NEON
    if (simd && bins < 256) {
      // Eight bins at a time in one register, a byte each; as unsigned numbers the negative ones are out of range too.
      const uint32x4_t most = vdupq_n_u32(ubins);
      const float32x4_t vshift = vdupq_n_f32(shift);
      const auto bin = [&](size_t at) {
        const float32x4_t d = vaddq_f32(vaddq_f32(vmulq_n_f32(vld1q_f32(nearx + at), fnx), vmulq_n_f32(vld1q_f32(neary + at), fny)), vshift);
        return vmovn_u32(vminq_u32(vreinterpretq_u32_s32(vcvtq_s32_f32(d)), most));
      };
      for (; j + 8 <= count; j += 8) {
        const uint64_t v = vget_lane_u64(vreinterpret_u64_u8(vmovn_u16(vcombine_u16(bin(j), bin(j + 4)))), 0);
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
    for (int k = static_cast<int>(j); k < static_cast<int>(count); ++k) {
      const int b = static_cast<int>(nearx[k] * fnx + neary[k] * fny + shift);
      const int in_range = static_cast<int>(static_cast<unsigned>(b) < ubins);
      idx[k] = (b & -in_range) | (static_cast<int>(bins) & ~-in_range);
    }
    for (; j + 4 <= count; j += 4) {
      ++h0[idx[j]];
      ++h1[idx[j + 1]];
      ++h2[idx[j + 2]];
      ++h3[idx[j + 3]];
    }
    for (; j < count; ++j) ++h0[idx[j]];
    for (size_t b = 0; b <= bins; ++b) h0[b] += h1[b] + h2[b] + h3[b];
    for (size_t b = 0; b + 1 < bins; ++b) {
      const int support = h0[b] + h0[b + 1];
      if (support < best_support) continue;
      const bool earlier = std::abs(deg) != std::abs(best_deg) ? std::abs(deg) < std::abs(best_deg) : deg > best_deg;
      if (support == best_support && !earlier) continue;
      best_support = support;
      best_deg = deg;
      best_offset = static_cast<double>(b) * 2.0 - e.window + 2.0;
    }
  };
  // A turn by one degree moves a point by at most `reach` bins, so two bins then hold no more than the points now in
  // 2 + 2 * reach bins, or fewer with those that left the histogram.
  const size_t reach = static_cast<size_t>(std::ceil((e.len + band + 0.2 * e.window) * kDegree * 0.5)) + 1;
  const auto neighbour_limit = [&] {
    const size_t span = std::min(2 + 2 * reach, bins);
    int sum = 0, most = 0;
    for (size_t b = 0; b < bins; ++b) {
      sum += h0[b] - (b >= span ? h0[b - span] : 0);
      most = std::max(most, sum);
    }
    return most + h0[bins];
  };
  for (const int deg : {0, 1, -1}) vote(deg);
  // The other angles in groups of three: the middle one tells whether the two beside it can win.
  for (const int middle : {3, -3, 6, -6, 9, -9}) {
    vote(middle);
    if (neighbour_limit() < best_support) continue;
    vote(middle - 1);
    vote(middle + 1);
  }
  const double best_cos = turns.cosine[best_deg + 10], best_sin = turns.sine[best_deg + 10];

  // The points within the band of the winning line, as a weight array for the masked moments.
  const float nxf = static_cast<float>(e.uy * best_cos + e.ux * best_sin);
  const float nyf = static_cast<float>(-(e.ux * best_cos - e.uy * best_sin));
  const float offf = static_cast<float>(best_offset);
  int32_t *VKA_RESTRICT wm = h.wm.data();
  int32_t inside = 0;
  for (int i = 0; i < static_cast<int>(count); ++i) {
    const int32_t keep = static_cast<int32_t>(std::fabs(nearx[i] * nxf + neary[i] * nyf - offf) <= fband);
    wm[i] = pw[i] & -keep;
    inside += keep;
  }
  if (inside < 6) return false;
  const Points masked{px, py, wm};
  *out = simd ? SegmentMomentsAbout(masked, 0, count, 0, 0, e.p0x, e.p0y, blob_x0, blob_y0)
              : SegmentMomentsAboutScalar(masked, 0, count, 0, 0, e.p0x, e.p0y, blob_x0, blob_y0);
  out->N = static_cast<float>(inside);
  return true;
}

bool HasOutliers(const Points &p, size_t n, const double corners[4][2], double tolerance, double fraction, bool simd) {
  float cx[4], cy[4], dx[4], dy[4], il[4];
  for (int i = 0; i < 4; ++i) {
    const double ddx = corners[(i + 1) & 3][0] - corners[i][0], ddy = corners[(i + 1) & 3][1] - corners[i][1];
    const double l2 = ddx * ddx + ddy * ddy;
    cx[i] = static_cast<float>(corners[i][0]);
    cy[i] = static_cast<float>(corners[i][1]);
    dx[i] = static_cast<float>(ddx);
    dy[i] = static_cast<float>(ddy);
    il[i] = l2 > 0 ? static_cast<float>(1.0 / l2) : 0.0f;
  }
  const float limit = static_cast<float>(tolerance * tolerance);
  const size_t allowed = static_cast<size_t>(fraction * static_cast<double>(n));
  size_t outliers = 0;
  constexpr size_t kBlock = 64;
  [[maybe_unused]] int near_side = 0;
  for (size_t base = 0; base < n; base += kBlock) {
    const size_t stop = std::min(base + kBlock, n);
    size_t i = base;
    int block = 0;
#if VKA_HAVE_SSE2
    if (simd) {
      const __m128 vlimit = _mm_set1_ps(limit), zero = _mm_setzero_ps(), one = _mm_set1_ps(1.0f);
      __m128 vcx[4], vcy[4], vdx[4], vdy[4], vil[4];
      for (int s = 0; s < 4; ++s) {
        vcx[s] = _mm_set1_ps(cx[s]);
        vcy[s] = _mm_set1_ps(cy[s]);
        vdx[s] = _mm_set1_ps(dx[s]);
        vdy[s] = _mm_set1_ps(dy[s]);
        vil[s] = _mm_set1_ps(il[s]);
      }
      for (; i + 4 <= stop; i += 4) {
        const __m128 x = LoadW(p.x + i), y = LoadW(p.y + i);
        __m128 hit = zero;
        // Neighbouring points mostly lie at the side of the ones before.
        for (int k = 0; k < 4; ++k) {
          const int s = (near_side + k) & 3;
          const __m128 ex = _mm_sub_ps(x, vcx[s]), ey = _mm_sub_ps(y, vcy[s]);
          const __m128 raw = _mm_mul_ps(_mm_add_ps(_mm_mul_ps(ex, vdx[s]), _mm_mul_ps(ey, vdy[s])), vil[s]);
          const __m128 t = _mm_min_ps(_mm_max_ps(raw, zero), one);
          const __m128 rx = _mm_sub_ps(ex, _mm_mul_ps(t, vdx[s])), ry = _mm_sub_ps(ey, _mm_mul_ps(t, vdy[s]));
          hit = _mm_or_ps(hit, _mm_cmple_ps(_mm_add_ps(_mm_mul_ps(rx, rx), _mm_mul_ps(ry, ry)), vlimit));
          if (_mm_movemask_ps(hit) == 15) {
            near_side = s;
            break;
          }
        }
        block += 4 - Popcount4(_mm_movemask_ps(hit));
      }
    }
#elif VKA_HAVE_NEON
    if (simd) {
      const float32x4_t vlimit = vdupq_n_f32(limit), one = vdupq_n_f32(1.0f), zero = vdupq_n_f32(0.0f);
      uint32x4_t hits = vdupq_n_u32(0);
      const size_t first = i;
      for (; i + 4 <= stop; i += 4) {
        const float32x4_t x = vcvtq_f32_s32(vld1q_s32(p.x + i)), y = vcvtq_f32_s32(vld1q_s32(p.y + i));
        uint32x4_t hit = vdupq_n_u32(0);
        // Neighbouring points mostly lie at the side of the ones before.
        for (int k = 0; k < 4; ++k) {
          const int s = (near_side + k) & 3;
          const float32x4_t ex = vsubq_f32(x, vdupq_n_f32(cx[s])), ey = vsubq_f32(y, vdupq_n_f32(cy[s]));
          const float32x4_t raw = vmulq_n_f32(vaddq_f32(vmulq_n_f32(ex, dx[s]), vmulq_n_f32(ey, dy[s])), il[s]);
          const float32x4_t t = vminq_f32(vmaxq_f32(raw, zero), one);
          const float32x4_t rx = vsubq_f32(ex, vmulq_n_f32(t, dx[s])), ry = vsubq_f32(ey, vmulq_n_f32(t, dy[s]));
          hit = vorrq_u32(hit, vcleq_f32(vaddq_f32(vmulq_f32(rx, rx), vmulq_f32(ry, ry)), vlimit));
          if (vminvq_u32(hit) != 0) {
            near_side = s;
            break;
          }
        }
        hits = vsubq_u32(hits, hit);
      }
      block += static_cast<int>(i - first) - static_cast<int>(vaddvq_u32(hits));
    }
#endif
    {
      const float cx0 = cx[0], cx1 = cx[1], cx2 = cx[2], cx3 = cx[3], cy0 = cy[0], cy1 = cy[1], cy2 = cy[2], cy3 = cy[3];
      const float dx0 = dx[0], dx1 = dx[1], dx2 = dx[2], dx3 = dx[3], dy0 = dy[0], dy1 = dy[1], dy2 = dy[2], dy3 = dy[3];
      const float il0 = il[0], il1 = il[1], il2 = il[2], il3 = il[3];
      const int32_t *VKA_RESTRICT px = p.x, *VKA_RESTRICT py = p.y;
      auto side_hit = [limit](float x, float y, float cxs, float cys, float dxs, float dys, float ils) {
        const float ex = x - cxs, ey = y - cys;
        float t = (ex * dxs + ey * dys) * ils;
        t = std::min(std::max(t, 0.0f), 1.0f);
        const float rx = ex - t * dxs, ry = ey - t * dys;
        return static_cast<int>(rx * rx + ry * ry <= limit);
      };
      int tail = 0;
      for (int k = static_cast<int>(i); k < static_cast<int>(stop); ++k) {
        const float x = static_cast<float>(px[k]), y = static_cast<float>(py[k]);
        const int hit = side_hit(x, y, cx0, cy0, dx0, dy0, il0) | side_hit(x, y, cx1, cy1, dx1, dy1, il1) |
                        side_hit(x, y, cx2, cy2, dx2, dy2, il2) | side_hit(x, y, cx3, cy3, dx3, dy3, il3);
        tail += 1 - hit;
      }
      block += tail;
    }
    outliers += static_cast<size_t>(block);
    if (outliers > allowed) return true;
  }
  return false;
}

void ColumnCandidates(const Points &p, size_t n, int32_t lo_x, int32_t hi_x, HullGeom &g,
                      std::vector<std::pair<int32_t, int32_t>> &out) {
  const size_t width = static_cast<size_t>(hi_x - lo_x) + 1;
  g.colmin.assign(width, INT32_MAX);
  g.colmax.assign(width, -1);
  int32_t *VKA_RESTRICT cmin = g.colmin.data(), *VKA_RESTRICT cmax = g.colmax.data();
  for (size_t i = 0; i < n; ++i) {
    const size_t c = static_cast<size_t>(p.x[i] - lo_x);
    const int32_t y = p.y[i];
    cmin[c] = std::min(cmin[c], y);
    cmax[c] = std::max(cmax[c], y);
  }
  out.clear();
  for (size_t c = 0; c < width; ++c) {
    if (cmin[c] == INT32_MAX) continue;
    const int32_t x = lo_x + static_cast<int32_t>(c);
    out.emplace_back(x, cmin[c]);
    if (cmax[c] != cmin[c]) out.emplace_back(x, cmax[c]);
  }
}

size_t FarVertex(const int32_t *hx, const int32_t *hy, size_t m) {
  int32_t top = -1;
  for (size_t i = 1; i < m; ++i) {
    const int32_t dx = hx[i] - hx[0], dy = hy[i] - hy[0];
    top = std::max(top, dx * dx + dy * dy);
  }
  size_t i = 1;
  while (i + 1 < m && (hx[i] - hx[0]) * (hx[i] - hx[0]) + (hy[i] - hy[0]) * (hy[i] - hy[0]) != top) ++i;
  return i;
}

void SimplifyHull(const int32_t *hx, const int32_t *hy, size_t i, size_t j, double eps, char *keep) {
  if (j <= i + 1) return;
  const int32_t ax = hx[i], ay = hy[i], dx = hx[j] - ax, dy = hy[j] - ay;
  size_t best_k = i;
  double best;
  if (dx == 0 && dy == 0) {
    // Coincident ends: the distance to the point itself.
    best = -1;
    for (size_t k = i + 1; k < j; ++k) {
      const double d = std::hypot(static_cast<double>(hx[k] - ax), static_cast<double>(hy[k] - ay));
      if (d > best) {
        best = d;
        best_k = k;
      }
    }
  } else {
    int32_t top = -1;
    for (size_t k = i + 1; k < j; ++k) {
      const int32_t c = dx * (hy[k] - ay) - dy * (hx[k] - ax);
      const int32_t a = c < 0 ? -c : c;
      if (a > top) {
        top = a;
        best_k = k;
      }
    }
    const double ddx = dx, ddy = dy;
    best = static_cast<double>(top) / std::sqrt(ddx * ddx + ddy * ddy);
  }
  if (best <= eps) return;
  keep[best_k] = 1;
  SimplifyHull(hx, hy, i, best_k, eps, keep);
  SimplifyHull(hx, hy, best_k, j, eps, keep);
}

double ChooseEdges(const std::pair<double, double> *v, size_t k, const double *len, const double *ux,
                   const double *uy, size_t best[4]) {
  constexpr double kMaxCos = 0.8, kReach = 0.4;
  signed char memo[16][16];
  std::memset(memo, -1, sizeof memo);
  auto corner_ok = [&](size_t a, size_t b) {
    signed char &m = memo[a][b];
    if (m >= 0) return m != 0;
    bool ok = false;
    if (!(std::fabs(ux[a] * ux[b] + uy[a] * uy[b]) > kMaxCos)) {
      const auto &pa = v[a], &pb = v[b];
      double cx, cy;
      if (geom::IntersectDirected(pa.first, pa.second, ux[a], uy[a], pb.first, pb.second, ux[b], uy[b], &cx, &cy)) {
        const auto &ea = v[(a + 1) % k];
        ok = std::hypot(cx - ea.first, cy - ea.second) <= kReach * len[a] &&
             std::hypot(cx - pb.first, cy - pb.second) <= kReach * len[b];
      }
    }
    m = ok ? 1 : 0;
    return ok;
  };
  double best_len = 0;
  for (size_t a = 0; a < k; ++a)
    for (size_t b = a + 1; b < k; ++b) {
      if (!corner_ok(a, b)) continue;
      for (size_t c = b + 1; c < k; ++c) {
        if (!corner_ok(b, c)) continue;
        for (size_t d = c + 1; d < k; ++d) {
          if (!corner_ok(c, d) || !corner_ok(d, a)) continue;
          const double total = len[a] + len[b] + len[c] + len[d];
          if (total > best_len) {
            best_len = total;
            best[0] = a, best[1] = b, best[2] = c, best[3] = d;
          }
        }
      }
    }
  return best_len;
}

}  // namespace apriltag_vulkan::quadf32
