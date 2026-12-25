#pragma once

// Internal CPU geometry helpers shared by the refine, decode, polish and tracking code (not installed).
// Every helper keeps the exact expression order of the copy it replaced, so results are bit-identical.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#if defined(_M_X64)
#include <xmmintrin.h>
#endif

namespace vkat::geom {

// Four-tap bilinear blend of the pixels at (xi, yi) with fractions (fx, fy); the order is upstream's
// verbatim, and reassociating it changes the rounding. `Img` has data, stride, width and height.
template <typename S, typename Img>
inline S BilinearAt(const Img *pImage, int xi, int yi, S fx, S fy) {
  const uint8_t *pRow0 = pImage->pData + yi * pImage->Stride + xi;
  const uint8_t *pRow1 = pRow0 + pImage->Stride;
  return (1 - fx) * (1 - fy) * pRow0[0] + fx * (1 - fy) * pRow0[1] + (1 - fx) * fy * pRow1[0] +
         fx * fy * pRow1[1];
}

// Asks for the cache line at `Offset` bytes from `pBase`, which need not be a valid address.
inline void Prefetch(const uint8_t *pBase, ptrdiff_t Offset) {
  const uintptr_t at = reinterpret_cast<uintptr_t>(pBase) + static_cast<uintptr_t>(Offset);
#if defined(__GNUC__) || defined(__clang__)
  __builtin_prefetch(reinterpret_cast<const void *>(at));
#elif defined(_M_X64)
  _mm_prefetch(reinterpret_cast<const char *>(at), _MM_HINT_T0);
#else
  (void)at;
#endif
}

// Whether the 2x2 pixel block at (xi, yi) lies inside the image.
template <typename Img>
inline bool BlockInside(const Img *pImage, int xi, int yi) {
  return xi >= 0 && xi < pImage->Width - 1 && yi >= 0 && yi < pImage->Height - 1;
}

// Bilinear sample at pixel-edge coordinates (pixel i covers [i, i+1)), computed in S; false outside.
template <typename S, typename Img>
inline bool SampleEdge(const Img *pImage, double x, double y, double *pOut) {
  const S fx = static_cast<S>(x) - S(0.5), fy = static_cast<S>(y) - S(0.5);
  const S xt = std::floor(fx), yt = std::floor(fy);
  const int xi = static_cast<int>(xt), yi = static_cast<int>(yt);
  if (!BlockInside(pImage, xi, yi)) return false;
  *pOut = BilinearAt<S>(pImage, xi, yi, fx - xt, fy - yt);
  return true;
}

// The tap at distance u along the normal (nx, ny) from (x0, y0), in pixel-edge coordinates: its pixel
// (xi, yi) and fractions (fx, fy), taken from the truncated or the floored position as the caller needs.
// Results go through pointers so that a loop of taps stays vectorisable.
template <typename S, bool kTruncate>
inline void TapAlong(S x0, S y0, S u, S nx, S ny, int *xi, int *yi, S *fx, S *fy) {
  const S x = x0 + u * nx - S(0.5);
  const S y = y0 + u * ny - S(0.5);
#if defined(__SSE4_1__) || defined(__aarch64__)
  const S xt = kTruncate ? std::trunc(x) : std::floor(x);
  const S yt = kTruncate ? std::trunc(y) : std::floor(y);
  int xs = static_cast<int>(xt);
  int ys = static_cast<int>(yt);
#else
  // The floor goes through a truncating conversion and a compare: it vectorises without SSE4.1.
  int xs = static_cast<int>(x);
  int ys = static_cast<int>(y);
  if (!kTruncate) {
    xs -= x < static_cast<S>(xs);
    ys -= y < static_cast<S>(ys);
  }
#endif
  *xi = xs;
  *yi = ys;
  *fx = x - static_cast<S>(xs);
  *fy = y - static_cast<S>(ys);
}

// Median (the element at n / 2 once sorted) of v[0..n), which is reordered.
template <typename T>
inline T MedianInPlace(T *v, size_t n) {
  std::nth_element(v, v + n / 2, v + n);
  return v[n / 2];
}

// Corner of two lines, each [Ex Ey nx ny] (a point on it and a normal): the line `li` is met by `lj`.
// *det is the determinant, near zero for parallel lines; the corner is meaningless then.
inline void LineCorner(const double li[4], const double lj[4], double *x, double *y, double *pDetection) {
  const double A00 = li[3], A01 = -lj[3];
  const double A10 = -li[2], A11 = lj[2];
  const double B0 = -li[0] + lj[0];
  const double B1 = -li[1] + lj[1];
  *pDetection = A00 * A11 - A10 * A01;
  const double W00 = A11 / *pDetection, W01 = -A01 / *pDetection;
  const double L0 = W00 * B0 + W01 * B1;
  *x = li[0] + L0 * A00;
  *y = li[1] + L0 * A10;
}

// Intersection of the line through (ax, ay) with direction (adx, ady) and the line through (bx, by) with
// direction (bdx, bdy); false when they are parallel (|cross| < 1e-9).
inline bool IntersectDirected(double ax, double ay, double Adx, double Ady, double bx, double by,
                              double Bdx, double Bdy, double *x, double *y) {
  const double CrossProduct = Adx * Bdy - Ady * Bdx;
  if (std::fabs(CrossProduct) < 1e-9) return false;
  const double t = ((bx - ax) * Bdy - (by - ay) * Bdx) / CrossProduct;
  *x = ax + t * Adx;
  *y = ay + t * Ady;
  return true;
}

// Projective map with row-major matrix h[0..7] and h22 as the last entry, applied to (x, y); *w is the
// denominator.
inline void ProjectHomography(const double *h, double h22, double x, double y, double *u, double *v, double *w) {
  *w = h[6] * x + h[7] * y + h22;
  *u = (h[0] * x + h[1] * y + h[2]) / *w;
  *v = (h[3] * x + h[4] * y + h[5]) / *w;
}

// The same for a full row-major 3x3 matrix.
inline void ProjectHomography(const double h[9], double x, double y, double *u, double *v) {
  double w;
  ProjectHomography(h, h[8], x, y, u, v, &w);
}

// Determinant of a row-major 3x3 matrix, by cofactors of the first row.
inline double Det3(const double a[9]) {
  const double c00 = a[4] * a[8] - a[5] * a[7], c01 = a[5] * a[6] - a[3] * a[8], c02 = a[3] * a[7] - a[4] * a[6];
  return a[0] * c00 + a[1] * c01 + a[2] * c02;
}

// The inverse of a row-major 3x3 matrix whose determinant is 1 / inv_det: the adjugate scaled by inv_det.
inline void Adjugate3(const double a[9], double inv_det, double Out[9]) {
  const double c00 = a[4] * a[8] - a[5] * a[7], c01 = a[5] * a[6] - a[3] * a[8], c02 = a[3] * a[7] - a[4] * a[6];
  Out[0] = c00 * inv_det;
  Out[1] = (a[2] * a[7] - a[1] * a[8]) * inv_det;
  Out[2] = (a[1] * a[5] - a[2] * a[4]) * inv_det;
  Out[3] = c01 * inv_det;
  Out[4] = (a[0] * a[8] - a[2] * a[6]) * inv_det;
  Out[5] = (a[2] * a[3] - a[0] * a[5]) * inv_det;
  Out[6] = c02 * inv_det;
  Out[7] = (a[1] * a[6] - a[0] * a[7]) * inv_det;
  Out[8] = (a[0] * a[4] - a[1] * a[3]) * inv_det;
}

// Solves A x = b for the leading n x n block of a (rows kStride apart) by Gaussian elimination with
// partial pivoting, destroying a and b; false if a pivot is below 1e-18.
template <int kStride>
bool SolveGauss(int n, double a[][kStride], double b[], double x[]) {
  for (int c = 0; c < n; ++c) {
    int Piv = c;
    for (int r = c + 1; r < n; ++r) {
      if (std::fabs(a[r][c]) > std::fabs(a[Piv][c])) Piv = r;
    }
    if (std::fabs(a[Piv][c]) < 1e-18) return false;
    if (Piv != c) {
      for (int k = 0; k < n; ++k) std::swap(a[c][k], a[Piv][k]);
      std::swap(b[c], b[Piv]);
    }
    for (int r = c + 1; r < n; ++r) {
      const double m = a[r][c] / a[c][c];
      if (m == 0.0) continue;
      for (int k = c; k < n; ++k) a[r][k] -= m * a[c][k];
      b[r] -= m * b[c];
    }
  }
  for (int r = n - 1; r >= 0; --r) {
    double s = b[r];
    for (int k = r + 1; k < n; ++k) s -= a[r][k] * x[k];
    x[r] = s / a[r][r];
  }
  return true;
}

// Andrew's monotone chain over points p[0..n) already sorted by (x, y) and unique, n >= 3: writes the hull,
// counter-clockwise, to h (room for 2 n points) and returns its size. cross(o, a, b) is positive for a left turn.
template <typename P, typename Cross>
size_t MonotoneChain(const P *p, size_t n, P *h, Cross CrossProduct) {
  size_t k = 0;
  for (size_t i = 0; i < n; ++i) {
    while (k >= 2 && CrossProduct(h[k - 2], h[k - 1], p[i]) <= 0) --k;
    h[k++] = p[i];
  }
  for (size_t i = n - 1, Lower = k + 1; i-- > 0;) {
    while (k >= Lower && CrossProduct(h[k - 2], h[k - 1], p[i]) <= 0) --k;
    h[k++] = p[i];
  }
  return k - 1;
}

// Mean of the four side lengths of the quad p (corners in order). The hypot of the element type is used, so
// float corners give float side lengths.
template <typename T>
inline double MeanSide(const T p[4][2]) {
  double Side = 0;
  for (int k = 0; k < 4; ++k) Side += 0.25 * std::hypot(p[(k + 1) & 3][0] - p[k][0], p[(k + 1) & 3][1] - p[k][1]);
  return Side;
}

// Shortest side length of the quad p.
template <typename T>
inline double MinSide(const T p[4][2]) {
  double Side = 1e30;
  for (int k = 0; k < 4; ++k) {
    const double dx = p[(k + 1) & 3][0] - p[k][0];
    const double dy = p[(k + 1) & 3][1] - p[k][1];
    Side = std::min(Side, std::hypot(dx, dy));
  }
  return Side;
}

// Mean of the four corners.
template <typename T>
inline void QuadCentre(const T p[4][2], double *cx, double *cy) {
  *cx = 0;
  *cy = 0;
  for (int k = 0; k < 4; ++k) {
    *cx += 0.25 * p[k][0];
    *cy += 0.25 * p[k][1];
  }
}

// Axis-aligned bounding box of the four corners.
struct Bounds {
  double Xlo, Ylo, Xhi, Yhi;
};
template <typename T>
inline Bounds QuadBounds(const T p[4][2]) {
  Bounds b{1e30, 1e30, -1e30, -1e30};
  for (int k = 0; k < 4; ++k) {
    b.Xlo = std::min(b.Xlo, static_cast<double>(p[k][0]));
    b.Xhi = std::max(b.Xhi, static_cast<double>(p[k][0]));
    b.Ylo = std::min(b.Ylo, static_cast<double>(p[k][1]));
    b.Yhi = std::max(b.Yhi, static_cast<double>(p[k][1]));
  }
  return b;
}

}  // namespace vkat::geom
