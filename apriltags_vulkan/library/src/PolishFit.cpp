#include "vkapriltag/PolishFit.h"

#include "vkapriltag/common/Options.h"

#include "Geometry.h"
#include "PackLanes.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#include <emmintrin.h>
#elif defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif
#include <vector>

namespace apriltag_vulkan {
namespace {

constexpr int kMaxCells = 16;        // widest supported grid
constexpr int kPad = kMaxCells + 2;  // class grid with one outside row and column on each side
constexpr int kMaxC = 8;             // columns (or rows) one pixel's frozen window may hold
constexpr int kMaxJ = 11;            // homography plus up to three blur parameters
constexpr int kMotionPixels = 800;  // working-set size of the motion-blur search
constexpr int kMaxT = 16;           // all parameters: geometry, blur, three levels, two slopes
constexpr int kBlock = 256;         // pixels evaluated at a time, so that their columns stay in the L1 cache

unsigned DevFlags() {
  static const unsigned v = static_cast<unsigned>(
      Options::FromEnvironment().ULong("APRILTAG_VK_POLISH_DEV").value_or(0ul));
  return v;
}

int MaxPixels() {
  static const int v = Options::FromEnvironment().Int("APRILTAG_VK_POLISH_N", 8000);
  return v;
}

struct Knobs {
  double blur_extra, win_mult, min_win, smax_mult, tol, iters, reach;
  Knobs() {
    const Options env = Options::FromEnvironment();
    blur_extra = env.Float("APRILTAG_VK_POLISH_BLUREXTRA", 2.0);
    win_mult = env.Float("APRILTAG_VK_POLISH_WINMULT", 0.8);
    min_win = env.Float("APRILTAG_VK_POLISH_MINWIN", 0.5);
    smax_mult = env.Float("APRILTAG_VK_POLISH_SMAXM", 1.3);
    tol = env.Float("APRILTAG_VK_POLISH_TOL", 0.004);
    iters = env.Float("APRILTAG_VK_POLISH_ITERS", 4);
    reach = env.Float("APRILTAG_VK_POLISH_REACH", 1.6);
  }
};
const Knobs kKnobs;

#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
using V4 = __m128;
inline V4 VSet(float a) { return _mm_set1_ps(a); }
inline V4 VLoad(const float *p) { return _mm_loadu_ps(p); }
inline void VStore(float *p, V4 v) { _mm_storeu_ps(p, v); }
inline V4 VAdd(V4 a, V4 b) { return _mm_add_ps(a, b); }
inline V4 VSub(V4 a, V4 b) { return _mm_sub_ps(a, b); }
inline V4 VMul(V4 a, V4 b) { return _mm_mul_ps(a, b); }
inline V4 VDiv(V4 a, V4 b) { return _mm_div_ps(a, b); }
inline V4 VMin(V4 a, V4 b) { return _mm_min_ps(a, b); }
inline V4 VMax(V4 a, V4 b) { return _mm_max_ps(a, b); }
inline V4 VSqrt(V4 a) { return _mm_sqrt_ps(a); }
inline V4 VMulAdd(V4 acc, V4 a, V4 b) { return _mm_add_ps(acc, _mm_mul_ps(a, b)); }
// Comparisons give masks of all ones or zeros per lane.
inline V4 VGe(V4 a, V4 b) { return _mm_cmpge_ps(a, b); }
inline V4 VAnd(V4 a, V4 b) { return _mm_and_ps(a, b); }
inline V4 VOr(V4 a, V4 b) { return _mm_or_ps(a, b); }
inline V4 VAndNot(V4 mask, V4 a) { return _mm_andnot_ps(mask, a); }  // a where the mask is clear, else 0
inline int VBits(V4 mask) { return _mm_movemask_ps(mask); }
inline V4 VTrunc(V4 a) { return _mm_cvtepi32_ps(_mm_cvttps_epi32(a)); }
inline void VStoreInt(int *p, V4 a) { _mm_storeu_si128(reinterpret_cast<__m128i *>(p), _mm_cvttps_epi32(a)); }
inline void VTranspose(V4 *a, V4 *b, V4 *c, V4 *d) { _MM_TRANSPOSE4_PS(*a, *b, *c, *d); }
#elif defined(__aarch64__) || defined(_M_ARM64)
using V4 = float32x4_t;
inline V4 VSet(float a) { return vdupq_n_f32(a); }
inline V4 VLoad(const float *p) { return vld1q_f32(p); }
inline void VStore(float *p, V4 v) { vst1q_f32(p, v); }
inline V4 VAdd(V4 a, V4 b) { return vaddq_f32(a, b); }
inline V4 VSub(V4 a, V4 b) { return vsubq_f32(a, b); }
inline V4 VMul(V4 a, V4 b) { return vmulq_f32(a, b); }
inline V4 VDiv(V4 a, V4 b) { return vdivq_f32(a, b); }
inline V4 VMin(V4 a, V4 b) { return vminq_f32(a, b); }
inline V4 VMax(V4 a, V4 b) { return vmaxq_f32(a, b); }
inline V4 VSqrt(V4 a) { return vsqrtq_f32(a); }
inline V4 VMulAdd(V4 acc, V4 a, V4 b) { return vfmaq_f32(acc, a, b); }
// Comparisons give masks of all ones or zeros per lane.
inline V4 VGe(V4 a, V4 b) { return vreinterpretq_f32_u32(vcgeq_f32(a, b)); }
inline V4 VAnd(V4 a, V4 b) { return vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(a), vreinterpretq_u32_f32(b))); }
inline V4 VOr(V4 a, V4 b) { return vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(a), vreinterpretq_u32_f32(b))); }
// a where the mask is clear, else 0
inline V4 VAndNot(V4 mask, V4 a) { return vreinterpretq_f32_u32(vbicq_u32(vreinterpretq_u32_f32(a), vreinterpretq_u32_f32(mask))); }
inline int VBits(V4 mask) {
  static const uint32_t kBit[4] = {1, 2, 4, 8};
  return static_cast<int>(vaddvq_u32(vandq_u32(vreinterpretq_u32_f32(mask), vld1q_u32(kBit))));
}
inline V4 VTrunc(V4 a) { return vrndq_f32(a); }
inline void VStoreInt(int *p, V4 a) { vst1q_s32(p, vcvtq_s32_f32(a)); }
inline void VTranspose(V4 *a, V4 *b, V4 *c, V4 *d) {
  const float32x4x2_t ab = vtrnq_f32(*a, *b), cd = vtrnq_f32(*c, *d);
  *a = vcombine_f32(vget_low_f32(ab.val[0]), vget_low_f32(cd.val[0]));
  *b = vcombine_f32(vget_low_f32(ab.val[1]), vget_low_f32(cd.val[1]));
  *c = vcombine_f32(vget_high_f32(ab.val[0]), vget_high_f32(cd.val[0]));
  *d = vcombine_f32(vget_high_f32(ab.val[1]), vget_high_f32(cd.val[1]));
}
#else
struct V4 {
  float v[4];
};
template <typename F>
inline V4 VEach(F f) { return V4{{f(0), f(1), f(2), f(3)}}; }
inline float MaskOf(bool b) { return std::bit_cast<float>(b ? 0xFFFFFFFFu : 0u); }
inline uint32_t BitsOf(float f) { return std::bit_cast<uint32_t>(f); }
inline V4 VSet(float a) { return V4{{a, a, a, a}}; }
inline V4 VLoad(const float *p) { return V4{{p[0], p[1], p[2], p[3]}}; }
inline void VStore(float *p, V4 v) { std::copy(v.v, v.v + 4, p); }
inline V4 VAdd(V4 a, V4 b) { return VEach([&](int l) { return a.v[l] + b.v[l]; }); }
inline V4 VSub(V4 a, V4 b) { return VEach([&](int l) { return a.v[l] - b.v[l]; }); }
inline V4 VMul(V4 a, V4 b) { return VEach([&](int l) { return a.v[l] * b.v[l]; }); }
inline V4 VDiv(V4 a, V4 b) { return VEach([&](int l) { return a.v[l] / b.v[l]; }); }
inline V4 VMin(V4 a, V4 b) { return VEach([&](int l) { return a.v[l] < b.v[l] ? a.v[l] : b.v[l]; }); }
inline V4 VMax(V4 a, V4 b) { return VEach([&](int l) { return a.v[l] > b.v[l] ? a.v[l] : b.v[l]; }); }
inline V4 VSqrt(V4 a) { return VEach([&](int l) { return std::sqrt(a.v[l]); }); }
inline V4 VMulAdd(V4 acc, V4 a, V4 b) { return VEach([&](int l) { return acc.v[l] + a.v[l] * b.v[l]; }); }
// Comparisons give masks of all ones or zeros per lane.
inline V4 VGe(V4 a, V4 b) { return VEach([&](int l) { return MaskOf(a.v[l] >= b.v[l]); }); }
inline V4 VAnd(V4 a, V4 b) { return VEach([&](int l) { return std::bit_cast<float>(BitsOf(a.v[l]) & BitsOf(b.v[l])); }); }
inline V4 VOr(V4 a, V4 b) { return VEach([&](int l) { return std::bit_cast<float>(BitsOf(a.v[l]) | BitsOf(b.v[l])); }); }
// a where the mask is clear, else 0
inline V4 VAndNot(V4 mask, V4 a) {
  return VEach([&](int l) { return std::bit_cast<float>(~BitsOf(mask.v[l]) & BitsOf(a.v[l])); });
}
inline int VBits(V4 mask) {
  int bits = 0;
  for (int l = 0; l < 4; ++l) bits |= static_cast<int>(BitsOf(mask.v[l]) >> 31) << l;
  return bits;
}
inline V4 VTrunc(V4 a) { return VEach([&](int l) { return static_cast<float>(static_cast<int>(a.v[l])); }); }
inline void VStoreInt(int *p, V4 a) {
  for (int l = 0; l < 4; ++l) p[l] = static_cast<int>(a.v[l]);
}
inline void VTranspose(V4 *a, V4 *b, V4 *c, V4 *d) {
  const V4 m[4] = {*a, *b, *c, *d};
  V4 *const out[4] = {a, b, c, d};
  for (int i = 0; i < 4; ++i) *out[i] = VEach([&](int l) { return m[l].v[i]; });
}
#endif

inline V4 VRecip(V4 a) { return VDiv(VSet(1.0f), a); }
#if defined(__aarch64__) || defined(_M_ARM64)
// acc + a * b[k] and acc + a * b.
template <int k>
inline V4 VMulAddLane(V4 acc, V4 a, V4 b) { return vfmaq_laneq_f32(acc, a, b, k); }
inline V4 VMulAddN(V4 acc, V4 a, float b) { return vfmaq_n_f32(acc, a, b); }
#else
template <int k>
inline V4 VMulAddLane(V4 acc, V4 a, V4 b) {
#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
  return VMulAdd(acc, a, _mm_shuffle_ps(b, b, k * 0x55));
#else
  return VMulAdd(acc, a, VSet(b.v[k]));
#endif
}
inline V4 VMulAddN(V4 acc, V4 a, float b) { return VMulAdd(acc, a, VSet(b)); }
#endif

// Stores the lanes chosen by `bits` side by side; writes all four places.
inline void VPackStore(float *to, V4 v, int bits) {
#if defined(__aarch64__) || defined(_M_ARM64)
  vst1q_f32(to, vreinterpretq_f32_u8(vqtbl1q_u8(vreinterpretq_u8_f32(v), vld1q_u8(kPack.order[bits]))));
#else
  float lanes[4];
  VStore(lanes, v);
  for (int l = 0; l < 4; ++l) {
    *to = lanes[l];
    to += (bits >> l) & 1;
  }
#endif
}

// Whether a mask is set in every lane.
#if defined(__aarch64__) || defined(_M_ARM64)
inline bool VAll(V4 mask) { return vminvq_u32(vreinterpretq_u32_f32(mask)) != 0; }
#else
inline bool VAll(V4 mask) { return VBits(mask) == 15; }
#endif

inline double VSum(V4 v) {
  float t[4];
  VStore(t, v);
  return (static_cast<double>(t[0]) + t[1]) + (static_cast<double>(t[2]) + t[3]);
}
// The sums over the lanes of four vectors.
inline V4 VSum4(V4 a, V4 b, V4 c, V4 d) {
  VTranspose(&a, &b, &c, &d);
  return VAdd(VAdd(a, b), VAdd(c, d));
}
inline V4 VSelect(V4 mask, V4 a, V4 b) { return VOr(VAnd(mask, a), VAndNot(mask, b)); }
// The floor for values above -60, as a float; lower values give -60.
#if defined(__aarch64__) || defined(_M_ARM64)
inline V4 VFloor(V4 a) { return vrndmq_f32(VMax(a, VSet(-60.0f))); }
#else
inline V4 VFloor(V4 a) { return VSub(VTrunc(VAdd(VMax(a, VSet(-60.0f)), VSet(64.0f))), VSet(64.0f)); }
#endif

// The standard normal distribution and density at z, clamped to [-4, 4]: Abramowitz and Stegun 26.2.17, with
// exp(-z^2 / 2) as the 16th power of a sixth-order series.
inline void Normal(V4 z, V4 *cdf, V4 *pdf) {
  z = VMin(VMax(z, VSet(-4.0f)), VSet(4.0f));
  const V4 h = VMul(VMul(z, z), VSet(-1.0f / 32.0f));
  V4 e = VMulAdd(VSet(1.0f / 120.0f), h, VSet(1.0f / 720.0f));
  e = VMulAdd(VSet(1.0f / 24.0f), h, e);
  e = VMulAdd(VSet(1.0f / 6.0f), h, e);
  e = VMulAdd(VSet(0.5f), h, e);
  e = VMulAdd(VSet(1.0f), h, e);
  e = VMulAdd(VSet(1.0f), h, e);
  for (int k = 0; k < 4; ++k) e = VMul(e, e);
  const V4 p = VMul(e, VSet(0.3989422804f));
  const V4 az = VMax(z, VSub(VSet(0.0f), z));
  const V4 t = VRecip(VMulAdd(VSet(1.0f), az, VSet(0.2316419f)));
  V4 q = VMulAdd(VSet(-1.821255978f), t, VSet(1.330274429f));
  q = VMulAdd(VSet(1.781477937f), t, q);
  q = VMulAdd(VSet(-0.356563782f), t, q);
  q = VMulAdd(VSet(0.319381530f), t, q);
  q = VMul(VMul(q, t), p);
  *cdf = VSelect(VGe(z, VSet(0.0f)), VSub(VSet(1.0f), q), q);
  *pdf = p;
}

// The standard normal distribution and density, tabulated over [-4, 4].
struct NormalTable {
  static constexpr int kSteps = 32;
  static constexpr int kN = 8 * kSteps + 2;
  float cdf[kN], pdf[kN];
  NormalTable() {
    for (int i = 0; i < kN; ++i) {
      const double z = -4.0 + static_cast<double>(i) / kSteps;
      const double c = 0.5 * std::erfc(-z / std::sqrt(2.0));
      const double p = std::exp(-0.5 * z * z) / std::sqrt(2.0 * 3.14159265358979323846);
      cdf[i] = static_cast<float>(c);
      pdf[i] = static_cast<float>(p);
    }
  }
};
const NormalTable kNormal;

inline void Lut(float z, float *cdf, float *pdf) {
  float t = (z + 4.0f) * NormalTable::kSteps;
  t = std::min(std::max(t, 0.0f), 8.0f * NormalTable::kSteps - 0.001f);
  const int i = static_cast<int>(t);
  const float f = t - static_cast<float>(i);
  *cdf = kNormal.cdf[i] + f * (kNormal.cdf[i + 1] - kNormal.cdf[i]);
  *pdf = kNormal.pdf[i] + f * (kNormal.pdf[i + 1] - kNormal.pdf[i]);
}

// The cell boundaries lo + 1, lo + 2, ... of one axis seen from four positions u with blur width s: the share of the blur
// below each, and its derivatives with respect to u and s.
struct Boundaries {
  V4 share[kMaxC], du[kMaxC], ds[kMaxC];
};

template <bool Deriv>
inline void BoundaryEval(V4 u, float s, int lo, int count, Boundaries *b) {
  const V4 zero = VSet(0.0f), one = VSet(1.0f);
  const V4 inv_s = VSet(1.0f / s), minus = VSet(-1.0f / s);
  for (int t = 0; t < count; ++t) {
    const V4 z = VMul(VSub(VSet(static_cast<float>(lo + t + 1)), u), inv_s);
    if (VAll(VGe(VMax(z, VSub(zero, z)), VSet(4.0f)))) {
      b->share[t] = VAnd(VGe(z, zero), one);  // the boundary is out of reach of all four
      b->du[t] = b->ds[t] = zero;
      continue;
    }
    V4 pdf;
    Normal(z, &b->share[t], &pdf);
    if (Deriv) {
      b->du[t] = VMul(pdf, minus);
      b->ds[t] = VMul(b->du[t], z);
    }
  }
}

inline int FloorI(float x) { return static_cast<int>(std::max(x, -60.0f) + 64.0f) - 64; }

struct Fit {
  int width = 0;
  uint8_t cls[kPad][kPad];  // [row + 1][column + 1]: 0 black, 1 white, 2 outside, 3 unknown
  double cx = 0, cy = 0, scale = 1;
  int n = 0;
  // The pixels in order of their groups, each up to its end: windows whose classes change along u only, along v only,
  // at one boundary on both axes (all three: PlainModel), and the rest up to n (ModelPass).
  int group_end[3] = {0, 0, 0};
  std::vector<float> x, y, obs, u0, v0, gu, gv;
  std::vector<float> bu, bv;    // plain pixels: the boundary's position on each axis
  std::vector<uint8_t> corner;  // plain pixels: the classes of the window's four cells, two bits each
  std::vector<int8_t> i0, j0;
  std::vector<uint8_t> nu, nv;
  std::vector<float> A, B, C;  // black (plus half the unknown), white (plus half the unknown), outside coverage
  void Clear() {
    n = 0;
    std::fill(group_end, group_end + 3, 0);
    x.clear();
    y.clear();
    obs.clear();
    u0.clear();
    v0.clear();
    gu.clear();
    gv.clear();
    i0.clear();
    j0.clear();
    nu.clear();
    nv.clear();
  }
};

inline int ClassOf(const Fit &f, int row, int col) { return f.cls[row + 1][col + 1]; }

struct Mapping {
  double g[8];  // normalised pixel -> cell: u = (g0 x + g1 y + g2) / w, v = (g3 x + g4 y + g5) / w, w = g6 x + g7 y + 1
};

inline void Project(const Mapping &m, double x, double y, double *u, double *v, double *w) {
  geom::ProjectHomography(m.g, 1.0, x, y, u, v, w);
}

bool Invert3(const double a[9], double out[9]) {
  const double det = geom::Det3(a);
  if (std::fabs(det) < 1e-300) return false;
  geom::Adjugate3(a, 1.0 / det, out);
  return true;
}

// The cell-to-normalised-pixel matrix of a mapping (the inverse of g, with g22 = 1).
bool CellToNormalised(const Mapping &m, double out[9]) {
  const double a[9] = {m.g[0], m.g[1], m.g[2], m.g[3], m.g[4], m.g[5], m.g[6], m.g[7], 1.0};
  return Invert3(a, out);
}

void CellCorners(const Mapping &m, int width, double xy[4][2]) {
  double inv[9];
  CellToNormalised(m, inv);
  const double cu[4] = {0, static_cast<double>(width), static_cast<double>(width), 0};
  const double cv[4] = {0, 0, static_cast<double>(width), static_cast<double>(width)};
  for (int k = 0; k < 4; ++k) {
    geom::ProjectHomography(inv, cu[k], cv[k], &xy[k][0], &xy[k][1]);
  }
}

struct Params {
  Mapping map;
  bool box = false;  // motion model: s[0] blur, (s[1], s[2]) blur segment in pixels
  int taps = 5;
  // Gaussian model: s[0], s[1] are the blur standard deviations along the cell axes. Box model:
  // s[0] is the blur standard deviation and s[1], s[2] the motion blur extent along each axis.
  double s[3] = {1, 1, 0};
  double lev[3] = {20, 235, 235};  // black, white, outside
  double lx = 0, ly = 0;           // relative illumination slope per normalised pixel
  double smax = 8;                 // upper bound of the Gaussian blur widths
};

// Local scale of the mapping at a normalised pixel: cells per pixel along u and v.
inline void LocalScale(const Mapping &m, double x, double y, double scale, double *u, double *v, double *gu, double *gv) {
  double w;
  Project(m, x, y, u, v, &w);
  const double iw = 1.0 / w;
  const double gux = (m.g[0] - *u * m.g[6]) * iw, guy = (m.g[1] - *u * m.g[7]) * iw;
  const double gvx = (m.g[3] - *v * m.g[6]) * iw, gvy = (m.g[4] - *v * m.g[7]) * iw;
  *gu = std::sqrt(gux * gux + guy * guy) / scale;
  *gv = std::sqrt(gvx * gvx + gvy * gvy) / scale;
}

// The bounding box of the tag in the image, its largest cell-per-pixel scale and the lattice step that
// keeps the working set under `limit` pixels.
struct BoxInfo {
  int x0 = 0, y0 = 0, x1 = -1, y1 = -1;
  double gmax = 0;
  double area = 0;
  int thin = 1;
};

void ComputeBox(const Fit &f, const Mapping &map, int limit, const Image *im, BoxInfo *b) {
  const int W = f.width;
  double inv[9];
  CellToNormalised(map, inv);
  double minx = 1e30, miny = 1e30, maxx = -1e30, maxy = -1e30;
  const double ext = 0.8;
  const double cu[4] = {-ext, W + ext, W + ext, -ext}, cv[4] = {-ext, -ext, W + ext, W + ext};
  double gmax = 0;
  for (int k = 0; k < 4; ++k) {
    double nx, ny;
    geom::ProjectHomography(inv, cu[k], cv[k], &nx, &ny);
    const double x = nx * f.scale + f.cx;
    const double y = ny * f.scale + f.cy;
    minx = std::min(minx, x);
    maxx = std::max(maxx, x);
    miny = std::min(miny, y);
    maxy = std::max(maxy, y);
    double u, v, gu, gv;
    LocalScale(map, nx, ny, f.scale, &u, &v, &gu, &gv);
    gmax = std::max(gmax, std::max(gu, gv));
  }
  b->x0 = std::max(0, static_cast<int>(std::floor(minx)));
  b->x1 = std::min(im->width - 1, static_cast<int>(std::ceil(maxx)));
  b->y0 = std::max(0, static_cast<int>(std::floor(miny)));
  b->y1 = std::min(im->height - 1, static_cast<int>(std::ceil(maxy)));
  b->gmax = gmax;
  b->area = static_cast<double>(std::max(0, b->x1 - b->x0 + 1)) * std::max(0, b->y1 - b->y0 + 1);
  b->thin = std::max(1, static_cast<int>(0.45 * b->area / std::max(limit, 1)));
}

// A sparse sample of pixels beside the class-changing cell edges, for the blur scan.
void BuildScan(Fit *scan, const Fit &f, const Mapping &map, double cell_px, const Image *im) {
  const int W = f.width;
  scan->Clear();
  // Where the samples lie, in cells.
  constexpr int kMost = 4 * (kMaxCells + 1) * kMaxCells + 4;
  thread_local float cell_u[kMost], cell_v[kMost];
  const float inv_cell = static_cast<float>(1.0 / cell_px);
  const float offset[4] = {-4.2f * inv_cell, 1.4f * inv_cell, -1.4f * inv_cell, 4.2f * inv_cell};
  int count = 0;
  for (int axis = 0; axis < 2; ++axis) {
    for (int line = 0; line <= W; ++line) {
      for (int pos = 0; pos < W; ++pos) {
        // Class on the low and high side of the unit edge at `line` beside position pos.
        const int lo = axis == 0 ? f.cls[pos + 1][line] : f.cls[line][pos + 1];
        const int hi = axis == 0 ? f.cls[pos + 1][line + 1] : f.cls[line + 1][pos + 1];
        if (lo == hi || lo == 3 || hi == 3) continue;
        for (int along = 0; along < 2; ++along, ++count) {
          const float a = static_cast<float>(pos) + (along == 0 ? 0.3f : 0.7f), d = static_cast<float>(line) + offset[count & 3];
          cell_u[count] = axis == 0 ? d : a;
          cell_v[count] = axis == 0 ? a : d;
        }
      }
    }
  }
  for (int k = count; k < count + 4; ++k) cell_u[k] = cell_v[k] = 0;
  const size_t room = static_cast<size_t>(count) + 8;  // read and written in fours
  for (auto *v : {&scan->x, &scan->y, &scan->obs, &scan->u0, &scan->v0, &scan->gu, &scan->gv, &scan->bu, &scan->bv}) v->resize(room);
  scan->corner.resize(room);

  double inv[9];
  CellToNormalised(map, inv);
  V4 to_pixel[9], g[8];
  for (int k = 0; k < 9; ++k) to_pixel[k] = VSet(static_cast<float>(inv[k]));
  for (int k = 0; k < 8; ++k) g[k] = VSet(static_cast<float>(map.g[k]));
  const V4 one = VSet(1.0f), half = VSet(0.5f), zero = VSet(0.0f), scale = VSet(static_cast<float>(f.scale));
  const V4 inv_scale = VSet(static_cast<float>(1.0 / f.scale)), cx = VSet(static_cast<float>(f.cx)), cy = VSet(static_cast<float>(f.cy));
  const V4 width = VSet(static_cast<float>(im->width)), height = VSet(static_cast<float>(im->height)), under_one = VSet(0.999f);
  int n = 0;
  for (int first = 0; first < count; first += 4) {
    const V4 u = VLoad(cell_u + first), v = VLoad(cell_v + first);
    const V4 iz = VDiv(one, VMulAdd(VMulAdd(to_pixel[8], to_pixel[6], u), to_pixel[7], v));
    const V4 X = VMulAdd(cx, VMul(VMulAdd(VMulAdd(to_pixel[2], to_pixel[0], u), to_pixel[1], v), iz), scale);
    const V4 Y = VMulAdd(cy, VMul(VMulAdd(VMulAdd(to_pixel[5], to_pixel[3], u), to_pixel[4], v), iz), scale);
    int bits = VBits(VAnd(VAnd(VGe(X, zero), VGe(Y, zero)), VAnd(VGe(width, VAdd(X, under_one)), VGe(height, VAdd(Y, under_one)))));
    if (count - first < 4) bits &= (1 << (count - first)) - 1;
    if (bits == 0) continue;
    // The model at the pixel's centre.
    const V4 px = VTrunc(X), py = VTrunc(Y);
    const V4 x = VMul(VSub(VAdd(px, half), cx), inv_scale), y = VMul(VSub(VAdd(py, half), cy), inv_scale);
    const V4 iw = VDiv(one, VMulAdd(VMulAdd(one, g[6], x), g[7], y));
    const V4 pu = VMul(VMulAdd(VMulAdd(g[2], g[0], x), g[1], y), iw), pv = VMul(VMulAdd(VMulAdd(g[5], g[3], x), g[4], y), iw);
    const V4 gux = VSub(g[0], VMul(pu, g[6])), guy = VSub(g[1], VMul(pu, g[7])), gvx = VSub(g[3], VMul(pv, g[6])), gvy = VSub(g[4], VMul(pv, g[7]));
    const V4 per_pixel = VMul(iw, inv_scale);
    float lanes[8][4];
    VStore(lanes[0], x);
    VStore(lanes[1], y);
    VStore(lanes[2], pu);
    VStore(lanes[3], pv);
    VStore(lanes[4], VMul(VSqrt(VMulAdd(VMul(gux, gux), guy, guy)), per_pixel));
    VStore(lanes[5], VMul(VSqrt(VMulAdd(VMul(gvx, gvx), gvy, gvy)), per_pixel));
    VStore(lanes[6], px);
    VStore(lanes[7], py);
    for (int l = 0; l < 4; ++l) {
      if (((bits >> l) & 1) == 0) continue;
      scan->x[n] = lanes[0][l];
      scan->y[n] = lanes[1][l];
      scan->u0[n] = lanes[2][l];
      scan->v0[n] = lanes[3][l];
      scan->gu[n] = lanes[4][l];
      scan->gv[n] = lanes[5][l];
      scan->obs[n++] = static_cast<float>(im->data[static_cast<size_t>(lanes[7][l]) * im->stride + static_cast<size_t>(lanes[6][l])]);
    }
  }
  scan->n = n;
  scan->width = W;
  std::copy(&f.cls[0][0], &f.cls[0][0] + kPad * kPad, &scan->cls[0][0]);
  scan->cx = f.cx;
  scan->cy = f.cy;
  scan->scale = f.scale;
}

// What the classes at the four corners of a window say: whether it holds more than one and no unknown one, and the
// pixel's group (Fit::group_end).
struct ClassTable {
  bool mixed[256];
  uint8_t group[256];
  ClassTable() {
    for (int code = 0; code < 256; ++code) {
      mixed[code] = code != (code & 3) * 0x55 && (code & (code >> 1) & 0x55) == 0;
      group[code] = ((code ^ (code >> 4)) & 0x0F) == 0 ? 0 : ((code ^ (code >> 2)) & 0x33) == 0 ? 1 : 2;
    }
  }
};
const ClassTable kClasses;

// The working set directly: pixels whose window (half_window_px) touches more than one known cell class and no
// unknown cell, on the lattice of `box.thin`, with the cell window of each pixel frozen for reach_px.
void BuildFit(Fit *f, const Mapping &map, double half_window_px, double reach_px, const BoxInfo &box, const Image *im) {
  const int W = f->width;
  f->n = 0;
  if (box.x1 < box.x0 || box.y1 < box.y0) return;
  const float g0 = static_cast<float>(map.g[0]), g1 = static_cast<float>(map.g[1]), g2 = static_cast<float>(map.g[2]);
  const float g3 = static_cast<float>(map.g[3]), g4 = static_cast<float>(map.g[4]), g5 = static_cast<float>(map.g[5]);
  const float g6 = static_cast<float>(map.g[6]), g7 = static_cast<float>(map.g[7]);
  const float inv_scale = static_cast<float>(1.0 / f->scale);
  const float hw = static_cast<float>(half_window_px);
  const float reach = static_cast<float>(reach_px);
  const float rmax = hw * static_cast<float>(box.gmax) * 1.02f;
  const float ext = 0.8f, lim = static_cast<float>(W) + ext;
  const float cxf = static_cast<float>(f->cx), cyf = static_cast<float>(f->cy);
  const int k = box.thin;
  const int lr = std::max(1, static_cast<int>(std::lround(k * 0.382)));
  const int x0 = box.x0, x1 = box.x1;
  const int width = (x1 - x0) / k + 2;
  const size_t cap = static_cast<size_t>(box.y1 - box.y0 + 1) * static_cast<size_t>(width) + 4;  // read in fours
  const auto grow = [cap](auto &v) {
    if (v.size() < cap) v.resize(cap);
  };
  grow(f->x);
  grow(f->y);
  grow(f->obs);
  grow(f->u0);
  grow(f->v0);
  grow(f->gu);
  grow(f->gv);
  grow(f->i0);
  grow(f->j0);
  grow(f->nu);
  grow(f->nv);
  grow(f->A);
  grow(f->B);
  grow(f->C);
  grow(f->bu);
  grow(f->bv);
  grow(f->corner);
  // Pixels near a boundary, in image order, and what the second pass finds out about them.
  struct Candidate {
    float gu, gv, bu, bv;
    int8_t lo[2], hi[2];
    uint8_t corner;
  };
  thread_local std::vector<float> cx, cy, cobs, cu, cv, ciw, ccol;
  thread_local std::vector<Candidate> found;
  thread_local std::vector<int> member[4];  // the kept candidates of each group
  for (auto *v : {&cx, &cy, &cobs, &cu, &cv, &ciw, &ccol}) grow(*v);
  grow(found);
  for (auto &group : member) grow(group);
  int candidates = 0;
  const V4 vext = VSet(-ext), vlim = VSet(lim), vr = VSet(rmax), vhw = VSet(hw), vreach = VSet(reach);
  const V4 low = VSet(-1.0f), high = VSet(static_cast<float>(W)), vis = VSet(inv_scale);
  const V4 vg0 = VSet(g0), vg1 = VSet(g1), vg3 = VSet(g3), vg4 = VSet(g4), vg6 = VSet(g6), vg7 = VSet(g7);
  static const float kLane[4] = {0, 1, 2, 3};
  const V4 lane = VLoad(kLane);
  // The classes at the corners of a window that starts at cell (i, j) and is one or two cells wide and high.
  uint8_t corners[2][2][kPad][kPad];
  for (int dv = 0; dv < 2; ++dv) {
    for (int du = 0; du < 2; ++du) {
      for (int j = 0; j < W + 2; ++j) {
        for (int i = 0; i < W + 2; ++i) {
          const int je = std::min(j + dv, W + 1), ie = std::min(i + du, W + 1);
          corners[dv][du][j][i] =
              static_cast<uint8_t>(f->cls[j][i] | f->cls[j][ie] << 2 | f->cls[je][i] << 4 | f->cls[je][ie] << 6);
        }
      }
    }
  }
  const V4 clear = VSet(1.0f - 2.0f * rmax);
  const double cell_lo = -ext, cell_hi = lim;
  for (int py = box.y0; py <= box.y1; ++py) {
    const uint8_t *row = im->data + static_cast<size_t>(py) * im->stride;
    const float y = (static_cast<float>(py) + 0.5f - cyf) * inv_scale;
    const V4 a0 = VSet(g1 * y + g2), b0 = VSet(g4 * y + g5), c0 = VSet(g7 * y + 1.0f);
    const int off = ((-(py * lr)) % k + k) % k;
    const int xfirst = x0 + (((off - x0) % k) + k) % k;
    if (xfirst > x1) continue;
    // The row's part inside the four lines u, v = -ext and u, v = lim, with a pixel to spare; `inside` is exact.
    double from = -1e9, to = 1e9;
    const double yd = y, wd = map.g[7] * yd + 1.0;
    for (int side = 0; side < 4; ++side) {
      const double *line = side < 2 ? map.g : map.g + 3;
      const double sign = (side & 1) == 0 ? 1.0 : -1.0, bound = (side & 1) == 0 ? cell_lo : cell_hi;
      const double at0 = sign * (line[1] * yd + line[2] - bound * wd), slope = sign * (line[0] - bound * map.g[6]);
      if (slope > 1e-9) from = std::max(from, -at0 / slope);
      else if (slope < -1e-9) to = std::min(to, -at0 / slope);
    }
    const double step = k / f->scale, origin = (xfirst + 0.5 - f->cx) / f->scale;
    const int last = (x1 - xfirst) / k;
    const int start = static_cast<int>(std::clamp((from - origin) / step - 1.0, 0.0, last + 1.0));
    const int count = static_cast<int>(std::clamp((to - origin) / step + 2.0, 0.0, last + 1.0));
    const V4 xs = VSet((static_cast<float>(xfirst) + 0.5f - cxf) * inv_scale);
    const V4 xstep = VSet(static_cast<float>(k) * inv_scale);
    int at = candidates;
    for (int i = start; i < count; i += 4) {
      const V4 x = VMulAdd(xs, VAdd(VSet(static_cast<float>(i)), lane), xstep);
      const V4 iw = VRecip(VMulAdd(c0, vg6, x));
      const V4 u = VMul(VMulAdd(a0, vg0, x), iw), v = VMul(VMulAdd(b0, vg3, x), iw);
      const V4 inside = VAnd(VAnd(VGe(u, vext), VGe(vlim, u)), VAnd(VGe(v, vext), VGe(vlim, v)));
      // Whether the widest window lies within one cell on both axes.
      const V4 ul = VSub(u, vr), vl = VSub(v, vr);
      const V4 same = VAnd(VGe(clear, VSub(ul, VFloor(ul))), VGe(clear, VSub(vl, VFloor(vl))));
      int bits = VBits(VAndNot(same, inside));
      if (count - i < 4) bits &= (1 << (count - i)) - 1;
      const V4 column = VAdd(VSet(static_cast<float>(i)), lane);
      VPackStore(&cx[at], x, bits);
      VPackStore(&cu[at], u, bits);
      VPackStore(&cv[at], v, bits);
      VPackStore(&ciw[at], iw, bits);
      VPackStore(&ccol[at], column, bits);
      at += kPack.count[bits];
    }
    for (int c = candidates; c < at; ++c) {
      cy[c] = y;
      cobs[c] = static_cast<float>(row[xfirst + static_cast<int>(ccol[c]) * k]);
    }
    candidates = at;
  }

  int members[4] = {0, 0, 0, 0};
  for (int first = 0; first < candidates; first += 4) {
    const V4 u = VLoad(&cu[first]), v = VLoad(&cv[first]), iw = VLoad(&ciw[first]);
    const V4 gux = VMul(VSub(vg0, VMul(u, vg6)), iw), guy = VMul(VSub(vg1, VMul(u, vg7)), iw);
    const V4 gvx = VMul(VSub(vg3, VMul(v, vg6)), iw), gvy = VMul(VSub(vg4, VMul(v, vg7)), iw);
    const V4 gu = VMul(VSqrt(VMulAdd(VMul(gux, gux), guy, guy)), vis);
    const V4 gv = VMul(VSqrt(VMulAdd(VMul(gvx, gvx), gvy, gvy)), vis);
    const auto cells = [&](V4 pos, V4 radius, int *from, int *to) {
      VStoreInt(from, VMin(VMax(VFloor(VSub(pos, radius)), low), high));
      VStoreInt(to, VMin(VMax(VFloor(VAdd(pos, radius)), low), high));
    };
    int i0[4], i1[4], j0[4], j1[4], ulo[4], uhi[4], vlo[4], vhi[4];
    cells(u, VMul(vhw, gu), i0, i1);
    cells(v, VMul(vhw, gv), j0, j1);
    cells(u, VMul(vreach, gu), ulo, uhi);
    cells(v, VMul(vreach, gv), vlo, vhi);
    float fgu[4], fgv[4];
    VStore(fgu, gu);
    VStore(fgv, gv);
    const int lanes = std::min(candidates - first, 4);
    for (int l = 0; l < lanes; ++l) {
      Candidate &c = found[first + l];
      c.gu = fgu[l];
      c.gv = fgv[l];
      const int wide = i1[l] - i0[l], tall = j1[l] - j0[l];
      bool keep;
      if (wide <= 1 && tall <= 1) {
        keep = kClasses.mixed[corners[tall][wide][j0[l] + 1][i0[l] + 1]];
      } else {
        const int start = ClassOf(*f, j0[l], i0[l]);
        bool varies = false, unknown = false;
        for (int j = j0[l]; j <= j1[l]; ++j) {
          for (int ii = i0[l]; ii <= i1[l]; ++ii) {
            const int cl = ClassOf(*f, j, ii);
            varies |= cl != start;
            unknown |= cl == 3;
          }
        }
        keep = varies && !unknown;
      }
      int lo[2] = {ulo[l], vlo[l]}, hi[2] = {uhi[l], vhi[l]};
      const int du = hi[0] - lo[0], dv = hi[1] - lo[1];
      int group = 3;
      if (du <= 1 && dv <= 1) {
        // An axis without a boundary has the same cell on both sides of an arbitrary one.
        c.bu = static_cast<float>(lo[0] + 1);
        c.bv = static_cast<float>(lo[1] + 1);
        c.corner = corners[dv][du][lo[1] + 1][lo[0] + 1];
        group = kClasses.group[c.corner];
      } else {
        for (int axis = 0; axis < 2; ++axis) {
          if (hi[axis] - lo[axis] + 1 > kMaxC) {
            const int mid = std::clamp(FloorI(axis == 0 ? cu[first + l] : cv[first + l]), -1, W);
            lo[axis] = std::max(lo[axis], mid - (kMaxC - 1) / 2);
            hi[axis] = std::min(hi[axis], lo[axis] + kMaxC - 1);
          }
          c.lo[axis] = static_cast<int8_t>(lo[axis]);
          c.hi[axis] = static_cast<int8_t>(hi[axis]);
        }
      }
      member[group][static_cast<size_t>(members[group])] = first + l;
      members[group] += keep;
    }
  }

  int out = 0;
  for (int group = 0; group < 4; ++group) {
    for (int m = 0; m < members[group]; ++m, ++out) {
      const int c = member[group][m];
      const Candidate &o = found[c];
      f->x[out] = cx[c];
      f->y[out] = cy[c];
      f->obs[out] = cobs[c];
      f->u0[out] = cu[c];
      f->v0[out] = cv[c];
      f->gu[out] = o.gu;
      f->gv[out] = o.gv;
      if (group < 3) {
        f->bu[out] = o.bu;
        f->bv[out] = o.bv;
        f->corner[out] = o.corner;
      } else {
        f->i0[out] = o.lo[0];
        f->j0[out] = o.lo[1];
        f->nu[out] = static_cast<uint8_t>(o.hi[0] - o.lo[0] + 1);
        f->nv[out] = static_cast<uint8_t>(o.hi[1] - o.lo[1] + 1);
      }
    }
    if (group < 3) f->group_end[group] = out;
  }
  f->n = out;
}

// Fixes each pixel's column and row window for blur widths up to sigma_px.
void Freeze(Fit *f, double sigma_px, double extra_px = 0) {
  const int W = f->width;
  std::fill(f->group_end, f->group_end + 3, 0);
  const float reach = static_cast<float>(kKnobs.reach * sigma_px + extra_px);
  f->i0.resize(f->n);
  f->j0.resize(f->n);
  f->nu.resize(f->n);
  f->nv.resize(f->n);
  for (int idx = 0; idx < f->n; ++idx) {
    for (int axis = 0; axis < 2; ++axis) {
      const float pos = axis == 0 ? f->u0[idx] : f->v0[idx];
      const float rr = reach * (axis == 0 ? f->gu[idx] : f->gv[idx]);
      int lo = std::clamp(FloorI(pos - rr), -1, W);
      int hi = std::clamp(FloorI(pos + rr), -1, W);
      if (hi - lo + 1 > kMaxC) {
        const int mid = std::clamp(FloorI(pos), -1, W);
        lo = std::max(lo, mid - (kMaxC - 1) / 2);
        hi = std::min(hi, lo + kMaxC - 1);
      }
      if (axis == 0) {
        f->i0[idx] = static_cast<int8_t>(lo);
        f->nu[idx] = static_cast<uint8_t>(hi - lo + 1);
      } else {
        f->j0[idx] = static_cast<int8_t>(lo);
        f->nv[idx] = static_cast<uint8_t>(hi - lo + 1);
      }
    }
  }
  const size_t padded = static_cast<size_t>(f->n) + 4;
  if (f->A.size() < padded) f->A.resize(padded);
  if (f->B.size() < padded) f->B.resize(padded);
  if (f->C.size() < padded) f->C.resize(padded);
}

// For the four classes at the corners of a plain pixel's window, the black (or white) coverage as a polynomial
// c + cu a + cv b + cuv a b in the lower column's share a and the lower row's share b.
struct CornerTable {
  float black[256][4], white[256][4];
  float one_axis[2][256][4];  // classes that change along u only or v only: black at share 0, its slope, and white's
  CornerTable() {
    static const float kBlack[4] = {1, 0, 0, 0.5f}, kWhite[4] = {0, 1, 0, 0.5f};
    for (int code = 0; code < 256; ++code) {
      const int c00 = code & 3, c10 = (code >> 2) & 3, c01 = (code >> 4) & 3, c11 = code >> 6;
      const auto fill = [&](const float *share, float *out) {
        out[0] = share[c11];
        out[1] = share[c01] - share[c11];
        out[2] = share[c10] - share[c11];
        out[3] = share[c00] - share[c10] - share[c01] + share[c11];
      };
      fill(kBlack, black[code]);
      fill(kWhite, white[code]);
      for (int axis = 0; axis < 2; ++axis) {
        float *out = one_axis[axis][code];
        out[0] = black[code][0];
        out[1] = black[code][1 + axis];
        out[2] = white[code][0];
        out[3] = white[code][1 + axis];
      }
    }
  }
};
const CornerTable kCorners;

// The geometry and blur parameters with a derivative that is not zero, by group.
constexpr int kAxisColumns[2][6] = {{0, 1, 2, 6, 7, 8}, {3, 4, 5, 6, 7, 9}};
constexpr int kAllColumns[kMaxJ] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10};

// PlainModel for pixels whose classes change along one axis only (0: u, 1: v), with the columns of kAxisColumns.
template <bool Deriv, int Axis>
void OneAxisModel(Fit *f, const Params &p, int begin, int end, float *Jb, size_t js) {
  const V4 one = VSet(1.0f), zero = VSet(0.0f);
  const double *g = p.map.g + 3 * Axis;
  const V4 n0 = VSet(static_cast<float>(g[0])), n1 = VSet(static_cast<float>(g[1])), n2 = VSet(static_cast<float>(g[2]));
  const V4 g6 = VSet(static_cast<float>(p.map.g[6])), g7 = VSet(static_cast<float>(p.map.g[7]));
  const V4 blur = VSet(static_cast<float>(p.s[Axis]));
  const V4 black = VSet(static_cast<float>(p.lev[0] - p.lev[2])), white = VSet(static_cast<float>(p.lev[1] - p.lev[2]));
  const float *scale = Axis == 0 ? f->gu.data() : f->gv.data(), *edge = Axis == 0 ? f->bu.data() : f->bv.data();
  // Held in locals, or every store makes the compiler load the pointers again.
  const float *in_x = f->x.data(), *in_y = f->y.data();
  float *out_A = f->A.data(), *out_B = f->B.data(), *out_C = f->C.data();
  const uint8_t *in_corner = f->corner.data();
  for (int idx = begin; idx < end; idx += 4) {
    const V4 x = VLoad(in_x + idx), y = VLoad(in_y + idx), gs = VLoad(scale + idx);
    const V4 iw = VRecip(VMulAdd(VMulAdd(one, g6, x), g7, y));
    const V4 u = VMul(VMulAdd(VMulAdd(n2, n0, x), n1, y), iw);
    const V4 inv_s = VRecip(VMul(blur, gs));
    const V4 z = VMul(VSub(VLoad(edge + idx), u), inv_s);
    V4 a, pdf;
    Normal(z, &a, &pdf);
    const uint8_t *code = in_corner + idx;
    const auto &table = kCorners.one_axis[Axis];
    V4 k0 = VLoad(table[code[0]]), k1 = VLoad(table[code[1]]), w0 = VLoad(table[code[2]]), w1 = VLoad(table[code[3]]);
    VTranspose(&k0, &k1, &w0, &w1);
    const V4 A = VMulAdd(k0, k1, a), B = VMulAdd(w0, w1, a);
    VStore(out_A + idx, A);
    VStore(out_B + idx, B);
    VStore(out_C + idx, VSub(VSub(one, A), B));
    if (Deriv) {
      const V4 pu = VMul(VSub(zero, VMul(pdf, inv_s)), VMulAdd(VMul(black, k1), white, w1));
      const V4 xi = VMul(x, iw), yi = VMul(y, iw);
      const V4 q = VSub(zero, VMul(pu, u));
      float *col = Jb + (idx - begin);
      VStore(col, VMul(pu, xi));
      VStore(col + js, VMul(pu, yi));
      VStore(col + 2 * js, VMul(pu, iw));
      VStore(col + 3 * js, VMul(q, xi));
      VStore(col + 4 * js, VMul(q, yi));
      VStore(col + 5 * js, VMul(VMul(z, pu), gs));
    }
  }
}

// The model at the plain pixels begin to end - 1, four at a time: class coverages and, with Deriv, the derivatives of
// the base prediction as ModelPass gives them. Writes up to three pixels past the end.
template <bool Deriv>
void PlainModel(Fit *f, const Params &p, int begin, int end, float *Jb, size_t js) {
  const V4 one = VSet(1.0f);
  V4 g[8];
  for (int k = 0; k < 8; ++k) g[k] = VSet(static_cast<float>(p.map.g[k]));
  const V4 s0 = VSet(static_cast<float>(p.s[0])), s1 = VSet(static_cast<float>(p.s[1]));
  const V4 black = VSet(static_cast<float>(p.lev[0] - p.lev[2])), white = VSet(static_cast<float>(p.lev[1] - p.lev[2]));
  // Held in locals, or every store makes the compiler load the pointers again.
  const float *in_x = f->x.data(), *in_y = f->y.data(), *in_gu = f->gu.data(), *in_gv = f->gv.data(), *in_bu = f->bu.data(), *in_bv = f->bv.data();
  float *out_A = f->A.data(), *out_B = f->B.data(), *out_C = f->C.data();
  const uint8_t *in_corner = f->corner.data();
  for (int idx = begin; idx < end; idx += 4) {
    const V4 x = VLoad(in_x + idx), y = VLoad(in_y + idx);
    const V4 iw = VRecip(VMulAdd(VMulAdd(one, g[6], x), g[7], y));
    const V4 u = VMul(VMulAdd(VMulAdd(g[2], g[0], x), g[1], y), iw), v = VMul(VMulAdd(VMulAdd(g[5], g[3], x), g[4], y), iw);
    const V4 inv_su = VRecip(VMul(s0, VLoad(in_gu + idx))), inv_sv = VRecip(VMul(s1, VLoad(in_gv + idx)));
    const V4 zu = VMul(VSub(VLoad(in_bu + idx), u), inv_su), zv = VMul(VSub(VLoad(in_bv + idx), v), inv_sv);
    V4 a, b, pdu, pdv;
    Normal(zu, &a, &pdu);
    Normal(zv, &b, &pdv);
    const uint8_t *code = in_corner + idx;
    V4 k0 = VLoad(kCorners.black[code[0]]), ku = VLoad(kCorners.black[code[1]]);
    V4 kv = VLoad(kCorners.black[code[2]]), kuv = VLoad(kCorners.black[code[3]]);
    VTranspose(&k0, &ku, &kv, &kuv);
    V4 w0 = VLoad(kCorners.white[code[0]]), wu = VLoad(kCorners.white[code[1]]);
    V4 wv = VLoad(kCorners.white[code[2]]), wuv = VLoad(kCorners.white[code[3]]);
    VTranspose(&w0, &wu, &wv, &wuv);
    const V4 kda = VMulAdd(ku, kuv, b), wda = VMulAdd(wu, wuv, b);  // derivatives with respect to a
    const V4 A = VMulAdd(VMulAdd(k0, kv, b), kda, a), B = VMulAdd(VMulAdd(w0, wv, b), wda, a);
    VStore(out_A + idx, A);
    VStore(out_B + idx, B);
    VStore(out_C + idx, VSub(VSub(one, A), B));
    if (Deriv) {
      const V4 kdb = VMulAdd(kv, kuv, a), wdb = VMulAdd(wv, wuv, a);
      const V4 zero = VSet(0.0f);
      const V4 pu = VMul(VSub(zero, VMul(pdu, inv_su)), VMulAdd(VMul(black, kda), white, wda));
      const V4 pv = VMul(VSub(zero, VMul(pdv, inv_sv)), VMulAdd(VMul(black, kdb), white, wdb));
      const V4 xi = VMul(x, iw), yi = VMul(y, iw);
      const V4 q = VSub(zero, VMulAdd(VMul(pu, u), pv, v));
      float *col = Jb + (idx - begin);
      VStore(col, VMul(pu, xi));
      VStore(col + js, VMul(pu, yi));
      VStore(col + 2 * js, VMul(pu, iw));
      VStore(col + 3 * js, VMul(pv, xi));
      VStore(col + 4 * js, VMul(pv, yi));
      VStore(col + 5 * js, VMul(pv, iw));
      VStore(col + 6 * js, VMul(q, xi));
      VStore(col + 7 * js, VMul(q, yi));
      VStore(col + 8 * js, VMul(VMul(zu, pu), VLoad(in_gu + idx)));
      VStore(col + 9 * js, VMul(VMul(zv, pv), VLoad(in_gv + idx)));
    }
  }
}

// The model at the pixels begin to end - 1, for any window: class coverages and, with Deriv, the derivatives of the
// base prediction (levels p.lev, unknown cells at the mid-level) with respect to the parameters, in columns of js.
template <bool Box, bool Deriv>
void ModelPass(Fit *f, const Params &p, int begin, int end, float *Jb, size_t js) {
  const float g0 = static_cast<float>(p.map.g[0]), g1 = static_cast<float>(p.map.g[1]), g2 = static_cast<float>(p.map.g[2]);
  const float g3 = static_cast<float>(p.map.g[3]), g4 = static_cast<float>(p.map.g[4]), g5 = static_cast<float>(p.map.g[5]);
  const float g6 = static_cast<float>(p.map.g[6]), g7 = static_cast<float>(p.map.g[7]);
  const float lv[4] = {static_cast<float>(p.lev[0]), static_cast<float>(p.lev[1]), static_cast<float>(p.lev[2]),
                       static_cast<float>(0.5 * (p.lev[0] + p.lev[1]))};
  const float s0 = static_cast<float>(p.s[0]), s1 = static_cast<float>(p.s[1]), s2 = static_cast<float>(p.s[2]);
  const float inv_scale = static_cast<float>(1.0 / f->scale);
  // Coverages and levels are taken relative to a pixel that lies outside altogether: black and white share, level.
  float share[4][4], change[16][4];
  for (int c = 0; c < 4; ++c) {
    share[c][0] = c == 0 ? 1.0f : c == 3 ? 0.5f : 0.0f;
    share[c][1] = c == 1 ? 1.0f : c == 3 ? 0.5f : 0.0f;
    share[c][2] = lv[c] - lv[2];
    share[c][3] = 0.0f;
  }
  // From one class to the next across a boundary.
  for (int c = 0; c < 16; ++c) {
    for (int k = 0; k < 4; ++k) change[c][k] = share[c >> 2][k] - share[c & 3][k];
  }
  const V4 zero = VSet(0.0f), black = VSet(lv[0] - lv[2]), white = VSet(lv[1] - lv[2]);
  // Motion blur: the taps along the segment, four at a time; the last group repeats taps with weight 0.
  constexpr int kTapGroups = 3;
  const int taps = Box ? p.taps : 0;
  const float len = std::sqrt(s1 * s1 + s2 * s2), inv_t = 1.0f / static_cast<float>(std::max(taps, 1));
  const float st = std::sqrt(s0 * s0 + len * len * inv_t * inv_t / 12.0f), dst = s0 / st;
  V4 tap_at[kTapGroups], tap_weight[kTapGroups], tap_dx[kTapGroups], tap_dy[kTapGroups];
  V4 tap_du[kTapGroups], tap_dv[kTapGroups], tap_dw[kTapGroups];
  for (int t = 0; t < taps; t += 4) {
    float fr[4], wt[4];
    for (int l = 0; l < 4; ++l) {
      fr[l] = (static_cast<float>(std::min(t + l, taps - 1)) + 0.5f) * inv_t - 0.5f;
      wt[l] = t + l < taps ? inv_t : 0.0f;
    }
    const int k = t / 4;
    const float dx = s1 * inv_scale, dy = s2 * inv_scale;
    tap_at[k] = VLoad(fr);
    tap_weight[k] = VLoad(wt);
    tap_dx[k] = VMul(tap_at[k], VSet(dx));
    tap_dy[k] = VMul(tap_at[k], VSet(dy));
    tap_du[k] = VMul(tap_at[k], VSet(g0 * dx + g1 * dy));
    tap_dv[k] = VMul(tap_at[k], VSet(g3 * dx + g4 * dy));
    tap_dw[k] = VMul(tap_at[k], VSet(g6 * dx + g7 * dy));
  }
  const float *in_x = f->x.data(), *in_y = f->y.data(), *in_gu = f->gu.data(), *in_gv = f->gv.data();
  const int8_t *in_i0 = f->i0.data(), *in_j0 = f->j0.data();
  const uint8_t *in_nu = f->nu.data(), *in_nv = f->nv.data();
  float *out_A = f->A.data(), *out_B = f->B.data(), *out_C = f->C.data();
  for (int idx = begin; idx < end; ++idx) {
    const float x = in_x[idx], y = in_y[idx];
    const float w = g6 * x + g7 * y + 1.0f, un = g0 * x + g1 * y + g2, vn = g3 * x + g4 * y + g5;
    const float iw = Box ? 0.0f : 1.0f / w, u = un * iw, v = vn * iw;  // of the pixel itself
    const float gu = in_gu[idx], gv = in_gv[idx];
    const int i0 = in_i0[idx], j0 = in_j0[idx], nu = in_nu[idx], nv = in_nv[idx];
    if (!Box && !Deriv && nu * nv == 2) {
      // A single cell edge: one boundary along one axis.
      const bool ua = nu == 2;
      const float pos = ua ? u : v;
      const float sp = ua ? s0 : s1;
      const int lo = ua ? i0 : j0;
      const int cl_lo = f->cls[j0 + 1][i0 + 1];
      const int cl_hi = ua ? f->cls[j0 + 1][i0 + 2] : f->cls[j0 + 2][i0 + 1];
      const float inv_s = 1.0f / (sp * (ua ? gu : gv));
      const float z = (static_cast<float>(lo + 1) - pos) * inv_s;
      float cc, pp;
      Lut(z, &cc, &pp);
      float S[4] = {0, 0, 0, 0};
      S[cl_lo] += cc;
      S[cl_hi] += 1.0f - cc;
      out_A[idx] = S[0] + 0.5f * S[3];
      out_B[idx] = S[1] + 0.5f * S[3];
      out_C[idx] = S[2];
      continue;
    }
    if (!Box && !Deriv && nu == 2 && nv == 2) {
      // One boundary on each axis: four cells.
      const int c00 = f->cls[j0 + 1][i0 + 1], c10 = f->cls[j0 + 1][i0 + 2], c01 = f->cls[j0 + 2][i0 + 1], c11 = f->cls[j0 + 2][i0 + 2];
      const float inv_su = 1.0f / (s0 * gu), inv_sv = 1.0f / (s1 * gv);
      const float zu = (static_cast<float>(i0 + 1) - u) * inv_su, zv = (static_cast<float>(j0 + 1) - v) * inv_sv;
      float a0, pdu, b0, pdv;
      Lut(zu, &a0, &pdu);
      Lut(zv, &b0, &pdv);
      const float a1 = 1.0f - a0, b1 = 1.0f - b0;
      float S[4] = {0, 0, 0, 0};
      S[c00] += a0 * b0;
      S[c10] += a1 * b0;
      S[c01] += a0 * b1;
      S[c11] += a1 * b1;
      out_A[idx] = S[0] + 0.5f * S[3];
      out_B[idx] = S[1] + 0.5f * S[3];
      out_C[idx] = S[2];
      continue;
    }
    if (Box) {
      // A straight segment of taps, each a Gaussian that also covers the tap spacing.
      V4 share_a = zero, share_b = zero;
      V4 Jt[kMaxJ];
      for (V4 &sum : Jt) sum = zero;
      for (int t = 0; t < taps; t += 4) {
        const V4 frac = tap_at[t / 4], weight = tap_weight[t / 4];
        // The mapping is linear before its division, so each tap adds a fixed step.
        const V4 xt = VAdd(VSet(x), tap_dx[t / 4]), yt = VAdd(VSet(y), tap_dy[t / 4]);
        const V4 iwt = VRecip(VAdd(VSet(w), tap_dw[t / 4]));
        const V4 ut = VMul(VAdd(VSet(un), tap_du[t / 4]), iwt), vt = VMul(VAdd(VSet(vn), tap_dv[t / 4]), iwt);
        Boundaries bu, bv;
        BoundaryEval<Deriv>(ut, st * gu, i0, nu - 1, &bu);
        BoundaryEval<Deriv>(vt, st * gv, j0, nv - 1, &bv);
        V4 sa = zero, sb = zero, pu = zero, pv = zero, pbu = zero, pbv = zero;
        V4 below = zero, dbelow = zero, sbelow = zero;  // at the row's lower boundary
        for (int j = 0; j < nv; ++j) {
          const uint8_t *crow = &f->cls[j0 + j + 1][i0 + 1];
          const float *last = share[crow[nu - 1]];
          // The row's coverages, and its level's derivatives with respect to u and the blur.
          V4 ra = VSet(last[0]), rb = VSet(last[1]), ldu = zero, lds = zero;
          for (int i = 0; i + 1 < nu; ++i) {
            const V4 d = VLoad(change[crow[i] * 4 + crow[i + 1]]);
            ra = VMulAddLane<0>(ra, bu.share[i], d);
            rb = VMulAddLane<1>(rb, bu.share[i], d);
            if (Deriv) {
              ldu = VMulAddLane<2>(ldu, bu.du[i], d);
              lds = VMulAddLane<2>(lds, bu.ds[i], d);
            }
          }
          const bool top = j + 1 == nv;
          const V4 above = top ? VSet(1.0f) : bv.share[j];
          const V4 cv = VSub(above, below);
          below = above;
          sa = VMulAdd(sa, ra, cv);
          sb = VMulAdd(sb, rb, cv);
          if (Deriv) {
            const V4 la = VMulAdd(VMul(ra, black), rb, white);
            const V4 dabove = top ? zero : bv.du[j], sabove = top ? zero : bv.ds[j];
            pu = VMulAdd(pu, ldu, cv);
            pbu = VMulAdd(pbu, lds, cv);
            pv = VMulAdd(pv, la, VSub(dabove, dbelow));
            pbv = VMulAdd(pbv, la, VSub(sabove, sbelow));
            dbelow = dabove;
            sbelow = sabove;
          }
        }
        share_a = VMulAdd(share_a, sa, weight);
        share_b = VMulAdd(share_b, sb, weight);
        pu = VMul(pu, weight);
        pv = VMul(pv, weight);
        pbu = VMul(pbu, weight);
        pbv = VMul(pbv, weight);
        if (Deriv) {
          const V4 xi = VMul(xt, iwt), yi = VMul(yt, iwt);
          const V4 q = VSub(zero, VMulAdd(VMul(pu, ut), pv, vt));
          Jt[0] = VMulAdd(Jt[0], pu, xi);
          Jt[1] = VMulAdd(Jt[1], pu, yi);
          Jt[2] = VMulAdd(Jt[2], pu, iwt);
          Jt[3] = VMulAdd(Jt[3], pv, xi);
          Jt[4] = VMulAdd(Jt[4], pv, yi);
          Jt[5] = VMulAdd(Jt[5], pv, iwt);
          Jt[6] = VMulAdd(Jt[6], q, xi);
          Jt[7] = VMulAdd(Jt[7], q, yi);
          Jt[8] = VAdd(Jt[8], VMulAdd(VMul(pbu, VSet(gu)), pbv, VSet(gv)));
          const V4 step = VMul(frac, iwt);
          const V4 gux = VSub(VSet(g0), VMul(ut, VSet(g6))), guy = VSub(VSet(g1), VMul(ut, VSet(g7)));
          const V4 gvx = VSub(VSet(g3), VMul(vt, VSet(g6))), gvy = VSub(VSet(g4), VMul(vt, VSet(g7)));
          Jt[9] = VMulAdd(Jt[9], step, VMulAdd(VMul(pu, gux), pv, gvx));
          Jt[10] = VMulAdd(Jt[10], step, VMulAdd(VMul(pu, guy), pv, gvy));
        }
      }
      out_A[idx] = static_cast<float>(VSum(share_a));
      out_B[idx] = static_cast<float>(VSum(share_b));
      out_C[idx] = 1.0f - out_A[idx] - out_B[idx];
      if (Deriv) {
        float sums[12];
        VStore(sums, VSum4(Jt[0], Jt[1], Jt[2], Jt[3]));
        VStore(sums + 4, VSum4(Jt[4], Jt[5], Jt[6], Jt[7]));
        VStore(sums + 8, VSum4(Jt[8], Jt[9], Jt[10], zero));
        for (int k = 0; k < kMaxJ; ++k) {
          const float unit = k < 8 ? 1.0f : k == 8 ? dst : inv_scale;
          Jb[k * js + (idx - begin)] = unit * sums[k];
        }
      }
      continue;
    }
    // Every boundary of both axes, four at a time.
    const int nbu = nu - 1, nb = nbu + nv - 1;
    const float inv_su = 1.0f / (s0 * gu), inv_sv = 1.0f / (s1 * gv);
    float z[2 * kMaxC] = {}, cdf[2 * kMaxC], pdf[2 * kMaxC];
    for (int t = 0; t < nbu; ++t) z[t] = (static_cast<float>(i0 + t + 1) - u) * inv_su;
    for (int t = nbu; t < nb; ++t) z[t] = (static_cast<float>(j0 + t - nbu + 1) - v) * inv_sv;
    for (int t = 0; t < nb; t += 4) {
      V4 c, d;
      Normal(VLoad(z + t), &c, &d);
      VStore(cdf + t, c);
      VStore(pdf + t, d);
    }
    // In each vector: the black and the white coverage and the level.
    V4 sum = zero, sum_du = zero, sum_ds = zero, sum_dv = zero, sum_dt = zero;
    float below = 0, dbelow = 0, sbelow = 0;
    for (int j = 0; j < nv; ++j) {
      const uint8_t *crow = &f->cls[j0 + j + 1][i0 + 1];
      V4 row = VLoad(share[crow[nbu]]), du = zero, ds = zero;
      for (int i = 0; i < nbu; ++i) {
        const V4 d = VLoad(change[crow[i] * 4 + crow[i + 1]]);
        row = VMulAddN(row, d, cdf[i]);
        if (Deriv) {
          du = VMulAddN(du, d, pdf[i]);
          ds = VMulAddN(ds, d, pdf[i] * z[i]);
        }
      }
      const bool top = j + 1 == nv;
      const int at = nbu + j;
      const float above = top ? 1.0f : cdf[at];
      sum = VMulAddN(sum, row, above - below);
      if (Deriv) {
        const float dabove = top ? 0.0f : pdf[at], sabove = top ? 0.0f : pdf[at] * z[at];
        sum_du = VMulAddN(sum_du, du, above - below);
        sum_ds = VMulAddN(sum_ds, ds, above - below);
        sum_dv = VMulAddN(sum_dv, row, dabove - dbelow);
        sum_dt = VMulAddN(sum_dt, row, sabove - sbelow);
        dbelow = dabove;
        sbelow = sabove;
      }
      below = above;
    }
    float t[4];
    VStore(t, sum);
    out_A[idx] = t[0];
    out_B[idx] = t[1];
    out_C[idx] = 1.0f - t[0] - t[1];
    float pu = 0, pv = 0, pbu = 0, pbv = 0;
    if (Deriv) {
      const auto level = [&t](V4 of) {
        VStore(t, of);
        return t[2];
      };
      pu = -inv_su * level(sum_du);
      pbu = -inv_su * level(sum_ds);
      pv = -inv_sv * level(sum_dv);
      pbv = -inv_sv * level(sum_dt);
    }
    if (Deriv) {
      const float xi = x * iw, yi = y * iw;
      const float q = pu * u + pv * v;
      Jb[0 * js + (idx - begin)] = pu * xi;
      Jb[1 * js + (idx - begin)] = pu * yi;
      Jb[2 * js + (idx - begin)] = pu * iw;
      Jb[3 * js + (idx - begin)] = pv * xi;
      Jb[4 * js + (idx - begin)] = pv * yi;
      Jb[5 * js + (idx - begin)] = pv * iw;
      Jb[6 * js + (idx - begin)] = -q * xi;
      Jb[7 * js + (idx - begin)] = -q * yi;
      Jb[8 * js + (idx - begin)] = pbu * gu;
      Jb[9 * js + (idx - begin)] = pbv * gv;
    }
  }
}

// The group that holds pixel `at`: 0 to 2 as in group_end, 3 for ModelPass; *end is where it stops.
inline int GroupAt(const Fit &f, const Params &p, int at, int *end) {
  for (int k = 0; k < 3 && !p.box; ++k) {
    if (at < f.group_end[k]) {
      *end = f.group_end[k];
      return k;
    }
  }
  *end = f.n;
  return 3;
}

// The model at the pixels begin to end - 1 of one group.
template <bool Deriv>
inline void RunModel(Fit *f, const Params &p, int group, int begin, int end, float *cols = nullptr, size_t js = 0) {
  if (p.box) ModelPass<true, Deriv>(f, p, begin, end, cols, js);
  else if (group == 0) OneAxisModel<Deriv, 0>(f, p, begin, end, cols, js);
  else if (group == 1) OneAxisModel<Deriv, 1>(f, p, begin, end, cols, js);
  else if (group == 2) PlainModel<Deriv>(f, p, begin, end, cols, js);
  else ModelPass<false, Deriv>(f, p, begin, end, cols, js);
}

// The class coverages at every pixel.
inline void Coverage(Fit *f, const Params &p) {
  for (int begin = 0, end = 0; begin < f->n; begin = end) {
    const int group = GroupAt(*f, p, begin, &end);
    RunModel<false>(f, p, group, begin, end);
  }
}

// Freeze for a scan: if no window is wider than two cells, sets all pixels up for PlainModel, which is faster.
void FreezeScan(Fit *f, double sigma_px) {
  const V4 reach = VSet(static_cast<float>(kKnobs.reach * sigma_px)), low = VSet(-1.0f), high = VSet(static_cast<float>(f->width)), one = VSet(1.0f);
  for (int idx = 0; idx < f->n; idx += 4) {
    const V4 u = VLoad(&f->u0[idx]), v = VLoad(&f->v0[idx]), ru = VMul(reach, VLoad(&f->gu[idx])), rv = VMul(reach, VLoad(&f->gv[idx]));
    const auto cell = [&](V4 at) { return VMin(VMax(VFloor(at), low), high); };
    const V4 ulo = cell(VSub(u, ru)), uhi = cell(VAdd(u, ru)), vlo = cell(VSub(v, rv)), vhi = cell(VAdd(v, rv));
    const V4 narrow = VAnd(VGe(VAdd(ulo, one), uhi), VGe(VAdd(vlo, one), vhi));
    const int lanes = std::min(f->n - idx, 4), all = (1 << lanes) - 1;
    if ((VBits(narrow) & all) != all) return Freeze(f, sigma_px);
    VStore(&f->bu[idx], VAdd(ulo, one));
    VStore(&f->bv[idx], VAdd(vlo, one));
    int i0[4], i1[4], j0[4], j1[4];
    VStoreInt(i0, ulo);
    VStoreInt(i1, uhi);
    VStoreInt(j0, vlo);
    VStoreInt(j1, vhi);
    for (int l = 0; l < lanes; ++l) {
      const uint8_t *lower = f->cls[j0[l] + 1] + 1, *upper = f->cls[j1[l] + 1] + 1;
      f->corner[idx + l] = static_cast<uint8_t>(lower[i0[l]] | lower[i1[l]] << 2 | upper[i0[l]] << 4 | upper[i1[l]] << 6);
    }
  }
  const size_t padded = static_cast<size_t>(f->n) + 4;
  for (auto *v : {&f->A, &f->B, &f->C}) {
    if (v->size() < padded) v->resize(padded);
  }
  f->group_end[0] = f->group_end[1] = 0;
  f->group_end[2] = f->n;
}

// Linear least squares for the three levels at fixed mapping and blur, from the model pass. Returns the SSE.
bool FitLevels(const Fit &f, Params *p, double *sse = nullptr) {
  double ata[3][3] = {}, atb[3] = {}, yy = 0;
  static const float kLane[4] = {0, 1, 2, 3};
  const V4 one = VSet(1.0f), lx = VSet(static_cast<float>(p->lx)), ly = VSet(static_cast<float>(p->ly));
  for (int begin = 0; begin < f.n; begin += kBlock) {
    const int end = std::min(begin + kBlock, f.n);
    V4 sums[10];  // the products of the three coverages and the observation, row by row
    for (V4 &sum : sums) sum = VSet(0.0f);
    for (int idx = begin; idx < end; idx += 4) {
      V4 gain = VMulAdd(VMulAdd(one, lx, VLoad(&f.x[idx])), ly, VLoad(&f.y[idx]));
      V4 o = VLoad(&f.obs[idx]);
      if (end - idx < 4) {
        const V4 past = VGe(VLoad(kLane), VSet(static_cast<float>(end - idx)));
        gain = VAndNot(past, gain);
        o = VAndNot(past, o);
      }
      const V4 a = VMul(gain, VLoad(&f.A[idx])), b = VMul(gain, VLoad(&f.B[idx])), c = VMul(gain, VLoad(&f.C[idx]));
      sums[0] = VMulAdd(sums[0], a, a);
      sums[1] = VMulAdd(sums[1], a, b);
      sums[2] = VMulAdd(sums[2], a, c);
      sums[3] = VMulAdd(sums[3], a, o);
      sums[4] = VMulAdd(sums[4], b, b);
      sums[5] = VMulAdd(sums[5], b, c);
      sums[6] = VMulAdd(sums[6], b, o);
      sums[7] = VMulAdd(sums[7], c, c);
      sums[8] = VMulAdd(sums[8], c, o);
      sums[9] = VMulAdd(sums[9], o, o);
    }
    ata[0][0] += VSum(sums[0]);
    ata[0][1] += VSum(sums[1]);
    ata[0][2] += VSum(sums[2]);
    atb[0] += VSum(sums[3]);
    ata[1][1] += VSum(sums[4]);
    ata[1][2] += VSum(sums[5]);
    atb[1] += VSum(sums[6]);
    ata[2][2] += VSum(sums[7]);
    atb[2] += VSum(sums[8]);
    yy += VSum(sums[9]);
  }
  ata[1][0] = ata[0][1];
  ata[2][0] = ata[0][2];
  ata[2][1] = ata[1][2];
  for (int a = 0; a < 3; ++a) ata[a][a] += 1e-6 * (ata[0][0] + ata[1][1] + ata[2][2]) + 1e-9;
  double m[9] = {ata[0][0], ata[0][1], ata[0][2], ata[1][0], ata[1][1], ata[1][2], ata[2][0], ata[2][1], ata[2][2]};
  double inv[9];
  if (!Invert3(m, inv)) return false;
  for (int a = 0; a < 3; ++a) p->lev[a] = inv[3 * a] * atb[0] + inv[3 * a + 1] * atb[1] + inv[3 * a + 2] * atb[2];
  if (sse != nullptr) *sse = yy - (p->lev[0] * atb[0] + p->lev[1] * atb[1] + p->lev[2] * atb[2]);
  return true;
}

// The median absolute residual of the current model over every third pixel (a cheap robust scale).
double MedianAbsResidual(const Fit &f, const Params &p) {
  thread_local std::vector<float> res;
  res.clear();
  for (int idx = 0; idx < f.n; idx += 3) {
    const double gain = 1.0 + p.lx * f.x[idx] + p.ly * f.y[idx];
    res.push_back(static_cast<float>(std::fabs(f.obs[idx] - gain * (p.lev[0] * f.A[idx] + p.lev[1] * f.B[idx] + p.lev[2] * f.C[idx]))));
  }
  if (res.empty()) return 0;
  return geom::MedianInPlace(res.data(), res.size());
}

struct Accum {
  double cost = 0;
  int n = 0;
  double jtj[kMaxT][kMaxT];
  double jtr[kMaxT];
};

// Adds the dot products of four columns with four others, over n8 pixels (a multiple of 8), to out. With Upper the two
// sets are the same and only the products of a column with itself and later ones are taken.
template <bool Upper>
inline void DotTile(const float *const a[4], const float *const b[4], int n8, float out[4][4]) {
#if defined(__aarch64__) || defined(_M_ARM64)
  // Up to sixteen running sums, which these processors have the registers for. As an array the compiler would keep them
  // in memory.
  const float *b0 = b[0], *b1 = b[1], *b2 = b[2], *b3 = b[3];
  const V4 zero = VSet(0.0f);
  V4 s00 = zero, s01 = zero, s02 = zero, s03 = zero, s11 = zero, s12 = zero, s13 = zero, s22 = zero, s23 = zero, s33 = zero;
  if constexpr (Upper) {
    for (int i = 0; i < n8; i += 4) {
      const V4 c0 = VLoad(b0 + i), c1 = VLoad(b1 + i), c2 = VLoad(b2 + i), c3 = VLoad(b3 + i);
      s00 = VMulAdd(s00, c0, c0);
      s01 = VMulAdd(s01, c0, c1);
      s02 = VMulAdd(s02, c0, c2);
      s03 = VMulAdd(s03, c0, c3);
      s11 = VMulAdd(s11, c1, c1);
      s12 = VMulAdd(s12, c1, c2);
      s13 = VMulAdd(s13, c1, c3);
      s22 = VMulAdd(s22, c2, c2);
      s23 = VMulAdd(s23, c2, c3);
      s33 = VMulAdd(s33, c3, c3);
    }
    VStore(out[0], VSum4(s00, s01, s02, s03));
    VStore(out[1], VSum4(zero, s11, s12, s13));
    VStore(out[2], VSum4(zero, zero, s22, s23));
    VStore(out[3], VSum4(zero, zero, zero, s33));
  } else {
    const float *a0 = a[0], *a1 = a[1], *a2 = a[2], *a3 = a[3];
    V4 s10 = zero, s20 = zero, s21 = zero, s30 = zero, s31 = zero, s32 = zero;
    for (int i = 0; i < n8; i += 4) {
      const V4 c0 = VLoad(b0 + i), c1 = VLoad(b1 + i), c2 = VLoad(b2 + i), c3 = VLoad(b3 + i);
      const V4 x0 = VLoad(a0 + i), x1 = VLoad(a1 + i), x2 = VLoad(a2 + i), x3 = VLoad(a3 + i);
      s00 = VMulAdd(s00, x0, c0);
      s01 = VMulAdd(s01, x0, c1);
      s02 = VMulAdd(s02, x0, c2);
      s03 = VMulAdd(s03, x0, c3);
      s10 = VMulAdd(s10, x1, c0);
      s11 = VMulAdd(s11, x1, c1);
      s12 = VMulAdd(s12, x1, c2);
      s13 = VMulAdd(s13, x1, c3);
      s20 = VMulAdd(s20, x2, c0);
      s21 = VMulAdd(s21, x2, c1);
      s22 = VMulAdd(s22, x2, c2);
      s23 = VMulAdd(s23, x2, c3);
      s30 = VMulAdd(s30, x3, c0);
      s31 = VMulAdd(s31, x3, c1);
      s32 = VMulAdd(s32, x3, c2);
      s33 = VMulAdd(s33, x3, c3);
    }
    VStore(out[0], VSum4(s00, s01, s02, s03));
    VStore(out[1], VSum4(s10, s11, s12, s13));
    VStore(out[2], VSum4(s20, s21, s22, s23));
    VStore(out[3], VSum4(s30, s31, s32, s33));
  }
#else
  for (int r = 0; r < 4; ++r) {
    V4 s[4], t[4];
    for (int k = 0; k < 4; ++k) s[k] = t[k] = VSet(0.0f);
    for (int i = 0; i < n8; i += 8) {
      const V4 x0 = VLoad(a[r] + i), x1 = VLoad(a[r] + i + 4);
      for (int k = Upper ? r : 0; k < 4; ++k) {
        s[k] = VMulAdd(s[k], x0, VLoad(b[k] + i));
        t[k] = VMulAdd(t[k], x1, VLoad(b[k] + i + 4));
      }
    }
    VStore(out[r], VSum4(VAdd(s[0], t[0]), VAdd(s[1], t[1]), VAdd(s[2], t[2]), VAdd(s[3], t[3])));
  }
#endif
}

// Evaluates the model at p and accumulates the Huber cost and, with `normal`, the normal equations of the geometry,
// blur, level and illumination slope parameters over the weighted residuals.
void Evaluate(Fit *f, const Params &p, double kcut, bool normal, Accum *acc) {
  const int n = f->n;
  const int ng = p.box ? 11 : 10;
  const int nt = ng + 5;
  constexpr size_t js = kBlock;
  alignas(64) float cols[(kMaxT + 1) * js];  // the Jacobian's columns, then the residual's
  alignas(64) float bases[kBlock], gains[kBlock], residuals[kBlock], weights[kBlock];
  int outside[kBlock / 4 + 1];  // where a residual is beyond the Huber threshold
  const float *A = f->A.data(), *B = f->B.data(), *C = f->C.data();
  const float *xs = f->x.data(), *ys = f->y.data(), *seen = f->obs.data();
  const V4 one = VSet(1.0f), zero = VSet(0.0f), full = VSet(255.0f);
  const V4 kc = VSet(static_cast<float>(kcut)), two = VSet(2.0f);
  const V4 L0 = VSet(static_cast<float>(p.lev[0])), L1 = VSet(static_cast<float>(p.lev[1])), L2 = VSet(static_cast<float>(p.lev[2]));
  const V4 lx = VSet(static_cast<float>(p.lx)), ly = VSet(static_cast<float>(p.ly));
  static const float kLane[4] = {0, 1, 2, 3};
  acc->cost = 0;
  acc->n = 0;
  if (normal) {
    for (int i = 0; i < nt; ++i) {
      std::fill(acc->jtj[i], acc->jtj[i] + nt, 0.0);
      acc->jtr[i] = 0;
    }
  }
  for (int begin = 0; begin < n;) {
    int end;
    const int group = GroupAt(*f, p, begin, &end);
    end = std::min(begin + kBlock, end);
    if (normal) RunModel<true>(f, p, group, begin, end, cols, js);
    else RunModel<false>(f, p, group, begin, end);
    // The model's columns; the others are zero for the whole group.
    const int *model = group < 2 ? kAxisColumns[group] : kAllColumns;
    const int nm = group < 2 ? 6 : ng;
    V4 cost = zero, used = zero;
    int outer = 0;  // how many entries of `outside` are in use
    for (int idx = begin; idx < end; idx += 4) {
      const int at = idx - begin;
      const V4 a = VLoad(A + idx), b = VLoad(B + idx), c = VLoad(C + idx);
      const V4 obs = VLoad(seen + idx);
      const V4 base = VMulAdd(VMulAdd(VMul(L0, a), L1, b), L2, c);
      const V4 gain = VMulAdd(VMulAdd(one, lx, VLoad(xs + idx)), ly, VLoad(ys + idx));
      const V4 pred = VMul(gain, base);
      // Left out: clipped pixels that are predicted beyond the clipping level, and lanes past the end.
      V4 skip = VOr(VAnd(VGe(obs, full), VGe(pred, full)), VAnd(VGe(zero, obs), VGe(zero, pred)));
      if (end - idx < 4) skip = VOr(skip, VGe(VLoad(kLane), VSet(static_cast<float>(end - idx))));
      const V4 res = VAndNot(skip, VSub(obs, pred));
      const V4 size = VMax(res, VSub(zero, res)), weight = VAndNot(skip, one);
      const V4 inner = VGe(kc, size);
      // The squares of the small residuals; the others are listed, as a branch here would often be mispredicted.
      cost = VMulAdd(cost, VAnd(inner, res), res);
      used = VAdd(used, weight);
      outside[outer] = at;
      outer += !VAll(inner);
      VStore(bases + at, base);
      VStore(gains + at, gain);
      VStore(residuals + at, res);
      VStore(weights + at, weight);
    }
    for (int k = 0; k < outer; ++k) {
      const int at = outside[k];
      const V4 res = VLoad(residuals + at), size = VMax(res, VSub(zero, res)), inner = VGe(kc, size);
      cost = VAdd(cost, VAndNot(inner, VMul(kc, VSub(VMul(two, size), kc))));
      if (normal) VStore(weights + at, VMul(VLoad(weights + at), VSelect(inner, one, VSqrt(VDiv(kc, VMax(size, kc))))));
    }
    for (int idx = begin; normal && idx < end; idx += 4) {
      const int at = idx - begin;
      const V4 sw = VLoad(weights + at), g = VMul(VLoad(gains + at), sw), sb = VMul(sw, VLoad(bases + at));
      float *col = cols + at;
      for (int k = 0; k < nm; ++k, col += js) VStore(col, VMul(VLoad(col), g));
      VStore(col, VMul(g, VLoad(A + idx)));
      VStore(col + js, VMul(g, VLoad(B + idx)));
      VStore(col + 2 * js, VMul(g, VLoad(C + idx)));
      VStore(col + 3 * js, VMul(sb, VLoad(xs + idx)));
      VStore(col + 4 * js, VMul(sb, VLoad(ys + idx)));
      VStore(col + 5 * js, VMul(sw, VLoad(residuals + at)));
    }
    acc->cost += VSum(cost);
    acc->n += static_cast<int>(VSum(used));
    if (normal) {
      const int done = end - begin, n8 = (done + 7) & ~7;
      const int nc = nm + 5;  // without the residual, which is column nc
      for (int k = 0; k <= nc; ++k) std::fill(cols + k * js + done, cols + k * js + n8, 0.0f);
      const auto parameter = [&](int c) { return c < nm ? model[c] : ng + (c - nm); };
      // The upper triangle in tiles of 4 x 4 columns.
      float v[4][4];
      for (int i = 0; i < nc; i += 4) {
        const auto four = [&](int c, const float *to[4]) {
          for (int k = 0; k < 4; ++k) to[k] = cols + static_cast<size_t>(std::min(c + k, nc)) * js;
        };
        const float *rows[4], *others[4];
        four(i, rows);
        for (int k = i; k <= nc; k += 4) {
          four(k, others);
          if (k == i) DotTile<true>(rows, rows, n8, v);
          else DotTile<false>(rows, others, n8, v);
          for (int a = 0; a < 4 && i + a < nc; ++a) {
            for (int b = k == i ? a : 0; b < 4 && k + b <= nc; ++b) {
              if (k + b == nc) acc->jtr[parameter(i + a)] += v[a][b];
              else acc->jtj[parameter(i + a)][parameter(k + b)] += v[a][b];
            }
          }
        }
      }
    }
    begin = end;
  }
  if (normal) {
    for (int i = 0; i < nt; ++i) {
      for (int k = 0; k < i; ++k) acc->jtj[i][k] = acc->jtj[k][i];
    }
  }
}

// Applies a solved step to the parameters.
void ApplyStep(const double *delta, Params *q) {
  for (int k = 0; k < 8; ++k) q->map.g[k] += delta[k];
  int ng = 10;
  if (q->box) {
    q->s[0] = std::clamp(q->s[0] + delta[8], 0.3, 3.0);
    q->s[1] += delta[9];
    q->s[2] += delta[10];
    const double len = std::hypot(q->s[1], q->s[2]);
    if (len > 24.0) {
      q->s[1] *= 24.0 / len;
      q->s[2] *= 24.0 / len;
    }
    ng = 11;
  } else {
    q->s[0] = std::clamp(q->s[0] + delta[8], 0.35, q->smax);
    q->s[1] = std::clamp(q->s[1] + delta[9], 0.35, q->smax);
  }
  for (int k = 0; k < 3; ++k) q->lev[k] += delta[ng + k];
  q->lx += delta[ng + 3];
  q->ly += delta[ng + 4];
}

bool SolveStep(const Accum &cur, bool box, double lambda, double *delta) {
  const int nt = (box ? 11 : 10) + 5;
  double a[kMaxT][kMaxT], b[kMaxT];
  for (int r = 0; r < nt; ++r) {
    const double diag = std::max(cur.jtj[r][r], 1e-9);
    for (int c = 0; c < nt; ++c) a[r][c] = cur.jtj[r][c];
    a[r][r] += lambda * diag;
    b[r] = cur.jtr[r];
  }
  return geom::SolveGauss(nt, a, b, delta);
}

// Levenberg-Marquardt over the geometry and blur; returns the final cost and leaves the best
// parameters in *p. Stops when the corners move less than `tol` pixels.
double Optimise(Fit *f, Params *p, double kcut, int max_iter, double tol, int width, double *initial_cost = nullptr) {
  Accum cur, trial;
  Evaluate(f, *p, kcut, true, &cur);
  if (initial_cost != nullptr) *initial_cost = cur.cost;
  double lambda = 1e-3;
  double prev[4][2];
  CellCorners(p->map, width, prev);
  for (int iter = 0; iter < max_iter; ++iter) {
    bool accepted = false;
    for (int attempt = 0; attempt < 6 && !accepted; ++attempt) {
      double delta[kMaxT];
      if (!SolveStep(cur, p->box, lambda, delta)) {
        lambda *= 10;
        continue;
      }
      Params q = *p;
      ApplyStep(delta, &q);
      double corners[4][2];
      CellCorners(q.map, width, corners);
      double move = 0;
      for (int k = 0; k < 4; ++k) move = std::max(move, std::hypot((corners[k][0] - prev[k][0]) * f->scale, (corners[k][1] - prev[k][1]) * f->scale));
      if (move < tol) {
        *p = q;
        return cur.cost;
      }
      Evaluate(f, q, kcut, iter + 1 < max_iter, &trial);  // the last step needs only its cost
      if (trial.n > 0 && trial.cost < cur.cost) {
        *p = q;
        std::swap(cur, trial);
        lambda = std::max(lambda / 4, 1e-7);
        accepted = true;
        for (int k = 0; k < 4; ++k) {
          prev[k][0] = corners[k][0];
          prev[k][1] = corners[k][1];
        }
      } else {
        lambda *= 5;
      }
    }
    if (!accepted) break;
  }
  return cur.cost;
}

// A tag between the steps of the polish: everything before the pixels are chosen.
struct Prepared {
  Fit *fit;  // its cells and centre; no pixels yet
  Params p;
  BoxInfo box;
  double start_corners[4][2];
  double cell_px, window, reach;
};

// Sets up the fit from the detection and estimates the blur and levels from a sparse sample.
bool Prepare(const Image *im, const Detection *det, Prepared *out) {
  const Family *fam = det->family;
  if (fam == nullptr || fam->reversed_border) return false;
  const int W = static_cast<int>(fam->width_at_border);
  if (W < 4 || W > kMaxCells || det->id < 0 || det->id >= static_cast<int>(fam->ncodes)) return false;

  static thread_local Fit fit;
  static thread_local Fit scan;
  fit.width = W;
  for (int j = 0; j < kPad; ++j) {
    for (int i = 0; i < kPad; ++i) fit.cls[j][i] = 2;
  }
  for (int j = 0; j < W; ++j) {
    for (int i = 0; i < W; ++i) fit.cls[j + 1][i + 1] = 0;
  }
  const uint64_t code = fam->codes[det->id];
  for (uint32_t b = 0; b < fam->nbits; ++b) {
    const uint32_t bx = fam->bit_x[b], by = fam->bit_y[b];
    if (bx >= static_cast<uint32_t>(W) || by >= static_cast<uint32_t>(W)) return false;
    if ((code >> (fam->nbits - 1 - b)) & 1u) fit.cls[by + 1][bx + 1] = 1;
  }

  // The detection's tag-to-pixel homography, composed with tag [-1, 1] -> cell coordinates.
  const double *H = det->H;
  const double hw = 0.5 * W;
  double m[9];  // cell -> pixel
  for (int r = 0; r < 3; ++r) {
    const double h0 = H[3 * r + 0], h1 = H[3 * r + 1], h2 = H[3 * r + 2];
    m[3 * r + 0] = h0 / hw;
    m[3 * r + 1] = h1 / hw;
    m[3 * r + 2] = h2 - h0 - h1;
  }
  double cxy[2];
  geom::QuadCentre(det->p, &cxy[0], &cxy[1]);
  const double side = geom::MeanSide(det->p);
  const double cell_px = side / W;
  if (cell_px < 1.2 || !std::isfinite(side)) return false;
  fit.cx = cxy[0];
  fit.cy = cxy[1];
  fit.scale = 0.5 * side;

  // pixel -> cell, in normalised pixel coordinates: inverse(m) * [scale 0 cx; 0 scale cy; 0 0 1].
  double minv[9];
  if (!Invert3(m, minv)) return false;
  double gn[9];
  const double tmat[9] = {fit.scale, 0, fit.cx, 0, fit.scale, fit.cy, 0, 0, 1};
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) gn[3 * r + c] = minv[3 * r] * tmat[c] + minv[3 * r + 1] * tmat[3 + c] + minv[3 * r + 2] * tmat[6 + c];
  }
  if (std::fabs(gn[8]) < 1e-12) return false;
  Params &p = out->p;
  p = Params();
  for (int k = 0; k < 8; ++k) p.map.g[k] = gn[k] / gn[8];
  CellCorners(p.map, W, out->start_corners);

  const int limit = MaxPixels();
  BoxInfo &box = out->box;
  box = BoxInfo();
  ComputeBox(fit, p.map, limit, im, &box);
  const int thin = box.thin;
  BuildScan(&scan, fit, p.map, cell_px, im);
  if (scan.n < 40) return false;
  const double candidates[] = {0.7, 1.2, 2.0, 3.5};
  double best_cost = 1e300, best_s = 1.0;
  double best_lev[3] = {p.lev[0], p.lev[1], p.lev[2]};
  for (int ci = 0; ci < 4; ++ci) {
    const double s = candidates[ci];
    p.s[0] = p.s[1] = s;
    FreezeScan(&scan, s);
    Coverage(&scan, p);
    double sse = 0;
    if (!FitLevels(scan, &p, &sse)) continue;
    if (sse >= best_cost) break;  // wider only gets worse
    best_cost = sse;
    best_s = s;
    std::copy(p.lev, p.lev + 3, best_lev);
  }
  p.s[0] = p.s[1] = best_s;
  std::copy(best_lev, best_lev + 3, p.lev);
  if (thin > 1 && (DevFlags() & 16) == 0) {
    // A tag too large for the working set keeps its profile fit unless it is blurred or clipped.
    size_t saturated = 0;
    for (int k = 0; k < scan.n; ++k) saturated += scan.obs[k] >= 255.0f;
    if (best_s < 1.6 && saturated * 20 < static_cast<size_t>(scan.n)) return false;
  }
  if (det->hamming > 0) {
    // A cell whose centre reads far from the level its code bit implies (covered, or a corrected bit) is left out.
    const double range = std::fabs(p.lev[1] - p.lev[0]);
    double inv_map[9];
    if (range > 8.0 && CellToNormalised(p.map, inv_map)) {
      uint8_t marked[kMaxCells][kMaxCells] = {};
      for (int j = 0; j < W; ++j) {
        for (int i = 0; i < W; ++i) {
          const double cu = i + 0.5, cv = j + 0.5;
          double nx, ny;
          geom::ProjectHomography(inv_map, cu, cv, &nx, &ny);
          const double px = nx * fit.scale + fit.cx;
          const double py = ny * fit.scale + fit.cy;
          const int ix = static_cast<int>(px), iy = static_cast<int>(py);
          if (ix < 0 || iy < 0 || ix >= im->width || iy >= im->height) continue;
          const double expected = fit.cls[j + 1][i + 1] ? p.lev[1] : p.lev[0];
          if (std::fabs(im->data[iy * im->stride + ix] - expected) > 0.3 * range) marked[j][i] = 1;
        }
      }
      for (int j = 0; j < W; ++j) {
        for (int i = 0; i < W; ++i) {
          if (marked[j][i]) fit.cls[j + 1][i + 1] = 3;
        }
      }
    }
  }
  const double window_mult = kKnobs.win_mult;
  double window = std::min(window_mult * best_s + 0.3 + kKnobs.blur_extra * std::max(0.0, best_s - 1.2), 0.75 * cell_px + 0.5);
  window = std::max(window, kKnobs.min_win);
  const double reach_s = std::min(kKnobs.smax_mult * best_s, 8.0);
  if (best_s >= 1.2) box.thin = std::max(box.thin, 2);
  p.smax = reach_s;
  out->fit = &fit;
  out->cell_px = cell_px;
  out->window = window;
  out->reach = kKnobs.reach * reach_s;
  return true;
}

// Writes the fitted mapping to the detection, unless a corner moved too far.
bool Finish(const Mapping &map, int W, double cx, double cy, double scale, double cell_px, const double start_corners[4][2], Detection *det) {
  const double hw = 0.5 * W;
  double corners[4][2];
  CellCorners(map, W, corners);
  const double limit_px = std::max(0.5, std::min(2.0, 0.3 * cell_px));
  for (int k = 0; k < 4; ++k) {
    if (!std::isfinite(corners[k][0]) || !std::isfinite(corners[k][1])) return false;
    if (std::hypot((corners[k][0] - start_corners[k][0]) * scale, (corners[k][1] - start_corners[k][1]) * scale) > limit_px) return false;
  }

  // New tag -> pixel homography: cell -> normalised pixel -> pixel, composed with tag -> cell.
  double cn[9];
  if (!CellToNormalised(map, cn)) return false;
  double mc[9];  // cell -> pixel
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      const double row[3] = {r == 0 ? scale : 0.0, r == 1 ? scale : 0.0, r == 0 ? cx : r == 1 ? cy : 1.0};
      mc[3 * r + c] = row[0] * cn[c] + row[1] * cn[3 + c] + row[2] * cn[6 + c];
    }
  }
  double *newH = det->H;
  for (int r = 0; r < 3; ++r) {
    const double c0 = mc[3 * r], c1 = mc[3 * r + 1], c2 = mc[3 * r + 2];
    newH[3 * r + 0] = c0 * hw;
    newH[3 * r + 1] = c1 * hw;
    newH[3 * r + 2] = c2 + c0 * hw + c1 * hw;
  }
  auto project = [&](double x, double y, double *ox, double *oy) {
    const double w = newH[6] * x + newH[7] * y + newH[8];
    *ox = (newH[0] * x + newH[1] * y + newH[2]) / w;
    *oy = (newH[3] * x + newH[4] * y + newH[5]) / w;
  };
  project(0, 0, &det->c[0], &det->c[1]);
  for (int k = 0; k < 4; ++k) project((k == 1 || k == 2) ? 1 : -1, (k < 2) ? 1 : -1, &det->p[k][0], &det->p[k][1]);
  return true;
}

// Chooses the pixels and fits them.
bool Solve(const Image *im, Prepared *prepared, Detection *det) {
  Fit &fit = *prepared->fit;
  Params &p = prepared->p;
  const int W = fit.width;
  BuildFit(&fit, p.map, prepared->window, prepared->reach, prepared->box, im);
  if (fit.n < 40) return false;
  Coverage(&fit, p);
  FitLevels(fit, &p);

  const double kcut = std::max(6.0, 4.0 * 1.4826 * MedianAbsResidual(fit, p));
  double start_cost = 0;
  const double tol = kKnobs.tol;
  const int iters = static_cast<int>(kKnobs.iters);
  double cost = Optimise(&fit, &p, kcut, iters, tol, W, &start_cost);

  bool moving_accepted = false;
  if (std::max(p.s[0], p.s[1]) > 1.4 && (DevFlags() & 8) == 0) {
    // A wide blur may be motion: refit with a Gaussian blur plus a straight blur segment.
    const int motion_cap = kMotionPixels;
    static thread_local Fit sub;
    Fit *mf = &fit;
    const bool thinned = fit.n > motion_cap;
    if (thinned) {
      const int k = (fit.n + motion_cap - 1) / motion_cap;
      const int m = (fit.n + k - 1) / k;
      sub.width = fit.width;
      sub.cx = fit.cx;
      sub.cy = fit.cy;
      sub.scale = fit.scale;
      std::copy(&fit.cls[0][0], &fit.cls[0][0] + kPad * kPad, &sub.cls[0][0]);
      const auto take = [&](std::vector<float> &dst, const std::vector<float> &src) {
        if (dst.size() < static_cast<size_t>(m) + 4) dst.resize(m + 4);
        for (int i = 0, idx = 0; i < m; ++i, idx += k) dst[i] = src[idx];
      };
      take(sub.x, fit.x);
      take(sub.y, fit.y);
      take(sub.obs, fit.obs);
      take(sub.u0, fit.u0);
      take(sub.v0, fit.v0);
      take(sub.gu, fit.gu);
      take(sub.gv, fit.gv);
      sub.n = m;
      mf = &sub;
    }
    const double sigma0 = 0.7;
    const double lu = std::sqrt(12.0 * std::max(p.s[0] * p.s[0] - sigma0 * sigma0, 0.5));
    const double lv = std::sqrt(12.0 * std::max(p.s[1] * p.s[1] - sigma0 * sigma0, 0.5));
    const double *g = p.map.g;
    double nux = g[0] - g[2] * g[6], nuy = g[1] - g[2] * g[7], nvx = g[3] - g[5] * g[6], nvy = g[4] - g[5] * g[7];
    const double nul = std::hypot(nux, nuy), nvl = std::hypot(nvx, nvy);
    nux /= nul;
    nuy /= nul;
    nvx /= nvl;
    nvy /= nvl;
    const double det2 = nux * nvy - nuy * nvx;
    if (std::fabs(det2) > 0.2) {
      Params moving = p;
      moving.box = true;
      moving.s[0] = sigma0;
      double best_sse = 1e300;
      Params best_start = moving;
      for (int sign = 0; sign < 2; ++sign) {
        const double a2 = lu, b2 = sign == 0 ? lv : -lv;
        moving.s[1] = (a2 * nvy - b2 * nuy) / det2;
        moving.s[2] = (nux * b2 - nvx * a2) / det2;
        const double len = std::hypot(moving.s[1], moving.s[2]);
        moving.taps = std::clamp(static_cast<int>(std::ceil(len / 1.6)), 3, 9);
        const double st = std::sqrt(sigma0 * sigma0 + len * len / 12.0);
        Freeze(mf, st, 0.5 * len);
        Coverage(mf, moving);
        double sse = 0;
        if (FitLevels(*mf, &moving, &sse) && sse < best_sse) {
          best_sse = sse;
          best_start = moving;
        }
      }
      if (best_sse < 1e300) {
        Params moving2 = best_start;
        const double len = std::hypot(moving2.s[1], moving2.s[2]);
        Freeze(mf, std::sqrt(sigma0 * sigma0 + len * len / 12.0) * 1.15, 0.6 * len);
        const double cost_moving = Optimise(mf, &moving2, kcut, 5, 2.5 * tol, W);
        Accum tmp;
        Evaluate(mf, p, kcut, false, &tmp);
        if (cost_moving < 0.97 * tmp.cost) {
          if (thinned) {
            Freeze(&fit, std::sqrt(sigma0 * sigma0 + len * len / 12.0) * 1.15, 0.6 * len);
            Optimise(&fit, &moving2, kcut, 1, 2.5 * tol, W);
          }
          p = moving2;
          moving_accepted = true;
        }
      }
    }
  }

  if (!moving_accepted && cost > start_cost) return false;
  return Finish(p.map, W, fit.cx, fit.cy, fit.scale, prepared->cell_px, prepared->start_corners, det);
}

}  // namespace

bool PolishDetection(const Image *im, Detection *det) {
  Prepared prepared;
  return Prepare(im, det, &prepared) && Solve(im, &prepared, det);
}

bool PreparePolish(const Image *im, const Detection *det, PolishTask *task) {
  Prepared prepared;
  if (DevFlags() != 0 || !Prepare(im, det, &prepared)) return false;
  const Fit &fit = *prepared.fit;
  const Params &p = prepared.p;
  const BoxInfo &box = prepared.box;
  // Both windows must stay below one cell, so that a pixel sees at most one boundary per axis.
  const double widest = std::max(prepared.window, prepared.reach) * box.gmax * 1.02;
  if (2 * widest >= 1 || p.s[0] > 1.4 || box.x1 < box.x0 || box.y1 < box.y0) return false;
  PolishTask::Gpu &g = task->gpu;
  g = PolishTask::Gpu();
  for (int k = 0; k < 8; ++k) g.g[k] = static_cast<float>(p.map.g[k]);
  g.cx = static_cast<float>(fit.cx - box.x0);
  g.cy = static_cast<float>(fit.cy - box.y0);
  g.scale = static_cast<float>(fit.scale);
  g.half_window = static_cast<float>(prepared.window);
  g.reach = static_cast<float>(prepared.reach);
  g.widest = static_cast<float>(prepared.window * box.gmax * 1.02);
  g.smax = static_cast<float>(p.smax);
  g.sigma = static_cast<float>(p.s[0]);
  g.tol = static_cast<float>(kKnobs.tol);
  g.cells = fit.width;
  g.iterations = static_cast<int>(kKnobs.iters);
  g.x0 = box.x0;
  g.y0 = box.y0;
  g.columns = box.x1 - box.x0 + 1;
  g.rows = box.y1 - box.y0 + 1;
  g.thin = box.thin;
  g.shift = std::max(1, static_cast<int>(std::lround(box.thin * 0.382)));
  for (int k = 0; k < kPad * kPad; ++k) g.cls[k / 16] |= static_cast<uint32_t>(fit.cls[k / kPad][k % kPad]) << (2 * (k % 16));
  task->cx = fit.cx;
  task->cy = fit.cy;
  task->scale = fit.scale;
  task->cell_px = prepared.cell_px;
  std::copy(&prepared.start_corners[0][0], &prepared.start_corners[0][0] + 8, &task->start_corners[0][0]);
  return true;
}

PolishOutcome FinishPolish(const PolishTask &task, const PolishFit &fit, Detection *det) {
  // A wide blur may be motion, which only PolishDetection fits.
  if (fit.status != 1 || (fit.n >= 40 && std::max(fit.p[8], fit.p[9]) > 1.4f)) return PolishOutcome::kUnsuited;
  if (fit.n < 40 || !(fit.cost <= fit.start_cost)) return PolishOutcome::kRejected;
  Mapping map;
  for (int k = 0; k < 8; ++k) map.g[k] = fit.p[k];
  return Finish(map, task.gpu.cells, task.cx, task.cy, task.scale, task.cell_px, task.start_corners, det) ? PolishOutcome::kPolished
                                                                                                          : PolishOutcome::kRejected;
}

}  // namespace apriltag_vulkan
