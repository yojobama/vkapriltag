#include "vkapriltag/PolishFit.h"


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

namespace vkat {
namespace {

constexpr int kMaxCells = 16;        // widest supported grid
constexpr int kPad = kMaxCells + 2;  // class grid with one outside row and column on each side
constexpr int kMaxC = 8;             // columns (or rows) one pixel's frozen window may hold
constexpr int kMaxJ = 11;            // homography plus up to three blur parameters
constexpr int kMotionPixels = 800;  // working-set size of the motion-blur search
constexpr int kMaxT = 16;           // all parameters: geometry, blur, three levels, two slopes
constexpr int kBlock = 256;         // pixels evaluated at a time, so that their columns stay in the L1 cache

// Most pixels the fit uses per tag.
constexpr int kMaxFitPixels = 8000;
// Extra blur width, in pixels, added to the window.
constexpr double kBlurExtra = 2.0;
// Window size as a multiple of the blur width, and the smallest window in pixels.
constexpr double kWindowMultiple = 0.8;
constexpr double kMinWindow = 0.5;
// Largest blur width as a multiple of the starting estimate.
constexpr double kMaxBlurMultiple = 1.3;
// Convergence tolerance of the parameter step, and the most iterations.
constexpr double kTolerance = 0.004;
constexpr int kIterations = 4;
// How far from the edge, in blur widths, pixels still count.
constexpr double kReach = 1.6;

#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
using V4 = __m128;

// Returns a in all four lanes.
// a: the value.
inline V4 VSet(float a) { return _mm_set1_ps(a); }

// Returns four floats loaded from memory.
// p: four values, no alignment needed.
inline V4 VLoad(const float *p) { return _mm_loadu_ps(p); }

// Stores the four lanes.
// p: room for four values.
// v: the lanes.
inline void VStore(float *p, V4 v) { _mm_storeu_ps(p, v); }

// Returns the lane-wise sum.
// a, b: the terms.
inline V4 VAdd(V4 a, V4 b) { return _mm_add_ps(a, b); }

// Returns the lane-wise difference a - b.
// a, b: the operands.
inline V4 VSub(V4 a, V4 b) { return _mm_sub_ps(a, b); }

// Returns the lane-wise product.
// a, b: the factors.
inline V4 VMul(V4 a, V4 b) { return _mm_mul_ps(a, b); }

// Returns the lane-wise quotient a / b.
// a, b: dividend and divisor.
inline V4 VDiv(V4 a, V4 b) { return _mm_div_ps(a, b); }

// Returns the lane-wise smaller value.
// a, b: the values.
inline V4 VMin(V4 a, V4 b) { return _mm_min_ps(a, b); }

// Returns the lane-wise larger value.
// a, b: the values.
inline V4 VMax(V4 a, V4 b) { return _mm_max_ps(a, b); }

// Returns the lane-wise square root.
// a: the values.
inline V4 VSqrt(V4 a) { return _mm_sqrt_ps(a); }

// Returns Acc + a * b per lane.
// Acc: the term added.
// a, b: the factors.
inline V4 VMulAdd(V4 Acc, V4 a, V4 b) { return _mm_add_ps(Acc, _mm_mul_ps(a, b)); }

// Returns a mask per lane, all ones where a >= b and zero elsewhere.
// a, b: the values compared.
inline V4 VGe(V4 a, V4 b) { return _mm_cmpge_ps(a, b); }

// Returns the bitwise and.
// a, b: the operands.
inline V4 VAnd(V4 a, V4 b) { return _mm_and_ps(a, b); }

// Returns the bitwise or.
// a, b: the operands.
inline V4 VOr(V4 a, V4 b) { return _mm_or_ps(a, b); }

// Returns a where the mask is clear, else 0.
// Mask: all ones or zero per lane.
// a: the values.
inline V4 VAndNot(V4 Mask, V4 a) { return _mm_andnot_ps(Mask, a); }

// Returns one bit per lane of a mask, lane 0 lowest.
// Mask: all ones or zero per lane.
inline int VBits(V4 Mask) { return _mm_movemask_ps(Mask); }

// Returns the values rounded towards zero.
// a: the values.
inline V4 VTrunc(V4 a) { return _mm_cvtepi32_ps(_mm_cvttps_epi32(a)); }

// Stores the values as integers, rounded towards zero.
// p: room for four integers.
// a: the values.
inline void VStoreInt(int *p, V4 a) { _mm_storeu_si128(reinterpret_cast<__m128i *>(p), _mm_cvttps_epi32(a)); }

// Transposes a 4 x 4 block in place.
// a, b, c, d: its rows.
inline void VTranspose(V4 *a, V4 *b, V4 *c, V4 *d) { _MM_TRANSPOSE4_PS(*a, *b, *c, *d); }
#elif defined(__aarch64__) || defined(_M_ARM64)
using V4 = float32x4_t;

// Returns a in all four lanes.
// a: the value.
inline V4 VSet(float a) { return vdupq_n_f32(a); }

// Returns four floats loaded from memory.
// p: four values, no alignment needed.
inline V4 VLoad(const float *p) { return vld1q_f32(p); }

// Stores the four lanes.
// p: room for four values.
// v: the lanes.
inline void VStore(float *p, V4 v) { vst1q_f32(p, v); }

// Returns the lane-wise sum.
// a, b: the terms.
inline V4 VAdd(V4 a, V4 b) { return vaddq_f32(a, b); }

// Returns the lane-wise difference a - b.
// a, b: the operands.
inline V4 VSub(V4 a, V4 b) { return vsubq_f32(a, b); }

// Returns the lane-wise product.
// a, b: the factors.
inline V4 VMul(V4 a, V4 b) { return vmulq_f32(a, b); }

// Returns the lane-wise quotient a / b.
// a, b: dividend and divisor.
inline V4 VDiv(V4 a, V4 b) { return vdivq_f32(a, b); }

// Returns the lane-wise smaller value.
// a, b: the values.
inline V4 VMin(V4 a, V4 b) { return vminq_f32(a, b); }

// Returns the lane-wise larger value.
// a, b: the values.
inline V4 VMax(V4 a, V4 b) { return vmaxq_f32(a, b); }

// Returns the lane-wise square root.
// a: the values.
inline V4 VSqrt(V4 a) { return vsqrtq_f32(a); }

// Returns Acc + a * b per lane.
// Acc: the term added.
// a, b: the factors.
inline V4 VMulAdd(V4 Acc, V4 a, V4 b) { return vfmaq_f32(Acc, a, b); }

// Returns a mask per lane, all ones where a >= b and zero elsewhere.
// a, b: the values compared.
inline V4 VGe(V4 a, V4 b) { return vreinterpretq_f32_u32(vcgeq_f32(a, b)); }

// Returns the bitwise and.
// a, b: the operands.
inline V4 VAnd(V4 a, V4 b) { return vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(a), vreinterpretq_u32_f32(b))); }

// Returns the bitwise or.
// a, b: the operands.
inline V4 VOr(V4 a, V4 b) { return vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(a), vreinterpretq_u32_f32(b))); }

// Returns a where the mask is clear, else 0.
// Mask: all ones or zero per lane.
// a: the values.
inline V4 VAndNot(V4 Mask, V4 a) { return vreinterpretq_f32_u32(vbicq_u32(vreinterpretq_u32_f32(a), vreinterpretq_u32_f32(Mask))); }

// Returns one bit per lane of a mask, lane 0 lowest.
// Mask: all ones or zero per lane.
inline int VBits(V4 Mask) {
  static const uint32_t kBit[4] = {1, 2, 4, 8};
  return static_cast<int>(vaddvq_u32(vandq_u32(vreinterpretq_u32_f32(Mask), vld1q_u32(kBit))));
}

// Returns the values rounded towards zero.
// a: the values.
inline V4 VTrunc(V4 a) { return vrndq_f32(a); }

// Stores the values as integers, rounded towards zero.
// p: room for four integers.
// a: the values.
inline void VStoreInt(int *p, V4 a) { vst1q_s32(p, vcvtq_s32_f32(a)); }

// Transposes a 4 x 4 block in place.
// a, b, c, d: its rows.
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

// Returns the vector of f(0) to f(3).
// f: gives the value of a lane.
template <typename F>
inline V4 VEach(F f) { return V4{{f(0), f(1), f(2), f(3)}}; }

// Returns a lane of a mask: all ones or zero.
// b: whether the lane is set.
inline float MaskOf(bool b) { return std::bit_cast<float>(b ? 0xFFFFFFFFu : 0u); }

// Returns the bit pattern of a float.
// f: the float.
inline uint32_t BitsOf(float f) { return std::bit_cast<uint32_t>(f); }

// Returns a in all four lanes.
// a: the value.
inline V4 VSet(float a) { return V4{{a, a, a, a}}; }

// Returns four floats loaded from memory.
// p: four values, no alignment needed.
inline V4 VLoad(const float *p) { return V4{{p[0], p[1], p[2], p[3]}}; }

// Stores the four lanes.
// p: room for four values.
// v: the lanes.
inline void VStore(float *p, V4 v) { std::copy(v.v, v.v + 4, p); }

// Returns the lane-wise sum.
// a, b: the terms.
inline V4 VAdd(V4 a, V4 b) { return VEach([&](int l) { return a.v[l] + b.v[l]; }); }

// Returns the lane-wise difference a - b.
// a, b: the operands.
inline V4 VSub(V4 a, V4 b) { return VEach([&](int l) { return a.v[l] - b.v[l]; }); }

// Returns the lane-wise product.
// a, b: the factors.
inline V4 VMul(V4 a, V4 b) { return VEach([&](int l) { return a.v[l] * b.v[l]; }); }

// Returns the lane-wise quotient a / b.
// a, b: dividend and divisor.
inline V4 VDiv(V4 a, V4 b) { return VEach([&](int l) { return a.v[l] / b.v[l]; }); }

// Returns the lane-wise smaller value.
// a, b: the values.
inline V4 VMin(V4 a, V4 b) { return VEach([&](int l) { return a.v[l] < b.v[l] ? a.v[l] : b.v[l]; }); }

// Returns the lane-wise larger value.
// a, b: the values.
inline V4 VMax(V4 a, V4 b) { return VEach([&](int l) { return a.v[l] > b.v[l] ? a.v[l] : b.v[l]; }); }

// Returns the lane-wise square root.
// a: the values.
inline V4 VSqrt(V4 a) { return VEach([&](int l) { return std::sqrt(a.v[l]); }); }

// Returns Acc + a * b per lane.
// Acc: the term added.
// a, b: the factors.
inline V4 VMulAdd(V4 Acc, V4 a, V4 b) { return VEach([&](int l) { return Acc.v[l] + a.v[l] * b.v[l]; }); }

// Returns a mask per lane, all ones where a >= b and zero elsewhere.
// a, b: the values compared.
inline V4 VGe(V4 a, V4 b) { return VEach([&](int l) { return MaskOf(a.v[l] >= b.v[l]); }); }

// Returns the bitwise and.
// a, b: the operands.
inline V4 VAnd(V4 a, V4 b) { return VEach([&](int l) { return std::bit_cast<float>(BitsOf(a.v[l]) & BitsOf(b.v[l])); }); }

// Returns the bitwise or.
// a, b: the operands.
inline V4 VOr(V4 a, V4 b) { return VEach([&](int l) { return std::bit_cast<float>(BitsOf(a.v[l]) | BitsOf(b.v[l])); }); }

// Returns a where the mask is clear, else 0.
// Mask: all ones or zero per lane.
// a: the values.
inline V4 VAndNot(V4 Mask, V4 a) {
  return VEach([&](int l) { return std::bit_cast<float>(~BitsOf(Mask.v[l]) & BitsOf(a.v[l])); });
}

// Returns one bit per lane of a mask, lane 0 lowest.
// Mask: all ones or zero per lane.
inline int VBits(V4 Mask) {
  int Bits = 0;
  for (int l = 0; l < 4; ++l) Bits |= static_cast<int>(BitsOf(Mask.v[l]) >> 31) << l;
  return Bits;
}

// Returns the values rounded towards zero.
// a: the values.
inline V4 VTrunc(V4 a) { return VEach([&](int l) { return static_cast<float>(static_cast<int>(a.v[l])); }); }

// Stores the values as integers, rounded towards zero.
// p: room for four integers.
// a: the values.
inline void VStoreInt(int *p, V4 a) {
  for (int l = 0; l < 4; ++l) p[l] = static_cast<int>(a.v[l]);
}

// Transposes a 4 x 4 block in place.
// a, b, c, d: its rows.
inline void VTranspose(V4 *a, V4 *b, V4 *c, V4 *d) {
  const V4 m[4] = {*a, *b, *c, *d};
  V4 *const pOut[4] = {a, b, c, d};
  for (int i = 0; i < 4; ++i) *pOut[i] = VEach([&](int l) { return m[l].v[i]; });
}
#endif

// Returns the lane-wise reciprocal.
// a: the values.
inline V4 VRecip(V4 a) { return VDiv(VSet(1.0f), a); }
#if defined(__aarch64__) || defined(_M_ARM64)
// Returns Acc + a * b[k] per lane.
// Acc: the term added.
// a: the first factor.
// b: holds the second factor in lane k.
template <int k>
inline V4 VMulAddLane(V4 Acc, V4 a, V4 b) { return vfmaq_laneq_f32(Acc, a, b, k); }

// Returns Acc + a * b per lane.
// Acc: the term added.
// a: the vector factor.
// b: the scalar factor.
inline V4 VMulAddN(V4 Acc, V4 a, float b) { return vfmaq_n_f32(Acc, a, b); }
#else
// Returns Acc + a * b[k] per lane.
// Acc: the term added.
// a: the first factor.
// b: holds the second factor in lane k.
template <int k>
inline V4 VMulAddLane(V4 Acc, V4 a, V4 b) {
#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
  return VMulAdd(Acc, a, _mm_shuffle_ps(b, b, k * 0x55));
#else
  return VMulAdd(Acc, a, VSet(b.v[k]));
#endif
}

// Returns Acc + a * b per lane.
// Acc: the term added.
// a: the vector factor.
// b: the scalar factor.
inline V4 VMulAddN(V4 Acc, V4 a, float b) { return VMulAdd(Acc, a, VSet(b)); }
#endif

// Stores the chosen lanes side by side; writes all four places.
// to: room for four values.
// v: the lanes.
// Bits: one bit per lane, set for those chosen.
inline void VPackStore(float *to, V4 v, int Bits) {
#if defined(__aarch64__) || defined(_M_ARM64)
  vst1q_f32(to, vreinterpretq_f32_u8(vqtbl1q_u8(vreinterpretq_u8_f32(v), vld1q_u8(kPack.Order[Bits]))));
#else
  float Lanes[4];
  VStore(Lanes, v);
  for (int l = 0; l < 4; ++l) {
    *to = Lanes[l];
    to += (Bits >> l) & 1;
  }
#endif
}

// Whether a mask is set in every lane.
#if defined(__aarch64__) || defined(_M_ARM64)
// Returns whether a mask is set in every lane.
// Mask: all ones or zero per lane.
inline bool VAll(V4 Mask) { return vminvq_u32(vreinterpretq_u32_f32(Mask)) != 0; }
#else
// Returns whether a mask is set in every lane.
// Mask: all ones or zero per lane.
inline bool VAll(V4 Mask) { return VBits(Mask) == 15; }
#endif

// Returns the sum of the four lanes.
// v: the lanes.
inline double VSum(V4 v) {
  float t[4];
  VStore(t, v);
  return (static_cast<double>(t[0]) + t[1]) + (static_cast<double>(t[2]) + t[3]);
}

// Returns in lane l the sum of the lanes of the l-th vector.
// a, b, c, d: the four vectors.
inline V4 VSum4(V4 a, V4 b, V4 c, V4 d) {
  VTranspose(&a, &b, &c, &d);
  return VAdd(VAdd(a, b), VAdd(c, d));
}

// Returns a where the mask is set and b elsewhere.
// Mask: all ones or zero per lane.
// a, b: the two choices.
inline V4 VSelect(V4 Mask, V4 a, V4 b) { return VOr(VAnd(Mask, a), VAndNot(Mask, b)); }
// The floor for values above -60, as a float; lower values give -60.
#if defined(__aarch64__) || defined(_M_ARM64)
// Returns the floor of values above -60, as floats; lower values give -60.
// a: the values.
inline V4 VFloor(V4 a) { return vrndmq_f32(VMax(a, VSet(-60.0f))); }
#else
// Returns the floor of values above -60, as floats; lower values give -60.
// a: the values.
inline V4 VFloor(V4 a) { return VSub(VTrunc(VAdd(VMax(a, VSet(-60.0f)), VSet(64.0f))), VSet(64.0f)); }
#endif

// Evaluates the standard normal distribution and density at z, clamped to [-4, 4]: Abramowitz and Stegun 26.2.17, with
// exp(-z^2 / 2) as the 16th power of a sixth-order series.
// z: the arguments.
// pCdf: receives the distribution.
// pPdf: receives the density.
inline void Normal(V4 z, V4 *pCdf, V4 *pPdf) {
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
  *pCdf = VSelect(VGe(z, VSet(0.0f)), VSub(VSet(1.0f), q), q);
  *pPdf = p;
}

// The standard normal distribution and density, tabulated over [-4, 4].
struct NormalTable {
  static constexpr int kSteps = 32;
  static constexpr int kN = 8 * kSteps + 2;
  float Cdf[kN], Pdf[kN];

  // Fills the tables.
  NormalTable() {
    for (int i = 0; i < kN; ++i) {
      const double z = -4.0 + static_cast<double>(i) / kSteps;
      const double c = 0.5 * std::erfc(-z / std::sqrt(2.0));
      const double p = std::exp(-0.5 * z * z) / std::sqrt(2.0 * 3.14159265358979323846);
      Cdf[i] = static_cast<float>(c);
      Pdf[i] = static_cast<float>(p);
    }
  }
};
const NormalTable kNormal;

// Looks up the standard normal distribution and density, interpolating linearly.
// z: the argument, clamped to the table's range.
// pCdf: receives the distribution.
// pPdf: receives the density.
inline void Lut(float z, float *pCdf, float *pPdf) {
  float t = (z + 4.0f) * NormalTable::kSteps;
  t = std::min(std::max(t, 0.0f), 8.0f * NormalTable::kSteps - 0.001f);
  const int i = static_cast<int>(t);
  const float f = t - static_cast<float>(i);
  *pCdf = kNormal.Cdf[i] + f * (kNormal.Cdf[i + 1] - kNormal.Cdf[i]);
  *pPdf = kNormal.Pdf[i] + f * (kNormal.Pdf[i + 1] - kNormal.Pdf[i]);
}

// The cell boundaries lo + 1, lo + 2, ... of one axis seen from four positions u with blur width s: the share of the
// blur below each, and its derivatives with respect to u and s.
struct Boundaries {
  V4 Share[kMaxC], du[kMaxC], ds[kMaxC];
};

// Evaluates Count boundaries of one axis at four positions.
// u: the positions, in cells.
// s: blur width, in cells.
// lo: cell below the first boundary, which is at lo + 1.
// Count: number of boundaries, at most kMaxC.
// b: receives the shares, and with Deriv the derivatives (not set otherwise, except for boundaries out of reach).
template <bool Deriv>
inline void BoundaryEval(V4 u, float s, int lo, int Count, Boundaries *b) {
  const V4 Zero = VSet(0.0f), One = VSet(1.0f);
  const V4 inv_s = VSet(1.0f / s), Minus = VSet(-1.0f / s);
  for (int t = 0; t < Count; ++t) {
    const V4 z = VMul(VSub(VSet(static_cast<float>(lo + t + 1)), u), inv_s);
    if (VAll(VGe(VMax(z, VSub(Zero, z)), VSet(4.0f)))) {
      b->Share[t] = VAnd(VGe(z, Zero), One);  // the boundary is out of reach of all four
      b->du[t] = b->ds[t] = Zero;
      continue;
    }
    V4 Pdf;
    Normal(z, &b->Share[t], &Pdf);
    if (Deriv) {
      b->du[t] = VMul(Pdf, Minus);
      b->ds[t] = VMul(b->du[t], z);
    }
  }
}

// Returns the floor as an integer; values below -60 give -60.
// x: the value.
inline int FloorI(float x) { return static_cast<int>(std::max(x, -60.0f) + 64.0f) - 64; }

struct Fit {
  int Width = 0;
  uint8_t Cls[kPad][kPad];  // [row + 1][column + 1]: 0 black, 1 white, 2 outside, 3 unknown
  double cx = 0, cy = 0, Scale = 1;
  int n = 0;
  // The pixels in order of their groups, each up to its end: windows whose classes change along u only, along v only,
  // at one boundary on both axes (all three: PlainModel), and the rest up to n (ModelPass).
  int GroupEnd[3] = {0, 0, 0};
  std::vector<float> x, y, Obs, u0, v0, gu, gv;
  std::vector<float> bu, bv;    // plain pixels: the boundary's position on each axis
  std::vector<uint8_t> Corner;  // plain pixels: the classes of the window's four cells, two bits each
  std::vector<int8_t> i0, j0;
  std::vector<uint8_t> nu, nv;
  std::vector<float> A, B, C;  // black (plus half the unknown), white (plus half the unknown), outside coverage

  // Empties the working set; the grid and the frame are kept.
  void Clear() {
    n = 0;
    std::fill(GroupEnd, GroupEnd + 3, 0);
    x.clear();
    y.clear();
    Obs.clear();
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

// Returns the class of a cell.
// f: holds the grid.
// Row, Col: the cell, from -1 to Width for the outside ring.
inline int ClassOf(const Fit &f, int Row, int Col) { return f.Cls[Row + 1][Col + 1]; }

struct Mapping {
  double g[8];  // normalised pixel -> cell: u = (g0 x + g1 y + g2) / w, v = (g3 x + g4 y + g5) / w, w = g6 x + g7 y + 1
};

// Maps a normalised pixel to cell coordinates.
// m: the mapping.
// x, y: the normalised pixel.
// u, v: receive the cell coordinates.
// w: receives the denominator.
inline void Project(const Mapping &m, double x, double y, double *u, double *v, double *w) {
  geom::ProjectHomography(m.g, 1.0, x, y, u, v, w);
}

// Inverts a 3x3 matrix. Returns false, leaving Out unchanged, if it is singular.
// a: row-major matrix.
// Out: receives the row-major inverse.
bool Invert3(const double a[9], double Out[9]) {
  const double Det = geom::Det3(a);
  if (std::fabs(Det) < 1e-300) return false;
  geom::Adjugate3(a, 1.0 / Det, Out);
  return true;
}

// Computes the cell-to-normalised-pixel matrix of a mapping (the inverse of g, with g22 = 1). Returns false if it is
// singular.
// m: the mapping.
// Out: receives the row-major matrix.
bool CellToNormalised(const Mapping &m, double Out[9]) {
  const double a[9] = {m.g[0], m.g[1], m.g[2], m.g[3], m.g[4], m.g[5], m.g[6], m.g[7], 1.0};
  return Invert3(a, Out);
}

// Gives the corners of the W x W cell square in normalised pixels, in the order (0,0), (W,0), (W,W), (0,W) in cells.
// m: the mapping; assumed invertible.
// Width: W, in cells.
// xy: receives the corners.
void CellCorners(const Mapping &m, int Width, double xy[4][2]) {
  double Inv[9];
  CellToNormalised(m, Inv);
  const double cu[4] = {0, static_cast<double>(Width), static_cast<double>(Width), 0};
  const double cv[4] = {0, 0, static_cast<double>(Width), static_cast<double>(Width)};
  for (int k = 0; k < 4; ++k) {
    geom::ProjectHomography(Inv, cu[k], cv[k], &xy[k][0], &xy[k][1]);
  }
}

struct Params {
  Mapping Map;
  bool Box = false;  // motion model: s[0] blur, (s[1], s[2]) blur segment in pixels
  int Taps = 5;
  // Gaussian model: s[0], s[1] are the blur standard deviations along the cell axes. Box model:
  // s[0] is the blur standard deviation and s[1], s[2] the motion blur extent along each axis.
  double s[3] = {1, 1, 0};
  double Lev[3] = {20, 235, 235};  // black, white, outside
  double lx = 0, ly = 0;           // relative illumination slope per normalised pixel
  double Smax = 8;                 // upper bound of the Gaussian blur widths
};

// Computes the cell position and the local scale of the mapping at a normalised pixel.
// m: the mapping.
// x, y: the normalised pixel.
// Scale: image pixels per normalised unit.
// u, v: receive the cell coordinates.
// gu, gv: receive cells per image pixel along u and v.
inline void LocalScale(const Mapping &m, double x, double y, double Scale, double *u, double *v, double *gu, double *gv) {
  double w;
  Project(m, x, y, u, v, &w);
  const double iw = 1.0 / w;
  const double Gux = (m.g[0] - *u * m.g[6]) * iw, Guy = (m.g[1] - *u * m.g[7]) * iw;
  const double Gvx = (m.g[3] - *v * m.g[6]) * iw, Gvy = (m.g[4] - *v * m.g[7]) * iw;
  *gu = std::sqrt(Gux * Gux + Guy * Guy) / Scale;
  *gv = std::sqrt(Gvx * Gvx + Gvy * Gvy) / Scale;
}

// The bounding box of the tag in the image, its largest cell-per-pixel scale and the lattice step that
// keeps the working set under `Limit` pixels.
struct BoxInfo {
  int x0 = 0, y0 = 0, x1 = -1, y1 = -1;
  double Gmax = 0;
  double Area = 0;
  int Thin = 1;
};

// Finds the tag's bounding box in the image, its largest cell-per-pixel scale and the lattice step that keeps the
// working set near or below Limit pixels.
// f: gives the width, centre and scale.
// Map: the mapping.
// Limit: most pixels wanted.
// pImage: the image, for its size.
// b: receives the result.
void ComputeBox(const Fit &f, const Mapping &Map, int Limit, const Image *pImage, BoxInfo *b) {
  const int W = f.Width;
  double Inv[9];
  CellToNormalised(Map, Inv);
  double Minx = 1e30, Miny = 1e30, Maxx = -1e30, Maxy = -1e30;
  const double Ext = 0.8;
  const double cu[4] = {-Ext, W + Ext, W + Ext, -Ext}, cv[4] = {-Ext, -Ext, W + Ext, W + Ext};
  double Gmax = 0;
  for (int k = 0; k < 4; ++k) {
    double nx, ny;
    geom::ProjectHomography(Inv, cu[k], cv[k], &nx, &ny);
    const double x = nx * f.Scale + f.cx;
    const double y = ny * f.Scale + f.cy;
    Minx = std::min(Minx, x);
    Maxx = std::max(Maxx, x);
    Miny = std::min(Miny, y);
    Maxy = std::max(Maxy, y);
    double u, v, gu, gv;
    LocalScale(Map, nx, ny, f.Scale, &u, &v, &gu, &gv);
    Gmax = std::max(Gmax, std::max(gu, gv));
  }
  b->x0 = std::max(0, static_cast<int>(std::floor(Minx)));
  b->x1 = std::min(pImage->Width - 1, static_cast<int>(std::ceil(Maxx)));
  b->y0 = std::max(0, static_cast<int>(std::floor(Miny)));
  b->y1 = std::min(pImage->Height - 1, static_cast<int>(std::ceil(Maxy)));
  b->Gmax = Gmax;
  b->Area = static_cast<double>(std::max(0, b->x1 - b->x0 + 1)) * std::max(0, b->y1 - b->y0 + 1);
  b->Thin = std::max(1, static_cast<int>(0.45 * b->Area / std::max(Limit, 1)));
}

// Takes a sparse sample of pixels beside the class-changing cell edges, for the blur scan.
// pScan: receives the sample, with the grid and frame of f.
// f: gives the grid, centre and scale.
// Map: the mapping.
// CellPx: cell size in pixels.
// pImage: the image.
void BuildScan(Fit *pScan, const Fit &f, const Mapping &Map, double CellPx, const Image *pImage) {
  const int W = f.Width;
  pScan->Clear();
  // Where the samples lie, in cells.
  constexpr int kMost = 4 * (kMaxCells + 1) * kMaxCells + 4;
  thread_local float g_CellU[kMost], CellV[kMost];
  const float InvCell = static_cast<float>(1.0 / CellPx);
  const float Offset[4] = {-4.2f * InvCell, 1.4f * InvCell, -1.4f * InvCell, 4.2f * InvCell};
  int Count = 0;
  for (int AxisIndex = 0; AxisIndex < 2; ++AxisIndex) {
    for (int Line = 0; Line <= W; ++Line) {
      for (int Pos = 0; Pos < W; ++Pos) {
        // Class on the low and high side of the unit edge at `Line` beside position Pos.
        const int lo = AxisIndex == 0 ? f.Cls[Pos + 1][Line] : f.Cls[Line][Pos + 1];
        const int hi = AxisIndex == 0 ? f.Cls[Pos + 1][Line + 1] : f.Cls[Line + 1][Pos + 1];
        if (lo == hi || lo == 3 || hi == 3) continue;
        for (int Along = 0; Along < 2; ++Along, ++Count) {
          const float a = static_cast<float>(Pos) + (Along == 0 ? 0.3f : 0.7f), d = static_cast<float>(Line) + Offset[Count & 3];
          g_CellU[Count] = AxisIndex == 0 ? d : a;
          CellV[Count] = AxisIndex == 0 ? a : d;
        }
      }
    }
  }
  for (int k = Count; k < Count + 4; ++k) g_CellU[k] = CellV[k] = 0;
  const size_t Room = static_cast<size_t>(Count) + 8;  // read and written in fours
  for (auto *v : {&pScan->x, &pScan->y, &pScan->Obs, &pScan->u0, &pScan->v0, &pScan->gu, &pScan->gv, &pScan->bu, &pScan->bv}) v->resize(Room);
  pScan->Corner.resize(Room);

  double Inv[9];
  CellToNormalised(Map, Inv);
  V4 ToPixel[9], g[8];
  for (int k = 0; k < 9; ++k) ToPixel[k] = VSet(static_cast<float>(Inv[k]));
  for (int k = 0; k < 8; ++k) g[k] = VSet(static_cast<float>(Map.g[k]));
  const V4 One = VSet(1.0f), Half = VSet(0.5f), Zero = VSet(0.0f), Scale = VSet(static_cast<float>(f.Scale));
  const V4 InvScale = VSet(static_cast<float>(1.0 / f.Scale)), cx = VSet(static_cast<float>(f.cx)), cy = VSet(static_cast<float>(f.cy));
  const V4 Width = VSet(static_cast<float>(pImage->Width)), Height = VSet(static_cast<float>(pImage->Height)), UnderOne = VSet(0.999f);
  int n = 0;
  for (int First = 0; First < Count; First += 4) {
    const V4 u = VLoad(g_CellU + First), v = VLoad(CellV + First);
    const V4 iz = VDiv(One, VMulAdd(VMulAdd(ToPixel[8], ToPixel[6], u), ToPixel[7], v));
    const V4 X = VMulAdd(cx, VMul(VMulAdd(VMulAdd(ToPixel[2], ToPixel[0], u), ToPixel[1], v), iz), Scale);
    const V4 Y = VMulAdd(cy, VMul(VMulAdd(VMulAdd(ToPixel[5], ToPixel[3], u), ToPixel[4], v), iz), Scale);
    int Bits = VBits(VAnd(VAnd(VGe(X, Zero), VGe(Y, Zero)), VAnd(VGe(Width, VAdd(X, UnderOne)), VGe(Height, VAdd(Y, UnderOne)))));
    if (Count - First < 4) Bits &= (1 << (Count - First)) - 1;
    if (Bits == 0) continue;
    // The model at the pixel's centre.
    const V4 px = VTrunc(X), py = VTrunc(Y);
    const V4 x = VMul(VSub(VAdd(px, Half), cx), InvScale), y = VMul(VSub(VAdd(py, Half), cy), InvScale);
    const V4 iw = VDiv(One, VMulAdd(VMulAdd(One, g[6], x), g[7], y));
    const V4 pu = VMul(VMulAdd(VMulAdd(g[2], g[0], x), g[1], y), iw), pv = VMul(VMulAdd(VMulAdd(g[5], g[3], x), g[4], y), iw);
    const V4 Gux = VSub(g[0], VMul(pu, g[6])), Guy = VSub(g[1], VMul(pu, g[7])), Gvx = VSub(g[3], VMul(pv, g[6])), Gvy = VSub(g[4], VMul(pv, g[7]));
    const V4 PerPixel = VMul(iw, InvScale);
    float Lanes[8][4];
    VStore(Lanes[0], x);
    VStore(Lanes[1], y);
    VStore(Lanes[2], pu);
    VStore(Lanes[3], pv);
    VStore(Lanes[4], VMul(VSqrt(VMulAdd(VMul(Gux, Gux), Guy, Guy)), PerPixel));
    VStore(Lanes[5], VMul(VSqrt(VMulAdd(VMul(Gvx, Gvx), Gvy, Gvy)), PerPixel));
    VStore(Lanes[6], px);
    VStore(Lanes[7], py);
    for (int l = 0; l < 4; ++l) {
      if (((Bits >> l) & 1) == 0) continue;
      pScan->x[n] = Lanes[0][l];
      pScan->y[n] = Lanes[1][l];
      pScan->u0[n] = Lanes[2][l];
      pScan->v0[n] = Lanes[3][l];
      pScan->gu[n] = Lanes[4][l];
      pScan->gv[n] = Lanes[5][l];
      pScan->Obs[n++] = static_cast<float>(pImage->pData[static_cast<size_t>(Lanes[7][l]) * pImage->Stride + static_cast<size_t>(Lanes[6][l])]);
    }
  }
  pScan->n = n;
  pScan->Width = W;
  std::copy(&f.Cls[0][0], &f.Cls[0][0] + kPad * kPad, &pScan->Cls[0][0]);
  pScan->cx = f.cx;
  pScan->cy = f.cy;
  pScan->Scale = f.Scale;
}

// What the classes at the four corners of a window say: whether it holds more than one and no unknown one, and the
// pixel's group (Fit::GroupEnd).
struct ClassTable {
  bool Mixed[256];
  uint8_t Group[256];

  // Fills both tables.
  ClassTable() {
    for (int Code = 0; Code < 256; ++Code) {
      Mixed[Code] = Code != (Code & 3) * 0x55 && (Code & (Code >> 1) & 0x55) == 0;
      Group[Code] = ((Code ^ (Code >> 4)) & 0x0F) == 0 ? 0 : ((Code ^ (Code >> 2)) & 0x33) == 0 ? 1 : 2;
    }
  }
};
const ClassTable kClasses;

// Builds the working set: pixels whose window touches more than one known cell class and no unknown cell, on the
// lattice of Bounds.Thin, with the cell window of each pixel frozen.
// f: receives the pixels; its grid, centre and scale must be set.
// Map: the mapping.
// HalfWindowPx: half width of the window that selects pixels, in pixels.
// ReachPx: half width of the frozen cell window, in pixels.
// Bounds: from ComputeBox.
// pImage: the image.
void BuildFit(Fit *f, const Mapping &Map, double HalfWindowPx, double ReachPx, const BoxInfo &Bounds, const Image *pImage) {
  const int W = f->Width;
  f->n = 0;
  if (Bounds.x1 < Bounds.x0 || Bounds.y1 < Bounds.y0) return;
  const float g0 = static_cast<float>(Map.g[0]), g1 = static_cast<float>(Map.g[1]), g2 = static_cast<float>(Map.g[2]);
  const float g3 = static_cast<float>(Map.g[3]), g4 = static_cast<float>(Map.g[4]), g5 = static_cast<float>(Map.g[5]);
  const float g6 = static_cast<float>(Map.g[6]), g7 = static_cast<float>(Map.g[7]);
  const float InvScale = static_cast<float>(1.0 / f->Scale);
  const float hw = static_cast<float>(HalfWindowPx);
  const float Reach = static_cast<float>(ReachPx);
  const float Rmax = hw * static_cast<float>(Bounds.Gmax) * 1.02f;
  const float Ext = 0.8f, Lim = static_cast<float>(W) + Ext;
  const float Cxf = static_cast<float>(f->cx), Cyf = static_cast<float>(f->cy);
  const int k = Bounds.Thin;
  const int lr = std::max(1, static_cast<int>(std::lround(k * 0.382)));
  const int x0 = Bounds.x0, x1 = Bounds.x1;
  const int Width = (x1 - x0) / k + 2;
  const size_t Cap = static_cast<size_t>(Bounds.y1 - Bounds.y0 + 1) * static_cast<size_t>(Width) + 4;  // read in fours
  const auto Grow = [Cap](auto &v) {
    if (v.size() < Cap) v.resize(Cap);
  };
  Grow(f->x);
  Grow(f->y);
  Grow(f->Obs);
  Grow(f->u0);
  Grow(f->v0);
  Grow(f->gu);
  Grow(f->gv);
  Grow(f->i0);
  Grow(f->j0);
  Grow(f->nu);
  Grow(f->nv);
  Grow(f->A);
  Grow(f->B);
  Grow(f->C);
  Grow(f->bu);
  Grow(f->bv);
  Grow(f->Corner);
  // Pixels near a boundary, in image order, and what the second pass finds out about them.
  struct Candidate {
    float gu, gv, bu, bv;
    int8_t lo[2], hi[2];
    uint8_t Corner;
  };
  thread_local std::vector<float> cx, cy, Cobs, cu, cv, Ciw, Ccol;
  thread_local std::vector<Candidate> g_Found;
  thread_local std::vector<int> g_Member[4];  // the kept candidates of each group
  for (auto *v : {&cx, &cy, &Cobs, &cu, &cv, &Ciw, &Ccol}) Grow(*v);
  Grow(g_Found);
  for (auto &Group : g_Member) Grow(Group);
  int Candidates = 0;
  const V4 Vext = VSet(-Ext), Vlim = VSet(Lim), vr = VSet(Rmax), Vhw = VSet(hw), Vreach = VSet(Reach);
  const V4 Low = VSet(-1.0f), High = VSet(static_cast<float>(W)), Vis = VSet(InvScale);
  const V4 vg0 = VSet(g0), vg1 = VSet(g1), vg3 = VSet(g3), vg4 = VSet(g4), vg6 = VSet(g6), vg7 = VSet(g7);
  static const float kLane[4] = {0, 1, 2, 3};
  const V4 Lane = VLoad(kLane);
  // The classes at the corners of a window that starts at cell (i, j) and is one or two cells wide and high.
  uint8_t Corners[2][2][kPad][kPad];
  for (int dv = 0; dv < 2; ++dv) {
    for (int du = 0; du < 2; ++du) {
      for (int j = 0; j < W + 2; ++j) {
        for (int i = 0; i < W + 2; ++i) {
          const int je = std::min(j + dv, W + 1), ie = std::min(i + du, W + 1);
          Corners[dv][du][j][i] =
              static_cast<uint8_t>(f->Cls[j][i] | f->Cls[j][ie] << 2 | f->Cls[je][i] << 4 | f->Cls[je][ie] << 6);
        }
      }
    }
  }
  const V4 Clear = VSet(1.0f - 2.0f * Rmax);
  const double CellLo = -Ext, CellHi = Lim;
  for (int py = Bounds.y0; py <= Bounds.y1; ++py) {
    const uint8_t *pRow = pImage->pData + static_cast<size_t>(py) * pImage->Stride;
    const float y = (static_cast<float>(py) + 0.5f - Cyf) * InvScale;
    const V4 a0 = VSet(g1 * y + g2), b0 = VSet(g4 * y + g5), c0 = VSet(g7 * y + 1.0f);
    const int Off = ((-(py * lr)) % k + k) % k;
    const int Xfirst = x0 + (((Off - x0) % k) + k) % k;
    if (Xfirst > x1) continue;
    // The row's part inside the four lines u, v = -Ext and u, v = Lim, with a pixel to spare; `Inside` is exact.
    double From = -1e9, to = 1e9;
    const double yd = y, wd = Map.g[7] * yd + 1.0;
    for (int Side = 0; Side < 4; ++Side) {
      const double *pLine = Side < 2 ? Map.g : Map.g + 3;
      const double Sign = (Side & 1) == 0 ? 1.0 : -1.0, Bound = (Side & 1) == 0 ? CellLo : CellHi;
      const double at0 = Sign * (pLine[1] * yd + pLine[2] - Bound * wd), Slope = Sign * (pLine[0] - Bound * Map.g[6]);
      if (Slope > 1e-9) From = std::max(From, -at0 / Slope);
      else if (Slope < -1e-9) to = std::min(to, -at0 / Slope);
    }
    const double Step = k / f->Scale, Origin = (Xfirst + 0.5 - f->cx) / f->Scale;
    const int Last = (x1 - Xfirst) / k;
    const int Start = static_cast<int>(std::clamp((From - Origin) / Step - 1.0, 0.0, Last + 1.0));
    const int Count = static_cast<int>(std::clamp((to - Origin) / Step + 2.0, 0.0, Last + 1.0));
    const V4 xs = VSet((static_cast<float>(Xfirst) + 0.5f - Cxf) * InvScale);
    const V4 Xstep = VSet(static_cast<float>(k) * InvScale);
    int at = Candidates;
    for (int i = Start; i < Count; i += 4) {
      const V4 x = VMulAdd(xs, VAdd(VSet(static_cast<float>(i)), Lane), Xstep);
      const V4 iw = VRecip(VMulAdd(c0, vg6, x));
      const V4 u = VMul(VMulAdd(a0, vg0, x), iw), v = VMul(VMulAdd(b0, vg3, x), iw);
      const V4 Inside = VAnd(VAnd(VGe(u, Vext), VGe(Vlim, u)), VAnd(VGe(v, Vext), VGe(Vlim, v)));
      // Whether the widest window lies within one cell on both axes.
      const V4 ul = VSub(u, vr), vl = VSub(v, vr);
      const V4 Same = VAnd(VGe(Clear, VSub(ul, VFloor(ul))), VGe(Clear, VSub(vl, VFloor(vl))));
      int Bits = VBits(VAndNot(Same, Inside));
      if (Count - i < 4) Bits &= (1 << (Count - i)) - 1;
      const V4 Column = VAdd(VSet(static_cast<float>(i)), Lane);
      VPackStore(&cx[at], x, Bits);
      VPackStore(&cu[at], u, Bits);
      VPackStore(&cv[at], v, Bits);
      VPackStore(&Ciw[at], iw, Bits);
      VPackStore(&Ccol[at], Column, Bits);
      at += kPack.Count[Bits];
    }
    for (int c = Candidates; c < at; ++c) {
      cy[c] = y;
      Cobs[c] = static_cast<float>(pRow[Xfirst + static_cast<int>(Ccol[c]) * k]);
    }
    Candidates = at;
  }

  int Members[4] = {0, 0, 0, 0};
  for (int First = 0; First < Candidates; First += 4) {
    const V4 u = VLoad(&cu[First]), v = VLoad(&cv[First]), iw = VLoad(&Ciw[First]);
    const V4 Gux = VMul(VSub(vg0, VMul(u, vg6)), iw), Guy = VMul(VSub(vg1, VMul(u, vg7)), iw);
    const V4 Gvx = VMul(VSub(vg3, VMul(v, vg6)), iw), Gvy = VMul(VSub(vg4, VMul(v, vg7)), iw);
    const V4 gu = VMul(VSqrt(VMulAdd(VMul(Gux, Gux), Guy, Guy)), Vis);
    const V4 gv = VMul(VSqrt(VMulAdd(VMul(Gvx, Gvx), Gvy, Gvy)), Vis);
    const auto Cells = [&](V4 Pos, V4 Radius, int *pFrom, int *to) {
      VStoreInt(pFrom, VMin(VMax(VFloor(VSub(Pos, Radius)), Low), High));
      VStoreInt(to, VMin(VMax(VFloor(VAdd(Pos, Radius)), Low), High));
    };
    int i0[4], i1[4], j0[4], j1[4], Ulo[4], Uhi[4], Vlo[4], Vhi[4];
    Cells(u, VMul(Vhw, gu), i0, i1);
    Cells(v, VMul(Vhw, gv), j0, j1);
    Cells(u, VMul(Vreach, gu), Ulo, Uhi);
    Cells(v, VMul(Vreach, gv), Vlo, Vhi);
    float Fgu[4], Fgv[4];
    VStore(Fgu, gu);
    VStore(Fgv, gv);
    const int Lanes = std::min(Candidates - First, 4);
    for (int l = 0; l < Lanes; ++l) {
      Candidate &c = g_Found[First + l];
      c.gu = Fgu[l];
      c.gv = Fgv[l];
      const int Wide = i1[l] - i0[l], Tall = j1[l] - j0[l];
      bool Keep;
      if (Wide <= 1 && Tall <= 1) {
        Keep = kClasses.Mixed[Corners[Tall][Wide][j0[l] + 1][i0[l] + 1]];
      } else {
        const int Start = ClassOf(*f, j0[l], i0[l]);
        bool Varies = false, Unknown = false;
        for (int j = j0[l]; j <= j1[l]; ++j) {
          for (int ii = i0[l]; ii <= i1[l]; ++ii) {
            const int cl = ClassOf(*f, j, ii);
            Varies |= cl != Start;
            Unknown |= cl == 3;
          }
        }
        Keep = Varies && !Unknown;
      }
      int lo[2] = {Ulo[l], Vlo[l]}, hi[2] = {Uhi[l], Vhi[l]};
      const int du = hi[0] - lo[0], dv = hi[1] - lo[1];
      int Group = 3;
      if (du <= 1 && dv <= 1) {
        // An axis without a boundary has the same cell on both sides of an arbitrary one.
        c.bu = static_cast<float>(lo[0] + 1);
        c.bv = static_cast<float>(lo[1] + 1);
        c.Corner = Corners[dv][du][lo[1] + 1][lo[0] + 1];
        Group = kClasses.Group[c.Corner];
      } else {
        for (int AxisIndex = 0; AxisIndex < 2; ++AxisIndex) {
          if (hi[AxisIndex] - lo[AxisIndex] + 1 > kMaxC) {
            const int Mid = std::clamp(FloorI(AxisIndex == 0 ? cu[First + l] : cv[First + l]), -1, W);
            lo[AxisIndex] = std::max(lo[AxisIndex], Mid - (kMaxC - 1) / 2);
            hi[AxisIndex] = std::min(hi[AxisIndex], lo[AxisIndex] + kMaxC - 1);
          }
          c.lo[AxisIndex] = static_cast<int8_t>(lo[AxisIndex]);
          c.hi[AxisIndex] = static_cast<int8_t>(hi[AxisIndex]);
        }
      }
      g_Member[Group][static_cast<size_t>(Members[Group])] = First + l;
      Members[Group] += Keep;
    }
  }

  int Out = 0;
  for (int Group = 0; Group < 4; ++Group) {
    for (int m = 0; m < Members[Group]; ++m, ++Out) {
      const int c = g_Member[Group][m];
      const Candidate &o = g_Found[c];
      f->x[Out] = cx[c];
      f->y[Out] = cy[c];
      f->Obs[Out] = Cobs[c];
      f->u0[Out] = cu[c];
      f->v0[Out] = cv[c];
      f->gu[Out] = o.gu;
      f->gv[Out] = o.gv;
      if (Group < 3) {
        f->bu[Out] = o.bu;
        f->bv[Out] = o.bv;
        f->Corner[Out] = o.Corner;
      } else {
        f->i0[Out] = o.lo[0];
        f->j0[Out] = o.lo[1];
        f->nu[Out] = static_cast<uint8_t>(o.hi[0] - o.lo[0] + 1);
        f->nv[Out] = static_cast<uint8_t>(o.hi[1] - o.lo[1] + 1);
      }
    }
    if (Group < 3) f->GroupEnd[Group] = Out;
  }
  f->n = Out;
}

// Fixes each pixel's column and row window for blur widths up to SigmaPx and puts every pixel in the ModelPass group.
// f: the working set.
// SigmaPx: largest blur width, in pixels.
// ExtraPx: added to the reach, in pixels.
void Freeze(Fit *f, double SigmaPx, double ExtraPx = 0) {
  const int W = f->Width;
  std::fill(f->GroupEnd, f->GroupEnd + 3, 0);
  const float Reach = static_cast<float>(kReach * SigmaPx + ExtraPx);
  f->i0.resize(f->n);
  f->j0.resize(f->n);
  f->nu.resize(f->n);
  f->nv.resize(f->n);
  for (int Idx = 0; Idx < f->n; ++Idx) {
    for (int AxisIndex = 0; AxisIndex < 2; ++AxisIndex) {
      const float Pos = AxisIndex == 0 ? f->u0[Idx] : f->v0[Idx];
      const float rr = Reach * (AxisIndex == 0 ? f->gu[Idx] : f->gv[Idx]);
      int lo = std::clamp(FloorI(Pos - rr), -1, W);
      int hi = std::clamp(FloorI(Pos + rr), -1, W);
      if (hi - lo + 1 > kMaxC) {
        const int Mid = std::clamp(FloorI(Pos), -1, W);
        lo = std::max(lo, Mid - (kMaxC - 1) / 2);
        hi = std::min(hi, lo + kMaxC - 1);
      }
      if (AxisIndex == 0) {
        f->i0[Idx] = static_cast<int8_t>(lo);
        f->nu[Idx] = static_cast<uint8_t>(hi - lo + 1);
      } else {
        f->j0[Idx] = static_cast<int8_t>(lo);
        f->nv[Idx] = static_cast<uint8_t>(hi - lo + 1);
      }
    }
  }
  const size_t Padded = static_cast<size_t>(f->n) + 4;
  if (f->A.size() < Padded) f->A.resize(Padded);
  if (f->B.size() < Padded) f->B.resize(Padded);
  if (f->C.size() < Padded) f->C.resize(Padded);
}

// For the four classes at the corners of a plain pixel's window, the black (or white) coverage as a polynomial
// c + cu a + cv b + cuv a b in the lower column's share a and the lower row's share b.
struct CornerTable {
  float Black[256][4], White[256][4];
  float OneAxis[2][256][4];  // classes that change along u only or v only: black at share 0, its slope, and white's

  // Fills the tables.
  CornerTable() {
    static const float kBlack[4] = {1, 0, 0, 0.5f}, kWhite[4] = {0, 1, 0, 0.5f};
    for (int Code = 0; Code < 256; ++Code) {
      const int c00 = Code & 3, c10 = (Code >> 2) & 3, c01 = (Code >> 4) & 3, c11 = Code >> 6;
      const auto Fill = [&](const float *pShare, float *pOut) {
        pOut[0] = pShare[c11];
        pOut[1] = pShare[c01] - pShare[c11];
        pOut[2] = pShare[c10] - pShare[c11];
        pOut[3] = pShare[c00] - pShare[c10] - pShare[c01] + pShare[c11];
      };
      Fill(kBlack, Black[Code]);
      Fill(kWhite, White[Code]);
      for (int AxisIndex = 0; AxisIndex < 2; ++AxisIndex) {
        float *pOut = OneAxis[AxisIndex][Code];
        pOut[0] = Black[Code][0];
        pOut[1] = Black[Code][1 + AxisIndex];
        pOut[2] = White[Code][0];
        pOut[3] = White[Code][1 + AxisIndex];
      }
    }
  }
};
const CornerTable kCorners;

// The geometry and blur parameters with a derivative that is not zero, by group.
constexpr int kAxisColumns[2][6] = {{0, 1, 2, 6, 7, 8}, {3, 4, 5, 6, 7, 9}};
constexpr int kAllColumns[kMaxJ] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10};

// Does what PlainModel does for pixels whose classes change along one axis only (Axis 0: u, 1: v), with the columns of
// kAxisColumns. Writes up to three pixels past the end.
// f: the working set; A, B and C receive the coverages.
// p: the parameters.
// Begin, End: the pixels, End excluded.
// Jb: receives the derivatives, End - Begin per column; not used without Deriv.
// js: distance from one column of Jb to the next, in values.
template <bool Deriv, int Axis>
void OneAxisModel(Fit *f, const Params &p, int Begin, int End, float *Jb, size_t js) {
  const V4 One = VSet(1.0f), Zero = VSet(0.0f);
  const double *g = p.Map.g + 3 * Axis;
  const V4 n0 = VSet(static_cast<float>(g[0])), n1 = VSet(static_cast<float>(g[1])), n2 = VSet(static_cast<float>(g[2]));
  const V4 g6 = VSet(static_cast<float>(p.Map.g[6])), g7 = VSet(static_cast<float>(p.Map.g[7]));
  const V4 Blur = VSet(static_cast<float>(p.s[Axis]));
  const V4 Black = VSet(static_cast<float>(p.Lev[0] - p.Lev[2])), White = VSet(static_cast<float>(p.Lev[1] - p.Lev[2]));
  const float *pScale = Axis == 0 ? f->gu.data() : f->gv.data(), *pEdge = Axis == 0 ? f->bu.data() : f->bv.data();
  // Held in locals, or every store makes the compiler load the pointers again.
  const float *in_x = f->x.data(), *in_y = f->y.data();
  float *pOutA = f->A.data(), *pOutB = f->B.data(), *pOutC = f->C.data();
  const uint8_t *pInCorner = f->Corner.data();
  for (int Idx = Begin; Idx < End; Idx += 4) {
    const V4 x = VLoad(in_x + Idx), y = VLoad(in_y + Idx), gs = VLoad(pScale + Idx);
    const V4 iw = VRecip(VMulAdd(VMulAdd(One, g6, x), g7, y));
    const V4 u = VMul(VMulAdd(VMulAdd(n2, n0, x), n1, y), iw);
    const V4 inv_s = VRecip(VMul(Blur, gs));
    const V4 z = VMul(VSub(VLoad(pEdge + Idx), u), inv_s);
    V4 a, Pdf;
    Normal(z, &a, &Pdf);
    const uint8_t *pCode = pInCorner + Idx;
    const auto &Table = kCorners.OneAxis[Axis];
    V4 k0 = VLoad(Table[pCode[0]]), k1 = VLoad(Table[pCode[1]]), w0 = VLoad(Table[pCode[2]]), w1 = VLoad(Table[pCode[3]]);
    VTranspose(&k0, &k1, &w0, &w1);
    const V4 A = VMulAdd(k0, k1, a), B = VMulAdd(w0, w1, a);
    VStore(pOutA + Idx, A);
    VStore(pOutB + Idx, B);
    VStore(pOutC + Idx, VSub(VSub(One, A), B));
    if (Deriv) {
      const V4 pu = VMul(VSub(Zero, VMul(Pdf, inv_s)), VMulAdd(VMul(Black, k1), White, w1));
      const V4 xi = VMul(x, iw), yi = VMul(y, iw);
      const V4 q = VSub(Zero, VMul(pu, u));
      float *pCol = Jb + (Idx - Begin);
      VStore(pCol, VMul(pu, xi));
      VStore(pCol + js, VMul(pu, yi));
      VStore(pCol + 2 * js, VMul(pu, iw));
      VStore(pCol + 3 * js, VMul(q, xi));
      VStore(pCol + 4 * js, VMul(q, yi));
      VStore(pCol + 5 * js, VMul(VMul(z, pu), gs));
    }
  }
}

// Evaluates the model at plain pixels, four at a time: class coverages and, with Deriv, the derivatives of the base
// prediction as ModelPass gives them. Writes up to three pixels past the end.
// f: the working set; A, B and C receive the coverages.
// p: the parameters.
// Begin, End: the pixels, End excluded.
// Jb: receives the derivatives; not used without Deriv.
// js: distance from one column of Jb to the next, in values.
template <bool Deriv>
void PlainModel(Fit *f, const Params &p, int Begin, int End, float *Jb, size_t js) {
  const V4 One = VSet(1.0f);
  V4 g[8];
  for (int k = 0; k < 8; ++k) g[k] = VSet(static_cast<float>(p.Map.g[k]));
  const V4 s0 = VSet(static_cast<float>(p.s[0])), s1 = VSet(static_cast<float>(p.s[1]));
  const V4 Black = VSet(static_cast<float>(p.Lev[0] - p.Lev[2])), White = VSet(static_cast<float>(p.Lev[1] - p.Lev[2]));
  // Held in locals, or every store makes the compiler load the pointers again.
  const float *in_x = f->x.data(), *in_y = f->y.data(), *in_gu = f->gu.data(), *in_gv = f->gv.data(), *in_bu = f->bu.data(), *in_bv = f->bv.data();
  float *pOutA = f->A.data(), *pOutB = f->B.data(), *pOutC = f->C.data();
  const uint8_t *pInCorner = f->Corner.data();
  for (int Idx = Begin; Idx < End; Idx += 4) {
    const V4 x = VLoad(in_x + Idx), y = VLoad(in_y + Idx);
    const V4 iw = VRecip(VMulAdd(VMulAdd(One, g[6], x), g[7], y));
    const V4 u = VMul(VMulAdd(VMulAdd(g[2], g[0], x), g[1], y), iw), v = VMul(VMulAdd(VMulAdd(g[5], g[3], x), g[4], y), iw);
    const V4 inv_su = VRecip(VMul(s0, VLoad(in_gu + Idx))), inv_sv = VRecip(VMul(s1, VLoad(in_gv + Idx)));
    const V4 zu = VMul(VSub(VLoad(in_bu + Idx), u), inv_su), zv = VMul(VSub(VLoad(in_bv + Idx), v), inv_sv);
    V4 a, b, Pdu, Pdv;
    Normal(zu, &a, &Pdu);
    Normal(zv, &b, &Pdv);
    const uint8_t *pCode = pInCorner + Idx;
    V4 k0 = VLoad(kCorners.Black[pCode[0]]), ku = VLoad(kCorners.Black[pCode[1]]);
    V4 kv = VLoad(kCorners.Black[pCode[2]]), Kuv = VLoad(kCorners.Black[pCode[3]]);
    VTranspose(&k0, &ku, &kv, &Kuv);
    V4 w0 = VLoad(kCorners.White[pCode[0]]), wu = VLoad(kCorners.White[pCode[1]]);
    V4 wv = VLoad(kCorners.White[pCode[2]]), Wuv = VLoad(kCorners.White[pCode[3]]);
    VTranspose(&w0, &wu, &wv, &Wuv);
    const V4 Kda = VMulAdd(ku, Kuv, b), Wda = VMulAdd(wu, Wuv, b);  // derivatives with respect to a
    const V4 A = VMulAdd(VMulAdd(k0, kv, b), Kda, a), B = VMulAdd(VMulAdd(w0, wv, b), Wda, a);
    VStore(pOutA + Idx, A);
    VStore(pOutB + Idx, B);
    VStore(pOutC + Idx, VSub(VSub(One, A), B));
    if (Deriv) {
      const V4 Kdb = VMulAdd(kv, Kuv, a), Wdb = VMulAdd(wv, Wuv, a);
      const V4 Zero = VSet(0.0f);
      const V4 pu = VMul(VSub(Zero, VMul(Pdu, inv_su)), VMulAdd(VMul(Black, Kda), White, Wda));
      const V4 pv = VMul(VSub(Zero, VMul(Pdv, inv_sv)), VMulAdd(VMul(Black, Kdb), White, Wdb));
      const V4 xi = VMul(x, iw), yi = VMul(y, iw);
      const V4 q = VSub(Zero, VMulAdd(VMul(pu, u), pv, v));
      float *pCol = Jb + (Idx - Begin);
      VStore(pCol, VMul(pu, xi));
      VStore(pCol + js, VMul(pu, yi));
      VStore(pCol + 2 * js, VMul(pu, iw));
      VStore(pCol + 3 * js, VMul(pv, xi));
      VStore(pCol + 4 * js, VMul(pv, yi));
      VStore(pCol + 5 * js, VMul(pv, iw));
      VStore(pCol + 6 * js, VMul(q, xi));
      VStore(pCol + 7 * js, VMul(q, yi));
      VStore(pCol + 8 * js, VMul(VMul(zu, pu), VLoad(in_gu + Idx)));
      VStore(pCol + 9 * js, VMul(VMul(zv, pv), VLoad(in_gv + Idx)));
    }
  }
}

// Evaluates the model at pixels with any window: class coverages and, with Deriv, the derivatives of the base
// prediction (levels p.Lev, unknown cells at the mid-level) with respect to the parameters. Box selects the motion blur
// model.
// f: the working set; A, B and C receive the coverages.
// p: the parameters.
// Begin, End: the pixels, End excluded.
// Jb: receives the derivatives, one column per parameter; not used without Deriv.
// js: distance from one column of Jb to the next, in values.
template <bool Box, bool Deriv>
void ModelPass(Fit *f, const Params &p, int Begin, int End, float *Jb, size_t js) {
  const float g0 = static_cast<float>(p.Map.g[0]), g1 = static_cast<float>(p.Map.g[1]), g2 = static_cast<float>(p.Map.g[2]);
  const float g3 = static_cast<float>(p.Map.g[3]), g4 = static_cast<float>(p.Map.g[4]), g5 = static_cast<float>(p.Map.g[5]);
  const float g6 = static_cast<float>(p.Map.g[6]), g7 = static_cast<float>(p.Map.g[7]);
  const float lv[4] = {static_cast<float>(p.Lev[0]), static_cast<float>(p.Lev[1]), static_cast<float>(p.Lev[2]),
                       static_cast<float>(0.5 * (p.Lev[0] + p.Lev[1]))};
  const float s0 = static_cast<float>(p.s[0]), s1 = static_cast<float>(p.s[1]), s2 = static_cast<float>(p.s[2]);
  const float InvScale = static_cast<float>(1.0 / f->Scale);
  // Coverages and levels are taken relative to a pixel that lies outside altogether: black and white share, level.
  float Share[4][4], Change[16][4];
  for (int c = 0; c < 4; ++c) {
    Share[c][0] = c == 0 ? 1.0f : c == 3 ? 0.5f : 0.0f;
    Share[c][1] = c == 1 ? 1.0f : c == 3 ? 0.5f : 0.0f;
    Share[c][2] = lv[c] - lv[2];
    Share[c][3] = 0.0f;
  }
  // From one class to the next across a boundary.
  for (int c = 0; c < 16; ++c) {
    for (int k = 0; k < 4; ++k) Change[c][k] = Share[c >> 2][k] - Share[c & 3][k];
  }
  const V4 Zero = VSet(0.0f), Black = VSet(lv[0] - lv[2]), White = VSet(lv[1] - lv[2]);
  // Motion blur: the taps along the segment, four at a time; the last group repeats taps with weight 0.
  constexpr int kTapGroups = 3;
  const int Taps = Box ? p.Taps : 0;
  const float Len = std::sqrt(s1 * s1 + s2 * s2), inv_t = 1.0f / static_cast<float>(std::max(Taps, 1));
  const float st = std::sqrt(s0 * s0 + Len * Len * inv_t * inv_t / 12.0f), Dst = s0 / st;
  V4 TapAt[kTapGroups], TapWeight[kTapGroups], TapDx[kTapGroups], TapDy[kTapGroups];
  V4 TapDu[kTapGroups], TapDv[kTapGroups], TapDw[kTapGroups];
  for (int t = 0; t < Taps; t += 4) {
    float fr[4], wt[4];
    for (int l = 0; l < 4; ++l) {
      fr[l] = (static_cast<float>(std::min(t + l, Taps - 1)) + 0.5f) * inv_t - 0.5f;
      wt[l] = t + l < Taps ? inv_t : 0.0f;
    }
    const int k = t / 4;
    const float dx = s1 * InvScale, dy = s2 * InvScale;
    TapAt[k] = VLoad(fr);
    TapWeight[k] = VLoad(wt);
    TapDx[k] = VMul(TapAt[k], VSet(dx));
    TapDy[k] = VMul(TapAt[k], VSet(dy));
    TapDu[k] = VMul(TapAt[k], VSet(g0 * dx + g1 * dy));
    TapDv[k] = VMul(TapAt[k], VSet(g3 * dx + g4 * dy));
    TapDw[k] = VMul(TapAt[k], VSet(g6 * dx + g7 * dy));
  }
  const float *in_x = f->x.data(), *in_y = f->y.data(), *in_gu = f->gu.data(), *in_gv = f->gv.data();
  const int8_t *in_i0 = f->i0.data(), *in_j0 = f->j0.data();
  const uint8_t *in_nu = f->nu.data(), *in_nv = f->nv.data();
  float *pOutA = f->A.data(), *pOutB = f->B.data(), *pOutC = f->C.data();
  for (int Idx = Begin; Idx < End; ++Idx) {
    const float x = in_x[Idx], y = in_y[Idx];
    const float w = g6 * x + g7 * y + 1.0f, un = g0 * x + g1 * y + g2, vn = g3 * x + g4 * y + g5;
    const float iw = Box ? 0.0f : 1.0f / w, u = un * iw, v = vn * iw;  // of the pixel itself
    const float gu = in_gu[Idx], gv = in_gv[Idx];
    const int i0 = in_i0[Idx], j0 = in_j0[Idx], nu = in_nu[Idx], nv = in_nv[Idx];
    if (!Box && !Deriv && nu * nv == 2) {
      // A single cell edge: one boundary along one axis.
      const bool ua = nu == 2;
      const float Pos = ua ? u : v;
      const float sp = ua ? s0 : s1;
      const int lo = ua ? i0 : j0;
      const int cl_lo = f->Cls[j0 + 1][i0 + 1];
      const int cl_hi = ua ? f->Cls[j0 + 1][i0 + 2] : f->Cls[j0 + 2][i0 + 1];
      const float inv_s = 1.0f / (sp * (ua ? gu : gv));
      const float z = (static_cast<float>(lo + 1) - Pos) * inv_s;
      float cc, pp;
      Lut(z, &cc, &pp);
      float S[4] = {0, 0, 0, 0};
      S[cl_lo] += cc;
      S[cl_hi] += 1.0f - cc;
      pOutA[Idx] = S[0] + 0.5f * S[3];
      pOutB[Idx] = S[1] + 0.5f * S[3];
      pOutC[Idx] = S[2];
      continue;
    }
    if (!Box && !Deriv && nu == 2 && nv == 2) {
      // One boundary on each axis: four cells.
      const int c00 = f->Cls[j0 + 1][i0 + 1], c10 = f->Cls[j0 + 1][i0 + 2], c01 = f->Cls[j0 + 2][i0 + 1], c11 = f->Cls[j0 + 2][i0 + 2];
      const float inv_su = 1.0f / (s0 * gu), inv_sv = 1.0f / (s1 * gv);
      const float zu = (static_cast<float>(i0 + 1) - u) * inv_su, zv = (static_cast<float>(j0 + 1) - v) * inv_sv;
      float a0, Pdu, b0, Pdv;
      Lut(zu, &a0, &Pdu);
      Lut(zv, &b0, &Pdv);
      const float a1 = 1.0f - a0, b1 = 1.0f - b0;
      float S[4] = {0, 0, 0, 0};
      S[c00] += a0 * b0;
      S[c10] += a1 * b0;
      S[c01] += a0 * b1;
      S[c11] += a1 * b1;
      pOutA[Idx] = S[0] + 0.5f * S[3];
      pOutB[Idx] = S[1] + 0.5f * S[3];
      pOutC[Idx] = S[2];
      continue;
    }
    if (Box) {
      // A straight segment of taps, each a Gaussian that also covers the tap spacing.
      V4 ShareA = Zero, ShareB = Zero;
      V4 Jt[kMaxJ];
      for (V4 &Sum : Jt) Sum = Zero;
      for (int t = 0; t < Taps; t += 4) {
        const V4 Frac = TapAt[t / 4], Weight = TapWeight[t / 4];
        // The mapping is linear before its division, so each tap adds a fixed step.
        const V4 xt = VAdd(VSet(x), TapDx[t / 4]), yt = VAdd(VSet(y), TapDy[t / 4]);
        const V4 Iwt = VRecip(VAdd(VSet(w), TapDw[t / 4]));
        const V4 ut = VMul(VAdd(VSet(un), TapDu[t / 4]), Iwt), vt = VMul(VAdd(VSet(vn), TapDv[t / 4]), Iwt);
        Boundaries bu, bv;
        BoundaryEval<Deriv>(ut, st * gu, i0, nu - 1, &bu);
        BoundaryEval<Deriv>(vt, st * gv, j0, nv - 1, &bv);
        V4 sa = Zero, sb = Zero, pu = Zero, pv = Zero, Pbu = Zero, Pbv = Zero;
        V4 Below = Zero, Dbelow = Zero, Sbelow = Zero;  // at the row's lower boundary
        for (int j = 0; j < nv; ++j) {
          const uint8_t *pCrow = &f->Cls[j0 + j + 1][i0 + 1];
          const float *pLast = Share[pCrow[nu - 1]];
          // The row's coverages, and its level's derivatives with respect to u and the blur.
          V4 ra = VSet(pLast[0]), rb = VSet(pLast[1]), Ldu = Zero, Lds = Zero;
          for (int i = 0; i + 1 < nu; ++i) {
            const V4 d = VLoad(Change[pCrow[i] * 4 + pCrow[i + 1]]);
            ra = VMulAddLane<0>(ra, bu.Share[i], d);
            rb = VMulAddLane<1>(rb, bu.Share[i], d);
            if (Deriv) {
              Ldu = VMulAddLane<2>(Ldu, bu.du[i], d);
              Lds = VMulAddLane<2>(Lds, bu.ds[i], d);
            }
          }
          const bool Top = j + 1 == nv;
          const V4 Above = Top ? VSet(1.0f) : bv.Share[j];
          const V4 cv = VSub(Above, Below);
          Below = Above;
          sa = VMulAdd(sa, ra, cv);
          sb = VMulAdd(sb, rb, cv);
          if (Deriv) {
            const V4 la = VMulAdd(VMul(ra, Black), rb, White);
            const V4 Dabove = Top ? Zero : bv.du[j], Sabove = Top ? Zero : bv.ds[j];
            pu = VMulAdd(pu, Ldu, cv);
            Pbu = VMulAdd(Pbu, Lds, cv);
            pv = VMulAdd(pv, la, VSub(Dabove, Dbelow));
            Pbv = VMulAdd(Pbv, la, VSub(Sabove, Sbelow));
            Dbelow = Dabove;
            Sbelow = Sabove;
          }
        }
        ShareA = VMulAdd(ShareA, sa, Weight);
        ShareB = VMulAdd(ShareB, sb, Weight);
        pu = VMul(pu, Weight);
        pv = VMul(pv, Weight);
        Pbu = VMul(Pbu, Weight);
        Pbv = VMul(Pbv, Weight);
        if (Deriv) {
          const V4 xi = VMul(xt, Iwt), yi = VMul(yt, Iwt);
          const V4 q = VSub(Zero, VMulAdd(VMul(pu, ut), pv, vt));
          Jt[0] = VMulAdd(Jt[0], pu, xi);
          Jt[1] = VMulAdd(Jt[1], pu, yi);
          Jt[2] = VMulAdd(Jt[2], pu, Iwt);
          Jt[3] = VMulAdd(Jt[3], pv, xi);
          Jt[4] = VMulAdd(Jt[4], pv, yi);
          Jt[5] = VMulAdd(Jt[5], pv, Iwt);
          Jt[6] = VMulAdd(Jt[6], q, xi);
          Jt[7] = VMulAdd(Jt[7], q, yi);
          Jt[8] = VAdd(Jt[8], VMulAdd(VMul(Pbu, VSet(gu)), Pbv, VSet(gv)));
          const V4 Step = VMul(Frac, Iwt);
          const V4 Gux = VSub(VSet(g0), VMul(ut, VSet(g6))), Guy = VSub(VSet(g1), VMul(ut, VSet(g7)));
          const V4 Gvx = VSub(VSet(g3), VMul(vt, VSet(g6))), Gvy = VSub(VSet(g4), VMul(vt, VSet(g7)));
          Jt[9] = VMulAdd(Jt[9], Step, VMulAdd(VMul(pu, Gux), pv, Gvx));
          Jt[10] = VMulAdd(Jt[10], Step, VMulAdd(VMul(pu, Guy), pv, Gvy));
        }
      }
      pOutA[Idx] = static_cast<float>(VSum(ShareA));
      pOutB[Idx] = static_cast<float>(VSum(ShareB));
      pOutC[Idx] = 1.0f - pOutA[Idx] - pOutB[Idx];
      if (Deriv) {
        float Sums[12];
        VStore(Sums, VSum4(Jt[0], Jt[1], Jt[2], Jt[3]));
        VStore(Sums + 4, VSum4(Jt[4], Jt[5], Jt[6], Jt[7]));
        VStore(Sums + 8, VSum4(Jt[8], Jt[9], Jt[10], Zero));
        for (int k = 0; k < kMaxJ; ++k) {
          const float Unit = k < 8 ? 1.0f : k == 8 ? Dst : InvScale;
          Jb[k * js + (Idx - Begin)] = Unit * Sums[k];
        }
      }
      continue;
    }
    // Every boundary of both axes, four at a time.
    const int Nbu = nu - 1, nb = Nbu + nv - 1;
    const float inv_su = 1.0f / (s0 * gu), inv_sv = 1.0f / (s1 * gv);
    float z[2 * kMaxC] = {}, Cdf[2 * kMaxC], Pdf[2 * kMaxC];
    for (int t = 0; t < Nbu; ++t) z[t] = (static_cast<float>(i0 + t + 1) - u) * inv_su;
    for (int t = Nbu; t < nb; ++t) z[t] = (static_cast<float>(j0 + t - Nbu + 1) - v) * inv_sv;
    for (int t = 0; t < nb; t += 4) {
      V4 c, d;
      Normal(VLoad(z + t), &c, &d);
      VStore(Cdf + t, c);
      VStore(Pdf + t, d);
    }
    // In each vector: the black and the white coverage and the level.
    V4 Sum = Zero, sum_du = Zero, sum_ds = Zero, sum_dv = Zero, sum_dt = Zero;
    float Below = 0, Dbelow = 0, Sbelow = 0;
    for (int j = 0; j < nv; ++j) {
      const uint8_t *pCrow = &f->Cls[j0 + j + 1][i0 + 1];
      V4 Row = VLoad(Share[pCrow[Nbu]]), du = Zero, ds = Zero;
      for (int i = 0; i < Nbu; ++i) {
        const V4 d = VLoad(Change[pCrow[i] * 4 + pCrow[i + 1]]);
        Row = VMulAddN(Row, d, Cdf[i]);
        if (Deriv) {
          du = VMulAddN(du, d, Pdf[i]);
          ds = VMulAddN(ds, d, Pdf[i] * z[i]);
        }
      }
      const bool Top = j + 1 == nv;
      const int at = Nbu + j;
      const float Above = Top ? 1.0f : Cdf[at];
      Sum = VMulAddN(Sum, Row, Above - Below);
      if (Deriv) {
        const float Dabove = Top ? 0.0f : Pdf[at], Sabove = Top ? 0.0f : Pdf[at] * z[at];
        sum_du = VMulAddN(sum_du, du, Above - Below);
        sum_ds = VMulAddN(sum_ds, ds, Above - Below);
        sum_dv = VMulAddN(sum_dv, Row, Dabove - Dbelow);
        sum_dt = VMulAddN(sum_dt, Row, Sabove - Sbelow);
        Dbelow = Dabove;
        Sbelow = Sabove;
      }
      Below = Above;
    }
    float t[4];
    VStore(t, Sum);
    pOutA[Idx] = t[0];
    pOutB[Idx] = t[1];
    pOutC[Idx] = 1.0f - t[0] - t[1];
    float pu = 0, pv = 0, Pbu = 0, Pbv = 0;
    if (Deriv) {
      const auto Level = [&t](V4 of) {
        VStore(t, of);
        return t[2];
      };
      pu = -inv_su * Level(sum_du);
      Pbu = -inv_su * Level(sum_ds);
      pv = -inv_sv * Level(sum_dv);
      Pbv = -inv_sv * Level(sum_dt);
    }
    if (Deriv) {
      const float xi = x * iw, yi = y * iw;
      const float q = pu * u + pv * v;
      Jb[0 * js + (Idx - Begin)] = pu * xi;
      Jb[1 * js + (Idx - Begin)] = pu * yi;
      Jb[2 * js + (Idx - Begin)] = pu * iw;
      Jb[3 * js + (Idx - Begin)] = pv * xi;
      Jb[4 * js + (Idx - Begin)] = pv * yi;
      Jb[5 * js + (Idx - Begin)] = pv * iw;
      Jb[6 * js + (Idx - Begin)] = -q * xi;
      Jb[7 * js + (Idx - Begin)] = -q * yi;
      Jb[8 * js + (Idx - Begin)] = Pbu * gu;
      Jb[9 * js + (Idx - Begin)] = Pbv * gv;
    }
  }
}

// Returns the group that holds a pixel: 0 to 2 as in GroupEnd, 3 for ModelPass.
// f: the working set.
// p: the parameters; the motion model has group 3 only.
// at: the pixel.
// pEnd: receives the end of the group.
inline int GroupAt(const Fit &f, const Params &p, int at, int *pEnd) {
  for (int k = 0; k < 3 && !p.Box; ++k) {
    if (at < f.GroupEnd[k]) {
      *pEnd = f.GroupEnd[k];
      return k;
    }
  }
  *pEnd = f.n;
  return 3;
}

// Evaluates the model at pixels of one group.
// f: the working set.
// p: the parameters.
// Group: from GroupAt.
// Begin, End: the pixels, End excluded.
// pCols: receives the derivatives with Deriv.
// js: distance from one column of pCols to the next, in values.
template <bool Deriv>
inline void RunModel(Fit *f, const Params &p, int Group, int Begin, int End, float *pCols = nullptr, size_t js = 0) {
  if (p.Box) ModelPass<true, Deriv>(f, p, Begin, End, pCols, js);
  else if (Group == 0) OneAxisModel<Deriv, 0>(f, p, Begin, End, pCols, js);
  else if (Group == 1) OneAxisModel<Deriv, 1>(f, p, Begin, End, pCols, js);
  else if (Group == 2) PlainModel<Deriv>(f, p, Begin, End, pCols, js);
  else ModelPass<false, Deriv>(f, p, Begin, End, pCols, js);
}

// Computes the class coverages at every pixel.
// f: the working set.
// p: the parameters.
inline void Coverage(Fit *f, const Params &p) {
  for (int Begin = 0, End = 0; Begin < f->n; Begin = End) {
    const int Group = GroupAt(*f, p, Begin, &End);
    RunModel<false>(f, p, Group, Begin, End);
  }
}

// Freezes a scan: if no window is wider than two cells, sets all pixels up for PlainModel, which is faster; otherwise
// calls Freeze.
// f: the scan's pixels.
// SigmaPx: blur width, in pixels.
void FreezeScan(Fit *f, double SigmaPx) {
  const V4 Reach = VSet(static_cast<float>(kReach * SigmaPx)), Low = VSet(-1.0f), High = VSet(static_cast<float>(f->Width)), One = VSet(1.0f);
  for (int Idx = 0; Idx < f->n; Idx += 4) {
    const V4 u = VLoad(&f->u0[Idx]), v = VLoad(&f->v0[Idx]), ru = VMul(Reach, VLoad(&f->gu[Idx])), rv = VMul(Reach, VLoad(&f->gv[Idx]));
    const auto Cell = [&](V4 at) { return VMin(VMax(VFloor(at), Low), High); };
    const V4 Ulo = Cell(VSub(u, ru)), Uhi = Cell(VAdd(u, ru)), Vlo = Cell(VSub(v, rv)), Vhi = Cell(VAdd(v, rv));
    const V4 Narrow = VAnd(VGe(VAdd(Ulo, One), Uhi), VGe(VAdd(Vlo, One), Vhi));
    const int Lanes = std::min(f->n - Idx, 4), All = (1 << Lanes) - 1;
    if ((VBits(Narrow) & All) != All) return Freeze(f, SigmaPx);
    VStore(&f->bu[Idx], VAdd(Ulo, One));
    VStore(&f->bv[Idx], VAdd(Vlo, One));
    int i0[4], i1[4], j0[4], j1[4];
    VStoreInt(i0, Ulo);
    VStoreInt(i1, Uhi);
    VStoreInt(j0, Vlo);
    VStoreInt(j1, Vhi);
    for (int l = 0; l < Lanes; ++l) {
      const uint8_t *pLower = f->Cls[j0[l] + 1] + 1, *pUpper = f->Cls[j1[l] + 1] + 1;
      f->Corner[Idx + l] = static_cast<uint8_t>(pLower[i0[l]] | pLower[i1[l]] << 2 | pUpper[i0[l]] << 4 | pUpper[i1[l]] << 6);
    }
  }
  const size_t Padded = static_cast<size_t>(f->n) + 4;
  for (auto *v : {&f->A, &f->B, &f->C}) {
    if (v->size() < Padded) v->resize(Padded);
  }
  f->GroupEnd[0] = f->GroupEnd[1] = 0;
  f->GroupEnd[2] = f->n;
}

// Fits the three levels by linear least squares at fixed mapping and blur, from the model pass. Returns false, leaving
// p unchanged, if the system is singular.
// f: the working set with its coverages.
// p: its Lev receives the levels.
// pSse: if given, receives the sum of squared errors.
bool FitLevels(const Fit &f, Params *p, double *pSse = nullptr) {
  double Ata[3][3] = {}, Atb[3] = {}, yy = 0;
  static const float kLane[4] = {0, 1, 2, 3};
  const V4 One = VSet(1.0f), lx = VSet(static_cast<float>(p->lx)), ly = VSet(static_cast<float>(p->ly));
  for (int Begin = 0; Begin < f.n; Begin += kBlock) {
    const int End = std::min(Begin + kBlock, f.n);
    V4 Sums[10];  // the products of the three coverages and the observation, row by row
    for (V4 &Sum : Sums) Sum = VSet(0.0f);
    for (int Idx = Begin; Idx < End; Idx += 4) {
      V4 Gain = VMulAdd(VMulAdd(One, lx, VLoad(&f.x[Idx])), ly, VLoad(&f.y[Idx]));
      V4 o = VLoad(&f.Obs[Idx]);
      if (End - Idx < 4) {
        const V4 Past = VGe(VLoad(kLane), VSet(static_cast<float>(End - Idx)));
        Gain = VAndNot(Past, Gain);
        o = VAndNot(Past, o);
      }
      const V4 a = VMul(Gain, VLoad(&f.A[Idx])), b = VMul(Gain, VLoad(&f.B[Idx])), c = VMul(Gain, VLoad(&f.C[Idx]));
      Sums[0] = VMulAdd(Sums[0], a, a);
      Sums[1] = VMulAdd(Sums[1], a, b);
      Sums[2] = VMulAdd(Sums[2], a, c);
      Sums[3] = VMulAdd(Sums[3], a, o);
      Sums[4] = VMulAdd(Sums[4], b, b);
      Sums[5] = VMulAdd(Sums[5], b, c);
      Sums[6] = VMulAdd(Sums[6], b, o);
      Sums[7] = VMulAdd(Sums[7], c, c);
      Sums[8] = VMulAdd(Sums[8], c, o);
      Sums[9] = VMulAdd(Sums[9], o, o);
    }
    Ata[0][0] += VSum(Sums[0]);
    Ata[0][1] += VSum(Sums[1]);
    Ata[0][2] += VSum(Sums[2]);
    Atb[0] += VSum(Sums[3]);
    Ata[1][1] += VSum(Sums[4]);
    Ata[1][2] += VSum(Sums[5]);
    Atb[1] += VSum(Sums[6]);
    Ata[2][2] += VSum(Sums[7]);
    Atb[2] += VSum(Sums[8]);
    yy += VSum(Sums[9]);
  }
  Ata[1][0] = Ata[0][1];
  Ata[2][0] = Ata[0][2];
  Ata[2][1] = Ata[1][2];
  for (int a = 0; a < 3; ++a) Ata[a][a] += 1e-6 * (Ata[0][0] + Ata[1][1] + Ata[2][2]) + 1e-9;
  double m[9] = {Ata[0][0], Ata[0][1], Ata[0][2], Ata[1][0], Ata[1][1], Ata[1][2], Ata[2][0], Ata[2][1], Ata[2][2]};
  double Inv[9];
  if (!Invert3(m, Inv)) return false;
  for (int a = 0; a < 3; ++a) p->Lev[a] = Inv[3 * a] * Atb[0] + Inv[3 * a + 1] * Atb[1] + Inv[3 * a + 2] * Atb[2];
  if (pSse != nullptr) *pSse = yy - (p->Lev[0] * Atb[0] + p->Lev[1] * Atb[1] + p->Lev[2] * Atb[2]);
  return true;
}

// Returns the median absolute residual of the current model over every third pixel (a cheap robust scale), 0 with no
// pixels.
// f: the working set with its coverages.
// p: the parameters.
double MedianAbsResidual(const Fit &f, const Params &p) {
  thread_local std::vector<float> g_Res;
  g_Res.clear();
  for (int Idx = 0; Idx < f.n; Idx += 3) {
    const double Gain = 1.0 + p.lx * f.x[Idx] + p.ly * f.y[Idx];
    g_Res.push_back(static_cast<float>(std::fabs(f.Obs[Idx] - Gain * (p.Lev[0] * f.A[Idx] + p.Lev[1] * f.B[Idx] + p.Lev[2] * f.C[Idx]))));
  }
  if (g_Res.empty()) return 0;
  return geom::MedianInPlace(g_Res.data(), g_Res.size());
}

struct Accum {
  double Cost = 0;
  int n = 0;
  double Jtj[kMaxT][kMaxT];
  double Jtr[kMaxT];
};

// Takes the dot products of four columns with four others. With Upper the two sets are the same and only the products
// of a column with itself and later ones are taken.
// a, b: the two sets of columns.
// n8: pixels per column, a multiple of 8.
// Out: receives the products, row for a and column for b.
template <bool Upper>
inline void DotTile(const float *const a[4], const float *const b[4], int n8, float Out[4][4]) {
#if defined(__aarch64__) || defined(_M_ARM64)
  // Up to sixteen running sums, which these processors have the registers for. As an array the compiler would keep them
  // in memory.
  const float *b0 = b[0], *b1 = b[1], *b2 = b[2], *b3 = b[3];
  const V4 Zero = VSet(0.0f);
  V4 s00 = Zero, s01 = Zero, s02 = Zero, s03 = Zero, s11 = Zero, s12 = Zero, s13 = Zero, s22 = Zero, s23 = Zero, s33 = Zero;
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
    VStore(Out[0], VSum4(s00, s01, s02, s03));
    VStore(Out[1], VSum4(Zero, s11, s12, s13));
    VStore(Out[2], VSum4(Zero, Zero, s22, s23));
    VStore(Out[3], VSum4(Zero, Zero, Zero, s33));
  } else {
    const float *a0 = a[0], *a1 = a[1], *a2 = a[2], *a3 = a[3];
    V4 s10 = Zero, s20 = Zero, s21 = Zero, s30 = Zero, s31 = Zero, s32 = Zero;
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
    VStore(Out[0], VSum4(s00, s01, s02, s03));
    VStore(Out[1], VSum4(s10, s11, s12, s13));
    VStore(Out[2], VSum4(s20, s21, s22, s23));
    VStore(Out[3], VSum4(s30, s31, s32, s33));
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
    VStore(Out[r], VSum4(VAdd(s[0], t[0]), VAdd(s[1], t[1]), VAdd(s[2], t[2]), VAdd(s[3], t[3])));
  }
#endif
}

// Evaluates the model and accumulates the Huber cost and, with WithNormal, the normal equations of the geometry, blur,
// level and illumination slope parameters over the weighted residuals.
// f: the working set; its coverages are overwritten.
// p: the parameters.
// Kcut: Huber threshold, in grey levels.
// WithNormal: whether Jtj and Jtr are wanted.
// pAcc: receives the sums.
void Evaluate(Fit *f, const Params &p, double Kcut, bool WithNormal, Accum *pAcc) {
  const int n = f->n;
  const int ng = p.Box ? 11 : 10;
  const int nt = ng + 5;
  constexpr size_t kJs = kBlock;
  alignas(64) float Cols[(kMaxT + 1) * kJs];  // the Jacobian's columns, then the residual's
  alignas(64) float Bases[kBlock], Gains[kBlock], Residuals[kBlock], Weights[kBlock];
  int Outside[kBlock / 4 + 1];  // where a residual is beyond the Huber threshold
  const float *A = f->A.data(), *B = f->B.data(), *C = f->C.data();
  const float *xs = f->x.data(), *ys = f->y.data(), *pSeen = f->Obs.data();
  const V4 One = VSet(1.0f), Zero = VSet(0.0f), Full = VSet(255.0f);
  const V4 kc = VSet(static_cast<float>(Kcut)), Two = VSet(2.0f);
  const V4 L0 = VSet(static_cast<float>(p.Lev[0])), L1 = VSet(static_cast<float>(p.Lev[1])), L2 = VSet(static_cast<float>(p.Lev[2]));
  const V4 lx = VSet(static_cast<float>(p.lx)), ly = VSet(static_cast<float>(p.ly));
  static const float kLane[4] = {0, 1, 2, 3};
  pAcc->Cost = 0;
  pAcc->n = 0;
  if (WithNormal) {
    for (int i = 0; i < nt; ++i) {
      std::fill(pAcc->Jtj[i], pAcc->Jtj[i] + nt, 0.0);
      pAcc->Jtr[i] = 0;
    }
  }
  for (int Begin = 0; Begin < n;) {
    int End;
    const int Group = GroupAt(*f, p, Begin, &End);
    End = std::min(Begin + kBlock, End);
    if (WithNormal) RunModel<true>(f, p, Group, Begin, End, Cols, kJs);
    else RunModel<false>(f, p, Group, Begin, End);
    // The model's columns; the others are zero for the whole group.
    const int *pModel = Group < 2 ? kAxisColumns[Group] : kAllColumns;
    const int nm = Group < 2 ? 6 : ng;
    V4 Cost = Zero, Used = Zero;
    int Outer = 0;  // how many entries of `Outside` are in use
    for (int Idx = Begin; Idx < End; Idx += 4) {
      const int at = Idx - Begin;
      const V4 a = VLoad(A + Idx), b = VLoad(B + Idx), c = VLoad(C + Idx);
      const V4 Obs = VLoad(pSeen + Idx);
      const V4 Base = VMulAdd(VMulAdd(VMul(L0, a), L1, b), L2, c);
      const V4 Gain = VMulAdd(VMulAdd(One, lx, VLoad(xs + Idx)), ly, VLoad(ys + Idx));
      const V4 Pred = VMul(Gain, Base);
      // Left out: clipped pixels that are predicted beyond the clipping level, and lanes past the end.
      V4 Skip = VOr(VAnd(VGe(Obs, Full), VGe(Pred, Full)), VAnd(VGe(Zero, Obs), VGe(Zero, Pred)));
      if (End - Idx < 4) Skip = VOr(Skip, VGe(VLoad(kLane), VSet(static_cast<float>(End - Idx))));
      const V4 Res = VAndNot(Skip, VSub(Obs, Pred));
      const V4 Size = VMax(Res, VSub(Zero, Res)), Weight = VAndNot(Skip, One);
      const V4 Inner = VGe(kc, Size);
      // The squares of the small residuals; the others are listed, as a branch here would often be mispredicted.
      Cost = VMulAdd(Cost, VAnd(Inner, Res), Res);
      Used = VAdd(Used, Weight);
      Outside[Outer] = at;
      Outer += !VAll(Inner);
      VStore(Bases + at, Base);
      VStore(Gains + at, Gain);
      VStore(Residuals + at, Res);
      VStore(Weights + at, Weight);
    }
    for (int k = 0; k < Outer; ++k) {
      const int at = Outside[k];
      const V4 Res = VLoad(Residuals + at), Size = VMax(Res, VSub(Zero, Res)), Inner = VGe(kc, Size);
      Cost = VAdd(Cost, VAndNot(Inner, VMul(kc, VSub(VMul(Two, Size), kc))));
      if (WithNormal) VStore(Weights + at, VMul(VLoad(Weights + at), VSelect(Inner, One, VSqrt(VDiv(kc, VMax(Size, kc))))));
    }
    for (int Idx = Begin; WithNormal && Idx < End; Idx += 4) {
      const int at = Idx - Begin;
      const V4 sw = VLoad(Weights + at), g = VMul(VLoad(Gains + at), sw), sb = VMul(sw, VLoad(Bases + at));
      float *pCol = Cols + at;
      for (int k = 0; k < nm; ++k, pCol += kJs) VStore(pCol, VMul(VLoad(pCol), g));
      VStore(pCol, VMul(g, VLoad(A + Idx)));
      VStore(pCol + kJs, VMul(g, VLoad(B + Idx)));
      VStore(pCol + 2 * kJs, VMul(g, VLoad(C + Idx)));
      VStore(pCol + 3 * kJs, VMul(sb, VLoad(xs + Idx)));
      VStore(pCol + 4 * kJs, VMul(sb, VLoad(ys + Idx)));
      VStore(pCol + 5 * kJs, VMul(sw, VLoad(Residuals + at)));
    }
    pAcc->Cost += VSum(Cost);
    pAcc->n += static_cast<int>(VSum(Used));
    if (WithNormal) {
      const int Done = End - Begin, n8 = (Done + 7) & ~7;
      const int nc = nm + 5;  // without the residual, which is column nc
      for (int k = 0; k <= nc; ++k) std::fill(Cols + k * kJs + Done, Cols + k * kJs + n8, 0.0f);
      const auto Parameter = [&](int c) { return c < nm ? pModel[c] : ng + (c - nm); };
      // The upper triangle in tiles of 4 x 4 columns.
      float v[4][4];
      for (int i = 0; i < nc; i += 4) {
        const auto Four = [&](int c, const float *to[4]) {
          for (int k = 0; k < 4; ++k) to[k] = Cols + static_cast<size_t>(std::min(c + k, nc)) * kJs;
        };
        const float *pRows[4], *pOthers[4];
        Four(i, pRows);
        for (int k = i; k <= nc; k += 4) {
          Four(k, pOthers);
          if (k == i) DotTile<true>(pRows, pRows, n8, v);
          else DotTile<false>(pRows, pOthers, n8, v);
          for (int a = 0; a < 4 && i + a < nc; ++a) {
            for (int b = k == i ? a : 0; b < 4 && k + b <= nc; ++b) {
              if (k + b == nc) pAcc->Jtr[Parameter(i + a)] += v[a][b];
              else pAcc->Jtj[Parameter(i + a)][Parameter(k + b)] += v[a][b];
            }
          }
        }
      }
    }
    Begin = End;
  }
  if (WithNormal) {
    for (int i = 0; i < nt; ++i) {
      for (int k = 0; k < i; ++k) pAcc->Jtj[i][k] = pAcc->Jtj[k][i];
    }
  }
}

// Applies a solved step to the parameters, keeping the blur within its limits.
// pDelta: the step, in the order of the normal equations.
// q: the parameters, changed in place.
void ApplyStep(const double *pDelta, Params *q) {
  for (int k = 0; k < 8; ++k) q->Map.g[k] += pDelta[k];
  int ng = 10;
  if (q->Box) {
    q->s[0] = std::clamp(q->s[0] + pDelta[8], 0.3, 3.0);
    q->s[1] += pDelta[9];
    q->s[2] += pDelta[10];
    const double Len = std::hypot(q->s[1], q->s[2]);
    if (Len > 24.0) {
      q->s[1] *= 24.0 / Len;
      q->s[2] *= 24.0 / Len;
    }
    ng = 11;
  } else {
    q->s[0] = std::clamp(q->s[0] + pDelta[8], 0.35, q->Smax);
    q->s[1] = std::clamp(q->s[1] + pDelta[9], 0.35, q->Smax);
  }
  for (int k = 0; k < 3; ++k) q->Lev[k] += pDelta[ng + k];
  q->lx += pDelta[ng + 3];
  q->ly += pDelta[ng + 4];
}

// Solves the damped normal equations for a step. Returns false if they are singular.
// Cur: the normal equations.
// WithBox: whether the motion model is in use, which has one more parameter.
// Lambda: damping, relative to the diagonal.
// pDelta: receives the step.
bool SolveStep(const Accum &Cur, bool WithBox, double Lambda, double *pDelta) {
  const int nt = (WithBox ? 11 : 10) + 5;
  double a[kMaxT][kMaxT], b[kMaxT];
  for (int r = 0; r < nt; ++r) {
    const double Diag = std::max(Cur.Jtj[r][r], 1e-9);
    for (int c = 0; c < nt; ++c) a[r][c] = Cur.Jtj[r][c];
    a[r][r] += Lambda * Diag;
    b[r] = Cur.Jtr[r];
  }
  return geom::SolveGauss(nt, a, b, pDelta);
}

// Runs Levenberg-Marquardt over the geometry, blur and levels; returns the final cost and leaves the best parameters in
// p. Stops when the corners move less than Tol.
// f: the working set.
// p: the starting parameters, updated.
// Kcut: Huber threshold, in grey levels.
// MaxIter: most iterations.
// Tol: corner movement, in pixels.
// Width: tag width in cells.
// pInitialCost: if given, receives the cost at the start.
double Optimise(Fit *f, Params *p, double Kcut, int MaxIter, double Tol, int Width, double *pInitialCost = nullptr) {
  Accum Cur, Trial;
  Evaluate(f, *p, Kcut, true, &Cur);
  if (pInitialCost != nullptr) *pInitialCost = Cur.Cost;
  double Lambda = 1e-3;
  double Prev[4][2];
  CellCorners(p->Map, Width, Prev);
  for (int Iter = 0; Iter < MaxIter; ++Iter) {
    bool Accepted = false;
    for (int Attempt = 0; Attempt < 6 && !Accepted; ++Attempt) {
      double Delta[kMaxT];
      if (!SolveStep(Cur, p->Box, Lambda, Delta)) {
        Lambda *= 10;
        continue;
      }
      Params q = *p;
      ApplyStep(Delta, &q);
      double Corners[4][2];
      CellCorners(q.Map, Width, Corners);
      double Move = 0;
      for (int k = 0; k < 4; ++k) Move = std::max(Move, std::hypot((Corners[k][0] - Prev[k][0]) * f->Scale, (Corners[k][1] - Prev[k][1]) * f->Scale));
      if (Move < Tol) {
        *p = q;
        return Cur.Cost;
      }
      Evaluate(f, q, Kcut, Iter + 1 < MaxIter, &Trial);  // the last step needs only its cost
      if (Trial.n > 0 && Trial.Cost < Cur.Cost) {
        *p = q;
        std::swap(Cur, Trial);
        Lambda = std::max(Lambda / 4, 1e-7);
        Accepted = true;
        for (int k = 0; k < 4; ++k) {
          Prev[k][0] = Corners[k][0];
          Prev[k][1] = Corners[k][1];
        }
      } else {
        Lambda *= 5;
      }
    }
    if (!Accepted) break;
  }
  return Cur.Cost;
}

// A tag between the steps of the polish: everything before the pixels are chosen.
struct Prepared {
  Fit *pFit;  // its cells and centre; no pixels yet
  Params p;
  BoxInfo Box;
  double StartCorners[4][2];
  double CellPx, Window, Reach;
};

// Sets up the fit from a detection and estimates the blur and levels from a sparse sample. Returns false if the tag is
// unsupported or unsuited to the fit.
// pImage: the full-resolution image.
// pDetection: the detection.
// pOut: receives the set-up; its pFit is thread-local storage, reused by the next call.
bool Prepare(const Image *pImage, const Detection *pDetection, Prepared *pOut) {
  const Family *pFam = pDetection->pFamily;
  if (pFam == nullptr || pFam->ReversedBorder) return false;
  const int W = static_cast<int>(pFam->WidthAtBorder);
  if (W < 4 || W > kMaxCells || pDetection->Id < 0 || pDetection->Id >= static_cast<int>(pFam->NumCodes)) return false;

  static thread_local Fit g_Fit;
  static thread_local Fit g_Scan;
  g_Fit.Width = W;
  for (int j = 0; j < kPad; ++j) {
    for (int i = 0; i < kPad; ++i) g_Fit.Cls[j][i] = 2;
  }
  for (int j = 0; j < W; ++j) {
    for (int i = 0; i < W; ++i) g_Fit.Cls[j + 1][i + 1] = 0;
  }
  const uint64_t Code = pFam->pCodes[pDetection->Id];
  for (uint32_t b = 0; b < pFam->NumBits; ++b) {
    const uint32_t bx = pFam->pBitX[b], by = pFam->pBitY[b];
    if (bx >= static_cast<uint32_t>(W) || by >= static_cast<uint32_t>(W)) return false;
    if ((Code >> (pFam->NumBits - 1 - b)) & 1u) g_Fit.Cls[by + 1][bx + 1] = 1;
  }

  // The detection's tag-to-pixel homography, composed with tag [-1, 1] -> cell coordinates.
  const double *H = pDetection->H;
  const double hw = 0.5 * W;
  double m[9];  // cell -> pixel
  for (int r = 0; r < 3; ++r) {
    const double h0 = H[3 * r + 0], h1 = H[3 * r + 1], h2 = H[3 * r + 2];
    m[3 * r + 0] = h0 / hw;
    m[3 * r + 1] = h1 / hw;
    m[3 * r + 2] = h2 - h0 - h1;
  }
  double Cxy[2];
  geom::QuadCentre(pDetection->p, &Cxy[0], &Cxy[1]);
  const double Side = geom::MeanSide(pDetection->p);
  const double CellPx = Side / W;
  if (CellPx < 1.2 || !std::isfinite(Side)) return false;
  g_Fit.cx = Cxy[0];
  g_Fit.cy = Cxy[1];
  g_Fit.Scale = 0.5 * Side;

  // pixel -> cell, in normalised pixel coordinates: inverse(m) * [scale 0 cx; 0 scale cy; 0 0 1].
  double Minv[9];
  if (!Invert3(m, Minv)) return false;
  double gn[9];
  const double Tmat[9] = {g_Fit.Scale, 0, g_Fit.cx, 0, g_Fit.Scale, g_Fit.cy, 0, 0, 1};
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) gn[3 * r + c] = Minv[3 * r] * Tmat[c] + Minv[3 * r + 1] * Tmat[3 + c] + Minv[3 * r + 2] * Tmat[6 + c];
  }
  if (std::fabs(gn[8]) < 1e-12) return false;
  Params &p = pOut->p;
  p = Params();
  for (int k = 0; k < 8; ++k) p.Map.g[k] = gn[k] / gn[8];
  CellCorners(p.Map, W, pOut->StartCorners);

  const int Limit = kMaxFitPixels;
  BoxInfo &Bounds = pOut->Box;
  Bounds = BoxInfo();
  ComputeBox(g_Fit, p.Map, Limit, pImage, &Bounds);
  const int Thin = Bounds.Thin;
  BuildScan(&g_Scan, g_Fit, p.Map, CellPx, pImage);
  if (g_Scan.n < 40) return false;
  const double Candidates[] = {0.7, 1.2, 2.0, 3.5};
  double BestCost = 1e300, BestS = 1.0;
  double BestLev[3] = {p.Lev[0], p.Lev[1], p.Lev[2]};
  for (int ci = 0; ci < 4; ++ci) {
    const double s = Candidates[ci];
    p.s[0] = p.s[1] = s;
    FreezeScan(&g_Scan, s);
    Coverage(&g_Scan, p);
    double Sse = 0;
    if (!FitLevels(g_Scan, &p, &Sse)) continue;
    if (Sse >= BestCost) break;  // wider only gets worse
    BestCost = Sse;
    BestS = s;
    std::copy(p.Lev, p.Lev + 3, BestLev);
  }
  p.s[0] = p.s[1] = BestS;
  std::copy(BestLev, BestLev + 3, p.Lev);
  if (Thin > 1) {
    // A tag too large for the working set keeps its profile fit unless it is blurred or clipped.
    size_t Saturated = 0;
    for (int k = 0; k < g_Scan.n; ++k) Saturated += g_Scan.Obs[k] >= 255.0f;
    if (BestS < 1.6 && Saturated * 20 < static_cast<size_t>(g_Scan.n)) return false;
  }
  if (pDetection->Hamming > 0) {
    // A cell whose centre reads far from the level its code bit implies (covered, or a corrected bit) is left out.
    const double Range = std::fabs(p.Lev[1] - p.Lev[0]);
    double inv_map[9];
    if (Range > 8.0 && CellToNormalised(p.Map, inv_map)) {
      uint8_t Marked[kMaxCells][kMaxCells] = {};
      for (int j = 0; j < W; ++j) {
        for (int i = 0; i < W; ++i) {
          const double cu = i + 0.5, cv = j + 0.5;
          double nx, ny;
          geom::ProjectHomography(inv_map, cu, cv, &nx, &ny);
          const double px = nx * g_Fit.Scale + g_Fit.cx;
          const double py = ny * g_Fit.Scale + g_Fit.cy;
          const int ix = static_cast<int>(px), iy = static_cast<int>(py);
          if (ix < 0 || iy < 0 || ix >= pImage->Width || iy >= pImage->Height) continue;
          const double Expected = g_Fit.Cls[j + 1][i + 1] ? p.Lev[1] : p.Lev[0];
          if (std::fabs(pImage->pData[iy * pImage->Stride + ix] - Expected) > 0.3 * Range) Marked[j][i] = 1;
        }
      }
      for (int j = 0; j < W; ++j) {
        for (int i = 0; i < W; ++i) {
          if (Marked[j][i]) g_Fit.Cls[j + 1][i + 1] = 3;
        }
      }
    }
  }
  double Window = std::min(kWindowMultiple * BestS + 0.3 + kBlurExtra * std::max(0.0, BestS - 1.2), 0.75 * CellPx + 0.5);
  Window = std::max(Window, kMinWindow);
  const double ReachS = std::min(kMaxBlurMultiple * BestS, 8.0);
  if (BestS >= 1.2) Bounds.Thin = std::max(Bounds.Thin, 2);
  p.Smax = ReachS;
  pOut->pFit = &g_Fit;
  pOut->CellPx = CellPx;
  pOut->Window = Window;
  pOut->Reach = kReach * ReachS;
  return true;
}

// Writes the fitted mapping to the detection. Returns false, leaving it unchanged, if the mapping is singular or a
// corner is not finite or moved too far.
// Map: the fitted mapping.
// W: tag width in cells.
// cx, cy: image position of the normalised origin.
// Scale: image pixels per normalised unit.
// CellPx: cell size in pixels.
// StartCorners: corners before the fit, in normalised pixels.
// pDetection: its H, c and p are updated.
bool Finish(const Mapping &Map, int W, double cx, double cy, double Scale, double CellPx, const double StartCorners[4][2], Detection *pDetection) {
  const double hw = 0.5 * W;
  double Corners[4][2];
  CellCorners(Map, W, Corners);
  const double LimitPx = std::max(0.5, std::min(2.0, 0.3 * CellPx));
  for (int k = 0; k < 4; ++k) {
    if (!std::isfinite(Corners[k][0]) || !std::isfinite(Corners[k][1])) return false;
    if (std::hypot((Corners[k][0] - StartCorners[k][0]) * Scale, (Corners[k][1] - StartCorners[k][1]) * Scale) > LimitPx) return false;
  }

  // New tag -> pixel homography: cell -> normalised pixel -> pixel, composed with tag -> cell.
  double cn[9];
  if (!CellToNormalised(Map, cn)) return false;
  double mc[9];  // cell -> pixel
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      const double Row[3] = {r == 0 ? Scale : 0.0, r == 1 ? Scale : 0.0, r == 0 ? cx : r == 1 ? cy : 1.0};
      mc[3 * r + c] = Row[0] * cn[c] + Row[1] * cn[3 + c] + Row[2] * cn[6 + c];
    }
  }
  double *pNewH = pDetection->H;
  for (int r = 0; r < 3; ++r) {
    const double c0 = mc[3 * r], c1 = mc[3 * r + 1], c2 = mc[3 * r + 2];
    pNewH[3 * r + 0] = c0 * hw;
    pNewH[3 * r + 1] = c1 * hw;
    pNewH[3 * r + 2] = c2 + c0 * hw + c1 * hw;
  }
  auto ProjectPoint = [&](double x, double y, double *ox, double *oy) {
    const double w = pNewH[6] * x + pNewH[7] * y + pNewH[8];
    *ox = (pNewH[0] * x + pNewH[1] * y + pNewH[2]) / w;
    *oy = (pNewH[3] * x + pNewH[4] * y + pNewH[5]) / w;
  };
  ProjectPoint(0, 0, &pDetection->c[0], &pDetection->c[1]);
  for (int k = 0; k < 4; ++k) ProjectPoint((k == 1 || k == 2) ? 1 : -1, (k < 2) ? 1 : -1, &pDetection->p[k][0], &pDetection->p[k][1]);
  return true;
}

// Chooses the pixels and fits them, with a motion blur model as well when the blur is wide. Returns false, leaving the
// detection unchanged, if there are too few pixels or the fit is rejected.
// pImage: the full-resolution image.
// pPrepared: from Prepare; its parameters are updated.
// pDetection: the detection to update.
bool Solve(const Image *pImage, Prepared *pPrepared, Detection *pDetection) {
  Fit &PolishData = *pPrepared->pFit;
  Params &p = pPrepared->p;
  const int W = PolishData.Width;
  BuildFit(&PolishData, p.Map, pPrepared->Window, pPrepared->Reach, pPrepared->Box, pImage);
  if (PolishData.n < 40) return false;
  Coverage(&PolishData, p);
  FitLevels(PolishData, &p);

  const double Kcut = std::max(6.0, 4.0 * 1.4826 * MedianAbsResidual(PolishData, p));
  double StartCost = 0;
  double Cost = Optimise(&PolishData, &p, Kcut, kIterations, kTolerance, W, &StartCost);

  bool MovingAccepted = false;
  if (std::max(p.s[0], p.s[1]) > 1.4) {
    // A wide blur may be motion: refit with a Gaussian blur plus a straight blur segment.
    const int MotionCap = kMotionPixels;
    static thread_local Fit g_Sub;
    Fit *mf = &PolishData;
    const bool Thinned = PolishData.n > MotionCap;
    if (Thinned) {
      const int k = (PolishData.n + MotionCap - 1) / MotionCap;
      const int m = (PolishData.n + k - 1) / k;
      g_Sub.Width = PolishData.Width;
      g_Sub.cx = PolishData.cx;
      g_Sub.cy = PolishData.cy;
      g_Sub.Scale = PolishData.Scale;
      std::copy(&PolishData.Cls[0][0], &PolishData.Cls[0][0] + kPad * kPad, &g_Sub.Cls[0][0]);
      const auto Take = [&](std::vector<float> &Dst, const std::vector<float> &Src) {
        if (Dst.size() < static_cast<size_t>(m) + 4) Dst.resize(m + 4);
        for (int i = 0, Idx = 0; i < m; ++i, Idx += k) Dst[i] = Src[Idx];
      };
      Take(g_Sub.x, PolishData.x);
      Take(g_Sub.y, PolishData.y);
      Take(g_Sub.Obs, PolishData.Obs);
      Take(g_Sub.u0, PolishData.u0);
      Take(g_Sub.v0, PolishData.v0);
      Take(g_Sub.gu, PolishData.gu);
      Take(g_Sub.gv, PolishData.gv);
      g_Sub.n = m;
      mf = &g_Sub;
    }
    const double Sigma0 = 0.7;
    const double lu = std::sqrt(12.0 * std::max(p.s[0] * p.s[0] - Sigma0 * Sigma0, 0.5));
    const double lv = std::sqrt(12.0 * std::max(p.s[1] * p.s[1] - Sigma0 * Sigma0, 0.5));
    const double *g = p.Map.g;
    double Nux = g[0] - g[2] * g[6], Nuy = g[1] - g[2] * g[7], Nvx = g[3] - g[5] * g[6], Nvy = g[4] - g[5] * g[7];
    const double Nul = std::hypot(Nux, Nuy), Nvl = std::hypot(Nvx, Nvy);
    Nux /= Nul;
    Nuy /= Nul;
    Nvx /= Nvl;
    Nvy /= Nvl;
    const double Det2 = Nux * Nvy - Nuy * Nvx;
    if (std::fabs(Det2) > 0.2) {
      Params Moving = p;
      Moving.Box = true;
      Moving.s[0] = Sigma0;
      double BestSse = 1e300;
      Params BestStart = Moving;
      for (int Sign = 0; Sign < 2; ++Sign) {
        const double a2 = lu, b2 = Sign == 0 ? lv : -lv;
        Moving.s[1] = (a2 * Nvy - b2 * Nuy) / Det2;
        Moving.s[2] = (Nux * b2 - Nvx * a2) / Det2;
        const double Len = std::hypot(Moving.s[1], Moving.s[2]);
        Moving.Taps = std::clamp(static_cast<int>(std::ceil(Len / 1.6)), 3, 9);
        const double st = std::sqrt(Sigma0 * Sigma0 + Len * Len / 12.0);
        Freeze(mf, st, 0.5 * Len);
        Coverage(mf, Moving);
        double Sse = 0;
        if (FitLevels(*mf, &Moving, &Sse) && Sse < BestSse) {
          BestSse = Sse;
          BestStart = Moving;
        }
      }
      if (BestSse < 1e300) {
        Params Moving2 = BestStart;
        const double Len = std::hypot(Moving2.s[1], Moving2.s[2]);
        Freeze(mf, std::sqrt(Sigma0 * Sigma0 + Len * Len / 12.0) * 1.15, 0.6 * Len);
        const double CostMoving = Optimise(mf, &Moving2, Kcut, 5, 2.5 * kTolerance, W);
        Accum Tmp;
        Evaluate(mf, p, Kcut, false, &Tmp);
        if (CostMoving < 0.97 * Tmp.Cost) {
          if (Thinned) {
            Freeze(&PolishData, std::sqrt(Sigma0 * Sigma0 + Len * Len / 12.0) * 1.15, 0.6 * Len);
            Optimise(&PolishData, &Moving2, Kcut, 1, 2.5 * kTolerance, W);
          }
          p = Moving2;
          MovingAccepted = true;
        }
      }
    }
  }

  if (!MovingAccepted && Cost > StartCost) return false;
  return Finish(p.Map, W, PolishData.cx, PolishData.cy, PolishData.Scale, pPrepared->CellPx, pPrepared->StartCorners, pDetection);
}

}  // namespace

bool PolishDetection(const Image *pImage, Detection *pDetection) {
  Prepared PreparedFit;
  return Prepare(pImage, pDetection, &PreparedFit) && Solve(pImage, &PreparedFit, pDetection);
}

bool PreparePolish(const Image *pImage, const Detection *pDetection, PolishTask *pTask) {
  Prepared PreparedFit;
  if (!Prepare(pImage, pDetection, &PreparedFit)) return false;
  const Fit &PolishData = *PreparedFit.pFit;
  const Params &p = PreparedFit.p;
  const BoxInfo &Bounds = PreparedFit.Box;
  // Both windows must stay below one cell, so that a pixel sees at most one boundary per axis.
  const double Widest = std::max(PreparedFit.Window, PreparedFit.Reach) * Bounds.Gmax * 1.02;
  if (2 * Widest >= 1 || p.s[0] > 1.4 || Bounds.x1 < Bounds.x0 || Bounds.y1 < Bounds.y0) return false;
  PolishTask::Gpu &g = pTask->GpuTask;
  g = PolishTask::Gpu();
  for (int k = 0; k < 8; ++k) g.g[k] = static_cast<float>(p.Map.g[k]);
  g.cx = static_cast<float>(PolishData.cx - Bounds.x0);
  g.cy = static_cast<float>(PolishData.cy - Bounds.y0);
  g.Scale = static_cast<float>(PolishData.Scale);
  g.HalfWindow = static_cast<float>(PreparedFit.Window);
  g.Reach = static_cast<float>(PreparedFit.Reach);
  g.Widest = static_cast<float>(PreparedFit.Window * Bounds.Gmax * 1.02);
  g.Smax = static_cast<float>(p.Smax);
  g.Sigma = static_cast<float>(p.s[0]);
  g.Tol = static_cast<float>(kTolerance);
  g.Cells = PolishData.Width;
  g.Iterations = kIterations;
  g.x0 = Bounds.x0;
  g.y0 = Bounds.y0;
  g.Columns = Bounds.x1 - Bounds.x0 + 1;
  g.Rows = Bounds.y1 - Bounds.y0 + 1;
  g.Thin = Bounds.Thin;
  g.Shift = std::max(1, static_cast<int>(std::lround(Bounds.Thin * 0.382)));
  for (int k = 0; k < kPad * kPad; ++k) g.Cls[k / 16] |= static_cast<uint32_t>(PolishData.Cls[k / kPad][k % kPad]) << (2 * (k % 16));
  pTask->cx = PolishData.cx;
  pTask->cy = PolishData.cy;
  pTask->Scale = PolishData.Scale;
  pTask->CellPx = PreparedFit.CellPx;
  std::copy(&PreparedFit.StartCorners[0][0], &PreparedFit.StartCorners[0][0] + 8, &pTask->StartCorners[0][0]);
  return true;
}

PolishOutcome FinishPolish(const PolishTask &Task, const PolishFit &FittedTask, Detection *pDetection) {
  // A wide blur may be motion, which only PolishDetection fits.
  if (FittedTask.PolishStatus != 1 || (FittedTask.n >= 40 && std::max(FittedTask.p[8], FittedTask.p[9]) > 1.4f)) return PolishOutcome::kUnsuited;
  if (FittedTask.n < 40 || !(FittedTask.Cost <= FittedTask.StartCost)) return PolishOutcome::kRejected;
  Mapping Map;
  for (int k = 0; k < 8; ++k) Map.g[k] = FittedTask.p[k];
  return Finish(Map, Task.GpuTask.Cells, Task.cx, Task.cy, Task.Scale, Task.CellPx, Task.StartCorners, pDetection) ? PolishOutcome::kPolished
                                                                                                          : PolishOutcome::kRejected;
}

}  // namespace vkat
