#pragma once

// Edge search on whole pixels for the first refinement pass (internal, not installed). The scalar form is the
// reference; the SSE2 and NEON forms give the same integers.

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>

#if defined(__SSE2__) || defined(_M_X64)
#include <emmintrin.h>
#define VKAPRILTAG_LOBE_SSE2 1
#elif defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#define VKAPRILTAG_LOBE_NEON 1
#endif
#if defined(VKAPRILTAG_LOBE_SSE2) || defined(VKAPRILTAG_LOBE_NEON)
#define VKAPRILTAG_LOBE_SIMD 1
#endif

namespace vkat::lobe {

// The run of positive differences around the strongest one: its peak, ends and first two moments.
struct Lobe {
  int Best = 0, First = 0, Last = 0, Sum = 0, Moment = 0;
};

// The largest n of the vector forms: n differences need n + 1 of their sixteen values.
constexpr int kMaxSimdDifferences = 15;

// Takes d[j] = Sign * (v[j + 1] - v[j]) for j in [0, n), finds the first largest d and the run of values above a
// twentieth of it. Returns false, leaving pOut unchanged, if the largest is below Minimum.
// ValueAt: returns v[j] for j in [0, n].
// n: number of differences, at most 32.
// Sign: 1 or -1.
// Minimum: smallest accepted peak, at least 1.
// pOut: receives the lobe.
template <typename Value>
inline bool FindScalar(Value ValueAt, int n, int Sign, int Minimum, Lobe *pOut) {
  int d[32], Best = 0, bj = -1;
  int Prev = ValueAt(0);
  for (int j = 0; j < n; ++j) {
    const int v = ValueAt(j + 1);
    d[j] = (v - Prev) * Sign;
    Prev = v;
    if (d[j] > Best) {
      Best = d[j];
      bj = j;
    }
  }
  if (bj < 0 || Best < Minimum) return false;
  const int Cut = Best / 20;
  int jl = bj, jr = bj;
  while (jl > 0 && d[jl - 1] > Cut) --jl;
  while (jr < n - 1 && d[jr + 1] > Cut) ++jr;
  int Sum = 0, Moment = 0;
  for (int j = jl; j <= jr; ++j) {
    Sum += d[j];
    Moment += d[j] * j;
  }
  *pOut = {Best, jl, jr, Sum, Moment};
  return true;
}

#if defined(VKAPRILTAG_LOBE_SIMD)

#if defined(VKAPRILTAG_LOBE_NEON)
using V16 = int16x8_t;
constexpr int kMaskBits = 4;  // bits per lane of a Mask

// Returns eight values loaded from memory.
// p: eight values, no alignment needed.
inline V16 Load(const int16_t *p) { return vld1q_s16(p); }

// Stores eight lanes.
// p: room for eight values.
// v: the lanes.
inline void Store(int16_t *p, V16 v) { vst1q_s16(p, v); }

// Returns a vector of eight equal values.
// v: the value, taken as 16 bits.
inline V16 Set(int v) { return vdupq_n_s16(static_cast<int16_t>(v)); }

// Returns the lane-wise sum.
// a, b: the terms.
inline V16 Add(V16 a, V16 b) { return vaddq_s16(a, b); }

// Returns the lane-wise difference a - b.
// a, b: the operands.
inline V16 Sub(V16 a, V16 b) { return vsubq_s16(a, b); }

// Returns the bitwise and.
// a, b: the operands.
inline V16 And(V16 a, V16 b) { return vandq_s16(a, b); }

// Returns the bitwise exclusive or.
// a, b: the operands.
inline V16 Xor(V16 a, V16 b) { return veorq_s16(a, b); }

// Returns lanes of all ones where a > b, else zero.
// a, b: signed operands.
inline V16 Greater(V16 a, V16 b) { return vreinterpretq_s16_u16(vcgtq_s16(a, b)); }

// Returns lanes of all ones where a equals b, else zero.
// a, b: the operands.
inline V16 Equal(V16 a, V16 b) { return vreinterpretq_s16_u16(vceqq_s16(a, b)); }

// Returns lanes 1 to 7 of a followed by lane 0 of b.
// a, b: the lower and upper eight of sixteen values.
inline V16 Next(V16 a, V16 b) { return vextq_s16(a, b, 1); }

// Returns the largest of the sixteen lanes.
// a, b: the two halves.
inline int Max(V16 a, V16 b) { return vmaxvq_s16(vmaxq_s16(a, b)); }

// Returns kMaskBits bits per lane of two comparison results, lane 0 of a lowest.
// a, b: lanes of all ones or zero.
inline uint64_t Mask(V16 a, V16 b) {
  const uint8x16_t m = vcombine_u8(vmovn_u16(vreinterpretq_u16_s16(a)), vmovn_u16(vreinterpretq_u16_s16(b)));
  return vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(m), 4)), 0);
}

// Returns the sum over all sixteen lanes of a * ka + b * kb.
// a, b: the values.
// ka, kb: their weights.
inline int Dot(V16 a, V16 ka, V16 b, V16 kb) {
  int32x4_t s = vmull_s16(vget_low_s16(a), vget_low_s16(ka));
  s = vmlal_high_s16(s, a, ka);
  s = vmlal_s16(s, vget_low_s16(b), vget_low_s16(kb));
  return vaddvq_s32(vmlal_high_s16(s, b, kb));
}

// Returns eight pixels as 16-bit values.
// p: the first pixel.
inline V16 Widen8(const uint8_t *p) { return vreinterpretq_s16_u16(vmovl_u8(vld1_u8(p))); }

// Reads sixteen pixels as 16-bit values.
// p: the first pixel.
// a, b: receive the first and last eight.
inline void Widen16(const uint8_t *p, V16 *a, V16 *b) {
  const uint8x16_t v = vld1q_u8(p);
  *a = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(v)));
  *b = vreinterpretq_s16_u16(vmovl_high_u8(v));
}

// Transposes an 8 x 8 block in place.
// r: its eight rows.
inline void Transpose(V16 r[8]) {
  const auto s32 = [](V16 v) { return vreinterpretq_s32_s16(v); };
  const auto s64 = [](int32x4_t v) { return vreinterpretq_s64_s32(v); };
  V16 a[8];
  for (int i = 0; i < 8; i += 2) {
    a[i] = vtrn1q_s16(r[i], r[i + 1]);
    a[i + 1] = vtrn2q_s16(r[i], r[i + 1]);
  }
  int32x4_t b[8];
  for (int i = 0; i < 8; i += 4) {
    for (int k = 0; k < 2; ++k) {
      b[i + k] = vtrn1q_s32(s32(a[i + k]), s32(a[i + k + 2]));
      b[i + k + 2] = vtrn2q_s32(s32(a[i + k]), s32(a[i + k + 2]));
    }
  }
  for (int k = 0; k < 4; ++k) {
    r[k] = vreinterpretq_s16_s64(vtrn1q_s64(s64(b[k]), s64(b[k + 4])));
    r[k + 4] = vreinterpretq_s16_s64(vtrn2q_s64(s64(b[k]), s64(b[k + 4])));
  }
}
#else
using V16 = __m128i;
constexpr int kMaskBits = 1;

// Returns eight values loaded from memory.
// p: eight values, no alignment needed.
inline V16 Load(const int16_t *p) { return _mm_loadu_si128(reinterpret_cast<const __m128i *>(p)); }

// Stores eight lanes.
// p: room for eight values.
// v: the lanes.
inline void Store(int16_t *p, V16 v) { _mm_storeu_si128(reinterpret_cast<__m128i *>(p), v); }

// Returns a vector of eight equal values.
// v: the value, taken as 16 bits.
inline V16 Set(int v) { return _mm_set1_epi16(static_cast<int16_t>(v)); }

// Returns the lane-wise sum.
// a, b: the terms.
inline V16 Add(V16 a, V16 b) { return _mm_add_epi16(a, b); }

// Returns the lane-wise difference a - b.
// a, b: the operands.
inline V16 Sub(V16 a, V16 b) { return _mm_sub_epi16(a, b); }

// Returns the bitwise and.
// a, b: the operands.
inline V16 And(V16 a, V16 b) { return _mm_and_si128(a, b); }

// Returns the bitwise exclusive or.
// a, b: the operands.
inline V16 Xor(V16 a, V16 b) { return _mm_xor_si128(a, b); }

// Returns lanes of all ones where a > b, else zero.
// a, b: signed operands.
inline V16 Greater(V16 a, V16 b) { return _mm_cmpgt_epi16(a, b); }

// Returns lanes of all ones where a equals b, else zero.
// a, b: the operands.
inline V16 Equal(V16 a, V16 b) { return _mm_cmpeq_epi16(a, b); }

// Returns lanes 1 to 7 of a followed by lane 0 of b.
// a, b: the lower and upper eight of sixteen values.
inline V16 Next(V16 a, V16 b) { return _mm_or_si128(_mm_srli_si128(a, 2), _mm_slli_si128(b, 14)); }

// Returns the largest of the sixteen lanes.
// a, b: the two halves.
inline int Max(V16 a, V16 b) {
  __m128i m = _mm_max_epi16(a, b);
  m = _mm_max_epi16(m, _mm_srli_si128(m, 8));
  m = _mm_max_epi16(m, _mm_srli_si128(m, 4));
  m = _mm_max_epi16(m, _mm_srli_si128(m, 2));
  return static_cast<int16_t>(_mm_cvtsi128_si32(m));
}

// Returns kMaskBits bits per lane of two comparison results, lane 0 of a lowest.
// a, b: lanes of all ones or zero.
inline uint64_t Mask(V16 a, V16 b) {
  return static_cast<uint64_t>(static_cast<uint32_t>(_mm_movemask_epi8(_mm_packs_epi16(a, b))));
}

// Returns the sum over all sixteen lanes of a * ka + b * kb.
// a, b: the values.
// ka, kb: their weights.
inline int Dot(V16 a, V16 ka, V16 b, V16 kb) {
  __m128i s = _mm_add_epi32(_mm_madd_epi16(a, ka), _mm_madd_epi16(b, kb));
  s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
  return _mm_cvtsi128_si32(_mm_add_epi32(s, _mm_srli_si128(s, 4)));
}

// Returns eight pixels as 16-bit values.
// p: the first pixel.
inline V16 Widen8(const uint8_t *p) {
  return _mm_unpacklo_epi8(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(p)), _mm_setzero_si128());
}

// Reads sixteen pixels as 16-bit values.
// p: the first pixel.
// a, b: receive the first and last eight.
inline void Widen16(const uint8_t *p, V16 *a, V16 *b) {
  const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p));
  *a = _mm_unpacklo_epi8(v, _mm_setzero_si128());
  *b = _mm_unpackhi_epi8(v, _mm_setzero_si128());
}

// Transposes an 8 x 8 block in place.
// r: its eight rows.
inline void Transpose(V16 r[8]) {
  __m128i a[8], b[8];
  for (int i = 0; i < 4; ++i) {
    a[2 * i] = _mm_unpacklo_epi16(r[i], r[i + 4]);
    a[2 * i + 1] = _mm_unpackhi_epi16(r[i], r[i + 4]);
  }
  for (int i = 0; i < 4; ++i) {
    b[2 * i] = _mm_unpacklo_epi16(a[i], a[i + 4]);
    b[2 * i + 1] = _mm_unpackhi_epi16(a[i], a[i + 4]);
  }
  for (int i = 0; i < 4; ++i) {
    r[2 * i] = _mm_unpacklo_epi16(b[i], b[i + 4]);
    r[2 * i + 1] = _mm_unpackhi_epi16(b[i], b[i + 4]);
  }
}
#endif

// Does what FindScalar does over sixteen values, of which those past n are ignored.
// a, b: the first and last eight values.
// n: number of differences, at most kMaxSimdDifferences.
// Sign: 1 or -1.
// Minimum: smallest accepted peak, at least 1.
// pOut: receives the lobe; unchanged when false is returned.
inline bool Find(V16 a, V16 b, int n, int Sign, int Minimum, Lobe *pOut) {
  alignas(16) static constexpr int16_t kIndex[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
  const V16 ia = Load(kIndex), ib = Load(kIndex + 8), Count = Set(n), Flip = Set(Sign < 0 ? -1 : 0);
  V16 da = Sub(Xor(Sub(Next(a, b), a), Flip), Flip), db = Sub(Xor(Sub(Next(b, b), b), Flip), Flip);
  da = And(da, Greater(Count, ia));
  db = And(db, Greater(Count, ib));
  const int Best = Max(da, db);
  if (Best < Minimum) return false;
  const V16 Top = Set(Best), Cut = Set(Best / 20);
  const int Peak = std::countr_zero(Mask(Equal(da, Top), Equal(db, Top)));  // in mask bits
  const uint64_t Above = Mask(Greater(da, Cut), Greater(db, Cut));
  const uint64_t GapsBelow = ~Above & ((uint64_t{1} << Peak) - 1);
  const int First = GapsBelow == 0 ? 0 : (63 - std::countl_zero(GapsBelow)) / kMaskBits + 1;
  const int Last = (Peak + std::countr_one(Above >> Peak)) / kMaskBits - 1;
  const V16 lo = Set(First - 1), hi = Set(Last + 1), One = Set(1);
  da = And(da, And(Greater(ia, lo), Greater(hi, ia)));
  db = And(db, And(Greater(ib, lo), Greater(hi, ib)));
  *pOut = {Best, First, Last, Dot(da, One, db, One), Dot(da, ia, db, ib)};
  return true;
}

// Reads the sixteen values from p along a row.
// p: the first pixel.
// Stride: bytes from one row to the next.
// Smooth: weights each pixel 1, 2, 1 with those in the rows above and below, which must exist.
// a, b: receive the first and last eight values.
inline void RowValues(const uint8_t *p, ptrdiff_t Stride, bool Smooth, V16 *a, V16 *b) {
  Widen16(p, a, b);
  if (!Smooth) return;
  V16 ua, ub, da, db;
  Widen16(p - Stride, &ua, &ub);
  Widen16(p + Stride, &da, &db);
  *a = Add(Add(*a, *a), Add(ua, da));
  *b = Add(Add(*b, *b), Add(ub, db));
}

constexpr int kMaxColumnRows = 24;  // rows ColumnValues takes

// Reads eight neighbouring columns of pixels, turned so that column k is Out[k].
// p: the top pixel of the first column.
// Stride: bytes from one row to the next.
// Rows: pixels per column, at most kMaxColumnRows; Out is filled up to the next multiple of 8, repeating the last row.
// Smooth: weights each pixel 1, 2, 1 with those left and right of it, which must exist.
// Out: receives the columns.
inline void ColumnValues(const uint8_t *p, ptrdiff_t Stride, int Rows, bool Smooth, int16_t Out[8][40]) {
  for (int Base = 0; Base < Rows; Base += 8) {
    V16 r[8];
    for (int i = 0; i < 8; ++i) {
      const uint8_t *q = p + std::min(Base + i, Rows - 1) * Stride;
      r[i] = Widen8(q);
      if (Smooth) r[i] = Add(Add(r[i], r[i]), Add(Widen8(q - 1), Widen8(q + 1)));
    }
    Transpose(r);
    for (int k = 0; k < 8; ++k) Store(Out[k] + Base, r[k]);
  }
}

#endif  // VKAPRILTAG_LOBE_SIMD

}  // namespace vkat::lobe
