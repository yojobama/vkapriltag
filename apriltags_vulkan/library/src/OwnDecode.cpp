#include "OwnDecode.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>

// Derived from AprilRobotics apriltag v3.4.5 (apriltag.c, common/g2d.c, apriltag_math.h, common/homography.h),
// Copyright (C) 2013-2016 The Regents of The University of Michigan, BSD-2-Clause; see NOTICE.
namespace vkat::own {

namespace {

constexpr int kMaxCells = 32;                   // the widest border (cells) a family may have
constexpr int kMaxBorder = 8 * kMaxCells;       // border samples
constexpr int kMaxGrid = 1024;                  // TotalWidth squared
constexpr double kPi = 3.14159265358979323846;  // M_PI
constexpr double kSingularEps = 1e-8;           // matd.h MATD_EPS

// Returns a code word turned by a quarter turn (libapriltag's rotate90).
// w: the code word.
// NumBits: its length in bits.
uint64_t Rotate90(uint64_t w, int NumBits) {
  int p = NumBits;
  uint64_t l = 0;
  if (NumBits % 4 == 1) {
    p = NumBits - 1;
    l = 1;
  }
  w = ((w >> l) << (p / 4 + l)) | (w >> (3 * p / 4 + l) << l) | (w & l);
  return w & ((uint64_t{1} << NumBits) - 1);
}

// Computes the lower Cholesky factor of a symmetric 3x3 matrix, for the grey model's solve.
// A: the matrix, row-major; only the upper triangle is read.
// R: receives the factor.
void Chol3(const double *A, double *R) {
  R[0] = std::sqrt(A[0]);
  R[3] = A[1] / R[0];
  R[6] = A[2] / R[0];
  R[4] = std::sqrt(A[4] - R[3] * R[3]);
  R[7] = (A[5] - R[3] * R[6]) / R[4];
  R[8] = std::sqrt(A[8] - R[6] * R[6] - R[7] * R[7]);
  R[1] = 0;
  R[2] = 0;
  R[5] = 0;
}

// Inverts a lower triangular 3x3 matrix.
// A: the matrix, row-major.
// R: receives the lower triangle of the inverse; the rest is not written.
void LowerInv3(const double *A, double *R) {
  R[0] = 1 / A[0];
  R[3] = -A[3] * R[0] / A[4];
  R[4] = 1 / A[4];
  R[6] = (-A[6] * R[0] - A[7] * R[3]) / A[8];
  R[7] = -A[7] * R[4] / A[8];
  R[8] = 1 / A[8];
}

// Solves the normal equations from the inverse of their Cholesky factor.
// M: the inverse factor.
// B: the right side.
// R: receives the solution.
void SolveWithInverse(const double *M, const double *B, double *R) {
  double Tmp[3];
  Tmp[0] = M[0] * B[0];
  Tmp[1] = M[3] * B[0] + M[4] * B[1];
  Tmp[2] = M[6] * B[0] + M[7] * B[1] + M[8] * B[2];
  R[0] = M[0] * Tmp[0] + M[3] * Tmp[1] + M[6] * Tmp[2];
  R[1] = M[4] * Tmp[1] + M[7] * Tmp[2];
  R[2] = M[8] * Tmp[2];
}

// Upper triangle of J'J for the points (x, y), accumulated in order.
struct NormalMatrix {
  double A[9] = {};

  // Adds one point to the sums.
  // x: its x.
  // y: its y.
  void Add(double x, double y) {
    A[0] += x * x;
    A[1] += x * y;
    A[2] += x;
    A[4] += y * y;
    A[5] += y;
    A[8] += 1;
  }
};

// Returns matd_plu()'s singular flag for a 3x3 matrix.
// a: the matrix, row-major.
bool Singular3(const double *a) {
  double lu[3][3];
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) lu[i][j] = a[i * 3 + j];
  }
  bool Singular = false;
  for (int j = 0; j < 3; j++) {
    for (int i = 0; i < 3; i++) {
      const int Kmax = i < j ? i : j;
      double Acc = 0;
      for (int k = 0; k < Kmax; k++) Acc += lu[i][k] * lu[k][j];
      lu[i][j] -= Acc;
    }
    int p = j;
    for (int i = j + 1; i < 3; i++) {
      if (std::fabs(lu[i][j]) > std::fabs(lu[p][j])) p = i;
    }
    if (p != j) {
      for (int k = 0; k < 3; k++) std::swap(lu[p][k], lu[j][k]);
    }
    double LUjj = lu[j][j];
    if (std::fabs(LUjj) < kSingularEps) Singular = true;
    if (LUjj != 0) {
      LUjj = 1.0 / LUjj;
      for (int i = j + 1; i < 3; i++) lu[i][j] *= LUjj;
    }
  }
  return Singular;
}

// Returns the bilinear grey value at a point, or -1 if the 2x2 neighbourhood leaves the image.
// pImage: the image.
// px: x in pixel-edge coordinates.
// py: y likewise.
inline double ValueForPixel(const Image *pImage, double px, double py) {
  const double fx = px - 0.5, fy = py - 0.5;
  int x1, x2, y1, y2;
  if (fx > -2147483648.0 && fx < 2147483647.0 && fy > -2147483648.0 && fy < 2147483647.0) {
    const int tx = static_cast<int>(fx), ty = static_cast<int>(fy);
    x1 = tx - (fx < tx);
    x2 = tx + (fx > tx);
    y1 = ty - (fy < ty);
    y2 = ty + (fy > ty);
  } else {
    x1 = std::floor(fx);
    x2 = std::ceil(fx);
    y1 = std::floor(fy);
    y2 = std::ceil(fy);
  }
  const double x = fx - x1;
  const double y = fy - y1;
  if (x1 < 0 || x2 >= pImage->Width || y1 < 0 || y2 >= pImage->Height) return -1;
  return pImage->pData[y1 * pImage->Stride + x1] * (1 - x) * (1 - y) + pImage->pData[y1 * pImage->Stride + x2] * x * (1 - y) +
         pImage->pData[y2 * pImage->Stride + x1] * (1 - x) * y + pImage->pData[y2 * pImage->Stride + x2] * x * y;
}

// The number of rotations tried by the code lookup.
constexpr int kRotations = 4;

}  // namespace

class FamilyTables {
 public:
  // Builds the tables of a family; `ok` is false if it is not supported.
  // f: the family; it must outlive the tables.
  explicit FamilyTables(const Family *f)
      : pFamily(f), w(f->WidthAtBorder), tw(f->TotalWidth), NumBits(static_cast<int>(f->NumBits)),
        MaxHamming(f->MaxHamming), Reversed(f->ReversedBorder) {
    ok = BuildBorder() && BuildBits() && BuildIndex();
    for (int r = 0; r < kRotations; ++r) {
      const double Theta = r * kPi / 2.0;
      RotCos[r] = std::cos(Theta);
      RotSin[r] = std::sin(Theta);
    }
  }

  const Family *pFamily;
  int w, tw, NumBits, MaxHamming;
  bool Reversed;
  bool ok = false;

  // The border samples: tag coordinates, in the order the grey models take them.
  int Nborder = 0;
  double bx[kMaxBorder], by[kMaxBorder];
  // The inverse Cholesky factor of each model's J'J when every border sample is read (white, black).
  double FullInverse[2][9];

  struct Bit {
    double x, y;
    int Cell;
    int Neighbour[4];  // up, left, right, down: the grid cell of a payload bit there, or -1
  };
  std::vector<Bit> Bits;

  // The codes bucketed by each of four bit blocks: a code within three bits of a word equals it
  // exactly in at least one block.
  int Shift[4] = {}, BlockBits[4] = {};
  std::vector<uint32_t> Start[4];
  std::vector<uint32_t> Ids[4];

  double RotCos[kRotations], RotSin[kRotations];

 private:
  // Lists the border samples and the inverse factors of the full grey models. Returns false if the border width is not
  // supported.
  bool BuildBorder() {
    if (w < 2 || w > kMaxCells) return false;
    const float wf = static_cast<float>(w);
    const float Patterns[8][5] = {
        {-0.5f, 0.5f, 0, 1, 1},
        {0.5f, 0.5f, 0, 1, 0},
        {static_cast<float>(w + 0.5), 0.5f, 0, 1, 1},
        {static_cast<float>(w - 0.5), 0.5f, 0, 1, 0},
        {0.5f, -0.5f, 1, 0, 1},
        {0.5f, 0.5f, 1, 0, 0},
        {0.5f, static_cast<float>(w + 0.5), 1, 0, 1},
        {0.5f, static_cast<float>(w - 0.5), 1, 0, 0},
    };
    NormalMatrix Sums[2];
    Nborder = 0;
    for (int p = 0; p < 8; ++p) {
      const float *pPat = Patterns[p];
      for (int i = 0; i < w; ++i) {
        const float tx01 = (pPat[0] + static_cast<float>(i) * pPat[2]) / wf;
        const float ty01 = (pPat[1] + static_cast<float>(i) * pPat[3]) / wf;
        const double Tagx = 2 * (static_cast<double>(tx01) - 0.5);
        const double Tagy = 2 * (static_cast<double>(ty01) - 0.5);
        bx[Nborder] = Tagx;
        by[Nborder] = Tagy;
        ++Nborder;
        Sums[p & 1].Add(Tagx, Tagy);
      }
    }
    for (int m = 0; m < 2; ++m) {
      double Chol[9];
      Chol3(Sums[m].A, Chol);
      LowerInv3(Chol, FullInverse[m]);
    }
    return true;
  }

  // Lays out the payload bits and their neighbours. Returns false if the grid or the bit count is not supported.
  bool BuildBits() {
    if (tw < 1 || tw * tw > kMaxGrid || NumBits < 1 || NumBits > 63) return false;
    const int MinCoord = (w - tw) / 2;
    std::vector<int> CellOf(static_cast<size_t>(tw) * tw, -1);
    Bits.resize(NumBits);
    for (int i = 0; i < NumBits; ++i) {
      const int Bity = static_cast<int>(pFamily->pBitY[i]), Bitx = static_cast<int>(pFamily->pBitX[i]);
      const int gy = Bity - MinCoord, gx = Bitx - MinCoord;
      if (gy < 0 || gy >= tw || gx < 0 || gx >= tw) return false;
      Bit &b = Bits[i];
      const double Tagx01 = (Bitx + 0.5) / w;
      const double Tagy01 = (Bity + 0.5) / w;
      b.x = 2 * (Tagx01 - 0.5);
      b.y = 2 * (Tagy01 - 0.5);
      b.Cell = gy * tw + gx;
      CellOf[b.Cell] = i;
    }
    for (Bit &b : Bits) {
      const int gy = b.Cell / tw, gx = b.Cell % tw;
      const int dy[4] = {-1, 0, 0, 1}, dx[4] = {0, -1, 1, 0};
      for (int k = 0; k < 4; ++k) {
        const int ny = gy + dy[k], nx = gx + dx[k];
        const bool Inside = ny >= 0 && ny < tw && nx >= 0 && nx < tw;
        b.Neighbour[k] = Inside && CellOf[ny * tw + nx] >= 0 ? ny * tw + nx : -1;
      }
    }
    return true;
  }

  // Buckets the codes by four bit blocks. Returns false if MaxHamming or a block size is not supported.
  bool BuildIndex() {
    if (MaxHamming < 0 || MaxHamming > 3) return false;
    int at = 0;
    for (int k = 0; k < 4; ++k) {
      Shift[k] = at;
      BlockBits[k] = (NumBits - at) / (4 - k);
      at += BlockBits[k];
      if (BlockBits[k] > 20) return false;
      const uint64_t Mask = (uint64_t{1} << BlockBits[k]) - 1;
      Start[k].assign((size_t{1} << BlockBits[k]) + 1, 0);
      for (uint32_t i = 0; i < pFamily->NumCodes; ++i) ++Start[k][((pFamily->pCodes[i] >> Shift[k]) & Mask) + 1];
      for (size_t b = 1; b < Start[k].size(); ++b) Start[k][b] += Start[k][b - 1];
      Ids[k].assign(pFamily->NumCodes, 0);
      std::vector<uint32_t> Fill(Start[k].begin(), Start[k].end() - 1);
      for (uint32_t i = 0; i < pFamily->NumCodes; ++i) Ids[k][Fill[(pFamily->pCodes[i] >> Shift[k]) & Mask]++] = i;
    }
    return true;
  }
};

namespace {

// Reads the border and payload cells of a quad. Returns the decision margin, or -1 (with *pRcodeOut 0) if the polarity
// is wrong.
// f: the family's tables.
// Sharpening: weight of the sharpening kernel.
// pImage: the frame.
// h: the quad's homography, 9 values.
// pRcodeOut: receives the code word.
float SampleFamily(const FamilyTables &f, double Sharpening, const Image *pImage, const double *h,
                   uint64_t *pRcodeOut) {
  *pRcodeOut = 0;
  const int w = f.w;
  // Grey models of the white and black border cells: intensity = C0 x + C1 y + C2.
  double B[2][3] = {{0, 0, 0}, {0, 0, 0}};
  uint8_t Read[kMaxBorder];
  bool All[2] = {true, true};
  // The border samples projected in one pass over the table, which vectorises.
  double BorderX[kMaxBorder], BorderY[kMaxBorder];
  for (int k = 0; k < f.Nborder; ++k) Project(h, f.bx[k], f.by[k], &BorderX[k], &BorderY[k]);
  double Value[kMaxBorder];
  for (int k = 0; k < f.Nborder; ++k) {
    const int ix = BorderX[k], iy = BorderY[k];
    Read[k] = ix >= 0 && iy >= 0 && ix < pImage->Width && iy < pImage->Height;
    Value[k] = Read[k] ? pImage->pData[iy * pImage->Stride + ix] : 0;
    if (!Read[k]) All[(k / w) & 1] = false;
  }
  if (All[0] && All[1]) {
    // A white and a black run side by side: their sums do not wait for each other.
    for (int p = 0; p < 8; p += 2) {
      for (int i = 0; i < w; ++i) {
        const int k0 = p * w + i, k1 = k0 + w;
        const double v0 = Value[k0], v1 = Value[k1];
        B[0][0] += f.bx[k0] * v0;
        B[1][0] += f.bx[k1] * v1;
        B[0][1] += f.by[k0] * v0;
        B[1][1] += f.by[k1] * v1;
        B[0][2] += v0;
        B[1][2] += v1;
      }
    }
  } else {
    for (int k = 0; k < 8 * w; ++k) {
      if (!Read[k]) continue;
      double *b = B[(k / w) & 1];
      b[0] += f.bx[k] * Value[k];
      b[1] += f.by[k] * Value[k];
      b[2] += Value[k];
    }
  }
  double C[2][3];
  for (int m = 0; m < 2; ++m) {
    if (All[m]) {
      SolveWithInverse(f.FullInverse[m], B[m], C[m]);
      continue;
    }
    NormalMatrix Sums;
    for (int p = m; p < 8; p += 2) {
      for (int i = 0; i < w; ++i) {
        const int k = p * w + i;
        if (Read[k]) Sums.Add(f.bx[k], f.by[k]);
      }
    }
    double Chol[9], Inverse[9];
    Chol3(Sums.A, Chol);
    LowerInv3(Chol, Inverse);
    SolveWithInverse(Inverse, B[m], C[m]);
  }
  const double *cw = C[0], *cb = C[1];
  const double White0 = cw[0] * 0 + cw[1] * 0 + cw[2];
  const double Black0 = cb[0] * 0 + cb[1] * 0 + cb[2];
  if ((White0 - Black0 < 0) != f.Reversed) return -1;

  const int tw = f.tw;
  double Values[kMaxGrid];
  std::memset(Values, 0, sizeof(double) * tw * tw);
  bool Finite = true;
  double BitX[64], BitY[64];
  for (size_t k = 0; k < f.Bits.size(); ++k) Project(h, f.Bits[k].x, f.Bits[k].y, &BitX[k], &BitY[k]);
  for (size_t k = 0; k < f.Bits.size(); ++k) {
    const FamilyTables::Bit &BitValue = f.Bits[k];
    const double v = ValueForPixel(pImage, BitX[k], BitY[k]);
    if (v == -1) continue;
    const double Thresh = ((cb[0] * BitValue.x + cb[1] * BitValue.y + cb[2]) + (cw[0] * BitValue.x + cw[1] * BitValue.y + cw[2])) / 2.0;
    Values[BitValue.Cell] = v - Thresh;
    Finite = Finite && std::isfinite(Thresh);
  }

  double Sharp[64];
  const int NumBits = f.NumBits;
  if (Finite) {
    for (int i = 0; i < NumBits; ++i) {
      const FamilyTables::Bit &BitValue = f.Bits[i];
      double s = 0;
      if (BitValue.Neighbour[0] >= 0) s += Values[BitValue.Neighbour[0]] * -1;
      if (BitValue.Neighbour[1] >= 0) s += Values[BitValue.Neighbour[1]] * -1;
      s += Values[BitValue.Cell] * 4;
      if (BitValue.Neighbour[2] >= 0) s += Values[BitValue.Neighbour[2]] * -1;
      if (BitValue.Neighbour[3] >= 0) s += Values[BitValue.Neighbour[3]] * -1;
      Sharp[i] = s;
    }
  } else {
    // Non-finite values: the sharpening kernel's zero taps matter, so run it over the whole grid.
    double AllSharp[kMaxGrid];
    for (int y = 0; y < tw; y++) {
      for (int x = 0; x < tw; x++) {
        AllSharp[y * tw + x] = 0;
        for (int i = 0; i < 3; i++) {
          for (int j = 0; j < 3; j++) {
            if ((y + i - 1) < 0 || (y + i - 1) > tw - 1 || (x + j - 1) < 0 || (x + j - 1) > tw - 1) continue;
            static const double s_Kernel[9] = {0, -1, 0, -1, 4, -1, 0, -1, 0};
            AllSharp[y * tw + x] += Values[(y + i - 1) * tw + (x + j - 1)] * s_Kernel[i * 3 + j];
          }
        }
      }
    }
    for (int i = 0; i < NumBits; ++i) Sharp[i] = AllSharp[f.Bits[i].Cell];
  }

  float BlackScore = 0, WhiteScore = 0;
  float BlackScoreCount = 1, WhiteScoreCount = 1;
  uint64_t Rcode = 0;
  for (int i = 0; i < NumBits; ++i) {
    Rcode = (Rcode << 1);
    const double v = Values[f.Bits[i].Cell] + Sharpening * Sharp[i];
    if (v > 0) {
      WhiteScore += v;
      WhiteScoreCount++;
      Rcode |= 1;
    } else {
      BlackScore -= v;
      BlackScoreCount++;
    }
  }
  *pRcodeOut = Rcode;
  return fmin(WhiteScore / WhiteScoreCount, BlackScore / BlackScoreCount);
}

// Finds the lowest-numbered code within MaxHamming bits of the word, over the first rotation that has one. Returns
// false, leaving the outputs unchanged, if there is none.
// f: the family's tables.
// Rcode: the word read.
// pId: receives the tag id.
// pHamming: receives the wrong bits.
// pRotation: receives the quarter turns.
bool Lookup(const FamilyTables &f, uint64_t Rcode, int *pId, int *pHamming, int *pRotation) {
  uint64_t r = Rcode;
  const uint64_t *pCodes = f.pFamily->pCodes;
  for (int Rot = 0; Rot < kRotations; ++Rot, r = Rotate90(r, f.NumBits)) {
    uint32_t Best = UINT32_MAX;
    int BestDistance = 0;
    for (int k = 0; k < 4; ++k) {
      const uint64_t Value = (r >> f.Shift[k]) & ((uint64_t{1} << f.BlockBits[k]) - 1);
      const uint32_t *pIds = f.Ids[k].data();
      for (uint32_t Pos = f.Start[k][Value]; Pos < f.Start[k][Value + 1]; ++Pos) {
        const uint32_t i = pIds[Pos];
        if (i >= Best) break;
        const int d = std::popcount(r ^ pCodes[i]);
        if (d <= f.MaxHamming) {
          Best = i;
          BestDistance = d;
          break;
        }
      }
    }
    if (Best != UINT32_MAX) {
      *pId = static_cast<int>(Best);
      *pHamming = BestDistance;
      *pRotation = Rot;
      return true;
    }
  }
  return false;
}

}  // namespace

bool ComputeHomography(const float p[4][2], Homography *pOut) {
  double c[4][4];
  for (int i = 0; i < 4; i++) {
    c[i][0] = (i == 0 || i == 3) ? -1 : 1;
    c[i][1] = (i == 0 || i == 1) ? -1 : 1;
    c[i][2] = p[i][0];
    c[i][3] = p[i][1];
  }
  double A[] = {
      c[0][0], c[0][1], 1,       0,       0, 0, -c[0][0] * c[0][2], -c[0][1] * c[0][2], c[0][2],
      0,       0,       0,       c[0][0], c[0][1], 1, -c[0][0] * c[0][3], -c[0][1] * c[0][3], c[0][3],
      c[1][0], c[1][1], 1,       0,       0, 0, -c[1][0] * c[1][2], -c[1][1] * c[1][2], c[1][2],
      0,       0,       0,       c[1][0], c[1][1], 1, -c[1][0] * c[1][3], -c[1][1] * c[1][3], c[1][3],
      c[2][0], c[2][1], 1,       0,       0, 0, -c[2][0] * c[2][2], -c[2][1] * c[2][2], c[2][2],
      0,       0,       0,       c[2][0], c[2][1], 1, -c[2][0] * c[2][3], -c[2][1] * c[2][3], c[2][3],
      c[3][0], c[3][1], 1,       0,       0, 0, -c[3][0] * c[3][2], -c[3][1] * c[3][2], c[3][2],
      0,       0,       0,       c[3][0], c[3][1], 1, -c[3][0] * c[3][3], -c[3][1] * c[3][3], c[3][3],
  };
  const double Epsilon = 1e-10;
  for (int Col = 0; Col < 8; Col++) {
    double MaxVal = 0;
    int MaxValIdx = -1;
    for (int Row = Col; Row < 8; Row++) {
      const double Val = std::fabs(A[Row * 9 + Col]);
      if (Val > MaxVal) {
        MaxVal = Val;
        MaxValIdx = Row;
      }
    }
    if (MaxValIdx < 0) return false;
    if (MaxVal < Epsilon) return false;
    if (MaxValIdx != Col) {
      for (int i = Col; i < 9; i++) std::swap(A[Col * 9 + i], A[MaxValIdx * 9 + i]);
    }
    for (int i = Col + 1; i < 8; i++) {
      const double f = A[i * 9 + Col] / A[Col * 9 + Col];
      A[i * 9 + Col] = 0;
      for (int j = Col + 1; j < 9; j++) A[i * 9 + j] -= f * A[Col * 9 + j];
    }
  }
  for (int Col = 7; Col >= 0; Col--) {
    double Sum = 0;
    for (int i = Col + 1; i < 8; i++) Sum += A[Col * 9 + i] * A[i * 9 + 8];
    A[Col * 9 + 8] = (A[Col * 9 + 8] - Sum) / A[Col * 9 + Col];
  }
  const double h[9] = {A[8], A[17], A[26], A[35], A[44], A[53], A[62], A[71], 1};
  if (Singular3(h)) return false;
  std::memcpy(pOut->h, h, sizeof(h));
  return true;
}

Decoder::Decoder() = default;
Decoder::~Decoder() = default;

bool Decoder::Refresh(std::span<const Family *const> Families, double Sharpening) {
  m_Sharpening = Sharpening;
  const int Count = static_cast<int>(Families.size());
  if (Count > kMaxFamilies) return false;
  bool Same = static_cast<int>(m_pFamilies.size()) == Count;
  for (int i = 0; Same && i < Count; ++i) {
    Same = m_pFamilies[i]->pFamily == Families[i] && m_pFamilies[i]->MaxHamming == Families[i]->MaxHamming;
  }
  if (!Same) {
    m_pFamilies.clear();
    for (int i = 0; i < Count; ++i) m_pFamilies.push_back(std::make_unique<FamilyTables>(Families[i]));
  }
  for (const auto &f : m_pFamilies) {
    if (!f->ok) return false;
  }
  return true;
}

bool Decoder::SampleCode(const float p[4][2], bool ReversedBorder, const Image *pImage, Homography *h,
                         RawSample *pRaw) const {
  if (!ComputeHomography(p, h)) return false;
  *pRaw = RawSample{};
  for (const auto &f : m_pFamilies) {
    if (f->Reversed != ReversedBorder) continue;
    pRaw->Margin = SampleFamily(*f, m_Sharpening, pImage, h->h, &pRaw->Rcode);
    pRaw->Valid = true;
    break;
  }
  return true;
}

void Decoder::FillTag(const Family *pFamily, int Id, int Hamming, int Rotation, float Margin,
                      const double *h, DecodedTag *pOut) {
  pOut->pFamily = pFamily;
  pOut->Id = Id;
  pOut->Hamming = Hamming;
  pOut->Rotation = Rotation;
  pOut->Margin = Margin;
  const double Theta = Rotation * kPi / 2.0;
  const double c = std::cos(Theta), s = std::sin(Theta);
  const double R[9] = {c, -s, 0, s, c, 0, 0, 0, 1};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      double Acc = 0;
      for (int k = 0; k < 3; ++k) Acc += h[i * 3 + k] * R[k * 3 + j];
      pOut->h[i * 3 + j] = Acc;
    }
  }
  Project(pOut->h, 0, 0, &pOut->c[0], &pOut->c[1]);
  for (int i = 0; i < 4; i++) {
    const int Tcx = (i == 1 || i == 2) ? 1 : -1;
    const int Tcy = (i < 2) ? 1 : -1;
    Project(pOut->h, Tcx, Tcy, &pOut->p[i][0], &pOut->p[i][1]);
  }
}

int Decoder::Decode(const float p[4][2], bool ReversedBorder, const Image *pImage, Homography *h_out,
                    RawSample *pFirst, DecodedTag *pOut) const {
  Homography Local;
  Homography *h = h_out ? h_out : &Local;
  if (!ComputeHomography(p, h)) return -1;
  if (pFirst) *pFirst = RawSample{};
  int Count = 0;
  for (const auto &f : m_pFamilies) {
    if (f->Reversed != ReversedBorder) continue;
    uint64_t Rcode;
    const float Margin = SampleFamily(*f, m_Sharpening, pImage, h->h, &Rcode);
    if (pFirst && !pFirst->Valid) {
      pFirst->Margin = Margin;
      pFirst->Rcode = Rcode;
      pFirst->Valid = true;
    }
    if (!(Margin >= 0)) continue;
    int Id, Hamming, Rotation;
    if (!Lookup(*f, Rcode, &Id, &Hamming, &Rotation)) continue;
    FillTag(f->pFamily, Id, Hamming, Rotation, Margin, h->h, &pOut[Count++]);
  }
  return Count;
}

Detection Decoder::ToDetection(const DecodedTag &Tag) {
  Detection Det;
  Det.pFamily = Tag.pFamily;
  Det.Id = Tag.Id;
  Det.Hamming = Tag.Hamming;
  Det.DecisionMargin = Tag.Margin;
  std::memcpy(Det.H, Tag.h, sizeof(Tag.h));
  Det.c[0] = Tag.c[0];
  Det.c[1] = Tag.c[1];
  for (int i = 0; i < 4; ++i) {
    Det.p[i][0] = Tag.p[i][0];
    Det.p[i][1] = Tag.p[i][1];
  }
  return Det;
}

namespace {

struct Segment {
  double p[2], u[2], p1[2];
};

// Sets up a line segment with its unit direction.
// s: the segment.
// p0: one end.
// p1: the other end.
void InitSegment(Segment *s, const double p0[2], const double p1[2]) {
  s->p[0] = p0[0];
  s->p[1] = p0[1];
  s->u[0] = p1[0] - p0[0];
  s->u[1] = p1[1] - p0[1];
  const float Mag = sqrtf(static_cast<float>(s->u[0] * s->u[0] + s->u[1] * s->u[1]));
  s->u[0] /= Mag;
  s->u[1] /= Mag;
  s->p1[0] = p1[0];
  s->p1[1] = p1[1];
}

// Returns the position of a point along a segment's direction, from its first end.
// s: the segment.
// q: the point.
double Coordinate(const Segment &s, const double q[2]) {
  return (q[0] - s.p[0]) * s.u[0] + (q[1] - s.p[1]) * s.u[1];
}

// Returns whether two segments cross; parallel ones do not.
// a: one segment.
// b: the other.
bool SegmentsIntersect(const Segment &a, const Segment &b) {
  const double m00 = a.u[0], m01 = -b.u[0], m10 = a.u[1], m11 = -b.u[1];
  const double Det = m00 * m11 - m01 * m10;
  if (std::fabs(Det) < 0.00000001) return false;
  const double i00 = m11 / Det, i01 = -m01 / Det;
  const double b00 = b.p[0] - a.p[0], b10 = b.p[1] - a.p[1];
  const double x00 = i00 * b00 + i01 * b10;
  const double Tmp[2] = {a.u[0] * x00 + a.p[0], a.u[1] * x00 + a.p[1]};

  double lo = Coordinate(a, a.p), hi = Coordinate(a, a.p1), c = Coordinate(a, Tmp);
  if ((c < lo && c < hi) || (c > lo && c > hi)) return false;
  lo = Coordinate(b, b.p);
  hi = Coordinate(b, b.p1);
  c = Coordinate(b, Tmp);
  if ((c < lo && c < hi) || (c > lo && c > hi)) return false;
  return true;
}

// Returns whether any side of one quad crosses a side of another.
// a: one quad's corners.
// b: the other's.
bool EdgesIntersect(const double a[4][2], const double b[4][2]) {
  for (int ia = 0; ia < 4; ia++) {
    Segment sa;
    InitSegment(&sa, a[ia], a[(ia + 1) % 4]);
    for (int ib = 0; ib < 4; ib++) {
      Segment sb;
      InitSegment(&sb, b[ib], b[(ib + 1) % 4]);
      if (SegmentsIntersect(sa, sb)) return true;
    }
  }
  return false;
}

// Returns whether a quad contains a point, by the winding number.
// Poly: the corners.
// q: the point.
bool ContainsPoint(const double Poly[4][2], const double q[2]) {
  int LastQuadrant = 0;
  int QuadAcc = 0;
  for (int i = 0; i <= 4; i++) {
    const double *p = Poly[i % 4];
    int Quadrant;
    if (p[0] < q[0]) {
      Quadrant = (p[1] < q[1]) ? 2 : 1;
    } else {
      Quadrant = (p[1] < q[1]) ? 3 : 0;
    }
    if (i > 0) {
      const int Dquadrant = Quadrant - LastQuadrant;
      switch (Dquadrant) {
        case -3:
        case 1:
          QuadAcc++;
          break;
        case -1:
        case 3:
          QuadAcc--;
          break;
        case -2:
        case 2: {
          const double *p0 = Poly[i - 1];
          const double nx = p[1] - q[1];
          const double ny = -p[0] + q[0];
          const double Dot = nx * (p0[0] - q[0]) + ny * (p0[1] - q[1]);
          if (Dot < 0) {
            QuadAcc -= 2;
          } else {
            QuadAcc += 2;
          }
          break;
        }
        default:
          break;
      }
    }
    LastQuadrant = Quadrant;
  }
  return (QuadAcc >= 2) || (QuadAcc <= -2);
}

// Computes a point inside a quad: the mean of its first three corners.
// Poly: the corners.
// p: receives the point.
void InteriorPoint(const double Poly[4][2], double *p) {
  p[0] = (Poly[0][0] + Poly[1][0] + Poly[2][0]) / 3;
  p[1] = (Poly[0][1] + Poly[1][1] + Poly[2][1]) / 3;
}

// Returns whether two quads overlap.
// a: one quad's corners.
// b: the other's.
bool Overlaps(const double a[4][2], const double b[4][2]) {
  if (EdgesIntersect(a, b)) return true;
  double p[2];
  InteriorPoint(b, p);
  if (ContainsPoint(a, p)) return true;
  InteriorPoint(a, p);
  return ContainsPoint(b, p);
}

// Returns the preference so far or, if there is none, -1 if q0 is smaller, 1 if q1 is smaller and 0 if they are equal.
// Pref: the preference so far.
// q0: the first detection's value.
// q1: the second's.
int PreferSmaller(int Pref, double q0, double q1) {
  if (Pref) return Pref;
  if (q0 < q1) return -1;
  if (q1 < q0) return 1;
  return 0;
}

// Removes an entry by moving the last one into its place.
// pList: the list.
// i: index of the entry.
void RemoveShuffle(DetectionList *pList, size_t i) {
  if (i + 1 < pList->size()) (*pList)[i] = pList->back();
  pList->pop_back();
}

}  // namespace

void Reconcile(DetectionList *pDetections) {
  DetectionList &d = *pDetections;
  for (int i0 = 0; i0 < static_cast<int>(d.size()); i0++) {
    for (int i1 = i0 + 1; i1 < static_cast<int>(d.size()); i1++) {
      const Detection &Det0 = d[i0], &Det1 = d[i1];
      if (Det0.Id != Det1.Id || Det0.pFamily != Det1.pFamily) continue;
      if (!Overlaps(Det0.p, Det1.p)) continue;

      int Pref = 0;
      Pref = PreferSmaller(Pref, Det0.Hamming, Det1.Hamming);
      Pref = PreferSmaller(Pref, -Det0.DecisionMargin, -Det1.DecisionMargin);
      for (int i = 0; i < 4; i++) {
        Pref = PreferSmaller(Pref, Det0.p[i][0], Det1.p[i][0]);
        Pref = PreferSmaller(Pref, Det0.p[i][1], Det1.p[i][1]);
      }
      if (Pref < 0) {
        RemoveShuffle(&d, i1);
        i1--;
      } else {
        RemoveShuffle(&d, i0);
        i0--;
        break;
      }
    }
  }
}

void SortById(DetectionList *pDetections) {
  std::stable_sort(pDetections->begin(), pDetections->end(),
                   [](const Detection &l, const Detection &r) { return l.Id < r.Id; });
}

}  // namespace vkat::own
