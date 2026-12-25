// CPU-only unit tests of the pure helpers and the CPU stages; no Vulkan device is used.
// usage: unit_tests [decode|geometry|geom|edges|quadfit|quadfit32|options|steps|pool|decimate|threshold|polish|kernels|pose]
//        unit_tests plan [FOLDER]   (without an argument: all except plan)
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "Geometry.h"
#include "LobeKernels.h"
#include "TapKernels.h"
#include "TestHooks.h"
#include "test_check.h"
#include "vkapriltag/PolishFit.h"
#include "vkapriltag/Pose.h"
#include "vkapriltag/PoseSolver.h"
#include "vkapriltag/RefineEdges.h"
#include "vkapriltag/Family.h"
#include "vkapriltag/common/Options.h"
#include "vkapriltag/common/WorkerPool.h"
#include "vkapriltag/gpu/CpuDecimate.h"
#include "vkapriltag/gpu/CpuThreshold.h"
#include "vkapriltag/gpu/PipelinePlan.h"
#include "vkapriltag/gpu/QuadDecode.h"
#include "vkapriltag/gpu/StageTable.h"
#include "vkapriltag/vk/Context.h"

namespace av = vkat;
namespace tst = vkat::testing;

constexpr double kPi = 3.14159265358979323846;

namespace {

// ---------------------------------------------------------------- tag decoding helpers

struct Family {
  const av::Family *f = nullptr;

  // Looks up a built-in family and checks that it exists.
  // n: the family name.
  explicit Family(const char *n) : f(av::Family::ByName(n)) { CHECK(f != nullptr); }
};

// Returns the cells of a family's tag image (TotalWidth squared, 0 or 255), as libapriltag's apriltag_to_image draws
// them.
// pFam: the family.
// Idx: the index of the code.
std::vector<uint8_t> RenderTag(const av::Family *pFam, int Idx) {
  const int tw = pFam->TotalWidth;
  std::vector<uint8_t> Im(size_t(tw) * tw, 0);
  const int WhiteBorderWidth = pFam->WidthAtBorder + (pFam->ReversedBorder ? 0 : 2);
  const int WhiteBorderStart = (tw - WhiteBorderWidth) / 2;
  for (int i = 0; i < WhiteBorderWidth - 1; i += 1) {
    Im[size_t(WhiteBorderStart) * tw + WhiteBorderStart + i] = 255;
    Im[size_t(WhiteBorderStart + i) * tw + tw - 1 - WhiteBorderStart] = 255;
    Im[size_t(tw - 1 - WhiteBorderStart) * tw + WhiteBorderStart + i + 1] = 255;
    Im[size_t(WhiteBorderStart + 1 + i) * tw + WhiteBorderStart] = 255;
  }
  const int BorderStart = (tw - pFam->WidthAtBorder) / 2;
  const uint64_t Code = pFam->pCodes[Idx];
  for (uint32_t i = 0; i < pFam->NumBits; i++) {
    if (Code & (uint64_t{1} << (pFam->NumBits - i - 1))) Im[size_t(pFam->pBitY[i] + BorderStart) * tw + pFam->pBitX[i] + BorderStart] = 255;
  }
  return Im;
}

// Returns whether two different payload cells touch, at a side or a corner.
// f: the family.
// a: one bit index.
// b: the other bit index.
bool Adjacent(const av::Family *f, int a, int b) {
  return a != b && std::abs(int(f->pBitX[a]) - int(f->pBitX[b])) <= 1 &&
         std::abs(int(f->pBitY[a]) - int(f->pBitY[b])) <= 1;
}

// Returns the code bit of a payload cell.
// f: the family.
// k: the bit index, counted from the top bit of the code.
uint64_t Cell(const av::Family *f, int k) { return uint64_t{1} << (f->NumBits - 1 - k); }

// Returns a code word after a number of quarter turns.
// w: the code word.
// NumBits: number of bits in the word.
// Times: number of quarter turns.
uint64_t RotateTimes(uint64_t w, int NumBits, int Times) {
  for (int i = 0; i < Times; ++i) w = tst::Rotate90(w, NumBits);
  return w;
}

// Checks that a quarter turn moves each bit by NumBits / 4 places, with bit 0 fixed when NumBits % 4 == 1.
void TestRotate90() {
  const struct {
    int NumBits, Fixed, Shift;
  } Cases[] = {{36, 0, 9}, {16, 0, 4}, {25, 1, 6}, {21, 1, 5}};
  for (const auto &c : Cases) {
    const int Moving = c.NumBits - c.Fixed;
    for (int k = 0; k < c.NumBits; ++k) {
      const int to = k < c.Fixed ? k : c.Fixed + (k - c.Fixed + c.Shift) % Moving;
      CHECK(tst::Rotate90(uint64_t{1} << k, c.NumBits) == uint64_t{1} << to);
    }
    std::mt19937_64 Rng(7 + c.NumBits);
    for (int i = 0; i < 50; ++i) {
      const uint64_t w = Rng() & ((uint64_t{1} << c.NumBits) - 1);
      CHECK(RotateTimes(w, c.NumBits, 4) == w);
      CHECK(tst::Rotate90(w, c.NumBits) < (uint64_t{1} << c.NumBits));
    }
  }
  CHECK(tst::Rotate90(0x1234, 16) == 0x2341);
}

// Checks which sets of wrong cells count as connected.
void TestErrorsConnected() {
  Family Fam("tag36h11");
  const av::Family *f = Fam.f;
  CHECK(tst::ErrorsConnected(f, 0));
  CHECK(tst::ErrorsConnected(f, Cell(f, 10)));
  int AdjacentCell = -1, DistantCell = -1;
  for (int k = 1; k < int(f->NumBits); ++k) {
    if (AdjacentCell < 0 && Adjacent(f, 0, k)) AdjacentCell = k;
    if (DistantCell < 0 && std::abs(int(f->pBitX[0]) - int(f->pBitX[k])) >= 3) DistantCell = k;
  }
  CHECK(AdjacentCell > 0 && DistantCell > 0);
  CHECK(tst::ErrorsConnected(f, Cell(f, 0) | Cell(f, AdjacentCell)));
  CHECK(!tst::ErrorsConnected(f, Cell(f, 0) | Cell(f, DistantCell)));
  // A chain a - b - c is connected through b even though a and c are not adjacent.
  int ChainC = -1;
  for (int k = 0; k < int(f->NumBits) && ChainC < 0; ++k) {
    if (k != 0 && k != AdjacentCell && Adjacent(f, AdjacentCell, k) && !Adjacent(f, 0, k)) ChainC = k;
  }
  CHECK(ChainC > 0);
  CHECK(tst::ErrorsConnected(f, Cell(f, 0) | Cell(f, AdjacentCell) | Cell(f, ChainC)));
  CHECK(!tst::ErrorsConnected(f, Cell(f, 0) | Cell(f, ChainC) | Cell(f, DistantCell)));
}

// Checks that three touching wrong cells are matched and that other error patterns are not.
void TestMatchThreeTouchingBits() {
  for (const char *pName : {"tag36h11", "tag25h9"}) {
    Family Fam(pName);
    const av::Family *f = Fam.f;
    av::ThirdBitIndex Index;
    tst::BuildThirdBitIndex(f, &Index);
    // Three cells that touch in a chain, and three that are pairwise apart.
    int a = 12, b = -1, c = -1;
    for (int k = 0; k < int(f->NumBits); ++k) {
      if (b < 0 && Adjacent(f, a, k)) b = k;
    }
    for (int k = 0; k < int(f->NumBits); ++k) {
      if (k != a && k != b && Adjacent(f, b, k)) c = k;
    }
    CHECK(b >= 0 && c >= 0);
    const uint64_t Touching = Cell(f, a) | Cell(f, b) | Cell(f, c);
    uint64_t Apart = Cell(f, 0);
    int Picked[3] = {0, -1, -1}, n = 1;
    for (int k = 1; k < int(f->NumBits) && n < 3; ++k) {
      bool ok = true;
      for (int i = 0; i < n; ++i) {
        ok = ok && (std::abs(int(f->pBitX[k]) - int(f->pBitX[Picked[i]])) >= 3 ||
                    std::abs(int(f->pBitY[k]) - int(f->pBitY[Picked[i]])) >= 3);
      }
      if (ok) {
        Picked[n++] = k;
        Apart |= Cell(f, k);
      }
    }
    CHECK(n == 3);
    CHECK(!tst::ErrorsConnected(f, Apart));
    for (int Id : {0, 5, int(f->NumCodes) / 2, int(f->NumCodes) - 1}) {
      for (int Rot = 0; Rot < 4; ++Rot) {
        // The word, rotated `Rot` times, is the code with the three touching cells wrong.
        const uint64_t Word = RotateTimes(f->pCodes[Id] ^ Touching, int(f->NumBits), (4 - Rot) % 4);
        int GotId = -1, GotRot = -1;
        if (!tst::MatchThreeTouchingBits(Index, Word, &GotId, &GotRot)) std::printf("  %s id %d rot %d a %d b %d c %d\n", pName, Id, Rot, a, b, c);
        CHECK(tst::MatchThreeTouchingBits(Index, Word, &GotId, &GotRot));
        CHECK(GotId == Id);
        CHECK(GotRot == Rot);
        CHECK(!tst::MatchThreeTouchingBits(Index, RotateTimes(f->pCodes[Id] ^ Apart, int(f->NumBits), (4 - Rot) % 4), &GotId, &GotRot));
        // Two wrong cells decode normally, so the third-bit match declines them.
        CHECK(!tst::MatchThreeTouchingBits(Index, RotateTimes(f->pCodes[Id] ^ (Cell(f, a) | Cell(f, b)), int(f->NumBits), (4 - Rot) % 4), &GotId, &GotRot));
      }
      int GotId, GotRot;
      CHECK(!tst::MatchThreeTouchingBits(Index, f->pCodes[Id], &GotId, &GotRot));
    }
  }
}

// Checks the number of corrected bits of three families.
void TestMaxCorrectedBits() {
  const struct {
    const char *pName;
    int Bits;
  } Cases[] = {{"tag36h11", 2}, {"tag25h9", 2}, {"tag16h5", 0}};
  for (const auto &c : Cases) {
    Family Fam(c.pName);
    CHECK(tst::MaxCorrectedBits(Fam.f) == c.Bits);
  }
}

// Runs the tests of the tag decoding helpers.
void TestDecode() {
  TestRotate90();
  TestErrorsConnected();
  TestMatchThreeTouchingBits();
  TestMaxCorrectedBits();
}

// ---------------------------------------------------------------- line geometry

// Checks the corners at the intersections of four lines, also with parallel neighbours.
void TestIntersectLines() {
  // A line is [Ex Ey nx ny]: a point on it and a normal, with the direction (ny, -nx).
  const double Square[4][4] = {{10, 10, 0, 1}, {20, 10, -1, 0}, {20, 20, 0, -1}, {10, 20, 1, 0}};
  av::Quad q = {};
  av::testing::IntersectLines(Square, &q);
  const double Want[4][2] = {{10, 10}, {20, 10}, {20, 20}, {10, 20}};
  for (int i = 0; i < 4; ++i) {
    CHECK_NEAR(q.p[i][0], Want[i][0], 1e-5);
    CHECK_NEAR(q.p[i][1], Want[i][1], 1e-5);
  }

  // Lines through the sides of an irregular quad, each given by an arbitrary point on the side.
  const double Corner[4][2] = {{13.5, 7.25}, {61.0, 12.5}, {55.5, 49.75}, {9.25, 41.0}};
  double Lines[4][4];
  for (int i = 0; i < 4; ++i) {
    const double dx = Corner[(i + 1) & 3][0] - Corner[i][0], dy = Corner[(i + 1) & 3][1] - Corner[i][1];
    const double Len = std::hypot(dx, dy), t = 0.3 + 0.1 * i;
    Lines[i][0] = Corner[i][0] + t * dx;
    Lines[i][1] = Corner[i][1] + t * dy;
    Lines[i][2] = -dy / Len;
    Lines[i][3] = dx / Len;
  }
  av::Quad r = {};
  av::testing::IntersectLines(Lines, &r);
  for (int i = 0; i < 4; ++i) {
    CHECK_NEAR(r.p[i][0], Corner[i][0], 1e-4);
    CHECK_NEAR(r.p[i][1], Corner[i][1], 1e-4);
  }

  // Parallel neighbours keep the corner they had.
  double Par[4][4];
  std::memcpy(Par, Square, sizeof Par);
  Par[1][2] = 0;
  Par[1][3] = 1;
  av::Quad k = {};
  for (int i = 0; i < 4; ++i) k.p[i][0] = k.p[i][1] = -7.0f;
  av::testing::IntersectLines(Par, &k);
  CHECK(k.p[1][0] == -7.0f && k.p[1][1] == -7.0f);
}

// Checks the weighted line fit of a side.
void TestFitSide() {
  const double Angle = 0.4, dx = std::cos(Angle), dy = std::sin(Angle);
  double xs[20], ys[20], ws[20];
  double cx = 0, cy = 0, sw = 0;
  for (int i = 0; i < 20; ++i) {
    const double t = -9.5 + i, Off = 3.0;  // the line sits 3 units along its normal
    xs[i] = t * dx - Off * dy;
    ys[i] = t * dy + Off * dx;
    ws[i] = 1.0 + 0.25 * (i % 5);
    cx += ws[i] * xs[i];
    cy += ws[i] * ys[i];
    sw += ws[i];
  }
  double mx, my, Theta;
  av::testing::FitSide(xs, ys, ws, 20, 4.0, &mx, &my, &Theta);
  CHECK_NEAR(mx, cx / sw, 1e-9);
  CHECK_NEAR(my, cy / sw, 1e-9);
  // The normal is perpendicular to the line's direction, up to sign.
  CHECK_NEAR(std::fabs(std::cos(Theta) * dx + std::sin(Theta) * dy), 0.0, 1e-9);

  // A point with negligible weight leaves the fit where it was.
  double xo[21], yo[21], wo[21];
  std::copy(xs, xs + 20, xo);
  std::copy(ys, ys + 20, yo);
  std::copy(ws, ws + 20, wo);
  xo[20] = 40.0;
  yo[20] = -30.0;
  wo[20] = 1e-12;
  double mx2, my2, Theta2;
  av::testing::FitSide(xo, yo, wo, 21, 4.0, &mx2, &my2, &Theta2);
  CHECK_NEAR(mx2, mx, 1e-6);
  CHECK_NEAR(my2, my, 1e-6);
  CHECK_NEAR(std::fabs(std::cos(Theta2) * dx + std::sin(Theta2) * dy), 0.0, 1e-6);

  // A horizontal line has a vertical normal.
  double hx[5] = {-2, -1, 0, 1, 2}, hy[5] = {1, 1, 1, 1, 1}, hw[5] = {1, 1, 1, 1, 1};
  av::testing::FitSide(hx, hy, hw, 5, 4.0, &mx, &my, &Theta);
  CHECK_NEAR(my, 1.0, 1e-12);
  CHECK_NEAR(std::fabs(std::sin(Theta)), 1.0, 1e-9);
}

// Runs the line geometry tests.
void TestGeometry() {
  TestIntersectLines();
  TestFitSide();
}

// ---------------------------------------------------------------- shared geometry helpers (Geometry.h)

namespace geo = vkat::geom;

// Checks bilinear sampling, the image bounds of edge sampling and the median.
void TestBilinearAndMedian() {
  // A 4 x 3 image with two bytes of row padding.
  uint8_t Pixels6x3[6 * 3] = {0, 100, 8, 8, 0, 0, 200, 40, 8, 8, 0, 0, 16, 32, 64, 128, 0, 0};
  av::Image Im = {Pixels6x3, 4, 3, 6};
  CHECK_NEAR(geo::BilinearAt<double>(&Im, 0, 0, 0.25, 0.5), 92.5, 0.0);
  CHECK_NEAR(geo::BilinearAt<float>(&Im, 0, 0, 0.25f, 0.5f), 92.5, 0.0);
  CHECK_NEAR(geo::BilinearAt<double>(&Im, 2, 1, 1.0, 1.0), 128.0, 0.0);

  double v = -1;
  // Pixel centres are at i + 0.5 in pixel-edge coordinates.
  CHECK(geo::SampleEdge<double>(&Im, 0.5, 0.5, &v) && v == 0.0);
  CHECK(geo::SampleEdge<float>(&Im, 1.5, 0.5, &v) && v == 100.0);
  CHECK(geo::SampleEdge<double>(&Im, 0.75, 1.0, &v) && v == 92.5);
  CHECK(!geo::SampleEdge<double>(&Im, 0.25, 0.5, &v));  // left of the first pixel centre
  CHECK(!geo::SampleEdge<double>(&Im, 0.5, 2.75, &v));  // below the last row's centre
  CHECK(!geo::SampleEdge<float>(&Im, 3.5, 0.5, &v));    // right of the last pixel centre
  CHECK(geo::SampleEdge<float>(&Im, 3.25, 1.5, &v));

  double Five[5] = {5, 1, 9, 3, 7};
  CHECK(geo::MedianInPlace(Five, 5) == 5.0);
  float Four[4] = {4, 1, 3, 2};
  CHECK(geo::MedianInPlace(Four, 4) == 3.0f);
}

// Checks the two forms of line intersection.
void TestLineCorners() {
  // x = 10 (point (10, 5), normal (1, 0)) meets y = 20 (point (3, 20), normal (0, 1)) at (10, 20).
  const double Vertical[4] = {10, 5, 1, 0}, Horizontal[4] = {3, 20, 0, 1};
  double x = 0, y = 0, Det = 0;
  geo::LineCorner(Vertical, Horizontal, &x, &y, &Det);
  CHECK_NEAR(x, 10.0, 1e-12);
  CHECK_NEAR(y, 20.0, 1e-12);
  CHECK_NEAR(std::fabs(Det), 1.0, 1e-12);
  const double Parallel[4] = {7, 1, 1, 0};
  geo::LineCorner(Vertical, Parallel, &x, &y, &Det);
  CHECK(std::fabs(Det) < 1e-12);

  // Point-and-direction form.
  CHECK(geo::IntersectDirected(0, 0, 1, 0, 3, -2, 0, 1, &x, &y));
  CHECK_NEAR(x, 3.0, 1e-12);
  CHECK_NEAR(y, 0.0, 1e-12);
  CHECK(geo::IntersectDirected(1, 1, 1, 1, 4, 0, -1, 1, &x, &y));  // y = x and y = 4 - x
  CHECK_NEAR(x, 2.0, 1e-12);
  CHECK_NEAR(y, 2.0, 1e-12);
  CHECK(!geo::IntersectDirected(0, 0, 1, 0, 0, 5, 2, 0, &x, &y));
}

// Checks the projection of points by a homography.
void TestProjectHomography() {
  const double Affine[9] = {2, 0, 1, 0, 2, 3, 0, 0, 1};
  double u = 0, v = 0, w = 0;
  geo::ProjectHomography(Affine, 1.0, 1.0, &u, &v);
  CHECK(u == 3.0 && v == 5.0);
  const double Persp[9] = {1, 0, 0, 0, 1, 0, 0.5, 0, 1};  // w = 0.5 x + 1
  geo::ProjectHomography(Persp, 2.0, 3.0, &u, &v);
  CHECK(u == 1.0 && v == 1.5);
  // The eight-entry form takes the last entry separately and reports the denominator.
  geo::ProjectHomography(Persp, 1.0, 2.0, 3.0, &u, &v, &w);
  CHECK(u == 1.0 && v == 1.5 && w == 2.0);
  // The unit square's corners under a scale and shift.
  const double Shift[9] = {10, 0, 5, 0, 10, 7, 0, 0, 1};
  const double cu[4] = {0, 1, 1, 0}, cv[4] = {0, 0, 1, 1};
  const double Want[4][2] = {{5, 7}, {15, 7}, {15, 17}, {5, 17}};
  for (int k = 0; k < 4; ++k) {
    geo::ProjectHomography(Shift, cu[k], cv[k], &u, &v);
    CHECK(u == Want[k][0] && v == Want[k][1]);
  }
}

// Checks the 3 x 3 determinant and adjugate and the Gaussian elimination.
void TestSmallSolvers() {
  const double Diag[9] = {2, 0, 0, 0, 4, 0, 0, 0, 5};
  CHECK(geo::Det3(Diag) == 40.0);
  double Inv[9];
  geo::Adjugate3(Diag, 1.0 / 40.0, Inv);
  const double WantDiag[9] = {0.5, 0, 0, 0, 0.25, 0, 0, 0, 0.2};
  for (int i = 0; i < 9; ++i) CHECK_NEAR(Inv[i], WantDiag[i], 1e-15);

  // det = 1; the inverse is integral.
  const double m[9] = {1, 2, 3, 0, 1, 4, 5, 6, 0};
  CHECK(geo::Det3(m) == 1.0);
  geo::Adjugate3(m, 1.0, Inv);
  const double Want[9] = {-24, 18, 5, 20, -15, -4, -5, 4, 1};
  for (int i = 0; i < 9; ++i) CHECK(Inv[i] == Want[i]);

  // A system that needs a row swap: x = (2, 3, -1).
  double a[4][4] = {{2, 1, -1, 0}, {-3, -1, 2, 0}, {-2, 1, 2, 0}, {0, 0, 0, 1}};
  double b[4] = {8, -11, -3, 7}, x[4] = {};
  CHECK(geo::SolveGauss(3, a, b, x));
  CHECK_NEAR(x[0], 2.0, 1e-12);
  CHECK_NEAR(x[1], 3.0, 1e-12);
  CHECK_NEAR(x[2], -1.0, 1e-12);
  // A zero leading entry is pivoted away; a singular matrix is refused.
  double p[4][4] = {{0, 1, 0, 0}, {1, 0, 0, 0}, {0, 0, 2, 0}, {0, 0, 0, 1}};
  double pb[4] = {3, 4, 6, 0};
  CHECK(geo::SolveGauss(3, p, pb, x));
  CHECK(x[0] == 4.0 && x[1] == 3.0 && x[2] == 3.0);
  double Sing[4][4] = {{1, 2, 0, 0}, {2, 4, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}};
  double sb[4] = {1, 2, 3, 0};
  CHECK(!geo::SolveGauss(3, Sing, sb, x));
}

// Checks the monotone chain convex hull on integer and double points.
void TestHull() {
  // Sorted unique points of a 4 x 4 grid plus interior points: the hull is the four corners.
  using P = std::pair<int, int>;
  std::vector<P> Pts;
  for (int x = 0; x <= 4; ++x)
    for (int y = 0; y <= 4; ++y) Pts.push_back({x, y});
  auto Cross = [](const P &o, const P &a, const P &b) {
    return static_cast<int64_t>(a.first - o.first) * (b.second - o.second) -
           static_cast<int64_t>(a.second - o.second) * (b.first - o.first);
  };
  std::vector<P> Hull(2 * Pts.size());
  Hull.resize(geo::MonotoneChain(Pts.data(), Pts.size(), Hull.data(), Cross));
  const P Want[4] = {{0, 0}, {4, 0}, {4, 4}, {0, 4}};  // counter-clockwise with y up, from the lowest-x, lowest-y point
  CHECK(Hull.size() == 4);
  for (size_t i = 0; i < Hull.size() && i < 4; ++i) CHECK(Hull[i] == Want[i]);

  // Doubles, with a collinear point on an edge that is dropped.
  struct Pt {
    double x, y;
  };
  const Pt sq[6] = {{0, 0}, {0, 2}, {1, 1}, {2, 0}, {2, 2}, {1, 0}};
  std::vector<Pt> Sorted(sq, sq + 6);
  std::sort(Sorted.begin(), Sorted.end(), [](const Pt &a, const Pt &b) { return a.x < b.x || (a.x == b.x && a.y < b.y); });
  auto Dcross = [](const Pt &o, const Pt &a, const Pt &b) { return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x); };
  std::vector<Pt> dh(2 * Sorted.size());
  dh.resize(geo::MonotoneChain(Sorted.data(), Sorted.size(), dh.data(), Dcross));
  CHECK(dh.size() == 4);
  double Area2 = 0;  // twice the signed area: positive for counter-clockwise with y up
  for (size_t i = 0; i < dh.size(); ++i) {
    const Pt &a = dh[i], &b = dh[(i + 1) % dh.size()];
    Area2 += a.x * b.y - a.y * b.x;
  }
  CHECK_NEAR(Area2, 8.0, 1e-12);
}

// Checks the side lengths, centre and bounds of a quad.
void TestQuadShape() {
  const double Rect[4][2] = {{1, 2}, {7, 2}, {7, 10}, {1, 10}};  // 6 x 8
  CHECK_NEAR(geo::MeanSide(Rect), 7.0, 1e-15);
  CHECK_NEAR(geo::MinSide(Rect), 6.0, 1e-15);
  double cx, cy;
  geo::QuadCentre(Rect, &cx, &cy);
  CHECK(cx == 4.0 && cy == 6.0);
  const geo::Bounds b = geo::QuadBounds(Rect);
  CHECK(b.Xlo == 1.0 && b.Xhi == 7.0 && b.Ylo == 2.0 && b.Yhi == 10.0);

  // Float corners (upstream's quad) take the float path and a rotated corner order changes nothing.
  const float fq[4][2] = {{3, 4}, {3, 0}, {0, 0}, {0, 4}};
  CHECK_NEAR(geo::MeanSide(fq), 3.5, 1e-6);
  CHECK_NEAR(geo::MinSide(fq), 3.0, 1e-6);
  geo::QuadCentre(fq, &cx, &cy);
  CHECK(cx == 1.5 && cy == 2.0);
  const geo::Bounds fb = geo::QuadBounds(fq);
  CHECK(fb.Xlo == 0.0 && fb.Xhi == 3.0 && fb.Ylo == 0.0 && fb.Yhi == 4.0);
}

// Runs the tests of the shared geometry helpers.
void TestGeom() {
  TestBilinearAndMedian();
  TestLineCorners();
  TestProjectHomography();
  TestSmallSolvers();
  TestHull();
  TestQuadShape();
}

// ---------------------------------------------------------------- edge locators on rendered edges

// Returns an image of a filled quad on a plain ground, supersampled 8 x 8 and blurred by a Gaussian.
// w, h: image size in pixels.
// c: the quad's corners in pixel-edge coordinates (pixel i covers [i, i + 1)).
// Sigma: standard deviation of the blur in pixels; 0 for none.
// Black: grey level inside the quad.
// White: grey level outside it.
std::vector<uint8_t> RenderQuad(int w, int h, const double c[4][2], double Sigma, double Black = 0, double White = 255) {
  constexpr int kSs = 8;
  std::vector<float> Img(size_t(w) * h);
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      int Inside = 0;
      for (int sy = 0; sy < kSs; ++sy) {
        for (int sx = 0; sx < kSs; ++sx) {
          const double px = x + (sx + 0.5) / kSs, py = y + (sy + 0.5) / kSs;
          bool Pos = false, Neg = false;
          for (int k = 0; k < 4; ++k) {
            const double *a = c[k], *b = c[(k + 1) & 3];
            ((b[0] - a[0]) * (py - a[1]) - (b[1] - a[1]) * (px - a[0]) >= 0 ? Pos : Neg) = true;
          }
          Inside += !(Pos && Neg);
        }
      }
      Img[size_t(y) * w + x] = float(White + (Black - White) * Inside / (kSs * kSs));
    }
  }
  if (Sigma > 0) {
    const int r = int(std::ceil(3 * Sigma));
    std::vector<float> k(2 * r + 1);
    float Sum = 0;
    for (int i = -r; i <= r; ++i) Sum += k[i + r] = float(std::exp(-0.5 * i * i / (Sigma * Sigma)));
    for (float &v : k) v /= Sum;
    std::vector<float> Tmp(Img.size());
    for (int Pass = 0; Pass < 2; ++Pass) {
      for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
          float Acc = 0;
          for (int i = -r; i <= r; ++i) {
            const int xx = Pass == 0 ? std::clamp(x + i, 0, w - 1) : x, yy = Pass == 1 ? std::clamp(y + i, 0, h - 1) : y;
            Acc += k[i + r] * Img[size_t(yy) * w + xx];
          }
          Tmp[size_t(y) * w + x] = Acc;
        }
      }
      Img.swap(Tmp);
    }
  }
  std::vector<uint8_t> Out(Img.size());
  for (size_t i = 0; i < Img.size(); ++i) Out[i] = uint8_t(std::lround(std::clamp(Img[i], 0.0f, 255.0f)));
  return Out;
}

struct EdgeCase {
  double Side, AngleDeg, Sigma;
};

// Returns the worst corner error in pixels after refining a rendered quad from a start about a pixel off.
// Exact: use the gradient refinement in double instead of the profile refinement.
// c: side in pixels, angle in degrees and blur of the quad.
// pSignedDx: receives the mean x error of the corners; null skips it.
// pSignedDy: the same for y.
double RefineError(bool Exact, const EdgeCase &c, double *pSignedDx = nullptr, double *pSignedDy = nullptr) {
  constexpr int kW = 160, H = 160;
  const double cx = 79.6, cy = 80.3, a = c.AngleDeg * kPi / 180.0;
  double Truth[4][2];
  const double Base[4][2] = {{-1, -1}, {1, -1}, {1, 1}, {-1, 1}};
  for (int k = 0; k < 4; ++k) {
    const double x = Base[k][0] * c.Side / 2, y = Base[k][1] * c.Side / 2;
    Truth[k][0] = cx + x * std::cos(a) - y * std::sin(a);
    Truth[k][1] = cy + x * std::sin(a) + y * std::cos(a);
  }
  std::vector<uint8_t> Pix = RenderQuad(kW, H, Truth, c.Sigma);
  av::Image Im = {Pix.data(), kW, H, kW};

  Family Fam("tag36h11");
  const double Nudge[4][2] = {{0.8, -0.6}, {-0.7, 0.9}, {0.6, 0.7}, {-0.9, -0.5}};
  av::Quad q = {};
  for (int k = 0; k < 4; ++k) {
    q.p[k][0] = float(Truth[k][0] + Nudge[k][0]);
    q.p[k][1] = float(Truth[k][1] + Nudge[k][1]);
  }
  q.ReversedBorder = false;
  if (Exact) {
    tst::RefineEdgesExact(1, &Im, &q);
  } else {
    av::RefineEdges(1, int(Fam.f->WidthAtBorder), &Im, &q);
  }
  double Worst = 0, sx = 0, sy = 0;
  for (int k = 0; k < 4; ++k) {
    Worst = std::max(Worst, std::hypot(q.p[k][0] - Truth[k][0], q.p[k][1] - Truth[k][1]));
    sx += q.p[k][0] - Truth[k][0];
    sy += q.p[k][1] - Truth[k][1];
  }
  if (pSignedDx) *pSignedDx = sx / 4;
  if (pSignedDy) *pSignedDy = sy / 4;
  return Worst;
}

// Returns the worst corner error in pixels of the profile refinement on a rendered tag, blurred and then exposed.
// Border: width of the black border in cells.
// Gain: exposure factor; values above 255 clip.
double TagRefineError(double Border, double Gain) {
  constexpr int kW = 160, H = 160, kSs = 8, kCells = 8;
  constexpr double kSide = 80, kSigma = 0.7;
  const double cx = 79.6, cy = 80.3, a = 17 * kPi / 180.0;
  std::vector<double> Img(size_t(kW) * H);
  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < kW; ++x) {
      int White = 0;
      for (int s = 0; s < kSs * kSs; ++s) {
        const double dx = x + (s % kSs + 0.5) / kSs - cx, dy = y + (s / kSs + 0.5) / kSs - cy;
        const double u = ((dx * std::cos(a) + dy * std::sin(a)) / kSide + 0.5) * kCells;
        const double v = ((-dx * std::sin(a) + dy * std::cos(a)) / kSide + 0.5) * kCells;
        const double Depth = std::min({u, v, kCells - u, kCells - v});
        const int i = std::clamp(int(std::floor(u)), 1, kCells - 2), j = std::clamp(int(std::floor(v)), 1, kCells - 2);
        White += Depth < 0 || (Depth >= Border && (i * 5 + j * 3 + i * j) % 7 < 4);
      }
      Img[size_t(y) * kW + x] = double(White) / (kSs * kSs);
    }
  }
  const int r = 3;
  std::vector<uint8_t> Pix(Img.size(), 255);
  for (int y = r; y < H - r; ++y) {
    for (int x = r; x < kW - r; ++x) {
      double Sum = 0, Weight = 0;
      for (int j = -r; j <= r; ++j) {
        for (int i = -r; i <= r; ++i) {
          const double w = std::exp(-0.5 * (i * i + j * j) / (kSigma * kSigma));
          Sum += w * Img[size_t(y + j) * kW + x + i];
          Weight += w;
        }
      }
      Pix[size_t(y) * kW + x] = uint8_t(std::lround(std::min(255.0, 20 + 235 * Gain * Sum / Weight)));
    }
  }
  av::Image Im = {Pix.data(), kW, H, kW};
  const double Base[4][2] = {{-1, -1}, {1, -1}, {1, 1}, {-1, 1}};
  double Truth[4][2];
  av::Quad q = {};
  for (int k = 0; k < 4; ++k) {
    const double x = Base[k][0] * kSide / 2, y = Base[k][1] * kSide / 2;
    Truth[k][0] = cx + x * std::cos(a) - y * std::sin(a);
    Truth[k][1] = cy + x * std::sin(a) + y * std::cos(a);
    q.p[k][0] = float(Truth[k][0] + 0.4);
    q.p[k][1] = float(Truth[k][1] - 0.3);
  }
  av::RefineEdges(1, kCells, &Im, &q);
  double Worst = 0;
  for (int k = 0; k < 4; ++k) Worst = std::max(Worst, std::hypot(q.p[k][0] - Truth[k][0], q.p[k][1] - Truth[k][1]));
  return Worst;
}

// Checks that the clipped-exposure correction acts on clipping, and not on a border that is not one cell wide.
void TestClipBias() {
  const double Plain = TagRefineError(1.0, 1.0), Thin = TagRefineError(0.93, 1.0), Thick = TagRefineError(1.07, 1.0);
  const double Clipped = TagRefineError(1.0, 1.8);
  std::printf("  border 1.00: %.3f px, 0.93: %.3f px, 1.07: %.3f px, clipped: %.3f px\n", Plain, Thin, Thick, Clipped);
  CHECK(Plain < 0.08);
  CHECK(Thin < 0.08);
  CHECK(Thick < 0.08);
  CHECK(Clipped < 0.15);
}

// Checks that degenerate, outlying and huge quads are refined without reading outside the image.
void TestHostileQuads() {
  for (const auto &Size : {std::pair{64, 48}, std::pair{7, 5}, std::pair{1, 1}}) {
    const int w = Size.first, h = Size.second;
    std::vector<uint8_t> Pix(size_t(w) * h);
    uint32_t Seed = 12345;
    auto NextRandom = [&Seed] { return Seed = Seed * 1664525u + 1013904223u, Seed >> 8; };
    for (auto &v : Pix) v = uint8_t(NextRandom());
    av::Image Im = {Pix.data(), w, h, w};
    for (int i = 0; i < 20000; ++i) {
      const float Spread = i % 4 == 0 ? 1e10f : i % 4 == 1 ? 200.0f : 60.0f;
      av::Quad q = {};
      for (auto &Corner : q.p) {
        for (float &v : Corner) v = (float(NextRandom() % 2001) / 1000.0f - 0.5f) * Spread;
      }
      if (i % 5 == 0) q.p[1][0] = q.p[0][0], q.p[1][1] = q.p[0][1];
      if (i % 7 == 0) q.p[2][0] = q.p[1][0];
      q.ReversedBorder = i % 2 != 0;
      av::RefineEdges(1 + i % 2, 8, &Im, &q);
    }
  }
}

// Checks the corner errors of both refinements on rendered edges.
void TestEdges() {
  // Bounds on the worst corner error (px) for each method; the starting quad is about 1 px off.
  const struct {
    EdgeCase c;
    double ExactBound, ProfileBound;
  } Cases[] = {{{60, 0, 0}, 0.2, 0.1},     {{60, 0, 1.0}, 0.3, 0.5},  {{60, 0, 2.0}, 0.85, 0.15},
               {{60, 23, 0}, 0.1, 0.1},    {{60, 23, 1.0}, 0.3, 0.5}, {{60, 41, 1.5}, 0.6, 0.1},
               {{90, 12, 1.0}, 0.3, 0.5}};
  for (const auto &t : Cases) {
    double dx = 0, dy = 0;
    const double Exact = RefineError(true, t.c, &dx, &dy);
    CHECK(Exact <= t.ExactBound);
    CHECK(std::hypot(dx, dy) < 0.15);  // no systematic shift: the pixel-edge convention holds
    const double Prof = RefineError(false, t.c, &dx, &dy);
    CHECK(Prof <= t.ProfileBound);
    CHECK(std::hypot(dx, dy) < 0.15);
    std::printf("  side %.0f angle %2.0f sigma %.1f: exact %.3f px, profile %.3f px\n", t.c.Side, t.c.AngleDeg, t.c.Sigma, Exact, Prof);
  }
  TestClipBias();
  TestHostileQuads();
}

// ---------------------------------------------------------------- polish on synthetic tags

// Draws a tag, polishes a detection of it whose corners are off and returns the worst corner error in pixels.
// CellSize: pixels per cell.
// Degrees: rotation of the tag.
// Sigma: standard deviation of the Gaussian blur in pixels.
// mx, my: length of the motion blur in pixels along x and y.
// pBefore: receives the worst corner error before polishing.
double PolishError(double CellSize, double Degrees, double Sigma, double mx, double my, double *pBefore) {
  const av::Family *pFamily = av::Family::ByName("tag36h11");
  constexpr int kSize = 200, kFine = 4, kId = 17;
  const int Cells = pFamily->WidthAtBorder;
  std::vector<uint8_t> White(size_t(Cells) * Cells, 0);
  for (uint32_t b = 0; b < pFamily->NumBits; ++b) {
    if ((pFamily->pCodes[kId] >> (pFamily->NumBits - 1 - b)) & 1u) White[size_t(pFamily->pBitY[b]) * Cells + pFamily->pBitX[b]] = 1;
  }
  const double a = Degrees * 0.017453292519943295, ca = std::cos(a), sa = std::sin(a), Centre = kSize / 2 + 0.3;
  const int Moves = mx != 0 || my != 0 ? 15 : 1;
  std::vector<double> Img(size_t(kSize) * kSize);
  for (int y = 0; y < kSize; ++y) {
    for (int x = 0; x < kSize; ++x) {
      double Sum = 0;
      for (int k = 0; k < kFine * kFine * Moves; ++k) {
        const double Along = Moves == 1 ? 0.0 : (k / (kFine * kFine) + 0.5) / Moves - 0.5;
        const double dx = x + (k % kFine + 0.5) / kFine + Along * mx - Centre, dy = y + (k / kFine % kFine + 0.5) / kFine + Along * my - Centre;
        const double u = (dx * ca + dy * sa) / CellSize + Cells / 2.0, v = (dy * ca - dx * sa) / CellSize + Cells / 2.0;
        const bool Inside = u >= 0 && v >= 0 && u < Cells && v < Cells;
        Sum += !Inside || White[size_t(v) * Cells + size_t(u)] ? 200 : 40;
      }
      Img[size_t(y) * kSize + x] = Sum / (kFine * kFine * Moves);
    }
  }
  if (Sigma > 0) {
    const int r = int(std::ceil(4 * Sigma));
    for (int Pass = 0; Pass < 2; ++Pass) {
      std::vector<double> Out(Img.size());
      for (int y = 0; y < kSize; ++y) {
        for (int x = 0; x < kSize; ++x) {
          double Sum = 0, Total = 0;
          for (int k = -r; k <= r; ++k) {
            const int xx = std::clamp(Pass == 0 ? x + k : x, 0, kSize - 1), yy = std::clamp(Pass == 1 ? y + k : y, 0, kSize - 1);
            const double w = std::exp(-0.5 * k * k / (Sigma * Sigma));
            Sum += w * Img[size_t(yy) * kSize + xx];
            Total += w;
          }
          Out[size_t(y) * kSize + x] = Sum / Total;
        }
      }
      Img.swap(Out);
    }
  }
  std::vector<uint8_t> Grey(Img.size());
  for (size_t i = 0; i < Img.size(); ++i) Grey[i] = uint8_t(Img[i] + 0.5);
  // The tag's square [-1, 1] to pixels, for the truth and for a start that is moved, turned and too large.
  const auto Map = [&](double Half, double Turn, double cx, double cy, double h[9]) {
    const double c1 = std::cos(a + Turn) * Half, s1 = std::sin(a + Turn) * Half;
    const double m[9] = {c1, -s1, cx, s1, c1, cy, 0, 0, 1};
    std::copy(m, m + 9, h);
  };
  double Truth[9];
  Map(CellSize * Cells / 2, 0, Centre, Centre, Truth);
  av::Detection Det;
  Det.pFamily = pFamily;
  Det.Id = kId;
  Map(CellSize * Cells / 2 + 0.2, 0.003, Centre + 0.25, Centre - 0.2, Det.H);
  Det.c[0] = Det.H[2];
  Det.c[1] = Det.H[5];
  double Error[2] = {0, 0};
  bool Polished = false;
  for (int Pass = 0; Pass < 2; ++Pass) {
    if (Pass == 1) {
      const av::Image View{Grey.data(), kSize, kSize, kSize};
      Polished = av::PolishDetection(&View, &Det);
    }
    for (int k = 0; k < 4; ++k) {
      const double x = k == 1 || k == 2 ? 1 : -1, y = k < 2 ? 1 : -1;
      if (Pass == 0) {
        for (int i = 0; i < 2; ++i) Det.p[k][i] = Det.H[3 * i] * x + Det.H[3 * i + 1] * y + Det.H[3 * i + 2];
      }
      Error[Pass] = std::max(Error[Pass], std::hypot(Det.p[k][0] - (Truth[0] * x + Truth[1] * y + Truth[2]),
                                                     Det.p[k][1] - (Truth[3] * x + Truth[4] * y + Truth[5])));
    }
  }
  CHECK(Polished);
  *pBefore = Error[0];
  return Error[1];
}

// Checks that polishing brings the corners of synthetic tags within bounds.
void TestPolish() {
  const struct {
    double CellSize, Degrees, Sigma, mx, my, Bound;
  } Cases[] = {{12, 0, 0.5, 0, 0, 0.12},   {12, 17, 0.5, 0, 0, 0.02}, {6, 30, 0.8, 0, 0, 0.02}, {4, 11, 0.7, 0, 0, 0.04},
               {10, 8, 2.0, 0, 0, 0.02}, {10, 25, 0.7, 7, 3, 0.02}, {9, 0, 0.7, 0, 9, 0.1}};
  // Edges along the pixel rows say little about where between two pixels they lie, hence the wider bounds at angle 0.
  for (const auto &t : Cases) {
    double Before = 0;
    const double After = PolishError(t.CellSize, t.Degrees, t.Sigma, t.mx, t.my, &Before);
    std::printf("  cell %.0f angle %.0f blur %.1f motion (%.0f, %.0f): %.3f px to %.4f px\n", t.CellSize, t.Degrees, t.Sigma, t.mx, t.my, Before, After);
    CHECK(After < t.Bound);
  }
}

// ---------------------------------------------------------------- quad fit on synthetic rings

// Appends the boundary points of a quad, ordered by angle about its centre as the GPU sorts them. A point is the sum of
// the pixel indices of an inside pixel and its outside neighbour.
// pOut: the points to append to.
// Blob: the blob number of the points.
// c: the quad's corners in pixel-index coordinates, within 1 to 299.
// Weight: the weight of every point.
void AddRing(std::vector<av::RawLineFitPoint> *pOut, uint32_t Blob, const double c[4][2], int Weight = 100) {
  auto Inside = [&](int x, int y) {
    bool Pos = false, Neg = false;
    for (int k = 0; k < 4; ++k) {
      const double *a = c[k], *b = c[(k + 1) & 3];
      ((b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]) >= 0 ? Pos : Neg) = true;
    }
    return !(Pos && Neg);
  };
  double mx = 0, my = 0;
  for (int k = 0; k < 4; ++k) mx += c[k][0] / 4, my += c[k][1] / 4;
  struct P {
    double Theta;
    int x2, y2;
  };
  std::vector<P> Pts;
  for (int y = 1; y < 300; ++y) {
    for (int x = 1; x < 300; ++x) {
      if (!Inside(x, y)) continue;
      const int d[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
      for (const auto &n : d) {
        if (Inside(x + n[0], y + n[1])) continue;
        const int x2 = 2 * x + n[0], y2 = 2 * y + n[1];
        Pts.push_back({std::atan2(y2 * 0.5 - my, x2 * 0.5 - mx), x2, y2});
      }
    }
  }
  std::sort(Pts.begin(), Pts.end(), [](const P &a, const P &b) { return a.Theta < b.Theta; });
  for (const P &p : Pts) {
    av::RawLineFitPoint r;
    r.xy2 = uint32_t(p.x2) | (uint32_t(p.y2) << 14);
    r.WBlob = uint32_t(Weight) | (Blob << 10);
    pOut->push_back(r);
  }
}

// Returns the configuration of the quad fit tests: 320 x 320, no decimation and one thread.
// Method: the quad fit method.
av::DetectorConfig FitConfig(av::DetectorConfig::QuadFitMethod Method) {
  av::DetectorConfig Config;
  Config.Width = 320;
  Config.Height = 320;
  Config.Decimation = 1;
  Config.CpuThreads = 1;
  Config.FitMethod = Method;
  return Config;
}

// Returns the worst corner distance between a fitted quad and the true corners, at the best of the four cyclic orders.
// q: the fitted quad.
// Corner: the true corners.
double WorstCorner(const av::DetectedQuad &q, const double Corner[4][2]) {
  double Best = 1e30;
  for (int Rot = 0; Rot < 4; ++Rot) {
    double Worst = 0;
    for (int k = 0; k < 4; ++k) Worst = std::max(Worst, std::hypot(q.p[(k + Rot) & 3][0] - Corner[k][0], q.p[(k + Rot) & 3][1] - Corner[k][1]));
    Best = std::min(Best, Worst);
  }
  return Best;
}

// Computes the corners of a turned square.
// cx, cy: the centre.
// Side: the side length.
// AngleDeg: the rotation in degrees.
// Corner: receives the corners.
void SquareCorners(double cx, double cy, double Side, double AngleDeg, double Corner[4][2]) {
  const double a = AngleDeg * kPi / 180.0, Base[4][2] = {{-1, -1}, {1, -1}, {1, 1}, {-1, 1}};
  for (int k = 0; k < 4; ++k) {
    const double x = Base[k][0] * Side / 2, y = Base[k][1] * Side / 2;
    Corner[k][0] = cx + x * std::cos(a) - y * std::sin(a);
    Corner[k][1] = cy + x * std::sin(a) + y * std::cos(a);
  }
}

// Checks the dp and peaks quad fits on synthetic rings.
void TestQuadFit() {
  for (auto Method : {av::DetectorConfig::QuadFitMethod::kDp, av::DetectorConfig::QuadFitMethod::kPeaks}) {
    const char *pMname = Method == av::DetectorConfig::QuadFitMethod::kDp ? "dp" : "peaks";
    av::QuadDecode Decode(FitConfig(Method));
    // The error is that of rasterising the ring, so bounds of a few tenths of a pixel are used.
    const struct {
      double Side, AngleDeg, Bound;
    } Cases[] = {{40, 0, 0.1}, {40, 17, 0.2}, {64, 33, 0.2}, {90, 37, 0.3}, {120, 8, 0.2}};
    for (const auto &c : Cases) {
      double Corner[4][2];
      SquareCorners(150.5, 140.5, c.Side, c.AngleDeg, Corner);
      std::vector<av::RawLineFitPoint> FitPoints;
      AddRing(&FitPoints, 3, Corner);
      const std::vector<av::DetectedQuad> Quads = Decode.Decode(FitPoints);
      CHECK(Quads.size() == 1);
      if (Quads.size() != 1) continue;
      const double Err = WorstCorner(Quads[0], Corner);
      std::printf("  %s side %.0f angle %2.0f: worst corner error %.4f px\n", pMname, c.Side, c.AngleDeg, Err);
      CHECK(Err <= c.Bound);
      CHECK(!Quads[0].Coarse);
    }

    // Two blobs give two quads, in blob order.
    double First[4][2], Second[4][2];
    SquareCorners(80.5, 90.5, 50, 10, First);
    SquareCorners(200.5, 180.5, 60, 30, Second);
    std::vector<av::RawLineFitPoint> Two;
    AddRing(&Two, 1, First);
    AddRing(&Two, 7, Second);
    const std::vector<av::DetectedQuad> Pair = Decode.Decode(Two);
    CHECK(Pair.size() == 2);
    if (Pair.size() == 2) {
      CHECK(WorstCorner(Pair[0], First) <= 0.3);
      CHECK(WorstCorner(Pair[1], Second) <= 0.3);
    }

    // Points along one straight line have no four sides.
    std::vector<av::RawLineFitPoint> Line;
    for (int i = 0; i < 200; ++i) {
      av::RawLineFitPoint r;
      r.xy2 = uint32_t(100 + 2 * i) | (uint32_t(200 + i) << 14);
      r.WBlob = 100u | (5u << 10);
      Line.push_back(r);
    }
    CHECK(Decode.Decode(Line).empty());
    CHECK(Decode.Decode({}).empty());
  }
}

// ---------------------------------------------------------------- float32 quad fit kernels

namespace qf = vkat::quadf32;

struct RefSet {
  double W = 0, N = 0, mx = 0, my = 0, Sxx = 0, Sxy = 0, Syy = 0;
};

// Returns the central moments of the listed points, in double, with the mean as an offset from (x0, y0).
// x, y: the point coordinates.
// w: the point weights.
// Idx: the indices of the points to include.
// x0, y0: the origin of the mean.
RefSet RefMoments(const std::vector<int32_t> &x, const std::vector<int32_t> &y, const std::vector<int32_t> &w,
                  const std::vector<size_t> &Idx, int32_t x0, int32_t y0) {
  RefSet r;
  for (size_t i : Idx) {
    r.W += w[i];
    r.mx += double(w[i]) * (x[i] - x0);
    r.my += double(w[i]) * (y[i] - y0);
  }
  r.N = double(Idx.size());
  r.mx /= r.W;
  r.my /= r.W;
  for (size_t i : Idx) {
    const double dx = (x[i] - x0) - r.mx, dy = (y[i] - y0) - r.my;
    r.Sxx += w[i] * dx * dx;
    r.Sxy += w[i] * dx * dy;
    r.Syy += w[i] * dy * dy;
  }
  return r;
}

// Returns the error of a reference set's line fit, as the integer code defines it: the point count times a quarter of
// the smaller eigenvalue of the weighted covariance.
// r: the moments of the set.
double RefLineError(const RefSet &r) {
  const double a = r.Sxx / r.W, b = r.Sxy / r.W, c = r.Syy / r.W;
  return r.N * ((a + c) - std::hypot(a - c, 2 * b)) / 8.0;
}

// Returns whether a float set matches the reference to the accuracy the fit needs.
// c: the float set.
// r: the reference.
bool SameSet(const qf::Centred &c, const RefSet &r) {
  const double Scale = r.Sxx + r.Syy + 1.0;
  return c.W == float(r.W) && c.N == float(r.N) && std::fabs(c.mx - r.mx) < 2e-3 && std::fabs(c.my - r.my) < 2e-3 &&
         std::fabs(c.sxx - r.Sxx) < 2e-6 * Scale && std::fabs(c.sxy - r.Sxy) < 2e-6 * Scale &&
         std::fabs(c.syy - r.Syy) < 2e-6 * Scale;
}

// Fits one hull side in double, as the integer code defines it: the strip, the vote and the band. Returns false when
// fewer than 6 points are inside the band.
// x, y: the point coordinates in half-pixel units.
// w: the point weights.
// n: number of points.
// e: the hull edge.
// Band: largest distance from the voted line, in half-pixel units.
// bx, by: the origin of the moments.
// pOut: receives the moments; left unchanged on false.
// pInside: receives the number of points inside the band.
bool RefHullSide(const std::vector<int32_t> &x, const std::vector<int32_t> &y, const std::vector<int32_t> &w, size_t n,
                 const qf::HullEdge &e, double Band, int32_t bx, int32_t by, RefSet *pOut, size_t *pInside) {
  std::vector<std::array<float, 2>> Near;
  std::vector<size_t> NearIndex;
  for (size_t i = 0; i < n; ++i) {
    const double dx = x[i] - e.p0x, dy = y[i] - e.p0y;
    const double Along = dx * e.ux + dy * e.uy, Across = dx * e.uy - dy * e.ux;
    if (std::fabs(Across) > e.Window || Along < -Band || Along > e.Len + Band) continue;
    Near.push_back({static_cast<float>(dx), static_cast<float>(dy)});
    NearIndex.push_back(i);
  }
  const size_t Bins = static_cast<size_t>(e.Window) + 2;
  double BestSupport = -1, BestCos = 1, BestSin = 0, BestOffset = 0;
  std::vector<int> Hist;
  for (int Step = 0; Step < 21; ++Step) {
    const int Deg = (Step + 1) / 2 * ((Step & 1) ? 1 : -1);
    const double a = Deg * 0.017453292519943295, ca = std::cos(a), sa = std::sin(a);
    const double nx = e.uy * ca + e.ux * sa, ny = -(e.ux * ca - e.uy * sa);
    Hist.assign(Bins, 0);
    const float Fnx = static_cast<float>(nx * 0.5), Fny = static_cast<float>(ny * 0.5);
    const float Shift = static_cast<float>(e.Window * 0.5);
    for (const auto &q : Near) {
      const int b = static_cast<int>(q[0] * Fnx + q[1] * Fny + Shift);
      if (static_cast<unsigned>(b) < Bins) ++Hist[b];
    }
    for (size_t b = 0; b + 1 < Bins; ++b) {
      const double Support = Hist[b] + Hist[b + 1];
      if (Support > BestSupport) {
        BestSupport = Support, BestCos = ca, BestSin = sa;
        BestOffset = static_cast<double>(b) * 2.0 - e.Window + 2.0;
      }
    }
  }
  const double nx = e.uy * BestCos + e.ux * BestSin, ny = -(e.ux * BestCos - e.uy * BestSin);
  std::vector<size_t> Idx;
  for (const size_t i : NearIndex) {
    const double dx = x[i] - e.p0x, dy = y[i] - e.p0y;
    if (std::fabs(dx * nx + dy * ny - BestOffset) > Band) continue;
    Idx.push_back(i);
  }
  *pInside = Idx.size();
  if (Idx.size() < 6) return false;
  *pOut = RefMoments(x, y, w, Idx, bx, by);
  return true;
}

// Returns, in double and as the integer code defines it, whether more than a share of the points is far from every side
// of a quad.
// x, y: the point coordinates in half-pixel units.
// n: number of points.
// c: the quad's corners in the same units.
// Tolerance: the distance beyond which a point is far.
// Fraction: the share of far points allowed.
bool RefHasOutliers(const std::vector<int32_t> &x, const std::vector<int32_t> &y, size_t n, const double c[4][2],
                    double Tolerance, double Fraction) {
  double d[4][2], InvL2[4];
  for (int i = 0; i < 4; ++i) {
    d[i][0] = c[(i + 1) & 3][0] - c[i][0];
    d[i][1] = c[(i + 1) & 3][1] - c[i][1];
    const double l2 = d[i][0] * d[i][0] + d[i][1] * d[i][1];
    InvL2[i] = l2 > 0 ? 1.0 / l2 : 0.0;
  }
  const double Limit = Tolerance * Tolerance;
  const size_t Allowed = static_cast<size_t>(Fraction * static_cast<double>(n));
  size_t Out = 0;
  for (size_t k = 0; k < n; ++k) {
    bool NearSide = false;
    for (int i = 0; i < 4 && !NearSide; ++i) {
      const double ex = x[k] - c[i][0], ey = y[k] - c[i][1];
      const double t = std::min(1.0, std::max(0.0, (ex * d[i][0] + ey * d[i][1]) * InvL2[i]));
      const double rx = ex - t * d[i][0], ry = ey - t * d[i][1];
      NearSide = rx * rx + ry * ry <= Limit;
    }
    if (!NearSide && ++Out > Allowed) return true;
  }
  return false;
}

// Checks the float bounds, masked moments, hull side fit and outlier test against references.
void TestHullF32() {
  std::mt19937 Rng(11);
  // Bounding box and keys.
  for (const size_t n : {1u, 3u, 4u, 9u, 250u}) {
    std::vector<int32_t> x(n + 8), y(n + 8), w(n + 8);
    for (size_t i = 0; i < n; ++i) x[i] = int32_t(Rng() % 16384), y[i] = int32_t(Rng() % 16384);
    std::vector<uint32_t> Keys(n);
    int32_t b[4];
    qf::BoundsAndKeys({x.data(), y.data(), w.data()}, n, b, Keys.data());
    int32_t lx = 1 << 30, hx = 0, ly = 1 << 30, hy = 0;
    bool Same = true;
    for (size_t i = 0; i < n; ++i) {
      lx = std::min(lx, x[i]), hx = std::max(hx, x[i]), ly = std::min(ly, y[i]), hy = std::max(hy, y[i]);
      Same = Same && Keys[i] == (uint32_t(x[i]) << 14 | uint32_t(y[i]));
    }
    CHECK(Same && b[0] == lx && b[1] == hx && b[2] == ly && b[3] == hy);
  }

  // The masked moments: bit-equal to the scalar form, and equal to the sums over the points with weight.
  {
    const size_t n = 301;
    std::vector<int32_t> x(n + 8), y(n + 8), w(n + 8);
    for (size_t i = 0; i < n; ++i) {
      x[i] = 15000 + int32_t(Rng() % 300);
      y[i] = 14000 + int32_t(Rng() % 300);
      w[i] = (Rng() % 3 == 0) ? 0 : 1 + int32_t(Rng() % 1023);
    }
    const qf::Points p{x.data(), y.data(), w.data()};
    const qf::Centred a = qf::SegmentMomentsAbout(p, 0, n, 0, 0, 15100, 14100, 15000, 14000);
    const qf::Centred b = qf::SegmentMomentsAboutScalar(p, 0, n, 0, 0, 15100, 14100, 15000, 14000);
    CHECK(std::memcmp(&a, &b, sizeof a) == 0);
    std::vector<size_t> Idx;
    for (size_t i = 0; i < n; ++i) {
      if (w[i] > 0) Idx.push_back(i);
    }
    RefSet r = RefMoments(x, y, w, Idx, 15000, 14000);
    r.N = a.N;
    CHECK(SameSet(a, r));
  }

  // One hull side against the double version, on a rotated rectangle with a bump and clutter.
  for (const double Angle : {0.0, 7.0, -23.0, 41.0}) {
    const double ca = std::cos(Angle * kPi / 180), sa = std::sin(Angle * kPi / 180);
    std::vector<int32_t> x, y, w;
    auto AddPoint = [&](double u, double v) {
      x.push_back(int32_t(std::lround(600 + u * ca - v * sa)));
      y.push_back(int32_t(std::lround(600 + u * sa + v * ca)));
      w.push_back(1 + int32_t(Rng() % 1023));
    };
    for (int i = 0; i <= 300; i += 2) AddPoint(i, double(Rng() % 3));
    for (int i = 0; i <= 200; i += 2) AddPoint(300 + double(Rng() % 3), i);
    for (int i = 300; i >= 0; i -= 2) AddPoint(i, 200 + double(Rng() % 3) + ((i > 100 && i < 140) ? 12 : 0));
    for (int i = 200; i >= 0; i -= 2) AddPoint(double(Rng() % 3), i);
    for (int i = 0; i < 40; ++i) AddPoint(double(Rng() % 300), double(Rng() % 200));
    const size_t n = x.size();
    const int32_t bx = x[0], by = y[0];
    const qf::HullEdge e{x[0], y[0], ca, sa, 300.0, 75.0};
    std::vector<int32_t> px(x), py(y), pw(w);
    px.resize(n + 8), py.resize(n + 8), pw.resize(n + 8);
    qf::HullScratch HullWork;
    qf::Centred Got;
    const bool ok = qf::FitHullSide({px.data(), py.data(), pw.data()}, n, bx, by, e, 3.0, HullWork, &Got);
    RefSet Ref;
    size_t Inside = 0;
    const bool Rok = RefHullSide(x, y, w, n, e, 3.0, bx, by, &Ref, &Inside);
    CHECK(ok && Rok);
    qf::Centred Plain;
    CHECK(qf::FitHullSide({px.data(), py.data(), pw.data()}, n, bx, by, e, 3.0, HullWork, &Plain, false) == ok);
    CHECK(std::memcmp(&Got, &Plain, sizeof Got) == 0);
    if (ok && Rok) {
      Ref.N = double(Inside);
      CHECK(Got.N == float(Inside));
      CHECK(SameSet(Got, Ref));
      if (!SameSet(Got, Ref)) std::printf("  hull side angle %g: W %g vs %g, N %g vs %zu\n", Angle, double(Got.W), Ref.W, double(Got.N), Inside);
    }
  }

  // The outlier test against the double version: random quads, point sets with a known share far away.
  int Disagreements = 0, Decisions = 0;
  for (int Trial = 0; Trial < 60; ++Trial) {
    const double cx = 400 + double(Rng() % 400), cy = 400 + double(Rng() % 400), Side = 100 + double(Rng() % 200);
    double c[4][2];
    SquareCorners(cx, cy, Side, double(Rng() % 90), c);
    const size_t n = 200 + Rng() % 300;
    std::vector<int32_t> x(n + 8), y(n + 8), w(n + 8, 1);
    const double FarShare = (Rng() % 100) / 1000.0;
    for (size_t i = 0; i < n; ++i) {
      const int s = int(Rng() % 4);
      const double t = double(Rng() % 1000) / 1000.0;
      double px = c[s][0] + t * (c[(s + 1) & 3][0] - c[s][0]), py = c[s][1] + t * (c[(s + 1) & 3][1] - c[s][1]);
      if (double(Rng() % 1000) / 1000.0 < FarShare) px += 30, py -= 30;
      x[i] = int32_t(std::lround(px)), y[i] = int32_t(std::lround(py));
    }
    for (const double Fraction : {0.005, 0.02, 0.05}) {
      const bool a = qf::HasOutliers({x.data(), y.data(), w.data()}, n, c, 4.0, Fraction);
      const bool b = RefHasOutliers(x, y, n, c, 4.0, Fraction);
      CHECK(a == qf::HasOutliers({x.data(), y.data(), w.data()}, n, c, 4.0, Fraction, false));
      ++Decisions;
      Disagreements += a != b;
    }
  }
  CHECK(Disagreements <= 1);
  if (Disagreements > 0) std::printf("  outlier test: %d of %d decisions differ\n", Disagreements, Decisions);
}

// Returns the distance of a point from a line, or from the line's first point when its two points nearly coincide;
// the reference.
// ax, ay: one point of the line.
// bx, by: another point of the line.
// x, y: the point measured.
double RefLineDistance(double ax, double ay, double bx, double by, double x, double y) {
  const double dx = bx - ax, dy = by - ay;
  const double Len = std::sqrt(dx * dx + dy * dy);
  if (Len < 1e-9) return std::hypot(x - ax, y - ay);
  return std::fabs(dx * (y - ay) - dy * (x - ax)) / Len;
}

// Marks the vertices that Douglas-Peucker keeps between two vertices of a closed hull; the reference.
// Hull: the hull vertices.
// i, j: the end vertices, taken modulo the hull size.
// Eps: the largest distance that is simplified away.
// Keep: one flag per vertex; set for the vertices kept.
void RefSimplifyChain(const std::vector<std::pair<int32_t, int32_t>> &Hull, size_t i, size_t j, double Eps,
                      std::vector<char> &Keep) {
  const size_t m = Hull.size();
  if (j <= i + 1) return;
  double Best = -1;
  size_t BestK = i;
  for (size_t k = i + 1; k < j; ++k) {
    const double d = RefLineDistance(Hull[i % m].first, Hull[i % m].second, Hull[j % m].first, Hull[j % m].second,
                                     Hull[k % m].first, Hull[k % m].second);
    if (d > Best) {
      Best = d;
      BestK = k;
    }
  }
  if (Best <= Eps) return;
  Keep[BestK % m] = 1;
  RefSimplifyChain(Hull, i, BestK, Eps, Keep);
  RefSimplifyChain(Hull, BestK, j, Eps, Keep);
}

using IntPoint = std::pair<int32_t, int32_t>;

// Returns the convex hull from all the points, sorted and made unique; the reference.
// x, y: the point coordinates, 0 to 16383.
// n: number of points.
std::vector<IntPoint> RefHull(const std::vector<int32_t> &x, const std::vector<int32_t> &y, size_t n) {
  std::vector<uint32_t> Keys;
  for (size_t i = 0; i < n; ++i) Keys.push_back(uint32_t(x[i]) << 14 | uint32_t(y[i]));
  std::sort(Keys.begin(), Keys.end());
  Keys.erase(std::unique(Keys.begin(), Keys.end()), Keys.end());
  std::vector<IntPoint> Pts, Hull;
  for (const uint32_t Key : Keys) Pts.emplace_back(int32_t(Key >> 14), int32_t(Key & 0x3FFF));
  auto Cross = [](const IntPoint &o, const IntPoint &a, const IntPoint &b) {
    return int64_t(a.first - o.first) * (b.second - o.second) - int64_t(a.second - o.second) * (b.first - o.first);
  };
  Hull.assign(2 * Pts.size(), {0, 0});
  Hull.resize(av::geom::MonotoneChain(Pts.data(), Pts.size(), Hull.data(), Cross));
  return Hull;
}

// Returns the convex hull as the float quad fit builds it, from the column candidates.
// x, y: the point coordinates, 0 to 16383.
// n: number of points.
// pEnough: receives whether there are at least 8 candidates.
std::vector<IntPoint> ColumnHull(const std::vector<int32_t> &x, const std::vector<int32_t> &y, size_t n, bool *pEnough) {
  std::vector<int32_t> px(x), py(y), pw(n + 8, 1);
  px.resize(n + 8), py.resize(n + 8);
  const qf::Points p{px.data(), py.data(), pw.data()};
  int32_t b[4];
  qf::BoundsAndKeys(p, n, b, nullptr);
  qf::HullGeom g;
  std::vector<IntPoint> Pts, Hull;
  qf::ColumnCandidates(p, n, b[0], b[1], g, Pts);
  *pEnough = Pts.size() >= 8;
  auto Cross = [](const IntPoint &o, const IntPoint &a, const IntPoint &c) {
    return int64_t(a.first - o.first) * (c.second - o.second) - int64_t(a.second - o.second) * (c.first - o.first);
  };
  Hull.assign(2 * Pts.size(), {0, 0});
  Hull.resize(av::geom::MonotoneChain(Pts.data(), Pts.size(), Hull.data(), Cross));
  return Hull;
}

// Checks the hull, far vertex, simplification and edge choice against references.
void TestHullGeomF32() {
  std::mt19937 Rng(23);
  int Hulls = 0, KeptTotal = 0, ComparedEdges = 0;
  for (int Trial = 0; Trial < 600; ++Trial) {
    std::vector<int32_t> x, y;
    const int Kind = Trial % 8;
    const int32_t Base = (Trial % 3 == 0) ? 0 : (Trial % 3 == 1) ? 7000 : 16000;
    auto AddPoint = [&](double px, double py) {
      x.push_back(std::min<int32_t>(16383, std::max<int32_t>(0, int32_t(std::lround(px)))));
      y.push_back(std::min<int32_t>(16383, std::max<int32_t>(0, int32_t(std::lround(py)))));
    };
    const double w = 60 + double(Rng() % 300), h = (Kind == 3 ? 3 : 40) + double(Rng() % 200);
    const double Ang = (Kind == 1 || Kind == 5 || Kind == 6) ? double(Rng() % 90) * kPi / 180 : 0.0;
    const double ca = std::cos(Ang), sa = std::sin(Ang);
    auto Place = [&](double u, double v) {
      AddPoint(Base + 200 + u * ca - v * sa + double(Rng() % 3) * (Kind >= 4 ? 1 : 0), Base + 200 + u * sa + v * ca + double(Rng() % 3) * (Kind >= 4 ? 1 : 0));
    };
    if (Kind == 0 || Kind == 1 || Kind == 3 || Kind == 4 || Kind == 5) {
      // Rectangle outline, possibly rotated, with noise.
      for (double u = 0; u <= w; u += 2) Place(u, 0), Place(u, h);
      for (double v = 0; v <= h; v += 2) Place(0, v), Place(w, v);
    } else if (Kind == 2) {
      // Random cloud.
      for (int i = 0; i < 400; ++i) AddPoint(Base + 100 + double(Rng() % 400), Base + 100 + double(Rng() % 300));
    } else if (Kind == 6) {
      // Rectangle outline with every point twice and a covered corner.
      for (double u = 0; u <= w; u += 2) Place(u, 0), Place(u, 0), Place(u, h);
      for (double v = 0; v <= h; v += 2) Place(0, v), Place(w, v), Place(w, v);
    } else {
      // A disc outline: many columns with two points.
      for (int i = 0; i < 360; ++i) AddPoint(Base + 300 + w * std::cos(i * kPi / 180), Base + 300 + h * std::sin(i * kPi / 180));
    }
    const size_t n = x.size();
    bool Enough = false;
    const std::vector<IntPoint> Got = ColumnHull(x, y, n, &Enough);
    if (!Enough) continue;
    const std::vector<IntPoint> Want = RefHull(x, y, n);
    CHECK(Got == Want);
    if (Got != Want) std::printf("  hull differs: trial %d kind %d n %zu got %zu want %zu\n", Trial, Kind, n, Got.size(), Want.size());
    ++Hulls;
    if (Want.size() < 4) continue;

    // The far vertex and the simplification against the double routines.
    const size_t m = Want.size();
    std::vector<int32_t> hx(m + 1), hy(m + 1);
    for (size_t i = 0; i < m; ++i) hx[i] = Want[i].first, hy[i] = Want[i].second;
    hx[m] = hx[0], hy[m] = hy[0];
    size_t Far = 0;
    double FarD = -1;
    for (size_t i = 1; i < m; ++i) {
      const double d = std::hypot(double(Want[i].first - Want[0].first), double(Want[i].second - Want[0].second));
      if (d > FarD) FarD = d, Far = i;
    }
    CHECK(qf::FarVertex(hx.data(), hy.data(), m) == Far);
    for (const double Eps : {2.4, 0.5, 8.0}) {
      std::vector<char> Ref(m, 0), Cur(m, 0);
      Ref[0] = Ref[Far] = 1;
      Cur[0] = Cur[Far] = 1;
      RefSimplifyChain(Want, 0, Far, Eps, Ref);
      RefSimplifyChain(Want, Far, m, Eps, Ref);
      qf::SimplifyHull(hx.data(), hy.data(), 0, Far, Eps, Cur.data());
      qf::SimplifyHull(hx.data(), hy.data(), Far, m, Eps, Cur.data());
      CHECK(Ref == Cur);
      if (Ref != Cur) std::printf("  simplify differs: trial %d eps %g\n", Trial, Eps);
      if (Eps != 2.4) continue;

      // The edge choice against a plain nested loop over all sets of four edges.
      std::array<std::pair<double, double>, 16> v;
      size_t k = 0;
      for (size_t i = 0; i < m && k < 10; ++i) {
        if (Cur[i]) v[k++] = {double(hx[i]), double(hy[i])};
      }
      KeptTotal += int(k);
      if (k < 4) continue;
      std::array<double, 16> Len, ux, uy;
      for (size_t i = 0; i < k; ++i) {
        const auto &a = v[i], &c = v[(i + 1) % k];
        Len[i] = std::hypot(c.first - a.first, c.second - a.second);
        ux[i] = Len[i] > 0 ? (c.first - a.first) / Len[i] : 0;
        uy[i] = Len[i] > 0 ? (c.second - a.second) / Len[i] : 0;
      }
      auto CornerOk = [&](size_t a, size_t b) {
        if (std::fabs(ux[a] * ux[b] + uy[a] * uy[b]) > 0.8) return false;
        const auto &pa = v[a], &pb = v[b];
        double cx, cy;
        if (!av::geom::IntersectDirected(pa.first, pa.second, ux[a], uy[a], pb.first, pb.second, ux[b], uy[b], &cx, &cy)) return false;
        const auto &ea = v[(a + 1) % k];
        return std::hypot(cx - ea.first, cy - ea.second) <= 0.4 * Len[a] && std::hypot(cx - pb.first, cy - pb.second) <= 0.4 * Len[b];
      };
      double BestLen = 0;
      size_t Best[4] = {};
      for (size_t a = 0; a < k; ++a)
        for (size_t b = a + 1; b < k; ++b) {
          if (!CornerOk(a, b)) continue;
          for (size_t c = b + 1; c < k; ++c) {
            if (!CornerOk(b, c)) continue;
            for (size_t d = c + 1; d < k; ++d) {
              if (!CornerOk(c, d) || !CornerOk(d, a)) continue;
              const double Total = Len[a] + Len[b] + Len[c] + Len[d];
              if (Total > BestLen) BestLen = Total, Best[0] = a, Best[1] = b, Best[2] = c, Best[3] = d;
            }
          }
        }
      size_t GotBest[4] = {};
      const double GotLen = qf::ChooseEdges(v.data(), k, Len.data(), ux.data(), uy.data(), GotBest);
      CHECK(GotLen == BestLen && std::memcmp(Best, GotBest, sizeof Best) == 0);
      ComparedEdges += BestLen > 0;
    }
  }
  std::printf("  hull geometry: %d hulls, %d kept vertices, %d edge choices with a result\n", Hulls, KeptTotal, ComparedEdges);
  CHECK(Hulls > 300 && ComparedEdges > 50);
}

// Checks the float32 quad fit kernels against references and their scalar forms.
void TestQuadFitF32() {
  TestHullF32();
  TestHullGeomF32();
  std::mt19937 Rng(7);
  // Origins: near the corner of the image, and far out where the coordinates approach 16383.
  for (const int32_t Base : {0, 2000, 16000}) {
    for (const size_t n : {5u, 8u, 9u, 37u, 200u, 1500u}) {
      std::vector<int32_t> x(n + 8), y(n + 8), w(n + 8);
      for (size_t i = 0; i < n; ++i) {
        const double t = 2 * kPi * double(i) / double(n);
        x[i] = Base + 100 + int32_t(90 * std::cos(t)) + int32_t(Rng() % 3);
        y[i] = Base + 120 + int32_t(60 * std::sin(t)) + int32_t(Rng() % 3);
        w[i] = 1 + int32_t(Rng() % 1023);
      }
      const qf::Points p{x.data(), y.data(), w.data()};
      const int32_t x0 = x[0], y0 = y[0];
      const size_t Ranges[][2] = {{0, n - 1}, {n / 4, n / 2}, {n / 2, n / 4}, {n - 1, 1}, {n / 3, n / 3 + 1}};
      for (const auto &rg : Ranges) {
        if (rg[0] == rg[1]) continue;
        std::vector<size_t> Idx;
        if (rg[0] < rg[1]) {
          for (size_t i = rg[0]; i <= rg[1]; ++i) Idx.push_back(i);
        } else {
          for (size_t i = rg[0]; i < n; ++i) Idx.push_back(i);
          for (size_t i = 0; i <= rg[1]; ++i) Idx.push_back(i);
        }
        const qf::Centred c = qf::RangeMoments(p, n, rg[0], rg[1], x0, y0);
        CHECK(SameSet(c, RefMoments(x, y, w, Idx, x0, y0)));
        const qf::Centred sc = rg[0] < rg[1] ? qf::SegmentMomentsScalar(p, rg[0], rg[1] + 1, 0, 0, x0, y0)
                                             : qf::SegmentMomentsScalar(p, rg[0], n, 0, rg[1] + 1, x0, y0);
        CHECK(std::memcmp(&c, &sc, sizeof c) == 0);
      }

      // A merge of two halves equals the whole.
      if (n >= 8) {
        const size_t Cut = n / 2;
        std::vector<size_t> All(n);
        for (size_t i = 0; i < n; ++i) All[i] = i;
        const qf::Centred a = qf::SegmentMoments(p, 0, Cut, 0, 0, x0, y0);
        const qf::Centred b = qf::SegmentMoments(p, Cut, n, 0, 0, x0, y0);
        CHECK(SameSet(qf::Merge(a, b), RefMoments(x, y, w, All, x0, y0)));
        CHECK(SameSet(qf::SegmentMoments(p, 0, Cut / 2, Cut, n, x0, y0),
                      [&] {
                        std::vector<size_t> v;
                        for (size_t i = 0; i < Cut / 2; ++i) v.push_back(i);
                        for (size_t i = Cut; i < n; ++i) v.push_back(i);
                        return RefMoments(x, y, w, v, x0, y0);
                      }()));
        // Adding a single point to a set.
        const size_t Last = n - 1;
        std::vector<size_t> v;
        for (size_t i = 0; i < Last; ++i) v.push_back(i);
        v.push_back(Last);
        const qf::Centred One = qf::SinglePoint(float(x[Last] - x0), float(y[Last] - y0), float(w[Last]));
        CHECK(SameSet(qf::Merge(qf::SegmentMoments(p, 0, Last, 0, 0, x0, y0), One), RefMoments(x, y, w, v, x0, y0)));
      }

      // The windowed error against a direct evaluation of every window.
      const size_t k = std::min<size_t>(20, n / 12);
      if (k >= 1 && n > 2 * k + 1) {
        std::vector<float> Err(n);
        qf::WindowErrors(p, n, k, Err.data());
        double Worst = 0;
        for (size_t i = 0; i < n; ++i) {
          std::vector<size_t> Idx;
          for (size_t j = 0; j <= 2 * k; ++j) Idx.push_back((i + n - k + j) % n);
          const double Ref = RefLineError(RefMoments(x, y, w, Idx, x[Idx[0]], y[Idx[0]]));
          Worst = std::max(Worst, std::fabs(Err[i] - Ref) / (1.0 + Ref));
        }
        CHECK(Worst < 2e-3);
        if (Worst >= 2e-3) std::printf("  window error: base %d n %zu worst relative difference %g\n", Base, n, Worst);
      }
    }
  }

  // Unpacking equals the accessors.
  for (const size_t n : {1u, 3u, 4u, 7u, 100u}) {
    std::vector<av::RawLineFitPoint> Raw(n);
    for (auto &r : Raw) r.xy2 = uint32_t(Rng()) & 0x0FFFFFFFu, r.WBlob = uint32_t(Rng());
    std::vector<int32_t> ux(n), uy(n), uw(n);
    qf::Unpack(Raw.data(), n, ux.data(), uy.data(), uw.data());
    for (size_t i = 0; i < n; ++i) CHECK(ux[i] == Raw[i].X2() && uy[i] == Raw[i].Y2() && uw[i] == Raw[i].W());
  }

  // The batch line fit equals the single fit, and finds the line of a straight run of points.
  std::vector<float> W(37), N(37), Sxx(37), Sxy(37), Syy(37), e(37), m(37), nx(37), ny(37);
  for (size_t i = 0; i < 37; ++i) {
    W[i] = 100.0f + float(i);
    N[i] = 10.0f + float(i);
    Sxx[i] = 1e4f * float(1 + i % 5);
    Sxy[i] = 300.0f * float(int(i % 7) - 3);
    Syy[i] = 20.0f + float(i);
  }
  qf::FitLines(W.data(), N.data(), Sxx.data(), Sxy.data(), Syy.data(), 37, e.data(), m.data(), nx.data(), ny.data());
  for (size_t i = 0; i < 37; ++i) {
    qf::Centred c;
    c.W = W[i], c.N = N[i], c.sxx = Sxx[i], c.sxy = Sxy[i], c.syy = Syy[i];
    const qf::LineFit f = qf::FitLine(c);
    CHECK(f.Err == e[i] && f.Mse == m[i] && f.nx == nx[i] && f.ny == ny[i]);
    CHECK(std::fabs(std::hypot(f.nx, f.ny) - 1.0) < 1e-5);
  }
  {
    std::vector<int32_t> x, y, w;
    for (int i = 0; i < 60; ++i) x.push_back(16000 + 2 * i), y.push_back(16000 + i), w.push_back(500);
    const size_t Run = x.size();
    x.resize(Run + 8), y.resize(Run + 8), w.resize(Run + 8);
    const qf::Points p{x.data(), y.data(), w.data()};
    const qf::LineFit f = qf::FitLine(qf::RangeMoments(p, Run, 0, Run - 1, x[0], y[0]));
    CHECK(f.Mse < 1e-3f);
    CHECK(std::fabs(f.nx * 2 + f.ny) < 1e-3);
  }
}

// ---------------------------------------------------------------- options registry

// Sets or removes an environment variable of the process.
// pName: the variable.
// pValue: the value; null removes the variable.
void SetEnv(const char *pName, const char *pValue) {
#ifdef _WIN32
  _putenv_s(pName, pValue != nullptr ? pValue : "");
#else
  if (pValue != nullptr) setenv(pName, pValue, 1); else unsetenv(pName);
#endif
}

// Checks the option table, the precedence of overrides, the parsing and the report of unknown variables.
void TestOptions() {
  std::set<std::string> Names;
  int Environment = 0, Internal = 0;
  for (const av::OptionDescriptor &d : av::OptionTable()) {
    CHECK(Names.insert(d.pName).second);
    CHECK(d.pDoc != nullptr && d.pDoc[0] != '\0');
    CHECK(d.pDefaultText != nullptr && d.pDefaultText[0] != '\0');
    CHECK(d.pConfig != nullptr);
    if (d.Precedence == av::OptionPrecedence::kWins) CHECK(d.pConfig[0] != '\0');
    if (d.Category == av::OptionCategory::kEnvironment) {
      ++Environment;
      CHECK(std::strncmp(d.pName, "APRILTAG_VK_", 12) == 0);
    } else if (d.Category == av::OptionCategory::kInternal) {
      ++Internal;
      for (const char *p = d.pName; *p != '\0'; ++p) CHECK((*p >= 'a' && *p <= 'z') || (*p >= '0' && *p <= '9') || *p == '_');
    }
  }
  CHECK(Environment == 7);
  CHECK(Internal == 32);

  // An environment variable is read, an override wins over it and null removes the override.
  SetEnv("APRILTAG_VK_DEVICE", "1");
  CHECK(av::Options::Current().Int("APRILTAG_VK_DEVICE", -1) == 1);
  av::Options::Override("APRILTAG_VK_DEVICE", "2");
  CHECK(av::Options::Current().Int("APRILTAG_VK_DEVICE", -1) == 2);
  av::Options::Override("APRILTAG_VK_DEVICE", nullptr);
  CHECK(av::Options::Current().Int("APRILTAG_VK_DEVICE", -1) == 1);
  SetEnv("APRILTAG_VK_DEVICE", nullptr);

  // Internal settings are never read from the environment.
  SetEnv("bit_runs", "0");
  CHECK(!av::Options::Current().Has("bit_runs"));
  SetEnv("bit_runs", nullptr);

  // The accessors' parsing.
  av::Options::Override("merge_band", "12abc");
  av::Options::Override("wg2d", "32x8");
  av::Options::Override("max_invocations", "x");
  av::Options::Override("quadfit", "peaks");
  av::Options::Override("uf_verify", "0");
  av::Options::Override("adaptive_floor", "1.5");
  const av::Options Env = av::Options::Current();
  CHECK(Env.ULong("merge_band").value_or(0) == 12);
  CHECK(Env.WxH("wg2d").value() == std::make_pair(32u, 8u));
  CHECK(Env.Choice("quadfit", {"dp", "peaks"}) == 1);
  CHECK(!Env.Flag("uf_verify"));
  CHECK(Env.Has("uf_verify"));
  CHECK_NEAR(Env.Float("adaptive_floor", 2.0), 1.5, 1e-12);
  CHECK_NEAR(Env.Float("keepalive_ms", 0.05), 0.05, 1e-12);
  bool Threw = false;
  try {
    Env.StrictInt("max_invocations");
  } catch (const std::runtime_error &) {
    Threw = true;
  }
  CHECK(Threw);
  for (const char *n : {"merge_band", "wg2d", "max_invocations", "quadfit", "uf_verify", "adaptive_floor"}) {
    av::Options::Override(n, nullptr);
    CHECK(!av::Options::Current().Has(n));
  }

  // Unknown names throw.
  Threw = false;
  try {
    Env.Has("no_such_setting");
  } catch (const std::logic_error &) {
    Threw = true;
  }
  CHECK(Threw);
  Threw = false;
  try {
    av::Options::Override("no_such_setting", "1");
  } catch (const std::logic_error &) {
    Threw = true;
  }
  CHECK(Threw);

  // Variables with the library's prefix that it does not read are reported.
  const std::string Unknown = std::string("APRILTAG_VK_") + "NO_SUCH_SWITCH";
  SetEnv(Unknown.c_str(), "1");
  SetEnv("APRILTAG_VK_DEVICE", "0");
  const std::vector<std::string> Ignored = av::IgnoredEnvironmentVariables();
  CHECK(std::count(Ignored.begin(), Ignored.end(), Unknown) == 1);
  CHECK(std::count(Ignored.begin(), Ignored.end(), std::string("APRILTAG_VK_DEVICE")) == 0);
  SetEnv(Unknown.c_str(), nullptr);
  SetEnv("APRILTAG_VK_DEVICE", nullptr);
}

// ---------------------------------------------------------------- decode steps on one quad

struct DecoderSetup {
  av::TagDecoderConfig Config;

  // Sets up a decoder configuration for one family, with edge refinement.
  // f: the family.
  explicit DecoderSetup(const av::Family *f) {
    Config.pFamilies = {f};
    Config.RefineQuadEdges = true;
  }
};

// A tag drawn on a white canvas, kCell pixels per cell. The family image has a one-cell quiet ring
// that is white by default; `RingGrey` replaces it, and `Flips` inverts the listed payload cells.
class TagScene {
 public:
  static constexpr int kCell = 8, kSize = 160, kOrigin = 40;

  // Draws the tag on the canvas.
  // f: the family.
  // Id: the index of the code.
  // RingGrey: grey level of the one-cell ring around the tag image.
  // Flips: bit indices of the payload cells to invert.
  TagScene(const av::Family *f, int Id, int RingGrey = 255, const std::vector<int> &Flips = {})
      : m_F(f), m_Pix(size_t(kSize) * kSize, 255) {
    const int tw = f->TotalWidth, Start = (tw - int(f->WidthAtBorder)) / 2;
    std::vector<uint8_t> Cells = RenderTag(f, Id);
    for (int y = 0; y < tw; ++y) {
      for (int x = 0; x < tw; ++x) {
        if (x == 0 || y == 0 || x == tw - 1 || y == tw - 1) Cells[size_t(y) * tw + x] = uint8_t(RingGrey);
      }
    }
    for (int k : Flips) {
      uint8_t &c = Cells[size_t(f->pBitY[k] + Start) * tw + f->pBitX[k] + Start];
      c = c ? 0 : 255;
    }
    for (int y = 0; y < tw * kCell; ++y) {
      for (int x = 0; x < tw * kCell; ++x) m_Pix[size_t(kOrigin + y) * kSize + kOrigin + x] = Cells[size_t(y / kCell) * tw + x / kCell];
    }
    m_pImage.reset(new av::Image{m_Pix.data(), kSize, kSize, kSize});
  }

  // Returns the canvas as an image.
  const av::Image *GetImage() { return m_pImage.get(); }

  // Fills a rectangle of the canvas, the upper bounds excluded.
  // x0, y0: the first pixel.
  // x1, y1: one past the last pixel.
  // v: the grey level.
  void Fill(int x0, int y0, int x1, int y1, uint8_t v) {
    for (int y = y0; y < y1; ++y) std::fill_n(m_Pix.begin() + size_t(y) * kSize + x0, x1 - x0, v);
  }

  // Computes the corners of the square that spans a range of cells on both axes.
  // First: the first cell.
  // Last: one past the last cell.
  // Corners: receives the corners in pixels.
  static void Square(int First, int Last, double Corners[4][2]) {
    const double lo = kOrigin + First * kCell, hi = kOrigin + Last * kCell;
    const double c[4][2] = {{lo, lo}, {hi, lo}, {hi, hi}, {lo, hi}};
    std::memcpy(Corners, c, sizeof(c));
  }

  // Computes the corners of the black border square: all but the quiet ring.
  // Corners: receives the corners in pixels.
  void Border(double Corners[4][2]) const {
    const int Start = (m_F->TotalWidth - int(m_F->WidthAtBorder)) / 2;
    Square(Start, m_F->TotalWidth - Start, Corners);
  }

 private:
  const av::Family *m_F;
  std::vector<uint8_t> m_Pix;
  std::unique_ptr<av::Image> m_pImage;
};

// Returns the payload cells that touch a cell, in bit order.
// f: the family.
// a: the bit index of the cell.
std::vector<int> Neighbours(const av::Family *f, int a) {
  std::vector<int> Out;
  for (int b = 0; b < int(f->NumBits); ++b) {
    if (Adjacent(f, a, b)) Out.push_back(b);
  }
  return Out;
}

// Checks which quads are rejected before refinement.
void TestPreRefineChecks() {
  Family Fam("tag36h11");
  DecoderSetup Det(Fam.f);
  const av::DecodeSwitches on;

  TagScene Tag(Fam.f, 7);
  double Border[4][2];
  Tag.Border(Border);
  CHECK(!tst::PreRefineRejects(Det.Config, 1, Tag.GetImage(), Border, false, on));

  // A solid black square has the border of a tag but fewer white payload cells than any code.
  std::vector<uint8_t> Black(size_t(TagScene::kSize) * TagScene::kSize, 255);
  for (int y = 48; y < 112; ++y) std::fill_n(Black.begin() + y * TagScene::kSize + 48, 64, uint8_t{0});
  av::Image BlackImage = {Black.data(), TagScene::kSize, TagScene::kSize, TagScene::kSize};
  const double Square[4][2] = {{48, 48}, {112, 48}, {112, 112}, {48, 112}};
  CHECK(tst::PreRefineRejects(Det.Config, 1, &BlackImage, Square, false, on));

  // Quads over uniform noise: almost all fail the border or the payload check.
  std::mt19937 Rng(7);
  std::vector<uint8_t> Noise(size_t(TagScene::kSize) * TagScene::kSize);
  for (uint8_t &v : Noise) v = uint8_t(Rng() & 255);
  av::Image NoiseImage = {Noise.data(), TagScene::kSize, TagScene::kSize, TagScene::kSize};
  int Rejected = 0;
  for (int i = 0; i < 40; ++i) {
    const double x = 20 + (i % 8) * 8.0, y = 20 + (i / 8) * 8.0;
    const double CornerPoints[4][2] = {{x, y}, {x + 70, y}, {x + 70, y + 70}, {x, y + 70}};
    Rejected += tst::PreRefineRejects(Det.Config, 1, &NoiseImage, CornerPoints, false, on);
  }
  std::printf("  noise quads rejected before refining: %d of 40\n", Rejected);
  CHECK(Rejected >= 20);

  // A grey ring around the tag makes its outline one cell too big; the grey margin retry covers it.
  TagScene Grey(Fam.f, 7, 128);
  double Outline[4][2];
  TagScene::Square(0, Fam.f->TotalWidth, Outline);
  CHECK(!tst::PreRefineRejects(Det.Config, 1, Grey.GetImage(), Outline, false, on));
}

// Checks the recovery steps of decoding one quad.
void TestRecoverySteps() {
  Family Fam("tag36h11");
  DecoderSetup Det(Fam.f);
  const av::DecodeSwitches on;
  const int Id = 7;

  // A decodable tag runs to the end and finds itself.
  TagScene Tag(Fam.f, Id);
  double Border[4][2];
  Tag.Border(Border);
  tst::StepResult r = tst::RunCandidateSteps(Det.Config, 1, Tag.GetImage(), Border, false, on);
  CHECK(r.Outcome == 3 && r.Count == 1 && r.Id == Id && r.Hamming == 0);

  // Grey quiet ring: the quad is the ring's outline; only the inner retry decodes it.
  TagScene Grey(Fam.f, Id, 128);
  double Outline[4][2];
  TagScene::Square(0, Fam.f->TotalWidth, Outline);
  r = tst::RunCandidateSteps(Det.Config, 1, Grey.GetImage(), Outline, false, on);
  CHECK(r.Count == 1 && r.Id == Id);

  // Three touching payload cells wrong: only the third-bit match recovers the tag.
  std::vector<int> Flips;
  for (int a = 0; a < int(Fam.f->NumBits) && Flips.empty(); ++a) {
    const std::vector<int> n = Neighbours(Fam.f, a);
    if (n.size() >= 2) Flips = {a, n[0], n[1]};
  }
  TagScene Damaged(Fam.f, Id, 255, Flips);
  Damaged.Border(Border);
  r = tst::RunCandidateSteps(Det.Config, 1, Damaged.GetImage(), Border, false, on);
  std::printf("  three touching bits wrong: count %d id %d hamming %d\n", r.Count, r.Id, r.Hamming);
  CHECK(r.Count == 1 && r.Id == Id && r.Hamming == 3);

  // A dark line one cell above the tag puts the top side out; the side-one-out step moves it back.
  TagScene Lined(Fam.f, Id);
  Lined.Fill(48, 41, 112, 43, 0);
  const double Out[4][2] = {{48, 41}, {112, 41}, {112, 112}, {48, 112}};
  r = tst::RunCandidateSteps(Det.Config, 1, Lined.GetImage(), Out, false, on);
  CHECK(r.Count == 1 && r.Id == Id && r.Hamming == 0);
  CHECK_NEAR(r.Corners[2][1], 48.0, 0.5);

  // Three scattered wrong cells are not recovered.
  TagScene Scattered(Fam.f, Id, 255, {0, 17, 33});
  Scattered.Border(Border);
  r = tst::RunCandidateSteps(Det.Config, 1, Scattered.GetImage(), Border, false, on);
  CHECK(r.Count == 0);
}

// Checks that tag16h5 corrects no bits.
void TestFamilyLimits() {
  Family Fam("tag16h5");
  DecoderSetup Det(Fam.f);
  const av::DecodeSwitches on;
  TagScene OneWrong(Fam.f, 3, 255, {5});
  double Border[4][2];
  OneWrong.Border(Border);
  // One corrected bit is more than tag16h5's codes can bear.
  tst::StepResult r = tst::RunCandidateSteps(Det.Config, 1, OneWrong.GetImage(), Border, false, on);
  CHECK(r.Count == 0);
  TagScene Exact(Fam.f, 3);
  Exact.Border(Border);
  r = tst::RunCandidateSteps(Det.Config, 1, Exact.GetImage(), Border, false, on);
  CHECK(r.Count == 1 && r.Id == 3 && r.Hamming == 0);
}

// Checks that an image with row padding gives the steps and corners of the packed one.
void TestStridedImage() {
  Family Fam("tag36h11");
  DecoderSetup Det(Fam.f);
  const av::DecodeSwitches on;
  TagScene Tag(Fam.f, 7);
  double Border[4][2];
  Tag.Border(Border);
  const av::Image *pPacked = Tag.GetImage();
  const int Stride = pPacked->Width + 40;
  std::vector<uint8_t> Padded(size_t(Stride) * pPacked->Height, 77);
  for (int y = 0; y < pPacked->Height; ++y) {
    std::memcpy(Padded.data() + size_t(y) * Stride, pPacked->pData + size_t(y) * pPacked->Stride, size_t(pPacked->Width));
  }
  const av::Image Strided = {Padded.data(), pPacked->Width, pPacked->Height, Stride};
  const tst::StepResult a = tst::RunCandidateSteps(Det.Config, 1, pPacked, Border, false, on);
  const tst::StepResult b = tst::RunCandidateSteps(Det.Config, 1, &Strided, Border, false, on);
  CHECK(a.Count == 1 && a.Id == 7);
  CHECK(a.Count == b.Count && a.Id == b.Id && a.Hamming == b.Hamming);
  CHECK(std::memcmp(a.Corners, b.Corners, sizeof(a.Corners)) == 0);
}

// Runs the tests of the decode steps.
void TestSteps() {
  TestPreRefineChecks();
  TestRecoverySteps();
  TestFamilyLimits();
  TestStridedImage();
}

// Checks the worker pool: the sum of a batch, nested use, small batches and two callers.
void TestPool() {
  av::WorkerPool Pool(4);
  std::atomic<int> Sum{0};
  Pool.ParallelFor(100, [&](size_t i, unsigned) { Sum += static_cast<int>(i); });
  CHECK(Sum == 4950);

  bool Threw = false;
  try {
    Pool.ParallelFor(8, [&](size_t, unsigned) { Pool.ParallelFor(2, [](size_t, unsigned) {}); });
  } catch (const std::logic_error &) {
    Threw = true;
  }
  CHECK(Threw);
  Pool.ParallelFor(8, [&](size_t, unsigned) {});

  // Batches smaller than the pool: every item runs once, whichever workers wake.
  bool Complete = true;
  for (size_t r = 0; r < 20000; ++r) {
    const size_t Items = 2 + r % 3;
    std::atomic<size_t> Seen{0};
    Pool.ParallelFor(Items, [&](size_t i, unsigned) { Seen += i + 1; });
    Complete = Complete && Seen == Items * (Items + 1) / 2;
  }
  CHECK(Complete);

  // Two threads on one pool take turns and both finish.
  std::atomic<int> Total{0};
  const auto Work = [&] {
    for (int r = 0; r < 200; ++r) Pool.ParallelFor(16, [&](size_t, unsigned) { ++Total; });
  };
  std::thread a(Work), b(Work);
  a.join();
  b.join();
  CHECK(Total == 2 * 200 * 16);
}

// Returns the capabilities of a made-up discrete GPU.
av::vk::DeviceCaps DiscreteCaps() {
  av::vk::DeviceCaps c;
  c.Name = "discrete";
  c.Type = VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
  c.MaxWorkgroupInvocations = 1024;
  c.MaxSharedMemoryBytes = 32768;
  c.Has8bitStorage = c.HasInt64Atomics = c.HasConditionalRendering = c.HasDeviceCoherentMemory = true;
  c.HasIntegerDotProduct = c.HasSubgroupBallot = c.HasSubgroupArithmetic = c.HasSubgroupShuffle = true;
  c.HasHostCached = true;
  c.SubgroupSize = 64;
  c.Wg1d = 256;
  c.Wg2dX = c.Wg2dY = 16;
  c.ScanWg = 1024;
  return c;
}

// Returns the capabilities of a made-up integrated GPU.
av::vk::DeviceCaps IntegratedCaps() {
  av::vk::DeviceCaps c = DiscreteCaps();
  c.Name = "integrated";
  c.Type = VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
  c.HasConditionalRendering = c.HasDeviceCoherentMemory = false;
  c.UnifiedMemory = true;
  c.SubgroupSize = 16;
  c.Wg1d = 128;
  c.Wg2dX = c.Wg2dY = 8;
  return c;
}

// Returns the contents of a file; empty if it cannot be read.
// Path: the file.
std::string ReadWholeFile(const std::string &Path) {
  std::ifstream in(Path, std::ios::binary);
  std::stringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

// Checks the resolved plan of each device class and variation against the golden files; with GPU_TRACE_UPDATE set it
// rewrites them.
// pGoldenDir: the directory of discrete.txt and integrated.txt.
void TestPlan(const char *pGoldenDir) {
  struct Case {
    const char *pName;
    int Decimation;
    void (*Tweak)(av::vk::DeviceCaps &);
    std::vector<std::pair<const char *, const char *>> Settings;
    bool ReadbackDirect = true;
    bool OnCpu = false;
  };
  const std::vector<Case> Cases = {
      {"default_d2", 2, nullptr, {}},
      {"default_d1", 1, nullptr, {}},
      {"default_d4", 4, nullptr, {}},
      {"no_subgroup", 2, [](av::vk::DeviceCaps &c) { c.HasSubgroupBallot = c.HasSubgroupArithmetic = c.HasSubgroupShuffle = false; }, {}},
      {"no_int64_atomic", 2, [](av::vk::DeviceCaps &c) { c.HasInt64Atomics = false; }, {}},
      {"no_subgroup_no_int64", 2, [](av::vk::DeviceCaps &c) { c.HasSubgroupBallot = c.HasSubgroupArithmetic = c.HasSubgroupShuffle = c.HasInt64Atomics = false; }, {}},
      {"no_8bit", 2, [](av::vk::DeviceCaps &c) { c.Has8bitStorage = false; }, {}},
      {"no_conditional_rendering", 2, [](av::vk::DeviceCaps &c) { c.HasConditionalRendering = false; }, {}},
      {"box_decimate_off", 2, nullptr, {{"box_decimate", "0"}}},
      {"cpu_decimate_off", 2, nullptr, {{"cpu_decimate", "0"}}},
      {"cpu_threshold_on", 2, nullptr, {}, true, true},
      {"adaptive_floor_off", 2, nullptr, {{"adaptive_floor", "0"}}},
      {"fused_threshold_off", 2, nullptr, {{"fused_threshold", "0"}}},
      {"uf_init_scan_off", 2, nullptr, {{"uf_init_scan", "0"}}},
      {"uf_verify", 2, nullptr, {{"uf_verify", "1"}}},
      {"bit_runs_off", 2, nullptr, {{"bit_runs", "0"}}},
      {"sparse_off", 2, nullptr, {{"sparse", "0"}}},
      {"merge_x4_on", 2, nullptr, {{"merge_x4", "1"}}},
      {"merge_band_16", 2, nullptr, {{"merge_band", "16"}}},
      {"lean_tail_0", 2, nullptr, {{"lean_tail", "0"}}},
      {"lean_tail_3", 2, nullptr, {{"lean_tail", "3"}}},
      {"fuse_submits_off", 2, nullptr, {{"fuse_submits", "0"}}},
      {"no_host_cached_readback", 2, nullptr, {}, false},
      {"prerecord_off", 2, nullptr, {{"prerecord", "0"}}},
      {"sort_counting_off", 2, nullptr, {{"sort_counting", "0"}}},
      {"sort_counting_on", 2, nullptr, {{"sort_counting", "1"}}},
      {"sort_wg_128", 2, nullptr, {{"sort_wg", "128"}, {"sort_split", "512"}}},
      {"small_shared_memory", 2, [](av::vk::DeviceCaps &c) { c.MaxSharedMemoryBytes = 16384; }, {}},
  };
  for (size_t i = 0; i < av::kNumStages; ++i) {
    const av::StageDesc &d = av::StageInfo(static_cast<av::Stage>(i));
    CHECK(static_cast<size_t>(d.Id) == i);
    CHECK(!d.Bindings.empty());
  }
  const av::vk::DeviceCaps Classes[2] = {DiscreteCaps(), IntegratedCaps()};
  const char *const pNames[2] = {"discrete", "integrated"};
  for (int k = 0; k < 2; ++k) {
    std::string Text;
    for (const Case &cs : Cases) {
      av::vk::DeviceCaps Caps = Classes[k];
      if (cs.Tweak != nullptr) cs.Tweak(Caps);
      for (const auto &e : cs.Settings) av::Options::Override(e.first, e.second);
      const av::Options Env = av::Options::Current();
      av::DetectorConfig Config;
      Config.Width = 640;
      Config.Height = 480;
      Config.Decimation = static_cast<uint32_t>(cs.Decimation);
      Config.CpuThreshold = cs.OnCpu;
      av::PipelinePlan Plan = av::ResolvePlan(Caps, Config, Env);
      av::FinalisePlan(Plan, Caps, Env, false, av::BufferOutcome{true, cs.ReadbackDirect, cs.ReadbackDirect, true, true});
      for (const auto &e : cs.Settings) av::Options::Override(e.first, nullptr);
      Text += std::string("# ") + cs.pName + "\n" + Plan.Describe();
    }
    const std::string Path = std::string(pGoldenDir) + "/" + pNames[k] + ".txt";
    if (std::getenv("GPU_TRACE_UPDATE") != nullptr) {
      std::ofstream(Path, std::ios::binary) << Text;
      continue;
    }
    const std::string Want = ReadWholeFile(Path);
    if (Want != Text) {
      std::printf("plan of the %s class differs from %s\n", pNames[k], Path.c_str());
      std::istringstream a(Want), b(Text);
      std::string la, lb;
      for (int n = 1; std::getline(a, la) && std::getline(b, lb); ++n) {
        if (la != lb) {
          std::printf("  line %d: golden '%s' now '%s'\n", n, la.c_str(), lb.c_str());
          break;
        }
      }
    }
    CHECK(Want == Text);
  }
}

// Checks CpuDecimate against a pixel-by-pixel reference.
void TestDecimate() {
  std::mt19937 Rng(7);
  const uint32_t Sizes[][3] = {{96, 48, 2}, {64, 32, 4}, {60, 30, 3}, {200, 100, 2}, {200, 100, 4}, {100, 50, 5},
                               {46, 22, 2}, {52, 20, 4}, {8, 8, 8}, {640, 480, 2}, {640, 480, 4}, {1280, 720, 2}};
  for (const auto &s : Sizes) {
    const uint32_t w = s[0], h = s[1], d = s[2];
    for (int Pattern = 0; Pattern < 3; ++Pattern) {
      std::vector<uint8_t> Src(size_t(w) * h);
      for (auto &v : Src) v = Pattern == 0 ? uint8_t(Rng()) : Pattern == 1 ? 255 : 0;
      const uint32_t dw = w / d, dh = h / d;
      for (int Box = 0; Box < 2; ++Box) {
        std::vector<uint8_t> Want(size_t(dw) * dh);
        for (uint32_t y = 0; y < dh; ++y) {
          for (uint32_t x = 0; x < dw; ++x) {
            uint32_t Sum = 0;
            for (uint32_t j = 0; j < d; ++j) {
              for (uint32_t i = 0; i < d; ++i) Sum += Src[size_t(y * d + j) * w + x * d + i];
            }
            Want[size_t(y) * dw + x] = Box ? uint8_t((Sum + d * d / 2) / (d * d)) : Src[size_t(y * d) * w + x * d];
          }
        }
        std::vector<uint8_t> Got(Want.size(), 0xAA);
        av::CpuDecimate(Src.data(), w, h, d, Box != 0, false, Got.data());
        CHECK(Got == Want);
        std::vector<uint32_t> Wide(Want.size(), 0xAAAAAAAAu);
        av::CpuDecimate(Src.data(), w, h, d, Box != 0, true, Wide.data());
        bool Same = true;
        for (size_t i = 0; i < Want.size(); ++i) Same = Same && Wide[i] == Want[i];
        CHECK(Same);
      }
    }
  }
}

// Checks CpuThreshold against the shaders' steps written out pixel by pixel.
void TestThreshold() {
  std::mt19937 Rng(11);
  av::WorkerPool Pool(3);
  const uint32_t Sizes[][3] = {{640, 480, 2}, {642, 474, 2}, {1280, 720, 2}, {132, 70, 2}, {1300, 508, 4}, {40, 24, 2}, {518, 262, 2}};
  for (const auto &s : Sizes) {
    const uint32_t w = s[0], h = s[1], d = s[2], dw = w / d, dh = h / d, bw = (dw + 3) / 4, bh = (dh + 3) / 4;
    for (int Round = 0; Round < 12; ++Round) {
      std::vector<uint8_t> Src(size_t(w) * h);
      for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
          const int Noise = int(Rng() % 7), Edge = (x / 37 + y / 23) % 5 == 0 ? 90 : 0;
          Src[size_t(y) * w + x] = Round % 4 == 0 ? uint8_t(Rng()) : Round % 4 == 1 ? uint8_t(100 + Noise + Edge) : Round % 4 == 2 ? uint8_t(x > w / 2 ? 40 + Edge + Noise / 3 : 40) : 77;
        }
      }
      const uint32_t Scale = Round % 3 == 0 ? 0 : Round % 3 == 1 ? 20 : 35, Diff = Round % 2 ? 5 : 20;
      std::vector<uint8_t> Dec(size_t(dw) * dh), Masks(size_t(dw + 15) / 16 * 4 * dh);
      av::CpuDecimate(Src.data(), w, h, d, true, false, Dec.data());
      std::vector<int> lo(size_t(bw) * bh, 255), hi(size_t(bw) * bh, 0), Ranges;
      for (uint32_t y = 0; y < bh * 4; ++y) {
        for (uint32_t x = 0; x < bw * 4; ++x) {
          const int v = Dec[size_t(std::min(y, dh - 1)) * dw + std::min(x, dw - 1)];
          const size_t b = size_t(y / 4) * bw + x / 4;
          lo[b] = std::min(lo[b], v);
          hi[b] = std::max(hi[b], v);
        }
      }
      const uint32_t Step = std::max(1u, bw * bh / 2048u);
      for (size_t b = 0; b < lo.size(); b += Step) Ranges.push_back(hi[b] - lo[b]);
      std::sort(Ranges.begin(), Ranges.end());
      uint32_t Floor = Diff;
      if (Scale != 0) Floor = std::min(255u, std::max(Diff, (uint32_t(Ranges[(Ranges.size() + 1) / 2 - 1]) * Scale + 9) / 10));
      std::vector<uint32_t> Cells;
      for (uint32_t by = 0; by < bh; ++by) {
        for (uint32_t bx = 0; bx < bw; ++bx) {
          int mn = 255, mx = 0;
          for (int j = std::max(0, int(by) - 1); j <= std::min(int(bh) - 1, int(by) + 1); ++j) {
            for (int i = std::max(0, int(bx) - 1); i <= std::min(int(bw) - 1, int(bx) + 1); ++i) {
              mn = std::min(mn, lo[size_t(j) * bw + i]);
              mx = std::max(mx, hi[size_t(j) * bw + i]);
            }
          }
          if (uint32_t(mx - mn) < Floor) continue;
          const uint32_t CellSize = by * ((bw + 15) / 16) + bx / 16;
          if (Cells.empty() || Cells.back() != CellSize) Cells.push_back(CellSize);
          for (uint32_t y = by * 4; y < std::min(by * 4 + 4, dh); ++y) {
            for (uint32_t x = bx * 4; x < std::min(bx * 4 + 4, dw); ++x) {
              Masks[size_t(y) * ((dw + 15) / 16 * 4) + bx] |= uint8_t((Dec[size_t(y) * dw + x] > mn + (mx - mn) / 2 ? 1 : 16) << (x & 3));
            }
          }
        }
      }
      av::CpuThreshold Threshold({w, h, d, true, Diff, Scale});
      for (uint32_t Bands : {1u, 6u}) {
        std::vector<uint8_t> GotDec(Dec.size(), 0xAA), GotMasks(Masks.size(), 0xAA);
        std::vector<uint32_t> List(size_t(bw + 15) / 16 * bh, 0), Args(3, 9);
        Threshold.Run(Src.data(), {GotDec.data(), GotMasks.data(), List.data(), Args.data()}, Bands > 1 ? &Pool : nullptr, Bands);
        CHECK(GotDec == Dec);
        CHECK(GotMasks == Masks);
        CHECK(Args[0] == Cells.size() && Args[1] == (Cells.empty() ? 0u : 1u) && Args[2] == Args[1]);
        List.resize(std::min<size_t>(Args[0], List.size()));
        CHECK(List == Cells);
      }
    }
  }
}

// Checks the vector kernels of the refinement against their scalar forms.
void TestKernels() {
  std::mt19937 Rng(20261223);
  constexpr int kW = 64, kH = 48, kStride = 70;
  std::vector<uint8_t> Pixels(size_t(kStride) * kH);
  const av::Image Im{Pixels.data(), kW, kH, kStride};
  for (int Round = 0; Round < 400; ++Round) {
    // Noise, few levels (ties) and steps of black and white.
    for (size_t i = 0; i < Pixels.size(); ++i) {
      Pixels[i] = Round % 3 == 0 ? uint8_t(Rng()) : Round % 3 == 1 ? uint8_t(Rng() % 3) : uint8_t(Rng() % 5 ? 255 : 0);
    }
    const int n = 1 + int(Rng() % 60);
    const double Angle = double(Rng() % 6283) / 1000.0, Step = 0.01 * double(Rng() % 100);
    const double nx = std::cos(Angle), ny = std::sin(Angle), x0 = double(Rng() % 6400) / 100.0, y0 = double(Rng() % 4800) / 100.0;
    const double u0 = -0.5 * Step * n;
    std::vector<float> Line(n);
    double Value = 0;
    const auto at = [&](int m, double *pOut) {
      const double u = u0 + Step * m;
      return av::geom::SampleEdge<double>(&Im, x0 + u * nx, y0 + u * ny, pOut);
    };
    const double Clear = 0.01;  // ends this close to the image's edge may round either way
    const auto Within = [&](int m, double by) {
      const double u = u0 + Step * m, x = x0 + u * nx, y = y0 + u * ny;
      return x >= 0.5 + by && x < kW - 0.5 - by && y >= 0.5 + by && y < kH - 0.5 - by;
    };
    const bool ok = av::geom::SampleLine(&Im, float(x0), float(y0), float(u0), float(Step), float(nx), float(ny), n, Line.data());
    CHECK(!ok || (Within(0, -Clear) && Within(n - 1, -Clear)));
    CHECK(ok || !(Within(0, Clear) && Within(n - 1, Clear)));
    if (ok) {
      for (int m = 0; m < n; ++m) {
        if (at(m, &Value)) CHECK(std::fabs(Value - double(Line[m])) < 0.05);
      }
    }
#if defined(VKAPRILTAG_LOBE_SIMD)
    for (int Count = 2; Count <= av::lobe::kMaxSimdDifferences; ++Count) {
      const bool Smooth = Rng() % 2 != 0;
      const int Sign = Rng() % 2 ? 1 : -1, Minimum = Smooth ? 12 : 3;
      const int x = 1 + int(Rng() % (kW - 17)), y = 1 + int(Rng() % (kH - 26));
      const auto Same = [&](bool a, const av::lobe::Lobe &p, bool b, const av::lobe::Lobe &q) {
        return a == b && (!a || (p.Best == q.Best && p.First == q.First && p.Last == q.Last && p.Sum == q.Sum && p.Moment == q.Moment));
      };
      const uint8_t *p = Pixels.data() + y * kStride + x;
      av::lobe::V16 a, b;
      av::lobe::RowValues(p, kStride, Smooth, &a, &b);
      av::lobe::Lobe Want, Got;
      const auto Row = [&](int j) { return Smooth ? 2 * p[j] + p[j - kStride] + p[j + kStride] : int(p[j]); };
      const bool RowWant = av::lobe::FindScalar(Row, Count, Sign, Minimum, &Want);
      CHECK(Same(RowWant, Want, av::lobe::Find(a, b, Count, Sign, Minimum, &Got), Got));
      int16_t Columns[8][40] = {};
      const int Rows = Count + 1 + int(Rng() % 8);
      av::lobe::ColumnValues(p, kStride, Rows, Smooth, Columns);
      for (int k = 0; k < 8; ++k) {
        const int Skip = Rows - Count - 1;
        const uint8_t *q = p + Skip * kStride + k;
        const auto Column = [&](int j) { const uint8_t *c = q + j * kStride; return Smooth ? 2 * c[0] + c[-1] + c[1] : int(c[0]); };
        const bool ColumnWant = av::lobe::FindScalar(Column, Count, Sign, Minimum, &Want);
        const bool ColumnGot = av::lobe::Find(av::lobe::Load(Columns[k] + Skip), av::lobe::Load(Columns[k] + Skip + 8), Count, Sign, Minimum, &Got);
        CHECK(Same(ColumnWant, Want, ColumnGot, Got));
      }
    }
#endif
  }
}

// ---------------------------------------------------------------- pose

// A tag placed in front of a camera, and its corners in the image.
struct PoseCase {
  double R[3][3];
  double t[3];
  double Corners[4][2];
};

// Applies OpenCV's lens model, written out as in its documentation.
// d: the coefficients.
// x: the point at focal length 1; receives the distorted point.
// y: the point at focal length 1; receives the distorted point.
void ApplyLens(const av::LensDistortion &d, double *x, double *y) {
  const double r2 = *x * *x + *y * *y, r4 = r2 * r2, r6 = r4 * r2;
  const double s = (1 + d.k1 * r2 + d.k2 * r4 + d.k3 * r6) / (1 + d.k4 * r2 + d.k5 * r4 + d.k6 * r6);
  const double xd = *x * s + 2 * d.p1 * *x * *y + d.p2 * (r2 + 2 * *x * *x);
  const double yd = *y * s + d.p1 * (r2 + 2 * *y * *y) + 2 * d.p2 * *x * *y;
  *x = xd, *y = yd;
}

// Projects a tag into the image.
// Camera: the camera, with its lens.
// Size: the tag's size.
// Tilt: rotation about the tag's x axis in degrees; 0 faces the camera.
// Spin: rotation about the viewing axis in degrees, applied after the tilt.
// x: position of the tag's centre.
// y: position of the tag's centre.
// z: position of the tag's centre.
PoseCase PlaceTag(const av::CameraIntrinsics &Camera, double Size, double Tilt, double Spin, double x, double y, double z) {
  const double ct = std::cos(Tilt * kPi / 180), st = std::sin(Tilt * kPi / 180);
  const double cs = std::cos(Spin * kPi / 180), ss = std::sin(Spin * kPi / 180);
  PoseCase c = {{{cs, -ss * ct, ss * st}, {ss, cs * ct, -cs * st}, {0, st, ct}}, {x, y, z}, {}};
  const double Points[4][2] = {{-1, 1}, {1, 1}, {1, -1}, {-1, -1}};
  for (int i = 0; i < 4; ++i) {
    double q[3];
    for (int k = 0; k < 3; ++k) q[k] = (c.R[k][0] * Points[i][0] + c.R[k][1] * Points[i][1]) * Size / 2 + c.t[k];
    double u = q[0] / q[2], v = q[1] / q[2];
    ApplyLens(Camera.Distortion, &u, &v);
    c.Corners[i][0] = Camera.fx * u + Camera.cx;
    c.Corners[i][1] = Camera.fy * v + Camera.cy;
  }
  return c;
}

// Returns the angle between a pose and the true one in degrees.
// Pose: the estimated pose.
// Truth: the true pose.
double AngleError(const av::TagPose &Pose, const PoseCase &Truth) {
  double Sum = 0;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) Sum += (Pose.R[i][j] - Truth.R[i][j]) * (Pose.R[i][j] - Truth.R[i][j]);
  return 2 * std::asin(std::min(1.0, std::sqrt(Sum / 8))) * 180 / kPi;
}

// Returns the distance between a pose's position and the true one.
// Pose: the estimated pose.
// Truth: the true pose.
double PositionError(const av::TagPose &Pose, const PoseCase &Truth) {
  return std::hypot(Pose.t[0] - Truth.t[0], Pose.t[1] - Truth.t[1], Pose.t[2] - Truth.t[2]);
}

// Checks the rules that hold for every estimate.
// e: the estimate.
void CheckEstimate(const av::TagPoseEstimate &e) {
  CHECK(std::isfinite(e.PoseAmbiguity) && e.PoseAmbiguity >= 0.0 && e.PoseAmbiguity <= 1.0);
  CHECK(!e.AltPose.Valid || (e.BestPose.Valid && e.BestPose.Error <= e.AltPose.Error));
  CHECK(e.AltPose.Valid || e.PoseAmbiguity == 0.0);
}

// Checks the ranking of two solutions, above all when both fit equally well.
void TestPoseRanking() {
  av::TagPosePair Pair;
  CHECK(!av::RankPoses(Pair).BestPose.Valid && av::RankPoses(Pair).PoseAmbiguity == 0.0);
  for (int i = 0; i < 3; ++i) Pair.Solution1.R[i][i] = Pair.Solution2.R[i][i] = 1.0;
  Pair.Solution2.R[0][0] = Pair.Solution2.R[2][2] = -1.0;
  Pair.Solution1.t[2] = 1.0;
  Pair.Solution2.t[2] = 2.0;
  Pair.Solution1.Valid = true;
  Pair.Solution1.Error = 1e-5;
  CHECK(av::RankPoses(Pair).BestPose.t[2] == 1.0 && av::RankPoses(Pair).PoseAmbiguity == 0.0);
  Pair.Solution2.Valid = true;
  // Equal errors, including both zero and the smallest number there is: ambiguity 1, both poses, solution 1 first.
  for (const double e : {1e-5, 0.0, std::numeric_limits<double>::denorm_min(), 1e300}) {
    Pair.Solution1.Error = Pair.Solution2.Error = e;
    const av::TagPoseEstimate Out = av::RankPoses(Pair);
    CheckEstimate(Out);
    CHECK(Out.PoseAmbiguity == 1.0 && Out.BestPose.Valid && Out.AltPose.Valid);
    CHECK(Out.BestPose.t[2] == 1.0 && Out.AltPose.t[2] == 2.0);
  }
  Pair.Solution1.Error = 4.0;
  Pair.Solution2.Error = 1.0;
  CHECK(av::RankPoses(Pair).PoseAmbiguity == 0.25 && av::RankPoses(Pair).BestPose.t[2] == 2.0);
  Pair.Solution2.Error = 0.0;
  CHECK(av::RankPoses(Pair).PoseAmbiguity == 0.0 && av::RankPoses(Pair).AltPose.Valid);
  // The same pose found twice is one pose.
  Pair.Solution2 = Pair.Solution1;
  CHECK(!av::RankPoses(Pair).AltPose.Valid && av::RankPoses(Pair).PoseAmbiguity == 0.0);
}

// Checks the public pose estimator: known poses with and without lens distortion, the ambiguity, bad input, use from
// several threads, and agreement with the solver behind it.
void TestPose() {
  TestPoseRanking();

  av::CameraIntrinsics Plain{900.0, 905.0, 640.5, 400.5, {}};
  av::CameraIntrinsics Lenses[4] = {Plain, Plain, Plain, Plain};
  Lenses[1].Distortion = {-0.28, 0.07, 0.0004, -0.0003};                                  // 4 coefficients
  Lenses[2].Distortion = {-0.35, 0.15, -0.0008, 0.0006, -0.03};                           // 5
  Lenses[3].Distortion = {12.1, 5.3, 0.0002, -0.0001, 0.21, 12.4, 8.7, 1.4};              // 8, as wide-angle calibrations give
  for (const av::CameraIntrinsics &Camera : Lenses) {
    const av::PoseEstimator Estimator(Camera, 0.165), Ignoring(Plain, 0.165);
    double WorstIgnoring = 0;
    for (const double z : {0.4, 1.0, 2.5}) {
      for (const double Tilt : {-50.0, 20.0, 45.0}) {
        for (const double Spin : {0.0, 33.0, 170.0}) {
          for (const double Side : {-0.4, 0.0, 0.45}) {
            const PoseCase c = PlaceTag(Camera, 0.165, Tilt, Spin, Side * z, -0.5 * Side * z, z);
            const av::TagPoseEstimate e = Estimator.Estimate(c.Corners);
            CheckEstimate(e);
            CHECK(e.BestPose.Valid && AngleError(e.BestPose, c) < 1e-3 && PositionError(e.BestPose, c) < 1e-5 * z);
            CHECK(e.PoseAmbiguity < 1e-3);
            const av::TagPose Wrong = Ignoring.Estimate(c.Corners).BestPose;
            WorstIgnoring = std::max(WorstIgnoring, PositionError(Wrong, c) / z);
          }
        }
      }
    }
    if (&Camera != &Lenses[0] && &Camera != &Lenses[3]) CHECK(WorstIgnoring > 0.02);
  }

  // Without distortion, a detection is solved from its own homography, exactly as by the solver.
  const av::PoseEstimator Estimator(Plain, 0.165);
  std::mt19937 Rng(5);
  std::normal_distribution<double> Noise(0.0, 0.3);
  int Alternatives = 0, TruthInPair = 0, Cases = 0;
  double FarAmbiguity = 0, NearAmbiguity = 0;
  for (int i = 0; i < 400; ++i) {
    const bool Far = i % 2 == 0;
    PoseCase c = Far ? PlaceTag(Plain, 0.165, 12.0, i, 0.2, 0.1, 6.0) : PlaceTag(Plain, 0.165, 50.0, i, 0.05, 0.02, 0.5);
    for (auto &p : c.Corners) p[0] += Noise(Rng), p[1] += Noise(Rng);
    const av::TagPoseEstimate e = Estimator.Estimate(c.Corners);
    CheckEstimate(e);
    CHECK(e.BestPose.Valid);
    (Far ? FarAmbiguity : NearAmbiguity) += e.PoseAmbiguity / 200;
    if (e.AltPose.Valid) ++Alternatives;
    if (!Far) ++Cases, TruthInPair += AngleError(e.BestPose, c) < 3.0;

    av::Detection Tag;
    std::memcpy(Tag.p, c.Corners, sizeof(Tag.p));
    // A homography that is a little off, so that it shows which one was used.
    const double s = 82.5e-3;
    for (int r = 0; r < 3; ++r) {
      const double k[3] = {r == 0 ? Plain.fx : 0, r == 1 ? Plain.fy : 0, r == 0 ? Plain.cx : r == 1 ? Plain.cy : 1.0};
      for (int j = 0; j < 3; ++j) {
        const auto m = [&](int q) { return j == 2 ? c.t[q] : c.R[q][j] * s; };
        Tag.H[r * 3 + j] = (k[0] * m(0) + k[1] * m(1) + k[2] * m(2)) / c.t[2];
      }
    }
    double H[3][3];
    std::memcpy(H, Tag.H, sizeof(H));
    const av::TagPose Direct = av::PoseSolver(Plain, 0.165).Estimate(c.Corners, H), Through = Estimator.Estimate(Tag).BestPose;
    CHECK(Direct.Valid && Direct.Error == Through.Error && !std::memcmp(Direct.R, Through.R, sizeof(Direct.R)) &&
          !std::memcmp(Direct.t, Through.t, sizeof(Direct.t)));
  }
  std::printf("pose: ambiguity far %.3f near %.5f, second pose in %d of 400, near poses right %d of %d\n", FarAmbiguity, NearAmbiguity,
              Alternatives, TruthInPair, Cases);
  CHECK(FarAmbiguity > 0.3 && NearAmbiguity < 0.05 && TruthInPair == Cases);

  // A tag seen exactly straight on gives a valid pose at once, the same every time.
  const PoseCase Straight = PlaceTag(Plain, 0.165, 0.0, 0.0, 0.0, 0.0, 2.0);
  const av::TagPoseEstimate First = Estimator.Estimate(Straight.Corners);
  CheckEstimate(First);
  CHECK(First.BestPose.Valid && PositionError(First.BestPose, Straight) < 1e-4);
  for (int i = 0; i < 10; ++i) {
    const av::TagPoseEstimate Again = Estimator.Estimate(Straight.Corners);
    CHECK(Again.PoseAmbiguity == First.PoseAmbiguity && !std::memcmp(Again.BestPose.R, First.BestPose.R, sizeof(First.BestPose.R)));
  }

  // Input that is not a tag: no pose, ambiguity 0. The line runs through the principal point, so a lens keeps it (almost)
  // straight only without tangential distortion; it is checked without a lens.
  const double NaN = std::numeric_limits<double>::quiet_NaN(), Inf = std::numeric_limits<double>::infinity();
  const double Bad[6][4][2] = {{{620.5, 380.5}, {630.5, 390.5}, {650.5, 410.5}, {660.5, 420.5}}, {{5, 5}, {5, 5}, {5, 5}, {5, 5}},
                               {{0, 9}, {9, 9}, {9, 9}, {0, 0}},       {{NaN, 9}, {9, 9}, {9, 0}, {0, 0}},
                               {{0, 9}, {9, Inf}, {9, 0}, {0, 0}},     {{1e300, 9}, {9, 1e300}, {9, 0}, {0, 0}}};
  for (const av::CameraIntrinsics &Camera : Lenses) {
    const av::PoseEstimator Any(Camera, 0.165);
    for (const auto &b : Bad) {
      if (&b == &Bad[0] && &Camera != &Lenses[0]) continue;
      const av::TagPoseEstimate e = Any.Estimate(b);
      CheckEstimate(e);
      CHECK(!e.BestPose.Valid && !e.AltPose.Valid);
    }
  }
  // Corners past the point where the lens model folds over are refused.
  av::CameraIntrinsics Folding = Plain;
  Folding.Distortion.k1 = -0.28;
  const double Outside[4][2] = {{4000, 4100}, {4100, 4100}, {4100, 4000}, {4000, 4000}};
  CHECK(!av::PoseEstimator(Folding, 0.165).Estimate(Outside).BestPose.Valid);
  CHECK(av::PoseEstimator(Folding, 0.165).Estimate(Straight.Corners).BestPose.Valid);
  CHECK(!av::PoseEstimator(Plain, 0.165).Estimate(av::Detection()).BestPose.Valid);

  // Bad settings are refused.
  const auto Refused = [&](const std::function<void(av::CameraIntrinsics &, double &)> &Set) {
    av::CameraIntrinsics Camera = Plain;
    double Size = 0.165;
    Set(Camera, Size);
    try {
      av::PoseEstimator Unused(Camera, Size);
    } catch (const av::Error &e) {
      return e.GetCode() == av::ErrorCode::kInvalidArgument;
    }
    return false;
  };
  CHECK(!Refused([](av::CameraIntrinsics &, double &) {}));
  CHECK(Refused([](av::CameraIntrinsics &, double &Size) { Size = 0; }));
  CHECK(Refused([](av::CameraIntrinsics &Camera, double &) { Camera.fx = 0; }));
  CHECK(Refused([&](av::CameraIntrinsics &Camera, double &) { Camera.cy = NaN; }));
  CHECK(Refused([&](av::CameraIntrinsics &Camera, double &) { Camera.Distortion.k6 = Inf; }));

  // One estimator, several threads.
  const av::PoseEstimator Shared(Lenses[2], 0.165);
  const PoseCase c = PlaceTag(Lenses[2], 0.165, 30.0, 10.0, 0.1, 0.1, 1.0);
  const av::TagPoseEstimate Want = Shared.Estimate(c.Corners);
  std::atomic<int> Different{0};
  std::vector<std::thread> Threads;
  for (int i = 0; i < 4; ++i) {
    Threads.emplace_back([&] {
      for (int k = 0; k < 200; ++k) {
        const av::TagPoseEstimate Got = Shared.Estimate(c.Corners);
        if (std::memcmp(Got.BestPose.R, Want.BestPose.R, sizeof(Want.BestPose.R)) != 0) ++Different;
      }
    });
  }
  for (std::thread &t : Threads) t.join();
  CHECK(Different == 0);
}

}  // namespace

// Runs one test group or all of them. Returns 0 on success, 1 on a failed check and 2 on an unknown group.
// Argc: number of command-line arguments.
// pArgv: the program name, optionally the group and, for plan, the golden directory.
int main(int Argc, char **pArgv) {
  const char *pWhich = Argc > 1 ? pArgv[1] : "all";
  const bool All = !std::strcmp(pWhich, "all");
  bool Ran = false;
  if (All || !std::strcmp(pWhich, "decode")) TestDecode(), Ran = true;
  if (All || !std::strcmp(pWhich, "geometry")) TestGeometry(), Ran = true;
  if (All || !std::strcmp(pWhich, "geom")) TestGeom(), Ran = true;
  if (All || !std::strcmp(pWhich, "edges")) TestEdges(), Ran = true;
  if (All || !std::strcmp(pWhich, "polish")) TestPolish(), Ran = true;
  if (All || !std::strcmp(pWhich, "quadfit")) TestQuadFit(), Ran = true;
  if (All || !std::strcmp(pWhich, "quadfit32")) TestQuadFitF32(), Ran = true;
  if (All || !std::strcmp(pWhich, "options")) TestOptions(), Ran = true;
  if (All || !std::strcmp(pWhich, "steps")) TestSteps(), Ran = true;
  if (All || !std::strcmp(pWhich, "pool")) TestPool(), Ran = true;
  if (All || !std::strcmp(pWhich, "decimate")) TestDecimate(), Ran = true;
  if (All || !std::strcmp(pWhich, "threshold")) TestThreshold(), Ran = true;
  if (All || !std::strcmp(pWhich, "kernels")) TestKernels(), Ran = true;
  if (All || !std::strcmp(pWhich, "pose")) TestPose(), Ran = true;
  if (!std::strcmp(pWhich, "plan")) TestPlan(Argc > 2 ? pArgv[2] : "tests/plan"), Ran = true;
  if (!Ran) {
    std::printf("unknown test group %s\n", pWhich);
    return 2;
  }
  if (testcheck::Failures() != 0) {
    std::printf("%d check(s) failed\n", testcheck::Failures());
    return 1;
  }
  std::printf("ok\n");
  return 0;
}
