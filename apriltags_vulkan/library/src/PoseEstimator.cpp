#include "vkapriltag/PoseEstimator.h"

#include "Geometry.h"

#include <cmath>
#include <cstring>
#include <stdexcept>

namespace vkat {
namespace {

// Fixed-size stack arithmetic (row-major, m[row][col]); routines write into caller storage and do
// not allocate.
using Mat3 = double[3][3];
using Vec3 = double[3];

constexpr int kN = 4;  // tag corners (libapriltag's n_points)

// Writes the identity matrix.
// Out: receives it.
void Mat3Identity(Mat3 Out) {
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) Out[i][j] = (i == j) ? 1.0 : 0.0;
}

// Copies a matrix.
// a: the source.
// Out: the destination.
void Mat3Copy(const Mat3 a, Mat3 Out) {
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) Out[i][j] = a[i][j];
}

// Computes a * b.
// a: left matrix.
// b: right matrix.
// Out: receives the product; not one of the inputs.
void Mat3Mul(const Mat3 a, const Mat3 b, Mat3 Out) {
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      double s = 0.0;
      for (int k = 0; k < 3; ++k) s += a[i][k] * b[k][j];
      Out[i][j] = s;
    }
  }
}

// Computes a * b'.
// a: left matrix.
// b: right matrix.
// Out: receives the product; not one of the inputs.
void Mat3MulTransposed(const Mat3 a, const Mat3 b, Mat3 Out) {
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      double s = 0.0;
      for (int k = 0; k < 3; ++k) s += a[i][k] * b[j][k];
      Out[i][j] = s;
    }
  }
}

// Computes a' * b.
// a: left matrix.
// b: right matrix.
// Out: receives the product; not one of the inputs.
void Mat3TransposedMul(const Mat3 a, const Mat3 b, Mat3 Out) {
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      double s = 0.0;
      for (int k = 0; k < 3; ++k) s += a[k][i] * b[k][j];
      Out[i][j] = s;
    }
  }
}

// Computes a * x.
// a: the matrix.
// x: the vector.
// Out: receives the product; not x.
void Mat3MulVec(const Mat3 a, const Vec3 x, Vec3 Out) {
  for (int i = 0; i < 3; ++i) Out[i] = a[i][0] * x[0] + a[i][1] * x[1] + a[i][2] * x[2];
}

// Computes a' * x.
// a: the matrix.
// x: the vector.
// Out: receives the product; not x.
void Mat3TransposedMulVec(const Mat3 a, const Vec3 x, Vec3 Out) {
  for (int i = 0; i < 3; ++i) Out[i] = a[0][i] * x[0] + a[1][i] * x[1] + a[2][i] * x[2];
}

// Returns the determinant.
// a: the matrix.
double Mat3Det(const Mat3 a) { return geom::Det3(&a[0][0]); }

// Inverts a matrix by its adjugate. Returns false when the determinant is zero or a result is not finite.
// a: the matrix.
// Out: receives the inverse; unspecified on failure.
bool Mat3Inverse(const Mat3 a, Mat3 Out) {
  const double Det = Mat3Det(a);
  if (!(std::fabs(Det) > 0.0) || !std::isfinite(Det)) return false;
  const double inv_det = 1.0 / Det;
  geom::Adjugate3(&a[0][0], inv_det, &Out[0][0]);
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      if (!std::isfinite(Out[i][j])) return false;
  return true;
}

// Computes the cross product a x b.
// a: left vector.
// b: right vector.
// Out: receives the product; not one of the inputs.
void Vec3Cross(const Vec3 a, const Vec3 b, Vec3 Out) {
  Out[0] = a[1] * b[2] - a[2] * b[1];
  Out[1] = a[2] * b[0] - a[0] * b[2];
  Out[2] = a[0] * b[1] - a[1] * b[0];
}

// Returns the dot product.
// a: one vector.
// b: the other.
double Vec3Dot(const Vec3 a, const Vec3 b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

// Scales a vector to unit length. Returns false, leaving it unchanged, for a zero or non-finite length.
// v: the vector.
bool Vec3Normalise(Vec3 v) {
  const double n = std::sqrt(Vec3Dot(v, v));
  if (!(n > 0.0) || !std::isfinite(n)) return false;
  for (int i = 0; i < 3; ++i) v[i] /= n;
  return true;
}

// --- Singular value decomposition of a 3x3 -------------------------------

// Computes M = U * diag(sv) * V', singular values descending, by cyclic Jacobi on M'M. The column of U for a zero
// singular value is the cross product of the other two. Returns false, with U incomplete, when two or more are zero.
// M: the matrix.
// U: receives the left singular vectors.
// sv: receives the singular values.
// V: receives the right singular vectors.
bool Svd3x3(const Mat3 M, Mat3 U, double sv[3], Mat3 V) {
  Mat3 A;
  Mat3TransposedMul(M, M, A);
  Mat3Identity(V);

  for (int Sweep = 0; Sweep < 24; ++Sweep) {
    const double Off = std::fabs(A[0][1]) + std::fabs(A[0][2]) + std::fabs(A[1][2]);
    if (!(Off > 1e-300)) break;
    for (int p = 0; p < 2; ++p) {
      for (int q = p + 1; q < 3; ++q) {
        if (!(std::fabs(A[p][q]) > 0.0)) continue;
        // Jacobi rotation zeroing A[p][q].
        const double Theta = (A[q][q] - A[p][p]) / (2.0 * A[p][q]);
        const double t = (Theta >= 0.0 ? 1.0 : -1.0) /
                         (std::fabs(Theta) + std::sqrt(Theta * Theta + 1.0));
        const double c = 1.0 / std::sqrt(t * t + 1.0);
        const double s = t * c;
        for (int k = 0; k < 3; ++k) {
          const double Akp = A[k][p], Akq = A[k][q];
          A[k][p] = c * Akp - s * Akq;
          A[k][q] = s * Akp + c * Akq;
        }
        for (int k = 0; k < 3; ++k) {
          const double Apk = A[p][k], Aqk = A[q][k];
          A[p][k] = c * Apk - s * Aqk;
          A[q][k] = s * Apk + c * Aqk;
        }
        for (int k = 0; k < 3; ++k) {
          const double Vkp = V[k][p], Vkq = V[k][q];
          V[k][p] = c * Vkp - s * Vkq;
          V[k][q] = s * Vkp + c * Vkq;
        }
      }
    }
  }

  // Eigenvalues of A are the squared singular values; sort descending.
  double Lambda[3] = {A[0][0], A[1][1], A[2][2]};
  int Order[3] = {0, 1, 2};
  for (int i = 0; i < 3; ++i) {
    for (int j = i + 1; j < 3; ++j) {
      if (Lambda[Order[j]] > Lambda[Order[i]]) {
        const int Tmp = Order[i];
        Order[i] = Order[j];
        Order[j] = Tmp;
      }
    }
  }

  Mat3 Vs;
  for (int c = 0; c < 3; ++c) {
    sv[c] = std::sqrt(Lambda[Order[c]] > 0.0 ? Lambda[Order[c]] : 0.0);
    for (int r = 0; r < 3; ++r) Vs[r][c] = V[r][Order[c]];
  }
  Mat3Copy(Vs, V);

  const double Tol = (sv[0] > 0.0 ? sv[0] : 1.0) * 1e-14;
  int Deficient = -1;
  for (int c = 0; c < 3; ++c) {
    if (sv[c] > Tol) {
      for (int r = 0; r < 3; ++r) {
        double Acc = 0.0;
        for (int k = 0; k < 3; ++k) Acc += M[r][k] * V[k][c];
        U[r][c] = Acc / sv[c];
      }
    } else {
      if (Deficient >= 0) return false;
      Deficient = c;
    }
  }
  if (Deficient >= 0) {
    const int a = (Deficient + 1) % 3;
    const int b = (Deficient + 2) % 3;
    Vec3 ua = {U[0][a], U[1][a], U[2][a]};
    Vec3 ub = {U[0][b], U[1][b], U[2][b]};
    Vec3 un;
    Vec3Cross(ua, ub, un);
    if (!Vec3Normalise(un)) {
      un[0] = 0.0;
      un[1] = 0.0;
      un[2] = 1.0;
    }
    for (int r = 0; r < 3; ++r) U[r][Deficient] = un[r];
  }
  return true;
}

// Computes U * V' for M = U S V', the closest rotation (or reflection) to M. Returns false when M has rank below 2.
// M: the matrix.
// Out: receives the result.
bool NearestOrthogonal(const Mat3 M, Mat3 Out) {
  Mat3 U, V;
  double sv[3];
  if (!Svd3x3(M, U, sv, V)) return false;
  Mat3MulTransposed(U, V, Out);
  return true;
}

// --- Polynomial helpers ---------------------------------------------------

// Returns p[0] + p[1] x + ... by Horner's rule.
// p: the coefficients, Degree + 1 of them.
// Degree: of the polynomial.
// x: where to evaluate.
double PolyEval(const double *p, int Degree, double x) {
  double Acc = p[Degree];
  for (int i = Degree - 1; i >= 0; --i) Acc = Acc * x + p[i];
  return Acc;
}

// Finds the real roots within +-1000 of a polynomial of degree 1 to 4, as libapriltag's solve_poly_approx: brackets
// between the derivative's roots, then Newton or bisection, 100 iterations at most.
// p: the coefficients, lowest first.
// Degree: of the polynomial.
// pRoots: receives the roots in ascending order; room for Degree.
// pNRoots: receives their number.
void SolvePolyApprox(const double *p, int Degree, double *pRoots, int *pNRoots) {
  constexpr double kMaxRoot = 1000.0;

  if (Degree == 1) {
    if (std::fabs(p[0]) > kMaxRoot * std::fabs(p[1])) {
      *pNRoots = 0;
    } else {
      // As libapriltag: an all-zero linear polynomial yields a non-finite root.
      pRoots[0] = -p[0] / p[1];
      *pNRoots = 1;
    }
    return;
  }

  // Degree is at most 4, so recursion depth and buffers are bounded.
  double p_der[5];
  for (int i = 0; i < Degree; ++i) p_der[i] = (i + 1) * p[i + 1];

  // Zero-initialised to avoid a GCC maybe-uninitialised warning across the recursion.
  double DerRoots[5] = {};
  int NDerRoots = 0;
  SolvePolyApprox(p_der, Degree - 1, DerRoots, &NDerRoots);

  *pNRoots = 0;
  for (int i = 0; i <= NDerRoots; ++i) {
    const double Min = (i == 0) ? -kMaxRoot : DerRoots[i - 1];
    const double Max = (i == NDerRoots) ? kMaxRoot : DerRoots[i];

    const double f_min = PolyEval(p, Degree, Min);
    const double f_max = PolyEval(p, Degree, Max);

    if (f_min * f_max < 0.0) {
      double Lower, Upper;
      if (f_min < f_max) {
        Lower = Min;
        Upper = Max;
      } else {
        Lower = Max;
        Upper = Min;
      }
      double Root = 0.5 * (Lower + Upper);
      double dx_old = Upper - Lower;
      double dx = dx_old;
      double f = PolyEval(p, Degree, Root);
      double df = PolyEval(p_der, Degree - 1, Root);

      for (int j = 0; j < 100; ++j) {
        if (((f + df * (Upper - Root)) * (f + df * (Lower - Root)) > 0.0) ||
            (std::fabs(2.0 * f) > std::fabs(dx_old * df))) {
          dx_old = dx;
          dx = 0.5 * (Upper - Lower);
          Root = Lower + dx;
        } else {
          dx_old = dx;
          dx = -f / df;
          Root += dx;
        }

        if (Root == Upper || Root == Lower) break;

        f = PolyEval(p, Degree, Root);
        df = PolyEval(p_der, Degree - 1, Root);

        if (f > 0.0) {
          Upper = Root;
        } else {
          Lower = Root;
        }
      }
      pRoots[(*pNRoots)++] = Root;
    } else if (f_max == 0.0) {
      // Double/triple root.
      pRoots[(*pNRoots)++] = Max;
    }
  }
}

// --- Core solver ----------------------------------------------------------

// Computes F = v v' / (v' v), libapriltag's calculate_F.
// v: the image ray.
// Out: receives F.
void CalculateF(const Vec3 v, Mat3 Out) {
  const double Den = Vec3Dot(v, v);
  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b) Out[a][b] = v[a] * v[b] / Den;
}

// Refines a pose of four points by orthogonal iteration (Lu/Hager/Mjolsness 2000). Returns the object-space error after
// the last step, or HUGE_VAL if the system is singular.
// v: the four image rays, with z = 1.
// p: the four tag points.
// t: receives the translation.
// R: the initial rotation; receives the result.
// NSteps: most steps.
// Tol: stops once the pose moves less than this (see PoseEstimator::kDefaultConvergenceTol); 0 runs all steps.
// pStepsRun: receives the steps run; may be null.
double OrthogonalIteration(const Vec3 *v, const Vec3 *p, Vec3 t, Mat3 R, int NSteps, double Tol,
                           int *pStepsRun) {
  Vec3 PMean = {0.0, 0.0, 0.0};
  for (int i = 0; i < kN; ++i)
    for (int k = 0; k < 3; ++k) PMean[k] += p[i][k];
  for (int k = 0; k < 3; ++k) PMean[k] /= kN;

  Vec3 p_res[kN];
  for (int i = 0; i < kN; ++i)
    for (int k = 0; k < 3; ++k) p_res[i][k] = p[i][k] - PMean[k];

  Mat3 F[kN];
  Mat3 FMinusI[kN];
  Mat3 AvgF;
  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b) AvgF[a][b] = 0.0;
  for (int i = 0; i < kN; ++i) {
    CalculateF(v[i], F[i]);
    for (int a = 0; a < 3; ++a) {
      for (int b = 0; b < 3; ++b) {
        AvgF[a][b] += F[i][a][b];
        FMinusI[i][a][b] = F[i][a][b] - ((a == b) ? 1.0 : 0.0);
      }
    }
  }

  Mat3 M1, M1_inv;
  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b) M1[a][b] = ((a == b) ? 1.0 : 0.0) - AvgF[a][b] / kN;
  if (!Mat3Inverse(M1, M1_inv)) {
    if (pStepsRun != nullptr) *pStepsRun = 0;
    return HUGE_VAL;
  }

  double Error = HUGE_VAL;
  Mat3 RPrev;
  Vec3 Prev = {0.0, 0.0, 0.0};
  bool HavePrev = false;
  int Step = 0;
  for (; Step < NSteps; ++Step) {
    Vec3 Rp[kN];
    for (int j = 0; j < kN; ++j) Mat3MulVec(R, p[j], Rp[j]);

    // t = M1_inv * mean_j[(F_j - I) * R * p_j]
    Vec3 M2 = {0.0, 0.0, 0.0};
    for (int j = 0; j < kN; ++j) {
      Vec3 Term;
      Mat3MulVec(FMinusI[j], Rp[j], Term);
      for (int a = 0; a < 3; ++a) M2[a] += Term[a];
    }
    for (int a = 0; a < 3; ++a) M2[a] /= kN;
    Mat3MulVec(M1_inv, M2, t);

    // q_j = F_j * (R p_j + t); M3 = sum_j (q_j - QMean) p_res_j'
    Vec3 q[kN];
    Vec3 QMean = {0.0, 0.0, 0.0};
    for (int j = 0; j < kN; ++j) {
      Vec3 Sum;
      for (int a = 0; a < 3; ++a) Sum[a] = Rp[j][a] + t[a];
      Mat3MulVec(F[j], Sum, q[j]);
      for (int a = 0; a < 3; ++a) QMean[a] += q[j][a];
    }
    for (int a = 0; a < 3; ++a) QMean[a] /= kN;

    Mat3 M3;
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) M3[a][b] = 0.0;
    for (int j = 0; j < kN; ++j)
      for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) M3[a][b] += (q[j][a] - QMean[a]) * p_res[j][b];

    if (!NearestOrthogonal(M3, R)) {
      if (pStepsRun != nullptr) *pStepsRun = Step;
      return HUGE_VAL;
    }
    // libapriltag's proper-rotation fixup: negate R's third column when the
    // orthogonal factor came out as a reflection.
    if (Mat3Det(R) < 0.0) {
      for (int a = 0; a < 3; ++a) R[a][2] = -R[a][2];
    }

    // error = sum_j || (I - F_j)(R p_j + t) ||^2, with the new R.
    Error = 0.0;
    for (int j = 0; j < kN; ++j) {
      Vec3 Rp_new, Sum, e;
      Mat3MulVec(R, p[j], Rp_new);
      for (int a = 0; a < 3; ++a) Sum[a] = Rp_new[a] + t[a];
      // (I - F_j) = -(F_j - I)
      Mat3MulVec(FMinusI[j], Sum, e);
      Error += Vec3Dot(e, e);
    }

    // Converged when neither rotation nor translation moved since the previous step (so the first
    // step always runs).
    if (Tol > 0.0 && HavePrev) {
      // Avoids std::max: windows.h min/max macros would break it on MSVC.
      double dR = 0.0;
      for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) {
          const double d = std::fabs(R[a][b] - RPrev[a][b]);
          if (d > dR) dR = d;
        }
      }
      double dt = 0.0;
      double Norm = 0.0;
      for (int a = 0; a < 3; ++a) {
        const double d = std::fabs(t[a] - Prev[a]);
        if (d > dt) dt = d;
        const double m = std::fabs(t[a]);
        if (m > Norm) Norm = m;
      }
      // R entries are O(1), so an absolute bound suffices; t is bounded relatively (absolute at
      // the origin).
      const double dt_rel = (Norm > 0.0) ? dt / Norm : dt;
      if (dR < Tol && dt_rel < Tol) {
        ++Step;  // Count the step that established convergence.
        break;
      }
    }
    Mat3Copy(R, RPrev);
    for (int a = 0; a < 3; ++a) Prev[a] = t[a];
    HavePrev = true;
  }
  if (pStepsRun != nullptr) *pStepsRun = Step;
  return Error;
}

// Finds the second local minimum of the pose error (Schweighofer/Pinz 2006), libapriltag's fix_pose_ambiguities.
// Returns false unless exactly one other minimum exists.
// v: the four image rays.
// p: the four tag points.
// t: the current translation.
// R: the current rotation.
// OutR: receives the other minimum's rotation.
bool FixPoseAmbiguities(const Vec3 *v, const Vec3 *p, const Vec3 t, const Mat3 R, Mat3 OutR) {
  // 1. Build R_t, an orthonormal basis whose third row is t normalised.
  Vec3 RT3 = {t[0], t[1], t[2]};
  if (!Vec3Normalise(RT3)) return false;

  // Gram-Schmidt e_x against RT3; degenerate (rejected) when t is parallel to e_x.
  Vec3 RT1 = {1.0 - RT3[0] * RT3[0], -RT3[0] * RT3[1], -RT3[0] * RT3[2]};
  if (!Vec3Normalise(RT1)) return false;

  Vec3 RT2;
  Vec3Cross(RT3, RT1, RT2);

  // Each basis vector becomes a row of R_t.
  Mat3 R_t = {{RT1[0], RT1[1], RT1[2]},
              {RT2[0], RT2[1], RT2[2]},
              {RT3[0], RT3[1], RT3[2]}};

  // 2. R_z from the bottom row of R_t * R.
  Mat3 R1Prime;
  Mat3Mul(R_t, R, R1Prime);
  double r31 = R1Prime[2][0];
  double r32 = R1Prime[2][1];
  double Hypotenuse = std::sqrt(r31 * r31 + r32 * r32);
  if (Hypotenuse < 1e-100) {
    r31 = 1.0;
    r32 = 0.0;
    Hypotenuse = 1.0;
  }
  Mat3 R_z = {{r31 / Hypotenuse, -r32 / Hypotenuse, 0.0},
              {r32 / Hypotenuse, r31 / Hypotenuse, 0.0},
              {0.0, 0.0, 1.0}};

  // 3. Parameters of the error function E(beta).
  Mat3 RTrans;
  Mat3Mul(R1Prime, R_z, RTrans);
  const double SinGamma = -RTrans[0][1];
  const double CosGamma = RTrans[1][1];
  Mat3 RGamma = {{CosGamma, -SinGamma, 0.0}, {SinGamma, CosGamma, 0.0}, {0.0, 0.0, 1.0}};

  const double SinBeta = -RTrans[2][0];
  const double CosBeta = RTrans[2][2];
  const double Initial = std::atan2(SinBeta, CosBeta);

  Vec3 VTrans[kN], PTrans[kN];
  Mat3 FTrans[kN];
  Mat3 AvgFTrans;
  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b) AvgFTrans[a][b] = 0.0;
  for (int i = 0; i < kN; ++i) {
    Mat3TransposedMulVec(R_z, p[i], PTrans[i]);
    Mat3MulVec(R_t, v[i], VTrans[i]);
    CalculateF(VTrans[i], FTrans[i]);
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) AvgFTrans[a][b] += FTrans[i][a][b];
  }
  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b) AvgFTrans[a][b] /= kN;

  Mat3 IMinusAvg, G;
  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b) IMinusAvg[a][b] = ((a == b) ? 1.0 : 0.0) - AvgFTrans[a][b];
  if (!Mat3Inverse(IMinusAvg, G)) return false;
  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b) G[a][b] /= kN;

  const Mat3 M1 = {{0.0, 0.0, 2.0}, {0.0, 0.0, 0.0}, {-2.0, 0.0, 0.0}};
  const Mat3 M2 = {{-1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, -1.0}};

  Vec3 b0 = {0.0, 0.0, 0.0}, b1 = {0.0, 0.0, 0.0}, b2 = {0.0, 0.0, 0.0};
  for (int i = 0; i < kN; ++i) {
    Mat3 FiMinusI;
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) FiMinusI[a][b] = FTrans[i][a][b] - ((a == b) ? 1.0 : 0.0);

    Vec3 Rg_p, M1_p, M2_p, RgM1P, RgM2P, Tmp;
    Mat3MulVec(RGamma, PTrans[i], Rg_p);
    Mat3MulVec(M1, PTrans[i], M1_p);
    Mat3MulVec(M2, PTrans[i], M2_p);
    Mat3MulVec(RGamma, M1_p, RgM1P);
    Mat3MulVec(RGamma, M2_p, RgM2P);

    Mat3MulVec(FiMinusI, Rg_p, Tmp);
    for (int a = 0; a < 3; ++a) b0[a] += Tmp[a];
    Mat3MulVec(FiMinusI, RgM1P, Tmp);
    for (int a = 0; a < 3; ++a) b1[a] += Tmp[a];
    Mat3MulVec(FiMinusI, RgM2P, Tmp);
    for (int a = 0; a < 3; ++a) b2[a] += Tmp[a];
  }

  Vec3 b0_, b1_, b2_;
  Mat3MulVec(G, b0, b0_);
  Mat3MulVec(G, b1, b1_);
  Mat3MulVec(G, b2, b2_);

  double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0, a4 = 0.0;
  for (int i = 0; i < kN; ++i) {
    Mat3 IMinusFi;
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) IMinusFi[a][b] = ((a == b) ? 1.0 : 0.0) - FTrans[i][a][b];

    Vec3 Rg_p, M1_p, M2_p, RgM1P, RgM2P;
    Mat3MulVec(RGamma, PTrans[i], Rg_p);
    Mat3MulVec(M1, PTrans[i], M1_p);
    Mat3MulVec(M2, PTrans[i], M2_p);
    Mat3MulVec(RGamma, M1_p, RgM1P);
    Mat3MulVec(RGamma, M2_p, RgM2P);

    Vec3 s0, s1, s2, c0, c1, c2;
    for (int a = 0; a < 3; ++a) {
      s0[a] = Rg_p[a] + b0_[a];
      s1[a] = RgM1P[a] + b1_[a];
      s2[a] = RgM2P[a] + b2_[a];
    }
    Mat3MulVec(IMinusFi, s0, c0);
    Mat3MulVec(IMinusFi, s1, c1);
    Mat3MulVec(IMinusFi, s2, c2);

    a0 += Vec3Dot(c0, c0);
    a1 += 2.0 * Vec3Dot(c0, c1);
    a2 += Vec3Dot(c1, c1) + 2.0 * Vec3Dot(c0, c2);
    a3 += 2.0 * Vec3Dot(c1, c2);
    a4 += Vec3Dot(c2, c2);
  }

  // 4. Minima of E: roots of its derivative, as a quartic in the half-angle
  // tangent.
  const double Poly[5] = {a1, 2.0 * a2 - 4.0 * a0, 3.0 * a3 - 3.0 * a1, 4.0 * a4 - 2.0 * a2,
                          -a3};
  double Roots[5];
  int NRoots = 0;
  SolvePolyApprox(Poly, 4, Roots, &NRoots);

  double Minima[5];
  int NMinima = 0;
  for (int i = 0; i < NRoots; ++i) {
    const double t1 = Roots[i];
    const double t2 = t1 * t1;
    const double t3 = t1 * t2;
    const double t4 = t1 * t3;
    const double t5 = t1 * t4;
    const double SecondDerivative = a2 - 2.0 * a0 + (3.0 * a3 - 6.0 * a1) * t1 +
                                     (6.0 * a4 - 8.0 * a2 + 10.0 * a0) * t2 +
                                     (-8.0 * a3 + 6.0 * a1) * t3 +
                                     (-6.0 * a4 + 3.0 * a2) * t4 + a3 * t5;
    if (SecondDerivative >= 0.0) {
      // Keep only a minimum different from the current one.
      const double Cur = 2.0 * std::atan(Roots[i]);
      if (std::fabs(Cur - Initial) > 0.1) Minima[NMinima++] = Roots[i];
    }
  }

  // 5. Recover the pose for the single new minimum; more than one means a poor prior (give up).
  if (NMinima != 1) return false;

  const double Cur = Minima[0];
  Mat3 RBeta;
  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b) {
      // ((M2 * Cur) + M1) * Cur + I, all scaled by 1/(1 + Cur^2).
      RBeta[a][b] = ((M2[a][b] * Cur + M1[a][b]) * Cur + ((a == b) ? 1.0 : 0.0)) /
                     (1.0 + Cur * Cur);
    }

  // OutR = R_t' * RGamma * RBeta * R_z'
  Mat3 Tmp1, Tmp2;
  Mat3Mul(RGamma, RBeta, Tmp1);
  Mat3MulTransposed(Tmp1, R_z, Tmp2);
  Mat3TransposedMul(R_t, Tmp2, OutR);
  return true;
}

// Splits a homography into rotation and translation, as libapriltag's homography_to_pose but scaling in double
// precision. Returns false if it is degenerate.
// H: the homography.
// fx: focal length in pixels.
// fy: focal length in pixels.
// cx: principal point in pixels.
// cy: principal point in pixels.
// R: receives the rotation.
// t: receives the translation, in units of half the tag size.
bool HomographyToPose(const double H[3][3], double fx, double fy, double cx, double cy, Mat3 R,
                      Vec3 t) {
  double R20 = H[2][0];
  double R21 = H[2][1];
  double TZ = H[2][2];
  double R00 = (H[0][0] - cx * R20) / fx;
  double R01 = (H[0][1] - cx * R21) / fx;
  double TX = (H[0][2] - cx * TZ) / fx;
  double R10 = (H[1][0] - cy * R20) / fy;
  double R11 = (H[1][1] - cy * R21) / fy;
  double TY = (H[1][2] - cy * TZ) / fy;

  // Scale so the rotation columns are unit length (geometric mean of the two).
  const double Length1 = std::sqrt(R00 * R00 + R10 * R10 + R20 * R20);
  const double Length2 = std::sqrt(R01 * R01 + R11 * R11 + R21 * R21);
  const double Denom = std::sqrt(Length1 * Length2);
  if (!(Denom > 0.0) || !std::isfinite(Denom)) return false;
  double s = 1.0 / Denom;

  // The tag must sit in front of the camera, which looks along -Z.
  if (TZ > 0.0) s *= -1.0;

  R20 *= s;
  R21 *= s;
  TZ *= s;
  R00 *= s;
  R01 *= s;
  TX *= s;
  R10 *= s;
  R11 *= s;
  TY *= s;

  // Third column is the cross product of the first two.
  const double R02 = R10 * R21 - R20 * R11;
  const double R12 = R20 * R01 - R00 * R21;
  const double R22 = R00 * R11 - R10 * R01;

  // Polar decomposition without a determinant fixup, as libapriltag.
  const Mat3 Raw = {{R00, R01, R02}, {R10, R11, R12}, {R20, R21, R22}};
  if (!NearestOrthogonal(Raw, R)) return false;

  t[0] = TX;
  t[1] = TY;
  t[2] = TZ;
  for (int a = 0; a < 3; ++a) {
    if (!std::isfinite(t[a])) return false;
    for (int b = 0; b < 3; ++b)
      if (!std::isfinite(R[a][b])) return false;
  }
  return true;
}

}  // namespace

PoseEstimator::PoseEstimator(CameraIntrinsics Intrinsics, double TagSize, uint32_t CpuThreads,
                             double ConvergenceTol, std::shared_ptr<WorkerPool> pPool)
    : m_Intrinsics(Intrinsics),
      m_TagSize(TagSize),
      m_ConvergenceTol(ConvergenceTol > 0.0 ? ConvergenceTol : 0.0),
      m_pPool(pPool ? std::move(pPool) : std::make_shared<WorkerPool>(CpuThreads, "pose-worker")) {
  const auto Positive = [](double v) { return std::isfinite(v) && v > 0.0; };
  if (!Positive(TagSize) || !Positive(Intrinsics.fx) || !Positive(Intrinsics.fy) ||
      !std::isfinite(Intrinsics.cx) || !std::isfinite(Intrinsics.cy)) {
    throw std::invalid_argument(
        "PoseEstimator: TagSize, fx and fy must be finite and positive, cx and cy finite");
  }
}

TagPose PoseEstimator::EstimateSeed(const double H[3][3]) const {
  TagPose Out;
  Mat3 R;
  Vec3 t;
  // The negated fx and diag(1, -1, -1) correction are libapriltag's.
  if (!HomographyToPose(H, -m_Intrinsics.fx, m_Intrinsics.fy, m_Intrinsics.cx, m_Intrinsics.cy, R,
                        t)) {
    return Out;
  }

  const double Scale = m_TagSize / 2.0;
  for (int a = 0; a < 3; ++a) t[a] *= Scale;

  const double Fix[3] = {1.0, -1.0, -1.0};
  for (int a = 0; a < 3; ++a) {
    Out.t[a] = Fix[a] * t[a];
    for (int b = 0; b < 3; ++b) Out.R[a][b] = Fix[a] * R[a][b];
  }
  Out.Valid = true;
  return Out;
}

TagPosePair PoseEstimator::EstimateBoth(const double Corners[4][2], const double H[3][3],
                                        int Iterations) const {
  TagPosePair Out;

  const double Scale = m_TagSize / 2.0;
  const Vec3 p[kN] = {{-Scale, Scale, 0.0},
                      {Scale, Scale, 0.0},
                      {Scale, -Scale, 0.0},
                      {-Scale, -Scale, 0.0}};
  Vec3 v[kN];
  for (int i = 0; i < kN; ++i) {
    v[i][0] = (Corners[i][0] - m_Intrinsics.cx) / m_Intrinsics.fx;
    v[i][1] = (Corners[i][1] - m_Intrinsics.cy) / m_Intrinsics.fy;
    v[i][2] = 1.0;
  }

  const TagPose Seed = EstimateSeed(H);
  if (!Seed.Valid) return Out;

  Mat3 R1;
  Vec3 t1;
  for (int a = 0; a < 3; ++a) {
    t1[a] = Seed.t[a];
    for (int b = 0; b < 3; ++b) R1[a][b] = Seed.R[a][b];
  }
  int Steps1 = 0;
  const double Err1 = OrthogonalIteration(v, p, t1, R1, Iterations, m_ConvergenceTol, &Steps1);
  if (std::isfinite(Err1)) {
    Out.Solution1.Error = Err1;
    Out.Solution1.Iterations = Steps1;
    Out.Solution1.Valid = true;
    for (int a = 0; a < 3; ++a) {
      Out.Solution1.t[a] = t1[a];
      for (int b = 0; b < 3; ++b) Out.Solution1.R[a][b] = R1[a][b];
    }
  } else {
    return Out;
  }

  Mat3 R2;
  if (FixPoseAmbiguities(v, p, t1, R1, R2)) {
    Vec3 t2 = {0.0, 0.0, 0.0};
    int Steps2 = 0;
    const double Err2 = OrthogonalIteration(v, p, t2, R2, Iterations, m_ConvergenceTol, &Steps2);
    if (std::isfinite(Err2)) {
      Out.Solution2.Error = Err2;
      Out.Solution2.Iterations = Steps2;
      Out.Solution2.Valid = true;
      for (int a = 0; a < 3; ++a) {
        Out.Solution2.t[a] = t2[a];
        for (int b = 0; b < 3; ++b) Out.Solution2.R[a][b] = R2[a][b];
      }
    }
  }
  return Out;
}

TagPose PoseEstimator::Estimate(const double Corners[4][2], const double H[3][3]) const {
  const TagPosePair Both = EstimateBoth(Corners, H);
  if (!Both.Solution1.Valid) return Both.Solution1;
  if (!Both.Solution2.Valid) return Both.Solution1;
  // As libapriltag: solution 1 wins ties.
  return (Both.Solution1.Error <= Both.Solution2.Error) ? Both.Solution1 : Both.Solution2;
}

void PoseEstimator::EstimateAll(std::span<const Detection> Detections, std::vector<TagPose> &Out) const {
  Out.assign(Detections.size(), TagPose{});
  m_pPool->ParallelFor(Detections.size(), [&](size_t i, unsigned /*slot*/) {
    const Detection &Det = Detections[i];
    double H[3][3];
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) H[a][b] = Det.H[a * 3 + b];
    double Corners[4][2];
    for (int c = 0; c < 4; ++c) {
      Corners[c][0] = Det.p[c][0];
      Corners[c][1] = Det.p[c][1];
    }
    // Each entry is written by exactly one task, in input order.
    Out[i] = Estimate(Corners, H);
  });
}

}  // namespace vkat
