// Verifies vkat::PoseSolver against libapriltag's apriltag_pose.c stage by stage:
// L1 seed, L2/L3 orthogonal-iteration solutions 1/2 with errors, L4 final pick.
// Inputs: a synthetic sweep (with absolute error vs ground truth), degenerate geometry, and optionally real detections (--data <.pgm>).
// The Vulkan headers pull in windows.h on MSVC, whose min/max macros would
// otherwise break every std::min/std::max below.
#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <stdexcept>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "vkapriltag/PoseSolver.h"
#include "vkapriltag/TagDecoder.h"
#include "vkapriltag/apriltag_family.h"
#include "vkapriltag/common/WorkerPool.h"
#include "vkapriltag/common/pgm_io.h"
#include "vkapriltag/gpu/GpuDetector.h"
#include "vkapriltag/gpu/QuadDecode.h"
#include "vkapriltag/vk/Context.h"

extern "C" {
#include "apriltag_pose.h"
#include "common/homography.h"
#include "common/matd.h"
}

namespace {

using vkat::CameraIntrinsics;
using vkat::PoseSolver;
using vkat::TagPose;
using vkat::TagPosePair;

// kPi is not in the C++ standard and MSVC omits it by default.
constexpr double kPi = 3.14159265358979323846;

// Below this the object-space error is indistinguishable from zero, so relative comparison is meaningless.
constexpr double kErrFloor = 1e-12;

// --- comparison metrics ---------------------------------------------------

struct Delta {
  double dt_abs = 0.0;  // metres
  double dt_rel = 0.0;  // relative to |t_ref|
  double RotDeg = 0.0;  // geodesic angle between the two rotations
  double ErrAbs = 0.0;  // absolute difference of the object-space error
  double ErrRel = 0.0;  // ...and relative, meaningful only above kErrFloor
  double ErrRef = 0.0;  // the reference error itself, for scale
  bool BothValid = false;
  bool ValidityMismatch = false;
};

// Returns the length of a vector.
// v: three components.
double Norm3(const double v[3]) {
  return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
}

// Returns the geodesic angle in degrees between two rotations from the axis-angle form of D = A'B: atan2(|axis|,
// cos-part). Well conditioned near identity, unlike acos((trace - 1) / 2).
// A: one rotation matrix.
// B: the other rotation matrix.
double RotationAngleDeg(const double A[3][3], const double B[3][3]) {
  // D = A' * B
  double D[3][3];
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      double s = 0.0;
      for (int k = 0; k < 3; ++k) s += A[k][i] * B[k][j];
      D[i][j] = s;
    }
  }
  // The skew part carries sin(theta) * axis; the trace carries cos(theta).
  const double ax = D[2][1] - D[1][2];
  const double ay = D[0][2] - D[2][0];
  const double az = D[1][0] - D[0][1];
  const double SinScaled = std::sqrt(ax * ax + ay * ay + az * az) * 0.5;
  const double CosScaled = (D[0][0] + D[1][1] + D[2][2] - 1.0) * 0.5;
  return std::atan2(SinScaled, CosScaled) * 180.0 / kPi;
}

// Returns the differences between our pose and the reference's; only the validity flags are set if either is invalid.
// Ours: our pose.
// pRefR: the reference's 3x3 rotation; not read if either is invalid.
// pRefT: the reference's 3x1 translation in metres; not read if either is invalid.
// RefErr: the reference's object-space error.
// RefValid: whether the reference has a pose.
Delta Compare(const TagPose &Ours, const matd_t *pRefR, const matd_t *pRefT, double RefErr,
              bool RefValid) {
  Delta d;
  if (Ours.Valid != RefValid) {
    d.ValidityMismatch = true;
    return d;
  }
  if (!Ours.Valid) return d;
  d.BothValid = true;

  double RefRm[3][3], RefTv[3];
  for (int a = 0; a < 3; ++a) {
    RefTv[a] = MATD_EL(pRefT, a, 0);
    for (int b = 0; b < 3; ++b) RefRm[a][b] = MATD_EL(pRefR, a, b);
  }

  double Diff[3];
  for (int a = 0; a < 3; ++a) Diff[a] = Ours.t[a] - RefTv[a];
  d.dt_abs = Norm3(Diff);
  const double RefNorm = Norm3(RefTv);
  d.dt_rel = (RefNorm > 0.0) ? d.dt_abs / RefNorm : d.dt_abs;
  d.RotDeg = RotationAngleDeg(Ours.R, RefRm);
  d.ErrRef = RefErr;
  d.ErrAbs = std::fabs(Ours.Error - RefErr);
  const double ErrScale = std::max(std::fabs(RefErr), 1e-300);
  d.ErrRel = d.ErrAbs / ErrScale;
  return d;
}

// Worst-case accumulator, so a single bad case cannot be averaged away.
struct Worst {
  // Creates an empty accumulator.
  // n: the name printed with the results.
  explicit Worst(const char *n) : pName(n) {}

  const char *pName = "";
  double RotDeg = 0.0;
  double dt_rel = 0.0;
  double ErrRel = 0.0;  // only over cases whose reference error clears kErrFloor
  double ErrAbs = 0.0;
  double MaxErrRef = 0.0;
  int Cases = 0;
  int ErrRelCases = 0;  // cases the relative error metric applies to
  int ValidityMismatches = 0;
  std::string WorstLabel;

  // Counts a case and keeps the largest differences.
  // d: the case's differences.
  // Label: the case's name, kept if it sets a new worst rotation or translation.
  void Add(const Delta &d, const std::string &Label) {
    ++Cases;
    if (d.ValidityMismatch) {
      ++ValidityMismatches;
      return;
    }
    if (!d.BothValid) return;
    if (d.RotDeg > RotDeg || d.dt_rel > dt_rel) {
      if (d.RotDeg > RotDeg) RotDeg = d.RotDeg;
      if (d.dt_rel > dt_rel) dt_rel = d.dt_rel;
      WorstLabel = Label;
    }
    // Synthetic cases fit exactly, so compare relatively only when the reference error clears kErrFloor.
    ErrAbs = std::max(ErrAbs, d.ErrAbs);
    MaxErrRef = std::max(MaxErrRef, std::fabs(d.ErrRef));
    if (std::fabs(d.ErrRef) > kErrFloor) {
      ++ErrRelCases;
      ErrRel = std::max(ErrRel, d.ErrRel);
    }
  }

  // Prints the worst differences on one line.
  void Print() const {
    std::printf("  %-22s cases=%-5d worst_rot=%.3e deg  worst_dt_rel=%.3e  "
                "worst_err_abs=%.3e (rel=%.3e over %d/%d cases, max|err_ref|=%.3e)",
                pName, Cases, RotDeg, dt_rel, ErrAbs, ErrRel, ErrRelCases, Cases,
                MaxErrRef);
    if (ValidityMismatches > 0) std::printf("  VALIDITY_MISMATCH=%d", ValidityMismatches);
    if (!WorstLabel.empty()) std::printf("   [worst: %s]", WorstLabel.c_str());
    std::printf("\n");
  }
};

// --- reference wrapper ----------------------------------------------------

// Builds the apriltag_detection_t libapriltag's pose entry points consume.
struct RefDetection {
  apriltag_detection_t Det{};

  // Destroys the homography.
  ~RefDetection() {
    if (Det.H) matd_destroy(Det.H);
  }
};

// Fills in a detection from corners and a homography.
// rd: the detection to fill; its H is allocated here.
// Corners: four corners in pixels.
// H: the homography from tag coordinates to pixels.
void FillRefDetection(RefDetection *rd, const double Corners[4][2], const double H[3][3]) {
  rd->Det.id = 0;
  rd->Det.hamming = 0;
  rd->Det.decision_margin = 50.0f;
  for (int i = 0; i < 4; ++i) {
    rd->Det.p[i][0] = Corners[i][0];
    rd->Det.p[i][1] = Corners[i][1];
  }
  rd->Det.c[0] = 0.0;
  rd->Det.c[1] = 0.0;
  rd->Det.H = matd_create(3, 3);
  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b) MATD_EL(rd->Det.H, a, b) = H[a][b];
}

// Returns the input of libapriltag's pose functions.
// rd: the detection, which the result points to.
// Intr: the camera intrinsics.
// TagSize: the tag's size in metres.
apriltag_detection_info_t MakeInfo(RefDetection *rd, const CameraIntrinsics &Intr,
                                   double TagSize) {
  apriltag_detection_info_t Info;
  Info.det = &rd->Det;
  Info.tagsize = TagSize;
  Info.fx = Intr.fx;
  Info.fy = Intr.fy;
  Info.cx = Intr.cx;
  Info.cy = Intr.cy;
  return Info;
}

// --- synthetic case generation --------------------------------------------

struct SynthCase {
  double Corners[4][2];
  double H[3][3];
  double TruthR[3][3];
  double TruthT[3];
  std::string Label;
  bool ok = false;
};

// Builds the rotation matrix about the z axis.
// a: the angle in radians.
// Out: receives the matrix.
void RotZ(double a, double Out[3][3]) {
  const double c = std::cos(a), s = std::sin(a);
  const double m[3][3] = {{c, -s, 0}, {s, c, 0}, {0, 0, 1}};
  std::memcpy(Out, m, sizeof(m));
}

// Builds the rotation matrix about the y axis.
// a: the angle in radians.
// Out: receives the matrix.
void RotY(double a, double Out[3][3]) {
  const double c = std::cos(a), s = std::sin(a);
  const double m[3][3] = {{c, 0, s}, {0, 1, 0}, {-s, 0, c}};
  std::memcpy(Out, m, sizeof(m));
}

// Multiplies two 3x3 matrices.
// a: the left matrix.
// b: the right matrix.
// Out: receives a * b; may be a or b.
void Mul33(const double a[3][3], const double b[3][3], double Out[3][3]) {
  double Tmp[3][3];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      double s = 0;
      for (int k = 0; k < 3; ++k) s += a[i][k] * b[k][j];
      Tmp[i][j] = s;
    }
  std::memcpy(Out, Tmp, sizeof(Tmp));
}

// Projects the four tag corners for a known pose and derives H from them with homography_compute. ok stays false if a
// corner is behind the camera or H cannot be computed.
// Intr: the camera intrinsics.
// TagSize: the tag's size in metres.
// Dist: the distance along the optical axis in metres.
// Tilt: rotation about the y axis in radians.
// Spin: rotation about the z axis in radians, applied before Tilt.
// OffX: the tag centre's x offset in metres.
// OffY: the tag centre's y offset in metres.
// Label: the case's name.
SynthCase MakeSynthCase(const CameraIntrinsics &Intr, double TagSize, double Dist, double Tilt,
                        double Spin, double OffX, double OffY, const std::string &Label) {
  SynthCase c;
  c.Label = Label;

  double Ry[3][3], Rz[3][3], R[3][3];
  RotY(Tilt, Ry);
  RotZ(Spin, Rz);
  Mul33(Ry, Rz, R);
  std::memcpy(c.TruthR, R, sizeof(R));
  c.TruthT[0] = OffX;
  c.TruthT[1] = OffY;
  c.TruthT[2] = Dist;

  const double s = TagSize / 2.0;
  // Same corner order and object-space layout libapriltag's pose code uses.
  const double Obj[4][3] = {{-s, s, 0}, {s, s, 0}, {s, -s, 0}, {-s, -s, 0}};

  for (int i = 0; i < 4; ++i) {
    double Cam[3];
    for (int a = 0; a < 3; ++a) {
      Cam[a] = R[a][0] * Obj[i][0] + R[a][1] * Obj[i][1] + R[a][2] * Obj[i][2] + c.TruthT[a];
    }
    if (!(Cam[2] > 1e-6)) return c;  // behind or on the camera plane
    c.Corners[i][0] = Intr.fx * Cam[0] / Cam[2] + Intr.cx;
    c.Corners[i][1] = Intr.fy * Cam[1] / Cam[2] + Intr.cy;
  }

  // H from normalised tag coordinates to pixels, as the detector produces it.
  zarray_t *pCorr = zarray_create(sizeof(float[4]));
  const float Norm[4][2] = {{-1, 1}, {1, 1}, {1, -1}, {-1, -1}};
  for (int i = 0; i < 4; ++i) {
    float Row[4] = {Norm[i][0], Norm[i][1], static_cast<float>(c.Corners[i][0]),
                    static_cast<float>(c.Corners[i][1])};
    zarray_add(pCorr, &Row);
  }
  matd_t *H = homography_compute(pCorr, HOMOGRAPHY_COMPUTE_FLAG_SVD);
  zarray_destroy(pCorr);
  if (H == nullptr) return c;
  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b) c.H[a][b] = MATD_EL(H, a, b);
  matd_destroy(H);
  c.ok = true;
  return c;
}

// --- one case, all four ladder levels ------------------------------------

struct LadderStats {
  Worst l1{"L1 seed"};
  Worst l2{"L2 solution1"};
  Worst l3{"L3 solution2"};
  Worst l4{"L4 final pick"};
  int BranchDisagreements = 0;
  int BranchDisagreementsTied = 0;
  double WorstTruthRotOurs = 0.0;
  double WorstTruthRotRef = 0.0;
  double WorstTruthDtRelOurs = 0.0;
  double WorstTruthDtRelRef = 0.0;
};

// Compares our pose with the reference's at all four levels for one tag and adds the results.
// Est: our estimator.
// Intr: the camera intrinsics.
// TagSize: the tag's size in metres.
// Corners: four corners in pixels.
// H: the homography from tag coordinates to pixels.
// Label: the case's name.
// st: the statistics to add to.
// TruthR: the true rotation, or null if unknown.
// TruthT: the true translation in metres; read only if TruthR is given.
void RunCase(const PoseSolver &Est, const CameraIntrinsics &Intr, double TagSize,
             const double Corners[4][2], const double H[3][3], const std::string &Label,
             LadderStats *st, const double TruthR[3][3], const double TruthT[3]) {
  RefDetection rd;
  FillRefDetection(&rd, Corners, H);
  apriltag_detection_info_t Info = MakeInfo(&rd, Intr, TagSize);

  // L1: seed
  {
    apriltag_pose_t Ref{};
    estimate_pose_for_tag_homography(&Info, &Ref);
    const TagPose Ours = Est.EstimateSeed(H);
    st->l1.Add(Compare(Ours, Ref.R, Ref.t, 0.0, Ref.R != nullptr), Label);
    if (Ref.R) matd_destroy(Ref.R);
    if (Ref.t) matd_destroy(Ref.t);
  }

  // L2/L3: both solutions, unranked
  apriltag_pose_t Ref1{}, Ref2{};
  double RefErr1 = HUGE_VAL, RefErr2 = HUGE_VAL;
  estimate_tag_pose_orthogonal_iteration(&Info, &RefErr1, &Ref1, &RefErr2, &Ref2,
                                         PoseSolver::kDefaultIterations);
  const TagPosePair OursBoth = Est.EstimateBoth(Corners, H);

  st->l2.Add(Compare(OursBoth.Solution1, Ref1.R, Ref1.t, RefErr1, Ref1.R != nullptr), Label);
  const bool Ref2Valid = (Ref2.R != nullptr) && std::isfinite(RefErr2);
  if (OursBoth.Solution2.Valid == Ref2Valid && Ref2Valid) {
    st->l3.Add(Compare(OursBoth.Solution2, Ref2.R, Ref2.t, RefErr2, true), Label);
  } else if (OursBoth.Solution2.Valid != Ref2Valid) {
    // A differing count of ambiguity minima is counted, not treated as a failure.
    Delta d;
    d.ValidityMismatch = true;
    st->l3.Add(d, Label);
  } else {
    ++st->l3.Cases;
  }

  // L4: final pick, and whether both sides chose the same branch
  {
    apriltag_pose_t RefFinal{};
    const double RefFinalErr = estimate_tag_pose(&Info, &RefFinal);
    const TagPose Ours = Est.Estimate(Corners, H);
    st->l4.Add(Compare(Ours, RefFinal.R, RefFinal.t, RefFinalErr, RefFinal.R != nullptr),
               Label);

    const bool RefTook2 = (RefErr2 < RefErr1);
    const bool OursTook2 =
        OursBoth.Solution2.Valid && (OursBoth.Solution2.Error < OursBoth.Solution1.Error);
    if (RefTook2 != OursTook2) {
      ++st->BranchDisagreements;
      // A disagreement is benign when the two errors are effectively tied.
      const double e1 = OursBoth.Solution1.Valid ? OursBoth.Solution1.Error : HUGE_VAL;
      const double e2 = OursBoth.Solution2.Valid ? OursBoth.Solution2.Error : HUGE_VAL;
      const double Scale = std::max(std::min(std::fabs(e1), std::fabs(e2)), 1e-300);
      if (std::isfinite(e1) && std::isfinite(e2) && std::fabs(e1 - e2) / Scale < 1e-6) {
        ++st->BranchDisagreementsTied;
      } else {
        std::printf("    branch disagreement (NOT a tie) on %s: ours e1=%.9g e2=%.9g | "
                    "ref e1=%.9g e2=%.9g\n",
                    Label.c_str(), e1, e2, RefErr1, RefErr2);
      }
    }

    // Absolute accuracy against ground truth, when we have it.
    if (TruthR != nullptr && Ours.Valid && RefFinal.R != nullptr) {
      double RefRm[3][3], RefTv[3];
      for (int a = 0; a < 3; ++a) {
        RefTv[a] = MATD_EL(RefFinal.t, a, 0);
        for (int b = 0; b < 3; ++b) RefRm[a][b] = MATD_EL(RefFinal.R, a, b);
      }
      double DOurs[3], d_ref[3];
      for (int a = 0; a < 3; ++a) {
        DOurs[a] = Ours.t[a] - TruthT[a];
        d_ref[a] = RefTv[a] - TruthT[a];
      }
      const double tn = std::max(Norm3(TruthT), 1e-300);
      st->WorstTruthRotOurs = std::max(st->WorstTruthRotOurs,
                                       RotationAngleDeg(Ours.R, TruthR));
      st->WorstTruthRotRef = std::max(st->WorstTruthRotRef,
                                      RotationAngleDeg(RefRm, TruthR));
      st->WorstTruthDtRelOurs = std::max(st->WorstTruthDtRelOurs, Norm3(DOurs) / tn);
      st->WorstTruthDtRelRef = std::max(st->WorstTruthDtRelRef, Norm3(d_ref) / tn);
    }

    if (RefFinal.R) matd_destroy(RefFinal.R);
    if (RefFinal.t) matd_destroy(RefFinal.t);
  }

  if (Ref1.R) matd_destroy(Ref1.R);
  if (Ref1.t) matd_destroy(Ref1.t);
  if (Ref2.R) matd_destroy(Ref2.R);
  if (Ref2.t) matd_destroy(Ref2.t);
}

// Returns the steady clock's time in milliseconds.
double NowMs() {
  using Clock = std::chrono::steady_clock;
  return std::chrono::duration<double, std::milli>(Clock::now().time_since_epoch()).count();
}

}  // namespace

// Runs the synthetic, degenerate, batch and early-exit checks, and with --data a comparison on real detections with
// timings. Returns 0 if the checks pass and 1 otherwise; the real-data results do not affect it.
// Argc: the number of command line arguments.
// pArgv: --tagsize, --fx, --fy, --cx, --cy, --data, --decimation and --timing-iters, each with a value.
int Run(int Argc, char **pArgv) {
  CameraIntrinsics Intr{1400.0, 1400.0, 960.0, 540.0};
  double TagSize = 0.1651;
  std::string DataPath;
  uint32_t Decimation = 2;
  int TimingIters = 2000;

  for (int i = 1; i < Argc; ++i) {
    const std::string a = pArgv[i];
    auto Next = [&](const char *pWhat) -> std::string {
      if (i + 1 >= Argc) {
        std::fprintf(stderr, "%s needs a value\n", pWhat);
        std::exit(1);
      }
      return pArgv[++i];
    };
    if (a == "--tagsize") TagSize = std::stod(Next("--tagsize"));
    else if (a == "--fx") Intr.fx = std::stod(Next("--fx"));
    else if (a == "--fy") Intr.fy = std::stod(Next("--fy"));
    else if (a == "--cx") Intr.cx = std::stod(Next("--cx"));
    else if (a == "--cy") Intr.cy = std::stod(Next("--cy"));
    else if (a == "--data") DataPath = Next("--data");
    else if (a == "--decimation") Decimation = static_cast<uint32_t>(std::stoul(Next("--decimation")));
    else if (a == "--timing-iters") TimingIters = std::stoi(Next("--timing-iters"));
    else {
      std::fprintf(stderr, "unknown argument: %s\n", a.c_str());
      return 1;
    }
  }

  // ConvergenceTol = 0: full iteration count, as libapriltag runs; the early exit is measured separately below.
  const PoseSolver Est(Intr, TagSize, 0.0);
  std::printf("PoseSolver vs libapriltag apriltag_pose.c\n");
  std::printf("  intrinsics fx=%.1f fy=%.1f cx=%.1f cy=%.1f, tagsize=%.4f m\n\n",
              Intr.fx, Intr.fy, Intr.cx, Intr.cy, TagSize);

  // ---------------- synthetic sweep ----------------
  LadderStats Synth;
  int SynthCases = 0, SynthSkipped = 0;
  const double Dists[] = {0.3, 0.6, 1.0, 2.0, 3.5, 5.0};
  const double TiltsDeg[] = {0.0, 5.0, 15.0, 30.0, 45.0, 60.0, 75.0};
  const double SpinsDeg[] = {0.0, 17.0, 45.0, 73.0, 90.0};
  const double Offsets[] = {0.0, 0.25};
  for (double d : Dists) {
    for (double Tilt : TiltsDeg) {
      for (double Spin : SpinsDeg) {
        for (double Off : Offsets) {
          char Label[160];
          std::snprintf(Label, sizeof(Label), "d=%.2f tilt=%.0f spin=%.0f off=%.2f", d, Tilt,
                        Spin, Off);
          const SynthCase c =
              MakeSynthCase(Intr, TagSize, d, Tilt * kPi / 180.0, Spin * kPi / 180.0,
                            Off * d, -Off * d * 0.5, Label);
          if (!c.ok) {
            ++SynthSkipped;
            continue;
          }
          RunCase(Est, Intr, TagSize, c.Corners, c.H, Label, &Synth, c.TruthR, c.TruthT);
          ++SynthCases;
        }
      }
    }
  }
  std::printf("Synthetic sweep: %d cases (%d skipped as unprojectable)\n", SynthCases,
              SynthSkipped);
  Synth.l1.Print();
  Synth.l2.Print();
  Synth.l3.Print();
  Synth.l4.Print();
  std::printf("  branch disagreements: %d (%d of them numerical ties)\n",
              Synth.BranchDisagreements, Synth.BranchDisagreementsTied);
  std::printf("  absolute error vs ground truth  ours: rot<=%.4f deg, |dt|/|t|<=%.3e\n",
              Synth.WorstTruthRotOurs, Synth.WorstTruthDtRelOurs);
  std::printf("                                   ref: rot<=%.4f deg, |dt|/|t|<=%.3e\n\n",
              Synth.WorstTruthRotRef, Synth.WorstTruthDtRelRef);

  // ---------------- degenerate geometry ----------------
  LadderStats Degen;
  int DegenCases = 0;
  struct DegenSpec {
    const char *pName;
    double Dist, TiltDeg, SpinDeg, OffXFrac, OffYFrac;
  };
  const DegenSpec Degens[] = {
      // t nearly along +x, the Gram-Schmidt degeneracy in fix_pose_ambiguities
      {"t_parallel_to_ex", 0.02, 10.0, 0.0, 40.0, 0.0},
      {"fronto_parallel", 1.0, 0.0, 0.0, 0.0, 0.0},
      {"fronto_parallel_spun", 1.0, 0.0, 45.0, 0.0, 0.0},
      {"very_close", 0.12, 20.0, 30.0, 0.0, 0.0},
      {"very_far", 40.0, 25.0, 10.0, 0.0, 0.0},
      {"extreme_tilt", 1.0, 85.0, 20.0, 0.0, 0.0},
      {"extreme_tilt_2", 1.5, 88.0, 0.0, 0.1, 0.0},
      {"far_off_axis", 2.0, 30.0, 15.0, 0.9, 0.9},
  };
  for (const DegenSpec &s : Degens) {
    const SynthCase c =
        MakeSynthCase(Intr, TagSize, s.Dist, s.TiltDeg * kPi / 180.0,
                      s.SpinDeg * kPi / 180.0, s.OffXFrac * s.Dist, s.OffYFrac * s.Dist,
                      s.pName);
    if (!c.ok) {
      std::printf("  %-22s unprojectable, skipped\n", s.pName);
      continue;
    }
    RunCase(Est, Intr, TagSize, c.Corners, c.H, s.pName, &Degen, c.TruthR, c.TruthT);
    ++DegenCases;
  }
  std::printf("Degenerate geometry: %d cases\n", DegenCases);
  Degen.l1.Print();
  Degen.l2.Print();
  Degen.l3.Print();
  Degen.l4.Print();
  std::printf("  branch disagreements: %d (%d of them numerical ties)\n\n",
              Degen.BranchDisagreements, Degen.BranchDisagreementsTied);

  // ---------------- real detections ----------------
  if (!DataPath.empty()) {
    std::vector<uint8_t> Grey;
    uint32_t Width = 0, Height = 0;
    if (!vkat::LoadGreyPgm(DataPath, &Grey, &Width, &Height)) {
      std::fprintf(stderr, "could not load %s as a P5 PGM\n", DataPath.c_str());
      return 1;
    }
    const vkat::Family *tf = nullptr;
    if (!SetupTagFamily(&tf, "tag36h11")) return 1;
    vkat::TagDecoderConfig DecoderConfig;
    DecoderConfig.pFamilies = {tf};
    DecoderConfig.RefineQuadEdges = false;

    vkat::vk::Context Ctx;
    vkat::DetectorConfig Config;
    Config.Width = Width;
    Config.Height = Height;
    Config.Decimation = Decimation;
    Config.TagWidth = static_cast<uint32_t>(tf->WidthAtBorder);
    Config.ReversedBorder = tf->ReversedBorder;
    Config.NormalBorder = !tf->ReversedBorder;

    vkat::GpuDetector Detector(Ctx, Config);
    vkat::QuadDecode QuadDecoder(Config);
    vkat::TagDecoder DecodeStage(DecoderConfig, Decimation);

    Detector.Detect(Grey.data());
    const std::vector<vkat::DetectedQuad> Quads =
        QuadDecoder.Decode(Detector.LastLineFitPoints);
    const vkat::DetectionList &Detections =
        DecodeStage.Decode(Quads, Grey.data(), Width, Height, Config.ReversedBorder);

    LadderStats Real;
    int RealCases = 0;
    for (const vkat::Detection &Det : Detections) {
      double H[3][3], Corners[4][2];
      for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) H[a][b] = Det.H[a * 3 + b];
      for (int c = 0; c < 4; ++c) {
        Corners[c][0] = Det.p[c][0];
        Corners[c][1] = Det.p[c][1];
      }
      char Label[64];
      std::snprintf(Label, sizeof(Label), "real tag id=%d", Det.Id);
      RunCase(Est, Intr, TagSize, Corners, H, Label, &Real, nullptr, nullptr);
      ++RealCases;
    }
    std::printf("Real detections from %s (decimation %u): %d tag(s)\n", DataPath.c_str(),
                Decimation, RealCases);
    Real.l1.Print();
    Real.l2.Print();
    Real.l3.Print();
    Real.l4.Print();
    std::printf("  branch disagreements: %d (%d of them numerical ties)\n\n",
                Real.BranchDisagreements, Real.BranchDisagreementsTied);

    // ---------------- timing, on a real detection ----------------
    if (RealCases > 0 && TimingIters > 0) {
      const vkat::Detection &Det = Detections[0];
      double H[3][3], Corners[4][2];
      for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) H[a][b] = Det.H[a * 3 + b];
      for (int c = 0; c < 4; ++c) {
        Corners[c][0] = Det.p[c][0];
        Corners[c][1] = Det.p[c][1];
      }
      RefDetection rd;
      FillRefDetection(&rd, Corners, H);
      apriltag_detection_info_t Info = MakeInfo(&rd, Intr, TagSize);

      for (int i = 0; i < 100; ++i) {
        apriltag_pose_t p{};
        estimate_tag_pose(&Info, &p);
        matd_destroy(p.R);
        matd_destroy(p.t);
        Est.Estimate(Corners, H);
      }

      double RefBest = 1e30, RefTotal = 0.0;
      for (int i = 0; i < TimingIters; ++i) {
        const double s = NowMs();
        apriltag_pose_t p{};
        estimate_tag_pose(&Info, &p);
        const double dt = NowMs() - s;
        matd_destroy(p.R);
        matd_destroy(p.t);
        RefBest = std::min(RefBest, dt);
        RefTotal += dt;
      }
      // `Est` runs the full iteration count, `EarlyEst` uses the default convergence tolerance.
      const PoseSolver EarlyEst(Intr, TagSize);
      double OurBest = 1e30, OurTotal = 0.0;
      double Sink = 0.0;  // keeps the calls from being optimised away
      for (int i = 0; i < TimingIters; ++i) {
        const double s = NowMs();
        const TagPose p = Est.Estimate(Corners, H);
        const double dt = NowMs() - s;
        Sink += p.t[2] + p.Error;
        OurBest = std::min(OurBest, dt);
        OurTotal += dt;
      }
      double EarlyBest = 1e30, EarlyTotal = 0.0;
      for (int i = 0; i < TimingIters; ++i) {
        const double s = NowMs();
        const TagPose p = EarlyEst.Estimate(Corners, H);
        const double dt = NowMs() - s;
        Sink += p.t[2] + p.Error;
        EarlyBest = std::min(EarlyBest, dt);
        EarlyTotal += dt;
      }
      // Reads `Sink`, so that the timed calls are not discarded.
      if (!std::isfinite(Sink)) {
        std::fprintf(stderr, "non-finite pose accumulated over timing loop\n");
        return 1;
      }
      const TagPosePair EarlyPair = EarlyEst.EstimateBoth(Corners, H);
      std::printf("Timing over %d calls (single tag):\n", TimingIters);
      std::printf("  libapriltag estimate_tag_pose      : best=%.5f ms  mean=%.5f ms\n",
                  RefBest, RefTotal / TimingIters);
      std::printf("  PoseSolver, fixed %2d iterations : best=%.5f ms  mean=%.5f ms  (%.1fx)\n",
                  PoseSolver::kDefaultIterations, OurBest, OurTotal / TimingIters,
                  OurTotal > 0.0 ? RefTotal / OurTotal : 0.0);
      std::printf("  PoseSolver, early exit %.0e    : best=%.5f ms  mean=%.5f ms  (%.1fx)"
                  "   [%d + %d iterations used]\n",
                  EarlyEst.GetConvergenceTol(), EarlyBest, EarlyTotal / TimingIters,
                  EarlyTotal > 0.0 ? RefTotal / EarlyTotal : 0.0,
                  EarlyPair.Solution1.Iterations, EarlyPair.Solution2.Iterations);
    }

    TeardownTagFamily(&tf, "tag36h11");
  }

  // ---------------- EstimatePoses: threaded batch path ----------------
  // EstimatePoses output must be bit-identical to serial Estimate() at any thread count.
  bool BatchOk = true;
  {
    // Reuse a spread of the synthetic sweep as a multi-tag frame.
    std::vector<SynthCase> Cases;
    for (double d : {0.4, 0.8, 1.5, 3.0}) {
      for (double Tilt : {0.0, 20.0, 50.0}) {
        for (double Spin : {0.0, 30.0, 60.0}) {
          SynthCase c = MakeSynthCase(Intr, TagSize, d, Tilt * kPi / 180.0,
                                      Spin * kPi / 180.0, 0.1 * d, -0.05 * d, "batch");
          if (c.ok) Cases.push_back(c);
        }
      }
    }

    std::vector<vkat::Detection> Detections(Cases.size());
    for (size_t i = 0; i < Cases.size(); ++i) {
      Detections[i].Id = static_cast<int>(i);
      for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) Detections[i].H[a * 3 + b] = Cases[i].H[a][b];
      for (int k = 0; k < 4; ++k) {
        Detections[i].p[k][0] = Cases[i].Corners[k][0];
        Detections[i].p[k][1] = Cases[i].Corners[k][1];
      }
    }

    // Serial reference: single-detection path, default tolerance, single-threaded.
    const PoseSolver SerialEst(Intr, TagSize);
    std::vector<TagPose> Serial(Cases.size());
    for (size_t i = 0; i < Cases.size(); ++i) {
      Serial[i] = SerialEst.Estimate(Cases[i].Corners, Cases[i].H);
    }

    for (uint32_t Threads : {1u, 2u, 4u, 8u}) {
      const vkat::PoseEstimator Batched(Intr, TagSize);
      vkat::WorkerPool Pool(Threads);
      std::vector<vkat::TagPoseEstimate> Estimates;
      vkat::EstimatePoses(Batched, Pool, Detections, Estimates);
      std::vector<TagPose> Out;
      for (const vkat::TagPoseEstimate &e : Estimates) Out.push_back(e.BestPose);
      if (Out.size() != Cases.size()) {
        std::printf("  EstimatePoses(threads=%u): size %zu != %zu  FAIL\n", Threads, Out.size(),
                    Cases.size());
        BatchOk = false;
        continue;
      }
      int Mismatches = 0;
      for (size_t i = 0; i < Cases.size(); ++i) {
        if (Out[i].Valid != Serial[i].Valid) {
          ++Mismatches;
          continue;
        }
        if (!Out[i].Valid) continue;
        // Bit-identical is required: both sides run the same code on the same input.
        bool Same = (Out[i].Error == Serial[i].Error);
        for (int a = 0; a < 3 && Same; ++a) {
          if (Out[i].t[a] != Serial[i].t[a]) Same = false;
          for (int b = 0; b < 3 && Same; ++b) {
            if (Out[i].R[a][b] != Serial[i].R[a][b]) Same = false;
          }
        }
        if (!Same) ++Mismatches;
      }
      std::printf("  EstimatePoses(threads=%u, %zu tags, pool=%u): %s\n", Threads, Cases.size(),
                  Pool.GetThreads(), Mismatches == 0 ? "bit-identical to serial" : "MISMATCH");
      if (Mismatches != 0) BatchOk = false;
    }
  }
  std::printf("\n");

  // ---------------- early exit ----------------
  // The early exit is not part of the libapriltag port; it is checked against the fixed-iteration solver and synthetic ground truth.
  bool EarlyOk = true;
  {
    const PoseSolver Exact(Intr, TagSize, 0.0);  // fixed 50 steps

    // Ground-truth accuracy of the fixed-iteration solver, the bar the early exit must not fall below.
    double BaseTruthRot = 0.0, BaseTruthDt = 0.0;

    struct Row {
      double Tol;
      double RotVsFixed, DtVsFixed;
      double TruthRot, TruthDt;
      long Iters;
      int MaxIters, PickFlips, Capped;
      double ms;  // wall clock over the whole case set, best of a few passes
    };
    std::vector<Row> Rows;
    const double Tols[] = {0.0, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4};

    const double Dists2[] = {0.3, 0.6, 1.0, 2.0, 3.5, 5.0};
    const double Tilts2[] = {0.0, 5.0, 15.0, 30.0, 45.0, 60.0, 75.0};
    const double Spins2[] = {0.0, 17.0, 45.0, 73.0, 90.0};

    std::vector<SynthCase> Cases;
    for (double d : Dists2)
      for (double tl : Tilts2)
        for (double sp : Spins2) {
          char Label[160];
          std::snprintf(Label, sizeof(Label), "d=%.2f tilt=%.0f spin=%.0f", d, tl, sp);
          SynthCase c = MakeSynthCase(Intr, TagSize, d, tl * kPi / 180.0, sp * kPi / 180.0,
                                      0.1 * d, -0.05 * d, Label);
          if (c.ok) Cases.push_back(c);
        }

    // Fixed-iteration reference results, computed once.
    std::vector<TagPose> Ref(Cases.size());
    std::vector<bool> RefPick2(Cases.size(), false);
    for (size_t i = 0; i < Cases.size(); ++i) {
      Ref[i] = Exact.Estimate(Cases[i].Corners, Cases[i].H);
      const TagPosePair b = Exact.EstimateBoth(Cases[i].Corners, Cases[i].H);
      RefPick2[i] = b.Solution2.Valid && b.Solution2.Error < b.Solution1.Error;
      if (!Ref[i].Valid) continue;
      const double tn = std::max(Norm3(Cases[i].TruthT), 1e-300);
      double d3[3];
      for (int a = 0; a < 3; ++a) d3[a] = Ref[i].t[a] - Cases[i].TruthT[a];
      BaseTruthRot = std::max(BaseTruthRot, RotationAngleDeg(Ref[i].R, Cases[i].TruthR));
      BaseTruthDt = std::max(BaseTruthDt, Norm3(d3) / tn);
    }

    for (double Tol : Tols) {
      const PoseSolver EstT(Intr, TagSize, Tol);
      Row r{Tol, 0, 0, 0, 0, 0, 0, 0, 0, 0.0};
      // Wall clock over the whole case set (iteration count alone ignores fixed overhead).
      {
        double BestMs = 1e30, Sink = 0.0;
        for (int Pass = 0; Pass < 5; ++Pass) {
          const double t0 = NowMs();
          for (const SynthCase &c : Cases) {
            const TagPose p = EstT.Estimate(c.Corners, c.H);
            Sink += p.t[2] + p.Error;
          }
          const double dt = NowMs() - t0;
          if (dt < BestMs) BestMs = dt;
        }
        if (!std::isfinite(Sink)) return 1;
        r.ms = BestMs;
      }
      for (size_t i = 0; i < Cases.size(); ++i) {
        const TagPose p = EstT.Estimate(Cases[i].Corners, Cases[i].H);
        if (!p.Valid || !Ref[i].Valid) {
          if (p.Valid != Ref[i].Valid) EarlyOk = false;
          continue;
        }
        r.RotVsFixed = std::max(r.RotVsFixed, RotationAngleDeg(p.R, Ref[i].R));
        double dd[3];
        for (int a = 0; a < 3; ++a) dd[a] = p.t[a] - Ref[i].t[a];
        r.DtVsFixed = std::max(r.DtVsFixed, Norm3(dd) / std::max(Norm3(Ref[i].t), 1e-300));

        const double tn = std::max(Norm3(Cases[i].TruthT), 1e-300);
        double d3[3];
        for (int a = 0; a < 3; ++a) d3[a] = p.t[a] - Cases[i].TruthT[a];
        r.TruthRot = std::max(r.TruthRot, RotationAngleDeg(p.R, Cases[i].TruthR));
        r.TruthDt = std::max(r.TruthDt, Norm3(d3) / tn);

        const TagPosePair b = EstT.EstimateBoth(Cases[i].Corners, Cases[i].H);
        r.Iters += b.Solution1.Iterations + b.Solution2.Iterations;
        r.MaxIters = std::max(r.MaxIters, b.Solution1.Iterations);
        r.MaxIters = std::max(r.MaxIters, b.Solution2.Iterations);
        if (b.Solution1.Iterations >= PoseSolver::kDefaultIterations) ++r.Capped;
        const bool Pick2 = b.Solution2.Valid && b.Solution2.Error < b.Solution1.Error;
        if (Pick2 != RefPick2[i]) ++r.PickFlips;
      }
      Rows.push_back(r);
    }

    std::printf("Early exit tolerance sweep over %zu synthetic cases\n", Cases.size());
    std::printf("  fixed-iteration accuracy vs ground truth: rot<=%.6f deg, |dt|/|t|<=%.3e\n",
                BaseTruthRot, BaseTruthDt);
    std::printf("  %-9s %-12s %-11s %-13s %-11s %-8s %-7s %-7s %s\n", "tol", "rot_vs_fix",
                "dt_vs_fix", "truth_rot", "truth_dt", "iters", "worst", "capped", "ms/set");
    const long BaseIters = Rows.empty() ? 0 : Rows[0].Iters;
    for (const Row &r : Rows) {
      char Tolbuf[16];
      if (r.Tol == 0.0) {
        std::snprintf(Tolbuf, sizeof(Tolbuf), "off");
      } else {
        std::snprintf(Tolbuf, sizeof(Tolbuf), "%.0e", r.Tol);
      }
      std::printf("  %-9s %-12.3e %-11.3e %-13.6f %-11.3e %-8ld %-7d %-7d %.3f\n", Tolbuf,
                  r.RotVsFixed, r.DtVsFixed, r.TruthRot, r.TruthDt, r.Iters, r.MaxIters,
                  r.Capped, r.ms);
    }
    if (BaseIters > 0) {
      std::printf("  iterations saved vs off:");
      for (const Row &r : Rows) {
        if (r.Tol == 0.0) continue;
        std::printf("  %.0e:%.0f%%", r.Tol, 100.0 * (1.0 - double(r.Iters) / double(BaseIters)));
      }
      std::printf("\n");
    }
    const double BaseMs = Rows.empty() ? 0.0 : Rows[0].ms;
    if (BaseMs > 0.0) {
      std::printf("  WALL CLOCK saved vs off:");
      for (const Row &r : Rows) {
        if (r.Tol == 0.0) continue;
        std::printf("  %.0e:%.0f%%", r.Tol, 100.0 * (1.0 - r.ms / BaseMs));
      }
      std::printf("   (iterations are only a proxy; this is the real figure)\n");
    }

    // Gate on the DEFAULT tolerance only: accuracy against ground truth must not regress, the deviation from the fixed solver
    // must stay an order of magnitude below the input's accuracy limit, and it must scale with the tolerance.
    for (const Row &r : Rows) {
      if (r.Tol != PoseSolver::kDefaultConvergenceTol) continue;
      const bool TruthNotWorse = r.TruthRot <= BaseTruthRot + 1e-9 &&
                                   r.TruthDt <= BaseTruthDt * (1.0 + 1e-6) + 1e-12;
      const bool FarBelowAccuracyLimit =
          r.RotVsFixed < BaseTruthRot * 0.1 && r.DtVsFixed < BaseTruthDt * 0.1;
      // Translation deviation is relative, in the tolerance's units: expect a small multiple of it.
      const bool ConsistentWithTol = r.DtVsFixed < r.Tol * 100.0;
      EarlyOk = EarlyOk && TruthNotWorse && FarBelowAccuracyLimit &&
                 ConsistentWithTol && r.PickFlips == 0;
      std::printf("  default tol %.0e: truth_not_worse=%d far_below_limit=%d "
                  "consistent_with_tol=%d pick_flips=%d\n",
                  r.Tol, TruthNotWorse ? 1 : 0, FarBelowAccuracyLimit ? 1 : 0,
                  ConsistentWithTol ? 1 : 0, r.PickFlips);
    }
  }
  std::printf("\n");

  // ---------------- verdict ----------------
  // L1 has a looser translation bound (upstream computes it with sqrtf, this code with sqrt); the rotation bound is
  // shared.
  // Object-space error is compared in absolute terms; relative agreement only over cases clearing kErrFloor.
  auto LevelOk = [](const Worst &w, double MaxRotDeg, double MaxDtRel) {
    return w.ValidityMismatches == 0 && w.RotDeg < MaxRotDeg && w.dt_rel < MaxDtRel &&
           w.ErrAbs < 1e-12 && w.ErrRel < 1e-9;
  };
  constexpr double kMaxRotDeg = 1e-4;
  constexpr double kMaxDtRelSeed = 1e-5;  // sqrtf upstream, sqrt here
  constexpr double kMaxDtRelRefined = 1e-7;

  auto SetOk = [&](const LadderStats &st, const char *pWhat, bool RequireL3) {
    bool ok = LevelOk(st.l1, kMaxRotDeg, kMaxDtRelSeed) &&
              LevelOk(st.l2, kMaxRotDeg, kMaxDtRelRefined) &&
              LevelOk(st.l4, kMaxRotDeg, kMaxDtRelRefined);
    // L3 exercises fix_pose_ambiguities; its validity mismatches are reported but not gated.
    if (RequireL3) {
      ok = ok && st.l3.RotDeg < kMaxRotDeg && st.l3.dt_rel < kMaxDtRelRefined &&
           st.l3.ErrAbs < 1e-12 && st.l3.ErrRel < 1e-9;
    }
    // Every branch disagreement must be a numerical tie.
    ok = ok && (st.BranchDisagreements == st.BranchDisagreementsTied);
    std::printf("  %-22s %s\n", pWhat, ok ? "PASS" : "FAIL");
    return ok;
  };

  std::printf("VERDICT\n");
  bool AllOk = SetOk(Synth, "synthetic sweep", true);
  AllOk = SetOk(Degen, "degenerate geometry", true) && AllOk;
  std::printf("  %-22s %s\n", "EstimatePoses batch", BatchOk ? "PASS" : "FAIL");
  std::printf("  %-22s %s\n", "early exit", EarlyOk ? "PASS" : "FAIL");
  AllOk = AllOk && BatchOk && EarlyOk;
  std::printf("  thresholds: rot < %.0e deg, |dt|/|t| < %.0e (seed %.0e), "
              "err_abs < 1e-12, err_rel < 1e-9\n",
              kMaxRotDeg, kMaxDtRelRefined, kMaxDtRelSeed);
  return AllOk ? 0 : 1;
}

// Calls Run() and reports any exception; returns 1 in that case, otherwise what Run() returns.
// Argc: the number of command line arguments.
// pArgv: the command line.
int main(int Argc, char **pArgv) {
  try {
    return Run(Argc, pArgv);
  } catch (const std::exception &e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
