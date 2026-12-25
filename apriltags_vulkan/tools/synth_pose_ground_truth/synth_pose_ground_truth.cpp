// Ground-truths the libapriltag-vs-vkapriltag pose delta: renders a tag at a chosen 6-DoF pose into a synthetic frame,
// runs both end-to-end pipelines (as validate_pose_e2e does) and compares each against the known pose and against each other.
#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <stdexcept>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "vkapriltag/PoseEstimator.h"
#include "vkapriltag/TagDecoder.h"
#include "vkapriltag/apriltag_family.h"
#include "upstream/UpstreamAdapter.h"
#include "vkapriltag/gpu/GpuDetector.h"
#include "vkapriltag/gpu/QuadDecode.h"
#include "vkapriltag/vk/Context.h"

#include <opencv2/opencv.hpp>
// OpenCV 5 moved getPerspectiveTransform() into a geometry module; include it only where it exists.
#if __has_include(<opencv2/geometry.hpp>)
#include <opencv2/geometry.hpp>
#endif

extern "C" {
#include "apriltag.h"
#include "apriltag_pose.h"
#include "common/matd.h"
}

namespace {

using vkat::CameraIntrinsics;
using vkat::PoseEstimator;
using vkat::TagPose;

constexpr double kPi = 3.14159265358979323846;

// Returns the length of a vector.
// v: three components.
double Norm3(const double v[3]) {
  return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
}

// Returns the angle in degrees between two rotations; stable near identity. Copied from validate_pose.cpp and
// validate_pose_e2e.cpp.
// A: one rotation matrix.
// B: the other rotation matrix.
double RotationAngleDeg(const double A[3][3], const double B[3][3]) {
  double D[3][3];
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      double s = 0.0;
      for (int k = 0; k < 3; ++k) s += A[k][i] * B[k][j];
      D[i][j] = s;
    }
  }
  const double ax = D[2][1] - D[1][2];
  const double ay = D[0][2] - D[2][0];
  const double az = D[1][0] - D[0][1];
  const double SinScaled = std::sqrt(ax * ax + ay * ay + az * az) * 0.5;
  const double CosScaled = (D[0][0] + D[1][1] + D[2][2] - 1.0) * 0.5;
  return std::atan2(SinScaled, CosScaled) * 180.0 / kPi;
}

// Builds the rotation matrix about the y axis.
// a: the angle in radians.
// Out: receives the matrix.
void RotY(double a, double Out[3][3]) {
  const double c = std::cos(a), s = std::sin(a);
  const double m[3][3] = {{c, 0, s}, {0, 1, 0}, {-s, 0, c}};
  std::memcpy(Out, m, sizeof(m));
}

// Builds the rotation matrix about the z axis.
// a: the angle in radians.
// Out: receives the matrix.
void RotZ(double a, double Out[3][3]) {
  const double c = std::cos(a), s = std::sin(a);
  const double m[3][3] = {{c, -s, 0}, {s, c, 0}, {0, 0, 1}};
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

// --- canonical tag bitmap, built from the family's own data -------------

// Returns a tag as a greyscale bitmap of solid cells, TotalWidth cells square (border ring, data cells, quiet zone),
// built from the family's own data. Quiet zone and "1" bits are white (255), border ring and "0" bits black (0);
// ReversedBorder is not handled.
// tf: the tag family.
// Id: the tag's id.
// CellPx: pixels per cell.
// pBorderStartPx: receives the border square's left and top edge in pixels.
// pBorderWidthPx: receives the border square's side in pixels.
cv::Mat RenderTagBitmap(const vkat::Family *tf, uint32_t Id, int CellPx, int *pBorderStartPx,
                        int *pBorderWidthPx) {
  const int TotalPx = tf->TotalWidth * CellPx;
  cv::Mat Bitmap(TotalPx, TotalPx, CV_8UC1, cv::Scalar(255));  // quiet zone: white.

  const int BorderStartCell = (tf->TotalWidth - tf->WidthAtBorder) / 2;
  const int BstartPx = BorderStartCell * CellPx;
  const int BwidthPx = tf->WidthAtBorder * CellPx;
  *pBorderStartPx = BstartPx;
  *pBorderWidthPx = BwidthPx;

  // Solid black border ring; "1" data-bit cells punch white squares into it.
  cv::rectangle(Bitmap, cv::Rect(BstartPx, BstartPx, BwidthPx, BwidthPx), cv::Scalar(0),
                cv::FILLED);

  const uint64_t Code = tf->pCodes[Id];
  for (uint32_t i = 0; i < tf->NumBits; ++i) {
    const bool One = (Code & (uint64_t(1) << (tf->NumBits - i - 1))) != 0;
    if (!One) continue;  // "0" bits stay black (the border-ring fill above).
    const int cx = BstartPx + static_cast<int>(tf->pBitX[i]) * CellPx;
    const int cy = BstartPx + static_cast<int>(tf->pBitY[i]) * CellPx;
    cv::rectangle(Bitmap, cv::Rect(cx, cy, CellPx, CellPx), cv::Scalar(255), cv::FILLED);
  }
  return Bitmap;
}

// --- ground-truth pose + projected border-square corners -----------------

struct SynthCase {
  double TruthR[3][3];
  double TruthT[3];
  // Border-square corners in image pixels, ordered (-1,1),(1,1),(1,-1),(-1,-1) in the tag's object frame,
  // the order a detector's p[] uses.
  double Corners[4][2];
  double PxSize = 0.0;  // mean edge length of the four corners, in pixels
  bool ok = false;
};

// Returns the true pose and projected border corners of a case. ok stays false if a corner is behind the camera or
// outside the frame.
// Intr: the camera intrinsics.
// TagSize: the side of the border square in metres.
// Dist: the distance along the optical axis in metres.
// Tilt: rotation about the y axis in radians.
// Spin: rotation about the z axis in radians, applied before Tilt.
// OffX: the tag centre's x offset in metres.
// OffY: the tag centre's y offset in metres.
// Width: the frame width in pixels.
// Height: the frame height in pixels.
SynthCase MakeSynthCase(const CameraIntrinsics &Intr, double TagSize, double Dist, double Tilt,
                        double Spin, double OffX, double OffY, int Width, int Height) {
  SynthCase c;
  double Ry[3][3], Rz[3][3];
  RotY(Tilt, Ry);
  RotZ(Spin, Rz);
  Mul33(Ry, Rz, c.TruthR);
  c.TruthT[0] = OffX;
  c.TruthT[1] = OffY;
  c.TruthT[2] = Dist;

  const double s = TagSize / 2.0;
  const double Obj[4][3] = {{-s, s, 0}, {s, s, 0}, {s, -s, 0}, {-s, -s, 0}};
  for (int i = 0; i < 4; ++i) {
    double Cam[3];
    for (int a = 0; a < 3; ++a) {
      Cam[a] = c.TruthR[a][0] * Obj[i][0] + c.TruthR[a][1] * Obj[i][1] +
               c.TruthR[a][2] * Obj[i][2] + c.TruthT[a];
    }
    if (!(Cam[2] > 1e-6)) return c;  // behind or on the camera plane
    c.Corners[i][0] = Intr.fx * Cam[0] / Cam[2] + Intr.cx;
    c.Corners[i][1] = Intr.fy * Cam[1] / Cam[2] + Intr.cy;
    // Reject anything falling even partly outside the frame.
    if (c.Corners[i][0] < 0 || c.Corners[i][0] >= Width || c.Corners[i][1] < 0 ||
        c.Corners[i][1] >= Height) {
      return c;
    }
  }
  double Sum = 0.0;
  for (int i = 0; i < 4; ++i) {
    const double dx = c.Corners[(i + 1) % 4][0] - c.Corners[i][0];
    const double dy = c.Corners[(i + 1) % 4][1] - c.Corners[i][1];
    Sum += std::sqrt(dx * dx + dy * dy);
  }
  c.PxSize = Sum / 4.0;
  c.ok = true;
  return c;
}

// Scales the frame's dynamic range about mid-grey (--contrast); 1 leaves the full black/white swing.
double g_Contrast = 1.0;

// Returns a synthetic 8-bit camera frame: the tag bitmap warped onto its corners over a flat background, with contrast
// scaled by g_Contrast, then blurred and given noise.
// Bitmap: the tag from RenderTagBitmap().
// BorderStartPx: the border square's left and top edge in the bitmap.
// BorderWidthPx: the border square's side in the bitmap.
// CornersImage: where the border corners go, in frame pixels, in SynthCase order.
// Width: the frame width in pixels.
// Height: the frame height in pixels.
// BlurSigma: the Gaussian blur's sigma in pixels; 0 for none.
// NoiseSigma: the noise's standard deviation in grey levels; 0 for none.
// Background: the grey level outside the tag.
cv::Mat RenderFrame(const cv::Mat &Bitmap, int BorderStartPx, int BorderWidthPx,
                    const double CornersImage[4][2], int Width, int Height, double BlurSigma,
                    double NoiseSigma, uint8_t Background) {
  // Bitmap-space corners of the border square in the same order as CornersImage.
  // Object +y maps to increasing pixel row, so obj (-1,+1) is the larger-y (bottom) bitmap corner.
  const cv::Point2f Src[4] = {
      {static_cast<float>(BorderStartPx),
       static_cast<float>(BorderStartPx + BorderWidthPx)},
      {static_cast<float>(BorderStartPx + BorderWidthPx),
       static_cast<float>(BorderStartPx + BorderWidthPx)},
      {static_cast<float>(BorderStartPx + BorderWidthPx), static_cast<float>(BorderStartPx)},
      {static_cast<float>(BorderStartPx), static_cast<float>(BorderStartPx)}};
  cv::Point2f Dst[4];
  for (int i = 0; i < 4; ++i) {
    Dst[i] = {static_cast<float>(CornersImage[i][0]), static_cast<float>(CornersImage[i][1])};
  }
  const cv::Mat H = cv::getPerspectiveTransform(Src, Dst);

  cv::Mat Frame(Height, Width, CV_8UC1, cv::Scalar(Background));
  // BORDER_TRANSPARENT leaves the pre-filled flat background outside the tag's plane.
  cv::warpPerspective(Bitmap, Frame, H, Frame.size(), cv::INTER_AREA, cv::BORDER_TRANSPARENT);

  if (g_Contrast != 1.0) Frame.convertTo(Frame, CV_8UC1, g_Contrast, 128.0 * (1.0 - g_Contrast));

  // Blur and read noise, so corner estimates are sub-pixel as on a real camera.
  if (BlurSigma > 0.0) cv::GaussianBlur(Frame, Frame, cv::Size(0, 0), BlurSigma);
  if (NoiseSigma > 0.0) {
    cv::Mat Noise(Frame.size(), CV_32F);
    cv::randn(Noise, 0.0, NoiseSigma);
    cv::Mat FrameF;
    Frame.convertTo(FrameF, CV_32F);
    FrameF += Noise;
    FrameF.convertTo(Frame, CV_8UC1);
  }
  return Frame;
}

// --- one side's pose + corners, for one case -----------------------------

struct SideResult {
  bool Decoded = false;  // this side found exactly the tag id under test
  bool PoseValid = false;
  double R[3][3] = {};
  double t[3] = {};
  double Corners[4][2] = {};
};

struct CaseResult {
  bool BothDecoded = false;
  double PxSize = 0.0;
  double LibRotVsTruth = 0.0, LibDtRelVsTruth = 0.0, LibCornerRms = 0.0;
  double VkRotVsTruth = 0.0, VkDtRelVsTruth = 0.0, VkCornerRms = 0.0;
  double MutualRot = 0.0, MutualDtRel = 0.0;
};

// Returns the root mean square distance between corresponding corners.
// a: four corners in pixels.
// b: four corners in pixels, in the same order.
double CornerRms(const double a[4][2], const double b[4][2]) {
  double sq = 0.0;
  for (int c = 0; c < 4; ++c) {
    const double dx = a[c][0] - b[c][0];
    const double dy = a[c][1] - b[c][1];
    sq += dx * dx + dy * dy;
  }
  return std::sqrt(sq / 4.0);
}

struct Stat3 {
  double Mean = 0.0, Median = 0.0, Worst = 0.0;
  int n = 0;
};

// Returns the mean, median (the upper one of two), largest value and count; all 0 if there are no values.
// v: the values, in any order.
Stat3 Summarise(std::vector<double> v) {
  Stat3 s;
  s.n = static_cast<int>(v.size());
  if (v.empty()) return s;
  std::sort(v.begin(), v.end());
  double Sum = 0.0;
  for (double x : v) Sum += x;
  s.Mean = Sum / v.size();
  s.Median = v[v.size() / 2];
  s.Worst = v.back();
  return s;
}

}  // namespace

// Sweeps the synthetic cases through both pipelines, prints the errors and checks them. Returns 0 if all checks pass
// and 1 otherwise; throws on failure.
// Argc: the number of command line arguments.
// pArgv: --width, --height, --tagsize, --blur-sigma, --noise-sigma, --contrast, --dump-dir, --csv and --refine-edges.
int Run(int Argc, char **pArgv) {
  bool RefineQuadEdges = false;  // enables RefineQuadEdges on both detectors
  // Fixed seed so cv::randn() output, and hence the CI gate, is reproducible.
  cv::theRNG() = cv::RNG(0x5eed);

  std::string FamilyName = "tag36h11";
  int Width = 1280, Height = 800;
  double TagSize = 0.1651;
  double BlurSigma = 0.7, NoiseSigma = 3.0;
  std::string DumpDir, CsvPath;
  std::vector<uint32_t> Decimations = {1, 2};
  std::vector<uint32_t> Ids = {0, 5};

  for (int i = 1; i < Argc; ++i) {
    std::string Arg = pArgv[i];
    auto Next = [&](const char *pName) -> std::string {
      if (i + 1 >= Argc) throw std::runtime_error(std::string("missing value for ") + pName);
      return pArgv[++i];
    };
    if (Arg == "--width") Width = std::stoi(Next("--width"));
    else if (Arg == "--height") Height = std::stoi(Next("--height"));
    else if (Arg == "--tagsize") TagSize = std::stod(Next("--tagsize"));
    else if (Arg == "--blur-sigma") BlurSigma = std::stod(Next("--blur-sigma"));
    else if (Arg == "--noise-sigma") NoiseSigma = std::stod(Next("--noise-sigma"));
    else if (Arg == "--contrast") g_Contrast = std::stod(Next("--contrast"));
    else if (Arg == "--dump-dir") DumpDir = Next("--dump-dir");
    else if (Arg == "--csv") CsvPath = Next("--csv");
    else if (Arg == "--refine-edges") RefineQuadEdges = true;
    else {
      std::cerr << "Unknown argument: " << Arg << std::endl;
      return 1;
    }
  }
  if (!DumpDir.empty()) std::filesystem::create_directories(DumpDir);
  // Per-case results: case,decimation,id,TargetPx,tilt,spin,offset,PxSize,lib_decoded,vk_decoded,
  // lib_rot_err,vk_rot_err,MutualRot (errors in degrees, -1 when unavailable).
  std::FILE *pCsv = CsvPath.empty() ? nullptr : std::fopen(CsvPath.c_str(), "w");
  if (pCsv != nullptr) {
    std::fprintf(pCsv, "case,decimation,id,target_px,tilt_deg,spin_deg,off_frac,px_size,lib_decoded,vk_decoded,lib_rot_err,vk_rot_err,mutual_rot\n");
  }

  CameraIntrinsics Intr{static_cast<double>(Width), static_cast<double>(Width), Width / 2.0,
                        Height / 2.0};

  const vkat::Family *tf = nullptr;
  if (!SetupTagFamily(&tf, FamilyName.c_str())) {
    std::cerr << "Failed to set up family '" << FamilyName << "'" << std::endl;
    return 1;
  }

  // Sweep of target pixel sizes; tilt/spin add foreshortening and in-plane rotation.
  // dist is solved from the target size at tilt=0.
  const double TargetPxSizes[] = {15, 20, 30, 50, 80, 150};
  const double TiltsDeg[] = {0.0, 20.0, 40.0, 60.0};
  const double SpinsDeg[] = {0.0, 30.0, 60.0, 90.0};
  const double OffFracs[] = {0.0, 0.3};

  std::printf("Synthetic ground-truth sweep: %dx%d, tagsize=%.4f m, family=%s\n", Width, Height,
              TagSize, FamilyName.c_str());
  std::printf("blur_sigma=%.2f noise_sigma=%.2f, ids=", BlurSigma, NoiseSigma);
  for (uint32_t Id : Ids) std::printf("%u ", Id);
  std::printf("\n============================================================\n");

  // Bucketed by truth pixel size.
  struct Bucket {
    std::string Label;
    double lo, hi;
    std::vector<double> LibRot, VkRot, LibDt, vk_dt, LibCrms, VkCrms, MutualRot, MutualDt;
    int LibMissed = 0, VkMissed = 0, BothOk = 0;
  };
  std::vector<Bucket> Buckets = {
      {"<20px", 0, 20, {}, {}, {}, {}, {}, {}, {}, {}},
      {"20-40px", 20, 40, {}, {}, {}, {}, {}, {}, {}, {}},
      {"40-70px", 40, 70, {}, {}, {}, {}, {}, {}, {}, {}},
      {"70-120px", 70, 120, {}, {}, {}, {}, {}, {}, {}, {}},
      {">=120px", 120, 1e18, {}, {}, {}, {}, {}, {}, {}, {}},
  };
  auto BucketFor = [&](double px) -> Bucket & {
    for (auto &b : Buckets) {
      if (px >= b.lo && px < b.hi) return b;
    }
    return Buckets.back();
  };

  int CaseIndex = 0;
  for (uint32_t Decimation : Decimations) {
    vkat::DetectorConfig Config;
    Config.Width = static_cast<uint32_t>(Width);
    Config.Height = static_cast<uint32_t>(Height);
    Config.Decimation = Decimation;
    Config.TagWidth = static_cast<uint32_t>(tf->WidthAtBorder);
    Config.ReversedBorder = tf->ReversedBorder;
    Config.NormalBorder = !tf->ReversedBorder;

    vkat::vk::Context Ctx;
    vkat::GpuDetector Detector(Ctx, Config);
    vkat::QuadDecode QuadDecoder(Config);

    vkat::TagDecoderConfig DecoderConfig;
    DecoderConfig.pFamilies = {tf};
    DecoderConfig.RefineQuadEdges = RefineQuadEdges;
    vkat::TagDecoder DecodeStage(DecoderConfig, Decimation);

    apriltag_family_t *pUpFamily = upstream::CreateFamily(FamilyName.c_str());
    apriltag_detector_t *td_ref = apriltag_detector_create();
    apriltag_detector_add_family(td_ref, pUpFamily);
    td_ref->quad_decimate = static_cast<float>(Decimation);
    td_ref->nthreads = 1;
    td_ref->refine_edges = RefineQuadEdges;

    const PoseEstimator Est(Intr, TagSize);

    for (uint32_t Id : Ids) {
      // Render the canonical bitmap once per id at 32px/cell so warpPerspective's INTER_AREA always minifies.
      int BorderStartPx = 0, BorderWidthPx = 0;
      const cv::Mat Bitmap = RenderTagBitmap(tf, Id, 32, &BorderStartPx, &BorderWidthPx);

      for (double TargetPx : TargetPxSizes) {
        const double Dist = TagSize * Intr.fx / TargetPx;
        for (double TiltDeg : TiltsDeg) {
          for (double SpinDeg : SpinsDeg) {
            for (double OffFrac : OffFracs) {
              const SynthCase sc =
                  MakeSynthCase(Intr, TagSize, Dist, TiltDeg * kPi / 180.0, SpinDeg * kPi / 180.0,
                               OffFrac * Dist, -OffFrac * Dist * 0.5, Width, Height);
              if (!sc.ok) continue;
              ++CaseIndex;

              const cv::Mat Frame = RenderFrame(Bitmap, BorderStartPx, BorderWidthPx,
                                                sc.Corners, Width, Height, BlurSigma, NoiseSigma,
                                                200);
              if (!DumpDir.empty()) {
                char Name[256];
                std::snprintf(Name, sizeof(Name), "%s/case_%04d_d%u_id%u_px%.0f_t%.0f_s%.0f.png",
                              DumpDir.c_str(), CaseIndex, Decimation, Id, TargetPx, TiltDeg,
                              SpinDeg);
                cv::imwrite(Name, Frame);
              }

              // ---------------- vkapriltag: detect + pose ----------------
              SideResult vk;
              Detector.Detect(Frame.data);
              std::vector<vkat::DetectedQuad> Quads =
                  QuadDecoder.Decode(Detector.LastLineFitPoints);
              const vkat::DetectionList &Ours =
                  DecodeStage.Decode(Quads, Frame.data, Width, Height, Config.ReversedBorder);
              for (const vkat::Detection &Det : Ours) {
                if (Det.Id != static_cast<int>(Id)) continue;
                double H[3][3], Corners[4][2];
                for (int a = 0; a < 3; ++a)
                  for (int b = 0; b < 3; ++b) H[a][b] = Det.H[a * 3 + b];
                for (int c = 0; c < 4; ++c) {
                  Corners[c][0] = Det.p[c][0];
                  Corners[c][1] = Det.p[c][1];
                }
                const TagPose tp = Est.Estimate(Corners, H);
                vk.Decoded = true;
                vk.PoseValid = tp.Valid;
                for (int c = 0; c < 4; ++c) {
                  vk.Corners[c][0] = Corners[c][0];
                  vk.Corners[c][1] = Corners[c][1];
                }
                if (tp.Valid) {
                  for (int a = 0; a < 3; ++a) {
                    vk.t[a] = tp.t[a];
                    for (int b = 0; b < 3; ++b) vk.R[a][b] = tp.R[a][b];
                  }
                }
                break;
              }

              // ---------------- libapriltag: detect + pose ----------------
              SideResult Lib;
              image_u8_t Im{static_cast<int32_t>(Width), static_cast<int32_t>(Height),
                            static_cast<int32_t>(Width), Frame.data};
              zarray_t *pRef = apriltag_detector_detect(td_ref, &Im);
              for (int i = 0; i < zarray_size(pRef); ++i) {
                apriltag_detection_t *pDetection = nullptr;
                zarray_get(pRef, i, &pDetection);
                if (pDetection == nullptr || pDetection->H == nullptr || pDetection->id != static_cast<int>(Id))
                  continue;
                apriltag_detection_info_t Info{pDetection, TagSize, Intr.fx, Intr.fy, Intr.cx, Intr.cy};
                apriltag_pose_t Pose{};
                estimate_tag_pose(&Info, &Pose);
                Lib.Decoded = true;
                Lib.PoseValid = (Pose.R != nullptr && Pose.t != nullptr);
                for (int c = 0; c < 4; ++c) {
                  Lib.Corners[c][0] = pDetection->p[c][0];
                  Lib.Corners[c][1] = pDetection->p[c][1];
                }
                if (Lib.PoseValid) {
                  for (int a = 0; a < 3; ++a) {
                    Lib.t[a] = MATD_EL(Pose.t, a, 0);
                    for (int b = 0; b < 3; ++b) Lib.R[a][b] = MATD_EL(Pose.R, a, b);
                  }
                }
                if (Pose.R) matd_destroy(Pose.R);
                if (Pose.t) matd_destroy(Pose.t);
                break;
              }
              apriltag_detections_destroy(pRef);

              if (pCsv != nullptr) {
                const bool LibOk = Lib.Decoded && Lib.PoseValid;
                const bool vk_ok = vk.Decoded && vk.PoseValid;
                std::fprintf(pCsv, "%d,%u,%u,%.6g,%.6g,%.6g,%.6g,%.4f,%d,%d,%.4f,%.4f,%.4f\n",
                             CaseIndex, Decimation, Id, TargetPx, TiltDeg, SpinDeg, OffFrac,
                             sc.PxSize, Lib.Decoded, vk.Decoded,
                             LibOk ? RotationAngleDeg(Lib.R, sc.TruthR) : -1.0,
                             vk_ok ? RotationAngleDeg(vk.R, sc.TruthR) : -1.0,
                             LibOk && vk_ok ? RotationAngleDeg(Lib.R, vk.R) : -1.0);
              }

              Bucket &CaseBucket = BucketFor(sc.PxSize);
              if (!Lib.Decoded) ++CaseBucket.LibMissed;
              if (!vk.Decoded) ++CaseBucket.VkMissed;
              if (Lib.Decoded && vk.Decoded && Lib.PoseValid && vk.PoseValid) {
                ++CaseBucket.BothOk;
                CaseBucket.LibRot.push_back(RotationAngleDeg(Lib.R, sc.TruthR));
                CaseBucket.VkRot.push_back(RotationAngleDeg(vk.R, sc.TruthR));
                double Dlib[3], Dvk[3];
                for (int a = 0; a < 3; ++a) {
                  Dlib[a] = Lib.t[a] - sc.TruthT[a];
                  Dvk[a] = vk.t[a] - sc.TruthT[a];
                }
                const double tn = std::max(Norm3(sc.TruthT), 1e-300);
                CaseBucket.LibDt.push_back(Norm3(Dlib) / tn);
                CaseBucket.vk_dt.push_back(Norm3(Dvk) / tn);
                CaseBucket.LibCrms.push_back(CornerRms(Lib.Corners, sc.Corners));
                CaseBucket.VkCrms.push_back(CornerRms(vk.Corners, sc.Corners));
                CaseBucket.MutualRot.push_back(RotationAngleDeg(Lib.R, vk.R));
                double dm[3];
                for (int a = 0; a < 3; ++a) dm[a] = vk.t[a] - Lib.t[a];
                const double Libn = std::max(Norm3(Lib.t), 1e-300);
                CaseBucket.MutualDt.push_back(Norm3(dm) / Libn);
              }
            }
          }
        }
      }
    }
    apriltag_detector_destroy(td_ref);
    upstream::DestroyFamily(pUpFamily, FamilyName.c_str());
  }
  if (pCsv != nullptr) std::fclose(pCsv);
  TeardownTagFamily(&tf, FamilyName.c_str());

  std::printf("%-9s %6s %8s %8s | %11s %11s %11s | %11s %11s | %10s %10s\n", "bucket", "n",
              "lib_miss", "vk_miss", "lib_rot", "vk_rot", "mutual_rot", "lib_dtrel", "vk_dtrel",
              "lib_crms", "vk_crms");
  std::printf("%-9s %6s %8s %8s | %11s %11s %11s | %11s %11s | %10s %10s\n", "", "", "", "",
              "mean/worst", "mean/worst", "mean/worst", "mean/worst", "mean/worst", "mean/worst",
              "mean/worst");
  int TotalCases = 0, TotalBothOk = 0;
  std::vector<double> AllLibRot, AllVkRot, AllMutualRot;
  std::vector<double> AllLibDt, AllVkDt, AllMutualDt;
  for (const Bucket &b : Buckets) {
    TotalCases += b.BothOk + std::max(b.LibMissed, b.VkMissed);
    TotalBothOk += b.BothOk;
    if (b.BothOk == 0) {
      std::printf("%-9s %6d %8d %8d | (no cases both sides decoded and posed)\n", b.Label.c_str(),
                  b.BothOk, b.LibMissed, b.VkMissed);
      continue;
    }
    const Stat3 lr = Summarise(b.LibRot), vr = Summarise(b.VkRot), mr = Summarise(b.MutualRot);
    const Stat3 ld = Summarise(b.LibDt), vd = Summarise(b.vk_dt);
    const Stat3 lc = Summarise(b.LibCrms), vc = Summarise(b.VkCrms);
    std::printf("%-9s %6d %8d %8d | %5.3f/%5.3f %5.3f/%5.3f %5.3f/%5.3f | %5.3f/%5.3f %5.3f/%5.3f | "
                "%4.2f/%4.2f %4.2f/%4.2f\n",
                b.Label.c_str(), b.BothOk, b.LibMissed, b.VkMissed, lr.Mean, lr.Worst, vr.Mean,
                vr.Worst, mr.Mean, mr.Worst, ld.Mean, ld.Worst, vd.Mean, vd.Worst, lc.Mean, lc.Worst,
                vc.Mean, vc.Worst);
    AllLibRot.insert(AllLibRot.end(), b.LibRot.begin(), b.LibRot.end());
    AllVkRot.insert(AllVkRot.end(), b.VkRot.begin(), b.VkRot.end());
    AllMutualRot.insert(AllMutualRot.end(), b.MutualRot.begin(), b.MutualRot.end());
    AllLibDt.insert(AllLibDt.end(), b.LibDt.begin(), b.LibDt.end());
    AllVkDt.insert(AllVkDt.end(), b.vk_dt.begin(), b.vk_dt.end());
    AllMutualDt.insert(AllMutualDt.end(), b.MutualDt.begin(), b.MutualDt.end());
  }
  std::printf("============================================================\n");
  std::printf("Cases: %d generated, %d both sides decoded and produced a valid pose\n",
              TotalCases, TotalBothOk);

  // ---------------- VERDICT ----------------
  // Named PASS/FAIL checks; non-zero exit on any failure. Thresholds gate on the mean, not the worst case,
  // since the worst mutual delta is dominated by pose-ambiguity branch flips.
  bool AllOk = true;
  if (AllLibRot.empty()) {
    std::printf("VERDICT: FAIL (no cases both sides decoded and produced a valid pose)\n");
    return 1;
  }
  const Stat3 lr = Summarise(AllLibRot), vr = Summarise(AllVkRot), mr = Summarise(AllMutualRot);
  const Stat3 ld = Summarise(AllLibDt), vd = Summarise(AllVkDt), md = Summarise(AllMutualDt);
  std::printf("Overall rotation error vs GROUND TRUTH (deg): libapriltag mean=%.4f worst=%.4f | "
              "vkapriltag mean=%.4f worst=%.4f\n",
              lr.Mean, lr.Worst, vr.Mean, vr.Worst);
  std::printf("Overall translation error vs GROUND TRUTH (rel |t|): libapriltag mean=%.4f "
              "worst=%.4f | vkapriltag mean=%.4f worst=%.4f\n",
              ld.Mean, ld.Worst, vd.Mean, vd.Worst);
  std::printf("Overall mutual rotation delta (deg, libapriltag vs vkapriltag): mean=%.4f "
              "worst=%.4f\n",
              mr.Mean, mr.Worst);
  std::printf("Overall mutual translation delta (rel |t|, libapriltag vs vkapriltag): mean=%.4f "
              "worst=%.4f\n",
              md.Mean, md.Worst);
  std::printf("Interpretation: if lib and vk error-vs-truth are close and both far below the "
              "mutual delta's worst case, the worst mutual deltas are pose-ambiguity branch "
              "flips (see validate_pose_e2e), not either side being systematically wrong.\n");

  auto Check = [&](const char *pName, bool ok, const std::string &Detail) {
    std::printf("  %-32s %s  (%s)\n", pName, ok ? "PASS" : "FAIL", Detail.c_str());
    AllOk = AllOk && ok;
  };

  std::printf("VERDICT\n");
  {
    char Text[128];
    std::snprintf(Text, sizeof(Text), "%d/%d, floor=550", TotalBothOk, TotalCases);
    Check("decode+pose rate", TotalBothOk >= 550, Text);

    std::snprintf(Text, sizeof(Text), "mean=%.4f deg, limit=8.0 deg", mr.Mean);
    Check("mutual rotation (mean)", mr.Mean <= 8.0, Text);

    std::snprintf(Text, sizeof(Text), "mean=%.4f, limit=0.01", md.Mean);
    Check("mutual translation (mean, rel |t|)", md.Mean <= 0.01, Text);

    const double Symmetry = std::fabs(vr.Mean - lr.Mean);
    std::snprintf(Text, sizeof(Text), "|%.4f - %.4f| = %.4f deg, limit=2.0 deg", vr.Mean, lr.Mean,
                 Symmetry);
    Check("lib/vk symmetry (mean rot vs truth)", Symmetry <= 2.0, Text);
  }
  std::printf("  %s\n", AllOk ? "ALL CHECKS PASS" : "AT LEAST ONE CHECK FAILED");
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
