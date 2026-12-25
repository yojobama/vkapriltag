// End-to-end pose validation: runs stock libapriltag (apriltag_detector_detect + estimate_tag_pose) and the full vkapriltag
// pipeline (GpuDetector -> QuadDecode -> TagDecoder -> PoseEstimator) independently on each image in a directory, then compares poses by tag ID.
#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <stdexcept>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <limits>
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

// Returns the geodesic angle in degrees between two rotation matrices (atan2 of the axis-angle form of D = A' * B),
// as in validate_pose.cpp.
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

// One side's pose for one tag id in a common representation, keeping both ambiguity solutions (picked and runner-up)
// so branch flips can be told apart from corner divergence.
struct PoseResult {
  int Id = 0;
  double R[3][3] = {};  // the picked solution
  double t[3] = {};
  double AltR[3][3] = {};  // the runner-up, if the ambiguity search found one
  double AltT[3] = {};
  double Err = 0.0;  // object-space error of the picked solution
  double AltErr = 0.0;
  bool HasAlt = false;
  bool PickedAlt = false;  // true when solution2 beat solution1
  double Corners[4][2] = {};
  double PxSize = 0.0;  // mean edge length in pixels: how big the tag is
  bool Valid = false;
};

// Returns the mean of the quad's four edge lengths in pixels.
// p: the four corners in pixels.
double QuadPixelSize(const double p[4][2]) {
  double Sum = 0.0;
  for (int c = 0; c < 4; ++c) {
    const double dx = p[(c + 1) % 4][0] - p[c][0];
    const double dy = p[(c + 1) % 4][1] - p[c][1];
    Sum += std::sqrt(dx * dx + dy * dy);
  }
  return Sum / 4.0;
}

// Computes the mean signed offset of corresponding corners, a minus b; a constant non-zero value indicates a
// coordinate-convention difference.
// a: four corners in pixels.
// b: four corners in pixels, in the same order.
// dx: receives the mean x offset.
// dy: receives the mean y offset.
void MeanCornerOffset(const double a[4][2], const double b[4][2], double *dx, double *dy) {
  *dx = 0.0;
  *dy = 0.0;
  for (int c = 0; c < 4; ++c) {
    *dx += a[c][0] - b[c][0];
    *dy += a[c][1] - b[c][1];
  }
  *dx /= 4.0;
  *dy /= 4.0;
}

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

struct MatchDelta {
  int Id = 0;
  double RotDeg = 0.0;
  double dt_abs = 0.0;
  double dt_rel = 0.0;
  // Same comparison against the reference's other ambiguity solution.
  double RotDegVsAlt = 0.0;
  bool BranchFlip = false;
};

struct ImageSummary {
  std::string File;
  int RefCount = 0;
  int OurCount = 0;
  int Matched = 0;
  double MeanRot = 0.0, WorstRot = 0.0;
  double MeanDtRel = 0.0, WorstDtRel = 0.0;
};

struct Stat3 {
  double Mean = 0.0, Median = 0.0, Worst = 0.0;
};

// Returns the mean, median (the upper one of two) and largest value; all 0 if there are none.
// v: the values, in any order.
Stat3 Summarise(std::vector<double> v) {
  Stat3 s;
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

// Runs both pipelines on each image and compares the poses by tag id. Returns 0, or 1 on a usage or setup
// error; may throw.
// Argc: the number of command line arguments.
// pArgv: the options of the usage message and --verbose.
int Run(int Argc, char **pArgv) {
  std::string LoadPath;
  std::string FamilyName = "tag36h11";
  uint32_t Decimation = 2;
  double TagSize = 0.1651;  // metres; matches validate_pose.cpp's default.
  // 0 means derive per image: fx = fy = image width, cx/cy = image centre.
  double FxOverride = 0.0, FyOverride = 0.0, CxOverride = -1.0, CyOverride = -1.0;
  bool Verbose = false;
  // RefineQuadEdges: libapriltag defaults to on; vkapriltag's TagDecoder supports it via --our-refine-edges.
  // Both off is the default; --ref-refine-edges alone is an asymmetric comparison; both on compares shipping configurations.
  bool RefRefineEdges = false;
  bool OurRefineEdges = false;

  for (int i = 1; i < Argc; ++i) {
    std::string Arg = pArgv[i];
    auto Next = [&](const char *pName) -> std::string {
      if (i + 1 >= Argc) throw std::runtime_error(std::string("missing value for ") + pName);
      return pArgv[++i];
    };
    if (Arg == "--data") {
      LoadPath = Next("--data");
    } else if (Arg == "--family") {
      FamilyName = Next("--family");
    } else if (Arg == "--decimation") {
      Decimation = static_cast<uint32_t>(std::max(1, std::stoi(Next("--decimation"))));
    } else if (Arg == "--tagsize") {
      TagSize = std::stod(Next("--tagsize"));
    } else if (Arg == "--fx") {
      FxOverride = std::stod(Next("--fx"));
    } else if (Arg == "--fy") {
      FyOverride = std::stod(Next("--fy"));
    } else if (Arg == "--cx") {
      CxOverride = std::stod(Next("--cx"));
    } else if (Arg == "--cy") {
      CyOverride = std::stod(Next("--cy"));
    } else if (Arg == "--verbose") {
      Verbose = true;
    } else if (Arg == "--ref-refine-edges") {
      RefRefineEdges = (std::stoi(Next("--ref-refine-edges")) != 0);
    } else if (Arg == "--our-refine-edges") {
      OurRefineEdges = (std::stoi(Next("--our-refine-edges")) != 0);
    } else {
      std::cerr << "Unknown argument: " << Arg << std::endl;
      return 1;
    }
  }

  if (LoadPath.empty()) {
    std::cerr << "Usage: apriltag_pose_e2e_validate --data <dir-or-file> [--family tag36h11] "
                 "[--decimation N] [--tagsize M] [--fx F --fy F --cx C --cy C] "
                 "[--ref-refine-edges 0|1] [--our-refine-edges 0|1]"
              << std::endl;
    return 1;
  }

  std::filesystem::path Path = LoadPath;
  std::error_code ec;
  std::vector<std::string> Files;
  if (std::filesystem::is_directory(Path, ec)) {
    for (const auto &Entry : std::filesystem::directory_iterator(Path)) {
      if (!std::filesystem::is_regular_file(Entry.path())) continue;
      cv::Mat Img = cv::imread(Entry.path().string(), cv::IMREAD_GRAYSCALE);
      if (Img.empty()) {
        std::cerr << "Skipping (failed to load): " << Entry.path().string() << std::endl;
        continue;
      }
      if (Img.cols % 2 != 0 || Img.rows % 2 != 0) {
        std::cerr << "Skipping (odd dimensions): " << Entry.path().string() << std::endl;
        continue;
      }
      Files.push_back(Entry.path().string());
    }
    std::sort(Files.begin(), Files.end());
  } else if (std::filesystem::is_regular_file(Path, ec)) {
    Files.push_back(Path.string());
  } else {
    std::cerr << "Error: " << LoadPath << " is not a valid file or directory." << std::endl;
    return 1;
  }

  std::cout << "Testing " << Files.size() << " image(s) from: " << LoadPath << std::endl;
  std::cout << "tagsize=" << TagSize << " m, decimation=" << Decimation
            << ", family=" << FamilyName << std::endl;
  std::cout << "============================================================" << std::endl;

  std::vector<ImageSummary> Summaries;
  std::vector<double> AllRotDeg, AllDtRel;
  // Rotation delta after resolving branch flips (against whichever reference minimum our side converged to).
  std::vector<double> AllRotResolved, AllCornerRms;
  int BranchFlips = 0;
  int ImagesZeroMatched = 0;
  int ImagesFailed = 0;

  for (const std::string &File : Files) {
    cv::Mat GreyImage = cv::imread(File, cv::IMREAD_GRAYSCALE);
    if (GreyImage.empty()) {
      std::cerr << "Failed to load: " << File << std::endl;
      ++ImagesFailed;
      continue;
    }
    const uint32_t Width = static_cast<uint32_t>(GreyImage.cols);
    const uint32_t Height = static_cast<uint32_t>(GreyImage.rows);

    CameraIntrinsics Intr;
    Intr.fx = FxOverride > 0.0 ? FxOverride : static_cast<double>(Width);
    Intr.fy = FyOverride > 0.0 ? FyOverride : static_cast<double>(Width);
    Intr.cx = CxOverride >= 0.0 ? CxOverride : Width / 2.0;
    Intr.cy = CyOverride >= 0.0 ? CyOverride : Height / 2.0;

    const vkat::Family *tf = nullptr;
    if (!SetupTagFamily(&tf, FamilyName.c_str())) {
      std::cerr << "Failed to set up family '" << FamilyName << "' for " << File << std::endl;
      ++ImagesFailed;
      continue;
    }

    // ---------------- vkapriltag pipeline: detection ----------------
    vkat::TagDecoderConfig DecoderConfig;
    DecoderConfig.pFamilies = {tf};
    DecoderConfig.RefineQuadEdges = OurRefineEdges;

    vkat::DetectorConfig Config;
    Config.Width = Width;
    Config.Height = Height;
    Config.Decimation = Decimation;
    Config.TagWidth = static_cast<uint32_t>(tf->WidthAtBorder);
    Config.ReversedBorder = tf->ReversedBorder;
    Config.NormalBorder = !tf->ReversedBorder;

    vkat::vk::Context Ctx;
    vkat::GpuDetector Detector(Ctx, Config);
    vkat::QuadDecode QuadDecoder(Config);
    vkat::TagDecoder DecodeStage(DecoderConfig, Decimation);

    Detector.Detect(GreyImage.data);
    std::vector<vkat::DetectedQuad> Quads =
        QuadDecoder.Decode(Detector.LastLineFitPoints);
    const vkat::DetectionList &Ours = DecodeStage.Decode(Quads, GreyImage.data, Width, Height, Config.ReversedBorder);

    // ---------------- stock libapriltag pipeline: detection ----------------
    apriltag_family_t *pUpFamily = upstream::CreateFamily(FamilyName.c_str());
    apriltag_detector_t *td_ref = apriltag_detector_create();
    apriltag_detector_add_family(td_ref, pUpFamily);
    td_ref->quad_decimate = static_cast<float>(Decimation);
    td_ref->nthreads = 1;
    td_ref->refine_edges = RefRefineEdges;

    image_u8_t Im{
        .width = static_cast<int32_t>(Width),
        .height = static_cast<int32_t>(Height),
        .stride = static_cast<int32_t>(Width),
        .buf = GreyImage.data,
    };
    zarray_t *pRef = apriltag_detector_detect(td_ref, &Im);

    // ---------------- pose: reference side (apriltag_pose.c) ----------------
    std::map<int, PoseResult> RefPoses;
    for (int i = 0; i < zarray_size(pRef); ++i) {
      apriltag_detection_t *pDetection = nullptr;
      zarray_get(pRef, i, &pDetection);
      if (pDetection == nullptr || pDetection->H == nullptr) continue;
      apriltag_detection_info_t Info{pDetection, TagSize, Intr.fx, Intr.fy, Intr.cx, Intr.cy};
      // Calls the orthogonal-iteration entry point directly to obtain the runner-up; min(err1, err2) matches estimate_tag_pose's pick.
      apriltag_pose_t p1{}, p2{};
      double e1 = HUGE_VAL, e2 = HUGE_VAL;
      estimate_tag_pose_orthogonal_iteration(&Info, &e1, &p1, &e2, &p2,
                                             PoseEstimator::kDefaultIterations);
      PoseResult pr;
      pr.Id = pDetection->id;
      for (int c = 0; c < 4; ++c) {
        pr.Corners[c][0] = pDetection->p[c][0];
        pr.Corners[c][1] = pDetection->p[c][1];
      }
      pr.PxSize = QuadPixelSize(pr.Corners);
      const bool Has1 = (p1.R != nullptr && p1.t != nullptr);
      const bool Has2 = (p2.R != nullptr && p2.t != nullptr) && std::isfinite(e2);
      pr.Valid = Has1 || Has2;
      if (pr.Valid) {
        const bool Take2 = Has2 && (!Has1 || e2 < e1);
        const apriltag_pose_t &Win = Take2 ? p2 : p1;
        const apriltag_pose_t &Lose = Take2 ? p1 : p2;
        pr.PickedAlt = Take2;
        pr.Err = Take2 ? e2 : e1;
        pr.AltErr = Take2 ? e1 : e2;
        for (int a = 0; a < 3; ++a) {
          pr.t[a] = MATD_EL(Win.t, a, 0);
          for (int b = 0; b < 3; ++b) pr.R[a][b] = MATD_EL(Win.R, a, b);
        }
        pr.HasAlt = Has1 && Has2;
        if (pr.HasAlt) {
          for (int a = 0; a < 3; ++a) {
            pr.AltT[a] = MATD_EL(Lose.t, a, 0);
            for (int b = 0; b < 3; ++b) pr.AltR[a][b] = MATD_EL(Lose.R, a, b);
          }
        }
      }
      if (p1.R) matd_destroy(p1.R);
      if (p1.t) matd_destroy(p1.t);
      if (p2.R) matd_destroy(p2.R);
      if (p2.t) matd_destroy(p2.t);
      // Keep the first detection when a tag ID repeats.
      RefPoses.emplace(pr.Id, pr);
    }

    // ---------------- pose: vkapriltag side (PoseEstimator) ----------------
    const PoseEstimator Est(Intr, TagSize);
    std::map<int, PoseResult> OurPoses;
    for (const vkat::Detection &Det : Ours) {
      double H[3][3], Corners[4][2];
      for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) H[a][b] = Det.H[a * 3 + b];
      for (int c = 0; c < 4; ++c) {
        Corners[c][0] = Det.p[c][0];
        Corners[c][1] = Det.p[c][1];
      }
      // EstimateBoth + min(error) matches Estimate(), and also yields the runner-up.
      const vkat::TagPosePair Pair = Est.EstimateBoth(Corners, H);
      PoseResult pr;
      pr.Id = Det.Id;
      for (int c = 0; c < 4; ++c) {
        pr.Corners[c][0] = Corners[c][0];
        pr.Corners[c][1] = Corners[c][1];
      }
      pr.PxSize = QuadPixelSize(pr.Corners);
      const bool Has1 = Pair.Solution1.Valid;
      const bool Has2 = Pair.Solution2.Valid;
      pr.Valid = Has1 || Has2;
      if (pr.Valid) {
        const bool Take2 = Has2 && (!Has1 || Pair.Solution2.Error < Pair.Solution1.Error);
        const TagPose &Win = Take2 ? Pair.Solution2 : Pair.Solution1;
        const TagPose &Lose = Take2 ? Pair.Solution1 : Pair.Solution2;
        pr.PickedAlt = Take2;
        pr.Err = Win.Error;
        pr.AltErr = Lose.Error;
        for (int a = 0; a < 3; ++a) {
          pr.t[a] = Win.t[a];
          for (int b = 0; b < 3; ++b) pr.R[a][b] = Win.R[a][b];
        }
        pr.HasAlt = Has1 && Has2;
        if (pr.HasAlt) {
          for (int a = 0; a < 3; ++a) {
            pr.AltT[a] = Lose.t[a];
            for (int b = 0; b < 3; ++b) pr.AltR[a][b] = Lose.R[a][b];
          }
        }
      }
      OurPoses.emplace(pr.Id, pr);
    }

    // ---------------- match by ID, compute deltas ----------------
    ImageSummary Summary;
    Summary.File = std::filesystem::path(File).filename().string();
    Summary.RefCount = static_cast<int>(RefPoses.size());
    Summary.OurCount = static_cast<int>(OurPoses.size());

    std::vector<double> ImgRot, ImgDtRel;
    for (const auto &[Id, rp] : RefPoses) {
      auto it = OurPoses.find(Id);
      if (it == OurPoses.end()) continue;
      const PoseResult &op = it->second;
      if (!rp.Valid || !op.Valid) continue;  // detected both sides, but pose failed on one
      const double RotDeg = RotationAngleDeg(rp.R, op.R);
      double Diff[3];
      for (int a = 0; a < 3; ++a) Diff[a] = op.t[a] - rp.t[a];
      const double dt_abs = Norm3(Diff);
      const double RefNorm = Norm3(rp.t);
      const double dt_rel = (RefNorm > 0.0) ? dt_abs / RefNorm : dt_abs;

      // Our winner against the reference's runner-up; if the pipelines picked opposite ambiguity branches this is the meaningful comparison.
      const double RotVsAlt =
          rp.HasAlt ? RotationAngleDeg(rp.AltR, op.R) : std::numeric_limits<double>::quiet_NaN();
      const bool Flip = rp.HasAlt && RotVsAlt < RotDeg * 0.5;

      if (Verbose) {
        const double Crms = CornerRms(op.Corners, rp.Corners);
        // ErrGap: how close the reference's two minima are; a flip is benign when small.
        const double ErrGap =
            rp.HasAlt && rp.AltErr > 0.0 ? std::fabs(rp.Err - rp.AltErr) / rp.AltErr : 0.0;
        double Mdx = 0.0, Mdy = 0.0;
        MeanCornerOffset(op.Corners, rp.Corners, &Mdx, &Mdy);
        std::printf(
            "    id=%-4d px=%6.1f corner_rms=%7.4f px mean_d=(%+.4f,%+.4f) | rot=%8.3f deg"
            " vs_alt=%8.3f dt_rel=%.3e | ref_err=%.4e alt=%.4e gap=%.3f pick2=%d | our_pick2=%d%s\n",
            Id, rp.PxSize, Crms, Mdx, Mdy, RotDeg, RotVsAlt, dt_rel, rp.Err, rp.AltErr,
            ErrGap, rp.PickedAlt ? 1 : 0, op.PickedAlt ? 1 : 0,
            Flip ? "  <== BRANCH FLIP" : "");
      }

      ImgRot.push_back(RotDeg);
      ImgDtRel.push_back(dt_rel);
      AllRotDeg.push_back(RotDeg);
      AllDtRel.push_back(dt_rel);
      AllCornerRms.push_back(CornerRms(op.Corners, rp.Corners));
      if (Flip) {
        ++BranchFlips;
        AllRotResolved.push_back(RotVsAlt);
      } else {
        AllRotResolved.push_back(RotDeg);
      }
    }
    Summary.Matched = static_cast<int>(ImgRot.size());
    if (!ImgRot.empty()) {
      const Stat3 rs = Summarise(ImgRot);
      const Stat3 ds = Summarise(ImgDtRel);
      Summary.MeanRot = rs.Mean;
      Summary.WorstRot = rs.Worst;
      Summary.MeanDtRel = ds.Mean;
      Summary.WorstDtRel = ds.Worst;
    } else {
      ++ImagesZeroMatched;
    }
    Summaries.push_back(Summary);

    std::cout << Summary.File << " (" << Width << "x" << Height << "): "
              << "libapriltag=" << Summary.RefCount << " tags, vkapriltag=" << Summary.OurCount
              << " tags, matched=" << Summary.Matched;
    if (Summary.Matched > 0) {
      std::cout << " | rot deg mean=" << Summary.MeanRot << " worst=" << Summary.WorstRot
                << " | dt_rel mean=" << Summary.MeanDtRel << " worst=" << Summary.WorstDtRel;
    } else {
      std::cout << " | NO MATCHED TAGS";
    }
    std::cout << std::endl;

    apriltag_detections_destroy(pRef);
    apriltag_detector_destroy(td_ref);
    upstream::DestroyFamily(pUpFamily, FamilyName.c_str());
    TeardownTagFamily(&tf, FamilyName.c_str());
  }

  std::cout << "============================================================" << std::endl;
  std::cout << "Images tested: " << Files.size() << " (" << ImagesFailed << " failed to load, "
            << ImagesZeroMatched << " with zero matched tags)" << std::endl;

  if (!AllRotDeg.empty()) {
    const Stat3 rs = Summarise(AllRotDeg);
    const Stat3 ds = Summarise(AllDtRel);
    const Stat3 rr = Summarise(AllRotResolved);
    const Stat3 cs = Summarise(AllCornerRms);
    std::cout << "Aggregate over " << AllRotDeg.size() << " matched tag(s) across all images:"
              << std::endl;
    std::printf("  corner RMS (px):             mean=%.6f  median=%.6f  worst=%.6f\n", cs.Mean,
                cs.Median, cs.Worst);
    std::printf("  rotation delta (deg):        mean=%.6f  median=%.6f  worst=%.6f\n", rs.Mean,
                rs.Median, rs.Worst);
    std::printf("  translation delta (rel |t|): mean=%.6f  median=%.6f  worst=%.6f\n", ds.Mean,
                ds.Median, ds.Worst);
    std::printf("  branch flips: %d of %zu matched tag(s)\n", BranchFlips, AllRotDeg.size());
    std::printf("  rotation delta EXCLUDING branch flips (deg): mean=%.6f  median=%.6f  "
                "worst=%.6f\n",
                rr.Mean, rr.Median, rr.Worst);
  } else {
    std::cout << "No matched tags across any image - nothing to compare." << std::endl;
  }

  return 0;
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
