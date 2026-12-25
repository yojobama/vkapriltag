// Runs the full Vulkan+CPU pipeline (GpuDetector -> QuadDecode -> TagDecoder) on a PGM image and compares decoded tag IDs
// and corner positions against the unmodified apriltag_detector_detect() on the same image.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <algorithm>
#include <iostream>
#include <string>
#include <vector>

#include "vkapriltag/TagDecoder.h"
#include "vkapriltag/apriltag_family.h"
#include "vkapriltag/common/pgm_io.h"
#include "vkapriltag/gpu/GpuDetector.h"
#include "vkapriltag/gpu/QuadDecode.h"
#include "vkapriltag/vk/Context.h"
#include "validate_common.h"
#include <chrono>

extern "C" {
#include "apriltag.h"
}

using vkat::validate::AppendCsvRow;
using vkat::validate::CompareCorners;
using vkat::validate::ComputeStats;
using vkat::validate::ExtractDetections;
using vkat::validate::ImageMetrics;
using vkat::validate::PrintGpuStageBreakdown;
using vkat::validate::PrintHostSubmissionCost;
using vkat::validate::FinishProfile;
using vkat::validate::PrintIds;
using vkat::validate::PrintTagDecodeStats;
using vkat::validate::ProfileOptions;
using vkat::validate::SortedIds;
using vkat::validate::Stats;

namespace {

// Prints the best time and, with more than one iteration, the median and worst.
// pLabel: the stage's name.
// s: the times in milliseconds.
// Iterations: the number of repetitions measured.
void PrintStats(const char *pLabel, const Stats &s, int Iterations) {
  std::cout << "  " << pLabel << ": best=" << s.Best << " ms";
  if (Iterations > 1) std::cout << ", median=" << s.Median << " ms, worst=" << s.Worst << " ms";
  std::cout << std::endl;
}

}  // namespace

// Runs both detectors on a PGM image and compares their tag ids and corners. Returns 0 if the ids match and 1 if
// they do not or on an error.
// Argc: the number of command line arguments.
// pArgv: --pgm, --family, --iterations, --csv, --decimation, --profile and --trace.
int main(int Argc, char **pArgv) {
  std::string PgmPath;
  std::string FamilyName = "tag36h11";
  std::string CsvPath;
  // Repeats the whole pipeline (GPU + QuadDecoder + tag_decode) and reports best/median timings.
  int Iterations = 1;
  // Matches DetectorConfig::Decimation's default; kept equal to pTdRef->quad_decimate below.
  uint32_t Decimation = 2;
  ProfileOptions ProfileOpt;

  for (int i = 1; i < Argc; ++i) {
    std::string Arg = pArgv[i];
    auto Next = [&](const char *pName) -> std::string {
      if (i + 1 >= Argc) throw std::runtime_error(std::string("missing value for ") + pName);
      return pArgv[++i];
    };
    if (Arg == "--pgm") {
      PgmPath = Next("--pgm");
    } else if (Arg == "--family") {
      FamilyName = Next("--family");
    } else if (Arg == "--iterations") {
      Iterations = std::max(1, std::stoi(Next("--iterations")));
    } else if (Arg == "--csv") {
      CsvPath = Next("--csv");
    } else if (Arg == "--profile") {
      ProfileOpt.PrintSummary = true;
    } else if (Arg == "--trace") {
      ProfileOpt.TracePath = Next("--trace");
    } else if (Arg == "--decimation") {
      Decimation = static_cast<uint32_t>(std::max(1, std::stoi(Next("--decimation"))));
    } else {
      std::cerr << "Unknown argument: " << Arg << std::endl;
      return 1;
    }
  }

  if (PgmPath.empty()) {
    std::cerr << "Usage: apriltag_vulkan_validate --pgm <file.pgm> [--family tag36h11] "
                 "[--iterations N] [--csv path.csv] [--decimation N] "
                 "[--profile] [--trace out.json]"
             << std::endl;
    return 1;
  }

  std::vector<uint8_t> Grey;
  uint32_t Width = 0, Height = 0;
  if (!vkat::LoadGreyPgm(PgmPath, &Grey, &Width, &Height)) {
    std::cerr << "Failed to load PGM: " << PgmPath << std::endl;
    return 1;
  }
  std::cout << "Loaded " << PgmPath << " (" << Width << "x" << Height << ")" << std::endl;

  const vkat::Family *tf = nullptr;
  if (!SetupTagFamily(&tf, FamilyName.c_str())) {
    return 1;
  }

  int Result = 1;
  try {
    // --- Our pipeline: Vulkan GPU detector + CPU QuadDecode + TagDecoder ---
    // pTdRef runs with upstream's default config (RefineQuadEdges = true), so match it here.
    vkat::TagDecoderConfig DecoderConfig;
    DecoderConfig.pFamilies = {tf};
    DecoderConfig.RefineQuadEdges = true;

    ProfileOpt.Begin();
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

    ImageMetrics Metrics;
    Metrics.File = PgmPath;
    Metrics.Width = Width;
    Metrics.Height = Height;
    Metrics.Iterations = Iterations;

    // Warm-up plus timed repeats of the whole pipeline; every iteration processes the same pixels.
    std::vector<double> GpuTotals, QuadDecodeTotals, TagDecodeTotals, PipelineTotals;
    GpuTotals.reserve(static_cast<size_t>(Iterations));
    QuadDecodeTotals.reserve(static_cast<size_t>(Iterations));
    TagDecodeTotals.reserve(static_cast<size_t>(Iterations));
    PipelineTotals.reserve(static_cast<size_t>(Iterations));

    const vkat::DetectionList *pOurs = nullptr;
    vkat::GpuDetector::DetectProfile Profile;
    std::vector<vkat::DetectedQuad> Quads;

    for (int it = 0; it < Iterations; ++it) {
      const auto t0 = std::chrono::steady_clock::now();
      Detector.Detect(Grey.data());
      Profile = Detector.GetLastProfile();
      GpuTotals.push_back(Profile.TotalMs);

      const auto Quad0 = std::chrono::steady_clock::now();
      Quads = QuadDecoder.Decode(Detector.LastLineFitPoints);
      const auto Quad1 = std::chrono::steady_clock::now();
      QuadDecodeTotals.push_back(
          std::chrono::duration<double, std::milli>(Quad1 - Quad0).count());

      const auto Dec0 = std::chrono::steady_clock::now();
      pOurs = &DecodeStage.Decode(Quads, Grey.data(), Width, Height, Config.ReversedBorder);
      const auto Dec1 = std::chrono::steady_clock::now();
      TagDecodeTotals.push_back(
          std::chrono::duration<double, std::milli>(Dec1 - Dec0).count());

      PipelineTotals.push_back(std::chrono::duration<double, std::milli>(Dec1 - t0).count());
    }

    Metrics.GpuTotalMs = ComputeStats(GpuTotals);
    Metrics.QuadDecodeMs = ComputeStats(QuadDecodeTotals);
    Metrics.TagDecodeMs = ComputeStats(TagDecodeTotals);
    Metrics.PipelineMs = ComputeStats(PipelineTotals);
    Metrics.CandidateQuads = static_cast<uint32_t>(Quads.size());
    Metrics.BoundaryPoints = Profile.BoundaryPoints;
    Metrics.RawBlobs = Profile.RawBlobs;
    Metrics.SelectedBlobs = Profile.SelectedBlobs;
    Metrics.PointCount = Profile.Points;
    Metrics.UfIterations = Profile.UfIterations;
    Metrics.UfConverged = Profile.UfConverged;
    {
      const vkat::QuadDecode::DpStats Stats = QuadDecoder.GetLastDpStats();
      Metrics.DpAttempts = Stats.Attempts;
      Metrics.DpFallbacks = Stats.Fallbacks;
    }

    std::cout << Quads.size() << " candidate quad(s) from the Vulkan pipeline." << std::endl;
    std::cout << Detector.DescribeSizing() << std::endl;
    std::cout << "GPU profile (last iteration): total=" << Profile.TotalMs
              << " ms (upload=" << Profile.UploadMs
              << ", threshold+label=" << Profile.ThresholdLabelMs
              << ", boundary=" << Profile.BoundaryMs << ", sort+group=" << Profile.SortGroupMs
              << ", linefit=" << Profile.LinefitMs << ", readback=" << Profile.ReadbackMs
              << " ms)" << std::endl;
    std::cout << "  work: boundary_points=" << Profile.BoundaryPoints
              << ", raw_blobs=" << Profile.RawBlobs
              << ", uf_iterations=" << Profile.UfIterations
              << (Profile.UfConverged ? "" : " (HIT LIMIT)")
              << ", submits=" << Profile.Submits << ", blobs=" << Profile.SelectedBlobs
              << ", points=" << Profile.Points << std::endl;
    std::cout << "  bytes: upload=" << Profile.UploadBytes
              << ", readback=" << Profile.ReadbackBytes << std::endl;
    PrintHostSubmissionCost(Profile, PrintGpuStageBreakdown(Profile));
    std::cout << "Whole-pipeline stage timings over " << Iterations << " iteration(s):" << std::endl;
    PrintStats("GPU total", Metrics.GpuTotalMs, Iterations);
    PrintStats("quad_decode", Metrics.QuadDecodeMs, Iterations);
    PrintStats("tag_decode", Metrics.TagDecodeMs, Iterations);
    PrintStats("pipeline_total", Metrics.PipelineMs, Iterations);
    PrintTagDecodeStats(DecodeStage.GetLastStats());
    if (Metrics.DpAttempts > 0) {
      std::cout << "DP corner seeding: " << Metrics.DpFallbacks << "/" << Metrics.DpAttempts
                << " blobs fell back to the combinatorial search ("
                << (100.0 * Metrics.DpFallbacks / Metrics.DpAttempts) << "%)" << std::endl;
    }

    std::cout << "--- Our detections ---" << std::endl;
    PrintDetections(*pOurs);
    std::vector<vkat::validate::DetectionInfo> OurDetections = ExtractDetections(*pOurs);
    std::vector<int> OurIds = SortedIds(OurDetections);

    // --- Reference: the fetched apriltag library's own, unmodified,
    // full CPU detection pipeline (threshold -> quad detection -> decode),
    // run independently on the exact same pixels. ---
    apriltag_family_t *pUpFamily = upstream::CreateFamily(FamilyName.c_str());
    apriltag_detector_t *pTdRef = apriltag_detector_create();
    apriltag_detector_add_family(pTdRef, pUpFamily);
    pTdRef->quad_decimate = static_cast<float>(Decimation);
    pTdRef->nthreads = 1;

    image_u8_t Im{
        .width = static_cast<int32_t>(Width),
        .height = static_cast<int32_t>(Height),
        .stride = static_cast<int32_t>(Width),
        .buf = Grey.data(),
    };
    const auto t2 = std::chrono::steady_clock::now();
    zarray_t *pRef = apriltag_detector_detect(pTdRef, &Im);
    const auto t3 = std::chrono::steady_clock::now();
    std::cout << "Reference detection time: "
              << std::chrono::duration_cast<std::chrono::milliseconds>(t3 - t2).count()
              << " ms" << std::endl;
    std::cout << "--- Reference (official libapriltag) detections ---" << std::endl;
    const std::vector<vkat::Detection> RefList = upstream::ToDetections(pRef);
    PrintDetections(RefList);
    std::vector<vkat::validate::DetectionInfo> RefDetections = ExtractDetections(RefList);
    std::vector<int> RefIds = SortedIds(RefDetections);

    PrintIds("Our tag IDs", OurIds);
    PrintIds("Reference tag IDs", RefIds);

    Metrics.Corners = CompareCorners(OurDetections, RefDetections);
    if (Metrics.Corners.ComparedTags > 0) {
      std::cout << "Corner RMS over " << Metrics.Corners.ComparedTags
                << " tag(s) present in both: mean=" << Metrics.Corners.MeanRms
                << " px, max=" << Metrics.Corners.MaxRms << " px" << std::endl;
    }

    Metrics.IdsMatch = (OurIds == RefIds);
    if (Metrics.IdsMatch) {
      std::cout << "MATCH: decoded tag ID set agrees with the official libapriltag detector."
               << std::endl;
      Result = 0;
    } else {
      std::cout << "MISMATCH: decoded tag ID set differs from the official libapriltag detector."
               << std::endl;
      Result = 1;
    }

    if (!CsvPath.empty()) AppendCsvRow(CsvPath, Metrics);
    FinishProfile(ProfileOpt);

    apriltag_detections_destroy(pRef);
    apriltag_detector_destroy(pTdRef);
    upstream::DestroyFamily(pUpFamily, FamilyName.c_str());
  } catch (const std::exception &e) {
    std::cerr << "Fatal error: " << e.what() << std::endl;
    Result = 1;
  }

  TeardownTagFamily(&tf, FamilyName.c_str());
  return Result;
}
