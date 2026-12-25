// Runs the full Vulkan+CPU pipeline (GpuDetector -> QuadDecode -> TagDecoder) on greyscale images and compares decoded tag IDs
// and corner positions against the unmodified apriltag_detector_detect() on the same image.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <cstdio>
#include <stdexcept>
#include <algorithm>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <vector>
#include <filesystem>

#include "vkapriltag/FramePipeline.h"
#include "vkapriltag/TagDecoder.h"
#include "vkapriltag/apriltag_family.h"
#include "vkapriltag/gpu/GpuDetector.h"
#include "vkapriltag/gpu/QuadDecode.h"
#include "vkapriltag/vk/Context.h"
#include "validate_common.h"
#include "renderdoc_capture.h"
#include <chrono>

#include <opencv2/opencv.hpp>

extern "C" {
#include "apriltag.h"
}

using vkat::validate::AlignedFrame;
using vkat::validate::AppendCsvRow;
using vkat::validate::CompareCorners;
using vkat::validate::ComputeStats;
using vkat::validate::ExtractDetections;
using vkat::validate::ImageMetrics;
using vkat::validate::PrintGpuStageBreakdown;
using vkat::validate::FinishProfile;
using vkat::validate::PrintIds;
using vkat::validate::PrintTagDecodeStats;
using vkat::validate::RunIngestAb;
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

// Runs both detectors on each image and compares their tag ids and corners. Returns 0 if everything matches and 1 on a
// mismatch or error; may throw.
// Argc: the number of command line arguments.
// pArgv: the options given in the usage message.
int Run(int Argc, char **pArgv) {
  std::string LoadPath;
  std::string FamilyName = "tag36h11";
  std::string CsvPath;
  // Repeats the whole pipeline (GPU + QuadDecoder + tag_decode) and reports best/median timings.
  int Iterations = 1;
  // Matches DetectorConfig::Decimation's default; kept equal to pTdRef->quad_decimate below.
  uint32_t Decimation = 2;
  ProfileOptions ProfileOpt;
  // Runs the copy-vs-import frame ingest A/B (needs --iterations of a few hundred to be meaningful).
  bool IngestAb = false;
  // Writes every iteration's quads in canonical order (diffable between binaries).
  std::string DumpQuadsPath;
  // Appends every iteration's decoded tags (id, margin, centre, corners) at full precision.
  std::string DumpDetectionsPath;
  // Alternates the image with a synthetic frame (noise, snake, checker or rings) on odd iterations,
  // forcing the non-converged retry.
  std::string StressKind;
  int RenderdocFrame = -1;
  std::string RenderdocPath;
  // 0 = leave DetectorConfig's default (64). 1 makes the first labelling attempt undershoot on every
  // frame, so the tail is rerun each time: a deterministic way to exercise the retry path.
  uint32_t MaxUf = 0;
  // 0 = leave DetectorConfig's default; otherwise overrides MaxBlobs.
  uint32_t MaxBlobs = 0;
  // Use the frame-pipelined path (FramePipeline) instead of the serial chain; timings are throughput-only.
  bool Pipelined = false;
  // With --pipelined: frames in flight (2 adds a second GpuDetector).
  int PipelineDepth = 1;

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
    } else if (Arg == "--max-blobs") {
      MaxBlobs = static_cast<uint32_t>(std::max(1, std::stoi(Next("--max-blobs"))));
    } else if (Arg == "--dump-quads") {
      DumpQuadsPath = Next("--dump-quads");
    } else if (Arg == "--dump-detections") {
      DumpDetectionsPath = Next("--dump-detections");
    } else if (Arg == "--renderdoc-capture") {
      RenderdocFrame = std::stoi(Next("--renderdoc-capture"));
      // RenderDoc needs the commands recorded inside the captured frame.
      vkat::Options::Override("prerecord", "0");
    } else if (Arg == "--renderdoc-file") {
      RenderdocPath = Next("--renderdoc-file");
    } else if (Arg == "--stress") {
      StressKind = Next("--stress");
    } else if (Arg == "--max-uf") {
      MaxUf = static_cast<uint32_t>(std::max(1, std::stoi(Next("--max-uf"))));
    } else if (Arg == "--import") {
      IngestAb = true;
    } else if (Arg == "--pipelined") {
      Pipelined = true;
    } else if (Arg == "--pipeline-depth") {
      PipelineDepth = std::min(2, std::max(1, std::stoi(Next("--pipeline-depth"))));
    } else {
      std::cerr << "Unknown argument: " << Arg << std::endl;
      return 1;
    }
  }

  if (LoadPath.empty()) {
    std::cerr << "Usage: apriltag_vulkan_validate --data <FileName> [--family tag36h11] "
                 "[--iterations N] [--csv path.csv] [--decimation N] "
                 "[--profile] [--trace out.json] "
                 "[--renderdoc-capture FRAME] [--renderdoc-file path_template]"
             << std::endl;
    return 1;
  }

  std::filesystem::path Path = LoadPath;
  std::error_code ErrorCode;
  std::vector<std::string> Files;
  int Match = 0, Mismatch = 0;

  if (std::filesystem::is_directory(Path, ErrorCode)) {
    std::cout << "Testing all images in directory: " << LoadPath << std::endl;

    for (const auto& Entry : std::filesystem::directory_iterator(Path)) {
      // Skips subdirectories.
      if (std::filesystem::is_regular_file(Entry.path())) {
	cv::Mat Img = cv::imread(Entry.path().string(), cv::IMREAD_GRAYSCALE);
        if (Img.empty()) {
            std::cerr << "Failed to load Image: " << Entry.path().string() << std::endl;
            continue;
        }
        else if (Img.cols % 2 != 0 || Img.rows % 2 != 0) {
            std::cerr << "Skipping Image (dimensions not even): " << Entry.path().string() << std::endl;
            continue;
        }
        Files.push_back(Entry.path().string());
      }
    }
  } else if (std::filesystem::is_regular_file(Path, ErrorCode)) {
	Files.push_back(Path.string());
  } else {
    std::cerr << "Error: " << LoadPath << " is not a valid file or directory." << std::endl;
    return 1;
  }

  std::cout << "------------------------------------------------------------" << std::endl;
  for (const std::string& File : Files) {
      cv::Mat GreyImage = cv::imread(File, cv::IMREAD_GRAYSCALE);
      if (GreyImage.empty()) {
          std::cerr << "Failed to load Image: " << File << std::endl;
          return 1;
      }
      std::cout << "Loaded " << File << " (" << GreyImage.cols << "x" << GreyImage.rows << ")" << std::endl;

      uint32_t Width = GreyImage.cols, Height = GreyImage.rows;

      // Initialise the vkapriltag pipeline.
      ProfileOpt.Begin();
      vkat::vk::Context Ctx;
      const vkat::Family* tf = nullptr;
      if (!SetupTagFamily(&tf, FamilyName.c_str())) {
          return 1;
      }
      // pTdRef runs with upstream's default config (RefineQuadEdges = true), so match it here.
      vkat::TagDecoderConfig DecoderConfig;
      DecoderConfig.pFamilies = {tf};
      DecoderConfig.RefineQuadEdges = true;
      vkat::DetectorConfig Config;
      Config.Width = Width;
      Config.Height = Height;
      Config.Decimation = Decimation;
      if (MaxBlobs > 0) Config.MaxBlobs = MaxBlobs;
      if (MaxUf > 0) Config.MaxUfIterations = MaxUf;
      Config.TagWidth = static_cast<uint32_t>(tf->WidthAtBorder);
      Config.ReversedBorder = tf->ReversedBorder;
      Config.NormalBorder = !tf->ReversedBorder;

      vkat::GpuDetector Detector(Ctx, Config);
      // The second detector needs its own lane; it shares the queue.
      std::unique_ptr<vkat::vk::Lane> pSecondLane;
      std::unique_ptr<vkat::GpuDetector> pSecondDetector;
      if (Pipelined && PipelineDepth == 2) {
        pSecondLane = Ctx.CreateLane(0);
        pSecondDetector = std::make_unique<vkat::GpuDetector>(Ctx, *pSecondLane, Config);
      }
      vkat::QuadDecode QuadDecoder(Config);
      vkat::TagDecoder DecodeStage(DecoderConfig, Decimation);

      if (IngestAb) {
        if (!Ctx.GetCaps().HasExternalMemoryHost) {
          std::cout << "--import: VK_EXT_external_memory_host unavailable on this device; "
                       "skipping the ingest A/B." << std::endl;
        } else {
          const size_t Alignment =
              std::max<size_t>(4096, static_cast<size_t>(Ctx.GetCaps().MinHostPointerAlignment));
          const AlignedFrame Imported(GreyImage.data, size_t(Width) * Height, Alignment);
          Detector.ImportHostFrame(Imported.data(), Imported.GetAllocBytes());
          const int Differing = RunIngestAb(Detector, QuadDecoder, DecodeStage, GreyImage.data,
                                            Imported.data(), Width, Height, Config.ReversedBorder,
                                            Iterations);
          if (Differing > 0) {
            std::cerr << "INGEST MISMATCH: import path produced different quads" << std::endl;
            return 1;
          }
        }
      }

      ImageMetrics Metrics;
      Metrics.File = File;
      Metrics.Width = Width;
      Metrics.Height = Height;
      Metrics.Iterations = Iterations;

      std::vector<double> GpuTotals, QuadDecodeTotals, TagDecodeTotals, PipelineTotals;
      GpuTotals.reserve(static_cast<size_t>(Iterations));
      QuadDecodeTotals.reserve(static_cast<size_t>(Iterations));
      TagDecodeTotals.reserve(static_cast<size_t>(Iterations));
      PipelineTotals.reserve(static_cast<size_t>(Iterations));

      const vkat::DetectionList* pOurs = nullptr;
      vkat::GpuDetector::DetectProfile Profile;
      std::vector<vkat::DetectedQuad> Quads;

      if (Pipelined) {
        // The same buffer is pushed every iteration; a live camera must alternate two buffers (see FramePipeline::Push).
        std::unique_ptr<vkat::FramePipeline> pPipeOwner =
            pSecondDetector
                ? std::make_unique<vkat::FramePipeline>(Detector, *pSecondDetector,
                                                        QuadDecoder, DecodeStage)
                : std::make_unique<vkat::FramePipeline>(Detector, QuadDecoder,
                                                        DecodeStage);
        vkat::FramePipeline &Pipe = *pPipeOwner;
        // Dumps are numbered by returned frame, so they compare with the serial path's.
        std::ofstream Dump, DetectionDump;
        if (!DumpQuadsPath.empty()) Dump.open(DumpQuadsPath, std::ios::trunc);
        if (!DumpDetectionsPath.empty()) DetectionDump.open(DumpDetectionsPath, std::ios::trunc);
        int Returned = 0;
        auto RunAndRecord = [&](const vkat::DetectionList *pDetections) {
          if (Dump.is_open()) {
            vkat::validate::DumpCanonicalQuads(Dump, Returned, Pipe.GetLastQuads());
          }
          if (DetectionDump.is_open()) {
            vkat::validate::DumpDetections(DetectionDump, Returned, *pDetections);
          }
          ++Returned;
        };
        for (int it = 0; it < Iterations; ++it) {
          const auto t0 = std::chrono::steady_clock::now();
          const vkat::DetectionList *pDone = Pipe.Push(GreyImage.data, Width, Height, Config.ReversedBorder);
          const auto t1 = std::chrono::steady_clock::now();
          // Wall time per pushed frame (the throughput number); the stage vectors stay empty in this mode.
          PipelineTotals.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
          if (pDone != nullptr) {
            pOurs = pDone;
            Profile = Pipe.GetLastProfile();
            GpuTotals.push_back(Profile.TotalMs);
            RunAndRecord(pDone);
          }
        }
        while (const vkat::DetectionList *pTail = Pipe.Flush()) {
          pOurs = pTail;
          Profile = Pipe.GetLastProfile();
          GpuTotals.push_back(Profile.TotalMs);
          RunAndRecord(pTail);
        }
        Quads = Pipe.GetLastQuads();
      } else {
      cv::Mat StressFrame;
      if (!StressKind.empty()) {
        const int w = GreyImage.cols, h = GreyImage.rows;
        if (StressKind == "noise") {
          cv::Mat Wide, Noise(GreyImage.size(), CV_16S), Sum;
          GreyImage.convertTo(Wide, CV_16S);
          cv::theRNG().state = 12345;  // fixed so the frame is the same in every binary
          cv::randn(Noise, 0, 40);
          cv::add(Wide, Noise, Sum);
          Sum.convertTo(StressFrame, CV_8U);  // saturates
        } else if (StressKind == "snake") {
          // One long serpentine foreground path: the longest chain a labeller has to merge.
          StressFrame = cv::Mat(h, w, CV_8U, cv::Scalar(255));
          const int Pitch = 36, Thick = 12;
          for (int y = Pitch / 2, Row = 0; y < h - Pitch / 2; y += Pitch, ++Row) {
            cv::line(StressFrame, {Pitch / 2, y}, {w - Pitch / 2, y}, cv::Scalar(0), Thick);
            const int x = (Row & 1) ? Pitch / 2 : w - Pitch / 2;
            if (y + Pitch < h - Pitch / 2) {
              cv::line(StressFrame, {x, y}, {x, y + Pitch}, cv::Scalar(0), Thick);
            }
          }
        } else if (StressKind == "checker") {
          StressFrame = cv::Mat(h, w, CV_8U);
          for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
              StressFrame.at<uint8_t>(y, x) = (((x / 6) + (y / 6)) & 1) ? 255 : 0;
            }
          }
        } else if (StressKind == "rings") {
          StressFrame = cv::Mat(h, w, CV_8U, cv::Scalar(255));
          for (int r = 10; r < std::min(w, h) / 2; r += 18) {
            cv::circle(StressFrame, {w / 2, h / 2}, r, cv::Scalar(0), 6);
          }
        } else {
          throw std::runtime_error("--stress: unknown kind '" + StressKind +
                                   "' (noise, snake, checker, rings)");
        }
      }
      std::ofstream Dump;
      if (!DumpQuadsPath.empty()) Dump.open(DumpQuadsPath, std::ios::trunc);
      std::ofstream DetectionDump;
      if (!DumpDetectionsPath.empty()) DetectionDump.open(DumpDetectionsPath, std::ios::trunc);
      int RetryFrames = 0;
      std::map<uint32_t, int> UfHistogram;
      vkat::validate::RenderDocCapture Renderdoc(RenderdocFrame, RenderdocPath);
      for (int it = 0; it < Iterations; ++it) {
          // The last iteration is always the clean image, so the reference comparison below still applies.
          const uint8_t *pFrame = (!StressKind.empty() && (it & 1) && it != Iterations - 1)
                                     ? StressFrame.data
                                     : GreyImage.data;
          const auto t0 = std::chrono::steady_clock::now();
          Renderdoc.BeforeFrame(it);
          Detector.Detect(pFrame);
          Renderdoc.AfterFrame(it);
          Profile = Detector.GetLastProfile();
          GpuTotals.push_back(Profile.TotalMs);
          if (Profile.Submits > 1) ++RetryFrames;
          ++UfHistogram[Profile.UfIterations];

          const auto Quad0 = std::chrono::steady_clock::now();
          Quads = QuadDecoder.Decode(Detector.LastLineFitPoints);
          const auto Quad1 = std::chrono::steady_clock::now();
          QuadDecodeTotals.push_back(
              std::chrono::duration<double, std::milli>(Quad1 - Quad0).count());

          const auto Dec0 = std::chrono::steady_clock::now();
          pOurs = &DecodeStage.Decode(Quads, pFrame, Width, Height, Config.ReversedBorder);
          const auto Dec1 = std::chrono::steady_clock::now();
          TagDecodeTotals.push_back(
              std::chrono::duration<double, std::milli>(Dec1 - Dec0).count());

          PipelineTotals.push_back(
              std::chrono::duration<double, std::milli>(Dec1 - t0).count());
          if (Dump.is_open()) vkat::validate::DumpCanonicalQuads(Dump, it, Quads);
          if (DetectionDump.is_open()) vkat::validate::DumpDetections(DetectionDump, it, *pOurs);
      }
      std::cout << "Retry frames (submits > 1): " << RetryFrames << " of " << Iterations
                << "; labelling iterations per frame:";
      for (const auto &[Iters, Count] : UfHistogram) std::cout << " " << Iters << "x" << Count;
      std::cout << std::endl;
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
          << (Profile.HashProbeDrops > 0
                  ? (" (" + std::to_string(Profile.HashProbeDrops) + " HASH DROPS)")
                  : std::string())
          << ", uf_iterations=" << Profile.UfIterations
          << (Profile.UfConverged ? "" : " (HIT LIMIT)")
          << (Profile.SelectedBlobDrops > 0
                  ? (" (" + std::to_string(Profile.SelectedBlobDrops) +
                     " BLOBS DROPPED - max_blobs exceeded, detections are NOT reproducible)")
                  : std::string())
          << ", submits=" << Profile.Submits << ", blobs=" << Profile.SelectedBlobs
          << ", points=" << Profile.Points
          << (Profile.OversizedSortBlobs > 0
                  ? (", oversized_unsorted=" +
                     std::to_string(Profile.OversizedSortBlobs))
                  : std::string())
          << std::endl;
      std::cout << "  bytes: upload=" << Profile.UploadBytes
          << ", readback=" << Profile.ReadbackBytes << std::endl;
      {
        // Histogram of selected blob point counts (blobs/points): the sort workload.
        const uint32_t Bounds[] = {16, 32, 64, 128, 256, 512, 1024};
        uint32_t BlobsIn[8] = {}, PointsIn[8] = {};
        for (const vkat::MinMaxExtentsGpu &e : Detector.LastSelectedExtents) {
          size_t b = 0;
          while (b < 7 && e.Count > Bounds[b]) ++b;
          ++BlobsIn[b];
          PointsIn[b] += e.Count;
        }
        std::cout << "  selected blob point counts (blobs/points): ";
        for (size_t b = 0; b < 8; ++b) {
          std::cout << (b < 7 ? "<=" + std::to_string(Bounds[b]) : std::string(">1024")) << ": "
                    << BlobsIn[b] << "/" << PointsIn[b] << (b < 7 ? ", " : "");
        }
        std::cout << std::endl;
      }
      const double GpuSpanTotal = PrintGpuStageBreakdown(Profile);
      // Host-side cost of driving the GPU (see DetectProfile's Cpu*Ms).
      std::cout << "  Host-side submission cost (last iteration): begin="
          << Profile.CpuBeginMs << " ms, submit+wait=" << Profile.CpuSubmitWaitMs
          << " ms, counter_reads=" << Profile.CpuCounterReadMs << " ms, over "
          << Profile.Submits << " submit(s)" << std::endl;
      if (Profile.HasGpuStageBreakdown) {
        // GPU-side time that no span covers.
        std::cout << "    unspanned GPU time (submit+wait minus spans) = "
            << (Profile.CpuSubmitWaitMs - GpuSpanTotal) << " ms" << std::endl;
      }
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

      apriltag_family_t* pUpFamily = upstream::CreateFamily(FamilyName.c_str());
      struct UpstreamFamilyOwner {
        apriltag_family_t *pFamily;
        const std::string &Name;
        ~UpstreamFamilyOwner() { upstream::DestroyFamily(pFamily, Name.c_str()); }
      } UpFamilyOwner{pUpFamily, FamilyName};
      apriltag_detector_t* pTdRef = apriltag_detector_create();
      std::unique_ptr<apriltag_detector_t, decltype(&apriltag_detector_destroy)> pTdRefOwner(
          pTdRef, &apriltag_detector_destroy);
      apriltag_detector_add_family(pTdRef, pUpFamily);
      pTdRef->quad_decimate = static_cast<float>(Decimation);
      pTdRef->nthreads = 1;

      image_u8_t Im{
        .width = static_cast<int32_t>(Width),
        .height = static_cast<int32_t>(Height),
        .stride = static_cast<int32_t>(Width),
        .buf = GreyImage.data,
      };
      const auto t2 = std::chrono::steady_clock::now();
      zarray_t* pRef = apriltag_detector_detect(pTdRef, &Im);
      const auto t3 = std::chrono::steady_clock::now();
      std::cout << "Reference detection time: "
          << std::chrono::duration_cast<std::chrono::milliseconds>(t3 - t2).count()
          << " ms" << std::endl;
      std::cout << "--- Reference (official libapriltag) detections ---" << std::endl;
      const std::vector<vkat::Detection> RefList = upstream::ToDetections(pRef);
      PrintDetections(RefList);
      std::vector<vkat::validate::DetectionInfo> RefDetections = ExtractDetections(RefList);
      std::vector<int> RefIds = SortedIds(RefDetections);
      apriltag_detections_destroy(pRef);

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
          Match++;
      }
      else {
          std::cout << "MISMATCH: decoded tag ID set differs from the official libapriltag detector."
              << std::endl;
          Mismatch++;
      }

      if (!CsvPath.empty()) AppendCsvRow(CsvPath, Metrics);
	  std::cout << "------------------------------------------------------------" << std::endl;
    }

    std::cout << "Final Results: " << Match << " matches, " << Mismatch << " mismatches." << std::endl;
    FinishProfile(ProfileOpt);

  // Exit non-zero on any mismatch, or if no image was validated.
  if (Mismatch > 0) return 1;
  if (Match == 0) {
    std::cerr << "No images were validated - nothing to compare against libapriltag." << std::endl;
    return 1;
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
