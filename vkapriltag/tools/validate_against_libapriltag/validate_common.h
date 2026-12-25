#pragma once

// Metrics and comparison helpers shared by the PGM-only and OpenCV validate_against_libapriltag variants;
// header-only and OpenCV-free.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <new>
#include <string>
#include <vector>
#ifdef _WIN32
#include <malloc.h>
#endif

#include "vkapriltag/TagDecoder.h"
#include "vkapriltag/common/Profiler.h"
#include "vkapriltag/gpu/GpuDetector.h"
#include "vkapriltag/gpu/QuadDecode.h"

#include "upstream/UpstreamAdapter.h"

namespace vkat {
namespace validate {

// --profile / --trace handling shared by the validate tools. Call Begin() before constructing the
// GpuDetector (it decides at construction whether to create the GPU timestamp pool).
struct ProfileOptions {
  bool PrintSummary = false;
  std::string TracePath;

  // Returns whether a summary or a trace was requested.
  bool IsEnabled() const { return PrintSummary || !TracePath.empty(); }

  // Turns profiling on if it was requested; warns instead if profiling is not built in.
  void Begin() const {
    if (!IsEnabled()) return;
#if VKAPRILTAG_PROFILING
    prof::Enable(true);
    prof::SetThreadName("main");
#else
    std::cerr << "--profile/--trace ignored: built with VKAPRILTAG_ENABLE_PROFILING=OFF" << std::endl;
#endif
  }
};

// Prints the per-quad CPU-tail breakdown of the last Decode(); nothing if it had no quads.
// s: the decoder's statistics.
inline void PrintTagDecodeStats(const vkat::TagDecoder::Stats &s) {
  if (s.Quads == 0) return;
  const double Refine = s.RefineMsDecoded + s.RefineMsRejected;
  std::cout << "  tag_decode breakdown (last iteration): quads=" << s.Quads
            << ", decoded=" << s.Decoded << ", wall=" << s.WallMs << " ms, cpu=" << s.GetCpuMs()
            << " ms (parallelism x" << (s.WallMs > 0 ? s.GetCpuMs() / s.WallMs : 0.0) << ")\n"
            << "    refine: decoded quads " << s.RefineMsDecoded << " ms, quads that never decode "
            << s.RefineMsRejected << " ms";
  if (Refine > 0) {
    std::cout << " (" << (100.0 * s.RefineMsRejected / Refine) << "% of refine time)";
  }
  std::cout << "\n    probe=" << s.ProbeMs << " ms, final decode=" << s.DecodeMs
            << " ms, busiest thread=" << s.BusyMsMax << " ms vs mean " << s.BusyMsMean
            << " ms" << std::endl;
}

// Prints the span summary and writes the trace, as requested. Call once the instrumented work has finished.
// Opt: what was requested.
inline void FinishProfile(const ProfileOptions &Opt) {
  if (!Opt.IsEnabled() || !prof::Enabled()) return;
  if (Opt.PrintSummary) {
    std::cout << "Profile summary (all iterations, all threads; spans nest, so totals overlap):\n"
              << prof::Summary();
  }
  if (!Opt.TracePath.empty()) {
    if (prof::WriteTrace(Opt.TracePath)) {
      std::cout << "Wrote trace (" << prof::EventCount() << " events) to " << Opt.TracePath
                << " - open at https://ui.perfetto.dev" << std::endl;
    } else {
      std::cerr << "Failed to write trace to " << Opt.TracePath << std::endl;
    }
  }
}

// Prints the per-dispatch GPU span breakdown and the gaps between spans. Returns the summed span time in milliseconds,
// used to report the residual against the host-observed submit+wait cost, or 0 if there is no breakdown.
// Profile: the detector's last profile.
inline double PrintGpuStageBreakdown(const vkat::GpuDetector::DetectProfile &Profile) {
  if (!Profile.HasGpuStageBreakdown) {
    std::cout << "  (per-dispatch GPU span breakdown unavailable; "
                 "set APRILTAG_VK_TIMESTAMPS=1 on a device with timestamp queries)"
              << std::endl;
    return 0.0;
  }
  double GpuSpanTotal = 0.0;
  std::cout << "  GPU stage breakdown (last iteration, APRILTAG_VK_TIMESTAMPS=1):" << std::endl;
  for (size_t s = 0; s < vkat::GpuDetector::kGpuStageNames.size(); ++s) {
    std::cout << "    " << vkat::GpuDetector::kGpuStageNames[s] << "="
              << Profile.GpuStageMs[s] << " ms" << std::endl;
    GpuSpanTotal += Profile.GpuStageMs[s];
  }
  std::cout << "    (sum of spans = " << GpuSpanTotal << " ms)" << std::endl;

  double IntraSubmitGapTotal = 0.0;
  double SubmitBoundaryGapTotal = 0.0;
  std::cout << "  GPU inter-span gaps (purely GPU-clock, no CPU/fence time):" << std::endl;
  for (size_t g = 0; g < Profile.GpuGapMs.size(); ++g) {
    const bool CrossesSubmit = Profile.GapCrossesSubmit[g];
    std::cout << "    " << vkat::GpuDetector::kGpuStageNames[g] << "->"
              << vkat::GpuDetector::kGpuStageNames[g + 1] << "="
              << Profile.GpuGapMs[g] << " ms"
              << (CrossesSubmit ? "  (submit boundary)" : "") << std::endl;
    (CrossesSubmit ? SubmitBoundaryGapTotal : IntraSubmitGapTotal) += Profile.GpuGapMs[g];
  }
  std::cout << "    (intra-submit gap total = " << IntraSubmitGapTotal
            << " ms, submit-boundary gap total = " << SubmitBoundaryGapTotal << " ms)"
            << std::endl;
  return GpuSpanTotal;
}

// Prints the host's own cost of driving the GPU.
// Profile: the detector's last profile.
// GpuSpanTotal: the summed GPU span time in milliseconds.
inline void PrintHostSubmissionCost(const vkat::GpuDetector::DetectProfile &Profile,
                                    double GpuSpanTotal) {
  std::cout << "  Host-side submission cost (last iteration): begin=" << Profile.CpuBeginMs
            << " ms, submit+wait=" << Profile.CpuSubmitWaitMs
            << " ms, counter_reads=" << Profile.CpuCounterReadMs << " ms, over "
            << Profile.Submits << " submit(s)" << std::endl;
  if (Profile.HasGpuStageBreakdown) {
    std::cout << "    unspanned GPU time (submit+wait minus spans) = "
              << (Profile.CpuSubmitWaitMs - GpuSpanTotal) << " ms" << std::endl;
  }
}

struct DetectionInfo {
  int Id = 0;
  double p[4][2] = {};
};

// Returns the id and corners of each detection, sorted by id.
// Detections: the detections of one frame.
inline std::vector<DetectionInfo> ExtractDetections(const DetectionList &Detections) {
  std::vector<DetectionInfo> Out;
  for (const Detection &Det : Detections) {
    DetectionInfo Info;
    Info.Id = Det.Id;
    for (int c = 0; c < 4; ++c) {
      Info.p[c][0] = Det.p[c][0];
      Info.p[c][1] = Det.p[c][1];
    }
    Out.push_back(Info);
  }
  std::sort(Out.begin(), Out.end(), [](const DetectionInfo &a, const DetectionInfo &b) {
    return a.Id < b.Id;
  });
  return Out;
}

// Returns the ids in the order given, which is ascending for the result of ExtractDetections().
// Detections: the detections.
inline std::vector<int> SortedIds(const std::vector<DetectionInfo> &Detections) {
  std::vector<int> Ids;
  Ids.reserve(Detections.size());
  for (const auto &d : Detections) Ids.push_back(d.Id);
  return Ids;
}

// Prints a labelled list of ids.
// pLabel: the text before the list.
// Ids: the ids.
inline void PrintIds(const char *pLabel, const std::vector<int> &Ids) {
  std::cout << pLabel << ": [";
  for (size_t i = 0; i < Ids.size(); ++i) {
    if (i) std::cout << ", ";
    std::cout << Ids[i];
  }
  std::cout << "]" << std::endl;
}

// Per-tag corner RMS distance, in pixels, for every tag ID present in both `Ours` and `Ref`.
// Corner index i in `Ours` is compared directly with index i in `Ref`.
struct CornerComparison {
  int ComparedTags = 0;
  double MeanRms = 0.0;  // mean over compared tags of that tag's per-corner RMS
  double MaxRms = 0.0;   // worst single tag's per-corner RMS
};

// Compares the corners of the tags present in both lists.
// Ours: our detections, sorted by id.
// Ref: the reference's detections, sorted by id.
inline CornerComparison CompareCorners(const std::vector<DetectionInfo> &Ours,
                                       const std::vector<DetectionInfo> &Ref) {
  CornerComparison Result;
  double SumRms = 0.0;
  size_t oi = 0, ri = 0;
  // Both vectors are sorted by id, so this is a linear merge.
  while (oi < Ours.size() && ri < Ref.size()) {
    if (Ours[oi].Id < Ref[ri].Id) {
      ++oi;
    } else if (Ref[ri].Id < Ours[oi].Id) {
      ++ri;
    } else {
      double SqSum = 0.0;
      for (int c = 0; c < 4; ++c) {
        const double dx = Ours[oi].p[c][0] - Ref[ri].p[c][0];
        const double dy = Ours[oi].p[c][1] - Ref[ri].p[c][1];
        SqSum += dx * dx + dy * dy;
      }
      const double Rms = std::sqrt(SqSum / 4.0);
      SumRms += Rms;
      Result.MaxRms = std::max(Result.MaxRms, Rms);
      ++Result.ComparedTags;
      ++oi;
      ++ri;
    }
  }
  if (Result.ComparedTags > 0) Result.MeanRms = SumRms / Result.ComparedTags;
  return Result;
}

// min/median/max of stage timings collected across --iterations repetitions.
struct Stats {
  double Best = 0.0, Median = 0.0, Worst = 0.0;
};

// Returns the smallest, median (the upper one of two) and largest value; all 0 if there are none.
// Values: the values, in any order.
inline Stats ComputeStats(std::vector<double> Values) {
  Stats s;
  if (Values.empty()) return s;
  std::sort(Values.begin(), Values.end());
  s.Best = Values.front();
  s.Worst = Values.back();
  s.Median = Values[Values.size() / 2];
  return s;
}

// One row of the --csv output.
struct ImageMetrics {
  std::string File;
  uint32_t Width = 0, Height = 0;
  int Iterations = 0;

  Stats GpuTotalMs;
  Stats QuadDecodeMs;
  Stats TagDecodeMs;
  Stats PipelineMs;

  uint32_t CandidateQuads = 0;
  uint32_t BoundaryPoints = 0;
  uint32_t RawBlobs = 0;
  uint32_t SelectedBlobs = 0;
  uint32_t PointCount = 0;
  uint32_t UfIterations = 0;
  bool UfConverged = true;

  bool IdsMatch = false;
  CornerComparison Corners;

  // DP corner-seeding counters; both 0 when DetectorConfig::FitMethod is kPeaks.
  // DpFallbacks/DpAttempts is the fraction of blobs where the combinatorial search ran anyway.
  uint32_t DpAttempts = 0;
  uint32_t DpFallbacks = 0;
};

// Appends one CSV row, writing the header first if the file does not exist yet. Fields are not escaped.
// Only warns if the file cannot be opened.
// Path: the CSV file.
// m: the row's values.
inline void AppendCsvRow(const std::string &Path, const ImageMetrics &m) {
  const bool WriteHeader = !std::ifstream(Path).good();
  std::ofstream f(Path, std::ios::app);
  if (!f) {
    std::cerr << "Warning: could not open --csv path '" << Path << "' for writing." << std::endl;
    return;
  }
  if (WriteHeader) {
    f << "file,width,height,iterations,"
        "gpu_ms_best,gpu_ms_median,gpu_ms_worst,"
        "quad_decode_ms_best,quad_decode_ms_median,"
        "tag_decode_ms_best,tag_decode_ms_median,"
        "pipeline_ms_best,pipeline_ms_median,"
        "candidate_quads,boundary_points,raw_blobs,selected_blobs,points,"
        "uf_iterations,uf_converged,ids_match,"
        "corner_compared_tags,corner_rms_mean,corner_rms_max,"
        "dp_attempts,dp_fallbacks\n";
  }
  f << m.File << ',' << m.Width << ',' << m.Height << ',' << m.Iterations << ','
    << m.GpuTotalMs.Best << ',' << m.GpuTotalMs.Median << ',' << m.GpuTotalMs.Worst << ','
    << m.QuadDecodeMs.Best << ',' << m.QuadDecodeMs.Median << ','
    << m.TagDecodeMs.Best << ',' << m.TagDecodeMs.Median << ','
    << m.PipelineMs.Best << ',' << m.PipelineMs.Median << ','
    << m.CandidateQuads << ',' << m.BoundaryPoints << ',' << m.RawBlobs << ','
    << m.SelectedBlobs << ',' << m.PointCount << ','
    << m.UfIterations << ',' << (m.UfConverged ? 1 : 0) << ',' << (m.IdsMatch ? 1 : 0) << ','
    << m.Corners.ComparedTags << ',' << m.Corners.MeanRms << ',' << m.Corners.MaxRms << ','
    << m.DpAttempts << ',' << m.DpFallbacks << '\n';
}

// A zero-padded frame copy whose pointer and allocation are multiples of `Alignment`, for importing
// with GpuDetector::ImportHostFrame; GetAllocBytes() is the size to pass.
class AlignedFrame {
 public:
  // Makes the aligned copy; throws std::bad_alloc if it cannot be allocated.
  // pSrc: the frame's pixels.
  // Bytes: the frame's size.
  // Alignment: in bytes, a power of two.
  AlignedFrame(const uint8_t *pSrc, size_t Bytes, size_t Alignment) {
    m_AllocBytes = (Bytes + Alignment - 1) / Alignment * Alignment;
#ifdef _WIN32
    m_pData = static_cast<uint8_t *>(_aligned_malloc(m_AllocBytes, Alignment));
#else
    m_pData = static_cast<uint8_t *>(std::aligned_alloc(Alignment, m_AllocBytes));
#endif
    if (m_pData == nullptr) throw std::bad_alloc();
    std::memset(m_pData, 0, m_AllocBytes);
    std::memcpy(m_pData, pSrc, Bytes);
  }

  // Frees the copy.
  ~AlignedFrame() {
#ifdef _WIN32
    _aligned_free(m_pData);
#else
    std::free(m_pData);
#endif
  }
  AlignedFrame(const AlignedFrame &) = delete;
  AlignedFrame &operator=(const AlignedFrame &) = delete;

  // Returns the copy.
  uint8_t *data() const { return m_pData; }

  // Returns the allocation's size in bytes, a multiple of the alignment.
  size_t GetAllocBytes() const { return m_AllocBytes; }

 private:
  uint8_t *m_pData = nullptr;
  size_t m_AllocBytes = 0;
};

// Returns the largest corner distance, in pixels, between each quad in one list and its nearest quad in the other
// (order-insensitive: the GPU does not emit quads in a fixed order). Negative if the counts differ.
// a: the quads to check.
// b: the quads to check against.
inline double MaxQuadDeviation(const std::vector<vkat::DetectedQuad> &a,
                               const std::vector<vkat::DetectedQuad> &b) {
  if (a.size() != b.size()) return -1.0;
  double Worst = 0.0;
  for (const vkat::DetectedQuad &qa : a) {
    double Best = std::numeric_limits<double>::infinity();
    for (const vkat::DetectedQuad &qb : b) {
      double d = 0.0;
      for (int k = 0; k < 4; ++k) {
        d = std::max(d, std::hypot(qa.p[k][0] - qb.p[k][0], qa.p[k][1] - qb.p[k][1]));
      }
      Best = std::min(Best, d);
    }
    Worst = std::max(Worst, Best);
  }
  return Worst;
}

// Writes an "F <index> <count>" line, then one line per decoded tag, sorted by id then centre, with every value at full
// precision.
// Out: the stream to append to.
// Index: the frame number.
// Detections: the frame's detections.
inline void DumpDetections(std::ostream &Out, int Index, const DetectionList &Detections) {
  std::vector<const Detection *> pDetections;
  for (const Detection &Det : Detections) pDetections.push_back(&Det);
  std::sort(pDetections.begin(), pDetections.end(),
            [](const Detection *a, const Detection *b) {
    if (a->Id != b->Id) return a->Id < b->Id;
    return std::lexicographical_compare(a->c, a->c + 2, b->c, b->c + 2);
  });
  Out << "F " << Index << ' ' << pDetections.size() << '\n';
  char Line[512];
  for (const Detection *d : pDetections) {
    std::snprintf(Line, sizeof Line,
                  "%d %d %.9g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g\n", d->Id,
                  d->Hamming, d->DecisionMargin, d->c[0], d->c[1], d->p[0][0], d->p[0][1],
                  d->p[1][0], d->p[1][1], d->p[2][0], d->p[2][1], d->p[3][0], d->p[3][1]);
    Out << Line;
  }
}

// Appends a frame's quads sorted by corner values at full precision, so dumps can be diffed between runs.
// Out: the stream to append to.
// Index: the frame number.
// Quads: the frame's quads.
inline void DumpCanonicalQuads(std::ostream &Out, int Index,
                               std::vector<vkat::DetectedQuad> Quads) {
  std::sort(Quads.begin(), Quads.end(),
            [](const vkat::DetectedQuad &a, const vkat::DetectedQuad &b) {
              return std::lexicographical_compare(&a.p[0][0], &a.p[0][0] + 8, &b.p[0][0],
                                                  &b.p[0][0] + 8);
            });
  Out << "F " << Index << ' ' << Quads.size() << '\n';
  char Line[320];
  for (const vkat::DetectedQuad &q : Quads) {
    std::snprintf(Line, sizeof Line, "%.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g\n", q.p[0][0],
                  q.p[0][1], q.p[1][0], q.p[1][1], q.p[2][0], q.p[2][1], q.p[3][0], q.p[3][1]);
    Out << Line;
  }
}

// Frame ingest A/B: detects from a copied and an imported frame in ABBA order, prints timings, and compares quads
// with the first copy-path frame. Returns the number of frames whose quad count differed.
// Detector: the GPU detector, with pImported already imported.
// QuadDecoder: makes the quads.
// DecodeStage: decodes them.
// pPlain: the frame that is copied on each Detect().
// pImported: the frame that is read in place.
// Width: the frame width in pixels.
// Height: the frame height in pixels.
// ReversedBorder: whether the tags' borders are reversed.
// Iterations: frames in each leg of a round.
// Rounds: the number of ABBA rounds, after 50 untimed frames per path.
inline int RunIngestAb(vkat::GpuDetector &Detector,
                       vkat::QuadDecode &QuadDecoder,
                       vkat::TagDecoder &DecodeStage, const uint8_t *pPlain,
                       const uint8_t *pImported, uint32_t Width, uint32_t Height,
                       bool ReversedBorder, int Iterations, int Rounds = 4) {
  using Clock = std::chrono::steady_clock;
  struct Samples {
    std::vector<double> GpuTotal, Upload, ClearSpan, ThresholdSpan, Pipeline;
  };
  Samples Path[2];  // 0 = copy, 1 = import
  std::vector<vkat::DetectedQuad> Reference;
  bool HaveReference = false;
  int QuadMismatches = 0;
  // Per path: frames whose quad count differed from the reference, and the worst corner deviation
  // (pixels) of any frame whose count matched.
  int CountDiffers[2] = {0, 0};
  double WorstDeviation[2] = {0.0, 0.0};

  auto Run = [&](int Which, int n, bool ShouldRecord) {
    const uint8_t *pFrame = Which == 0 ? pPlain : pImported;
    for (int it = 0; it < n; ++it) {
      const auto t0 = Clock::now();
      Detector.Detect(pFrame);
      const auto &Profile = Detector.GetLastProfile();
      const double GpuTotal = Profile.TotalMs;
      const double Upload = Profile.UploadMs;
      const double ClearSpan = Profile.GpuStageMs[0];
      const double ThresholdSpan = Profile.GpuStageMs[1];
      const std::vector<vkat::DetectedQuad> Quads =
          QuadDecoder.Decode(Detector.LastLineFitPoints);
      DecodeStage.Decode(Quads, pFrame, Width, Height, ReversedBorder);
      const double Pipeline = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
      if (!HaveReference) {
        Reference = Quads;
        HaveReference = true;
      } else {
        const double Dev = MaxQuadDeviation(Quads, Reference);
        if (Dev < 0.0) {
          ++QuadMismatches;
          ++CountDiffers[Which];
        } else {
          WorstDeviation[Which] = std::max(WorstDeviation[Which], Dev);
        }
      }
      if (!ShouldRecord) continue;
      Samples &s = Path[Which];
      s.GpuTotal.push_back(GpuTotal);
      s.Upload.push_back(Upload);
      s.ClearSpan.push_back(ClearSpan);
      s.ThresholdSpan.push_back(ThresholdSpan);
      s.Pipeline.push_back(Pipeline);
    }
  };

  Run(0, 50, false);  // warm-up; the first copy-path frame becomes the reference
  Run(1, 50, false);
  for (int r = 0; r < Rounds; ++r) {
    Run(0, Iterations, true);
    Run(1, Iterations, true);
    Run(1, Iterations, true);
    Run(0, Iterations, true);
  }

  const bool HaveSpans = Detector.GetLastProfile().HasGpuStageBreakdown;
  auto Row = [&](const char *pLabel, std::vector<double> Samples::*Field) {
    const Stats Copy = ComputeStats(Path[0].*Field);
    const Stats Imp = ComputeStats(Path[1].*Field);
    const double Delta = Copy.Median > 0 ? 100.0 * (Imp.Median - Copy.Median) / Copy.Median : 0.0;
    std::printf("  %-22s copy median %8.4f (best %8.4f)   import median %8.4f (best %8.4f)   %+6.1f%%\n",
                pLabel, Copy.Median, Copy.Best, Imp.Median, Imp.Best, Delta);
  };
  std::printf("Ingest A/B, %d rounds x 2 x %d frames per path (ABBA), ms:\n", Rounds, Iterations);
  Row("Detect() total", &Samples::GpuTotal);
  Row("host upload (memcpy)", &Samples::Upload);
  if (HaveSpans) {
    Row("GPU span: clear", &Samples::ClearSpan);
    Row("GPU span: threshold", &Samples::ThresholdSpan);
  } else {
    std::printf("  (GPU span rows skipped: set APRILTAG_VK_TIMESTAMPS=1 or pass --profile)\n");
  }
  Row("pipeline_total", &Samples::Pipeline);
  std::printf(
      "  quads vs the first copy-path frame (%zu quads): frames with a different count: copy %d, "
      "import %d; worst corner deviation: copy %.3g px, import %.3g px\n",
      Reference.size(), CountDiffers[0], CountDiffers[1], WorstDeviation[0],
      WorstDeviation[1]);
  return QuadMismatches;
}

}  // namespace validate
}  // namespace vkat
