#include <thread>
#include <chrono>
#include <cstdlib>
// vkapriltag driven like avk_eval: the same images, timing loop and dump format.
// Per frame: Detect() (upload, dispatch, wait, readback) as the GPU part, then QuadDecode + TagDecoder.
// --ref runs the unmodified libapriltag CPU detector instead (apriltag_detector_detect).
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define STB_IMAGE_IMPLEMENTATION
#include "eval_common.h"

#include <memory>
#include <thread>

#include "vkapriltag/Detector.h"
#include "vkapriltag/TagDecoder.h"
#include "vkapriltag/common/Options.h"
#include "vkapriltag/common/Profiler.h"
#include "vkapriltag/apriltag_family.h"
#include "vkapriltag/gpu/GpuDetector.h"
#include "vkapriltag/gpu/GpuPolisher.h"
#include "vkapriltag/gpu/GpuRefiner.h"
#include "vkapriltag/gpu/MultiLevelDetector.h"
#include "vkapriltag/gpu/QuadDecode.h"
#include "vkapriltag/vk/Context.h"

#ifdef VKAPRILTAG_VK_EVAL_REF
#include "vk_eval_ref.h"
#endif

namespace {

// Returns the detections in the form WriteDets() takes.
// z: the detections of one frame.
std::vector<eval::Det> ToDets(const vkat::DetectionList &z) {
  std::vector<eval::Det> Detections;
  for (const vkat::Detection &d : z) {
    eval::Det e{d.Id, d.Hamming, d.DecisionMargin, {d.c[0], d.c[1]}, {}};
    for (int k = 0; k < 4; ++k) {
      e.p[k][0] = d.p[k][0];
      e.p[k][1] = d.p[k][1];
    }
    Detections.push_back(e);
  }
  return Detections;
}

}  // namespace

// Runs the listed images through the chosen detector and prints timings. Returns 0, 1 on a failure or 2 on a usage
// error.
// Argc: the number of command line arguments.
// pArgv: the options given in the usage message.
int main(int Argc, char **pArgv) {
  std::string List, OutPath;
  int Iterations = 1, Warmup = 0;
  uint32_t Decimation = 1, Threads = 0;
  bool Ref = false;
  bool Facade = false;  // runs the public Detector instead of composing the stages
  bool SmallRescue = false, HullQuad = false, Polish = false;
  bool GpuRefine = false, GpuPolish = false, Thresholder = false;
  std::string TagFamily = "tag36h11";
  std::string LevelsArg;  // "4b:28:0,2b:14:40,1:8:20": decimation[b]:min tag px:max tag px per level
  for (int i = 1; i < Argc; i++) {
    const std::string a = pArgv[i];
    auto Next = [&]() -> std::string {
      if (i + 1 >= Argc) throw std::runtime_error("missing value for " + a);
      return pArgv[++i];
    };
    if (a == "--list") List = Next();
    else if (a == "--out") OutPath = Next();
    else if (a == "--iterations") Iterations = std::max(1, std::stoi(Next()));
    else if (a == "--warmup") Warmup = std::max(0, std::stoi(Next()));
    else if (a == "--decimation") Decimation = uint32_t(std::max(1, std::stoi(Next())));
    else if (a == "--threads") Threads = uint32_t(std::max(0, std::stoi(Next())));
    else if (a == "--ref") Ref = true;
    else if (a == "--facade") Facade = true;
    else if (a == "--small-rescue") SmallRescue = true;
    else if (a == "--hull-quad") HullQuad = true;
    else if (a == "--polish") Polish = true;
    else if (a == "--gpu-refine") GpuRefine = true;
    else if (a == "--gpu-polish") GpuPolish = true;
    else if (a == "--cpu-threshold") Thresholder = true;
    else if (a == "--set") {
      const std::string Setting = Next();
      const size_t Equals = Setting.find('=');
      if (Equals == std::string::npos) {
        std::cerr << "error: --set takes name=value\n";
        return 2;
      }
      try {
        vkat::Options::Override(Setting.substr(0, Equals).c_str(), Setting.c_str() + Equals + 1);
      } catch (const std::logic_error &e) {
        std::cerr << "error: " << e.what() << "\n";
        return 2;
      }
    }
    else if (a == "--family") TagFamily = Next();
    else if (a == "--levels") LevelsArg = Next();
    else if (a == "--list-options") {
      std::fputs(vkat::OptionsMarkdown().c_str(), stdout);
      return 0;
    } else if (a == "--list-option-names") {
      for (const auto &d : vkat::OptionTable()) std::printf("%s\n", d.pName);
      return 0;
    } else {
      std::cerr << "usage: vk_eval --list files.txt [--out dets.txt] [--iterations N] [--warmup N] "
                   "[--decimation N] [--threads N] [--family NAME] [--levels SPEC] [--ref] [--facade] [--small-rescue] "
                   "[--hull-quad] [--polish] [--gpu-refine] [--gpu-polish] [--cpu-threshold] [--set name=value] "
                   "| --list-options | --list-option-names\n";
      return 2;
    }
  }
  const bool Tracing = vkat::prof::EnableFromEnv();
  const vkat::Family *tf = nullptr;
  if (!SetupTagFamily(&tf, TagFamily.c_str())) return 1;
  int rc = 0;
  try {
    const std::vector<std::string> Paths = eval::ReadList(List);
    std::ofstream Out;
    if (!OutPath.empty()) Out.open(OutPath, std::ios::trunc);
    std::vector<double> AllTotal;

    if (Ref) {
#ifdef VKAPRILTAG_VK_EVAL_REF
      RunReference(Paths, TagFamily, Decimation, Threads, Warmup, Iterations, Out.is_open() ? &Out : nullptr, &AllTotal);
#else
      throw std::runtime_error("--ref needs a build with VKAPRILTAG_UPSTREAM_VALIDATION=ON");
#endif
    } else if (Facade) {
      if (!LevelsArg.empty()) throw std::runtime_error("--facade does not take --levels");
      std::unique_ptr<vkat::Detector> pDetector;
      vkat::DetectorOptions DetectorSettings;
      DetectorSettings.Families = {TagFamily};
      DetectorSettings.Decimation = Decimation;
      DetectorSettings.CpuThreads = Threads;
      DetectorSettings.SmallTagRescue = SmallRescue;
      DetectorSettings.HullQuad = HullQuad;
      DetectorSettings.Polish = Polish;
      DetectorSettings.GpuRefine = GpuRefine;
      DetectorSettings.GpuPolish = GpuPolish;
      DetectorSettings.CpuThreshold = Thresholder;
      std::printf("vkapriltag facade, decimation %u, cpu threads %u (0 = all)\n", Decimation, Threads);
      for (size_t n = 0; n < Paths.size(); n++) {
        eval::Image Im = eval::LoadGrey(Paths[n]);
        if (!pDetector || DetectorSettings.Width != uint32_t(Im.Width) || DetectorSettings.Height != uint32_t(Im.Height)) {
          pDetector.reset();
          DetectorSettings.Width = uint32_t(Im.Width);
          DetectorSettings.Height = uint32_t(Im.Height);
          pDetector = std::make_unique<vkat::Detector>(DetectorSettings);
        }
        eval::Timings t;
        size_t Candidates = 0;
        std::vector<eval::Det> Detections;
        for (int it = 0; it < Warmup + Iterations; it++) {
          if (const char *g = std::getenv("VK_EVAL_GAP_MS")) std::this_thread::sleep_for(std::chrono::microseconds(int(std::atof(g) * 1000)));
          const vkat::Result &r = pDetector->Detect(Im.Grey.data());
          Candidates = r.FrameTiming.Candidates;
          Detections = ToDets(r.Detections);
          if (it >= Warmup) t.Add(r.FrameTiming.GpuMs, r.FrameTiming.QuadMs + r.FrameTiming.DecodeMs);
        }
        if (Iterations > 1) eval::PrintTimings(Paths[n], t, Candidates, Detections.size());
        AllTotal.push_back(eval::Median(t.Total));
        if (Out.is_open()) eval::WriteDets(Out, int(n), Detections);
      }
    } else {
      vkat::vk::Context Ctx;
      vkat::TagDecoderConfig DecoderConfig;
      DecoderConfig.pFamilies = {tf};
      DecoderConfig.RefineQuadEdges = true;
      std::unique_ptr<vkat::GpuDetector> pDetector;
      std::unique_ptr<vkat::MultiLevelDetector> pMulti;
      std::vector<vkat::LevelSpec> LevelSpecs;
      for (size_t Pos = 0; Pos < LevelsArg.size();) {
        size_t End = LevelsArg.find(',', Pos);
        if (End == std::string::npos) End = LevelsArg.size();
        const std::string Item = LevelsArg.substr(Pos, End - Pos);
        vkat::LevelSpec Spec;
        char *pRest = nullptr;
        Spec.Decimation = uint32_t(std::strtoul(Item.c_str(), &pRest, 10));
        if (*pRest == 'b') {
          Spec.Box = true;
          ++pRest;
        }
        if (*pRest == ':') Spec.MinTagPixels = uint32_t(std::strtoul(pRest + 1, &pRest, 10));
        if (*pRest == ':') Spec.MaxTagPixels = uint32_t(std::strtoul(pRest + 1, &pRest, 10));
        LevelSpecs.push_back(Spec);
        Pos = End + 1;
      }
      if (!LevelSpecs.empty()) {
        Decimation = 1;
        for (const auto &l : LevelSpecs) Decimation = std::max(Decimation, l.Decimation);
      }
      std::shared_ptr<vkat::WorkerPool> pPool;
      std::unique_ptr<vkat::QuadDecode> pQuadDecode;
      std::unique_ptr<vkat::TagDecoder> pTagDecoder;
      vkat::DetectorConfig Config;
      std::printf("vkapriltag, decimation %u, cpu threads %u (0 = all)\n", Decimation, Threads);
      for (size_t n = 0; n < Paths.size(); n++) {
        eval::Image Im = eval::LoadGrey(Paths[n]);
        if ((!pDetector && !pMulti) || Config.Width != uint32_t(Im.Width) || Config.Height != uint32_t(Im.Height)) {
          pTagDecoder.reset();
          pQuadDecode.reset();
          pPool.reset();
          pDetector.reset();
          pMulti.reset();
          Config = vkat::DetectorConfig{};
          Config.Width = uint32_t(Im.Width);
          Config.Height = uint32_t(Im.Height);
          Config.Decimation = Decimation;
          Config.SmallTagRescue = SmallRescue;
          Config.HullQuad = HullQuad;
          Config.GpuRefine = GpuRefine;
          Config.GpuPolish = GpuPolish;
          Config.CpuThreshold = Thresholder;
          Config.TagWidth = uint32_t(tf->WidthAtBorder);
          Config.ReversedBorder = tf->ReversedBorder;
          Config.NormalBorder = !tf->ReversedBorder;
          Config.CpuThreads = Threads;
          pPool = vkat::MakeWorkerPool(Config);
          if (!LevelSpecs.empty()) {
            pMulti = std::make_unique<vkat::MultiLevelDetector>(Ctx, Config, LevelSpecs);
          } else {
            pDetector = std::make_unique<vkat::GpuDetector>(Ctx, Config);
            pQuadDecode = std::make_unique<vkat::QuadDecode>(Config, pPool);
            pDetector->SetDecimationPool(pPool);
          }
          pTagDecoder = std::make_unique<vkat::TagDecoder>(
              DecoderConfig, Decimation, Threads, 0.0f, vkat::WorkerPoolOptions(), false,
              Config.SmallTagRescue, pPool);
          pTagDecoder->SetPolish(Polish);
          if (pDetector) {
            auto pRefiner = vkat::GpuRefiner::Create(Ctx, pDetector->GetLane(), Config);
            pDetector->SetRefiner(pRefiner);
            pTagDecoder->SetGpuRefiner(pRefiner);
            if (pTagDecoder->IsPolish()) pTagDecoder->SetGpuPolisher(vkat::GpuPolisher::Create(Ctx, pDetector->GetLane(), Config));
          }
        }
        eval::Timings t;
        const vkat::DetectionList *pDetections = nullptr;
        size_t Candidates = 0;
        for (int it = 0; it < Warmup + Iterations; it++) {
          if (const char *g = std::getenv("VK_EVAL_GAP_MS")) std::this_thread::sleep_for(std::chrono::microseconds(int(std::atof(g) * 1000)));
          const auto t0 = eval::Clock::now();
          std::vector<vkat::DetectedQuad> Quads;
          if (pMulti) {
            Quads = pMulti->Detect(Im.Grey.data());
          } else {
            pDetector->Detect(Im.Grey.data());
          }
          const auto t1 = eval::Clock::now();
          if (!pMulti) Quads = pQuadDecode->Decode(pDetector->LastLineFitPoints);
          pDetections = &pTagDecoder->Decode(Quads, Im.Grey.data(), Im.Width, Im.Height, Config.ReversedBorder);
          const auto t2 = eval::Clock::now();
          Candidates = Quads.size();
          if (it >= Warmup) t.Add(eval::Ms(t0, t1), eval::Ms(t1, t2));
        }
        if (Iterations > 1) eval::PrintTimings(Paths[n], t, Candidates, pDetections->size());
        AllTotal.push_back(eval::Median(t.Total));
        // The TagDecoder owns the detections.
        if (Out.is_open()) eval::WriteDets(Out, int(n), ToDets(*pDetections));
      }
      pTagDecoder.reset();
    }
    std::printf("images=%zu median_total=%.4f ms\n", Paths.size(), eval::Median(AllTotal));
  } catch (const std::exception &e) {
    std::cerr << "error: " << e.what() << "\n";
    rc = 1;
  }
  if (Tracing) vkat::prof::WriteTrace(vkat::prof::EnvTracePath());
  TeardownTagFamily(&tf, TagFamily.c_str());
  return rc;
}
