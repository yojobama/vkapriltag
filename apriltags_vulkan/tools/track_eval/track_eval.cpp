// Runs a list of frames as a video sequence through TrackingDetector in several modes (full detector
// on every frame, keyframe tracking, asynchronous tracking, each with or without the wide capture),
// interleaved over rounds, and reports per-frame times, the path each frame took and the detections.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <sys/resource.h>
#endif

#include "vkapriltag/TrackingDetector.h"
#include "vkapriltag/apriltag_family.h"
#include "vkapriltag/common/pgm_io.h"
#include "vkapriltag/vk/Context.h"

namespace {

using Clock = std::chrono::steady_clock;

// Returns the value at a quantile of the sorted values, by nearest rank, or 0 if there are none.
// v: the values, in any order.
// q: the quantile, 0 to 1.
double Percentile(std::vector<double> v, double q) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  return v[std::min(v.size() - 1, static_cast<size_t>(q * static_cast<double>(v.size() - 1) + 0.5))];
}

// Returns the user plus kernel CPU seconds of this process.
double ProcessCpuSeconds() {
#ifdef _WIN32
  FILETIME Create, Exit, Kernel, User;
  GetProcessTimes(GetCurrentProcess(), &Create, &Exit, &Kernel, &User);
  auto Sec = [](const FILETIME &f) {
    return static_cast<double>((static_cast<unsigned long long>(f.dwHighDateTime) << 32) | f.dwLowDateTime) * 1e-7;
  };
  return Sec(Kernel) + Sec(User);
#else
  rusage r;
  getrusage(RUSAGE_SELF, &r);
  return static_cast<double>(r.ru_utime.tv_sec + r.ru_stime.tv_sec) +
         static_cast<double>(r.ru_utime.tv_usec + r.ru_stime.tv_usec) * 1e-6;
#endif
}

// Returns one frame's detections as text: an "F <index> <count>" line, then one line per detection, sorted by id.
// Index: the frame number.
// z: the frame's detections.
std::string DetsText(int Index, const vkat::DetectionList &z) {
  std::vector<const vkat::Detection *> pDetections;
  for (const vkat::Detection &d : z) pDetections.push_back(&d);
  std::sort(pDetections.begin(), pDetections.end(), [](auto *a, auto *b) { return a->Id < b->Id; });
  std::ostringstream Out;
  Out << "F " << Index << ' ' << pDetections.size() << '\n';
  char Line[512];
  for (const auto *d : pDetections) {
    std::snprintf(Line, sizeof Line, "%d %d %.6g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g\n", d->Id,
                  d->Hamming, d->DecisionMargin, d->c[0], d->c[1], d->p[0][0], d->p[0][1], d->p[1][0],
                  d->p[1][1], d->p[2][0], d->p[2][1], d->p[3][0], d->p[3][1]);
    Out << Line;
  }
  return Out.str();
}

struct Sample {
  double ms;
  int Path;  // 0 full, 1 tracked
};

struct ModeStats {
  std::vector<Sample> Samples;
  double CpuS = 0.0;
  double WallS = 0.0;
  uint64_t Frames = 0;
  uint64_t BackgroundRuns = 0, TentativeAccepted = 0, TentativeRejected = 0, TracksDropped = 0;
  double CopyMs = 0.0;
};

struct Mode {
  std::string Name;
  bool Enabled, Async, DropLost;
};

// Fills in the settings of a named mode. Returns false if the name is not full, key, async or asyncsync.
// Name: the mode's name.
// m: receives the settings.
bool ParseMode(const std::string &Name, Mode *m) {
  *m = {Name, Name != "full", Name == "async" || Name == "asyncsync", Name != "asyncsync"};
  return Name == "full" || Name == "key" || Name == "async" || Name == "asyncsync";
}

}  // namespace

// Runs the frames through each mode and prints the summaries. Returns 1 on a failure and 2 on a usage error.
// Argc: the number of command line arguments.
// pArgv: the options given in the usage message.
int main(int Argc, char **pArgv) {
  using namespace vkat;
  std::string List, Prefix, TagFamily = "tag36h11", ModeList = "full,key,async";
  int Rounds = 4, DumpRounds = 1;
  double GapMs = 0.0;
  bool SpinGap = false;
  uint32_t Decimation = 2;
  TrackingConfig tc;
  try {
    for (int i = 1; i < Argc; ++i) {
      const std::string a = pArgv[i];
      auto Next = [&]() -> std::string {
        if (i + 1 >= Argc) throw std::runtime_error("missing value for " + a);
        return pArgv[++i];
      };
      if (a == "--list") List = Next();
      else if (a == "--out-prefix") Prefix = Next();
      else if (a == "--rounds") Rounds = std::max(1, std::stoi(Next()));
      else if (a == "--dump-rounds") DumpRounds = std::max(1, std::stoi(Next()));
      else if (a == "--gap-ms") GapMs = std::stod(Next());
      else if (a == "--spin-gap") SpinGap = true;
      else if (a == "--decimation") Decimation = static_cast<uint32_t>(std::stoi(Next()));
      else if (a == "--keyframe") tc.KeyframeInterval = static_cast<uint32_t>(std::stoi(Next()));
      else if (a == "--modes") ModeList = Next();
      else if (a == "--async-interval") tc.AsyncInterval = static_cast<uint32_t>(std::max(1, std::stoi(Next())));
      else if (a == "--bg-threads") tc.AsyncThreads = static_cast<uint32_t>(std::max(0, std::stoi(Next())));
      else if (a == "--no-copy") tc.AsyncCopy = false;
      else if (a == "--family") TagFamily = Next();
      else throw std::runtime_error("unknown argument " + a);
    }
  } catch (const std::exception &e) {
    std::cerr << e.what() << "\nusage: track_eval --list files.txt [--out-prefix p] [--rounds N] [--dump-rounds N] [--gap-ms ms]\n"
                             "  [--decimation N] [--keyframe K] [--modes full,key,async,asyncsync] [--async-interval N]\n"
                             "  [--bg-threads N] [--no-copy] [--family name]\n";
    return 2;
  }
  std::vector<Mode> Modes;
  {
    std::istringstream in(ModeList);
    for (std::string Tok; std::getline(in, Tok, ',');) {
      Mode m;
      if (!ParseMode(Tok, &m)) {
        std::cerr << "unknown mode " << Tok << "\n";
        return 2;
      }
      Modes.push_back(m);
    }
  }
  std::vector<std::vector<uint8_t>> Frames;
  uint32_t Width = 0, Height = 0;
  {
    std::ifstream in(List);
    if (!in) {
      std::cerr << "cannot open " << List << "\n";
      return 1;
    }
    for (std::string Line; std::getline(in, Line);) {
      while (!Line.empty() && (Line.back() == '\r' || Line.back() == ' ')) Line.pop_back();
      if (Line.empty()) continue;
      Frames.emplace_back();
      uint32_t w = 0, h = 0;
      if (!LoadGreyPgm(Line, &Frames.back(), &w, &h)) {
        std::cerr << "cannot load " << Line << "\n";
        return 1;
      }
      if (Frames.size() == 1) {
        Width = w;
        Height = h;
      } else if (w != Width || h != Height) {
        std::cerr << "error: " << Line << " is " << w << "x" << h << " but the first frame is " << Width << "x"
                  << Height << "; all frames must have the same size\n";
        return 1;
      }
    }
  }
  if (Frames.empty()) {
    std::cerr << "error: no frames in " << List << "\n";
    return 1;
  }
  const vkat::Family *tf = nullptr;
  if (!SetupTagFamily(&tf, TagFamily.c_str())) return 1;
  int rc = 0;
  try {
    vk::Context Ctx;
    TagDecoderConfig DecoderConfig;
    DecoderConfig.pFamilies = {tf};
    DecoderConfig.RefineQuadEdges = true;
    DetectorConfig Config;
    Config.Width = Width;
    Config.Height = Height;
    Config.Decimation = Decimation;
    Config.TagWidth = static_cast<uint32_t>(tf->WidthAtBorder);
    Config.ReversedBorder = tf->ReversedBorder;
    Config.NormalBorder = !tf->ReversedBorder;
    tc.Enabled = true;
    TrackingDetector Det(Ctx, DecoderConfig, Config, tc);
    const TrackingConfig Base = Det.GetTracking();

    const size_t nm = Modes.size();
    std::vector<ModeStats> Stats(nm);
    std::vector<std::vector<std::vector<double>>> FrameMs(nm, std::vector<std::vector<double>>(Frames.size()));
    for (int Round = -1; Round < Rounds; ++Round) {
      for (size_t Slot = 0; Slot < nm; ++Slot) {
        // Rotates the order each round, and reverses every other one.
        const size_t r = static_cast<size_t>(Round + 1);
        const size_t mi = (r & 1) ? (nm - 1 - (Slot + r / 2) % nm) : (Slot + r / 2) % nm;
        const Mode &m = Modes[mi];
        Det.GetTracking() = Base;
        Det.GetTracking().Enabled = m.Enabled;
        Det.GetTracking().Async = m.Async;
        Det.GetTracking().AsyncDropLost = m.DropLost;
        Det.Reset();
        const bool Dump = Round >= 0 && Round < DumpRounds && !Prefix.empty();
        std::vector<std::string> Text;
        const TrackingDetector::Stats Before = Det.GetStats();
        const double Cpu0 = ProcessCpuSeconds();
        const auto Wall0 = Clock::now();
        for (size_t n = 0; n < Frames.size(); ++n) {
          if (GapMs > 0 && SpinGap) {
            const auto Until = Clock::now() + std::chrono::microseconds(int(GapMs * 1000));
            while (Clock::now() < Until) {
            }
          } else if (GapMs > 0) {
            std::this_thread::sleep_for(std::chrono::microseconds(int(GapMs * 1000)));
          }
          const auto t0 = Clock::now();
          const DetectionList &Detections = Det.Detect(Frames[n].data());
          const auto t1 = Clock::now();
          const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
          if (Round >= 0) {
            Stats[mi].Samples.push_back({ms, static_cast<int>(Det.GetLastPath())});
            FrameMs[mi][n].push_back(ms);
          }
          if (Dump) {
            char Tail[64];
            std::snprintf(Tail, sizeof Tail, "# path %d ms %.4f\n", static_cast<int>(Det.GetLastPath()), ms);
            Text.push_back(DetsText(int(n), Detections) + Tail);
          }
        }
        const double Wall = std::chrono::duration<double>(Clock::now() - Wall0).count();
        const double Cpu = ProcessCpuSeconds() - Cpu0;
        Det.WaitBackground();
        if (Round >= 0) {
          const TrackingDetector::Stats &After = Det.GetStats();
          Stats[mi].CpuS += Cpu;
          Stats[mi].WallS += Wall;
          Stats[mi].Frames += Frames.size();
          Stats[mi].BackgroundRuns += After.BackgroundRuns - Before.BackgroundRuns;
          Stats[mi].TentativeAccepted += After.TentativeAccepted - Before.TentativeAccepted;
          Stats[mi].TentativeRejected += After.TentativeRejected - Before.TentativeRejected;
          Stats[mi].TracksDropped += After.TracksDropped - Before.TracksDropped;
          Stats[mi].CopyMs += After.CopyMs - Before.CopyMs;
        }
        if (Dump) {
          const std::string File = Prefix + "_" + m.Name + (Round == 0 ? "" : "_r" + std::to_string(Round)) + ".txt";
          std::ofstream Out(File, std::ios::trunc);
          for (const std::string &t : Text) Out << t;
        }
      }
    }
    for (size_t mi = 0; mi < nm; ++mi) {
      std::vector<double> All, ByPath[2];
      for (const Sample &s : Stats[mi].Samples) {
        All.push_back(s.ms);
        ByPath[s.Path].push_back(s.ms);
      }
      const double Total = static_cast<double>(All.size());
      std::printf("SUMMARY mode=%s frames=%zu median_ms=%.4f p95_ms=%.4f max_ms=%.4f mean_ms=%.4f cpu_ms_per_frame=%.4f",
                  Modes[mi].Name.c_str(), Frames.size(), Percentile(All, 0.5), Percentile(All, 0.95),
                  All.empty() ? 0.0 : *std::max_element(All.begin(), All.end()),
                  All.empty() ? 0.0 : std::accumulate(All.begin(), All.end(), 0.0) / Total,
                  Stats[mi].Frames ? 1000.0 * Stats[mi].CpuS / static_cast<double>(Stats[mi].Frames) : 0.0);
      const char *pNames[2] = {"full", "tracked"};
      for (int p = 0; p < 2; ++p) {
        std::printf(" %s=%.1f%%(med %.4f)", pNames[p], 100.0 * static_cast<double>(ByPath[p].size()) / Total,
                    Percentile(ByPath[p], 0.5));
      }
      if (Modes[mi].Async) {
        const double Runs = static_cast<double>(std::max<uint64_t>(Stats[mi].BackgroundRuns, 1));
        std::printf(" bg_runs=%.1f/round tent_ok=%.1f tent_rej=%.1f dropped=%.1f copy_us=%.1f",
                    static_cast<double>(Stats[mi].BackgroundRuns) / Rounds,
                    static_cast<double>(Stats[mi].TentativeAccepted) / Rounds,
                    static_cast<double>(Stats[mi].TentativeRejected) / Rounds,
                    static_cast<double>(Stats[mi].TracksDropped) / Rounds, 1000.0 * Stats[mi].CopyMs / Runs);
      }
      std::printf("\n");
    }
  } catch (const std::exception &e) {
    std::cerr << "error: " << e.what() << "\n";
    rc = 1;
  }
  TeardownTagFamily(&tf, TagFamily.c_str());
  return rc;
}
