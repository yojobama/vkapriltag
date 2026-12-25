// Measures the cost of a pipeline barrier: K independent dispatches are replayed with no barrier, an
// execution-only barrier or a memory barrier between them, and frame-time slopes are compared.
// Usage: bench_barrier [--spv <file>] [--rounds N] [--replays N] [--queue-family N]
#include <stdexcept>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "vkapriltag/vk/Buffer.h"
#include "vkapriltag/vk/ComputePipeline.h"
#include "vkapriltag/vk/Context.h"

#ifndef BARRIER_PROBE_SPV
#define BARRIER_PROBE_SPV "barrier_probe.comp.spv"
#endif

namespace {

using namespace vkat;
using Clock = std::chrono::steady_clock;

enum Variant { kNone = 0, kExec = 1, kMem = 2, kVariants = 3 };
const char *kVariantName[kVariants] = {"none", "exec-only", "memory"};

struct Config {
  uint32_t Elements;
  int k;
  Variant BenchVariant;
  VkCommandBuffer Cmd = VK_NULL_HANDLE;
  std::vector<double> RoundMedianUs;
};

// Returns the middle element of the sorted values (the upper one of two), or 0 if there are none.
// v: the values, in any order.
double Median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v.empty() ? 0.0 : v[v.size() / 2];
}

}  // namespace

// Records each variant, times the replays and prints the results. Returns 2 on an unknown argument; throws on failure.
// Argc: the number of command line arguments.
// pArgv: the options listed at the top of the file.
int Run(int Argc, char **pArgv) {
  std::string Spv = BARRIER_PROBE_SPV;
  int Rounds = 7, Replays = 60, Family = -1;
  for (int i = 1; i < Argc; ++i) {
    const std::string a = pArgv[i];
    if (a == "--spv" && i + 1 < Argc) Spv = pArgv[++i];
    else if (a == "--rounds" && i + 1 < Argc) Rounds = std::atoi(pArgv[++i]);
    else if (a == "--replays" && i + 1 < Argc) Replays = std::atoi(pArgv[++i]);
    else if (a == "--queue-family" && i + 1 < Argc) Family = std::atoi(pArgv[++i]);
    else { std::cerr << "unknown argument " << a << "\n"; return 2; }
  }

  vk::ContextOptions Options;
  Options.QueueFamily = Family;
  vk::Context Ctx(Options);
  std::unique_ptr<vk::Lane> pLane = Ctx.CreateLane(0);

  const uint32_t Sizes[] = {1, 16384, 262144, 1048576};
  const int ks[] = {16, 144};
  vk::Buffer Buf(Ctx, 1048576 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, vk::MemoryKind::kDeviceLocal);
  vk::WorkgroupSize wg{Ctx.GetCaps().Wg1d, 1, 1};
  vk::ComputePipeline Pipe(Ctx, vk::ShaderSource(Spv), {Buf.Get()}, 4, wg);

  std::vector<Config> Configs;
  for (uint32_t s : Sizes)
    for (int k : ks)
      for (int v = 0; v < kVariants; ++v) Configs.push_back({s, k, static_cast<Variant>(v)});

  for (Config &c : Configs) {
    c.Cmd = pLane->BeginPersistentCommands();
    for (int i = 0; i < c.k; ++i) {
      Pipe.Dispatch1D(c.Cmd, c.Elements, &c.Elements, vk::BarrierKind::kNone);
      if (c.BenchVariant == kMem) {
        vk::ComputePipeline::Barrier(c.Cmd, vk::BarrierKind::kCompute);
      } else if (c.BenchVariant == kExec) {
        vkCmdPipelineBarrier(c.Cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 0,
                             nullptr);
      }
    }
    pLane->EndCommands(c.Cmd);
  }

  for (int r = 0; r < Rounds; ++r) {
    for (Config &c : Configs) {
      std::vector<double> t;
      for (int i = 0; i < Replays + 10; ++i) {
        const auto t0 = Clock::now();
        pLane->SubmitPersistentAndWait(c.Cmd);
        const auto t1 = Clock::now();
        if (i >= 10) t.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
      }
      c.RoundMedianUs.push_back(Median(t));
    }
  }

  auto Cell = [&](uint32_t s, int k, Variant v) {
    for (const Config &c : Configs)
      if (c.Elements == s && c.k == k && c.BenchVariant == v) return Median(c.RoundMedianUs);
    return 0.0;
  };

  std::cout << "device: " << Ctx.GetCaps().Name << "  wg1d=" << Ctx.GetCaps().Wg1d << "  rounds=" << Rounds
            << " replays=" << Replays << "\n";
  std::cout << "frame time (us, median of round medians) at K=" << ks[0] << " and K=" << ks[1]
            << " dispatches, and the per-dispatch slope\n";
  std::printf("%10s | %-9s | %9s %9s | %12s | %s\n", "elements", "variant", "K=16", "K=144",
              "us/dispatch", "barrier cost vs none (us)");
  for (uint32_t s : Sizes) {
    const double SlopeNone = (Cell(s, ks[1], kNone) - Cell(s, ks[0], kNone)) / (ks[1] - ks[0]);
    for (int v = 0; v < kVariants; ++v) {
      const double a = Cell(s, ks[0], static_cast<Variant>(v));
      const double b = Cell(s, ks[1], static_cast<Variant>(v));
      const double Slope = (b - a) / (ks[1] - ks[0]);
      std::printf("%10u | %-9s | %9.1f %9.1f | %12.3f | %s%.3f\n", s, kVariantName[v], a, b, Slope,
                  v == 0 ? "" : "+", Slope - SlopeNone);
    }
  }
  std::cout << "round-to-round spread of the memory variant at K=144, 262144 elements (us):";
  for (const Config &c : Configs)
    if (c.Elements == 262144 && c.k == 144 && c.BenchVariant == kMem)
      for (double m : c.RoundMedianUs) std::printf(" %.1f", m);
  std::cout << "\n";

  for (Config &c : Configs) pLane->FreePersistentCommands(c.Cmd);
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
