// Samples selected Mali counters every PERIOD_US while a command runs; one CSV row per sample.
#include <hwcpipe/counter_database.hpp>
#include <hwcpipe/gpu.hpp>
#include <hwcpipe/sampler.hpp>

#include <signal.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static const char *kNames[] = {
    "GPU active cycles",
    "Programmable core active cycles",
    "Instruction issue starvation cycles",
    "Arithmetic unit issue cycles",
    "Load/store unit issue cycles",
    "Load/store unit read issues",
    "Load/store unit partial read issues",
    "Load/store unit write issues",
    "Load/store unit atomic issues",
    "Load/store unit read bytes from L2 cache",
    "Load/store unit read bytes from external memory",
    "Load/store unit write bytes to L2 memory system",
    "Output external read bytes",
    "Output external write bytes",
    "L2 cache read lookups",
    "Output external read transactions",
    "MMU level 3 lookup TLB misses",
    "Diverged instructions",
    "Arithmetic instructions",
    "Compute tasks",
    "Full warps",
};

// Samples the counters in kNames while a command runs and writes them as CSV. Returns 1 on a usage error, 3 if sampling
// cannot start and otherwise 0.
// Argc: the number of command line arguments.
// pArgv: the sampling period in microseconds, the CSV file, then the command and its arguments.
int main(int Argc, char **pArgv) {
  if (Argc < 4) {
    std::fprintf(stderr, "usage: hwcnt_timeline PERIOD_US OUT.csv cmd [args...]\n");
    return 1;
  }
  const long PeriodUs = std::atol(pArgv[1]);
  FILE *pOut = std::fopen(pArgv[2], "w");
  auto Gpu = hwcpipe::gpu(0);
  auto db = hwcpipe::counter_database{};
  auto Config = hwcpipe::sampler_config(Gpu);
  std::vector<hwcpipe_counter> Chosen;
  std::vector<std::string> ChosenNames;
  hwcpipe::counter_metadata Meta;
  for (const char *pWant : kNames) {
    for (hwcpipe_counter c : db.counters_for_gpu(Gpu)) {
      (void)db.describe_counter(c, Meta);
      if (std::strcmp(Meta.name, pWant) == 0 && !Config.add_counter(c)) {
        Chosen.push_back(c);
        ChosenNames.push_back(pWant);
      }
    }
  }
  auto Sampler = hwcpipe::sampler<>(Config);
  if (Sampler.start_sampling()) return 3;
  (void)Sampler.sample_now();
  std::fprintf(pOut, "t_ns");
  for (auto &n : ChosenNames) std::fprintf(pOut, ",%s", n.c_str());
  std::fprintf(pOut, "\n");

  const pid_t Pid = fork();
  if (Pid == 0) {
    execvp(pArgv[3], pArgv + 3);
    _exit(127);
  }
  timespec Next;
  clock_gettime(CLOCK_MONOTONIC, &Next);
  int ExitStatus = 0;
  hwcpipe::counter_sample Sample;
  while (waitpid(Pid, &ExitStatus, WNOHANG) == 0) {
    Next.tv_nsec += PeriodUs * 1000;
    while (Next.tv_nsec >= 1000000000) {
      Next.tv_nsec -= 1000000000;
      ++Next.tv_sec;
    }
    clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &Next, nullptr);
    if (Sampler.sample_now()) continue;
    bool First = true;
    for (hwcpipe_counter c : Chosen) {
      if (Sampler.get_counter_value(c, Sample)) continue;
      if (First) {
        std::fprintf(pOut, "%llu", static_cast<unsigned long long>(Sample.timestamp));
        First = false;
      }
      if (Sample.type == hwcpipe::counter_sample::type::uint64) {
        std::fprintf(pOut, ",%llu", static_cast<unsigned long long>(Sample.value.uint64));
      } else {
        std::fprintf(pOut, ",%.6g", Sample.value.float64);
      }
    }
    std::fprintf(pOut, "\n");
  }
  (void)Sampler.stop_sampling();
  std::fclose(pOut);
  return 0;
}
