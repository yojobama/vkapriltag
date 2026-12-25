// Runs a command and prints every Mali hardware counter over its lifetime.
#include <hwcpipe/counter_database.hpp>
#include <hwcpipe/gpu.hpp>
#include <hwcpipe/sampler.hpp>

#include <sys/wait.h>
#include <unistd.h>

#include <cstdio>
#include <vector>

// Runs a command and prints each counter's value. Returns the command's exit status, or 1 to 4 on a usage, GPU, sampler
// or command failure.
// Argc: the number of command line arguments.
// pArgv: the command to run and its arguments.
int main(int Argc, char **pArgv) {
  if (Argc < 2) {
    std::fprintf(stderr, "usage: hwcnt_run cmd [args...]\n");
    return 1;
  }
  auto Gpu = hwcpipe::gpu(0);
  if (!Gpu) return 2;
  std::fprintf(stderr, "cores=%u bus_width=%u\n", static_cast<unsigned>(Gpu.num_shader_cores()),
               static_cast<unsigned>(Gpu.bus_width()));
  auto db = hwcpipe::counter_database{};
  auto Config = hwcpipe::sampler_config(Gpu);
  std::vector<hwcpipe_counter> Counters;
  for (hwcpipe_counter c : db.counters_for_gpu(Gpu)) {
    if (!Config.add_counter(c)) Counters.push_back(c);
  }
  auto Sampler = hwcpipe::sampler<>(Config);
  if (auto ec = Sampler.start_sampling()) {
    std::fprintf(stderr, "start_sampling: %s\n", ec.message().c_str());
    return 3;
  }
  (void)Sampler.sample_now();
  const pid_t Pid = fork();
  if (Pid == 0) {
    execvp(pArgv[1], pArgv + 1);
    _exit(127);
  }
  int ExitStatus = 0;
  waitpid(Pid, &ExitStatus, 0);
  (void)Sampler.sample_now();
  hwcpipe::counter_metadata Meta;
  hwcpipe::counter_sample Sample;
  for (hwcpipe_counter c : Counters) {
    if (Sampler.get_counter_value(c, Sample)) continue;
    (void)db.describe_counter(c, Meta);
    if (Sample.type == hwcpipe::counter_sample::type::uint64) {
      std::printf("%s\t%llu\t%s\n", Meta.name, static_cast<unsigned long long>(Sample.value.uint64), Meta.units);
    } else {
      std::printf("%s\t%.6g\t%s\n", Meta.name, Sample.value.float64, Meta.units);
    }
  }
  (void)Sampler.stop_sampling();
  return WIFEXITED(ExitStatus) ? WEXITSTATUS(ExitStatus) : 4;
}
