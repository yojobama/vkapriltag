// Records the GPU work of the first frame (dispatches, barriers, fills, copies, submits) and compares it with a
// committed trace for this device; the trace must not change when the frame recording is restructured.
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#define STB_IMAGE_IMPLEMENTATION
#include "eval_common.h"
#include "vkapriltag/common/Options.h"
#include "vkapriltag/gpu/GpuDetector.h"
#include "vkapriltag/vk/ComputePipeline.h"
#include "vkapriltag/vk/Context.h"

namespace {

// Returns a name reduced to letters and digits, with single hyphens between the runs.
// Name: the text, here a device name.
std::string Slug(const std::string &Name) {
  std::string Out;
  for (char c : Name) {
    if (std::isalnum(static_cast<unsigned char>(c))) {
      Out += c;
    } else if (!Out.empty() && Out.back() != '-') {
      Out += '-';
    }
  }
  while (!Out.empty() && Out.back() == '-') Out.pop_back();
  return Out;
}

// Returns the lines of a text without their line endings.
// Text: LF or CRLF lines.
std::vector<std::string> Lines(const std::string &Text) {
  std::vector<std::string> TraceLines;
  std::istringstream in(Text);
  for (std::string Line; std::getline(in, Line);) {
    if (!Line.empty() && Line.back() == '\r') Line.pop_back();
    TraceLines.push_back(Line);
  }
  return TraceLines;
}

}  // namespace

// Records the trace of the first frame and compares it with the golden file, or writes that file. Returns 0 on a match
// or after writing, 1 on a difference or a missing golden, 2 on missing arguments and 77 without goldens for the
// device. Throws std::runtime_error on a bad argument.
// Argc: number of command-line arguments.
// pArgv: the command-line arguments.
int Run(int Argc, char **pArgv) {
  std::string ImagePath, GoldenRoot, Profile = "default";
  unsigned Decimation = 2;
  bool Update = std::getenv("GPU_TRACE_UPDATE") != nullptr;
  for (int i = 1; i < Argc; ++i) {
    const std::string a = pArgv[i];
    auto Next = [&]() -> std::string {
      if (i + 1 >= Argc) throw std::runtime_error("missing value for " + a);
      return pArgv[++i];
    };
    if (a == "--image") ImagePath = Next();
    else if (a == "--golden-root") GoldenRoot = Next();
    else if (a == "--profile") Profile = Next();
    else if (a == "--decimation") Decimation = static_cast<unsigned>(std::stoi(Next()));
    else if (a == "--update") Update = true;
    else if (a == "--set") {
      const std::string Setting = Next();
      const size_t Equals = Setting.find('=');
      if (Equals == std::string::npos) throw std::runtime_error("--set takes name=value");
      vkat::Options::Override(Setting.substr(0, Equals).c_str(), Setting.c_str() + Equals + 1);
    }
    else throw std::runtime_error("unknown argument " + a);
  }
  if (ImagePath.empty() || GoldenRoot.empty()) {
    std::cerr << "usage: gpu_trace_test --image PNG --golden-root DIR [--profile NAME] [--decimation N] [--set name=value]... [--update]\n";
    return 2;
  }

  vkat::vk::Context Ctx;
  const std::filesystem::path Dir = std::filesystem::path(GoldenRoot) / Slug(Ctx.GetCaps().Name);
  if (!Update && !std::filesystem::is_directory(Dir)) {
    std::cout << "no trace goldens for device " << Ctx.GetCaps().Name << " (" << Dir.string() << "): skipped\n";
    return 77;
  }

  const eval::Image Frame = eval::LoadGrey(ImagePath);
  vkat::DetectorConfig Config;
  Config.Width = static_cast<uint32_t>(Frame.Width);
  Config.Height = static_cast<uint32_t>(Frame.Height);
  Config.Decimation = Decimation;

  // The keep-alive thread, which also prewarms, submits at any time and would show up in the trace.
  Config.KeepaliveMs = 0;
  Config.PrewarmLeadUs = 0;
  vkat::GpuDetector Detector(Ctx, Config);
  vkat::vk::DispatchTrace::Start();
  Detector.Detect(Frame.Grey.data());
  const std::string Trace = vkat::vk::DispatchTrace::Stop();

  const std::filesystem::path Path = Dir / (Profile + ".txt");
  if (Update) {
    std::filesystem::create_directories(Dir);
    std::ofstream(Path, std::ios::binary) << Trace;
    std::cout << "wrote " << Path.string() << " (" << Lines(Trace).size() << " lines)\n";
    return 0;
  }

  std::ifstream in(Path, std::ios::binary);
  if (!in) {
    std::cerr << "missing golden " << Path.string() << "\n";
    return 1;
  }
  std::stringstream FileText;
  FileText << in.rdbuf();
  const std::vector<std::string> Want = Lines(FileText.str()), Got = Lines(Trace);
  const size_t n = std::min(Want.size(), Got.size());
  for (size_t i = 0; i < n; ++i) {
    if (Want[i] != Got[i]) {
      std::cerr << "trace differs at line " << i + 1 << ":\n  golden: " << Want[i] << "\n  now:    " << Got[i] << "\n";
      return 1;
    }
  }
  if (Want.size() != Got.size()) {
    std::cerr << "trace length differs: golden " << Want.size() << " lines, now " << Got.size() << "\n";
    return 1;
  }
  std::cout << "trace matches (" << Got.size() << " lines)\n";
  return 0;
}

// Runs the test and returns its exit code, or 1 on an exception.
// Argc: number of command-line arguments.
// pArgv: the command-line arguments.
int main(int Argc, char **pArgv) {
  try {
    return Run(Argc, pArgv);
  } catch (const std::exception &e) {
    std::cerr << "FAIL: unexpected exception: " << e.what() << "\n";
    return 1;
  }
}
