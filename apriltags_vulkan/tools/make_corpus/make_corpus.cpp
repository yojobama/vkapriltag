// Rescales a source image into a spread of resolutions to sweep the geometric-prefilter thresholds.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <cstdio>
#include <stdexcept>
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>

namespace {

// Returns the nearest even number, at least 2: the GPU pipeline's decimation halves each dimension.
// Value: the output dimension in pixels.
int RoundToEven(double Value) {
  int Rounded = static_cast<int>(std::lround(Value / 2.0)) * 2;
  return std::max(2, Rounded);
}

}  // namespace

// Writes the input image as a PNG at each scale. Returns 1 on a usage or file error.
// Argc: the number of command line arguments.
// pArgv: --input, --out-dir and --scales, each with a value.
int Run(int Argc, char **pArgv) {
  std::string InputPath;
  std::string OutDir;
  // Factors of the input size; the defaults only shrink.
  std::vector<double> Scales = {0.25, 0.375, 0.5, 0.75, 1.0};

  for (int i = 1; i < Argc; ++i) {
    std::string Arg = pArgv[i];
    auto Next = [&](const char *pName) -> std::string {
      if (i + 1 >= Argc) throw std::runtime_error(std::string("missing value for ") + pName);
      return pArgv[++i];
    };
    if (Arg == "--input") {
      InputPath = Next("--input");
    } else if (Arg == "--out-dir") {
      OutDir = Next("--out-dir");
    } else if (Arg == "--scales") {
      std::string Csv = Next("--scales");
      Scales.clear();
      std::stringstream ss(Csv);
      std::string Tok;
      while (std::getline(ss, Tok, ',')) Scales.push_back(std::stod(Tok));
    } else {
      std::cerr << "Unknown argument: " << Arg << std::endl;
      return 1;
    }
  }

  if (InputPath.empty() || OutDir.empty()) {
    std::cerr << "Usage: make_corpus --input <image> --out-dir <dir> "
                 "[--scales 0.25,0.375,0.5,0.75,1.0]"
             << std::endl;
    return 1;
  }

  cv::Mat Src = cv::imread(InputPath, cv::IMREAD_GRAYSCALE);
  if (Src.empty()) {
    std::cerr << "Failed to load input image: " << InputPath << std::endl;
    return 1;
  }
  std::cout << "Loaded " << InputPath << " (" << Src.cols << "x" << Src.rows << ")" << std::endl;

  std::error_code ec;
  std::filesystem::create_directories(OutDir, ec);

  for (double Scale : Scales) {
    int w = RoundToEven(Src.cols * Scale);
    int h = RoundToEven(Src.rows * Scale);

    cv::Mat Resized;
    // INTER_AREA when shrinking, INTER_LINEAR for upscales.
    const int Interp = (Scale < 1.0) ? cv::INTER_AREA : cv::INTER_LINEAR;
    cv::resize(Src, Resized, cv::Size(w, h), 0, 0, Interp);

    std::ostringstream Name;
    Name << OutDir << "/scale_" << Scale << "_" << w << "x" << h << ".png";
    const std::string Path = Name.str();
    if (!cv::imwrite(Path, Resized)) {
      std::cerr << "Failed to write " << Path << std::endl;
      return 1;
    }
    std::cout << "Wrote " << Path << std::endl;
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
