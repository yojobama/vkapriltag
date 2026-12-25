// Shared by vk_eval (vkapriltag) and avk_eval (vulkan-apriltag): image list loading, timing statistics
// and the detection dump format ("F <index> <count>" then one line per detection).
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "stb_image.h"

namespace eval {

struct Image {
  std::string Path;
  int Width = 0, Height = 0;
  std::vector<uint8_t> Grey;
};

inline Image LoadGrey(const std::string &Path) {
  Image Im;
  Im.Path = Path;
  int Comp = 0;
  stbi_uc *pData = stbi_load(Path.c_str(), &Im.Width, &Im.Height, &Comp, STBI_grey);
  if (!pData) throw std::runtime_error("cannot load " + Path);
  // Cropped from the top-left to multiples of 4, which vulkan-apriltag's threshold requires.
  const int w = Im.Width & ~3, h = Im.Height & ~3;
  Im.Grey.resize(size_t(w) * h);
  for (int y = 0; y < h; ++y) std::copy(pData + size_t(y) * Im.Width, pData + size_t(y) * Im.Width + w, Im.Grey.begin() + size_t(y) * w);
  Im.Width = w;
  Im.Height = h;
  stbi_image_free(pData);
  return Im;
}

// One path per line; a directory argument is not supported, so lists are explicit and ordered.
inline std::vector<std::string> ReadList(const std::string &List) {
  std::ifstream in(List);
  if (!in) throw std::runtime_error("cannot open list " + List);
  std::vector<std::string> Paths;
  for (std::string Line; std::getline(in, Line);) {
    while (!Line.empty() && (Line.back() == '\r' || Line.back() == ' ')) Line.pop_back();
    if (!Line.empty()) Paths.push_back(Line);
  }
  return Paths;
}

inline double Median(std::vector<double> v) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  const size_t n = v.size();
  return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

struct Det {
  int Id, Hamming;
  float Margin;
  double c[2];
  double p[4][2];
};

inline void WriteDets(std::ostream &Out, int Index, std::vector<Det> Detections) {
  std::sort(Detections.begin(), Detections.end(), [](const Det &a, const Det &b) {
    if (a.Id != b.Id) return a.Id < b.Id;
    return a.c[0] != b.c[0] ? a.c[0] < b.c[0] : a.c[1] < b.c[1];
  });
  Out << "F " << Index << ' ' << Detections.size() << '\n';
  char Line[512];
  for (const Det &d : Detections) {
    std::snprintf(Line, sizeof Line, "%d %d %.6g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g\n",
                  d.Id, d.Hamming, d.Margin, d.c[0], d.c[1], d.p[0][0], d.p[0][1], d.p[1][0],
                  d.p[1][1], d.p[2][0], d.p[2][1], d.p[3][0], d.p[3][1]);
    Out << Line;
  }
}

using Clock = std::chrono::steady_clock;
inline double Ms(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

// Per-image timings: GPU part (upload, dispatch, wait, readback) and CPU part (decode), and the sum.
struct Timings {
  std::vector<double> Gpu, Cpu, Total;
  void Add(double g, double c) {
    Gpu.push_back(g);
    Cpu.push_back(c);
    Total.push_back(g + c);
  }
};

inline void PrintTimings(const std::string &Path, const Timings &t, size_t Candidates, size_t Detections) {
  std::printf("TIME %s gpu=%.4f cpu=%.4f total=%.4f candidates=%zu detections=%zu\n", Path.c_str(),
              Median(t.Gpu), Median(t.Cpu), Median(t.Total), Candidates, Detections);
}

}  // namespace eval
