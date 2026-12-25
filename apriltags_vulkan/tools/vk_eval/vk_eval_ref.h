#pragma once

#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

// vk_eval --ref: runs the unmodified libapriltag CPU detector over the listed images (built only with
// VKAPRILTAG_UPSTREAM_VALIDATION=ON). The dump goes to *out if it is not null; the median total times to *pAllTotal.
void RunReference(const std::vector<std::string> &Paths, const std::string &TagFamily, uint32_t Decimation,
                  uint32_t Threads, int Warmup, int Iterations, std::ofstream *pOut, std::vector<double> *pAllTotal);
