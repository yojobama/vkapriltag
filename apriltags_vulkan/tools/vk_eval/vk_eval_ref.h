#pragma once

#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

// vk_eval --ref: runs the unmodified libapriltag CPU detector over the listed images (built only with
// VKAPRILTAG_UPSTREAM_VALIDATION=ON). Throws on an unknown family or an image that cannot be loaded.
// Paths: the image files.
// TagFamily: the family's name.
// Decimation: libapriltag's quad_decimate.
// Threads: the number of threads; 0 for all hardware threads.
// Warmup: untimed runs of each image.
// Iterations: timed runs of each image.
// pOut: receives the detection dump; may be null.
// pAllTotal: each image's median total time in milliseconds is appended.
void RunReference(const std::vector<std::string> &Paths, const std::string &TagFamily, uint32_t Decimation,
                  uint32_t Threads, int Warmup, int Iterations, std::ofstream *pOut, std::vector<double> *pAllTotal);
