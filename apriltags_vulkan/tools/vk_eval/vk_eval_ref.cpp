#include "vk_eval_ref.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <thread>

#include "eval_common.h"
#include "upstream/UpstreamAdapter.h"

namespace {

// Returns libapriltag's detections in the form WriteDets() takes.
// z: an array of apriltag_detection_t pointers.
std::vector<eval::Det> ToDets(const zarray_t *z) {
  std::vector<eval::Det> Detections;
  for (const vkat::Detection &d : upstream::ToDetections(z)) {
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

void RunReference(const std::vector<std::string> &Paths, const std::string &TagFamily, uint32_t Decimation,
                  uint32_t Threads, int Warmup, int Iterations, std::ofstream *pOut, std::vector<double> *pAllTotal) {
  apriltag_family_t *tf = upstream::CreateFamily(TagFamily.c_str());
  if (tf == nullptr) throw std::runtime_error("unknown tag family " + TagFamily);
  apriltag_detector_t *td = apriltag_detector_create();
  apriltag_detector_add_family(td, tf);
  td->quad_decimate = float(Decimation);
  td->nthreads = int(Threads ? Threads : std::max(1u, std::thread::hardware_concurrency()));
  std::printf("libapriltag CPU, quad_decimate %u, %d threads\n", Decimation, td->nthreads);
  for (size_t n = 0; n < Paths.size(); n++) {
    eval::Image Im = eval::LoadGrey(Paths[n]);
    image_u8_t U8{Im.Width, Im.Height, Im.Width, Im.Grey.data()};
    eval::Timings t;
    zarray_t *pDetections = nullptr;
    for (int it = 0; it < Warmup + Iterations; it++) {
      if (pDetections) apriltag_detections_destroy(pDetections);
      if (const char *g = std::getenv("VK_EVAL_GAP_MS")) std::this_thread::sleep_for(std::chrono::microseconds(int(std::atof(g) * 1000)));
      const auto t0 = eval::Clock::now();
      pDetections = apriltag_detector_detect(td, &U8);
      const auto t1 = eval::Clock::now();
      if (it >= Warmup) t.Add(0.0, eval::Ms(t0, t1));
    }
    if (Iterations > 1) eval::PrintTimings(Paths[n], t, size_t(td->nquads), size_t(zarray_size(pDetections)));
    pAllTotal->push_back(eval::Median(t.Total));
    if (pOut != nullptr) eval::WriteDets(*pOut, int(n), ToDets(pDetections));
    apriltag_detections_destroy(pDetections);
  }
  apriltag_detector_destroy(td);
  upstream::DestroyFamily(tf, TagFamily.c_str());
}
