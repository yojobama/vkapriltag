#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "vkapriltag/Detection.h"
#include "vkapriltag/Family.h"
#include "vkapriltag/RefineEdges.h"
#include "vkapriltag/Types.h"
#include "vkapriltag/common/WorkerPool.h"
#include "vkapriltag/gpu/GpuDetector.h"

namespace apriltag_vulkan {

class GpuPolisher;

// Decodes CPU-computed quad candidates (DetectedQuad from QuadDecode) into tags (a port of the `apriltag`
// library's quad_decode_index and reconcile_detections, see OwnDecode): id, hamming distance, decision margin,
// centre and homography-refined corners. If `refine_edges` is set, each quad is refined
// (see RefineEdges) before decoding. Stops at 2D detection; pose is not computed here.
// Quads are decoded in parallel over a WorkerPool and merged in quad order, so the output does
// not depend on thread count.
// The family's codes bucketed by each of four disjoint bit blocks: a code within three bits of a word
// equals it exactly in at least one block, so only those buckets need checking.
struct ThirdBitIndex {
  const Family *family = nullptr;
  int shift[4] = {};
  int bits[4] = {};
  std::vector<uint32_t> start[4];  // bucket b of block k holds ids[k][start[k][b] .. start[k][b + 1])
  std::vector<uint32_t> ids[4];
};

struct DecodeEnv;
namespace own {
class Decoder;
}

// What the decode reads from the detector's settings.
struct TagDecoderConfig {
  std::vector<const Family *> families;  // not owned; they must outlive the decoder. At most 8.
  bool refine_edges = true;  // refine each quad's corners before decoding
  double decode_sharpening = 0.25;  // weight of the sharpening kernel on the cell values
};

class TagDecoder {
 public:
  // `config` is copied; its families must be supported (width at most 32 cells, at most 63 bits,
  // max_hamming 0 to 3), else Decode() throws std::invalid_argument.
  // `decimation` must match DetectorConfig::decimation (it sets the edge refinement's search radius).
  // `cpu_threads` is the total parallelism (0 = hardware_concurrency).
  // Margin gate in grey levels (0 = off).
  // `small_tag_rescue` is DetectorConfig::small_tag_rescue.
  // `pool`, if given, is used instead of a pool of its own (`cpu_threads` and `pool_options` are then
  // ignored); share it only with stages that run one after another with this decoder.
  explicit TagDecoder(const TagDecoderConfig &config, uint32_t decimation = 1, uint32_t cpu_threads = 0,
                      float probe_margin = 0.0f, const WorkerPoolOptions &pool_options = WorkerPoolOptions(),
                      bool background_thread = false, bool small_tag_rescue = false,
                      std::shared_ptr<WorkerPool> pool = nullptr);
  ~TagDecoder();

  TagDecoder(const TagDecoder &) = delete;
  TagDecoder &operator=(const TagDecoder &) = delete;

  // Decodes `quads` against the full-resolution grayscale frame. `reversed_border` must match the border
  // polarity of the family (one polarity per run). Returns detections owned by this TagDecoder, valid
  // until the next Decode() or destruction. The pointer overload takes a tightly packed frame.
  const DetectionList &Decode(const std::vector<DetectedQuad> &quads, const Image &image, bool reversed_border);
  const DetectionList &Decode(const std::vector<DetectedQuad> &quads, const uint8_t *gray_frame, uint32_t width,
                              uint32_t height, bool reversed_border);

  // Timings of the last Decode(), filled only while profiling is enabled; CPU times are summed
  // over threads.
  struct Stats {
    uint32_t quads = 0;    // candidates received
    uint32_t decoded = 0;  // candidates that produced a detection (before reconcile_detections)
    double wall_ms = 0.0;  // Decode() start to return, including the merge and reconcile
    double probe_ms = 0.0;  // unrefined sampling before refinement
    // Refinement time, split by whether the quad went on to decode.
    double refine_ms_decoded = 0.0;
    double refine_ms_rejected = 0.0;
    double decode_ms = 0.0;      // final quad_decode_index
    double busy_ms_max = 0.0;    // busiest thread; with busy_ms_mean, the load imbalance
    double busy_ms_mean = 0.0;   // over the threads that did any work
    double cpu_ms() const {
      return probe_ms + refine_ms_decoded + refine_ms_rejected + decode_ms;
    }
  };
  const Stats &last_stats() const { return last_stats_; }

  // Refines the candidates of crowded frames on the GPU as well. The frame passed to Decode() must be the one its
  // GpuDetector (SetRefiner) was last given; any other frame is refined on the CPU alone.
  void SetGpuRefiner(std::shared_ptr<GpuRefiner> refiner) { refiner_ = std::move(refiner); }

  // Polishes the tags of frames with many of them on the GPU.
  void SetGpuPolisher(std::shared_ptr<GpuPolisher> polisher) { polisher_ = std::move(polisher); }

  // Whole-tag photometric polish of decoded tags (off by default).
  void SetPolish(bool on) { polish_ = on; }
  bool polish() const { return polish_; }

  // Margin gate (off by default): quads whose unrefined decision margin is below this, or whose
  // border polarity is wrong, skip refinement.
  void SetProbeMargin(float grey_levels) { probe_margin_ = grey_levels; }
  float probe_margin() const { return probe_margin_; }

 private:
  // Runs the decode steps on quads[i] on thread `slot`; the detections go to per_quad_[i].
  void ProcessCandidate(const DecodeEnv &env, const DetectedQuad &q, size_t i, unsigned slot);
  // The per-frame inputs and switches of a Decode() call; builds the third-bit index if it is stale.
  DecodeEnv MakeEnv(const Image *im, bool reversed_border, bool timing);
  // Sums the per-thread accumulators; wall_ms is left for the caller.
  Stats SumSlotStats() const;

  TagDecoderConfig config_;
  std::shared_ptr<WorkerPool> pool_;
  std::shared_ptr<GpuRefiner> refiner_;
  std::shared_ptr<GpuPolisher> polisher_;
  int decimation_;
  // Refit boxes and small undecoded quads from the full-resolution image.
  bool small_rescue_ = false;
  // Refit each decoded tag's homography to every cell edge of its code.
  bool polish_ = false;
  ThirdBitIndex third_index_;
  std::unique_ptr<own::Decoder> own_decoder_;
  DetectionList detections_;
  // One scratch list per candidate quad; grown, never shrunk, and cleared when reused.
  std::vector<DetectionList> per_quad_;
  // Per-thread scratch for the unrefined decodes before refinement.
  std::vector<DetectionList> probe_;

  // One cache line per thread so the per-quad accumulators do not false-share.
  struct alignas(64) SlotStats {
    double probe_ms, refine_ms_decoded, refine_ms_rejected, decode_ms, busy_ms;
    uint32_t quads, decoded;
  };
  std::vector<SlotStats> slot_stats_;
  float probe_margin_ = 0.0f;
  Stats last_stats_;
};

}  // namespace apriltag_vulkan
