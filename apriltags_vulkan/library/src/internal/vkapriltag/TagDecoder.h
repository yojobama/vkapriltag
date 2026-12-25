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

namespace vkat {

class GpuPolisher;

// Decodes CPU-computed quad candidates (DetectedQuad from QuadDecode) into tags (a port of the `apriltag`
// library's quad_decode_index and reconcile_detections, see OwnDecode): id, hamming distance, decision margin,
// centre and homography-refined corners. If `RefineQuadEdges` is set, each quad is refined
// (see RefineEdges) before decoding. Stops at 2D detection; pose is not computed here.
// Quads are decoded in parallel over a WorkerPool and merged in quad order, so the output does
// not depend on thread count.
// The family's codes bucketed by each of four disjoint bit blocks: a code within three bits of a word
// equals it exactly in at least one block, so only those buckets need checking.
struct ThirdBitIndex {
  const Family *pFamily = nullptr;
  int Shift[4] = {};
  int Bits[4] = {};
  std::vector<uint32_t> Start[4];  // bucket b of block k holds ids[k][start[k][b] .. start[k][b + 1])
  std::vector<uint32_t> Ids[4];
};

struct DecodeEnv;
namespace own {
class Decoder;
}

// What the decode reads from the detector's settings.
struct TagDecoderConfig {
  std::vector<const Family *> pFamilies;  // not owned; they must outlive the decoder. At most 8.
  bool RefineQuadEdges = true;  // refine each quad's corners before decoding
  double DecodeSharpening = 0.25;  // weight of the sharpening kernel on the cell values
};

class TagDecoder {
 public:
  // `Config` is copied; its families must be supported (width at most 32 cells, at most 63 bits,
  // max_hamming 0 to 3), else Decode() throws std::invalid_argument.
  // `Decimation` must match DetectorConfig::decimation (it sets the edge refinement's search radius).
  // `CpuThreads` is the total parallelism (0 = hardware_concurrency).
  // Margin gate in grey levels (0 = off).
  // `SmallTagRescue` is DetectorConfig::SmallTagRescue.
  // `pPool`, if given, is used instead of a pool of its own (`CpuThreads` and `PoolOptions` are then
  // ignored); share it only with stages that run one after another with this decoder.
  explicit TagDecoder(const TagDecoderConfig &Config, uint32_t Decimation = 1, uint32_t CpuThreads = 0,
                      float ProbeMargin = 0.0f, const WorkerPoolOptions &PoolOptions = WorkerPoolOptions(),
                      bool BackgroundThread = false, bool SmallTagRescue = false,
                      std::shared_ptr<WorkerPool> pPool = nullptr);
  ~TagDecoder();

  TagDecoder(const TagDecoder &) = delete;
  TagDecoder &operator=(const TagDecoder &) = delete;

  // Decodes `Quads` against the full-resolution greyscale frame. `ReversedBorder` must match the border
  // polarity of the family (one polarity per run). Returns detections owned by this TagDecoder, valid
  // until the next Decode() or destruction. The pointer overload takes a tightly packed frame.
  const DetectionList &Decode(const std::vector<DetectedQuad> &Quads, const Image &GreyImage, bool ReversedBorder);
  const DetectionList &Decode(const std::vector<DetectedQuad> &Quads, const uint8_t *pGreyFrame, uint32_t Width,
                              uint32_t Height, bool ReversedBorder);

  // Timings of the last Decode(), filled only while profiling is enabled; CPU times are summed
  // over threads.
  struct Stats {
    uint32_t Quads = 0;    // candidates received
    uint32_t Decoded = 0;  // candidates that produced a detection (before reconcile_detections)
    double WallMs = 0.0;   // Decode() start to return, including the merge and reconcile
    double ProbeMs = 0.0;  // unrefined sampling before refinement
    // Refinement time, split by whether the quad went on to decode.
    double RefineMsDecoded = 0.0;
    double RefineMsRejected = 0.0;
    double DecodeMs = 0.0;    // final quad_decode_index
    double BusyMsMax = 0.0;   // busiest thread; with BusyMsMean, the load imbalance
    double BusyMsMean = 0.0;  // over the threads that did any work
    double GetCpuMs() const {
      return ProbeMs + RefineMsDecoded + RefineMsRejected + DecodeMs;
    }
  };
  const Stats &GetLastStats() const { return m_LastStats; }

  // Refines the candidates of crowded frames on the GPU as well. The frame passed to Decode() must be the one its
  // GpuDetector (SetRefiner) was last given; any other frame is refined on the CPU alone.
  void SetGpuRefiner(std::shared_ptr<GpuRefiner> pRefiner) { m_pRefiner = std::move(pRefiner); }

  // Polishes the tags of frames with many of them on the GPU.
  void SetGpuPolisher(std::shared_ptr<GpuPolisher> pPolisher) { m_pPolisher = std::move(pPolisher); }

  // Whole-tag photometric polish of decoded tags (off by default).
  void SetPolish(bool on) { m_Polish = on; }
  bool IsPolish() const { return m_Polish; }

  // Margin gate (off by default): quads whose unrefined decision margin is below this, or whose
  // border polarity is wrong, skip refinement.
  void SetProbeMargin(float GreyLevels) { m_ProbeMargin = GreyLevels; }
  float GetProbeMargin() const { return m_ProbeMargin; }

 private:
  // Runs the decode steps on quads[i] on thread `Slot`; the detections go to m_PerQuad[i].
  void ProcessCandidate(const DecodeEnv &Env, const DetectedQuad &q, size_t i, unsigned Slot);
  // The per-frame inputs and switches of a Decode() call; builds the third-bit index if it is stale.
  DecodeEnv MakeEnv(const Image *pImage, bool ReversedBorder, bool Timing);
  // Sums the per-thread accumulators; WallMs is left for the caller.
  Stats SumSlotStats() const;

  TagDecoderConfig m_Config;
  std::shared_ptr<WorkerPool> m_pPool;
  std::shared_ptr<GpuRefiner> m_pRefiner;
  std::shared_ptr<GpuPolisher> m_pPolisher;
  int m_Decimation;
  // Refit boxes and small undecoded quads from the full-resolution image.
  bool m_SmallRescue = false;
  // Refit each decoded tag's homography to every cell edge of its code.
  bool m_Polish = false;
  ThirdBitIndex m_ThirdIndex;
  std::unique_ptr<own::Decoder> m_pOwnDecoder;
  DetectionList m_Detections;
  // One scratch list per candidate quad; grown, never shrunk, and cleared when reused.
  std::vector<DetectionList> m_PerQuad;
  // Per-thread scratch for the unrefined decodes before refinement.
  std::vector<DetectionList> m_Probe;

  // One cache line per thread so the per-quad accumulators do not false-share.
  struct alignas(64) SlotStats {
    double ProbeMs, RefineMsDecoded, RefineMsRejected, DecodeMs, BusyMs;
    uint32_t Quads, Decoded;
  };
  std::vector<SlotStats> m_SlotStats;
  float m_ProbeMargin = 0.0f;
  Stats m_LastStats;
};

}  // namespace vkat
