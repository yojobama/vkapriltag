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

// The family's codes bucketed by each of four disjoint bit blocks: a code within three bits of a word
// equals it exactly in at least one block, so only those buckets need checking.
struct ThirdBitIndex {
  const Family *pFamily = nullptr;
  int Shift[4] = {};
  int Bits[4] = {};
  std::vector<uint32_t> Start[4];  // bucket b of block k holds Ids[k][Start[k][b] .. Start[k][b + 1])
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

// Decodes CPU-computed quad candidates (DetectedQuad from QuadDecode) into tags (a port of the `apriltag`
// library's quad_decode_index and reconcile_detections, see OwnDecode): id, hamming distance, decision margin,
// centre and homography-refined corners. If `RefineQuadEdges` is set, each quad is refined
// (see RefineEdges) before decoding. Stops at 2D detection; pose is not computed here.
// Quads are decoded in parallel over a WorkerPool and merged in quad order, so the output does
// not depend on thread count.
class TagDecoder {
 public:
  // Makes a decoder. The families in Config must be supported (width at most 32 cells, at most 63 bits, MaxHamming 0 to
  // 3), else Decode() throws std::invalid_argument.
  // Config: families and settings; it is copied.
  // Decimation: must match DetectorConfig::Decimation (it sets the edge refinement's search radius).
  // CpuThreads: total parallelism (0 = hardware_concurrency).
  // ProbeMargin: the margin gate in grey levels (0 = off), see SetProbeMargin().
  // PoolOptions: options of the decoder's own worker pool.
  // BackgroundThread: the decoder is used from a background thread, so its pool does not pin threads.
  // SmallTagRescue: DetectorConfig::SmallTagRescue.
  // pPool: used instead of a pool of its own (CpuThreads and PoolOptions are then ignored); share it only with stages
  // that run one after another with this decoder. Null makes one.
  explicit TagDecoder(const TagDecoderConfig &Config, uint32_t Decimation = 1, uint32_t CpuThreads = 0,
                      float ProbeMargin = 0.0f, const WorkerPoolOptions &PoolOptions = WorkerPoolOptions(),
                      bool BackgroundThread = false, bool SmallTagRescue = false,
                      std::shared_ptr<WorkerPool> pPool = nullptr);

  // Frees the decoder and the detections it returned.
  ~TagDecoder();

  TagDecoder(const TagDecoder &) = delete;
  TagDecoder &operator=(const TagDecoder &) = delete;

  // Decodes quads against the full-resolution greyscale frame. Returns detections owned by this TagDecoder, valid until
  // the next Decode() or destruction. Throws std::invalid_argument for an unsupported family.
  // Quads: the candidates.
  // GreyImage: the frame.
  // ReversedBorder: must match the border polarity of the family (one polarity per run).
  const DetectionList &Decode(const std::vector<DetectedQuad> &Quads, const Image &GreyImage, bool ReversedBorder);

  // The same for a tightly packed frame.
  // Quads: the candidates.
  // pGreyFrame: Width * Height greyscale bytes.
  // Width: in pixels.
  // Height: in pixels.
  // ReversedBorder: the family's border polarity.
  const DetectionList &Decode(const std::vector<DetectedQuad> &Quads, const uint8_t *pGreyFrame, uint32_t Width,
                              uint32_t Height, bool ReversedBorder);

  // Timings of the last Decode(), filled only while profiling is enabled; CPU times are summed
  // over threads.
  struct Stats {
    uint32_t Quads = 0;    // candidates received
    uint32_t Decoded = 0;  // candidates that produced a detection (before reconcile_detections)
    double WallMs = 0.0;   // Decode() start to return, including the merge and reconcile
    double ProbeMs = 0.0;  // unrefined sampling before refinement
    // Refinement time, split by whether the quad went on to decode. With polish on, it also holds the time of the
    // decode steps and the polish.
    double RefineMsDecoded = 0.0;
    double RefineMsRejected = 0.0;
    double DecodeMs = 0.0;    // decode and the recoveries after it
    double BusyMsMax = 0.0;   // busiest thread; with BusyMsMean, the load imbalance
    double BusyMsMean = 0.0;  // over the threads that did any work

    // Returns the time of the decode steps in milliseconds, summed over threads.
    double GetCpuMs() const {
      return ProbeMs + RefineMsDecoded + RefineMsRejected + DecodeMs;
    }
  };

  // Returns the timings of the last profiled Decode(); the reference lasts as long as the decoder.
  const Stats &GetLastStats() const { return m_LastStats; }

  // Refines the candidates of crowded frames on the GPU as well. The frame passed to Decode() must be the one its
  // GpuDetector (SetRefiner) was last given; any other frame is refined on the CPU alone.
  // pRefiner: the refiner; null turns it off.
  void SetGpuRefiner(std::shared_ptr<GpuRefiner> pRefiner) { m_pRefiner = std::move(pRefiner); }

  // Polishes the tags of frames with many of them on the GPU.
  // pPolisher: the polisher; null turns it off.
  void SetGpuPolisher(std::shared_ptr<GpuPolisher> pPolisher) { m_pPolisher = std::move(pPolisher); }

  // Turns the whole-tag photometric polish of decoded tags on or off (off by default).
  // on: whether to polish.
  void SetPolish(bool on) { m_Polish = on; }

  // Returns whether decoded tags are polished.
  bool IsPolish() const { return m_Polish; }

  // Sets the margin gate: a quad whose unrefined decision margin is below it, or whose border polarity is wrong, is
  // dropped before refinement. It applies only with one family and edge refinement on.
  // GreyLevels: the margin in grey levels; 0 turns the gate off.
  void SetProbeMargin(float GreyLevels) { m_ProbeMargin = GreyLevels; }

  // Returns the margin gate in grey levels.
  float GetProbeMargin() const { return m_ProbeMargin; }

 private:
  // Runs the decode steps on one quad; the detections go to m_PerQuad[i].
  // Env: the frame's inputs and switches.
  // q: the quad.
  // i: its index in the frame's quads.
  // Slot: the thread it runs on.
  void ProcessCandidate(const DecodeEnv &Env, const DetectedQuad &q, size_t i, unsigned Slot);

  // Returns the per-frame inputs and switches of a Decode() call, building the third-bit index if it is stale. Throws
  // std::invalid_argument for an unsupported family.
  // pImage: the frame.
  // ReversedBorder: the border polarity.
  // Timing: whether to time the steps.
  DecodeEnv MakeEnv(const Image *pImage, bool ReversedBorder, bool Timing);

  // Returns the sums of the per-thread accumulators; WallMs is left for the caller.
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
