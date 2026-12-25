#pragma once

#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "vkapriltag/Detection.h"
#include "vkapriltag/TagDecoder.h"
#include "vkapriltag/gpu/GpuDetector.h"
#include "vkapriltag/gpu/QuadDecode.h"

namespace vkat {

struct TrackingConfig {
  // Off: Detect() always runs the full GPU pipeline.
  bool Enabled = false;
  // At most this many consecutive frames skip the GPU; the next one runs the full detector, which is
  // also the only place new tags are found.
  uint32_t KeyframeInterval = 8;
  // A tracked tag must decode to its own ID with at least this decision margin, and at least
  // MinMarginRatio times its previous margin.
  float MinMargin = 10.0f;
  float MinMarginRatio = 0.3f;
  // A tracked tag's centre may move this fraction of its side from the prediction, and its side may
  // change by up to this ratio.
  float MaxJumpFrac = 0.5f;
  float MaxScaleChange = 1.4f;
  // The refined corners are fed back through refine and decode until they move less than ConvergePx
  // (at most MaxIterations decodes); a tag that has not settled counts as lost.
  // A first pass that moves a tag's corners more than MaxFirstShiftPx gives up at once (the refine
  // is too slow to settle from there); the next 1, 2, 4... frames, up to KeyframeInterval, then run full.
  float MaxFirstShiftPx = 3.0f;
  float ConvergePx = 0.05f;
  uint32_t MaxIterations = 3;
  // A background track's decimated start: the crop's padding around the tag, as a fraction of the tag's side
  // (at least 16 pixels), and the crop pixels its refine must settle within.
  float CoarsePadFrac = 0.6f;
  float CoarseConvergePx = 0.1f;
  // Asynchronous discovery (replaces the keyframes): the full detector runs on a background thread
  // while tracked frames return at the tracked cost; its tags join as tentative tracks that are
  // measured on the current frame before they are reported, and a lost track stays out of the output
  // until a background result finds it again. With no live track the frame runs the full detector
  // synchronously.
  bool Async = false;
  // The background detector starts at most every this many frames.
  uint32_t AsyncInterval = 1;
  // Threads of the background decoder (0 = all cores).
  uint32_t AsyncThreads = 1;
  // Copies a frame for the background detector. Off: the caller keeps each frame valid until the next
  // Detect(), which waits for the background pass if it still reads it.
  bool AsyncCopy = true;
  // A tracked tag that fails leaves the output until a background result finds it again; off: the
  // frame runs the full detector instead (only new tags then wait for the background).
  bool AsyncDropLost = true;
};

// Runs the full detector on keyframes and, between them, re-detects the tags of the previous frame on
// the CPU alone, from corners predicted by constant velocity (refine, then decode); if any tag is missing
// the frame goes to the full detector. Detections have the same type as TagDecoder::Decode's. Not thread-safe: call Detect() from
// one thread (the asynchronous mode runs its own background thread).
class TrackingDetector {
 public:
  enum class Path { kFull, kTracked };

  // `DecoderConfig` is copied (its families must outlive this object). `config` is for the full detector; the
  // decimation of the tracked frames' refinement matches it.
  TrackingDetector(vk::Context &Ctx, const TagDecoderConfig &DecoderConfig, const DetectorConfig &Config,
                   const TrackingConfig &Tracking = {}, vk::Lane *pLane = nullptr);
  ~TrackingDetector();

  TrackingDetector(const TrackingDetector &) = delete;
  TrackingDetector &operator=(const TrackingDetector &) = delete;

  // Detects the tags of one greyscale frame; the buffer must hold the configured width*height bytes (the
  // size is not checked). Returns detections owned by this object, valid until the next Detect().
  const DetectionList &Detect(const uint8_t *pGreyFrame);

  // Forgets every track, so the next frame runs the full detector.
  void Reset();
  // Polishes the corners of every reported tag (see TagDecoder::SetPolish).
  void SetPolish(bool on) { m_pFullDecoder->SetPolish(on); }
  void SetEnabled(bool Enabled);
  bool IsEnabled() const { return m_Tracking.Enabled; }
  // Switches the asynchronous mode; forgets every track.
  void SetAsync(bool Async);
  bool IsAsync() const { return m_Tracking.Async; }
  // The live configuration; call Reset() after changing it.
  TrackingConfig &GetTracking() { return m_Tracking; }
  // Blocks until the background detector is idle; its result is kept for the next Detect().
  void WaitBackground();

  Path GetLastPath() const { return m_LastPath; }
  GpuDetector &GetGpu() { return *m_pGpu; }
  const DetectorConfig &GetConfig() const { return m_Config; }

  struct Stats {
    uint64_t FramesFull = 0;
    uint64_t FramesTracked = 0;
    uint64_t TrackedAttemptsFailed = 0;  // tracked frames that fell through to the full detector
    uint64_t BackgroundRuns = 0;
    uint64_t TentativeAccepted = 0;
    uint64_t TentativeRejected = 0;
    uint64_t TracksDropped = 0;  // asynchronous mode: tracks that failed and left the output
    double CopyMs = 0.0;         // total time copying frames for the background detector
  };
  const Stats &GetStats() const { return m_Stats; }

 private:
  struct Track {
    int Id = 0;
    double p[4][2] = {};
    double v[4][2] = {};  // per frame
    float Margin = 0.0f;
    uint32_t Span = 1;  // frames since p was measured
    bool Tentative = false;  // from the background detector, not yet measured on a frame
  };

  static double Speed(const Track &t);
  const DetectionList *DetectFull(const uint8_t *pGreyFrame);
  const DetectionList *DetectAsync(const uint8_t *pGreyFrame);
  // Tracks every entry of m_Tracks on the frame. Not partial: all or nullptr. Partial: the tracks that
  // succeed (nullptr if none).
  const DetectionList *TrackFrame(const uint8_t *pGreyFrame, bool Partial, Path *pPath);
  const DetectionList *Solve(const uint8_t *pGreyFrame, std::vector<size_t> Active,
                             const std::vector<DetectedQuad> &Start, std::vector<DetectedQuad> *pCur,
                             std::vector<char> *ok);
  void PredictQuad(const Track &t, DetectedQuad *q) const;
  bool Accept(const Detection &Det, const Track &t, const DetectedQuad &From) const;
  bool CoarseStart(const uint8_t *pGreyFrame, const Track &t, int d, DetectedQuad *pOut);
  void EnsureCoarse();
  void UpdateTracks(const DetectionList &Detections);
  void EnsureBackground();
  void StopBackground();
  void BackgroundMain();
  void StartBackground(const uint8_t *pGreyFrame);
  void CollectBackground();

  DetectorConfig m_Config;
  TrackingConfig m_Tracking;
  TagDecoderConfig m_DecoderConfig;
  std::unique_ptr<GpuDetector> m_pGpu;
  // Shared by m_pQuadDecode and m_pFullDecoder until the background thread starts (see EnsureBackground).
  std::shared_ptr<WorkerPool> m_pPool;
  std::unique_ptr<QuadDecode> m_pQuadDecode;
  std::unique_ptr<TagDecoder> m_pFullDecoder;
  std::vector<Track> m_Tracks;
  DetectionList m_TrackedOut;  // the tracked frame's detections, returned by TrackFrame
  std::unique_ptr<TagDecoder> m_pCoarseDecoder;
  std::vector<uint8_t> m_CoarseImg;
  uint64_t m_FrameIndex = 0;
  uint64_t m_LastFullIndex = 0;
  uint64_t m_LastBgStart = 0;

  std::unique_ptr<TagDecoder> m_pBgDecoder;
  std::thread m_BgThread;
  std::mutex m_BgMutex;
  std::condition_variable m_BgJobCv;
  std::condition_variable m_BgIdleCv;
  bool m_BgJob = false;      // a frame is waiting for the thread
  bool m_BgRunning = false;  // from hand-off until the result is stored
  bool m_BgStop = false;
  bool m_BgBorrowed = false;  // the job reads the caller's buffer
  const uint8_t *m_pBgFrame = nullptr;
  std::vector<uint8_t> m_BgCopy;
  uint64_t m_BgFrameIndex = 0;
  bool m_BgReady = false;
  uint64_t m_BgResultIndex = 0;
  std::vector<Track> m_BgResult;
  uint32_t m_TrackedRun = 0;
  uint32_t m_Skip = 0;
  uint32_t m_Backoff = 1;
  Path m_LastPath = Path::kFull;
  Stats m_Stats;
};

}  // namespace vkat
