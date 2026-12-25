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
  // Every this many frames one runs the full detector, which is also the only place new tags are found, so at most
  // KeyframeInterval - 1 consecutive frames skip the GPU.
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
  // A first pass that moves a tag's corners more than MaxFirstShiftPx gives up at once. After a failed tracked
  // frame the next 1, 2, 4... frames, up to KeyframeInterval, run full.
  float MaxFirstShiftPx = 3.0f;
  float ConvergePx = 0.05f;
  uint32_t MaxIterations = 3;
  // A background track's decimated start: the crop's padding around the tag, as a fraction of the tag's side
  // (at least 16 pixels, plus 4 per decimation step), and the crop pixels its refine must settle within.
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

// Runs the full detector on keyframes and, between them, re-detects the tags of the previous frame on the CPU alone,
// from corners predicted by constant velocity (refine, then decode); if any tag is missing the frame goes to the full
// detector. Detections have the same type as TagDecoder::Decode's. Not thread-safe: call Detect() from one thread (the
// asynchronous mode runs its own background thread).
class TrackingDetector {
 public:
  enum class Path { kFull, kTracked };

  // Makes a detector that tracks tags between full detections.
  // Ctx: the Vulkan context.
  // DecoderConfig: decode settings; copied, and its families must outlive this object.
  // Config: for the full detector; the decimation of the tracked frames' refinement matches it.
  // Tracking: the tracking settings.
  // pLane: the queue lane to run on; null uses the context's default.
  TrackingDetector(vk::Context &Ctx, const TagDecoderConfig &DecoderConfig, const DetectorConfig &Config,
                   const TrackingConfig &Tracking = {}, vk::Lane *pLane = nullptr);

  // Stops the background thread and frees the detector.
  ~TrackingDetector();

  TrackingDetector(const TrackingDetector &) = delete;
  TrackingDetector &operator=(const TrackingDetector &) = delete;

  // Detects the tags of one greyscale frame. Returns detections owned by this object, valid until the next Detect().
  // pGreyFrame: width * height bytes of the configured size (not checked). With AsyncCopy off in asynchronous mode,
  // keep it valid until the next Detect().
  const DetectionList &Detect(const uint8_t *pGreyFrame);

  // Forgets every track, so the next frame runs the full detector.
  void Reset();

  // Turns polishing of the corners on or off (see TagDecoder::SetPolish).
  // on: whether to polish.
  void SetPolish(bool on) { m_pFullDecoder->SetPolish(on); }

  // Turns tracking on or off; forgets every track.
  // Enabled: off runs the full detector on every frame.
  void SetEnabled(bool Enabled);

  // Returns whether tracking is on.
  bool IsEnabled() const { return m_Tracking.Enabled; }

  // Switches the asynchronous mode; forgets every track.
  // Async: whether to find new tags on a background thread.
  void SetAsync(bool Async);

  // Returns whether the asynchronous mode is on.
  bool IsAsync() const { return m_Tracking.Async; }

  // Returns the live configuration; call Reset() after changing it.
  TrackingConfig &GetTracking() { return m_Tracking; }

  // Blocks until the background detector is idle; its result is kept for the next Detect().
  void WaitBackground();

  // Returns which way the last frame was detected.
  Path GetLastPath() const { return m_LastPath; }

  // Returns the full detector's GPU stage, owned by this object.
  GpuDetector &GetGpu() { return *m_pGpu; }

  // Returns the full detector's configuration.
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

  // Returns the counts since construction.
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

  // Returns the largest speed of a track's corners, in pixels per frame.
  // t: the track.
  static double Speed(const Track &t);

  // Runs the full detector on the frame and returns its detections.
  // pGreyFrame: the greyscale frame, width * height bytes.
  const DetectionList *DetectFull(const uint8_t *pGreyFrame);

  // Detects a frame in asynchronous mode: tracks on it and starts a background pass when one is due, or runs the full
  // detector if nothing can be tracked. Returns the frame's detections.
  // pGreyFrame: the greyscale frame, width * height bytes.
  const DetectionList *DetectAsync(const uint8_t *pGreyFrame);

  // Tracks the entries of m_Tracks on the frame and updates the tracks. Returns the detections, or null, leaving the
  // tracks as they were. With Partial and without AsyncDropLost, a lost non-tentative track also gives null.
  // pGreyFrame: the greyscale frame, width * height bytes.
  // Partial: report the tracks that succeed (null if none); otherwise all must succeed.
  // pPath: set to kTracked on success.
  const DetectionList *TrackFrame(const uint8_t *pGreyFrame, bool Partial, Path *pPath);

  // Decodes tracks from their corners, feeding each tag's refined corners back until they stop moving. Returns the last
  // decode's detections, or null if nothing was decoded.
  // pGreyFrame: the greyscale frame, width * height bytes.
  // Active: indices into m_Tracks to decode.
  // Start: predicted quads, one per track, against which jumps are judged.
  // pCur: the quads to decode from, one per track; updated with the refined corners.
  // ok: one flag per track, set when it decodes as itself and has settled.
  const DetectionList *Solve(const uint8_t *pGreyFrame, std::vector<size_t> Active,
                             const std::vector<DetectedQuad> &Start, std::vector<DetectedQuad> *pCur,
                             std::vector<char> *ok);

  // Predicts where a track's quad is in the next frame from its velocity.
  // t: the track.
  // q: receives the corners, in quad order.
  void PredictQuad(const Track &t, DetectedQuad *q) const;

  // Returns whether a detection is a believable continuation of a track: same id, enough margin, and a plausible size
  // and position.
  // Det: the detection.
  // t: the track.
  // From: the quad it was expected at.
  bool Accept(const Detection &Det, const Track &t, const DetectedQuad &From) const;

  // Refines a track's predicted quad on a box-decimated crop until it settles. Returns false if the tag is too small
  // for it, is not found or does not settle. EnsureCoarse() must have been called.
  // pGreyFrame: the greyscale frame, width * height bytes.
  // t: the track.
  // d: the decimation factor.
  // pOut: receives the corners in frame pixels; unspecified on failure.
  bool CoarseStart(const uint8_t *pGreyFrame, const Track &t, int d, DetectedQuad *pOut);

  // Makes the decoder that CoarseStart() uses, if there is none.
  void EnsureCoarse();

  // Replaces the tracks with the frame's detections, taking velocities from the previous tracks. Clears them if an id
  // occurs twice.
  // Detections: the frame's tags.
  void UpdateTracks(const DetectionList &Detections);

  // Starts the background thread and its decoder, if not running, and replaces the quad decoder with one that has a
  // worker pool of its own.
  void EnsureBackground();

  // Stops and joins the background thread, if there is one.
  void StopBackground();

  // Runs the background thread: detects each frame handed over and stores the result.
  void BackgroundMain();

  // Hands a frame to the background thread, unless it is still busy.
  // pGreyFrame: the frame; copied if AsyncCopy is on.
  void StartBackground(const uint8_t *pGreyFrame);

  // Adds the new tags of a finished background result as tentative tracks. A result older than the last full detection,
  // or with an id twice, is dropped.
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
