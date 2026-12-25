#include "vkapriltag/TrackingDetector.h"

#include "Geometry.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace vkat {
namespace {

// Returns the mean side length of a quad.
// p: the four corners in pixels.
double Side(const double p[4][2]) { return geom::MeanSide(p); }

// Copies a detection's corners into a quad; detection corners run opposite to quad corners (quad p[k] = detection p[3 -
// k]).
// Det: the detection.
// q: receives the corners.
void QuadFromDetection(const Detection &Det, DetectedQuad *q) {
  for (int k = 0; k < 4; ++k) {
    q->p[3 - k][0] = Det.p[k][0];
    q->p[3 - k][1] = Det.p[k][1];
  }
}

// Returns the farthest any corner lies from its counterpart, in pixels.
// Det: the detection.
// q: the quad, in quad corner order.
double MaxShift(const Detection &Det, const DetectedQuad &q) {
  double Shift = 0.0;
  for (int k = 0; k < 4; ++k) {
    Shift = std::max(Shift, std::hypot(Det.p[k][0] - q.p[3 - k][0], Det.p[k][1] - q.p[3 - k][1]));
  }
  return Shift;
}

// Averages d x d blocks of a window of an image.
// pSrc: the image.
// Stride: bytes per row.
// x0: left of the window.
// y0: its top.
// w: its width in pixels.
// h: its height.
// d: the block side.
// pOut: resized to (w / d) x (h / d) and filled.
void BoxDecimate(const uint8_t *pSrc, int Stride, int x0, int y0, int w, int h, int d, std::vector<uint8_t> *pOut) {
  const int ow = w / d, oh = h / d;
  pOut->resize(static_cast<size_t>(ow) * oh);
  const int Area = d * d;
  for (int y = 0; y < oh; ++y) {
    for (int x = 0; x < ow; ++x) {
      int Sum = 0;
      for (int dy = 0; dy < d; ++dy) {
        const uint8_t *pRow = pSrc + static_cast<size_t>(y0 + y * d + dy) * Stride + x0 + x * d;
        for (int dx = 0; dx < d; ++dx) Sum += pRow[dx];
      }
      (*pOut)[static_cast<size_t>(y) * ow + x] = static_cast<uint8_t>((Sum + Area / 2) / Area);
    }
  }
}

}  // namespace

double TrackingDetector::Speed(const Track &t) {
  double PixelSpeed = 0.0;
  for (int k = 0; k < 4; ++k) PixelSpeed = std::max(PixelSpeed, std::hypot(t.v[k][0], t.v[k][1]));
  return PixelSpeed;
}

TrackingDetector::TrackingDetector(vk::Context &Ctx, const TagDecoderConfig &DecoderConfig, const DetectorConfig &Config,
                                   const TrackingConfig &Tracking, vk::Lane *pLane)
    : m_Config(Config), m_Tracking(Tracking), m_DecoderConfig(DecoderConfig) {
  m_pGpu = std::make_unique<GpuDetector>(Ctx, pLane != nullptr ? *pLane : Ctx.GetDefaultLane(), m_Config);
  m_pPool = MakeWorkerPool(m_Config);
  m_pQuadDecode = std::make_unique<QuadDecode>(m_Config, m_pPool);
  if (!m_Tracking.Async) m_pGpu->SetDecimationPool(m_pPool);
  m_pFullDecoder = std::make_unique<TagDecoder>(m_DecoderConfig, m_Config.Decimation, m_Config.CpuThreads,
                                                m_Config.ProbeMargin, m_Config.PoolOptions(), false, m_Config.SmallTagRescue, m_pPool);
}

TrackingDetector::~TrackingDetector() {
  StopBackground();
  m_pCoarseDecoder.reset();
  m_pBgDecoder.reset();
  m_pFullDecoder.reset();
}

void TrackingDetector::WaitBackground() {
  std::unique_lock<std::mutex> Lock(m_BgMutex);
  m_BgIdleCv.wait(Lock, [&] { return !m_BgRunning; });
}

void TrackingDetector::Reset() {
  WaitBackground();
  {
    std::lock_guard<std::mutex> Lock(m_BgMutex);
    m_BgReady = false;
  }
  m_Tracks.clear();
  m_TrackedRun = 0;
  m_Skip = 0;
  m_Backoff = 1;
}

void TrackingDetector::SetEnabled(bool Enabled) {
  m_Tracking.Enabled = Enabled;
  Reset();
}

void TrackingDetector::SetAsync(bool Async) {
  m_Tracking.Async = Async;
  m_pGpu->SetDecimationPool(Async ? nullptr : m_pPool);
  Reset();
}

const DetectionList &TrackingDetector::Detect(const uint8_t *pGreyFrame) {
  ++m_FrameIndex;
  m_pGpu->SetAutoPrewarm(!m_Tracking.Enabled);
  if (m_Tracking.Enabled && m_Tracking.Async) return *DetectAsync(pGreyFrame);
  if (m_Skip > 0) --m_Skip;
  if (m_Tracking.Enabled && !m_Tracks.empty() && m_Skip == 0 && m_TrackedRun + 1 < m_Tracking.KeyframeInterval) {
    Path FramePath = Path::kTracked;
    if (const DetectionList *pDetections = TrackFrame(pGreyFrame, false, &FramePath)) {
      ++m_TrackedRun;
      m_pGpu->NoteFrame();
      if (m_TrackedRun + 1 >= m_Tracking.KeyframeInterval) m_pGpu->ExpectGpuFrame();
      m_Backoff = 1;
      m_LastPath = FramePath;
      ++m_Stats.FramesTracked;
      return *pDetections;
    }
    ++m_Stats.TrackedAttemptsFailed;
    m_Skip = m_Backoff + 1;
    m_Backoff = std::min(m_Backoff * 2, m_Tracking.KeyframeInterval);
  }
  const DetectionList *pDetections = DetectFull(pGreyFrame);
  m_LastPath = Path::kFull;
  ++m_Stats.FramesFull;
  if (m_Tracking.Enabled) {
    UpdateTracks(*pDetections);
  } else {
    m_Tracks.clear();
  }
  m_TrackedRun = 0;
  return *pDetections;
}

const DetectionList *TrackingDetector::DetectAsync(const uint8_t *pGreyFrame) {
  EnsureBackground();
  {
    std::unique_lock<std::mutex> Lock(m_BgMutex);
    m_BgIdleCv.wait(Lock, [&] { return !(m_BgRunning && m_BgBorrowed); });
  }
  CollectBackground();
  if (!m_Tracks.empty()) {
    Path FramePath = Path::kTracked;
    if (const DetectionList *pDetections = TrackFrame(pGreyFrame, true, &FramePath)) {
      m_LastPath = FramePath;
      ++m_Stats.FramesTracked;
      if (m_FrameIndex - m_LastBgStart >= m_Tracking.AsyncInterval && m_FrameIndex - m_LastFullIndex > 2) {
        StartBackground(pGreyFrame);
      }
      return pDetections;
    }
    ++m_Stats.TrackedAttemptsFailed;
  }
  WaitBackground();
  {
    std::lock_guard<std::mutex> Lock(m_BgMutex);
    m_BgReady = false;
  }
  const DetectionList *pDetections = DetectFull(pGreyFrame);
  m_LastFullIndex = m_FrameIndex;
  m_LastPath = Path::kFull;
  ++m_Stats.FramesFull;
  UpdateTracks(*pDetections);
  return pDetections;
}

const DetectionList *TrackingDetector::DetectFull(const uint8_t *pGreyFrame) {
  m_pGpu->Detect(pGreyFrame);
  const std::vector<DetectedQuad> Quads = m_pQuadDecode->Decode(m_pGpu->LastLineFitPoints);
  return &m_pFullDecoder->Decode(Quads, pGreyFrame, m_Config.Width, m_Config.Height, m_Config.ReversedBorder);
}

void TrackingDetector::EnsureBackground() {
  if (m_BgThread.joinable()) return;
  // The background thread runs m_pQuadDecode while the caller tracks with m_pFullDecoder: separate pools.
  m_pQuadDecode = std::make_unique<QuadDecode>(m_Config);
  m_pBgDecoder = std::make_unique<TagDecoder>(m_DecoderConfig, m_Config.Decimation, m_Tracking.AsyncThreads,
                                              m_Config.ProbeMargin, m_Config.PoolOptions(), true, m_Config.SmallTagRescue);
  m_BgStop = false;
  m_BgThread = std::thread([this] { BackgroundMain(); });
}

void TrackingDetector::StopBackground() {
  if (!m_BgThread.joinable()) return;
  {
    std::lock_guard<std::mutex> Lock(m_BgMutex);
    m_BgStop = true;
  }
  m_BgJobCv.notify_all();
  m_BgThread.join();
}

void TrackingDetector::StartBackground(const uint8_t *pGreyFrame) {
  {
    std::lock_guard<std::mutex> Lock(m_BgMutex);
    if (m_BgRunning) return;
  }
  const uint8_t *pFrame = pGreyFrame;
  if (m_Tracking.AsyncCopy) {
    const auto t0 = std::chrono::steady_clock::now();
    m_BgCopy.resize(static_cast<size_t>(m_Config.Width) * m_Config.Height);
    std::memcpy(m_BgCopy.data(), pGreyFrame, m_BgCopy.size());
    pFrame = m_BgCopy.data();
    m_Stats.CopyMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  }
  {
    std::lock_guard<std::mutex> Lock(m_BgMutex);
    m_pBgFrame = pFrame;
    m_BgBorrowed = !m_Tracking.AsyncCopy;
    m_BgFrameIndex = m_FrameIndex;
    m_BgJob = true;
    m_BgRunning = true;
  }
  m_LastBgStart = m_FrameIndex;
  ++m_Stats.BackgroundRuns;
  m_BgJobCv.notify_one();
}

void TrackingDetector::BackgroundMain() {
  std::unique_lock<std::mutex> Lock(m_BgMutex);
  for (;;) {
    m_BgJobCv.wait(Lock, [&] { return m_BgStop || m_BgJob; });
    if (m_BgStop) return;
    m_BgJob = false;
    const uint8_t *pFrame = m_pBgFrame;
    const uint64_t Index = m_BgFrameIndex;
    Lock.unlock();
    std::vector<Track> Result;
    try {
      m_pGpu->Detect(pFrame);
      const std::vector<DetectedQuad> Quads = m_pQuadDecode->Decode(m_pGpu->LastLineFitPoints);
      const DetectionList &Detections = m_pBgDecoder->Decode(Quads, pFrame, m_Config.Width, m_Config.Height, m_Config.ReversedBorder);
      for (const Detection &Det : Detections) {
        Track t;
        t.Id = Det.Id;
        t.Margin = Det.DecisionMargin;
        for (int k = 0; k < 4; ++k) {
          t.p[k][0] = Det.p[k][0];
          t.p[k][1] = Det.p[k][1];
        }
        Result.push_back(t);
      }
    } catch (...) {
      Result.clear();
    }
    Lock.lock();
    m_BgResult = std::move(Result);
    m_BgResultIndex = Index;
    m_BgReady = true;
    m_BgRunning = false;
    m_BgIdleCv.notify_all();
  }
}

void TrackingDetector::CollectBackground() {
  std::vector<Track> Result;
  uint64_t Index;
  {
    std::lock_guard<std::mutex> Lock(m_BgMutex);
    if (!m_BgReady) return;
    Result = std::move(m_BgResult);
    Index = m_BgResultIndex;
    m_BgReady = false;
  }
  if (Index <= m_LastFullIndex) return;
  for (size_t a = 0; a < Result.size(); ++a) {
    for (size_t b = a + 1; b < Result.size(); ++b) {
      if (Result[a].Id == Result[b].Id) return;
    }
  }
  for (Track &t : Result) {
    const bool Known = std::any_of(m_Tracks.begin(), m_Tracks.end(), [&](const Track &o) { return o.Id == t.Id; });
    if (Known) continue;
    t.Span = static_cast<uint32_t>(m_FrameIndex - Index);
    t.Tentative = true;
    m_Tracks.push_back(t);
  }
}

void TrackingDetector::UpdateTracks(const DetectionList &Detections) {
  std::vector<Track> Next;
  for (const Detection &Det : Detections) {
    Track t;
    t.Id = Det.Id;
    t.Margin = Det.DecisionMargin;
    for (int k = 0; k < 4; ++k) {
      t.p[k][0] = Det.p[k][0];
      t.p[k][1] = Det.p[k][1];
    }
    const auto Old = std::find_if(m_Tracks.begin(), m_Tracks.end(),
                                  [&](const Track &o) { return o.Id == t.Id; });
    if (Old != m_Tracks.end()) {
      const double Span = std::max<uint32_t>(Old->Span, 1);
      for (int k = 0; k < 4; ++k) {
        for (int c = 0; c < 2; ++c) t.v[k][c] = (t.p[k][c] - Old->p[k][c]) / Span;
      }
    }
    Next.push_back(t);
  }
  // The same ID twice cannot be told apart by ID, so such a scene is never tracked.
  for (size_t a = 0; a < Next.size(); ++a) {
    for (size_t b = a + 1; b < Next.size(); ++b) {
      if (Next[a].Id == Next[b].Id) Next.clear();
    }
    if (Next.empty()) break;
  }
  m_Tracks = std::move(Next);
}

void TrackingDetector::PredictQuad(const Track &t, DetectedQuad *q) const {
  for (int k = 0; k < 4; ++k) {
    q->p[3 - k][0] = t.p[k][0] + t.v[k][0];
    q->p[3 - k][1] = t.p[k][1] + t.v[k][1];
  }
}

bool TrackingDetector::Accept(const Detection &Det, const Track &t, const DetectedQuad &From) const {
  if (Det.Id != t.Id) return false;
  if (Det.DecisionMargin < m_Tracking.MinMargin ||
      Det.DecisionMargin < m_Tracking.MinMarginRatio * t.Margin) {
    return false;
  }
  const double SideLength = Side(t.p);
  const double Ratio = Side(Det.p) / SideLength;
  if (Ratio > m_Tracking.MaxScaleChange || Ratio * m_Tracking.MaxScaleChange < 1.0) return false;
  double cx, cy;
  geom::QuadCentre(From.p, &cx, &cy);
  return std::hypot(Det.c[0] - cx, Det.c[1] - cy) <= m_Tracking.MaxJumpFrac * SideLength;
}

bool TrackingDetector::CoarseStart(const uint8_t *pGreyFrame, const Track &t, int d, DetectedQuad *pOut) {
  const int w = static_cast<int>(m_Config.Width), h = static_cast<int>(m_Config.Height);
  const double SideLength = Side(t.p);
  if (SideLength / d < 16.0) return false;
  DetectedQuad Pred;
  PredictQuad(t, &Pred);
  double x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9;
  for (int k = 0; k < 4; ++k) {
    const double *pBoth[2] = {t.p[k], Pred.p[k]};
    for (const double *p : pBoth) {
      x0 = std::min(x0, p[0]);
      x1 = std::max(x1, p[0]);
      y0 = std::min(y0, p[1]);
      y1 = std::max(y1, p[1]);
    }
  }
  const double Pad = std::max(16.0, m_Tracking.CoarsePadFrac * SideLength) + 4.0 * d;
  const int rx0 = std::max(0, static_cast<int>(std::floor(x0 - Pad)));
  const int ry0 = std::max(0, static_cast<int>(std::floor(y0 - Pad)));
  const int rx1 = std::min(w, static_cast<int>(std::ceil(x1 + Pad)));
  const int ry1 = std::min(h, static_cast<int>(std::ceil(y1 + Pad)));
  const int ow = (rx1 - rx0) / d, oh = (ry1 - ry0) / d;
  if (ow < 16 || oh < 16) return false;
  BoxDecimate(pGreyFrame, w, rx0, ry0, ow * d, oh * d, d, &m_CoarseImg);
  const double Centre = 0.5 * (d - 1);
  DetectedQuad q;
  for (int k = 0; k < 4; ++k) {
    q.p[k][0] = (Pred.p[k][0] - rx0 - Centre) / d;
    q.p[k][1] = (Pred.p[k][1] - ry0 - Centre) / d;
  }
  bool Settled = false;
  for (int Iter = 0; Iter < 8 && !Settled; ++Iter) {
    const DetectionList &Detections = m_pCoarseDecoder->Decode({q}, m_CoarseImg.data(), static_cast<uint32_t>(ow),
                                                               static_cast<uint32_t>(oh), m_Config.ReversedBorder);
    if (Detections.size() != 1) return false;
    const Detection &Det = Detections[0];
    if (Det.Id != t.Id || Det.DecisionMargin < 0.5f * m_Tracking.MinMargin) return false;
    Settled = MaxShift(Det, q) <= m_Tracking.CoarseConvergePx;
    QuadFromDetection(Det, &q);
  }
  if (!Settled) return false;
  for (int k = 0; k < 4; ++k) {
    if (q.p[k][0] < 2.0 || q.p[k][1] < 2.0 || q.p[k][0] > ow - 3.0 || q.p[k][1] > oh - 3.0) return false;
    pOut->p[k][0] = q.p[k][0] * d + rx0 + Centre;
    pOut->p[k][1] = q.p[k][1] * d + ry0 + Centre;
  }
  const double Ratio = Side(pOut->p) / SideLength;
  return Ratio <= m_Tracking.MaxScaleChange && Ratio * m_Tracking.MaxScaleChange >= 1.0;
}

void TrackingDetector::EnsureCoarse() {
  if (m_pCoarseDecoder) return;
  m_pCoarseDecoder = std::make_unique<TagDecoder>(m_DecoderConfig, 2, 1, 0.0f,
                                                  m_Config.PoolOptions(), false, m_Config.SmallTagRescue);
}

const DetectionList *TrackingDetector::Solve(const uint8_t *pGreyFrame, std::vector<size_t> Active,
                                              const std::vector<DetectedQuad> &Start, std::vector<DetectedQuad> *pCur,
                                              std::vector<char> *ok) {
  const DetectionList *pDetections = nullptr;
  for (size_t i : Active) (*ok)[i] = 0;
  for (uint32_t Iter = 0; Iter < m_Tracking.MaxIterations && !Active.empty(); ++Iter) {
    std::vector<DetectedQuad> Quads;
    for (size_t i : Active) Quads.push_back((*pCur)[i]);
    pDetections = &m_pFullDecoder->Decode(Quads, pGreyFrame, m_Config.Width, m_Config.Height, m_Config.ReversedBorder);
    std::vector<size_t> Next;
    bool Moving = false;
    for (size_t i : Active) {
      const Detection *pHit = nullptr;
      int Hits = 0;
      for (const Detection &Det : *pDetections) {
        if (Det.Id == m_Tracks[i].Id) {
          pHit = &Det;
          ++Hits;
        }
      }
      (*ok)[i] = 0;
      if (Hits != 1 || !Accept(*pHit, m_Tracks[i], Start[i])) continue;
      const double Shift = MaxShift(*pHit, (*pCur)[i]);
      QuadFromDetection(*pHit, &(*pCur)[i]);
      if (Shift > m_Tracking.ConvergePx) {
        if (Iter == 0 && Shift > m_Tracking.MaxFirstShiftPx) continue;
        Moving = true;
      } else {
        (*ok)[i] = 1;
      }
      Next.push_back(i);
    }
    Active = std::move(Next);
    if (!Moving) break;
  }
  return pDetections;
}

const DetectionList *TrackingDetector::TrackFrame(const uint8_t *pGreyFrame, bool Partial, Path *pPath) {
  const size_t n = m_Tracks.size();
  const double w = m_Config.Width, h = m_Config.Height;
  std::vector<DetectedQuad> Start(n), Cur;
  std::vector<char> ok(n, 0);
  std::vector<size_t> Active;
  for (size_t i = 0; i < n; ++i) {
    PredictQuad(m_Tracks[i], &Start[i]);
    bool Edge = false;
    for (int k = 0; k < 4; ++k) {
      Edge = Edge || Start[i].p[k][0] < 2.0 || Start[i].p[k][1] < 2.0 || Start[i].p[k][0] > w - 3.0 ||
             Start[i].p[k][1] > h - 3.0;
    }
    if (Edge && Partial && m_Tracks[i].Tentative) continue;
    if (Edge) return nullptr;
    Active.push_back(i);
  }
  if (Active.empty()) return nullptr;
  // A track from the background detector is not trusted to a refine from its old corners: it starts from
  // a decimated refine.
  for (size_t i : std::vector<size_t>(Active)) {
    if (!m_Tracks[i].Tentative) continue;
    EnsureCoarse();
    const int d0 = std::clamp(static_cast<int>(std::ceil(Speed(m_Tracks[i]) / 8.0)), 2, 8);
    DetectedQuad q;
    if (CoarseStart(pGreyFrame, m_Tracks[i], d0, &q) || (d0 < 8 && CoarseStart(pGreyFrame, m_Tracks[i], 2 * d0, &q))) {
      Start[i] = q;
    } else {
      Active.erase(std::find(Active.begin(), Active.end(), i));
    }
  }
  if (Active.empty()) return nullptr;
  Cur = Start;
  const DetectionList *pSolved = Solve(pGreyFrame, Active, Start, &Cur, &ok);

  std::vector<size_t> Accepted;
  for (size_t i : Active) {
    if (ok[i]) Accepted.push_back(i);
  }
  if (Accepted.empty() || (!Partial && Accepted.size() != n)) return nullptr;
  if (Partial && !m_Tracking.AsyncDropLost) {
    for (size_t i = 0; i < n; ++i) {
      if (!m_Tracks[i].Tentative && std::find(Accepted.begin(), Accepted.end(), i) == Accepted.end()) return nullptr;
    }
  }
  // Only accepted tracks are reported: the other detections are left out.
  m_TrackedOut.clear();
  for (const Detection &Det : *pSolved) {
    if (std::any_of(Accepted.begin(), Accepted.end(), [&](size_t i) { return m_Tracks[i].Id == Det.Id; })) {
      m_TrackedOut.push_back(Det);
    }
  }
  for (size_t i = 0; i < n; ++i) {
    if (!m_Tracks[i].Tentative) continue;
    const bool in = std::find(Accepted.begin(), Accepted.end(), i) != Accepted.end();
    ++(in ? m_Stats.TentativeAccepted : m_Stats.TentativeRejected);
  }
  for (size_t i = 0; i < n; ++i) {
    if (!m_Tracks[i].Tentative && std::find(Accepted.begin(), Accepted.end(), i) == Accepted.end()) ++m_Stats.TracksDropped;
  }
  UpdateTracks(m_TrackedOut);
  *pPath = Path::kTracked;
  return &m_TrackedOut;
}

}  // namespace vkat
