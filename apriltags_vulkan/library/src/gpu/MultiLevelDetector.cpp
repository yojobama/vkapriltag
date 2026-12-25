#include "vkapriltag/gpu/MultiLevelDetector.h"

#include "Geometry.h"

#include <algorithm>
#include <cmath>
#include <utility>

namespace vkat {
namespace {

struct QuadShape {
  double cx, cy, Side;
};

// Returns the centre and mean side of a quad.
// q: the quad.
QuadShape ShapeOf(const DetectedQuad &q) {
  QuadShape s{0, 0, geom::MeanSide(q.p)};
  geom::QuadCentre(q.p, &s.cx, &s.cy);
  return s;
}

// Returns whether two quads outline the same tag: centres within a third of a side, sides within a quarter.
// a: one quad's shape.
// b: the other's.
bool SameTag(const QuadShape &a, const QuadShape &b) {
  const double Side = std::max(a.Side, b.Side);
  return std::hypot(a.cx - b.cx, a.cy - b.cy) < Side / 3.0 && std::fabs(a.Side - b.Side) < Side / 4.0;
}

}  // namespace

MultiLevelDetector::MultiLevelDetector(vk::Context &Ctx, const DetectorConfig &Base,
                                       std::vector<LevelSpec> Levels, vk::Lane *pLane) {
  m_pPool = MakeWorkerPool(Base);
  // Coarsest first, so a finer level's duplicate of a quad is the one dropped.
  std::stable_sort(Levels.begin(), Levels.end(),
                   [](const LevelSpec &a, const LevelSpec &b) { return a.Decimation > b.Decimation; });
  for (const LevelSpec &Spec : Levels) {
    DetectorConfig Config = Base;
    Config.Decimation = Spec.Decimation;
    Config.BoxDecimate = Spec.Box;
    Config.MinTagPixels = Spec.MinTagPixels;
    Config.MaxTagPixels = Spec.MaxTagPixels;
    Level NewLevel;
    NewLevel.Spec = Spec;
    NewLevel.pDetector = std::make_unique<GpuDetector>(Ctx, pLane != nullptr ? *pLane : Ctx.GetDefaultLane(), Config);
    NewLevel.pDetector->SetDecimationPool(m_pPool);
    NewLevel.pQuadDecode = std::make_unique<QuadDecode>(Config, m_pPool);
    m_Levels.push_back(std::move(NewLevel));
  }
}

std::vector<DetectedQuad> MultiLevelDetector::Detect(const uint8_t *pGrey) {
  std::vector<DetectedQuad> Merged;
  std::vector<QuadShape> Shapes;
  m_LastGpuMs = 0.0;
  for (Level &OneLevel : m_Levels) {
    OneLevel.pDetector->Detect(pGrey);
    m_LastGpuMs += OneLevel.pDetector->GetLastProfile().GpuMs;
    for (const DetectedQuad &q : OneLevel.pQuadDecode->Decode(OneLevel.pDetector->LastLineFitPoints)) {
      const QuadShape Shape = ShapeOf(q);
      const bool Seen = std::any_of(Shapes.begin(), Shapes.end(),
                                    [&](const QuadShape &s) { return SameTag(s, Shape); });
      if (Seen) continue;
      Shapes.push_back(Shape);
      Merged.push_back(q);
    }
  }
  return Merged;
}

}  // namespace vkat
