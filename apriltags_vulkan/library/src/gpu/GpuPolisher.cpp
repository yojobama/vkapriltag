#include "vkapriltag/gpu/GpuPolisher.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <string>

#include "vkapriltag/common/Errors.h"
#include "vkapriltag/common/Options.h"
#include "vkapriltag/common/WorkerPool.h"
#include "vkapriltag/vk/EmbeddedShaders.h"

namespace vkat {

namespace {

constexpr VkBufferUsageFlags kStorage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;

// Returns the polish shader, embedded in the binary or else from SHADER_DIR.
vk::ShaderSource PolishShader() {
  if (const vk::EmbeddedShader *pEmbedded = vk::FindEmbeddedShader("polish")) {
    return vk::ShaderSource(pEmbedded->pCode, pEmbedded->Bytes, "polish");
  }
  return vk::ShaderSource(std::string(SHADER_DIR) + "/polish.comp.spv");
}

// Returns the polish shader's workgroup size. The shader holds the sums of eight subgroups; larger workgroups finish a
// tag sooner.
// Caps: the device's capabilities.
vk::WorkgroupSize PolishWorkgroup(const vk::DeviceCaps &Caps) {
  return {Caps.SubgroupSize >= 16 && Caps.MaxWorkgroupInvocations >= 128 ? 128u : 64u, 1, 1};
}

}  // namespace

std::shared_ptr<GpuPolisher> GpuPolisher::Create(const vk::Context &Ctx, const vk::Lane &QueueLane, const DetectorConfig &Config) {
  if (!Config.GpuPolish) return nullptr;
  const vk::DeviceCaps &Caps = Ctx.GetCaps();
  if (!Caps.UnifiedMemory || !Caps.HasSubgroupArithmetic || !Caps.HasSubgroupBallot || !Caps.HasSubgroupShuffle || Caps.SubgroupSize < 16) return nullptr;
  std::shared_ptr<GpuPolisher> pPolisher(new GpuPolisher(Ctx, QueueLane));
  const auto Usable = [](const vk::Buffer &b) { return b.IsHostVisible() && b.IsCoherent(); };
  const bool ok = pPolisher->m_pLane != nullptr && Usable(pPolisher->m_Tasks) && Usable(pPolisher->m_Order) && Usable(pPolisher->m_Pixels) &&
                  Usable(pPolisher->m_Results);
  return ok ? pPolisher : nullptr;
}

GpuPolisher::GpuPolisher(const vk::Context &Ctx, const vk::Lane &QueueLane)
    : m_pLane(Ctx.CreateSiblingLane(QueueLane)),
      m_Tasks(Ctx, kMaxTags * sizeof(PolishTask::Gpu), kStorage, vk::MemoryKind::kDeviceLocalMapped),
      m_Order(Ctx, kMaxTags * sizeof(uint32_t), kStorage, vk::MemoryKind::kDeviceLocalMapped),
      m_Pixels(Ctx, kMaxPixels, kStorage, vk::MemoryKind::kDeviceLocalMapped),
      m_Points(Ctx, kMaxPoints * 16, kStorage, vk::MemoryKind::kDeviceLocal),
      m_Rows(Ctx, kMaxPoints * 32, kStorage, vk::MemoryKind::kDeviceLocal),
      m_Results(Ctx, kMaxTags * sizeof(PolishFit), kStorage, vk::MemoryKind::kDeviceLocalMapped),
      m_Pipeline(Ctx, PolishShader(), {m_Tasks.Get(), m_Order.Get(), m_Pixels.Get(), m_Points.Get(), m_Rows.Get(), m_Results.Get()},
                 sizeof(uint32_t), PolishWorkgroup(Ctx.GetCaps())),
      m_Slots(kMaxTags) {
  const Options Env = Options::Current();
  m_MinTags = static_cast<size_t>(std::max(0, Env.Int("gpu_polish_tags", 16)));
  m_QuotaOption = static_cast<uint32_t>(std::max(0, Env.Int("gpu_polish_quota", 0)));
  for (auto &Flag : m_pFlags) Flag = std::make_unique<vk::CompletionFlag>(Ctx);
}

GpuPolisher::~GpuPolisher() {
  if (m_pLane != nullptr) m_pLane->WaitIdle();
}

bool GpuPolisher::Begin() {
  if (m_LastTags < m_MinTags) return false;
  m_pLane->WaitIdle();
  m_NextSlot = m_NextPixel = m_NextPoint = 0;
  m_Ready = m_Sent = m_Settled = m_Batches = 0;
  m_Taken = 0;
  m_Quota = m_QuotaOption != 0 ? m_QuotaOption : static_cast<uint32_t>(m_Share * static_cast<float>(m_LastTags) + 0.5f);
  // Two batches, so that the GPU starts early; every further one wakes the driver's threads.
  m_Batch = std::max(kMinBatchTags, (m_Quota + 1) / 2);
  return true;
}

bool GpuPolisher::Add(const Image *pImage, Detection *pDetection) {
  if (m_Taken.load(std::memory_order_relaxed) >= m_Quota || m_Taken.fetch_add(1, std::memory_order_relaxed) >= m_Quota) return false;
  uint32_t SlotIndex = 0;
  const bool Filled = Fill(pImage, pDetection, &SlotIndex);
  std::lock_guard<std::mutex> Lock(m_Mutex);
  if (Filled) static_cast<uint32_t *>(m_Order.GetMapped())[m_Ready++] = SlotIndex;
  ++m_Settled;
  const uint32_t Waiting = m_Ready - m_Sent;
  if (Waiting > 0 && m_Batches < kMaxBatches && (m_Settled == m_Quota || (Waiting >= m_Batch && m_Batches + 1 < kMaxBatches))) Submit(m_Ready);
  return Filled;
}

bool GpuPolisher::Fill(const Image *pImage, Detection *pDetection, uint32_t *pSlot) {
  PolishTask Task;
  if (!PreparePolish(pImage, pDetection, &Task)) return false;
  PolishTask::Gpu &g = Task.GpuTask;
  g.Stride = static_cast<uint32_t>(g.Columns + 3) & ~3u;
  const uint32_t Bytes = g.Stride * static_cast<uint32_t>(g.Rows);
  // Per kind of point; most tags use about a ninth of their box in all. Multiples of 16 keep a tag's rows together.
  g.Capacity = static_cast<uint32_t>(g.Columns) * static_cast<uint32_t>(g.Rows) / static_cast<uint32_t>(g.Thin) / 10 / 16 * 16 + 128;
  *pSlot = m_NextSlot.fetch_add(1);
  if (*pSlot >= kMaxTags) return false;
  g.Pixels = m_NextPixel.fetch_add(Bytes);
  if (g.Pixels + Bytes > kMaxPixels) return false;
  g.Points = m_NextPoint.fetch_add(3 * g.Capacity);
  if (g.Points + 3 * g.Capacity > kMaxPoints) return false;
  uint8_t *to = static_cast<uint8_t *>(m_Pixels.GetMapped()) + g.Pixels;
  for (int y = 0; y < g.Rows; ++y) {
    std::memcpy(to + static_cast<size_t>(y) * g.Stride, pImage->pData + static_cast<size_t>(g.y0 + y) * pImage->Stride + g.x0, static_cast<size_t>(g.Columns));
  }
  std::memcpy(static_cast<uint8_t *>(m_Tasks.GetMapped()) + *pSlot * sizeof(g), &g, sizeof(g));
  // Stays 0 if the GPU does not run the fit.
  std::memset(static_cast<PolishFit *>(m_Results.GetMapped()) + *pSlot, 0, sizeof(PolishFit));
  m_Slots[*pSlot].Task = Task;
  m_Slots[*pSlot].pDetection = pDetection;
  return true;
}

void GpuPolisher::Submit(uint32_t EndIndex) {
  vk::CompletionFlag &Flag = *m_pFlags[m_Batches];
  VkCommandBuffer Cmd = m_pLane->BeginCommands();
  Flag.Arm();
  m_Pipeline.DispatchRaw(Cmd, EndIndex - m_Sent, 1, 1, &m_Sent);
  Flag.RecordSet(Cmd);
  m_pLane->Submit(Cmd);
  m_BatchEnd[m_Batches++] = EndIndex;
  m_Sent = EndIndex;
}

void GpuPolisher::End(const Image *pImage, WorkerPool *pPool) {
  if (m_Ready > m_Sent) Submit(m_Ready);
  const auto *pOrder = static_cast<const uint32_t *>(m_Order.GetMapped());
  const auto *pFits = static_cast<const PolishFit *>(m_Results.GetMapped());
  uint32_t BeginIndex = 0;
  const auto t0 = std::chrono::steady_clock::now();
  auto LastDone = t0;
  for (uint32_t b = 0; b < m_Batches; ++b) {
    if (!m_pFlags[b]->Wait(std::chrono::milliseconds(5))) m_pLane->WaitIdle();
    LastDone = std::chrono::steady_clock::now();
    pPool->ParallelFor(m_BatchEnd[b] - BeginIndex, [&](size_t i, unsigned) {
      const uint32_t Index = pOrder[BeginIndex + i];
      const Slot &WorkSlot = m_Slots[Index];
      const PolishFit Fit = pFits[Index];
      if (FinishPolish(WorkSlot.Task, Fit, WorkSlot.pDetection) == PolishOutcome::kUnsuited) PolishDetection(pImage, WorkSlot.pDetection);
    });
    BeginIndex = m_BatchEnd[b];
  }
  if (m_Batches == 0) return;
  // The GPU should finish shortly after the CPU: too early and it could have done more, late and the CPU waited.
  const double WaitedMs = std::chrono::duration<double, std::milli>(LastDone - t0).count();
  if (WaitedMs < 0.1) m_Share = std::min(1.0f, m_Share + 0.04f);
  else if (WaitedMs > 0.4) m_Share = std::max(0.1f, m_Share - 0.04f);
}

}  // namespace vkat
