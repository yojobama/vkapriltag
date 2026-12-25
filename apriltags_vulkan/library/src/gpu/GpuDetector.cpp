#include "vkapriltag/gpu/GpuDetector.h"

#include "vkapriltag/gpu/GpuRefiner.h"

#include "vkapriltag/common/Errors.h"
#include "vkapriltag/common/Profiler.h"
#include "vkapriltag/gpu/CpuDecimate.h"
#include "vkapriltag/vk/EmbeddedShaders.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

#ifndef SHADER_DIR
#define SHADER_DIR "shaders"
#endif

namespace vkat {

namespace {

// Frames of at least this many bytes are decimated by several threads.
constexpr uint64_t kParallelDecimationBytes = uint64_t{1} << 18;

// Labelling iterations issued per convergence check (a merge pass plus one to observe no change).
constexpr uint32_t kUfIterationsPerChunk = 2;
// Dispatches per pre-warm burst and the pause between them in microseconds.
constexpr uint32_t kPrewarmBurst = 2;
constexpr uint32_t kPrewarmGapUs = 1000;

using Clock = std::chrono::steady_clock;

double MsSince(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

// Same timeline as prof::NowNs().
prof::Ns ToNs(Clock::time_point t) {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count();
}

// Prefers SPIR-V embedded in the binary, falling back to SHADER_DIR when the build has none
// (VKAPRILTAG_EMBED_SHADERS=OFF).
vk::ShaderSource ShaderPath(const char *pName) {
  if (const vk::EmbeddedShader *pEmbedded = vk::FindEmbeddedShader(pName)) {
    return vk::ShaderSource(pEmbedded->pCode, pEmbedded->Bytes, pName);
  }
  return vk::ShaderSource(std::string(SHADER_DIR) + "/" + pName + ".comp.spv");
}

const VkBufferUsageFlags kSsboUsage =
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
    VK_BUFFER_USAGE_TRANSFER_DST_BIT;

// Offsets (in 4-byte slots) into the shared counter readback staging buffer.
constexpr uint32_t kSlotUfChanged = 0;
constexpr uint32_t kSlotQbpCount = 1;
constexpr uint32_t kSlotSelectedCount = 2;
constexpr uint32_t kSlotPointCount = 3;
constexpr uint32_t kSlotRawBlobs = 4;
constexpr uint32_t kSlotHashDrops = 5;
constexpr uint32_t kSlotOversizedSortBlobs = 6;
constexpr uint32_t kCounterSlots = 7;
// In a slot until the GPU writes it; no counter gets this high.
constexpr uint32_t kNotWritten = UINT32_MAX;
constexpr VkDeviceSize kCounterStagingBytes = 64;

// Largest blob the sort orders (larger ones pass through unsorted); it also bounds mode 2's cost.
// A tag border at the largest frame (8191 decimated pixels a side) is about 50,000 points.

}  // namespace

GpuDetector::GpuDetector(vk::Context &Ctx, const DetectorConfig &Config)
    : GpuDetector(Ctx, Ctx.GetDefaultLane(), Config) {}

GpuDetector::GpuDetector(vk::Context &Ctx, vk::Lane &QueueLane, const DetectorConfig &Config)
    : GpuDetector(Ctx, QueueLane, nullptr, Config) {}

GpuDetector::~GpuDetector() {
  m_pKeepalive.reset();
  // Detect() returns only after its submission completes, so nothing recorded is in flight.
  for (const RecordedFrame &r : m_RecordedFrames) m_Lane.FreePersistentCommands(r.Cmd);
  if (m_UploadSemaphore != VK_NULL_HANDLE) {
    // Only this detector's lanes use the semaphore; vkDeviceWaitIdle would need every queue's lock.
    try {
      m_pTransferLane->WaitIdle();
      m_Lane.WaitIdle();
    } catch (...) {
      // The device is lost; nothing is executing any more.
    }
    vkDestroySemaphore(m_Context.GetDevice(), m_UploadSemaphore, nullptr);
  }
}

GpuDetector::GpuDetector(vk::Context &Ctx, vk::Lane &QueueLane, vk::Lane *pTransferLane,
                         const DetectorConfig &Config)
    : m_Context(Ctx), m_Lane(QueueLane), m_pTransferLane(pTransferLane), m_Config(Config),
      m_Env(Options::Current()) {
  if (m_pTransferLane != nullptr) {
    VkSemaphoreCreateInfo SemInfo{};
    SemInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    vk::CheckVk(vkCreateSemaphore(m_Context.GetDevice(), &SemInfo, nullptr, &m_UploadSemaphore),
            "vkCreateSemaphore");
  }
  if (m_Config.Decimation == 0) {
    throw std::invalid_argument("decimation must be >= 1");
  }
  if (m_Config.Width % m_Config.Decimation != 0 || m_Config.Height % m_Config.Decimation != 0) {
    throw std::invalid_argument("width and height must each be evenly divisible by decimation");
  }
  // The boundary passes work on the decimated interior, which needs at least one pixel.
  if (m_Config.Width / m_Config.Decimation < 3 || m_Config.Height / m_Config.Decimation < 3) {
    throw std::invalid_argument("width/decimation and height/decimation must each be >= 3");
  }
  if (m_Config.MaxUfIterations == 0) {
    throw std::invalid_argument("max_uf_iterations must be >= 1");
  }
  // QBPoint/IPoint pack the doubled decimated coordinate (at most 2*width/decimation) into 14 bits
  // per axis; rejects configurations that would truncate it.
  const uint32_t MaxPackedX = 2u * (m_Config.Width / m_Config.Decimation);
  const uint32_t MaxPackedY = 2u * (m_Config.Height / m_Config.Decimation);
  if (MaxPackedX > 16383 || MaxPackedY > 16383) {
    throw std::invalid_argument(
        "2*(width/decimation) and 2*(height/decimation) must each be <= 16383");
  }
  // RawLineFitPoint packs blob_index into 22 bits (see common.glsl), bounding MaxRawBlobs.
  static_assert(sizeof(RawLineFitPoint) == 8, "RawLineFitPoint packing changed");
  if (m_Config.MaxRawBlobs > (1u << 22)) {
    throw std::invalid_argument(
        "max_raw_blobs must be <= 2^22 to fit RawLineFitPoint's packed blob_index");
  }

  // --- Settings and derived limits. These must all be applied before any capacity
  // or launch geometry is derived from the config. ---

  // Caps the boundary-point count, and with it device memory.
  if (const auto Parsed = m_Env.Long("max_points"); Parsed && *Parsed > 0) {
    m_Config.MaxBoundaryPoints = static_cast<uint32_t>(*Parsed);
  }
  if (m_Config.SmallTagRescue && m_Config.Decimation > 1) {
    m_Config.MinClusterPixels = std::min<uint32_t>(m_Config.MinClusterPixels, 8u);
    // Raises the contrast floor so noise specks of 8 to 24 pixels are not labelled.
    m_Config.MinWhiteBlackDiff = std::max<uint32_t>(m_Config.MinWhiteBlackDiff, 8u);
  }
  // Raises MinClusterPixels to what a tag of the smallest side (full-resolution pixels) has.
  if (m_Config.MinTagPixels > 0) {
    // Perimeter, in decimated pixels, of a square tag whose side is MinTagPixels.
    const uint32_t DerivedMinCluster = 4u * (m_Config.MinTagPixels / m_Config.Decimation);
    m_Config.MinClusterPixels = std::max(m_Config.MinClusterPixels, DerivedMinCluster);
  }
  if (m_Config.MaxTagPixels > 0) {
    const uint32_t DerivedMaxCluster = 8u * std::max(1u, m_Config.MaxTagPixels / m_Config.Decimation);
    m_Config.MaxClusterPixels = std::min(m_Config.MaxClusterPixels, DerivedMaxCluster);
  }
  // Floors MinClusterPixels at 2, as the ambiguous-pixel paths in uf_final.comp and
  // blob_diff.comp require.
  m_Config.MinClusterPixels = std::max(m_Config.MinClusterPixels, 2u);

  // Launch geometry comes from the device, never from a literal.
  const vk::DeviceCaps &Caps = m_Context.GetCaps();
  m_Plan = ResolvePlan(Caps, m_Config, m_Env);


  m_DecimatedWidth = m_Config.Width / m_Config.Decimation;
  m_DecimatedHeight = m_Config.Height / m_Config.Decimation;

  // Resolves MaxBlobs == 0 (auto) in proportion to the decimated pixel count, anchored at 2048 for
  // 1080p at decimation 2 and clamped to MaxRawBlobs.
  if (m_Config.MaxBlobs == 0) {
    constexpr uint64_t kAnchorDecimatedPx = 1920ull * 1080ull / 4ull;  // 1080p at decimation 2
    constexpr uint64_t kAnchorMaxBlobs = 2048ull;
    const uint64_t DecimatedPx =
        uint64_t(m_DecimatedWidth) * uint64_t(m_DecimatedHeight);
    const uint64_t Scaled = kAnchorMaxBlobs * DecimatedPx / kAnchorDecimatedPx;
    m_Config.MaxBlobs = static_cast<uint32_t>(
        std::min<uint64_t>(std::max<uint64_t>(Scaled, kAnchorMaxBlobs), m_Config.MaxRawBlobs));
  }
  // Rounded up; block_minmax.comp and threshold.comp handle the ragged trailing block.
  m_BlockWidth = (m_DecimatedWidth + 3) / 4;
  m_BlockHeight = (m_DecimatedHeight + 3) / 4;
  m_InteriorWidth = m_DecimatedWidth - 2;
  m_InteriorHeight = m_DecimatedHeight - 2;
  m_DenseQbpCount = 4u * m_InteriorWidth * m_InteriorHeight;

  m_QbpCapacity = m_DenseQbpCount;
  if (m_Config.MaxBoundaryPoints > 0) {
    m_QbpCapacity = std::min(m_QbpCapacity, m_Config.MaxBoundaryPoints);
  }
  m_IpointCapacity = m_QbpCapacity;

  // The greyscale frame is uploaded packed, four 8-bit pixels per uint32, the last word padded.
  m_GreyWords = (m_Config.Width * m_Config.Height + 3u) / 4u;


  // Every dispatch must fit maxComputeWorkGroupCount[0]. The per-pixel ones are checked here; the
  // capacities bound the device-built indirect counts (boundary points, blobs, large-sort runs).
  const uint64_t MaxGroups = Caps.MaxWorkgroupCount[0];
  const uint64_t DecimatedPixels = uint64_t(m_DecimatedWidth) * m_DecimatedHeight;
  if ((DecimatedPixels + m_Plan.Wg1d.x - 1) / m_Plan.Wg1d.x > MaxGroups) {
    throw UnsupportedError("the decimated frame exceeds this device's workgroup-count limit; "
                             "raise the decimation");
  }
  m_QbpCapacity = static_cast<uint32_t>(std::min<uint64_t>(m_QbpCapacity, MaxGroups * m_Plan.Wg1d.x));
  m_IpointCapacity = m_QbpCapacity;
  m_Config.MaxRawBlobs =
      static_cast<uint32_t>(std::min<uint64_t>(m_Config.MaxRawBlobs, MaxGroups * m_Plan.Wg1d.x));
  // The large-blob sort launches up to one workgroup per run or per workgroup of points, plus one
  // per listed blob for the remainders; half the limit each.
  const uint64_t SortPointsPerGroup =
      std::min(m_Plan.LocalSortSplit, m_Plan.LocalSortCap);
  m_QbpCapacity = static_cast<uint32_t>(
      std::min<uint64_t>(m_QbpCapacity, (MaxGroups / 2) * SortPointsPerGroup));
  m_IpointCapacity = m_QbpCapacity;
  m_Config.MaxBlobs =
      static_cast<uint32_t>(std::min<uint64_t>(m_Config.MaxBlobs, MaxGroups / 2));

  CreateBuffers();
  CreatePipelines();

  // Completion by polling a flag: automatic with device-coherent host memory (a word) and on Arm
  // GPUs (an event).
  constexpr uint32_t kVendorArm = 0x13B5;
  const bool WantFlag = m_Config.PollForCompletion.value_or(m_Context.GetCaps().HasDeviceCoherentMemory ||
                                                             m_Context.GetCaps().VendorId == kVendorArm);
  if (WantFlag && m_Plan.Prerecord && m_Plan.FusedSubmits) {
    m_pCompletionFlag = std::make_unique<vk::CompletionFlag>(m_Context);
  }

  int KeepaliveMs = m_Env.Int("keepalive_ms", m_Config.KeepaliveMs);
  if (KeepaliveMs < 0) {
    KeepaliveMs = m_Context.GetCaps().Type == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 6 : 0;
  }
  int PrewarmLeadUs = m_Env.Int("prewarm_lead_us", m_Config.PrewarmLeadUs);
  if (PrewarmLeadUs < 0) PrewarmLeadUs = 3000;
  if (KeepaliveMs > 0 || PrewarmLeadUs > 0) {
    if (std::unique_ptr<vk::Lane> pKeepaliveLane = m_Context.CreateSiblingLane(m_Lane)) {
      m_KeepaliveBuffer = vk::Buffer(m_Context, 4, kSsboUsage, vk::MemoryKind::kDeviceLocal);
      m_KeepalivePl = vk::ComputePipeline(m_Context, ShaderPath("keepalive"), {m_KeepaliveBuffer.Get()}, 0,
                                          vk::WorkgroupSize{1, 1, 1});
      KeepAlive::Options KeepAliveSettings;
      KeepAliveSettings.Interval = std::chrono::milliseconds(std::max(KeepaliveMs, 0));
      KeepAliveSettings.Lead = std::chrono::microseconds(PrewarmLeadUs);
      KeepAliveSettings.Burst = kPrewarmBurst;
      KeepAliveSettings.BurstGap = std::chrono::microseconds(kPrewarmGapUs);
      m_pKeepalive = std::make_unique<KeepAlive>(std::move(pKeepaliveLane), m_KeepalivePl, KeepAliveSettings);
    }
  }

  // Persists newly compiled pipelines immediately rather than only at ~Context().
  m_Context.FlushPipelineCache();

  // Opt-in per-shader GPU timing; tracing also enables it for the GPU track.
  bool WantTimestamps = prof::Enabled();
  if (const auto ts = m_Env.Long("APRILTAG_VK_TIMESTAMPS")) WantTimestamps = WantTimestamps || *ts != 0;
  if (WantTimestamps && Caps.TimestampsSupported) {
    m_TimestampPool = vk::QueryPool(m_Context.GetDevice(), kNumGpuStageSpans * 2);
    m_TimestampsEnabled = m_TimestampPool.IsValid();
  }
  if (VKAPRILTAG_PROFILING) m_GpuTrack = prof::Track("GPU");
}

void GpuDetector::CreateBuffers() {
  auto Ssbo = [this](VkDeviceSize Bytes) {
    vk::Buffer b(m_Context, std::max<VkDeviceSize>(Bytes, 4), kSsboUsage, vk::MemoryKind::kDeviceLocal);
    m_DeviceBytes += b.size();
    return b;
  };

  // Host-visible device memory written directly where the device has it (unified memory, or a
  // discrete GPU's mappable window); otherwise device-local, filled through a persistently mapped
  // staging buffer.
  m_GreyBuffer = vk::Buffer(
      m_Context, VkDeviceSize(m_GreyWords) * 4,
      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
      vk::MemoryKind::kDeviceLocalMapped,
      m_pTransferLane != nullptr ? m_Context.GetQueueFamilies() : std::vector<uint32_t>{});
  m_DeviceBytes += m_GreyBuffer.size();
  m_Plan.GreyDirectWrite = m_GreyBuffer.IsHostVisible();

  if (!m_Plan.GreyDirectWrite) {
    m_UploadStaging = vk::Buffer(m_Context, VkDeviceSize(m_GreyWords) * 4,
                                 VK_BUFFER_USAGE_TRANSFER_SRC_BIT, vk::MemoryKind::kHostVisible);
  }
  m_CounterStaging = vk::Buffer(m_Context, kCounterStagingBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                vk::MemoryKind::kHostVisibleCached);

  // 1 byte per pixel with storageBuffer8BitAccess, else 4. m_DecimatedBuffer and m_ThresholdedBuffer share
  // the setting.
  const VkDeviceSize DecimatedBytesPerPixel = m_Context.GetCaps().Has8bitStorage ? 1 : 4;
  const VkDeviceSize DecimatedBytes = VkDeviceSize(m_DecimatedWidth) * m_DecimatedHeight * DecimatedBytesPerPixel;
  if (m_Plan.WantCpuDecimate) {
    m_DecimatedBuffer = vk::Buffer(m_Context, std::max<VkDeviceSize>(DecimatedBytes, 4), kSsboUsage,
                                   vk::MemoryKind::kDeviceLocalMapped);
    m_DeviceBytes += m_DecimatedBuffer.size();
  } else {
    m_DecimatedBuffer = Ssbo(DecimatedBytes);
  }
  m_MinmaxUnfilteredBuffer = Ssbo(VkDeviceSize(m_BlockWidth) * m_BlockHeight * 4);
  m_MinmaxFilteredBuffer = Ssbo(VkDeviceSize(m_BlockWidth) * m_BlockHeight * 4);
  m_ContrastFloorBuffer = Ssbo(16);
  m_ActiveCellsBuffer = Ssbo(VkDeviceSize((m_BlockWidth + 15u) / 16u) * m_BlockHeight * 4);
  // The host writes these three with m_Plan.WantCpuThreshold.
  const auto Thresholding = [&](VkDeviceSize Bytes, VkBufferUsageFlags Extra) {
    vk::Buffer b(m_Context, Bytes, kSsboUsage | Extra,
                 m_Plan.WantCpuThreshold ? vk::MemoryKind::kDeviceLocalMapped : vk::MemoryKind::kDeviceLocal);
    m_DeviceBytes += b.size();
    return b;
  };
  m_CellListBuffer = Thresholding(VkDeviceSize((m_BlockWidth + 15u) / 16u * m_BlockHeight) * 4, 0);
  m_ThresholdedBuffer = Thresholding(VkDeviceSize(m_DecimatedWidth) * m_DecimatedHeight * DecimatedBytesPerPixel, 0);
  // The labelling passes' arguments over the listed cells (threshold_block_u8.comp).
  m_CellArgsBuffer = Thresholding(12, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);

  // BitRuns.glsl numbers its nodes by whole cells of 64 by 4 pixels.
  const VkDeviceSize Nodes = m_Plan.BitRuns ? VkDeviceSize((m_DecimatedWidth + 63u) / 64u * 64u) * ((m_DecimatedHeight + 3u) / 4u * 4u)
                                            : VkDeviceSize(m_DecimatedWidth) * m_DecimatedHeight;
  m_ParentBuffer = Ssbo(Nodes * 4);
  m_BlobSizeBuffer = Ssbo(Nodes * 4);
  // Also the conditional-rendering predicate for uf_compress (see m_Plan.PredicatedCompress).
  {
    const VkBufferUsageFlags Usage =
        kSsboUsage | (m_Plan.PredicatedCompress ? VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT : 0);
    vk::Buffer b(m_Context, 4, Usage, vk::MemoryKind::kDeviceLocal);
    m_DeviceBytes += b.size();
    m_UfChangedBuffer = std::move(b);
  }

  // QBPoint is packed into one uint32 on the GPU (see common.glsl); there is no host mirror.
  m_QbpCompactedBuffer = Ssbo(VkDeviceSize(m_QbpCapacity) * sizeof(uint32_t));
  m_QbpCounterBuffer = Ssbo(4);
  // Sized to the point capacity; one interleaved (rep0, rep1) uvec2 key per point.
  m_QbpKeysBuffer = Ssbo(VkDeviceSize(m_QbpCapacity) * 8);

  m_ExtentsBuffer = Ssbo(VkDeviceSize(ExtentsSlotCount(m_Config.MaxRawBlobs)) *
                         sizeof(MinMaxExtentsGpu));
  // Host-visible and cached where available, so QuadDecode reads it in place (see m_Plan.FusedSubmits);
  // otherwise staged.
  {
    vk::Buffer b(m_Context, VkDeviceSize(m_Config.MaxBlobs) * sizeof(MinMaxExtentsGpu), kSsboUsage,
                 vk::MemoryKind::kHostVisibleCached);
    m_DeviceBytes += b.size();
    m_SelectedExtentsBuffer = std::move(b);
  }
  m_Plan.ExtentsDirectRead =
      m_SelectedExtentsBuffer.IsHostVisible() && m_SelectedExtentsBuffer.IsHostCached();
  m_SelectedCounterBuffer = Ssbo(4);
  m_PointsTotalBuffer = Ssbo(4);
  m_RemapBuffer = Ssbo(VkDeviceSize(m_Config.MaxRawBlobs) * 4);

  m_IndexPointsBuffer = Ssbo(VkDeviceSize(m_IpointCapacity) * sizeof(IPoint));
  m_BlobPointOffsetsBuffer = Ssbo(VkDeviceSize(m_Config.MaxBlobs) * 4);

  // Host-visible and cached where available, so QuadDecode reads it in place; otherwise staged.
  {
    vk::Buffer b(m_Context, VkDeviceSize(m_IpointCapacity) * sizeof(RawLineFitPoint), kSsboUsage,
                 vk::MemoryKind::kHostVisibleCached);
    m_DeviceBytes += b.size();
    m_LineFitPointsBuffer = std::move(b);
  }
  m_Plan.LinefitDirectRead = m_LineFitPointsBuffer.IsHostVisible() && m_LineFitPointsBuffer.IsHostCached();

  FinalisePlan(m_Plan, m_Context.GetCaps(), m_Env, m_pTransferLane != nullptr,
               BufferOutcome{m_Plan.GreyDirectWrite, m_Plan.LinefitDirectRead, m_Plan.ExtentsDirectRead,
                             m_DecimatedBuffer.IsHostVisible() && m_DecimatedBuffer.IsCoherent(),
                             m_CellListBuffer.IsHostVisible() && m_CellListBuffer.IsCoherent() && m_ThresholdedBuffer.IsHostVisible() &&
                                 m_ThresholdedBuffer.IsCoherent() && m_CellArgsBuffer.IsHostVisible() && m_CellArgsBuffer.IsCoherent()});
  if (m_Plan.CpuThreshold) {
    m_pCpuThreshold = std::make_unique<CpuThreshold>(
        CpuThreshold::Settings{m_Config.Width, m_Config.Height, m_Config.Decimation, m_Plan.BoxDecimate,
                               m_Config.MinWhiteBlackDiff, m_Plan.AdaptiveFloor ? m_Plan.FloorScaleTenths : 0u});
  }

  // Open-addressing table for the (rep0, rep1) grouping, sized to MaxRawBlobs; hash_group.comp
  // drops points beyond its probe cap.
  m_HashTableSize = NextPow2(std::max(m_Config.MaxRawBlobs, 1u));
  m_HashOwnerBuffer = Ssbo(VkDeviceSize(m_HashTableSize) * 4);
  m_SlotDenseBuffer = Ssbo(VkDeviceSize(m_HashTableSize) * 4);
  m_PointSlotBuffer = Ssbo(VkDeviceSize(m_QbpCapacity) * 4);
  m_BlobCursorBuffer = Ssbo(VkDeviceSize(std::max(m_Config.MaxBlobs, 1u)) * 4);
  m_RawBlobCounterBuffer = Ssbo(4);
  m_HashDropCounterBuffer = Ssbo(4);
  m_OversizedSortCounterBuffer = Ssbo(4);
  {
    // Eight words of dispatch args and count, then three words (LargeBlob) per selected blob.
    vk::Buffer b(m_Context, VkDeviceSize(8 + 3 * std::max(m_Config.MaxBlobs, 1u)) * 4,
                 kSsboUsage | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, vk::MemoryKind::kDeviceLocal);
    m_DeviceBytes += b.size();
    m_LargeSortBuffer = std::move(b);
  }
  m_SortScratchBuffer = Ssbo(VkDeviceSize(m_IpointCapacity) * 4);
  if (m_Plan.SortCounting) m_SortBinsBuffer = Ssbo(VkDeviceSize(m_IpointCapacity) * 4);

  // VkDispatchIndirectCommands built on the device by Pl(Stage::kBuildBlobArgs).
  {
    // Slot 1: the boundary points, one per thread; slot 2: 4 per thread.
    vk::Buffer b(m_Context, 3 * 12, kSsboUsage | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
                vk::MemoryKind::kDeviceLocal);
    m_DeviceBytes += b.size();
    m_IndirectArgsBuffer = std::move(b);
  }
  {
    vk::Buffer b(m_Context, 2 * 12, kSsboUsage | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
                 vk::MemoryKind::kDeviceLocal);
    m_DeviceBytes += b.size();
    m_BlobArgsBuffer = std::move(b);
  }

  // Readback staging starts at a fixed size and grows on demand.
  const VkDeviceSize InitialReadback =
      VkDeviceSize(m_Config.MaxBlobs) * sizeof(MinMaxExtentsGpu) + 16 +
      VkDeviceSize(std::min<uint32_t>(m_IpointCapacity, 1u << 16)) * sizeof(RawLineFitPoint);
  EnsureReadbackCapacity(std::max<VkDeviceSize>(InitialReadback, 4096));
}

void GpuDetector::EnsureReadbackCapacity(VkDeviceSize Bytes) {
  if (Bytes <= m_ReadbackCapacity) return;
  // Grows geometrically.
  VkDeviceSize NewCapacity = std::max<VkDeviceSize>(m_ReadbackCapacity * 2, Bytes);
  m_ReadbackStaging = vk::Buffer(m_Context, NewCapacity, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                 vk::MemoryKind::kHostVisibleCached);
  m_ReadbackCapacity = m_ReadbackStaging.size();
}

VkBuffer GpuDetector::Handle(Buf Role) const {
  switch (Role) {
    case Buf::kGrey: return m_GreyBuffer.Get();
    case Buf::kDecimated: return m_DecimatedBuffer.Get();
    case Buf::kDecimatedView: return m_Plan.AliasDecimated ? m_GreyBuffer.Get() : m_DecimatedBuffer.Get();
    case Buf::kMinMaxUnfiltered: return m_MinmaxUnfilteredBuffer.Get();
    case Buf::kMinMaxFiltered: return m_MinmaxFilteredBuffer.Get();
    case Buf::kContrastFloor: return m_ContrastFloorBuffer.Get();
    case Buf::kActiveCells: return m_ActiveCellsBuffer.Get();
    case Buf::kCellList: return m_CellListBuffer.Get();
    case Buf::kCellArgs: return m_CellArgsBuffer.Get();
    case Buf::kThresholded: return m_ThresholdedBuffer.Get();
    case Buf::kParent: return m_ParentBuffer.Get();
    case Buf::kBlobSize: return m_BlobSizeBuffer.Get();
    case Buf::kUfChanged: return m_UfChangedBuffer.Get();
    case Buf::kQbpCompacted: return m_QbpCompactedBuffer.Get();
    case Buf::kQbpCounter: return m_QbpCounterBuffer.Get();
    case Buf::kQbpKeys: return m_QbpKeysBuffer.Get();
    case Buf::kExtents: return m_ExtentsBuffer.Get();
    case Buf::kSelectedExtents: return m_SelectedExtentsBuffer.Get();
    case Buf::kSelectedCounter: return m_SelectedCounterBuffer.Get();
    case Buf::kRemap: return m_RemapBuffer.Get();
    case Buf::kPointsTotal: return m_PointsTotalBuffer.Get();
    case Buf::kIndexPoints: return m_IndexPointsBuffer.Get();
    case Buf::kBlobPointOffsets: return m_BlobPointOffsetsBuffer.Get();
    case Buf::kLineFitPoints: return m_LineFitPointsBuffer.Get();
    case Buf::kHashOwner: return m_HashOwnerBuffer.Get();
    case Buf::kPointSlot: return m_PointSlotBuffer.Get();
    case Buf::kSlotDense: return m_SlotDenseBuffer.Get();
    case Buf::kBlobCursor: return m_BlobCursorBuffer.Get();
    case Buf::kRawBlobCounter: return m_RawBlobCounterBuffer.Get();
    case Buf::kHashDropCounter: return m_HashDropCounterBuffer.Get();
    case Buf::kOversizedSortCounter: return m_OversizedSortCounterBuffer.Get();
    case Buf::kLargeSort: return m_LargeSortBuffer.Get();
    case Buf::kSortScratch: return m_SortScratchBuffer.Get();
    // Bound but not used without the counting sort.
    case Buf::kSortBins: return m_Plan.SortCounting ? m_SortBinsBuffer.Get() : m_SortScratchBuffer.Get();
    case Buf::kIndirectArgs: return m_IndirectArgsBuffer.Get();
    case Buf::kBlobArgs: return m_BlobArgsBuffer.Get();
    case Buf::kCount: break;
  }
  return VK_NULL_HANDLE;
}


void GpuDetector::CreatePipelines() {
  const StageContext Stages{m_Plan, m_Config};
  for (size_t i = 0; i < kNumStages; ++i) {
    const StageDesc &Desc = StageInfo(static_cast<Stage>(i));
    if (!Desc.Enabled(Stages)) continue;
    std::vector<VkBuffer> pBuffers;
    for (Buf Role : Desc.Bindings) pBuffers.push_back(Handle(Role));
    const std::string ShaderName = Desc.ShaderFor(Stages);
    m_Pl[i] = vk::ComputePipeline(m_Context, ShaderPath(ShaderName.c_str()), pBuffers, Desc.PushBytes,
                                  Desc.Workgroup(Stages), Desc.Spec(Stages));
  }

  m_LeanPointGroups = std::min((m_QbpCapacity + m_Plan.Wg1d.x - 1u) / m_Plan.Wg1d.x, 128u);
  m_LeanSelectGroups = std::min((m_Config.MaxRawBlobs + m_Plan.Wg1d.x - 1u) / m_Plan.Wg1d.x, 32u);
}

void GpuDetector::RecordCounterCopy(VkCommandBuffer Cmd, const vk::Buffer &Counter,
                                    uint32_t Slot) {
  Counter.RecordCopyTo(Cmd, m_CounterStaging, 4, 0, VkDeviceSize(Slot) * 4);
}

void GpuDetector::ArmCounterSlots() {
  uint32_t Values[kCounterSlots];
  std::fill(std::begin(Values), std::end(Values), kNotWritten);
  m_CounterStaging.Write(Values, sizeof(Values));
}

uint32_t GpuDetector::ReadCounterSlot(uint32_t Slot) {
  VKA_PROF_SCOPE("gpu.counter_read");
  const auto t0 = Clock::now();
  uint32_t Value = 0;
  m_CounterStaging.Read(&Value, 4, VkDeviceSize(Slot) * 4);
  m_LastProfile.CpuCounterReadMs += MsSince(t0, Clock::now());
  // A driver that resets a hung GPU can signal the fence of work that never ran.
  if (Value == kNotWritten) throw DeviceError("the GPU did not finish the frame although its fence was signalled");
  return Value;
}

VkCommandBuffer GpuDetector::BeginTimedCommands() {
  VKA_PROF_SCOPE("gpu.begin_commands");
  const auto t0 = Clock::now();
  VkCommandBuffer Cmd = m_Lane.BeginCommands();
  m_LastProfile.CpuBeginMs += MsSince(t0, Clock::now());
  return Cmd;
}

void GpuDetector::SubmitTimedAndWait(VkCommandBuffer Cmd) {
  VKA_PROF_SCOPE("gpu.submit_wait");
  const auto t0 = Clock::now();
  if (prof::Enabled() && m_FrameFirstSubmitNs == 0) m_FrameFirstSubmitNs = ToNs(t0);
  ArmCounterSlots();
  m_Lane.SubmitAndWait(Cmd, std::exchange(m_PendingWait, VK_NULL_HANDLE),
                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
  m_LastProfile.CpuSubmitWaitMs += MsSince(t0, Clock::now());
}

void GpuDetector::AddImportedFrame(const uint8_t *pKey, vk::Buffer HostBuffer, bool Yuyv) {
  const bool U8 = m_Context.GetCaps().Has8bitStorage;
  ImportedFrame Frame;
  Frame.pKey = pKey;
  Frame.Decimate = vk::ComputePipeline(
      m_Context,
      ShaderPath(Yuyv ? (U8 ? "decimate_yuyv_u8" : "decimate_yuyv")
                      : m_Plan.BoxDecimate ? (U8 ? "decimate_box_u8" : "decimate_box")
                                      : (U8 ? "decimate_u8" : "decimate")),
      {HostBuffer.Get(), m_Plan.AliasDecimated ? m_GreyBuffer.Get() : m_DecimatedBuffer.Get()}, 8, m_Plan.Wg2d,
      {m_Config.Decimation});
  Frame.HostBuffer = std::move(HostBuffer);
  m_ImportedFrames.push_back(std::move(Frame));
}

void GpuDetector::ImportHostFrame(const uint8_t *pMemory, size_t Bytes) {
  AddImportedFrame(pMemory,
                   vk::Buffer::ImportHostPointer(m_Context, const_cast<uint8_t *>(pMemory), Bytes,
                                                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT),
                   false);
}

void GpuDetector::ImportDmaBufFrame(const uint8_t *pKey, int DmabufFd, size_t Bytes, bool Yuyv) {
  AddImportedFrame(pKey,
                   vk::Buffer::ImportDmaBuf(m_Context, DmabufFd, Bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT),
                   Yuyv);
}

namespace {

struct UfCompressPc {
  uint32_t dw, dh, HonourChangedFlag;
};
struct UfCountPc {
  uint32_t dw, dh, HonourChangedFlag, MinBlob;
};

}  // namespace

// What Detect() learns before choosing a flow: the host timestamps and the frame's input buffer.
struct GpuDetector::FrameStart {
  Clock::time_point Begin, Upload0, Upload1;
  uint64_t SubmitsAtStart = 0;
  const ImportedFrame *pImported = nullptr;
  VkDeviceSize GreyBytes = 0;
};

void GpuDetector::RecordInitScan(VkCommandBuffer Cmd) {
  struct { uint32_t dw, dh, MinBlob; } pc{m_DecimatedWidth, m_DecimatedHeight,
                                          m_Config.MinClusterPixels};
  if (m_Plan.Sparse) {
    Pl(Stage::kUfInitScan).DispatchIndirect(Cmd, m_CellArgsBuffer.Get(), 0, &pc);
    return;
  }
  Pl(Stage::kUfInitScan).Dispatch2D(Cmd, (m_DecimatedWidth + 3u) / 4u, m_DecimatedHeight, &pc);
}

void GpuDetector::RecordCountRuns(VkCommandBuffer Cmd) {
  // The segment is UfInitScan's: 4 pixels per thread of its workgroup.
  struct { uint32_t dw, dh, MinBlob, Segment; } pc{m_DecimatedWidth, m_DecimatedHeight,
                                                   m_Config.MinClusterPixels,
                                                   m_Plan.Sparse ? 64u : 4u * m_Plan.Wg1d.x};
  if (m_Plan.Sparse) {
    Pl(Stage::kUfCountRuns).DispatchIndirect(Cmd, m_CellArgsBuffer.Get(), 0, &pc);
    return;
  }
  Pl(Stage::kUfCountRuns).Dispatch2D(Cmd, (m_DecimatedWidth + 3u) / 4u, m_DecimatedHeight, &pc);
}

void GpuDetector::RecordMerge(VkCommandBuffer Cmd, vk::BarrierKind Barrier) {
  struct { uint32_t dw, dh, BandMask, BandPhase; } pc{m_DecimatedWidth, m_DecimatedHeight, 0u, 0u};
  const uint32_t Columns = m_Plan.MergeX4 ? m_DecimatedWidth / 4u : m_DecimatedWidth;
  if (m_Plan.Sparse) {
    Pl(Stage::kUfMerge).DispatchIndirect(Cmd, m_CellArgsBuffer.Get(), 0, &pc, Barrier);
    return;
  }
  if (m_Plan.MergeBand == 0u) {
    Pl(Stage::kUfMerge).Dispatch2D(Cmd, Columns, m_DecimatedHeight, &pc, Barrier);
    return;
  }
  pc.BandMask = m_Plan.MergeBand - 1u;
  Pl(Stage::kUfMerge).Dispatch2D(Cmd, Columns, m_DecimatedHeight, &pc);
  pc.BandPhase = 1u;
  Pl(Stage::kUfMerge).Dispatch2D(Cmd, Columns, m_DecimatedHeight / m_Plan.MergeBand, &pc, Barrier);
}

void GpuDetector::RecordUfChunk(VkCommandBuffer c, uint32_t Iterations, bool TrailingCompress) {
  using vk::BarrierKind;
  const uint32_t Pixels = m_DecimatedWidth * m_DecimatedHeight;

  // Records `Iterations` labelling passes, clearing the flag before the last merge.
  // Without `TrailingCompress` the last merge is a verification merge with nothing after it.
  for (uint32_t Iter = 0; Iter < Iterations; ++Iter) {
    const bool Last = Iter + 1 == Iterations;
    const bool Predicate = Last && m_Plan.PredicatedCompress && TrailingCompress;
    if (Last) {
      // Also orders an earlier predicate read of the flag before the fill.
      vk::ComputePipeline::Barrier(c, Predicate ? BarrierKind::kComputeTransferAndPredicate
                                                : BarrierKind::kComputeAndTransfer);
      m_UfChangedBuffer.FillZero(c);
      vk::ComputePipeline::Barrier(c, BarrierKind::kComputeAndTransfer);
    }
    if (Last && !TrailingCompress) {
      RecordMerge(c, BarrierKind::kNone);
      continue;
    }
    // The barrier makes the merge's flag write visible to the compression's guard or predicate read.
    RecordMerge(c, Predicate ? BarrierKind::kComputeAndPredicate : BarrierKind::kCompute);
    if (!TrailingCompress && Iter + 2 == Iterations) {
      // The last real compression, just before the verification merge: it also counts blob sizes.
      const UfCountPc CountPc{m_DecimatedWidth, m_DecimatedHeight, 1u, m_Config.MinClusterPixels};
      Pl(Stage::kUfCompressCount).Dispatch1D(c, Pixels, &CountPc);
    } else if (Predicate) {
      // Runs only when the flag is nonzero, so the guard is skipped.
      const UfCompressPc CompressPc{m_DecimatedWidth, m_DecimatedHeight, 0u};
      m_Context.CmdBeginConditionalRendering(c, m_UfChangedBuffer.Get(), 0);
      Pl(Stage::kUfCompress).Dispatch1D(c, Pixels, &CompressPc, BarrierKind::kNone);
      m_Context.CmdEndConditionalRendering(c);
      vk::ComputePipeline::Barrier(c, BarrierKind::kCompute);
    } else {
      const UfCompressPc CompressPc{m_DecimatedWidth, m_DecimatedHeight, 1u};
      Pl(Stage::kUfCompress).Dispatch1D(c, Pixels, &CompressPc);
    }
  }
}

void GpuDetector::RecordThreshold(VkCommandBuffer Cmd, const ImportedFrame *pImported) {
  if (m_Plan.CpuThreshold && pImported == nullptr) return;
  // decimate takes the decimated dimensions directly; decimation is a specialisation constant.
  struct { uint32_t dw, dh; } DimsPc{m_DecimatedWidth, m_DecimatedHeight};
  struct { uint32_t dw, dh, bw, bh; } MinmaxPc{m_DecimatedWidth, m_DecimatedHeight, m_BlockWidth,
                                               m_BlockHeight};
  if (pImported != nullptr) {
    pImported->Decimate.Dispatch2D(Cmd, m_DecimatedWidth, m_DecimatedHeight, &DimsPc);
    Pl(Stage::kBlockMinmax).Dispatch2D(Cmd, m_BlockWidth, m_BlockHeight, &MinmaxPc);
  } else if (m_Plan.MinmaxDecimate) {
    Pl(Stage::kBlockMinmaxDecimate).Dispatch2D(Cmd, m_BlockWidth, m_BlockHeight, &MinmaxPc);
  } else {
    if (!m_Plan.AliasDecimated && !m_Plan.CpuDecimate) {
      Pl(Stage::kDecimate).Dispatch2D(Cmd, m_DecimatedWidth, m_DecimatedHeight, &DimsPc);
    }
    Pl(Stage::kBlockMinmax).Dispatch2D(Cmd, m_BlockWidth, m_BlockHeight, &MinmaxPc);
  }

  if (m_Plan.ThresholdBlock) {
    struct { uint32_t dw, dh, MinDiff, bw, bh; } ThreshPc{
        m_DecimatedWidth, m_DecimatedHeight, m_Config.MinWhiteBlackDiff, m_BlockWidth,
        m_BlockHeight};
    if (m_Plan.AdaptiveFloor) {
      struct { uint32_t Blocks, MinDiff, ScaleTenths; } FloorPc{
          m_BlockWidth * m_BlockHeight, m_Config.MinWhiteBlackDiff, m_Plan.FloorScaleTenths};
      Pl(Stage::kNoiseFloor).DispatchRaw(Cmd, 1, 1, 1, &FloorPc);
    }
    Pl(Stage::kThresholdBlock).Dispatch2D(Cmd, m_BlockWidth, m_BlockHeight, &ThreshPc);
    if (m_Plan.Sparse) vk::ComputePipeline::IndirectDispatchBarrier(Cmd);
    return;
  }
  struct { uint32_t bw, bh; } BlockdimsPc{m_BlockWidth, m_BlockHeight};
  Pl(Stage::kBlockFilter).Dispatch2D(Cmd, m_BlockWidth, m_BlockHeight, &BlockdimsPc);
  struct { uint32_t dw, dh, MinDiff, bw; } ThreshPc{
      m_DecimatedWidth, m_DecimatedHeight, m_Config.MinWhiteBlackDiff, m_BlockWidth};
  Pl(Stage::kThreshold).Dispatch2D(Cmd, (m_DecimatedWidth + kThresholdRun - 1) / kThresholdRun,
                          m_DecimatedHeight, &ThreshPc);
}

void GpuDetector::RecordFrameHead(VkCommandBuffer Cmd, const ImportedFrame *pImported,
                                  uint32_t Chunk) {
  using vk::BarrierKind;
  const uint32_t Pixels = m_DecimatedWidth * m_DecimatedHeight;
  const VkDeviceSize GreyBytes = VkDeviceSize(m_Config.Width) * m_Config.Height;

  struct { uint32_t dw, dh; } DwdhPc{m_DecimatedWidth, m_DecimatedHeight};

  // One reset covers every span's timestamp pair for the frame (see vk::QueryPool).
  m_TimestampPool.Reset(Cmd);
  if (!m_Plan.GreyDirectWrite && !m_Plan.CpuDecimate && pImported == nullptr && m_pTransferLane == nullptr) {
    m_GreyBuffer.RecordCopyFrom(Cmd, m_UploadStaging, GreyBytes);
  }
  m_TimestampPool.WriteTimestamp(Cmd, SpanStart(kSpanClear));
  m_QbpCounterBuffer.FillZero(Cmd);
  m_SelectedCounterBuffer.FillZero(Cmd);
  RecordLeanOffsetsClear(Cmd);
  m_UfChangedBuffer.FillZero(Cmd);
  if (m_Plan.Sparse && !(m_Plan.CpuThreshold && pImported == nullptr)) {
    m_ActiveCellsBuffer.FillZero(Cmd);
    m_CellArgsBuffer.FillZero(Cmd);
  }
  // UfInitScan writes every run piece's entry for uf_count_runs, so the fill is needed only without
  // it.
  if (!m_Plan.CountRuns) m_BlobSizeBuffer.FillZero(Cmd);
  m_HashOwnerBuffer.FillZero(Cmd);
  m_BlobCursorBuffer.FillZero(Cmd);
  m_RawBlobCounterBuffer.FillZero(Cmd);
  m_HashDropCounterBuffer.FillZero(Cmd);
  m_OversizedSortCounterBuffer.FillZero(Cmd);
  m_LargeSortBuffer.FillZeroRange(Cmd, 0, 32);
  m_TimestampPool.WriteTimestamp(Cmd, SpanEnd(kSpanClear));
  vk::ComputePipeline::Barrier(Cmd, BarrierKind::kComputeAndTransfer);

  m_TimestampPool.WriteTimestamp(Cmd, SpanStart(kSpanThreshold));
  RecordThreshold(Cmd, pImported);
  m_TimestampPool.WriteTimestamp(Cmd, SpanEnd(kSpanThreshold));

  m_TimestampPool.WriteTimestamp(Cmd, SpanStart(kSpanLabelling));
  if (m_Plan.UfInitScan) {
    RecordInitScan(Cmd);
  } else {
    Pl(Stage::kUfInit).Dispatch2D(Cmd, (m_DecimatedWidth + kUfInitRun - 1) / kUfInitRun,
                          m_DecimatedHeight, &DwdhPc);
  }
  if (!m_Plan.UfVerify) {
    // One merge joins every component. With m_Plan.CountRuns the run pieces are counted and pointed at
    // their roots; otherwise a compression after the merge also counts blob sizes, skipping its
    // walk when the merge joined nothing only if parent[] was flat before the merge.
    if (!m_Plan.UfInitScan) {
      const UfCompressPc CompressInitPc{m_DecimatedWidth, m_DecimatedHeight, 0u};
      Pl(Stage::kUfCompress).Dispatch1D(Cmd, Pixels, &CompressInitPc);
    }
    RecordMerge(Cmd);
    if (m_Plan.CountRuns) {
      RecordCountRuns(Cmd);
    } else {
      const UfCountPc CountPc{m_DecimatedWidth, m_DecimatedHeight, m_Plan.UfInitScan ? 0u : 1u,
                              m_Config.MinClusterPixels};
      Pl(Stage::kUfCompressCount).Dispatch1D(Cmd, Pixels, &CountPc);
    }
    m_TimestampPool.WriteTimestamp(Cmd, SpanEnd(kSpanLabelling));
    return;
  }
  // Flattens the run chains uf_init.comp built before the first merge. HonourChangedFlag is 0
  // because the flag is still zero from the clear.
  if (Chunk == 1) {
    // The only merge is the verification merge, so this is the last real compression: it also
    // counts blob sizes (see RecordUfChunk).
    const UfCountPc CountPc{m_DecimatedWidth, m_DecimatedHeight, 0u, m_Config.MinClusterPixels};
    Pl(Stage::kUfCompressCount).Dispatch1D(Cmd, Pixels, &CountPc);
  } else {
    const UfCompressPc CompressInitPc{m_DecimatedWidth, m_DecimatedHeight, 0u};
    Pl(Stage::kUfCompress).Dispatch1D(Cmd, Pixels, &CompressInitPc);
  }

  RecordUfChunk(Cmd, Chunk, /*TrailingCompress=*/false);
  // The labelling span ends here; any extra convergence chunks are not attributed to it.
  m_TimestampPool.WriteTimestamp(Cmd, SpanEnd(kSpanLabelling));
  // Orders the compute writes before the transfer read below; the default Compute barrier does not
  // cover the transfer stage.
  vk::ComputePipeline::Barrier(Cmd, BarrierKind::kComputeAndTransfer);
  // Copies the convergence flag, read back after the frame's submission returns.
  RecordCounterCopy(Cmd, m_UfChangedBuffer, kSlotUfChanged);
}

// Groups the boundary points by (rep0, rep1), reduces the extents, selects the blobs, assigns the
// point offsets and scatters the points. The grids are fixed (lean), indirect from device counts, or
// sized by the host from QbpCount (the unfused flow).
void GpuDetector::RecordGroupSelectScatter(VkCommandBuffer Cmd, TailGrid Grid, uint32_t QbpCount) {
  using vk::BarrierKind;
  const bool Host = Grid == TailGrid::kHost;
  const bool LeanGrid = Grid == TailGrid::kLean;
  const uint32_t Count = Host ? QbpCount : m_QbpCapacity;
  const uint32_t CountFromBuffer = Host ? 0u : 1u;

  // Slot 1 of the indirect args: ceil(boundary points / wg1d), for hash_group, reduce_extents_hash
  // and scatter_index_points. The counts stay on the device.
  struct { uint32_t wg, Slot, Divide, Clamp, QuarterSlot; } QbpArgsPc{m_Plan.Wg1d.x, 1u, 1u,
                                                                       m_QbpCapacity, 2u};
  if (Grid == TailGrid::kIndirect) {
    Pl(Stage::kBuildQbpArgs).DispatchRaw(Cmd, 1, 1, 1, &QbpArgsPc, BarrierKind::kNone);
    vk::ComputePipeline::IndirectDispatchBarrier(Cmd);
  }

  // Groups the boundary points by (rep0, rep1) with a hash table; see hash_group.comp.
  // With CountFromBuffer, `Count` caps the device's counter at the buffer capacity.
  struct { uint32_t Count, TableMask, MaxProbes, CountFromBuffer, MaxRawBlobs; } HashPc{
      Count, m_HashTableSize - 1u, 128u, CountFromBuffer, m_Config.MaxRawBlobs};
  m_TimestampPool.WriteTimestamp(Cmd, SpanStart(kSpanHashGroup));
  if (LeanGrid) {
    Pl(Stage::kHashGroup).DispatchRaw(Cmd, m_LeanPointGroups, 1, 1, &HashPc);
  } else if (Host) {
    Pl(Stage::kHashGroup).Dispatch1D(Cmd, QbpCount, &HashPc);
  } else {
    Pl(Stage::kHashGroup).DispatchIndirect(Cmd, m_IndirectArgsBuffer.Get(), 12, &HashPc);
  }
  m_TimestampPool.WriteTimestamp(Cmd, SpanEnd(kSpanHashGroup));

  // Builds select_blobs' dispatch arguments on the device from m_RawBlobCounterBuffer; it
  // bounds-checks against MaxRawBlobs. reduce_extents_hash does not read them.
  struct { uint32_t wg, Slot, Divide, Clamp, QuarterSlot; } BuildIndirectPc{
      m_Plan.Wg1d.x, 0u, 1u, m_Config.MaxRawBlobs, 0xFFFFFFFFu};
  if (!LeanGrid) {
    Pl(Stage::kBuildBlobArgs).DispatchRaw(Cmd, 1, 1, 1, &BuildIndirectPc, BarrierKind::kNone);
  }

  m_TimestampPool.WriteTimestamp(Cmd, SpanStart(kSpanExtents));
  struct { uint32_t Count, MaxRawBlobs, CountFromBuffer; } ReducePc{Count, m_Config.MaxRawBlobs,
                                                                    CountFromBuffer};
  if (LeanGrid) {
    Pl(Stage::kReduceExtents).DispatchRaw(Cmd, m_LeanPointGroups, 1, 1, &ReducePc);
  } else {
    if (Host) {
      Pl(Stage::kReduceExtents).Dispatch1D(Cmd, m_Plan.ReduceX4 ? (QbpCount + 3u) / 4u : QbpCount, &ReducePc);
    } else {
      Pl(Stage::kReduceExtents).DispatchIndirect(Cmd, m_IndirectArgsBuffer.Get(), m_Plan.ReduceX4 ? 24 : 12,
                                               &ReducePc);
    }
    vk::ComputePipeline::IndirectDispatchBarrier(Cmd);
  }
  m_TimestampPool.WriteTimestamp(Cmd, SpanEnd(kSpanExtents));

  struct {
    uint32_t MaxRawBlobs, MaxBlobs, TagWidth, MinCluster, MaxCluster, Reversed, Normal,
        GxGyBiased;
    float AspectMax, FillMin, FillMax;
  } SelectPc{m_Config.MaxRawBlobs,      m_Config.MaxBlobs,
             m_Config.TagWidth,          m_Config.MinClusterPixels,
             m_Config.MaxClusterPixels, m_Config.ReversedBorder ? 1u : 0u,
             m_Config.NormalBorder ? 1u : 0u, m_Plan.ExtentsAtomic64 ? 1u : 0u,
             m_Config.AspectMax,         m_Config.FillMin,
             m_Config.FillMax};
  m_TimestampPool.WriteTimestamp(Cmd, SpanStart(kSpanSelect));
  if (LeanGrid) {
    Pl(Stage::kSelectBlobs).DispatchRaw(Cmd, m_LeanSelectGroups, 1, 1, &SelectPc);
  } else {
    Pl(Stage::kSelectBlobs).DispatchIndirect(Cmd, m_BlobArgsBuffer.Get(), 0, &SelectPc);
  }
  m_TimestampPool.WriteTimestamp(Cmd, SpanEnd(kSpanSelect));

  struct { uint32_t Capacity, SortArgsSlot; } ScanPc{m_Config.MaxBlobs, 1u};
  m_TimestampPool.WriteTimestamp(Cmd, SpanStart(kSpanBlobScan));
  if ((m_Plan.LeanTail & 2u) == 0) Pl(Stage::kScanBlobCounts).DispatchRaw(Cmd, 1, 1, 1, &ScanPc);
  m_TimestampPool.WriteTimestamp(Cmd, SpanEnd(kSpanBlobScan));

  struct { uint32_t Count, Capacity, MaxRawBlobs, CountFromBuffer; } ScatterPc{
      Count, m_IpointCapacity, m_Config.MaxRawBlobs, CountFromBuffer};
  m_TimestampPool.WriteTimestamp(Cmd, SpanStart(kSpanScatter));
  if (LeanGrid) {
    Pl(Stage::kScatterIndexPoints).DispatchRaw(Cmd, m_LeanPointGroups, 1, 1, &ScatterPc,
                                         BarrierKind::kComputeAndTransfer);
  } else if (Host) {
    Pl(Stage::kScatterIndexPoints).Dispatch1D(Cmd, QbpCount, &ScatterPc, BarrierKind::kComputeAndTransfer);
  } else {
    Pl(Stage::kScatterIndexPoints).DispatchIndirect(Cmd, m_IndirectArgsBuffer.Get(), 12, &ScatterPc,
                                              BarrierKind::kComputeAndTransfer);
  }
  m_TimestampPool.WriteTimestamp(Cmd, SpanEnd(kSpanScatter));
}

void GpuDetector::RecordFusedTail(VkCommandBuffer Cmd, bool Speculative) {
  using vk::BarrierKind;
  const uint32_t Pixels = m_DecimatedWidth * m_DecimatedHeight;

  // uf_final counts to the size floor, which must equal blob_diff's.
  struct { uint32_t dw, dh, MinBlob; } UfFinalPc{m_DecimatedWidth, m_DecimatedHeight,
                                                 m_Config.MinClusterPixels};
  // The speculative first attempt counted blob sizes inside its last real compression; the tail
  // rerun counts here.
  m_TimestampPool.WriteTimestamp(Cmd, SpanStart(kSpanUfFinal));
  if (!Speculative) Pl(Stage::kUfFinal).Dispatch1D(Cmd, Pixels, &UfFinalPc);
  m_TimestampPool.WriteTimestamp(Cmd, SpanEnd(kSpanUfFinal));

  // blob_diff tests each pixel's blob size itself (against the same floor as uf_final) and appends
  // valid boundary points directly to the compacted buffer.
  struct { uint32_t w, h, Capacity, HonourChangedFlag, MinBlob; } BlobdiffPc{
      m_DecimatedWidth, m_DecimatedHeight, m_QbpCapacity, Speculative && m_Plan.UfVerify ? 1u : 0u,
      m_Config.MinClusterPixels};
  m_TimestampPool.WriteTimestamp(Cmd, SpanStart(kSpanBoundary));
  if (m_Plan.Sparse) {
    Pl(Stage::kBlobDiff).DispatchIndirect(Cmd, m_CellArgsBuffer.Get(), 0, &BlobdiffPc,
                                   BarrierKind::kComputeAndTransfer);
  } else {
    Pl(Stage::kBlobDiff).Dispatch2D(Cmd, m_InteriorWidth, m_InteriorHeight, &BlobdiffPc,
                             BarrierKind::kComputeAndTransfer);
  }
  m_TimestampPool.WriteTimestamp(Cmd, SpanEnd(kSpanBoundary));

  RecordCounterCopy(Cmd, m_QbpCounterBuffer, kSlotQbpCount);

  RecordGroupSelectScatter(Cmd, (m_Plan.LeanTail & 1u) != 0 ? TailGrid::kLean : TailGrid::kIndirect, 0);

  // The number of distinct (rep0, rep1) pairs this frame; profiling only.
  RecordCounterCopy(Cmd, m_RawBlobCounterBuffer, kSlotRawBlobs);
  RecordCounterCopy(Cmd, m_HashDropCounterBuffer, kSlotHashDrops);

  // The sum of every selected blob's point count: m_BlobPointOffsetsBuffer[MaxBlobs - 1], the
  // inclusive scan total, or select_blobs' running total.
  if ((m_Plan.LeanTail & 2u) != 0) {
    RecordCounterCopy(Cmd, m_PointsTotalBuffer, kSlotPointCount);
  } else {
    m_BlobPointOffsetsBuffer.RecordCopyTo(
        Cmd, m_CounterStaging, 4, VkDeviceSize(std::max(m_Config.MaxBlobs, 1u) - 1u) * 4,
        VkDeviceSize(kSlotPointCount) * 4);
  }
  RecordCounterCopy(Cmd, m_SelectedCounterBuffer, kSlotSelectedCount);

  // The sort's arguments (one workgroup per selected blob) were written by scan_blob_counts or, with
  // lean offsets, by select_blobs.
  vk::ComputePipeline::IndirectDispatchBarrier(Cmd);

  m_TimestampPool.WriteTimestamp(Cmd, SpanStart(kSpanSort));
  RecordSort(Cmd, 0u, true);
  m_TimestampPool.WriteTimestamp(Cmd, SpanEnd(kSpanSort));

  // Both readbacks are read in place on the fused path, so there is nothing to copy; the span
  // still marks the point where the results are final.
  m_TimestampPool.WriteTimestamp(Cmd, SpanStart(kSpanReadbackCopy));
  m_TimestampPool.WriteTimestamp(Cmd, SpanEnd(kSpanReadbackCopy));
  // Counted by sort_points_local, so this is the first submit that can carry it back.
  RecordCounterCopy(Cmd, m_OversizedSortCounterBuffer, kSlotOversizedSortBlobs);
  vk::ComputePipeline::HostReadBarrier(Cmd);
  if (m_pCompletionFlag) m_pCompletionFlag->RecordSet(Cmd);
}

namespace {

struct SortPc {
  uint32_t NumSelectedBlobs, CountFromBuffer, MaxBlobs;
  int32_t dw, dh;
};

}  // namespace

// Sorts each blob's points by angle (sort_points_local_body.glsl). Without the counting sort, large blobs
// (sort_runs.glsl) are sorted in runs by several workgroups, then each point is placed by one thread.
void GpuDetector::RecordSort(VkCommandBuffer Cmd, uint32_t NumSelectedBlobs,
                             bool CountFromBuffer) {
  using vk::BarrierKind;
  const SortPc pc{NumSelectedBlobs, CountFromBuffer ? 1u : 0u, m_Config.MaxBlobs,
                  static_cast<int32_t>(m_DecimatedWidth), static_cast<int32_t>(m_DecimatedHeight)};
  // With the lean offsets select_blobs has listed the blobs of more than one run, so their runs sort
  // alongside the other blobs; otherwise the first pass lists them.
  const bool Listed = (m_Plan.LeanTail & 2u) != 0;
  const BarrierKind LocalBarrier = m_Plan.SortCounting ? BarrierKind::kComputeAndTransfer
                                    : Listed            ? BarrierKind::kNone
                                                        : BarrierKind::kCompute;
  if (CountFromBuffer) {
    Pl(Stage::kSortLocal).DispatchIndirect(Cmd, m_BlobArgsBuffer.Get(), 12, &pc, LocalBarrier);
  } else {
    Pl(Stage::kSortLocal).DispatchRaw(Cmd, NumSelectedBlobs, 1, 1, &pc, LocalBarrier);
  }
  if (m_Plan.SortCounting) return;
  if (!Listed) vk::ComputePipeline::IndirectDispatchBarrier(Cmd);
  // Blobs of more than one run: their runs, then one pass placing every point.
  Pl(Stage::kSortLargeRuns).DispatchIndirect(Cmd, m_LargeSortBuffer.Get(), 0, &pc, BarrierKind::kCompute);
  Pl(Stage::kSortLargeMerge).DispatchIndirect(Cmd, m_LargeSortBuffer.Get(), 12, &pc,
                                        BarrierKind::kComputeAndTransfer);
}

// Flattens parent[] unconditionally; the retry path needs a flat forest after a discarded attempt.
void GpuDetector::RecordFlatten(VkCommandBuffer Cmd) {
  const UfCompressPc CompressPc{m_DecimatedWidth, m_DecimatedHeight, 0u};
  Pl(Stage::kUfCompress).Dispatch1D(Cmd, m_DecimatedWidth * m_DecimatedHeight, &CompressPc);
}

void GpuDetector::RecordUfContinuation(VkCommandBuffer Cmd, uint32_t Iterations) {
  RecordFlatten(Cmd);
  RecordUfChunk(Cmd, Iterations);
  // The default compute barrier does not cover the transfer read of this copy.
  vk::ComputePipeline::Barrier(Cmd, vk::BarrierKind::kComputeAndTransfer);
  RecordCounterCopy(Cmd, m_UfChangedBuffer, kSlotUfChanged);
  vk::ComputePipeline::HostReadBarrier(Cmd);
}

void GpuDetector::RecordTailRerun(VkCommandBuffer Cmd) {
  // Re-zeroes the buffers the discarded tail dirtied and reruns the tail; the head has no per-span
  // timestamps on this frame.
  m_TimestampPool.Reset(Cmd);
  // Also needed when no continuation ran (MaxUfIterations reached by the first attempt).
  RecordFlatten(Cmd);
  m_QbpCounterBuffer.FillZero(Cmd);
  m_SelectedCounterBuffer.FillZero(Cmd);
  RecordLeanOffsetsClear(Cmd);
  m_BlobSizeBuffer.FillZero(Cmd);
  m_HashOwnerBuffer.FillZero(Cmd);
  m_BlobCursorBuffer.FillZero(Cmd);
  m_RawBlobCounterBuffer.FillZero(Cmd);
  m_HashDropCounterBuffer.FillZero(Cmd);
  m_OversizedSortCounterBuffer.FillZero(Cmd);
  m_LargeSortBuffer.FillZeroRange(Cmd, 0, 32);
  vk::ComputePipeline::Barrier(Cmd, vk::BarrierKind::kComputeAndTransfer);
  RecordFusedTail(Cmd, /*speculative=*/false);
}

// Zeroes the running point total and the sort's group count and sets its y and z to 1, for
// select_blobs' offsets (lean tail bit 2).
void GpuDetector::RecordLeanOffsetsClear(VkCommandBuffer Cmd) {
  if ((m_Plan.LeanTail & 2u) == 0) return;
  m_PointsTotalBuffer.FillZero(Cmd);
  m_BlobArgsBuffer.FillZeroRange(Cmd, 12, 4);
  vkCmdFillBuffer(Cmd, m_BlobArgsBuffer.Get(), 16, 8, 1);
}

VkCommandBuffer GpuDetector::FindRecorded(RecordingKind Kind, const uint8_t *pKey,
                                          uint32_t n) const {
  for (const RecordedFrame &r : m_RecordedFrames) {
    if (r.Kind == Kind && r.pKey == pKey && r.n == n) return r.Cmd;
  }
  return VK_NULL_HANDLE;
}

VkCommandBuffer GpuDetector::RecordPersistent(
    const std::function<void(VkCommandBuffer)> &RecordCommands) {
  VkCommandBuffer Cmd = m_Lane.BeginPersistentCommands();
  try {
    RecordCommands(Cmd);
    m_Lane.EndCommands(Cmd);
  } catch (...) {
    m_Lane.FreePersistentCommands(Cmd);
    throw;
  }
  return Cmd;
}

GpuDetector::Submission GpuDetector::FirstAttempt(const ImportedFrame *pImported, uint32_t Chunk) {
  const uint8_t *pKey = pImported != nullptr ? pImported->pKey : nullptr;
  if (m_Plan.Prerecord) {
    if (VkCommandBuffer Cached = FindRecorded(RecordingKind::kFirstAttempt, pKey, Chunk)) {
      return {Cached, true, m_pCompletionFlag != nullptr};
    }
    m_RecordedThisFrame = true;
    VkCommandBuffer Cmd = RecordPersistent([&](VkCommandBuffer c) {
      RecordFrameHead(c, pImported, Chunk);
      RecordFusedTail(c, /*speculative=*/true);
    });
    m_RecordedFrames.push_back({RecordingKind::kFirstAttempt, pKey, Chunk, Cmd});
    return {Cmd, true, m_pCompletionFlag != nullptr};
  }
  m_RecordedThisFrame = true;
  VkCommandBuffer Cmd = BeginTimedCommands();
  RecordFrameHead(Cmd, pImported, Chunk);
  RecordFusedTail(Cmd, /*speculative=*/true);
  return {Cmd, false};
}

GpuDetector::Submission GpuDetector::Continuation(uint32_t Iterations) {
  if (m_Plan.Prerecord) {
    if (VkCommandBuffer Cached = FindRecorded(RecordingKind::kContinuation, nullptr, Iterations)) {
      return {Cached, true};
    }
    m_RecordedThisFrame = true;
    VkCommandBuffer Cmd =
        RecordPersistent([&](VkCommandBuffer c) { RecordUfContinuation(c, Iterations); });
    m_RecordedFrames.push_back({RecordingKind::kContinuation, nullptr, Iterations, Cmd});
    return {Cmd, true};
  }
  m_RecordedThisFrame = true;
  VkCommandBuffer Cmd = BeginTimedCommands();
  RecordUfContinuation(Cmd, Iterations);
  return {Cmd, false};
}

GpuDetector::Submission GpuDetector::TailRerun() {
  if (m_Plan.Prerecord) {
    if (VkCommandBuffer Cached = FindRecorded(RecordingKind::kTailRerun, nullptr, 0)) {
      return {Cached, true, m_pCompletionFlag != nullptr};
    }
    m_RecordedThisFrame = true;
    VkCommandBuffer Cmd = RecordPersistent([&](VkCommandBuffer c) { RecordTailRerun(c); });
    m_RecordedFrames.push_back({RecordingKind::kTailRerun, nullptr, 0, Cmd});
    return {Cmd, true, m_pCompletionFlag != nullptr};
  }
  m_RecordedThisFrame = true;
  VkCommandBuffer Cmd = BeginTimedCommands();
  RecordTailRerun(Cmd);
  return {Cmd, false};
}

void GpuDetector::SubmitTimed(const Submission &s) {
  VKA_PROF_SCOPE("gpu.submit_wait");
  const auto t0 = Clock::now();
  if (prof::Enabled() && m_FrameFirstSubmitNs == 0) m_FrameFirstSubmitNs = ToNs(t0);
  const VkSemaphore Wait = std::exchange(m_PendingWait, VK_NULL_HANDLE);
  ArmCounterSlots();
  if (s.Persistent) {
    const std::function<void()> Upload = [&] { m_pRefiner->Upload(std::exchange(m_pRefinerFrame, nullptr)); };
    m_Lane.SubmitPersistentAndWait(s.Cmd, Wait, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                   s.Flagged ? m_pCompletionFlag.get() : nullptr, m_pRefinerFrame != nullptr ? &Upload : nullptr);
  } else {
    m_Lane.SubmitAndWait(s.Cmd, Wait, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
  }
  m_LastProfile.CpuSubmitWaitMs += MsSince(t0, Clock::now());
}

void GpuDetector::Detect(const uint8_t *pGreyFrame) {
  if (m_pKeepalive) m_pKeepalive->Touch(m_AutoPrewarm.load(std::memory_order_relaxed));
  m_pRefinerFrame = m_pRefiner != nullptr ? pGreyFrame : nullptr;
  try {
    DetectFrame(pGreyFrame);
  } catch (...) {
    DropPendingWait();
    throw;
  }
}

void GpuDetector::Prewarm() {
  if (m_pKeepalive) m_pKeepalive->Prewarm();
}

void GpuDetector::NoteFrame() {
  if (m_pKeepalive) m_pKeepalive->NoteFrame();
}

void GpuDetector::ExpectGpuFrame() {
  if (m_pKeepalive) m_pKeepalive->ExpectGpuFrame();
}

void GpuDetector::DropPendingWait() noexcept {
  const VkSemaphore Wait = std::exchange(m_PendingWait, VK_NULL_HANDLE);
  if (Wait == VK_NULL_HANDLE) return;
  try {
    m_Lane.SubmitAndWait(m_Lane.BeginCommands(), Wait, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
  } catch (...) {
    // The device is failing; the next frame reports it.
  }
}

void GpuDetector::UploadThresholded(const uint8_t *pGreyFrame) {
  const uint64_t Bytes = uint64_t(m_Config.Width) * m_Config.Height;
  const bool Shared = m_pDecimationPool && m_pDecimationPool->GetThreads() > 1 && Bytes >= kParallelDecimationBytes;
  m_pCpuThreshold->Run(pGreyFrame,
                       {static_cast<uint8_t *>(m_DecimatedBuffer.GetMapped()), static_cast<uint8_t *>(m_ThresholdedBuffer.GetMapped()),
                        static_cast<uint32_t *>(m_CellListBuffer.GetMapped()), static_cast<uint32_t *>(m_CellArgsBuffer.GetMapped())},
                       Shared ? m_pDecimationPool.get() : nullptr, Shared ? 2 * m_pDecimationPool->GetThreads() : 1);
}

void GpuDetector::UploadDecimated(const uint8_t *pGreyFrame) {
  const uint32_t d = m_Config.Decimation, Rows = m_Config.Height / d;
  const size_t RowBytes = static_cast<size_t>(m_Config.Width / d) * (m_Plan.U8 ? 1 : 4);
  auto Band = [&](uint32_t First, uint32_t Last) {
    CpuDecimate(pGreyFrame + size_t(First) * d * m_Config.Width, m_Config.Width, (Last - First) * d, d, m_Plan.BoxDecimate,
                !m_Plan.U8, static_cast<uint8_t *>(m_DecimatedBuffer.GetMapped()) + First * RowBytes);
  };
  const uint64_t Bytes = uint64_t(m_Config.Width) * m_Config.Height;
  if (!m_pDecimationPool || m_pDecimationPool->GetThreads() == 1 || Bytes < kParallelDecimationBytes) {
    Band(0, Rows);
    return;
  }
  const uint64_t Bands = 2 * m_pDecimationPool->GetThreads();
  m_pDecimationPool->ParallelFor(Bands, [&](size_t k, unsigned) {
    Band(static_cast<uint32_t>(Rows * k / Bands), static_cast<uint32_t>(Rows * (k + 1) / Bands));
  });
}

void GpuDetector::DetectFrame(const uint8_t *pGreyFrame) {
  if (!m_Plan.FusedSubmits) {
    DetectUnfused(pGreyFrame);
    return;
  }

  FrameStart Frame;
  Frame.Begin = Clock::now();
  m_FrameFirstSubmitNs = 0;
  m_LastProfile = DetectProfile{};
  Frame.SubmitsAtStart = m_Lane.SubmitCount;
  Frame.GreyBytes = VkDeviceSize(m_Config.Width) * m_Config.Height;

  // ------------------------------------------------------------------
  // Upload: one memcpy of the raw 8-bit frame.
  // ------------------------------------------------------------------
  Frame.Upload0 = Clock::now();
  for (const ImportedFrame &f : m_ImportedFrames) {
    if (f.pKey == pGreyFrame) Frame.pImported = &f;
  }
  if (Frame.pImported != nullptr) {
    // Imported: the GPU reads the caller's buffer directly.
  } else if (m_Plan.CpuThreshold) {
    UploadThresholded(pGreyFrame);
  } else if (m_Plan.CpuDecimate) {
    UploadDecimated(pGreyFrame);
  } else if (m_Plan.GreyDirectWrite) {
    m_GreyBuffer.Write(pGreyFrame, Frame.GreyBytes);
  } else {
    m_UploadStaging.Write(pGreyFrame, Frame.GreyBytes);
  }
  Frame.Upload1 = Clock::now();
  if (m_pTransferLane != nullptr && !m_Plan.GreyDirectWrite && Frame.pImported == nullptr) {
    // The staged frame is copied on the transfer queue; the first compute submission waits for it.
    VkCommandBuffer Tcmd = m_pTransferLane->BeginCommands();
    // The previous frame's copy into m_GreyBuffer was the last write on this queue.
    vk::ComputePipeline::TransferWriteBarrier(Tcmd);
    m_GreyBuffer.RecordCopyFrom(Tcmd, m_UploadStaging, Frame.GreyBytes);
    m_pTransferLane->SubmitSignal(Tcmd, m_UploadSemaphore);
    m_PendingWait = m_UploadSemaphore;
  }

  // Seeds the first labelling chunk with last frame's converged iteration count.
  uint32_t Chunk = std::max(kUfIterationsPerChunk, m_LastUfIterations);
  Chunk = std::min(Chunk, m_Config.MaxUfIterations);
  DetectFused(Frame, m_Plan.UfVerify ? Chunk : 1u);
}

void GpuDetector::DetectFused(const FrameStart &Frame, uint32_t Chunk) {
  // The tail is a single submission; only the labelling readback can split the frame.
  m_LastProfile.GapCrossesSubmit[kSpanBoundary] = false;  // boundary -> hash_group
  m_LastProfile.GapCrossesSubmit[kSpanScatter] = false;   // scatter -> sort
  m_RecordedThisFrame = false;

  // Time spent obtaining command buffers: recording on a miss, a lookup on a hit.
  double RecordMs = 0.0;
  auto Timed = [&](auto &&Obtain) {
    VKA_PROF_SCOPE("gpu.record");
    const auto t0 = Clock::now();
    const Submission s = Obtain();
    RecordMs += MsSince(t0, Clock::now());
    return s;
  };

  // First attempt: assumes `Chunk` labelling iterations converged and runs the whole frame as one
  // submission. Only if the convergence flag says otherwise is there more to do.
  uint32_t UfIterations = Chunk;
  SubmitTimed(Timed([&] { return FirstAttempt(Frame.pImported, Chunk); }));
  bool Converged = !m_Plan.UfVerify || ReadCounterSlot(kSlotUfChanged) == 0;

  if (!Converged) {
    // The chunk undershot: discards the tail's results and resumes convergence from the current
    // parent[], which uf_merge and uf_compress can continue from.
    while (!Converged && UfIterations < m_Config.MaxUfIterations) {
      const uint32_t Next =
          std::min(kUfIterationsPerChunk, m_Config.MaxUfIterations - UfIterations);
      SubmitTimed(Timed([&] { return Continuation(Next); }));
      UfIterations += Next;
      Converged = ReadCounterSlot(kSlotUfChanged) == 0;
    }
    // parent[] is converged (or MaxUfIterations was hit): rerun the tail on it.
    SubmitTimed(Timed([&] { return TailRerun(); }));
  }
  const auto Submitted = Clock::now();

  m_LastProfile.RecordMs = RecordMs;
  m_LastProfile.Replayed = !m_RecordedThisFrame;
  FinishFused(Frame, Submitted);

  m_LastUfIterations = UfIterations;
  m_LastProfile.UfIterations = UfIterations;
  m_LastProfile.UfConverged = Converged;
}

// Reads the GPU timestamps of the frame into m_LastProfile and the trace.
void GpuDetector::CollectGpuTimings() {
  if (m_TimestampsEnabled) {
    const std::vector<vk::QueryPool::Result> Results = m_TimestampPool.ReadResults();
    const double NsPerTick = m_Context.GetCaps().TimestampPeriodNs;
    for (uint32_t s = 0; s < kNumGpuStageSpans; ++s) {
      const vk::QueryPool::Result &Start = Results[SpanStart(static_cast<GpuStageSpan>(s))];
      const vk::QueryPool::Result &End = Results[SpanEnd(static_cast<GpuStageSpan>(s))];
      // Both ends of a span are written together, so both are available or neither.
      if (Start.Available && End.Available && End.Ticks >= Start.Ticks) {
        m_LastProfile.GpuStageMs[s] = double(End.Ticks - Start.Ticks) * NsPerTick / 1.0e6;
      }
    }
    // Gap g is between span g's end and span g+1's start; see DetectProfile::GpuGapMs.
    for (uint32_t g = 0; g + 1 < kNumGpuStageSpans; ++g) {
      const vk::QueryPool::Result &End = Results[SpanEnd(static_cast<GpuStageSpan>(g))];
      const vk::QueryPool::Result &NextStart =
          Results[SpanStart(static_cast<GpuStageSpan>(g + 1))];
      if (End.Available && NextStart.Available && NextStart.Ticks >= End.Ticks) {
        m_LastProfile.GpuGapMs[g] =
            double(NextStart.Ticks - End.Ticks) * NsPerTick / 1.0e6;
      }
    }
    m_LastProfile.HasGpuStageBreakdown = true;

    // Pins the first available GPU span start to the first submission's host time; later spans keep
    // their GPU-clock spacing.
    if (prof::Enabled() && m_FrameFirstSubmitNs != 0) {
      uint64_t BaseTicks = 0;
      bool HaveBase = false;
      for (uint32_t s = 0; s < kNumGpuStageSpans && !HaveBase; ++s) {
        const vk::QueryPool::Result &Start = Results[SpanStart(static_cast<GpuStageSpan>(s))];
        if (Start.Available) {
          BaseTicks = Start.Ticks;
          HaveBase = true;
        }
      }
      auto ToHostNs = [&](uint64_t Ticks) {
        return m_FrameFirstSubmitNs + static_cast<prof::Ns>(double(Ticks - BaseTicks) * NsPerTick);
      };
      for (uint32_t s = 0; s < kNumGpuStageSpans && HaveBase; ++s) {
        const vk::QueryPool::Result &Start = Results[SpanStart(static_cast<GpuStageSpan>(s))];
        const vk::QueryPool::Result &End = Results[SpanEnd(static_cast<GpuStageSpan>(s))];
        if (Start.Available && End.Available && End.Ticks >= Start.Ticks &&
            Start.Ticks >= BaseTicks) {
          prof::Complete(m_GpuTrack, kGpuStageNames[s], ToHostNs(Start.Ticks),
                         ToHostNs(End.Ticks));
        }
      }
    }
  }
}

void GpuDetector::FinishFused(const FrameStart &Frame, Clock::time_point Submitted) {
  const uint32_t OversizedSortBlobs = ReadCounterSlot(kSlotOversizedSortBlobs);

  // The counts were consumed on the device; read them now for the profile and the host views.
  const uint32_t QbpCount = std::min(ReadCounterSlot(kSlotQbpCount), m_QbpCapacity);
  const uint32_t RawBlobs = (QbpCount > 0) ? ReadCounterSlot(kSlotRawBlobs) : 0;
  const uint32_t HashDrops = (QbpCount > 0) ? ReadCounterSlot(kSlotHashDrops) : 0;
  const uint32_t Qualifying = ReadCounterSlot(kSlotSelectedCount);
  const uint32_t SelectedBlobs = std::min(Qualifying, m_Config.MaxBlobs);
  const uint32_t BlobDrops = Qualifying - SelectedBlobs;
  const uint32_t NumPoints =
      (QbpCount > 0) ? std::min(ReadCounterSlot(kSlotPointCount), m_IpointCapacity) : 0;
  const VkDeviceSize ExtentsBytes = VkDeviceSize(SelectedBlobs) * sizeof(MinMaxExtentsGpu);
  const VkDeviceSize LinefitBytes = VkDeviceSize(NumPoints) * sizeof(RawLineFitPoint);

  // ------------------------------------------------------------------
  // Host views of the persistently mapped readback buffers (the fused path requires both to be
  // host-visible and cached).
  // ------------------------------------------------------------------
  LastSelectedExtents.resize(SelectedBlobs);
  if (ExtentsBytes > 0) {
    if (!m_SelectedExtentsBuffer.IsCoherent()) m_SelectedExtentsBuffer.InvalidateRange(0, ExtentsBytes);
    std::memcpy(LastSelectedExtents.data(), m_SelectedExtentsBuffer.GetMapped(),
                static_cast<size_t>(ExtentsBytes));
  }
  // Zero-copy view of the mapping, valid until the next Detect(); invalidates first when the
  // memory is not coherent.
  if (!m_LineFitPointsBuffer.IsCoherent()) m_LineFitPointsBuffer.InvalidateRange(0, LinefitBytes);
  LastLineFitPoints = std::span<const RawLineFitPoint>(
      static_cast<const RawLineFitPoint *>(m_LineFitPointsBuffer.GetMapped()), NumPoints);
  const auto End = Clock::now();

  // Host phases: recording time is reported as ThresholdLabelMs and the submission as
  // LinefitMs, so GpuMs (their sum) is the host cost of the GPU phase.
  if (prof::Enabled()) {
    prof::CompleteHere("gpu.detect", ToNs(Frame.Begin), ToNs(End),
                       static_cast<int64_t>(m_Lane.SubmitCount - Frame.SubmitsAtStart));
    prof::CompleteHere("gpu.host.upload", ToNs(Frame.Upload0), ToNs(Frame.Upload1));
    prof::CompleteHere("gpu.host.readback", ToNs(Submitted), ToNs(End));
  }
  m_LastProfile.UploadMs = MsSince(Frame.Upload0, Frame.Upload1);
  m_LastProfile.ThresholdLabelMs = m_LastProfile.RecordMs;
  m_LastProfile.BoundaryMs = 0.0;
  m_LastProfile.SortGroupMs = 0.0;
  m_LastProfile.LinefitMs = MsSince(Frame.Upload1, Submitted) - m_LastProfile.RecordMs;
  m_LastProfile.ReadbackMs = MsSince(Submitted, End);
  m_LastProfile.GpuMs = m_LastProfile.ThresholdLabelMs + m_LastProfile.BoundaryMs +
                         m_LastProfile.SortGroupMs + m_LastProfile.LinefitMs;
  m_LastProfile.TotalMs = MsSince(Frame.Begin, End);
  m_LastProfile.UploadBytes = Frame.GreyBytes;
  m_LastProfile.ReadbackBytes = 16;  // the counter slots; both payloads are read in place
  m_LastProfile.SelectedBlobs = SelectedBlobs;
  m_LastProfile.Points = NumPoints;
  m_LastProfile.BoundaryPoints = QbpCount;
  m_LastProfile.RawBlobs = RawBlobs;
  m_LastProfile.HashProbeDrops = HashDrops;
  m_LastProfile.SelectedBlobDrops = BlobDrops;
  m_LastProfile.OversizedSortBlobs = OversizedSortBlobs;
  // UfIterations and UfConverged are set by DetectFused, once any retry is resolved.
  m_LastProfile.Submits = static_cast<uint32_t>(m_Lane.SubmitCount - Frame.SubmitsAtStart);

  CollectGpuTimings();
}

// The flow for devices without host-visible, cached readbacks: dispatches are sized from counts
// read between submissions, so it records every frame.
void GpuDetector::DetectUnfused(const uint8_t *pGreyFrame) {
  using vk::BarrierKind;
  const auto Begin = Clock::now();
  m_FrameFirstSubmitNs = 0;
  m_LastProfile = DetectProfile{};
  const uint64_t SubmitsAtStart = m_Lane.SubmitCount;

  const uint32_t Pixels = m_DecimatedWidth * m_DecimatedHeight;
  const VkDeviceSize GreyBytes = VkDeviceSize(m_Config.Width) * m_Config.Height;

  // ------------------------------------------------------------------
  // Upload: one memcpy of the raw 8-bit frame.
  // ------------------------------------------------------------------
  const auto Upload0 = Clock::now();
  const ImportedFrame *pImported = nullptr;
  for (const ImportedFrame &f : m_ImportedFrames) {
    if (f.pKey == pGreyFrame) pImported = &f;
  }
  if (pImported != nullptr) {
  } else if (m_Plan.CpuThreshold) {
    UploadThresholded(pGreyFrame);
  } else if (m_Plan.CpuDecimate) {
    UploadDecimated(pGreyFrame);
  } else if (m_Plan.GreyDirectWrite) {
    m_GreyBuffer.Write(pGreyFrame, GreyBytes);
  } else {
    m_UploadStaging.Write(pGreyFrame, GreyBytes);
  }
  const auto Upload1 = Clock::now();
  if (m_pTransferLane != nullptr && !m_Plan.GreyDirectWrite && pImported == nullptr) {
    // The staged frame is copied on the transfer queue; the first compute submission waits for it.
    VkCommandBuffer Tcmd = m_pTransferLane->BeginCommands();
    // The previous frame's copy into m_GreyBuffer was the last write on this queue.
    vk::ComputePipeline::TransferWriteBarrier(Tcmd);
    m_GreyBuffer.RecordCopyFrom(Tcmd, m_UploadStaging, GreyBytes);
    m_pTransferLane->SubmitSignal(Tcmd, m_UploadSemaphore);
    m_PendingWait = m_UploadSemaphore;
  }

  struct { uint32_t dw, dh; } DwdhPc{m_DecimatedWidth, m_DecimatedHeight};

  // ------------------------------------------------------------------
  // Submit 1: decimate, adaptive threshold, and the first chunk of
  // connected-component labelling.
  // ------------------------------------------------------------------
  VkCommandBuffer Cmd = BeginTimedCommands();
  // One reset covers every span's timestamp pair for the frame (see vk::QueryPool).
  m_TimestampPool.Reset(Cmd);
  if (!m_Plan.GreyDirectWrite && !m_Plan.CpuDecimate && pImported == nullptr && m_pTransferLane == nullptr) {
    m_GreyBuffer.RecordCopyFrom(Cmd, m_UploadStaging, GreyBytes);
  }
  m_TimestampPool.WriteTimestamp(Cmd, SpanStart(kSpanClear));
  m_QbpCounterBuffer.FillZero(Cmd);
  m_SelectedCounterBuffer.FillZero(Cmd);
  m_UfChangedBuffer.FillZero(Cmd);
  if (m_Plan.Sparse && !(m_Plan.CpuThreshold && pImported == nullptr)) {
    m_ActiveCellsBuffer.FillZero(Cmd);
    m_CellArgsBuffer.FillZero(Cmd);
  }
  if (!m_Plan.CountRuns) m_BlobSizeBuffer.FillZero(Cmd);
  m_HashOwnerBuffer.FillZero(Cmd);
  m_BlobCursorBuffer.FillZero(Cmd);
  m_RawBlobCounterBuffer.FillZero(Cmd);
  m_HashDropCounterBuffer.FillZero(Cmd);
  m_OversizedSortCounterBuffer.FillZero(Cmd);
  m_LargeSortBuffer.FillZeroRange(Cmd, 0, 32);
  m_TimestampPool.WriteTimestamp(Cmd, SpanEnd(kSpanClear));
  vk::ComputePipeline::Barrier(Cmd, BarrierKind::kComputeAndTransfer);

  m_TimestampPool.WriteTimestamp(Cmd, SpanStart(kSpanThreshold));
  RecordThreshold(Cmd, pImported);
  m_TimestampPool.WriteTimestamp(Cmd, SpanEnd(kSpanThreshold));

  m_TimestampPool.WriteTimestamp(Cmd, SpanStart(kSpanLabelling));
  if (m_Plan.UfInitScan) {
    RecordInitScan(Cmd);
  } else {
    Pl(Stage::kUfInit).Dispatch2D(Cmd, (m_DecimatedWidth + kUfInitRun - 1) / kUfInitRun,
                          m_DecimatedHeight, &DwdhPc);
  }
  // Flattens the run chains uf_init.comp built before the first merge. HonourChangedFlag is 0
  // because the flag is still zero from the clear.
  const UfCompressPc CompressInitPc{m_DecimatedWidth, m_DecimatedHeight, 0u};
  if (!m_Plan.UfInitScan) Pl(Stage::kUfCompress).Dispatch1D(Cmd, Pixels, &CompressInitPc);

  // Seeds the first chunk with last frame's converged iteration count.
  uint32_t Chunk = std::max(kUfIterationsPerChunk, m_LastUfIterations);
  Chunk = std::min(Chunk, m_Config.MaxUfIterations);
  if (m_Plan.UfVerify) {
    RecordUfChunk(Cmd, Chunk);
  } else {
    // One merge joins every component; the compression skips its walk when it joined nothing and
    // parent[] was flat before the merge.
    Chunk = 1;
    RecordMerge(Cmd);
    if (m_Plan.CountRuns) {
      RecordCountRuns(Cmd);
    } else {
      const UfCompressPc CompressPc{m_DecimatedWidth, m_DecimatedHeight, m_Plan.UfInitScan ? 0u : 1u};
      Pl(Stage::kUfCompress).Dispatch1D(Cmd, Pixels, &CompressPc);
    }
  }
  // The labelling span ends here; any extra convergence chunks are not attributed to it.
  m_TimestampPool.WriteTimestamp(Cmd, SpanEnd(kSpanLabelling));
  // Orders the compute writes before the transfer read below; the default Compute barrier does not
  // cover the transfer stage.
  vk::ComputePipeline::Barrier(Cmd, BarrierKind::kComputeAndTransfer);
  // Copies the convergence flag, read back at once.
  RecordCounterCopy(Cmd, m_UfChangedBuffer, kSlotUfChanged);

  // ------------------------------------------------------------------
  // Submit 1 ends here: reads back convergence and, with UF_VERIFY, runs any extra labelling chunks.
  // ------------------------------------------------------------------
  uint32_t UfIterations = Chunk;
  vk::ComputePipeline::HostReadBarrier(Cmd);
  SubmitTimedAndWait(Cmd);
  bool Converged = !m_Plan.UfVerify || ReadCounterSlot(kSlotUfChanged) == 0;
  while (!Converged && UfIterations < m_Config.MaxUfIterations) {
    const uint32_t Next =
        std::min(kUfIterationsPerChunk, m_Config.MaxUfIterations - UfIterations);
    Cmd = BeginTimedCommands();
    RecordUfChunk(Cmd, Next);
    // The default compute barrier does not cover the transfer read of this copy.
    vk::ComputePipeline::Barrier(Cmd, BarrierKind::kComputeAndTransfer);
    RecordCounterCopy(Cmd, m_UfChangedBuffer, kSlotUfChanged);
    vk::ComputePipeline::HostReadBarrier(Cmd);
    SubmitTimedAndWait(Cmd);
    UfIterations += Next;
    Converged = ReadCounterSlot(kSlotUfChanged) == 0;
  }

  // ------------------------------------------------------------------
  // Submit 2: blob sizes and boundary extraction.
  // ------------------------------------------------------------------
  Cmd = BeginTimedCommands();
  const auto Label = Clock::now();

  // uf_final counts to the size floor, which must equal blob_diff's.
  struct { uint32_t dw, dh, MinBlob; } UfFinalPc{m_DecimatedWidth, m_DecimatedHeight,
                                                 m_Config.MinClusterPixels};
  m_TimestampPool.WriteTimestamp(Cmd, SpanStart(kSpanUfFinal));
  // uf_count_runs has already counted with m_Plan.CountRuns.
  if (!m_Plan.CountRuns) Pl(Stage::kUfFinal).Dispatch1D(Cmd, Pixels, &UfFinalPc);
  m_TimestampPool.WriteTimestamp(Cmd, SpanEnd(kSpanUfFinal));

  // blob_diff tests each pixel's blob size itself (against the same floor as uf_final) and appends
  // valid boundary points directly to the compacted buffer.
  struct { uint32_t w, h, Capacity, HonourChangedFlag, MinBlob; } BlobdiffPc{
      m_DecimatedWidth, m_DecimatedHeight, m_QbpCapacity, 0u, m_Config.MinClusterPixels};
  m_TimestampPool.WriteTimestamp(Cmd, SpanStart(kSpanBoundary));
  if (m_Plan.Sparse) {
    Pl(Stage::kBlobDiff).DispatchIndirect(Cmd, m_CellArgsBuffer.Get(), 0, &BlobdiffPc,
                                   BarrierKind::kComputeAndTransfer);
  } else {
    Pl(Stage::kBlobDiff).Dispatch2D(Cmd, m_InteriorWidth, m_InteriorHeight, &BlobdiffPc,
                             BarrierKind::kComputeAndTransfer);
  }
  m_TimestampPool.WriteTimestamp(Cmd, SpanEnd(kSpanBoundary));

  RecordCounterCopy(Cmd, m_QbpCounterBuffer, kSlotQbpCount);
  vk::ComputePipeline::HostReadBarrier(Cmd);
  SubmitTimedAndWait(Cmd);

  const uint32_t QbpCount = std::min(ReadCounterSlot(kSlotQbpCount), m_QbpCapacity);
  const auto Boundary = Clock::now();

  // ------------------------------------------------------------------
  // Submit 3: group boundary points by (rep0, rep1), select plausible quads, and scatter the
  // survivors into per-blob runs.
  // ------------------------------------------------------------------
  Cmd = BeginTimedCommands();
  if (QbpCount > 0) {
    RecordGroupSelectScatter(Cmd, TailGrid::kHost, QbpCount);

    // The number of distinct (rep0, rep1) pairs this frame; profiling only.
    RecordCounterCopy(Cmd, m_RawBlobCounterBuffer, kSlotRawBlobs);
    RecordCounterCopy(Cmd, m_HashDropCounterBuffer, kSlotHashDrops);

    // m_BlobPointOffsetsBuffer[MaxBlobs - 1] is the inclusive scan total, the sum of every selected
    // blob's point count.
    m_BlobPointOffsetsBuffer.RecordCopyTo(
        Cmd, m_CounterStaging, 4, VkDeviceSize(std::max(m_Config.MaxBlobs, 1u) - 1u) * 4,
        VkDeviceSize(kSlotPointCount) * 4);
  }
  RecordCounterCopy(Cmd, m_SelectedCounterBuffer, kSlotSelectedCount);
  vk::ComputePipeline::HostReadBarrier(Cmd);
  SubmitTimedAndWait(Cmd);

  const uint32_t NumRawBlobs = (QbpCount > 0) ? ReadCounterSlot(kSlotRawBlobs) : 0;
  const uint32_t HashProbeDrops = (QbpCount > 0) ? ReadCounterSlot(kSlotHashDrops) : 0;
  // Blobs that passed the filters, which can exceed MaxBlobs; kept unclamped to report
  // SelectedBlobDrops.
  const uint32_t QualifyingBlobs = ReadCounterSlot(kSlotSelectedCount);
  const uint32_t NumSelectedBlobs = std::min(QualifyingBlobs, m_Config.MaxBlobs);
  const uint32_t SelectedBlobDrops = QualifyingBlobs - NumSelectedBlobs;
  const uint32_t NumPoints =
      (QbpCount > 0) ? std::min(ReadCounterSlot(kSlotPointCount), m_IpointCapacity) : 0;
  const auto SortGroup = Clock::now();

  // ------------------------------------------------------------------
  // Submit 4: sort each blob's points around its perimeter, compute line-fit moments, and stage
  // both payloads for readback.
  // ------------------------------------------------------------------
  const VkDeviceSize ExtentsBytes = VkDeviceSize(NumSelectedBlobs) * sizeof(MinMaxExtentsGpu);
  const VkDeviceSize LinefitOffset = (ExtentsBytes + 15) & ~VkDeviceSize(15);
  const VkDeviceSize LinefitBytes = VkDeviceSize(NumPoints) * sizeof(RawLineFitPoint);
  EnsureReadbackCapacity(LinefitOffset + LinefitBytes);

  Cmd = BeginTimedCommands();
  if (NumPoints > 0) {
    m_TimestampPool.WriteTimestamp(Cmd, SpanStart(kSpanSort));
    RecordSort(Cmd, NumSelectedBlobs, false);
    m_TimestampPool.WriteTimestamp(Cmd, SpanEnd(kSpanSort));
  }
  m_TimestampPool.WriteTimestamp(Cmd, SpanStart(kSpanReadbackCopy));
  if (ExtentsBytes > 0 && !m_Plan.ExtentsDirectRead) {
    m_SelectedExtentsBuffer.RecordCopyTo(Cmd, m_ReadbackStaging, ExtentsBytes, 0, 0);
  }
  // Skipped when the line-fit buffer is host-visible and cached; QuadDecode reads it in place.
  if (LinefitBytes > 0 && !m_Plan.LinefitDirectRead) {
    m_LineFitPointsBuffer.RecordCopyTo(Cmd, m_ReadbackStaging, LinefitBytes, 0, LinefitOffset);
  }
  m_TimestampPool.WriteTimestamp(Cmd, SpanEnd(kSpanReadbackCopy));
  // Counted by sort_points_local, so this is the first submit that can carry it back.
  RecordCounterCopy(Cmd, m_OversizedSortCounterBuffer, kSlotOversizedSortBlobs);
  vk::ComputePipeline::HostReadBarrier(Cmd);
  SubmitTimedAndWait(Cmd);
  const auto Linefit = Clock::now();
  const uint32_t OversizedSortBlobs = ReadCounterSlot(kSlotOversizedSortBlobs);

  // ------------------------------------------------------------------
  // Host-side copies out of the persistently mapped readback buffer.
  // ------------------------------------------------------------------
  LastSelectedExtents.resize(NumSelectedBlobs);
  if (ExtentsBytes > 0) {
    if (m_Plan.ExtentsDirectRead) {
      if (!m_SelectedExtentsBuffer.IsCoherent()) {
        m_SelectedExtentsBuffer.InvalidateRange(0, ExtentsBytes);
      }
      std::memcpy(LastSelectedExtents.data(), m_SelectedExtentsBuffer.GetMapped(),
                  static_cast<size_t>(ExtentsBytes));
    } else {
      m_ReadbackStaging.Read(LastSelectedExtents.data(), ExtentsBytes, 0);
    }
  }
  if (m_Plan.LinefitDirectRead) {
    // Zero-copy view of the mapping, valid until the next Detect(); invalidates first when the
    // memory is not coherent.
    if (!m_LineFitPointsBuffer.IsCoherent()) {
      m_LineFitPointsBuffer.InvalidateRange(0, LinefitBytes);
    }
    LastLineFitPoints = std::span<const RawLineFitPoint>(
        static_cast<const RawLineFitPoint *>(m_LineFitPointsBuffer.GetMapped()), NumPoints);
  } else {
    m_LinefitScratch.resize(NumPoints);
    if (LinefitBytes > 0) {
      m_ReadbackStaging.Read(m_LinefitScratch.data(), LinefitBytes, LinefitOffset);
    }
    LastLineFitPoints = std::span<const RawLineFitPoint>(m_LinefitScratch);
  }
  const auto End = Clock::now();

  if (prof::Enabled()) {
    // Host-side phases of this frame, from the timestamps already taken above.
    prof::CompleteHere("gpu.detect", ToNs(Begin), ToNs(End),
                       static_cast<int64_t>(m_Lane.SubmitCount - SubmitsAtStart));
    prof::CompleteHere("gpu.host.upload", ToNs(Upload0), ToNs(Upload1));
    prof::CompleteHere("gpu.host.threshold_label", ToNs(Upload1), ToNs(Label));
    prof::CompleteHere("gpu.host.boundary", ToNs(Label), ToNs(Boundary));
    prof::CompleteHere("gpu.host.sort_group", ToNs(Boundary), ToNs(SortGroup));
    prof::CompleteHere("gpu.host.linefit", ToNs(SortGroup), ToNs(Linefit));
    prof::CompleteHere("gpu.host.readback", ToNs(Linefit), ToNs(End));
  }

  m_LastProfile.UploadMs = MsSince(Upload0, Upload1);
  m_LastProfile.ThresholdLabelMs = MsSince(Upload1, Label);
  m_LastProfile.BoundaryMs = MsSince(Label, Boundary);
  m_LastProfile.SortGroupMs = MsSince(Boundary, SortGroup);
  m_LastProfile.LinefitMs = MsSince(SortGroup, Linefit);
  m_LastProfile.ReadbackMs = MsSince(Linefit, End);
  m_LastProfile.GpuMs = m_LastProfile.ThresholdLabelMs + m_LastProfile.BoundaryMs +
                         m_LastProfile.SortGroupMs + m_LastProfile.LinefitMs;
  m_LastProfile.TotalMs = MsSince(Begin, End);
  m_LastProfile.UploadBytes = GreyBytes;
  m_LastProfile.ReadbackBytes = ExtentsBytes + LinefitBytes + 16;
  m_LastProfile.SelectedBlobs = NumSelectedBlobs;
  m_LastProfile.Points = NumPoints;
  m_LastProfile.BoundaryPoints = QbpCount;
  m_LastProfile.RawBlobs = NumRawBlobs;
  m_LastProfile.HashProbeDrops = HashProbeDrops;
  m_LastProfile.SelectedBlobDrops = SelectedBlobDrops;
  m_LastProfile.OversizedSortBlobs = OversizedSortBlobs;
  // UfIterations and UfConverged are set at the end of this function.
  m_LastProfile.Submits = static_cast<uint32_t>(m_Lane.SubmitCount - SubmitsAtStart);

  CollectGpuTimings();

  m_LastUfIterations = UfIterations;
  m_LastProfile.UfIterations = UfIterations;
  m_LastProfile.UfConverged = Converged;
}

std::string GpuDetector::DescribeSizing() const {
  std::ostringstream os;
  os << "apriltag_vulkan: " << m_Config.Width << "x" << m_Config.Height << " -> decimated "
     << m_DecimatedWidth << "x" << m_DecimatedHeight << ", boundary point capacity "
     << m_QbpCapacity;
  if (m_Config.MaxBoundaryPoints > 0 && m_QbpCapacity < m_DenseQbpCount) {
    os << " (capped from dense " << m_DenseQbpCount << ")";
  }
  os << ", blob capacity " << m_Config.MaxBlobs;
  os << ", device memory " << (m_DeviceBytes / (1024 * 1024)) << " MiB";
  os << ", grey upload "
     << (m_Plan.CpuDecimate ? "decimated on the CPU into mapped device memory"
         : m_Plan.GreyDirectWrite ? "direct (mapped device memory)" : "staged");
  // Whether the line-fit readback avoided its copies depends on a host-cached memory type.
  os << ", linefit readback " << (m_Plan.LinefitDirectRead ? "direct (host-cached)" : "staged");
  os << ", uf_compress skip "
     << (m_Plan.PredicatedCompress ? "predicated (conditional rendering)" : "in-shader");
  return os.str();
}

}  // namespace vkat
