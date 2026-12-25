#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "vkapriltag/vk/PipelineCache.h"

namespace vkat::vk {

// Device selection tunables; some are overridden by an environment variable or an Options setting.
struct ContextOptions {
  // Permit a software rasteriser (any VK_PHYSICAL_DEVICE_TYPE_CPU device) to be selected.
  // Env override: APRILTAG_VK_ALLOW_CPU=1
  bool AllowCpuDevice = false;

  // Force DeviceCaps::Has8bitStorage / HasInt64Atomics / has_subgroup_* to false.
  // Setting override: force_no_8bit=1
  bool ForceNo8bitStorage = false;
  // Setting override: force_no_int64_atomic=1
  bool ForceNoInt64Atomics = false;
  // Setting override: ForceNoSubgroup=1
  bool ForceNoSubgroup = false;
  // Setting override: ForceNoConditionalRendering=1
  bool ForceNoConditionalRendering = false;

  // -1 selects by score (discrete > integrated > virtual > cpu); otherwise an index into
  // vkEnumeratePhysicalDevices order.
  // Env override: APRILTAG_VK_DEVICE=<n>
  int DeviceIndex = -1;

  // Queue family to create the compute queue on; -1 picks the first compute-capable family.
  int QueueFamily = -1;

  // Compute queues created per family (clamped to what the family offers); each can back a Lane.
  uint32_t QueuesPerFamily = 1;
  // Also creates queues on the first other compute-capable family.
  bool UseSecondaryComputeFamily = false;

  // Number of concurrent detector streams. Above 1, with two compute families, queues are created
  // on both so that StreamSlot(i) can spread the streams across them.
  uint32_t ExpectedStreams = 1;

  // Also creates queues on a transfer-only family (if the device has one), for Context::CreateTransferLane.
  bool UseTransferFamily = false;

  // Enable VK_LAYER_KHRONOS_validation when it is installed.
  // Env override: APRILTAG_VK_VALIDATION=1
  bool EnableValidation = false;

  // Override the 1D workgroup size (rounded down to a power of two, clamped to device limits);
  // 0 = automatic.
  // Setting override: wg=<n>
  uint32_t WorkgroupSizeOverride = 0;

  // Override the 2D workgroup size; 0 = automatic (16x16 if 256 invocations are supported, else 8x8).
  // Setting override: wg2d=<w>x<h>
  uint32_t WorkgroupSize2dX = 0;
  uint32_t WorkgroupSize2dY = 0;

  // Cap the reported invocations per workgroup; 0 = use the real limit.
  // Setting override: max_invocations=<n>
  uint32_t MaxInvocationsOverride = 0;

  // Persist compiled pipelines to disk (see vk::PipelineCache).
  // Env override: APRILTAG_VK_PIPELINE_CACHE=0
  bool UsePipelineCache = true;

  // Print the selected device and derived launch geometry to stderr.
  bool Verbose = true;
};

// The device limits and features the launch geometry and memory strategy depend on.
struct DeviceCaps {
  std::string Name = "<unknown>";
  VkPhysicalDeviceType Type = VK_PHYSICAL_DEVICE_TYPE_OTHER;
  uint32_t ApiVersion = 0;
  uint32_t VendorId = 0;

  // --- Compute limits ---
  uint32_t MaxWorkgroupInvocations = 128;
  uint32_t MaxWorkgroupSize[3] = {128, 128, 64};
  uint32_t MaxWorkgroupCount[3] = {65535, 65535, 65535};
  uint32_t MaxSharedMemoryBytes = 16384;

  // --- Optional features we must not assume ---
  // Reported for diagnostics only; no shader requires them.
  bool HasShaderFloat64 = false;
  bool HasShaderInt64 = false;
  // VK_KHR_8bit_storage + storageBuffer8BitAccess + shaderInt8; enabled at device creation and selects
  // the 8-bit-storage shader variants.
  bool Has8bitStorage = false;
  // VK_KHR_shader_atomic_int64 + shaderBufferInt64Atomics + shaderInt64.
  bool HasInt64Atomics = false;
  // VK_EXT_conditional_rendering + conditionalRendering; enabled at device creation.
  bool HasConditionalRendering = false;
  // VK_AMD_device_coherent_memory + deviceCoherentMemory, enabled when present.
  bool HasDeviceCoherentMemory = false;
  // VK_EXT_external_memory_host: caller memory can back a buffer; imports must be aligned to
  // MinHostPointerAlignment.
  bool HasExternalMemoryHost = false;
  VkDeviceSize MinHostPointerAlignment = 0;
  // VK_EXT_external_memory_dma_buf + VK_KHR_external_memory_fd: dma-buf file descriptors can back a
  // buffer.
  bool HasExternalMemoryDmaBuffer = false;
  // VK_KHR_shader_integer_dot_product + shaderIntegerDotProduct, enabled when present.
  bool HasIntegerDotProduct = false;
  // Subgroup capabilities (VkPhysicalDeviceSubgroupProperties); the subgroup shader variants are
  // used when both ballot and arithmetic are set.
  bool HasSubgroupBallot = false;
  bool HasSubgroupArithmetic = false;
  // Runtime-variable lane index (subgroupShuffle), needed by the reduce-by-key subgroup shaders.
  bool HasSubgroupShuffle = false;
  // Lanes per subgroup (VkPhysicalDeviceSubgroupProperties::subgroupSize).
  uint32_t SubgroupSize = 0;

  // --- Memory topology ---
  // True when device-local memory is also host-visible, so staging copies can be skipped.
  bool UnifiedMemory = false;
  bool HasHostCached = false;
  // nonCoherentAtomSize: flush/invalidate ranges of non-coherent memory align to this.
  VkDeviceSize NonCoherentAtomSize = 1;

  // --- Timestamp queries ---
  bool TimestampsSupported = false;
  float TimestampPeriodNs = 0.0f;

  // --- Derived, portable launch geometry ---
  // Launch geometry derived from the device limits.
  uint32_t Wg1d = 128;
  uint32_t Wg2dX = 8;
  uint32_t Wg2dY = 8;
  uint32_t ScanWg = 128;  // power of two; == scan_block.comp's local_size_x

  bool IsCpuDevice() const { return Type == VK_PHYSICAL_DEVICE_TYPE_CPU; }
};

class Lane;
class CompletionFlag;

// Owns the Vulkan instance, device, compute+transfer queues, and a default Lane. Requires only
// Vulkan 1.1.
class Context {
public:
  explicit Context(const ContextOptions &Options = ContextOptions{});
  explicit Context(const std::string& DeviceName, const ContextOptions& Options = ContextOptions{});
  ~Context();

  Context(const Context &) = delete;
  Context &operator=(const Context &) = delete;

  VkInstance GetInstance() const { return m_Instance; }
  VkPhysicalDevice GetPhysicalDevice() const { return m_PhysicalDevice; }
  VkDevice GetDevice() const { return m_Device; }
  VkQueue GetQueue() const { return m_Queue; }
  uint32_t GetQueueFamily() const { return m_QueueFamily; }
  const DeviceCaps &GetCaps() const { return m_Caps; }

  // VK_NULL_HANDLE when pipeline caching is disabled.
  VkPipelineCache GetPipelineCache() const { return m_PipelineCache.GetHandle(); }

  // Writes the pipeline cache to disk now (skipped if unchanged).
  void FlushPipelineCache() const { m_PipelineCache.Save(); }

  // Finds a memory type with all `Required` bits, preferring one with `Preferred` too; returns
  // UINT32_MAX if none.
  uint32_t FindMemoryType(uint32_t TypeBits, VkMemoryPropertyFlags Required,
                          VkMemoryPropertyFlags Preferred = 0) const;

  // As above, but throws if none satisfies `Required`.
  uint32_t FindMemoryTypeOrThrow(uint32_t TypeBits, VkMemoryPropertyFlags Required,
                                 VkMemoryPropertyFlags Preferred = 0) const;

  // The property flags of a memory type index returned by FindMemoryType.
  VkMemoryPropertyFlags MemoryTypeFlags(uint32_t TypeIndex) const {
    return m_MemProps.memoryTypes[TypeIndex].propertyFlags;
  }

  // Memory type bits usable for importing `pMemory` (host pointer) or `fd` (dma-buf); throw on failure.
  uint32_t HostPointerMemoryTypeBits(const void *pMemory) const;
  uint32_t DmaBufMemoryTypeBits(int fd) const;

  // The queue table, interleaved across families (family A queue 0, family B queue 0, A 1, ...).
  size_t GetQueueCount() const { return m_Queues.size(); }
  uint32_t GetQueueSlotFamily(size_t Slot) const { return m_Queues[Slot].Family; }

  // A submission lane on queue `Slot`. Must be destroyed before the Context.
  std::unique_ptr<Lane> CreateLane(size_t Slot) const;

  // A lane of its own on the queue `QueueLane` submits to (the queue's submit mutex is shared), or null
  // when `QueueLane` is not on a compute queue of this context.
  std::unique_ptr<Lane> CreateSiblingLane(const Lane &QueueLane) const;

  // Queue slot for detector stream `Stream`: alternates across families when ExpectedStreams > 1
  // and two compute families exist, otherwise slot 0.
  size_t StreamSlot(size_t Stream) const { return m_SpreadStreams ? Stream % m_Queues.size() : 0; }

  // Lanes on the transfer-only family (see ContextOptions::UseTransferFamily); index wraps.
  size_t GetTransferQueueCount() const { return m_TransferQueues.size(); }
  std::unique_ptr<Lane> CreateTransferLane(size_t Index) const;

  // Every queue family the device was created with.
  const std::vector<uint32_t> &GetQueueFamilies() const { return m_QueueFamilies; }

  // The lane on queue 0, used by the forwarding functions below.
  Lane &GetDefaultLane() const { return *m_pDefaultLane; }

  // Forward to the default lane.
  VkCommandBuffer BeginCommands() const;
  void SubmitAndWait(VkCommandBuffer Cmd) const;

  // Brackets commands that are skipped when the 32-bit value at `Offset` in `ConditionBuffer` is zero
  // (nonzero with `Inverted`); only dispatches are predicated. The value's producer needs a
  // BarrierKind::*AndPredicate barrier, and `ConditionBuffer` needs
  // VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT. Requires caps().HasConditionalRendering.
  void CmdBeginConditionalRendering(VkCommandBuffer Cmd, VkBuffer ConditionBuffer, VkDeviceSize Offset,
                                    bool Inverted = false) const;
  void CmdEndConditionalRendering(VkCommandBuffer Cmd) const;

  // A summary of the selected device and derived launch geometry.
  std::string DescribeDevice() const;

  static std::string DescribeDevice(const DeviceCaps &Caps);
  static std::vector<DeviceCaps> EnumerateDevices();
 private:
  void CreateInstance(const ContextOptions &ContextSettings);
  // Both constructors: environment overrides, then the instance, device, caps and default lane.
  void Init(const ContextOptions &Options, const std::string *pDeviceName);
  // The destructor's work; also releases a partly built Context when Init throws.
  void Destroy();
  // An explicit index, else the device named `pDeviceName` (if not null), else the best usable one.
  void SelectPhysicalDevice(const ContextOptions &ContextSettings, const std::string *pDeviceName);
  void CreateLogicalDevice(const ContextOptions &ContextSettings);
  void QueryCaps(const ContextOptions &ContextSettings);
  void CreateCommandResources();

  struct QueueSlot {
    uint32_t Family = 0;
    uint32_t Index = 0;
    VkQueue Queue = VK_NULL_HANDLE;
    std::unique_ptr<std::mutex> pSubmitMutex;  // vkQueueSubmit needs external synchronisation
  };

  VkInstance m_Instance = VK_NULL_HANDLE;
  VkPhysicalDevice m_PhysicalDevice = VK_NULL_HANDLE;
  VkDevice m_Device = VK_NULL_HANDLE;
  VkQueue m_Queue = VK_NULL_HANDLE;
  uint32_t m_QueueFamily = 0;
  std::vector<QueueSlot> m_Queues;
  std::vector<QueueSlot> m_TransferQueues;
  std::vector<uint32_t> m_QueueFamilies;
  bool m_SpreadStreams = false;  // see StreamSlot()
  std::unique_ptr<Lane> m_pDefaultLane;

  VkPhysicalDeviceMemoryProperties m_MemProps{};
  DeviceCaps m_Caps;
  // Set by CreateLogicalDevice, read by QueryCaps to populate m_Caps.Has8bitStorage.
  bool m_Supports8bitStorage = false;
  bool m_SupportsInt64Atomics = false;
  bool m_SupportsConditionalRendering = false;
  // Extension entry points, loaded only when m_SupportsConditionalRendering.
  PFN_vkCmdBeginConditionalRenderingEXT m_BeginConditionalRendering = nullptr;
  PFN_vkCmdEndConditionalRenderingEXT m_EndConditionalRendering = nullptr;
  bool m_SupportsExternalMemoryHost = false;
  bool m_SupportsDmaBuffer = false;
  bool m_SupportsIntegerDotProduct = false;
  bool m_SupportsDeviceCoherentMemory = false;
  PFN_vkGetMemoryHostPointerPropertiesEXT m_GetHostPointerProperties = nullptr;
  PFN_vkGetMemoryFdPropertiesKHR m_GetFdProperties = nullptr;
  PipelineCache m_PipelineCache;

};

// One queue's submission state: a command pool, a ring of reusable command buffers and the fence
// tracking each submission. Used by one thread at a time.
class Lane {
 public:
  ~Lane();
  Lane(const Lane &) = delete;
  Lane &operator=(const Lane &) = delete;

  VkQueue GetQueue() const { return m_Queue; }
  uint32_t GetQueueFamily() const { return m_Family; }

  // Begins recording into a pooled command buffer, first waiting for its previous submission.
  VkCommandBuffer BeginCommands();

  // Ends, submits and waits on a fence; the command buffer is recycled. Optionally waits on
  // `Wait` at `WaitStage` first.
  void SubmitAndWait(VkCommandBuffer Cmd, VkSemaphore Wait = VK_NULL_HANDLE,
                     VkPipelineStageFlags WaitStage = 0);

  // Ends and submits, signalling `Signal`, without waiting; the command buffer's ring slot is
  // reused only after its fence signals (checked by the next BeginCommands on this slot).
  void SubmitSignal(VkCommandBuffer Cmd, VkSemaphore Signal);

  // Waits for every submission made on this lane to complete.
  void WaitIdle();

  // Persistent command buffers can be submitted repeatedly until freed or the Lane is destroyed.
  // Not thread-safe: one frame in flight per Lane.
  VkCommandBuffer BeginPersistentCommands();
  void EndCommands(VkCommandBuffer Cmd);
  // Returns a persistent buffer to the pool; it must not be in flight.
  void FreePersistentCommands(VkCommandBuffer Cmd);
  // With `pFlag`, the submission's last command sets it and the call returns as soon as the host sees
  // it; the fence is then waited on at the next submission, WaitIdle or destruction.
  // `pMeanwhile` is called on this thread once the work is submitted.
  void SubmitPersistentAndWait(VkCommandBuffer Cmd, VkSemaphore Wait = VK_NULL_HANDLE,
                               VkPipelineStageFlags WaitStage = 0,
                               CompletionFlag *pFlag = nullptr, const std::function<void()> *pMeanwhile = nullptr);

  // Ends and submits without waiting; WaitIdle() waits, and BeginCommands() for its own slot.
  void Submit(VkCommandBuffer Cmd);

  // Queue submissions since construction.
  uint64_t SubmitCount = 0;

 private:
  friend class Context;
  Lane(VkDevice Device, VkQueue Queue, uint32_t Family, std::mutex *pSubmitMutex);
  // Resets ring slot i's fence and submits with it; a failed submit replaces the fence with a
  // signalled one, so every ring fence is always either signalled or pending.
  void SubmitRing(size_t i, const VkSubmitInfo &SubmitInfo);
  void Destroy();

  static constexpr size_t kCommandRing = 4;

  VkDevice m_Device;
  VkQueue m_Queue;
  uint32_t m_Family;
  std::mutex *m_pSubmitMutex;
  VkCommandPool m_CommandPool = VK_NULL_HANDLE;
  VkCommandBuffer m_pCmdRing[kCommandRing] = {};
  VkFence m_pFenceRing[kCommandRing] = {};
  VkFence m_PersistentFence = VK_NULL_HANDLE;  // created on first BeginPersistentCommands()
  bool m_PersistentPending = false;            // submitted, fence not yet waited on
  size_t m_RingNext = 0;
  size_t m_RingActive = 0;
};

// Throws DeviceError if `Result` is not VK_SUCCESS.
void CheckVk(VkResult Result, const char *pWhat);

}  // namespace vkat::vk
