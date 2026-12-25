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

  // Force DeviceCaps::Has8bitStorage / HasInt64Atomics / HasSubgroup* to false.
  // Setting override: force_no_8bit=1
  bool ForceNo8bitStorage = false;
  // Setting override: force_no_int64_atomic=1
  bool ForceNoInt64Atomics = false;
  // Setting override: force_no_subgroup=1
  bool ForceNoSubgroup = false;
  // Setting override: force_no_conditional_rendering=1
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

  // Override the 2D workgroup size; 0 = automatic (8x8 on integrated GPUs, else 16x16 if 256 invocations are
  // supported, else 8x8).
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
  bool HasExternalMemoryDmaBuf = false;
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
  // True for integrated and CPU devices, whose device-local memory the host shares, so staging copies can be skipped.
  bool UnifiedMemory = false;
  bool HasHostCached = false;
  // nonCoherentAtomSize: flush/invalidate ranges of non-coherent memory align to this.
  VkDeviceSize NonCoherentAtomSize = 1;

  // --- Timestamp queries ---
  bool TimestampsSupported = false;
  float TimestampPeriodNs = 0.0f;

  // --- Launch geometry derived from the device limits ---
  uint32_t Wg1d = 128;
  uint32_t Wg2dX = 8;
  uint32_t Wg2dY = 8;
  uint32_t ScanWg = 128;  // power of two; == scan_block.comp's local_size_x

  // Returns true for a software (CPU) Vulkan device.
  bool IsCpuDevice() const { return Type == VK_PHYSICAL_DEVICE_TYPE_CPU; }
};

class Lane;
class CompletionFlag;

// Owns the Vulkan instance, device, compute+transfer queues, and a default Lane. Requires only
// Vulkan 1.1.
class Context {
public:
  // Creates the instance, device and default lane on the best usable device. Throws DeviceError if there is none or
  // Vulkan fails, std::invalid_argument for a device index out of range.
  // Options: the tunables; environment variables and overrides take precedence.
  explicit Context(const ContextOptions &Options = ContextOptions{});

  // As above, on a device chosen by name; an explicit device index takes precedence over the name.
  // DeviceName: the exact device name Vulkan reports.
  // Options: the tunables; environment variables and overrides take precedence.
  explicit Context(const std::string& DeviceName, const ContextOptions& Options = ContextOptions{});

  // Saves the pipeline cache and destroys the default lane, device and instance.
  ~Context();

  Context(const Context &) = delete;
  Context &operator=(const Context &) = delete;

  // Returns the Vulkan instance.
  VkInstance GetInstance() const { return m_Instance; }

  // Returns the selected physical device.
  VkPhysicalDevice GetPhysicalDevice() const { return m_PhysicalDevice; }

  // Returns the logical device.
  VkDevice GetDevice() const { return m_Device; }

  // Returns the queue in slot 0 of the queue table.
  VkQueue GetQueue() const { return m_Queue; }

  // Returns the primary compute queue family.
  uint32_t GetQueueFamily() const { return m_QueueFamily; }

  // Returns the device limits, features and launch geometry.
  const DeviceCaps &GetCaps() const { return m_Caps; }

  // Returns the pipeline cache; VK_NULL_HANDLE when caching is disabled.
  VkPipelineCache GetPipelineCache() const { return m_PipelineCache.GetHandle(); }

  // Writes the pipeline cache to disk now, unless it is unchanged.
  void FlushPipelineCache() const { m_PipelineCache.Save(); }

  // Returns the index of a memory type with all the required bits, preferring one with the preferred bits too;
  // UINT32_MAX if none.
  // TypeBits: bit mask of the memory type indices allowed.
  // Required: properties it must have.
  // Preferred: further properties wanted; 0 for none.
  uint32_t FindMemoryType(uint32_t TypeBits, VkMemoryPropertyFlags Required,
                          VkMemoryPropertyFlags Preferred = 0) const;

  // As FindMemoryType, but throws std::runtime_error if none has the required bits.
  // TypeBits: bit mask of the memory type indices allowed.
  // Required: properties it must have.
  // Preferred: further properties wanted; 0 for none.
  uint32_t FindMemoryTypeOrThrow(uint32_t TypeBits, VkMemoryPropertyFlags Required,
                                 VkMemoryPropertyFlags Preferred = 0) const;

  // Returns the property flags of a memory type.
  // TypeIndex: a valid index, as returned by FindMemoryType.
  VkMemoryPropertyFlags MemoryTypeFlags(uint32_t TypeIndex) const {
    return m_MemProps.memoryTypes[TypeIndex].propertyFlags;
  }

  // Returns the memory type bits that can import a host pointer. Throws UnsupportedError if the device cannot import
  // host memory, DeviceError if the query fails.
  // pMemory: the memory to import.
  uint32_t HostPointerMemoryTypeBits(const void *pMemory) const;

  // Returns the memory type bits that can import a dma-buf. Throws UnsupportedError if the device cannot import
  // dma-bufs, DeviceError if the query fails.
  // fd: the dma-buf descriptor.
  uint32_t DmaBufMemoryTypeBits(int fd) const;

  // Returns the number of compute queues; the table is interleaved across families (family A queue 0, family B queue 0,
  // A 1, ...).
  size_t GetQueueCount() const { return m_Queues.size(); }

  // Returns the queue family of a compute queue slot.
  // Slot: index into the queue table, below GetQueueCount().
  uint32_t GetQueueSlotFamily(size_t Slot) const { return m_Queues[Slot].Family; }

  // Returns a submission lane on a compute queue; it must be destroyed before the Context. Throws std::runtime_error if
  // the slot is out of range.
  // Slot: index into the queue table.
  std::unique_ptr<Lane> CreateLane(size_t Slot) const;

  // Returns a lane of its own on the queue another lane submits to, sharing the queue's submit mutex, or null when that
  // lane is not on a compute queue of this context.
  // QueueLane: the lane whose queue to use.
  std::unique_ptr<Lane> CreateSiblingLane(const Lane &QueueLane) const;

  // Returns the queue slot for a detector stream: streams alternate across families when ExpectedStreams > 1 and two
  // compute families exist, otherwise all use slot 0.
  // Stream: index of the stream.
  size_t StreamSlot(size_t Stream) const { return m_SpreadStreams ? Stream % m_Queues.size() : 0; }

  // Returns the number of queues on the transfer-only family (see ContextOptions::UseTransferFamily).
  size_t GetTransferQueueCount() const { return m_TransferQueues.size(); }

  // Returns a lane on the transfer-only family; it must be destroyed before the Context. Throws std::runtime_error if
  // there is no such queue.
  // Index: queue index; wraps around.
  std::unique_ptr<Lane> CreateTransferLane(size_t Index) const;

  // Returns every queue family the device was created with.
  const std::vector<uint32_t> &GetQueueFamilies() const { return m_QueueFamilies; }

  // Returns the lane on queue 0, used by BeginCommands() and SubmitAndWait().
  Lane &GetDefaultLane() const { return *m_pDefaultLane; }

  // Begins recording on the default lane and returns the command buffer.
  VkCommandBuffer BeginCommands() const;

  // Submits on the default lane and waits for completion.
  // Cmd: the command buffer BeginCommands() returned.
  void SubmitAndWait(VkCommandBuffer Cmd) const;

  // Starts a block of commands that is skipped when a 32-bit predicate is zero; only dispatches are predicated. The
  // value's producer needs a BarrierKind::k*AndPredicate barrier. Requires GetCaps().HasConditionalRendering.
  // Cmd: command buffer being recorded.
  // ConditionBuffer: holds the value; needs VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT.
  // Offset: byte offset of the value.
  // Inverted: true skips the block when the value is nonzero instead.
  void CmdBeginConditionalRendering(VkCommandBuffer Cmd, VkBuffer ConditionBuffer, VkDeviceSize Offset,
                                    bool Inverted = false) const;

  // Ends the predicated block.
  // Cmd: command buffer being recorded.
  void CmdEndConditionalRendering(VkCommandBuffer Cmd) const;

  // Returns a summary of the selected device and derived launch geometry.
  std::string DescribeDevice() const;

  // Returns a shorter summary of a device from its capabilities, without the optional extension features.
  // Caps: the capabilities to describe.
  static std::string DescribeDevice(const DeviceCaps &Caps);

  // Returns the capabilities of every device with a compute queue, using a temporary instance. Only the limits, core
  // features, timestamps, memory topology and launch geometry are filled. Throws DeviceError if there is no device or
  // the instance cannot be made.
  static std::vector<DeviceCaps> EnumerateDevices();
 private:
  // Creates the Vulkan instance, with the validation layer if asked for and installed. Throws DeviceError on failure.
  // ContextSettings: the tunables.
  void CreateInstance(const ContextOptions &ContextSettings);

  // Does the work of both constructors: environment overrides, then the instance, device, capabilities, pipeline cache
  // and default lane.
  // Options: the tunables as passed to the constructor.
  // pDeviceName: the device to use by name; null for none.
  void Init(const ContextOptions &Options, const std::string *pDeviceName);

  // Does the destructor's work; also releases a partly built Context when Init throws.
  void Destroy();

  // Picks the device at the explicit index, else the one named, else the best usable one. Throws if the one asked for
  // is missing or unusable, or none is usable.
  // ContextSettings: the tunables.
  // pDeviceName: the device name wanted; null for none.
  void SelectPhysicalDevice(const ContextOptions &ContextSettings, const std::string *pDeviceName);

  // Creates the logical device with the optional features it supports, fills the queue tables and loads the extension
  // entry points.
  // ContextSettings: the tunables.
  void CreateLogicalDevice(const ContextOptions &ContextSettings);

  // Fills the capabilities and memory properties and derives the launch geometry from them.
  // ContextSettings: the tunables, for the overrides.
  void QueryCaps(const ContextOptions &ContextSettings);

  // Creates the default lane.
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
  bool m_SupportsDmaBuf = false;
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
  // Waits for a pending persistent submission and destroys the fences and command pool.
  ~Lane();
  Lane(const Lane &) = delete;
  Lane &operator=(const Lane &) = delete;

  // Returns the queue this lane submits to.
  VkQueue GetQueue() const { return m_Queue; }

  // Returns that queue's family.
  uint32_t GetQueueFamily() const { return m_Family; }

  // Begins recording into a pooled command buffer, first waiting for its previous submission, and returns it.
  VkCommandBuffer BeginCommands();

  // Ends, submits and waits on a fence; the command buffer is recycled.
  // Cmd: the command buffer BeginCommands() returned.
  // Wait: semaphore to wait on first; VK_NULL_HANDLE for none.
  // WaitStage: pipeline stages that wait for it.
  void SubmitAndWait(VkCommandBuffer Cmd, VkSemaphore Wait = VK_NULL_HANDLE,
                     VkPipelineStageFlags WaitStage = 0);

  // Ends and submits without waiting; the command buffer's ring slot is reused only after its fence signals (checked by
  // the next BeginCommands on this slot).
  // Cmd: the command buffer BeginCommands() returned.
  // Signal: semaphore signalled on completion.
  void SubmitSignal(VkCommandBuffer Cmd, VkSemaphore Signal);

  // Waits for every submission made on this lane to complete.
  void WaitIdle();

  // Begins recording a command buffer that can be submitted repeatedly until freed or the Lane is destroyed, and
  // returns it. Not thread-safe: one frame in flight per Lane.
  VkCommandBuffer BeginPersistentCommands();

  // Ends recording.
  // Cmd: the command buffer to end.
  void EndCommands(VkCommandBuffer Cmd);

  // Returns a persistent buffer to the pool; it must not be in flight.
  // Cmd: the command buffer to free.
  void FreePersistentCommands(VkCommandBuffer Cmd);

  // Submits a persistent command buffer and waits for it.
  // Cmd: an ended persistent command buffer.
  // Wait: semaphore to wait on first; VK_NULL_HANDLE for none.
  // WaitStage: pipeline stages that wait for it.
  // pFlag: if not null, a flag the submission's last command sets; it is polled for 2 ms and the call returns as soon
  // as the host sees it, the fence then being waited on at the next persistent submission, WaitIdle or destruction.
  // After 2 ms the call waits on the fence.
  // pMeanwhile: if not null, called on this thread once the work is submitted.
  void SubmitPersistentAndWait(VkCommandBuffer Cmd, VkSemaphore Wait = VK_NULL_HANDLE,
                               VkPipelineStageFlags WaitStage = 0,
                               CompletionFlag *pFlag = nullptr, const std::function<void()> *pMeanwhile = nullptr);

  // Ends and submits without waiting; WaitIdle() waits, and BeginCommands() for its own slot.
  // Cmd: the command buffer BeginCommands() returned.
  void Submit(VkCommandBuffer Cmd);

  // Queue submissions since construction.
  uint64_t SubmitCount = 0;

 private:
  friend class Context;

  // Creates the command pool, command buffer ring and fences. Throws DeviceError on failure.
  // Device: the logical device.
  // Queue: the queue to submit to.
  // Family: that queue's family.
  // pSubmitMutex: mutex shared by all users of the queue; must outlive the lane.
  Lane(VkDevice Device, VkQueue Queue, uint32_t Family, std::mutex *pSubmitMutex);

  // Resets a ring slot's fence and submits with it; a failed submit replaces the fence with a signalled one, so every
  // ring fence is always either signalled or pending.
  // i: index of the ring slot.
  // SubmitInfo: the submission.
  void SubmitRing(size_t i, const VkSubmitInfo &SubmitInfo);

  // Destroys the fences and command pool, after waiting for a pending persistent submission.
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

// Throws DeviceError if a Vulkan call did not succeed.
// Result: what the call returned.
// pWhat: the name of the call, for the message.
void CheckVk(VkResult Result, const char *pWhat);

}  // namespace vkat::vk
