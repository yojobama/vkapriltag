#pragma once

#include <vulkan/vulkan.h>

#include <cstddef>
#include <cstdint>
#include <vector>

#include "vkapriltag/vk/Context.h"

namespace vkat::vk {

// Where a buffer's memory should live.
enum class MemoryKind {
  // Fastest for shader access. Not host visible on discrete GPUs.
  kDeviceLocal,

  // Host staging for writes: HOST_VISIBLE | HOST_COHERENT, plus HOST_CACHED when available.
  kHostVisible,

  // Host staging for reads: HOST_VISIBLE and preferably HOST_CACHED; not necessarily coherent
  // (Buffer::Read() invalidates when needed).
  kHostVisibleCached,

  // DEVICE_LOCAL and host-visible (unified memory or resizable BAR); falls back to DeviceLocal, so
  // callers must check IsHostVisible().
  kDeviceLocalMapped,

  // Host-visible memory the device writes through to (VK_AMD_device_coherent_memory), so the host
  // sees a write while the submission runs; needs caps().has_device_coherent_memory.
  kDeviceCoherentHost,
};

// A Vulkan buffer plus its memory allocation; host-visible allocations stay mapped for their
// lifetime.
class Buffer {
 public:
  Buffer() = default;
  // With two or more `ConcurrentFamilies`, the buffer is shared between those queue families.
  Buffer(const Context &Ctx, VkDeviceSize Size, VkBufferUsageFlags Usage, MemoryKind Kind,
         const std::vector<uint32_t> &ConcurrentFamilies = {});

  // A buffer backed by caller memory (VK_EXT_external_memory_host). `pMemory` and `Size` must be
  // multiples of caps().min_host_pointer_alignment and the memory must outlive the buffer.
  static Buffer ImportHostPointer(const Context &Ctx, void *pMemory, VkDeviceSize Size,
                                  VkBufferUsageFlags Usage);

  // A buffer backed by a dma-buf. `fd` is duplicated, so the caller keeps its own descriptor.
  static Buffer ImportDmaBuf(const Context &Ctx, int fd, VkDeviceSize Size,
                             VkBufferUsageFlags Usage);
  ~Buffer();

  Buffer(const Buffer &) = delete;
  Buffer &operator=(const Buffer &) = delete;
  Buffer(Buffer &&Other) noexcept;
  Buffer &operator=(Buffer &&Other) noexcept;

  VkBuffer Get() const { return m_Buffer; }
  VkDeviceSize size() const { return m_Size; }

  // Non-null only for host-visible allocations.
  void *GetMapped() const { return m_pMapped; }
  bool IsHostVisible() const { return m_pMapped != nullptr; }

  // Host access to mapped memory: a memcpy, wrapped in flush (Write) / invalidate (Read) when the
  // memory is not HOST_COHERENT.
  void Write(const void *pSrc, VkDeviceSize Bytes, VkDeviceSize Offset = 0);
  void Read(void *pDst, VkDeviceSize Bytes, VkDeviceSize Offset = 0) const;

  // Makes a range of the mapping host-visible for in-place reads; no-op on coherent memory.
  void InvalidateRange(VkDeviceSize Offset, VkDeviceSize Bytes) const;

  // True unless the memory type is HOST_VISIBLE without HOST_COHERENT.
  bool IsCoherent() const { return m_Coherent; }

  // True when the memory type is HOST_CACHED; zero-copy readback through the mapping needs this.
  bool IsHostCached() const { return m_HostCached; }

  // --- Record-only helpers: no submission, no allocation. ---

  // Records a copy of `Bytes` from `src` into this buffer.
  void RecordCopyFrom(VkCommandBuffer Cmd, const Buffer &Src, VkDeviceSize Bytes,
                      VkDeviceSize SrcOffset = 0, VkDeviceSize DstOffset = 0) const;

  // Records a copy of `Bytes` from this buffer into `dst`.
  void RecordCopyTo(VkCommandBuffer Cmd, const Buffer &Dst, VkDeviceSize Bytes,
                    VkDeviceSize SrcOffset = 0, VkDeviceSize DstOffset = 0) const;

  // Zero-fills the whole buffer, or a 4-byte-aligned sub-range.
  void FillZero(VkCommandBuffer Cmd) const;
  void FillZeroRange(VkCommandBuffer Cmd, VkDeviceSize Offset, VkDeviceSize Bytes) const;

 private:
  void Destroy();

  VkDevice m_Device = VK_NULL_HANDLE;
  VkBuffer m_Buffer = VK_NULL_HANDLE;
  VkDeviceMemory m_Memory = VK_NULL_HANDLE;
  VkDeviceSize m_Size = 0;
  void *m_pMapped = nullptr;
  bool m_Coherent = true;
  bool m_HostCached = false;
  VkDeviceSize m_NonCoherentAtomSize = 1;
};

}  // namespace vkat::vk
