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

  // Host staging for writes: HOST_VISIBLE | HOST_COHERENT.
  kHostVisible,

  // Host staging for reads: HOST_VISIBLE and preferably HOST_CACHED; not necessarily coherent
  // (Buffer::Read() invalidates when needed).
  kHostVisibleCached,

  // DEVICE_LOCAL and host-visible (unified memory or resizable BAR); falls back to DeviceLocal, so
  // callers must check IsHostVisible().
  kDeviceLocalMapped,

  // Host-visible memory the device writes through to (VK_AMD_device_coherent_memory), so the host
  // sees a write while the submission runs; needs GetCaps().HasDeviceCoherentMemory.
  kDeviceCoherentHost,
};

// A Vulkan buffer plus its memory allocation; host-visible allocations stay mapped for their
// lifetime.
class Buffer {
 public:
  Buffer() = default;

  // Creates a buffer and allocates its memory, mapping it when the kind is host visible. Throws DeviceError if a Vulkan
  // call fails or no memory type fits.
  // Ctx: the context whose device owns the buffer.
  // Size: size in bytes; raised to at least 4.
  // Usage: Vulkan buffer usage flags.
  // Kind: where the memory should live.
  // ConcurrentFamilies: with two or more entries, the buffer is shared between those queue families.
  Buffer(const Context &Ctx, VkDeviceSize Size, VkBufferUsageFlags Usage, MemoryKind Kind,
         const std::vector<uint32_t> &ConcurrentFamilies = {});

  // Returns a buffer backed by caller memory (VK_EXT_external_memory_host). Throws UnsupportedError if the memory
  // cannot be imported, DeviceError if a Vulkan call fails.
  // Ctx: the context whose device owns the buffer.
  // pMemory: a multiple of GetCaps().MinHostPointerAlignment; must outlive the buffer.
  // Size: size in bytes, a multiple of the same alignment.
  // Usage: Vulkan buffer usage flags.
  static Buffer ImportHostPointer(const Context &Ctx, void *pMemory, VkDeviceSize Size,
                                  VkBufferUsageFlags Usage);

  // Returns a buffer backed by a dma-buf. Throws UnsupportedError on Windows or when the dma-buf cannot be imported,
  // std::invalid_argument when the descriptor cannot be duplicated, DeviceError if a Vulkan call fails.
  // Ctx: the context whose device owns the buffer.
  // fd: the dma-buf descriptor; it is duplicated, so the caller keeps its own.
  // Size: size in bytes.
  // Usage: Vulkan buffer usage flags.
  static Buffer ImportDmaBuf(const Context &Ctx, int fd, VkDeviceSize Size,
                             VkBufferUsageFlags Usage);

  // Unmaps the memory and frees the buffer.
  ~Buffer();

  Buffer(const Buffer &) = delete;
  Buffer &operator=(const Buffer &) = delete;

  // Takes over the buffer of another object, leaving it empty.
  // Other: the source.
  Buffer(Buffer &&Other) noexcept;

  // Frees this buffer and takes over that of another object, leaving it empty.
  // Other: the source.
  Buffer &operator=(Buffer &&Other) noexcept;

  // Returns the Vulkan buffer handle.
  VkBuffer Get() const { return m_Buffer; }

  // Returns the size in bytes.
  VkDeviceSize size() const { return m_Size; }

  // Returns the mapping; non-null only for host-visible allocations.
  void *GetMapped() const { return m_pMapped; }

  // Returns true if the memory is mapped.
  bool IsHostVisible() const { return m_pMapped != nullptr; }

  // Copies into the mapped memory, then flushes when it is not HOST_COHERENT. Throws std::runtime_error if the buffer
  // is not host visible or the range is outside it.
  // pSrc: the bytes to copy.
  // Bytes: number of bytes.
  // Offset: byte offset into the buffer.
  void Write(const void *pSrc, VkDeviceSize Bytes, VkDeviceSize Offset = 0);

  // Copies out of the mapped memory, invalidating first when it is not HOST_COHERENT. Throws std::runtime_error if the
  // buffer is not host visible or the range is outside it.
  // pDst: receives the bytes.
  // Bytes: number of bytes.
  // Offset: byte offset into the buffer.
  void Read(void *pDst, VkDeviceSize Bytes, VkDeviceSize Offset = 0) const;

  // Makes a range of the mapping host-visible for in-place reads; does nothing on coherent memory. Throws
  // std::runtime_error if the buffer is not host visible or the range is outside it.
  // Offset: byte offset into the buffer.
  // Bytes: number of bytes.
  void InvalidateRange(VkDeviceSize Offset, VkDeviceSize Bytes) const;

  // Returns true unless the memory type is HOST_VISIBLE without HOST_COHERENT.
  bool IsCoherent() const { return m_Coherent; }

  // Returns true when the memory type is HOST_CACHED; zero-copy readback through the mapping needs this.
  bool IsHostCached() const { return m_HostCached; }

  // --- Record-only helpers: no submission, no allocation. ---

  // Records a copy from another buffer into this one; records nothing for 0 bytes.
  // Cmd: command buffer being recorded.
  // Src: the source buffer.
  // Bytes: number of bytes.
  // SrcOffset: byte offset in Src.
  // DstOffset: byte offset in this buffer.
  void RecordCopyFrom(VkCommandBuffer Cmd, const Buffer &Src, VkDeviceSize Bytes,
                      VkDeviceSize SrcOffset = 0, VkDeviceSize DstOffset = 0) const;

  // Records a copy from this buffer into another one; records nothing for 0 bytes.
  // Cmd: command buffer being recorded.
  // Dst: the destination buffer.
  // Bytes: number of bytes.
  // SrcOffset: byte offset in this buffer.
  // DstOffset: byte offset in Dst.
  void RecordCopyTo(VkCommandBuffer Cmd, const Buffer &Dst, VkDeviceSize Bytes,
                    VkDeviceSize SrcOffset = 0, VkDeviceSize DstOffset = 0) const;

  // Records a zero fill of the whole buffer.
  // Cmd: command buffer being recorded.
  void FillZero(VkCommandBuffer Cmd) const;

  // Records a zero fill of a sub-range, widened to 4-byte alignment and clipped to the buffer.
  // Cmd: command buffer being recorded.
  // Offset: byte offset of the range.
  // Bytes: length of the range in bytes; 0 records nothing.
  void FillZeroRange(VkCommandBuffer Cmd, VkDeviceSize Offset, VkDeviceSize Bytes) const;

 private:
  // Unmaps and frees the buffer and its memory, leaving the object empty.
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
