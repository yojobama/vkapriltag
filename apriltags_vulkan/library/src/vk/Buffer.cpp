#include "vkapriltag/vk/Buffer.h"
#include "vkapriltag/vk/ComputePipeline.h"
#include "vkapriltag/common/Errors.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <utility>

#ifndef _WIN32
#include <unistd.h>
#endif

namespace vkat::vk {

namespace {

struct MemoryRequest {
  VkMemoryPropertyFlags Required;
  VkMemoryPropertyFlags Preferred;
  bool Map;
};

// Returns the memory properties required and preferred for a kind, and whether to map it.
// Ctx: the context, for its capabilities.
// Kind: where the memory should live.
MemoryRequest RequestFor(const Context &Ctx, MemoryKind Kind) {
  switch (Kind) {
    case MemoryKind::kDeviceLocal:
      return {VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, false};
    case MemoryKind::kHostVisible:
      return {VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0, true};
    case MemoryKind::kHostVisibleCached:
      // COHERENT is not required; Read()/Write() flush/invalidate when the type is non-coherent.
      return {VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
              Ctx.GetCaps().HasHostCached
                  ? static_cast<VkMemoryPropertyFlags>(VK_MEMORY_PROPERTY_HOST_CACHED_BIT)
                  : static_cast<VkMemoryPropertyFlags>(0),
              true};
    case MemoryKind::kDeviceLocalMapped:
      return {VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                  VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
              0, true};
    case MemoryKind::kDeviceCoherentHost:
#ifdef VK_AMD_device_coherent_memory
      return {VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                  VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD,
              0, true};
#else
      return {VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0, true};
#endif
  }
  return {VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, false};
}

}  // namespace

Buffer::Buffer(const Context &Ctx, VkDeviceSize Size, VkBufferUsageFlags Usage, MemoryKind Kind,
               const std::vector<uint32_t> &ConcurrentFamilies)
    : m_Device(Ctx.GetDevice()), m_Size(std::max<VkDeviceSize>(Size, 4)) {
  // Releases whatever was created so far if a later step throws.
  struct Cleanup {
    Buffer *pSelf;
    ~Cleanup() {
      if (pSelf != nullptr) pSelf->Destroy();
    }
  } Guard{this};
  VkBufferCreateInfo BufferInfo{};
  BufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  BufferInfo.size = m_Size;
  BufferInfo.usage = Usage;
  BufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  if (ConcurrentFamilies.size() >= 2) {
    BufferInfo.sharingMode = VK_SHARING_MODE_CONCURRENT;
    BufferInfo.queueFamilyIndexCount = static_cast<uint32_t>(ConcurrentFamilies.size());
    BufferInfo.pQueueFamilyIndices = ConcurrentFamilies.data();
  }
  CheckVk(vkCreateBuffer(m_Device, &BufferInfo, nullptr, &m_Buffer), "vkCreateBuffer");

  VkMemoryRequirements MemReqs{};
  vkGetBufferMemoryRequirements(m_Device, m_Buffer, &MemReqs);

  MemoryRequest Request = RequestFor(Ctx, Kind);
  uint32_t TypeIndex =
      Ctx.FindMemoryType(MemReqs.memoryTypeBits, Request.Required, Request.Preferred);

  // Best-effort: falls back to plain device-local, and the caller stages via a host buffer.
  if (TypeIndex == UINT32_MAX &&
      Kind == MemoryKind::kDeviceLocalMapped) {
    Request = RequestFor(Ctx, MemoryKind::kDeviceLocal);
    TypeIndex = Ctx.FindMemoryType(MemReqs.memoryTypeBits, Request.Required, Request.Preferred);
  }
  if (TypeIndex == UINT32_MAX) {
    throw DeviceError("No Vulkan memory type satisfies this buffer's requirements");
  }

  VkMemoryAllocateInfo AllocInfo{};
  AllocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  AllocInfo.allocationSize = MemReqs.size;
  AllocInfo.memoryTypeIndex = TypeIndex;
  CheckVk(vkAllocateMemory(m_Device, &AllocInfo, nullptr, &m_Memory), "vkAllocateMemory");
  CheckVk(vkBindBufferMemory(m_Device, m_Buffer, m_Memory, 0), "vkBindBufferMemory");

  // Map once, for the buffer's whole lifetime.
  if (Request.Map) {
    CheckVk(vkMapMemory(m_Device, m_Memory, 0, VK_WHOLE_SIZE, 0, &m_pMapped), "vkMapMemory");
    m_Coherent = (Ctx.MemoryTypeFlags(TypeIndex) & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
    m_HostCached = (Ctx.MemoryTypeFlags(TypeIndex) & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0;
    m_NonCoherentAtomSize = Ctx.GetCaps().NonCoherentAtomSize;
  }
  Guard.pSelf = nullptr;
}

Buffer::~Buffer() { Destroy(); }

namespace {

// Returns a new buffer, without memory, that external memory can be bound to. Throws DeviceError on failure.
// Device: the logical device.
// Size: size in bytes.
// Usage: Vulkan buffer usage flags.
// HandleType: the kind of external memory.
VkBuffer CreateExternalBuffer(VkDevice Device, VkDeviceSize Size, VkBufferUsageFlags Usage,
                              VkExternalMemoryHandleTypeFlagBits HandleType) {
  VkExternalMemoryBufferCreateInfo External{};
  External.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
  External.handleTypes = HandleType;
  VkBufferCreateInfo Info{};
  Info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  Info.pNext = &External;
  Info.size = Size;
  Info.usage = Usage;
  Info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  VkBuffer NewBuffer = VK_NULL_HANDLE;
  CheckVk(vkCreateBuffer(Device, &Info, nullptr, &NewBuffer), "vkCreateBuffer (external)");
  return NewBuffer;
}

// Returns the index of the lowest set bit, or UINT32_MAX if none is set.
// Bits: the mask to search.
uint32_t LowestSetBit(uint32_t Bits) {
  for (uint32_t i = 0; i < 32; ++i) {
    if (Bits & (1u << i)) return i;
  }
  return UINT32_MAX;
}

}  // namespace

Buffer Buffer::ImportHostPointer(const Context &Ctx, void *pMemory, VkDeviceSize Size,
                                 VkBufferUsageFlags Usage) {
  Buffer b;
  b.m_Device = Ctx.GetDevice();
  b.m_Size = Size;
  b.m_Buffer = CreateExternalBuffer(b.m_Device, Size, Usage,
                                    VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT);
  VkMemoryRequirements Reqs{};
  vkGetBufferMemoryRequirements(b.m_Device, b.m_Buffer, &Reqs);
  const uint32_t Type = LowestSetBit(Reqs.memoryTypeBits & Ctx.HostPointerMemoryTypeBits(pMemory));
  if (Type == UINT32_MAX) throw UnsupportedError("No memory type can import this host pointer");

  VkImportMemoryHostPointerInfoEXT ImportInfo{};
  ImportInfo.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT;
  ImportInfo.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
  ImportInfo.pHostPointer = pMemory;
  VkMemoryAllocateInfo Alloc{};
  Alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  Alloc.pNext = &ImportInfo;
  Alloc.allocationSize = Size;
  Alloc.memoryTypeIndex = Type;
  CheckVk(vkAllocateMemory(b.m_Device, &Alloc, nullptr, &b.m_Memory), "vkAllocateMemory (host import)");
  CheckVk(vkBindBufferMemory(b.m_Device, b.m_Buffer, b.m_Memory, 0), "vkBindBufferMemory");
  return b;
}

Buffer Buffer::ImportDmaBuf(const Context &Ctx, int fd, VkDeviceSize Size,
                            VkBufferUsageFlags Usage) {
#ifdef _WIN32
  (void)Ctx; (void)fd; (void)Size; (void)Usage;
  throw UnsupportedError("dma-buf import is not available on Windows");
#else
  Buffer b;
  b.m_Device = Ctx.GetDevice();
  b.m_Size = Size;
  b.m_Buffer = CreateExternalBuffer(b.m_Device, Size, Usage,
                                    VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT);
  VkMemoryRequirements Reqs{};
  vkGetBufferMemoryRequirements(b.m_Device, b.m_Buffer, &Reqs);
  const uint32_t Type = LowestSetBit(Reqs.memoryTypeBits & Ctx.DmaBufMemoryTypeBits(fd));
  if (Type == UINT32_MAX) throw UnsupportedError("No memory type can import this dma-buf");

  const int OwnedFd = dup(fd);  // Vulkan takes ownership of the descriptor on success
  if (OwnedFd < 0) throw std::invalid_argument("dup() of the dma-buf descriptor failed");
  VkImportMemoryFdInfoKHR ImportInfo{};
  ImportInfo.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR;
  ImportInfo.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
  ImportInfo.fd = OwnedFd;
  VkMemoryDedicatedAllocateInfo Dedicated{};
  Dedicated.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
  Dedicated.buffer = b.m_Buffer;
  ImportInfo.pNext = &Dedicated;
  VkMemoryAllocateInfo Alloc{};
  Alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  Alloc.pNext = &ImportInfo;
  Alloc.allocationSize = Reqs.size;
  Alloc.memoryTypeIndex = Type;
  const VkResult r = vkAllocateMemory(b.m_Device, &Alloc, nullptr, &b.m_Memory);
  if (r != VK_SUCCESS) close(OwnedFd);
  CheckVk(r, "vkAllocateMemory (dma-buf import)");
  CheckVk(vkBindBufferMemory(b.m_Device, b.m_Buffer, b.m_Memory, 0), "vkBindBufferMemory");
  return b;
#endif
}

void Buffer::Destroy() {
  if (m_pMapped != nullptr && m_Memory != VK_NULL_HANDLE) {
    vkUnmapMemory(m_Device, m_Memory);
  }
  if (m_Buffer) vkDestroyBuffer(m_Device, m_Buffer, nullptr);
  if (m_Memory) vkFreeMemory(m_Device, m_Memory, nullptr);
  m_Buffer = VK_NULL_HANDLE;
  m_Memory = VK_NULL_HANDLE;
  m_pMapped = nullptr;
  m_Size = 0;
}

Buffer::Buffer(Buffer &&Other) noexcept
    : m_Device(Other.m_Device),
      m_Buffer(Other.m_Buffer),
      m_Memory(Other.m_Memory),
      m_Size(Other.m_Size),
      m_pMapped(Other.m_pMapped),
      m_Coherent(Other.m_Coherent),
      m_HostCached(Other.m_HostCached),
      m_NonCoherentAtomSize(Other.m_NonCoherentAtomSize) {
  Other.m_Buffer = VK_NULL_HANDLE;
  Other.m_Memory = VK_NULL_HANDLE;
  Other.m_pMapped = nullptr;
  Other.m_Size = 0;
}

Buffer &Buffer::operator=(Buffer &&Other) noexcept {
  if (this != &Other) {
    Destroy();
    m_Device = Other.m_Device;
    m_Buffer = Other.m_Buffer;
    m_Memory = Other.m_Memory;
    m_Size = Other.m_Size;
    m_pMapped = Other.m_pMapped;
    m_Coherent = Other.m_Coherent;
    m_HostCached = Other.m_HostCached;
    m_NonCoherentAtomSize = Other.m_NonCoherentAtomSize;
    Other.m_Buffer = VK_NULL_HANDLE;
    Other.m_Memory = VK_NULL_HANDLE;
    Other.m_pMapped = nullptr;
    Other.m_Size = 0;
  }
  return *this;
}

namespace {
// Returns the range to flush or invalidate, rounded outward to nonCoherentAtomSize. A range reaching the buffer's end
// takes VK_WHOLE_SIZE, since the rounded size may pass the end of the allocation.
// Memory: the allocation.
// Offset: first byte accessed.
// Bytes: number of bytes accessed.
// Atom: nonCoherentAtomSize.
// BufferSize: size of the buffer in bytes.
VkMappedMemoryRange AlignedRange(VkDeviceMemory Memory, VkDeviceSize Offset, VkDeviceSize Bytes,
                                 VkDeviceSize Atom, VkDeviceSize BufferSize) {
  const VkDeviceSize AlignedOffset = (Offset / Atom) * Atom;
  const VkDeviceSize End = std::min(Offset + Bytes, BufferSize);
  VkDeviceSize AlignedSize = ((End - AlignedOffset + Atom - 1) / Atom) * Atom;
  if (AlignedOffset + AlignedSize >= BufferSize) AlignedSize = VK_WHOLE_SIZE;

  VkMappedMemoryRange Range{};
  Range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
  Range.memory = Memory;
  Range.offset = AlignedOffset;
  Range.size = AlignedSize;
  return Range;
}
}  // namespace

void Buffer::Write(const void *pSrc, VkDeviceSize Bytes, VkDeviceSize Offset) {
  if (m_pMapped == nullptr) {
    throw std::runtime_error("Buffer::Write on a buffer that is not host visible");
  }
  if (Offset + Bytes > m_Size) {
    throw std::runtime_error("Buffer::Write out of range");
  }
  std::memcpy(static_cast<uint8_t *>(m_pMapped) + Offset, pSrc, static_cast<size_t>(Bytes));
  if (!m_Coherent && Bytes > 0) {
    VkMappedMemoryRange Range =
        AlignedRange(m_Memory, Offset, Bytes, m_NonCoherentAtomSize, m_Size);
    vkFlushMappedMemoryRanges(m_Device, 1, &Range);
  }
}

void Buffer::Read(void *pDst, VkDeviceSize Bytes, VkDeviceSize Offset) const {
  if (m_pMapped == nullptr) {
    throw std::runtime_error("Buffer::Read on a buffer that is not host visible");
  }
  if (Offset + Bytes > m_Size) {
    throw std::runtime_error("Buffer::Read out of range");
  }
  if (!m_Coherent && Bytes > 0) {
    VkMappedMemoryRange Range =
        AlignedRange(m_Memory, Offset, Bytes, m_NonCoherentAtomSize, m_Size);
    vkInvalidateMappedMemoryRanges(m_Device, 1, &Range);
  }
  std::memcpy(pDst, static_cast<const uint8_t *>(m_pMapped) + Offset, static_cast<size_t>(Bytes));
}

void Buffer::InvalidateRange(VkDeviceSize Offset, VkDeviceSize Bytes) const {
  // Read()'s invalidate without the copy; a no-op on coherent memory.
  if (m_pMapped == nullptr) {
    throw std::runtime_error("Buffer::InvalidateRange on a buffer that is not host visible");
  }
  if (Offset + Bytes > m_Size) {
    throw std::runtime_error("Buffer::InvalidateRange out of range");
  }
  if (!m_Coherent && Bytes > 0) {
    VkMappedMemoryRange Range =
        AlignedRange(m_Memory, Offset, Bytes, m_NonCoherentAtomSize, m_Size);
    vkInvalidateMappedMemoryRanges(m_Device, 1, &Range);
  }
}

void Buffer::RecordCopyFrom(VkCommandBuffer Cmd, const Buffer &Src, VkDeviceSize Bytes,
                            VkDeviceSize SrcOffset, VkDeviceSize DstOffset) const {
  if (Bytes == 0) return;
  VkBufferCopy Region{};
  Region.srcOffset = SrcOffset;
  Region.dstOffset = DstOffset;
  Region.size = Bytes;
  if (DispatchTrace::Active()) {
    DispatchTrace::Note("copy bytes=" + std::to_string(Bytes) + " src_offset=" + std::to_string(SrcOffset) +
                        " dst_offset=" + std::to_string(DstOffset));
  }
  vkCmdCopyBuffer(Cmd, Src.m_Buffer, m_Buffer, 1, &Region);
}

void Buffer::RecordCopyTo(VkCommandBuffer Cmd, const Buffer &Dst, VkDeviceSize Bytes,
                          VkDeviceSize SrcOffset, VkDeviceSize DstOffset) const {
  if (Bytes == 0) return;
  VkBufferCopy Region{};
  Region.srcOffset = SrcOffset;
  Region.dstOffset = DstOffset;
  Region.size = Bytes;
  if (DispatchTrace::Active()) {
    DispatchTrace::Note("copy bytes=" + std::to_string(Bytes) + " src_offset=" + std::to_string(SrcOffset) +
                        " dst_offset=" + std::to_string(DstOffset));
  }
  vkCmdCopyBuffer(Cmd, m_Buffer, Dst.m_Buffer, 1, &Region);
}

void Buffer::FillZero(VkCommandBuffer Cmd) const {
  if (DispatchTrace::Active()) DispatchTrace::Note("fill offset=0 bytes=" + std::to_string(m_Size));
  vkCmdFillBuffer(Cmd, m_Buffer, 0, m_Size, 0);
}

void Buffer::FillZeroRange(VkCommandBuffer Cmd, VkDeviceSize Offset, VkDeviceSize Bytes) const {
  if (Bytes == 0) return;
  // vkCmdFillBuffer needs a 4-byte aligned offset and size.
  const VkDeviceSize AlignedOffset = Offset & ~VkDeviceSize(3);
  VkDeviceSize AlignedBytes = (Bytes + (Offset - AlignedOffset) + 3) & ~VkDeviceSize(3);
  if (AlignedOffset >= m_Size) return;
  AlignedBytes = std::min(AlignedBytes, m_Size - AlignedOffset);
  if (AlignedBytes == 0) return;
  if (DispatchTrace::Active()) {
    DispatchTrace::Note("fill offset=" + std::to_string(AlignedOffset) + " bytes=" + std::to_string(AlignedBytes));
  }
  vkCmdFillBuffer(Cmd, m_Buffer, AlignedOffset, AlignedBytes, 0);
}

}  // namespace vkat::vk
