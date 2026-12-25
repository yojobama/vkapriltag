#include "vkapriltag/vk/CompletionFlag.h"

#include <atomic>

namespace vkat::vk {

CompletionFlag::CompletionFlag(const Context &Ctx)
    : m_Device(Ctx.GetDevice()), m_UseWord(Ctx.GetCaps().HasDeviceCoherentMemory) {
  if (m_UseWord) {
    m_Buffer = Buffer(Ctx, 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, MemoryKind::kDeviceCoherentHost);
  } else {
    VkEventCreateInfo Info{};
    Info.sType = VK_STRUCTURE_TYPE_EVENT_CREATE_INFO;
    CheckVk(vkCreateEvent(m_Device, &Info, nullptr, &m_Event), "vkCreateEvent");
  }
  Arm();
}

CompletionFlag::~CompletionFlag() {
  if (m_Event != VK_NULL_HANDLE) vkDestroyEvent(m_Device, m_Event, nullptr);
}

void CompletionFlag::Arm() {
  if (!m_UseWord) {
    CheckVk(vkResetEvent(m_Device, m_Event), "vkResetEvent");
    return;
  }
  reinterpret_cast<std::atomic<uint32_t> *>(m_Buffer.GetMapped())->store(0, std::memory_order_release);
}

void CompletionFlag::RecordSet(VkCommandBuffer Cmd) const {
  VkMemoryBarrier Barrier{};
  Barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  Barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
  if (!m_UseWord) {
    // The results are visible to the host before the event is set.
    Barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(Cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &Barrier, 0, nullptr, 0,
                         nullptr);
    vkCmdSetEvent(Cmd, m_Event, VK_PIPELINE_STAGE_TRANSFER_BIT);
    return;
  }
  Barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  vkCmdPipelineBarrier(Cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &Barrier, 0, nullptr, 0, nullptr);
  vkCmdFillBuffer(Cmd, m_Buffer.Get(), 0, 4, 1);
}

bool CompletionFlag::Wait(std::chrono::microseconds Limit) const {
  const auto Deadline = std::chrono::steady_clock::now() + Limit;
  if (!m_UseWord) {
    do {
      const VkResult EventStatus = vkGetEventStatus(m_Device, m_Event);
      if (EventStatus == VK_EVENT_SET) return true;
      if (EventStatus != VK_EVENT_RESET) CheckVk(EventStatus, "vkGetEventStatus");
    } while (std::chrono::steady_clock::now() < Deadline);
    return false;
  }
  const auto *pWord = reinterpret_cast<const std::atomic<uint32_t> *>(m_Buffer.GetMapped());
  do {
    if (pWord->load(std::memory_order_acquire) != 0) return true;
  } while (std::chrono::steady_clock::now() < Deadline);
  return false;
}

}  // namespace vkat::vk
