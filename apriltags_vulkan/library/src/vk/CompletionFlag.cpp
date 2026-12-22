#include "vkapriltag/vk/CompletionFlag.h"

#include <atomic>

namespace apriltag_vulkan::vk {

CompletionFlag::CompletionFlag(const Context &ctx)
    : device_(ctx.device()), use_word_(ctx.caps().has_device_coherent_memory) {
  if (use_word_) {
    buffer_ = Buffer(ctx, 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, MemoryKind::DeviceCoherentHost);
  } else {
    VkEventCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_EVENT_CREATE_INFO;
    CheckVk(vkCreateEvent(device_, &info, nullptr, &event_), "vkCreateEvent");
  }
  Arm();
}

CompletionFlag::~CompletionFlag() {
  if (event_ != VK_NULL_HANDLE) vkDestroyEvent(device_, event_, nullptr);
}

void CompletionFlag::Arm() {
  if (!use_word_) {
    CheckVk(vkResetEvent(device_, event_), "vkResetEvent");
    return;
  }
  reinterpret_cast<std::atomic<uint32_t> *>(buffer_.mapped())->store(0, std::memory_order_release);
}

void CompletionFlag::RecordSet(VkCommandBuffer cmd) const {
  VkMemoryBarrier barrier{};
  barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
  if (!use_word_) {
    // The results are visible to the host before the event is set.
    barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &barrier, 0, nullptr, 0,
                         nullptr);
    vkCmdSetEvent(cmd, event_, VK_PIPELINE_STAGE_TRANSFER_BIT);
    return;
  }
  barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
  vkCmdFillBuffer(cmd, buffer_.get(), 0, 4, 1);
}

bool CompletionFlag::Wait(std::chrono::microseconds limit) const {
  const auto deadline = std::chrono::steady_clock::now() + limit;
  if (!use_word_) {
    do {
      const VkResult status = vkGetEventStatus(device_, event_);
      if (status == VK_EVENT_SET) return true;
      if (status != VK_EVENT_RESET) CheckVk(status, "vkGetEventStatus");
    } while (std::chrono::steady_clock::now() < deadline);
    return false;
  }
  const auto *word = reinterpret_cast<const std::atomic<uint32_t> *>(buffer_.mapped());
  do {
    if (word->load(std::memory_order_acquire) != 0) return true;
  } while (std::chrono::steady_clock::now() < deadline);
  return false;
}

}  // namespace apriltag_vulkan::vk
