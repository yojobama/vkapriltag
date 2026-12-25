#pragma once

#include <vulkan/vulkan.h>

#include <chrono>

#include "vkapriltag/vk/Buffer.h"
#include "vkapriltag/vk/Context.h"

namespace vkat::vk {

// Something the last command of a submission sets, so the host can see the work is done without
// waiting for the fence to wake it: a word in VK_AMD_device_coherent_memory, whose writes the host
// sees while the submission is still running, or an event polled with vkGetEventStatus elsewhere.
class CompletionFlag {
 public:
  explicit CompletionFlag(const Context &Ctx);
  ~CompletionFlag();
  CompletionFlag(const CompletionFlag &) = delete;
  CompletionFlag &operator=(const CompletionFlag &) = delete;

  // Clears the flag; call before the submission that will set it.
  void Arm();

  // Records the command that sets the flag after every earlier command in `Cmd`.
  void RecordSet(VkCommandBuffer Cmd) const;

  // Polls the flag for up to `Limit`; true when it was set.
  bool Wait(std::chrono::microseconds Limit) const;

 private:
  VkDevice m_Device;
  bool m_UseWord;
  Buffer m_Buffer;
  VkEvent m_Event = VK_NULL_HANDLE;
};

}  // namespace vkat::vk
