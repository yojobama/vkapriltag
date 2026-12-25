#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>
#include <vector>

namespace vkat::vk {

// Timestamp query pool for per-dispatch GPU profiling; a pool with count == 0 is inert. Reset()
// once per frame, WriteTimestamp() at each point of interest, ReadResults() after the last
// submission completes.
class QueryPool {
 public:
  QueryPool() = default;
  QueryPool(VkDevice Device, uint32_t Count);
  ~QueryPool();

  QueryPool(const QueryPool &) = delete;
  QueryPool &operator=(const QueryPool &) = delete;
  QueryPool(QueryPool &&Other) noexcept;
  QueryPool &operator=(QueryPool &&Other) noexcept;

  bool IsValid() const { return m_Pool != VK_NULL_HANDLE; }
  uint32_t GetCount() const { return m_Count; }

  // Resets every query to "unavailable"; no-op if !valid().
  void Reset(VkCommandBuffer Cmd) const;

  // Records a timestamp at `Index` once prior commands complete `Stage`; no-op if !valid() or
  // index >= count().
  void WriteTimestamp(VkCommandBuffer Cmd, uint32_t Index,
                      VkPipelineStageFlagBits Stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT) const;

  // One entry per query; `Available` is false (and `Ticks` 0) for queries not written this frame.
  struct Result {
    uint64_t Ticks = 0;
    bool Available = false;
  };
  std::vector<Result> ReadResults() const;

 private:
  void Destroy();

  VkDevice m_Device = VK_NULL_HANDLE;
  VkQueryPool m_Pool = VK_NULL_HANDLE;
  uint32_t m_Count = 0;
};

}  // namespace vkat::vk
