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

  // Creates a pool of timestamp queries.
  // Device: the logical device.
  // Count: number of queries; 0 makes an inert pool.
  QueryPool(VkDevice Device, uint32_t Count);

  // Destroys the pool.
  ~QueryPool();

  QueryPool(const QueryPool &) = delete;
  QueryPool &operator=(const QueryPool &) = delete;

  // Takes over the pool of another object, leaving it empty.
  // Other: the source.
  QueryPool(QueryPool &&Other) noexcept;

  // Destroys this pool and takes over that of another object.
  // Other: the source.
  QueryPool &operator=(QueryPool &&Other) noexcept;

  // Returns true if there is a Vulkan query pool.
  bool IsValid() const { return m_Pool != VK_NULL_HANDLE; }

  // Returns the number of queries.
  uint32_t GetCount() const { return m_Count; }

  // Records a reset of every query to "unavailable"; does nothing if !IsValid().
  // Cmd: command buffer being recorded.
  void Reset(VkCommandBuffer Cmd) const;

  // Records a timestamp once prior commands complete a stage; does nothing if !IsValid() or Index >= GetCount().
  // Cmd: command buffer being recorded.
  // Index: the query to write.
  // Stage: the pipeline stage to wait for.
  void WriteTimestamp(VkCommandBuffer Cmd, uint32_t Index,
                      VkPipelineStageFlagBits Stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT) const;

  // One entry per query; `Available` is false (and `Ticks` 0) for queries not written this frame.
  struct Result {
    uint64_t Ticks = 0;
    bool Available = false;
  };

  // Returns one entry per query, empty for an inert pool; call after the last submission completes.
  std::vector<Result> ReadResults() const;

 private:
  // Destroys the query pool, leaving the object inert.
  void Destroy();

  VkDevice m_Device = VK_NULL_HANDLE;
  VkQueryPool m_Pool = VK_NULL_HANDLE;
  uint32_t m_Count = 0;
};

}  // namespace vkat::vk
