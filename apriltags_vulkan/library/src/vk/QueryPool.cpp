#include "vkapriltag/vk/QueryPool.h"

#include <utility>

namespace vkat::vk {

QueryPool::QueryPool(VkDevice Device, uint32_t Count) : m_Device(Device), m_Count(Count) {
  if (m_Count == 0) return;

  VkQueryPoolCreateInfo Info{};
  Info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
  Info.queryType = VK_QUERY_TYPE_TIMESTAMP;
  Info.queryCount = m_Count;
  vkCreateQueryPool(m_Device, &Info, nullptr, &m_Pool);
}

QueryPool::~QueryPool() { Destroy(); }

void QueryPool::Destroy() {
  if (m_Pool != VK_NULL_HANDLE) vkDestroyQueryPool(m_Device, m_Pool, nullptr);
  m_Pool = VK_NULL_HANDLE;
  m_Count = 0;
}

QueryPool::QueryPool(QueryPool &&Other) noexcept
    : m_Device(Other.m_Device), m_Pool(Other.m_Pool), m_Count(Other.m_Count) {
  Other.m_Pool = VK_NULL_HANDLE;
  Other.m_Count = 0;
}

QueryPool &QueryPool::operator=(QueryPool &&Other) noexcept {
  if (this != &Other) {
    Destroy();
    m_Device = Other.m_Device;
    m_Pool = Other.m_Pool;
    m_Count = Other.m_Count;
    Other.m_Pool = VK_NULL_HANDLE;
    Other.m_Count = 0;
  }
  return *this;
}

void QueryPool::Reset(VkCommandBuffer Cmd) const {
  if (m_Pool == VK_NULL_HANDLE) return;
  vkCmdResetQueryPool(Cmd, m_Pool, 0, m_Count);
}

void QueryPool::WriteTimestamp(VkCommandBuffer Cmd, uint32_t Index,
                               VkPipelineStageFlagBits Stage) const {
  if (m_Pool == VK_NULL_HANDLE || Index >= m_Count) return;
  vkCmdWriteTimestamp(Cmd, Stage, m_Pool, Index);
}

std::vector<QueryPool::Result> QueryPool::ReadResults() const {
  if (m_Pool == VK_NULL_HANDLE) return {};

  // Two 64-bit words per query (value, availability), so unwritten queries report as unavailable.
  std::vector<uint64_t> Raw(static_cast<size_t>(m_Count) * 2, 0);
  vkGetQueryPoolResults(m_Device, m_Pool, 0, m_Count, Raw.size() * sizeof(uint64_t), Raw.data(),
                        2 * sizeof(uint64_t),
                        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);

  std::vector<Result> Out(m_Count);
  for (uint32_t i = 0; i < m_Count; ++i) {
    Out[i].Ticks = Raw[2 * i];
    Out[i].Available = Raw[2 * i + 1] != 0;
  }
  return Out;
}

}  // namespace vkat::vk
