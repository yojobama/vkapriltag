#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>
#include <mutex>
#include <string>

namespace vkat::vk {

// Persists a VkPipelineCache to disk, keyed by physical device, driver pipelineCacheUUID and
// shader corpus hash. A missing, unwritable or corrupt cache is never fatal.
class PipelineCache {
 public:
  PipelineCache() = default;

  // Hashes the .spv files in `ShaderDir` for the cache key; `Enabled` false makes this a no-op
  // wrapper with a null handle().
  PipelineCache(VkDevice Device, VkPhysicalDevice PhysicalDevice,
                const std::string &ShaderDir, bool Enabled, bool Verbose);

  // As above, for embedded shaders: the caller supplies the corpus digest.
  PipelineCache(VkDevice Device, VkPhysicalDevice PhysicalDevice, uint64_t ShaderCorpusHash,
                bool Enabled, bool Verbose);
  ~PipelineCache();

  PipelineCache(const PipelineCache &) = delete;
  PipelineCache &operator=(const PipelineCache &) = delete;
  PipelineCache(PipelineCache &&Other) noexcept;
  PipelineCache &operator=(PipelineCache &&Other) noexcept;

  // Pass to pipeline creation; VK_NULL_HANDLE when disabled.
  VkPipelineCache GetHandle() const { return m_Cache; }

  // Writes the cache to disk unless unchanged since the last load/save. Also called by the
  // destructor.
  void Save() const;

  // Flushes and destroys the VkPipelineCache; Context calls this before vkDestroyDevice().
  void ReleaseBeforeDeviceDestruction() {
    Save();
    Destroy();
  }

 private:
  void Destroy();
  std::string CacheFilePath(VkPhysicalDevice PhysicalDevice, uint64_t ShaderCorpusHash,
                            bool Verbose) const;

  VkDevice m_Device = VK_NULL_HANDLE;
  VkPipelineCache m_Cache = VK_NULL_HANDLE;
  std::string m_FilePath;
  bool m_Verbose = false;
  // FNV-1a of the payload last loaded or saved, used to skip redundant writes.
  mutable std::mutex m_SaveMutex;  // Save() may run on several threads sharing one Context
  mutable uint64_t m_LastSyncedHash = 0;
  mutable bool m_HasSyncedHash = false;
};

}  // namespace vkat::vk
