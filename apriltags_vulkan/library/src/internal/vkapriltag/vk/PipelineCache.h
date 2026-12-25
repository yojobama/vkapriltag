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

  // Creates the cache, loaded from disk when a valid file exists, keyed by a hash of the .spv files in a directory.
  // Throws DeviceError if Vulkan cannot create it.
  // Device: the logical device.
  // PhysicalDevice: its physical device.
  // ShaderDir: directory of the .spv files.
  // Enabled: false makes a wrapper with a null GetHandle().
  // Verbose: prints what happens to the cache to stderr.
  PipelineCache(VkDevice Device, VkPhysicalDevice PhysicalDevice,
                const std::string &ShaderDir, bool Enabled, bool Verbose);

  // As above, for embedded shaders: the caller supplies the corpus digest.
  // Device: the logical device.
  // PhysicalDevice: its physical device.
  // ShaderCorpusHash: digest of the shaders, part of the file name.
  // Enabled: false makes a wrapper with a null GetHandle().
  // Verbose: prints what happens to the cache to stderr.
  PipelineCache(VkDevice Device, VkPhysicalDevice PhysicalDevice, uint64_t ShaderCorpusHash,
                bool Enabled, bool Verbose);

  // Writes the cache to disk if changed and destroys it.
  ~PipelineCache();

  PipelineCache(const PipelineCache &) = delete;
  PipelineCache &operator=(const PipelineCache &) = delete;

  // Takes over the cache of another object, leaving it empty.
  // Other: the source.
  PipelineCache(PipelineCache &&Other) noexcept;

  // Saves and destroys this cache, then takes over that of another object.
  // Other: the source.
  PipelineCache &operator=(PipelineCache &&Other) noexcept;

  // Returns the cache to pass to pipeline creation; VK_NULL_HANDLE when disabled.
  VkPipelineCache GetHandle() const { return m_Cache; }

  // Writes the cache to disk unless unchanged since the last load or save; failures are not fatal.
  void Save() const;

  // Saves and destroys the VkPipelineCache; Context calls this before vkDestroyDevice().
  void ReleaseBeforeDeviceDestruction() {
    Save();
    Destroy();
  }

 private:
  // Destroys the VkPipelineCache without saving it.
  void Destroy();

  // Returns the cache file's path, creating its directory, or an empty string when there is no usable directory.
  // PhysicalDevice: its IDs and pipelineCacheUUID go into the file name.
  // ShaderCorpusHash: also part of the name.
  // Verbose: prints why caching is disabled to stderr.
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
