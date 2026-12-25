#include "vkapriltag/vk/PipelineCache.h"

#include "vkapriltag/common/Options.h"
#include "vkapriltag/vk/Context.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace vkat::vk {

namespace {

namespace fs = std::filesystem;

// Returns the 64-bit FNV-1a hash of some bytes.
// pData: the bytes.
// Size: number of bytes.
// Seed: the starting value; a previous result continues that hash.
uint64_t Fnv1a(const void *pData, size_t Size, uint64_t Seed = 14695981039346656037ull) {
  const uint8_t *p = static_cast<const uint8_t *>(pData);
  uint64_t h = Seed;
  for (size_t i = 0; i < Size; ++i) {
    h ^= p[i];
    h *= 1099511628211ull;
  }
  return h;
}

// Returns a value as 8 hex digits.
// v: the value.
std::string HexU32(uint32_t v) {
  std::ostringstream os;
  os.width(8);
  os.fill('0');
  os << std::hex << v;
  return os.str();
}

// Returns bytes as hex, two digits each.
// pData: the bytes.
// Size: number of bytes.
std::string HexBytes(const uint8_t *pData, size_t Size) {
  std::ostringstream os;
  os << std::hex;
  for (size_t i = 0; i < Size; ++i) {
    os.width(2);
    os.fill('0');
    os << static_cast<unsigned>(pData[i]);
  }
  return os.str();
}

// Returns a hash of the .spv files in a directory, so that a shader rebuild lands on a different cache file.
// ShaderDir: the directory.
uint64_t HashShaderDir(const std::string &ShaderDir) {
  std::vector<fs::path> Files;
  std::error_code ec;
  for (const auto &Entry : fs::directory_iterator(ShaderDir, ec)) {
    if (Entry.is_regular_file() && Entry.path().extension() == ".spv") {
      Files.push_back(Entry.path());
    }
  }
  std::sort(Files.begin(), Files.end());

  uint64_t h = 14695981039346656037ull;
  for (const auto &Path : Files) {
    std::ifstream File(Path, std::ios::binary);
    if (!File.is_open()) continue;
    std::vector<char> Buffer((std::istreambuf_iterator<char>(File)), std::istreambuf_iterator<char>());
    h = Fnv1a(Buffer.data(), Buffer.size(), h);
  }
  return h;
}

// Returns the cache directory: APRILTAG_VK_CACHE_DIR, then platform conventions; empty disables caching.
std::string CacheDirectory() {
  const Options Env = Options::Current();
  if (const auto OverrideDir = Env.String("APRILTAG_VK_CACHE_DIR")) {
    if (!OverrideDir->empty()) return *OverrideDir;
  }
#ifdef _WIN32
  if (const auto LocalAppdata = Env.String("LOCALAPPDATA")) {
    if (!LocalAppdata->empty()) return *LocalAppdata + "\\vkapriltag";
  }
#else
  if (const auto XdgCache = Env.String("XDG_CACHE_HOME")) {
    if (!XdgCache->empty()) return *XdgCache + "/vkapriltag";
  }
  if (const auto Home = Env.String("HOME")) {
    if (!Home->empty()) return *Home + "/.cache/vkapriltag";
  }
#endif
  return "";
}

// A larger blob is treated as corrupt.
constexpr size_t kMaxCacheFileBytes = 16u * 1024 * 1024;

// Framing around the driver's blob: an 8-byte FNV-1a of the payload, to detect a truncated write.
// The driver's VkPipelineCacheHeaderVersionOne is validated separately.
constexpr size_t kOurHeaderBytes = sizeof(uint64_t);

// Returns the driver's data from a cache file, or nothing if the file is missing, too large, corrupt or for another
// device.
// FilePath: the cache file.
// PhysicalDevice: the device the data must match.
// Verbose: prints why a file was rejected to stderr.
std::vector<uint8_t> LoadValidated(const std::string &FilePath, VkPhysicalDevice PhysicalDevice,
                                   bool Verbose) {
  std::ifstream File(FilePath, std::ios::binary | std::ios::ate);
  if (!File.is_open()) return {};

  const std::streamsize Size = File.tellg();
  if (Size <= static_cast<std::streamsize>(kOurHeaderBytes) ||
      Size > static_cast<std::streamsize>(kMaxCacheFileBytes)) {
    return {};
  }
  File.seekg(0);
  std::vector<uint8_t> Raw(static_cast<size_t>(Size));
  File.read(reinterpret_cast<char *>(Raw.data()), Size);
  if (!File) return {};

  uint64_t StoredHash = 0;
  std::memcpy(&StoredHash, Raw.data(), sizeof(StoredHash));
  std::vector<uint8_t> Payload(Raw.begin() + kOurHeaderBytes, Raw.end());
  if (Fnv1a(Payload.data(), Payload.size()) != StoredHash) {
    if (Verbose) {
      std::cerr << "apriltag_vulkan: pipeline cache " << FilePath
                << " failed checksum validation; ignoring." << std::endl;
    }
    return {};
  }

  if (Payload.size() < sizeof(VkPipelineCacheHeaderVersionOne)) return {};
  VkPipelineCacheHeaderVersionOne Header{};
  std::memcpy(&Header, Payload.data(), sizeof(Header));

  VkPhysicalDeviceProperties Props{};
  vkGetPhysicalDeviceProperties(PhysicalDevice, &Props);

  if (Header.headerVersion != VK_PIPELINE_CACHE_HEADER_VERSION_ONE ||
      Header.vendorID != Props.vendorID || Header.deviceID != Props.deviceID ||
      std::memcmp(Header.pipelineCacheUUID, Props.pipelineCacheUUID, VK_UUID_SIZE) != 0) {
    if (Verbose) {
      std::cerr << "apriltag_vulkan: pipeline cache " << FilePath
                << " does not match the selected device; ignoring." << std::endl;
    }
    return {};
  }

  return Payload;
}

}  // namespace

std::string PipelineCache::CacheFilePath(VkPhysicalDevice PhysicalDevice,
                                         uint64_t ShaderCorpusHash, bool Verbose) const {
  const std::string Dir = CacheDirectory();
  if (Dir.empty()) {
    if (Verbose) {
      std::cerr << "apriltag_vulkan: no writable cache directory found "
                   "(set APRILTAG_VK_CACHE_DIR to enable pipeline caching); disabled."
                << std::endl;
    }
    return "";
  }
  std::error_code ec;
  fs::create_directories(Dir, ec);
  if (ec) {
    if (Verbose) {
      std::cerr << "apriltag_vulkan: could not create pipeline cache directory " << Dir << ": "
                << ec.message() << "; disabled." << std::endl;
    }
    return "";
  }

  VkPhysicalDeviceProperties Props{};
  vkGetPhysicalDeviceProperties(PhysicalDevice, &Props);

  std::ostringstream Name;
  Name << "vkapriltag-" << HexU32(Props.vendorID) << "-" << HexU32(Props.deviceID) << "-"
       << HexBytes(Props.pipelineCacheUUID, VK_UUID_SIZE) << "-" << std::hex << ShaderCorpusHash
       << ".vkpc";

  return (fs::path(Dir) / Name.str()).string();
}

PipelineCache::PipelineCache(VkDevice Device, VkPhysicalDevice PhysicalDevice,
                             const std::string &ShaderDir, bool Enabled, bool Verbose)
    // Skip the directory scan when caching is off; the hash only names the cache file.
    : PipelineCache(Device, PhysicalDevice, Enabled ? HashShaderDir(ShaderDir) : 0, Enabled,
                    Verbose) {}

PipelineCache::PipelineCache(VkDevice Device, VkPhysicalDevice PhysicalDevice,
                             uint64_t ShaderCorpusHash, bool Enabled, bool Verbose)
    : m_Device(Device), m_Verbose(Verbose) {
  if (!Enabled) return;

  m_FilePath = CacheFilePath(PhysicalDevice, ShaderCorpusHash, Verbose);

  std::vector<uint8_t> InitialData;
  if (!m_FilePath.empty()) {
    InitialData = LoadValidated(m_FilePath, PhysicalDevice, Verbose);
  }

  VkPipelineCacheCreateInfo CreateInfo{};
  CreateInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
  if (!InitialData.empty()) {
    CreateInfo.initialDataSize = InitialData.size();
    CreateInfo.pInitialData = InitialData.data();
  }

  VkResult Result = vkCreatePipelineCache(m_Device, &CreateInfo, nullptr, &m_Cache);
  if (Result != VK_SUCCESS && !InitialData.empty()) {
    // A blob the driver still refuses falls back to an empty cache.
    if (Verbose) {
      std::cerr << "apriltag_vulkan: driver rejected pipeline cache data from " << m_FilePath
                << "; starting with an empty cache." << std::endl;
    }
    CreateInfo.initialDataSize = 0;
    CreateInfo.pInitialData = nullptr;
    Result = vkCreatePipelineCache(m_Device, &CreateInfo, nullptr, &m_Cache);
    InitialData.clear();
  }
  CheckVk(Result, "vkCreatePipelineCache");

  if (!InitialData.empty()) {
    m_LastSyncedHash = Fnv1a(InitialData.data(), InitialData.size());
    m_HasSyncedHash = true;
    if (Verbose) {
      std::cerr << "apriltag_vulkan: loaded pipeline cache from " << m_FilePath << " ("
                << InitialData.size() << " bytes)." << std::endl;
    }
  } else if (Verbose && !m_FilePath.empty()) {
    std::cerr << "apriltag_vulkan: starting a fresh pipeline cache at " << m_FilePath << "."
              << std::endl;
  }
}

PipelineCache::~PipelineCache() {
  Save();
  Destroy();
}

void PipelineCache::Destroy() {
  if (m_Cache) vkDestroyPipelineCache(m_Device, m_Cache, nullptr);
  m_Cache = VK_NULL_HANDLE;
}

PipelineCache::PipelineCache(PipelineCache &&Other) noexcept
    : m_Device(Other.m_Device),
      m_Cache(Other.m_Cache),
      m_FilePath(std::move(Other.m_FilePath)),
      m_Verbose(Other.m_Verbose),
      m_LastSyncedHash(Other.m_LastSyncedHash),
      m_HasSyncedHash(Other.m_HasSyncedHash) {
  Other.m_Cache = VK_NULL_HANDLE;
  Other.m_FilePath.clear();
}

PipelineCache &PipelineCache::operator=(PipelineCache &&Other) noexcept {
  if (this != &Other) {
    Save();
    Destroy();
    m_Device = Other.m_Device;
    m_Cache = Other.m_Cache;
    m_FilePath = std::move(Other.m_FilePath);
    m_Verbose = Other.m_Verbose;
    m_LastSyncedHash = Other.m_LastSyncedHash;
    m_HasSyncedHash = Other.m_HasSyncedHash;
    Other.m_Cache = VK_NULL_HANDLE;
    Other.m_FilePath.clear();
  }
  return *this;
}

void PipelineCache::Save() const {
  if (m_Cache == VK_NULL_HANDLE || m_FilePath.empty()) return;
  std::lock_guard<std::mutex> Lock(m_SaveMutex);

  size_t DataSize = 0;
  if (vkGetPipelineCacheData(m_Device, m_Cache, &DataSize, nullptr) != VK_SUCCESS ||
      DataSize == 0) {
    return;
  }
  std::vector<uint8_t> Data(DataSize);
  if (vkGetPipelineCacheData(m_Device, m_Cache, &DataSize, Data.data()) != VK_SUCCESS) {
    return;
  }
  Data.resize(DataSize);

  const uint64_t Hash = Fnv1a(Data.data(), Data.size());
  if (m_HasSyncedHash && Hash == m_LastSyncedHash) {
    // Nothing new since the last load/save.
    return;
  }
  if (Data.size() > kMaxCacheFileBytes) {
    if (m_Verbose) {
      std::cerr << "apriltag_vulkan: pipeline cache grew to " << Data.size()
                << " bytes, above the " << kMaxCacheFileBytes << "-byte sanity cap; not writing."
                << std::endl;
    }
    return;
  }

#ifdef _WIN32
  const unsigned long Pid = GetCurrentProcessId();
#else
  const long Pid = static_cast<long>(getpid());
#endif
  // Unique per save, as several Contexts in one process may share the file.
  static std::atomic<uint64_t> s_SaveCount{0};
  const std::string TmpPath =
      m_FilePath + ".tmp." + std::to_string(Pid) + "." + std::to_string(s_SaveCount++);

  {
    std::ofstream Out(TmpPath, std::ios::binary | std::ios::trunc);
    if (!Out.is_open()) {
      if (m_Verbose) {
        std::cerr << "apriltag_vulkan: could not write pipeline cache to " << TmpPath
                  << std::endl;
      }
      return;
    }
    Out.write(reinterpret_cast<const char *>(&Hash), sizeof(Hash));
    Out.write(reinterpret_cast<const char *>(Data.data()), static_cast<std::streamsize>(Data.size()));
  }

  std::error_code ec;
  fs::rename(TmpPath, m_FilePath, ec);
  if (ec) {
    if (m_Verbose) {
      std::cerr << "apriltag_vulkan: could not replace pipeline cache " << m_FilePath << ": "
                << ec.message() << std::endl;
    }
    fs::remove(TmpPath, ec);
    return;
  }

  m_LastSyncedHash = Hash;
  m_HasSyncedHash = true;
  if (m_Verbose) {
    std::cerr << "apriltag_vulkan: saved pipeline cache to " << m_FilePath << " (" << Data.size()
              << " bytes)." << std::endl;
  }
}

}  // namespace vkat::vk
