#include "vkapriltag/vk/Context.h"
#include "vkapriltag/vk/ComputePipeline.h"

#include "vkapriltag/vk/CompletionFlag.h"
#include "vkapriltag/vk/EmbeddedShaders.h"
#include "vkapriltag/common/Errors.h"
#include "vkapriltag/common/Options.h"

#include <algorithm>
#include <cerrno>
#include <climits>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <vector>

#ifndef SHADER_DIR
#define SHADER_DIR "shaders"
#endif

namespace vkat::vk {

namespace {

// Returns the name of a result code, or "VK_ERROR_<other>" for one not listed.
// r: the result code.
const char *VkResultName(VkResult r) {
  switch (r) {
    case VK_SUCCESS: return "VK_SUCCESS";
    case VK_NOT_READY: return "VK_NOT_READY";
    case VK_TIMEOUT: return "VK_TIMEOUT";
    case VK_ERROR_OUT_OF_HOST_MEMORY: return "VK_ERROR_OUT_OF_HOST_MEMORY";
    case VK_ERROR_OUT_OF_DEVICE_MEMORY: return "VK_ERROR_OUT_OF_DEVICE_MEMORY";
    case VK_ERROR_INITIALIZATION_FAILED: return "VK_ERROR_INITIALIZATION_FAILED";
    case VK_ERROR_DEVICE_LOST: return "VK_ERROR_DEVICE_LOST";
    case VK_ERROR_MEMORY_MAP_FAILED: return "VK_ERROR_MEMORY_MAP_FAILED";
    case VK_ERROR_LAYER_NOT_PRESENT: return "VK_ERROR_LAYER_NOT_PRESENT";
    case VK_ERROR_EXTENSION_NOT_PRESENT: return "VK_ERROR_EXTENSION_NOT_PRESENT";
    case VK_ERROR_FEATURE_NOT_PRESENT: return "VK_ERROR_FEATURE_NOT_PRESENT";
    case VK_ERROR_INCOMPATIBLE_DRIVER: return "VK_ERROR_INCOMPATIBLE_DRIVER";
    case VK_ERROR_FORMAT_NOT_SUPPORTED: return "VK_ERROR_FORMAT_NOT_SUPPORTED";
    case VK_ERROR_FRAGMENTED_POOL: return "VK_ERROR_FRAGMENTED_POOL";
    case VK_ERROR_OUT_OF_POOL_MEMORY: return "VK_ERROR_OUT_OF_POOL_MEMORY";
    default: return "VK_ERROR_<other>";
  }
}

// Returns a readable name for a device type.
// t: the device type.
const char *DeviceTypeName(VkPhysicalDeviceType t) {
  switch (t) {
    case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return "integrated GPU";
    case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return "discrete GPU";
    case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: return "virtual GPU";
    case VK_PHYSICAL_DEVICE_TYPE_CPU: return "CPU (software)";
    default: return "other";
  }
}

// Returns true if the device lists an extension (extensions must be requested at vkCreateDevice even if promoted to
// core in a later version).
// PhysicalDevice: the device.
// pExtensionName: the extension's name.
bool DeviceHasExtension(VkPhysicalDevice PhysicalDevice, const char *pExtensionName) {
  uint32_t Count = 0;
  vkEnumerateDeviceExtensionProperties(PhysicalDevice, nullptr, &Count, nullptr);
  std::vector<VkExtensionProperties> Extensions(Count);
  vkEnumerateDeviceExtensionProperties(PhysicalDevice, nullptr, &Count, Extensions.data());
  for (const auto &Ext : Extensions) {
    if (std::strcmp(Ext.extensionName, pExtensionName) == 0) return true;
  }
  return false;
}

// Returns true if the device has VK_KHR_8bit_storage with storageBuffer8BitAccess and VK_KHR_shader_float16_int8 with
// shaderInt8; the _u8 shaders use both.
// PhysicalDevice: the device.
bool Supports8BitStorage(VkPhysicalDevice PhysicalDevice) {
  if (!DeviceHasExtension(PhysicalDevice, "VK_KHR_8bit_storage") ||
      !DeviceHasExtension(PhysicalDevice, "VK_KHR_shader_float16_int8")) {
    return false;
  }

  VkPhysicalDeviceShaderFloat16Int8FeaturesKHR Int8{};
  Int8.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES_KHR;

  VkPhysicalDevice8BitStorageFeaturesKHR Storage8bit{};
  Storage8bit.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES_KHR;
  Storage8bit.pNext = &Int8;

  VkPhysicalDeviceFeatures2 Features2{};
  Features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
  Features2.pNext = &Storage8bit;

  vkGetPhysicalDeviceFeatures2(PhysicalDevice, &Features2);
  return Storage8bit.storageBuffer8BitAccess == VK_TRUE && Int8.shaderInt8 == VK_TRUE;
}

// Returns true if the device supports 64-bit atomics on storage buffers: the extension, shaderBufferInt64Atomics and
// the core shaderInt64 feature.
// PhysicalDevice: the device.
bool SupportsInt64Atomics(VkPhysicalDevice PhysicalDevice) {
  if (!DeviceHasExtension(PhysicalDevice, "VK_KHR_shader_atomic_int64")) return false;

  VkPhysicalDeviceShaderAtomicInt64FeaturesKHR Atomic64{};
  Atomic64.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES_KHR;

  VkPhysicalDeviceFeatures2 Features2{};
  Features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
  Features2.pNext = &Atomic64;

  vkGetPhysicalDeviceFeatures2(PhysicalDevice, &Features2);
  return Atomic64.shaderBufferInt64Atomics == VK_TRUE &&
         Features2.features.shaderInt64 == VK_TRUE;
}

// Returns true if the device has VK_EXT_conditional_rendering and its conditionalRendering feature.
// PhysicalDevice: the device.
bool SupportsConditionalRendering(VkPhysicalDevice PhysicalDevice) {
  if (!DeviceHasExtension(PhysicalDevice, "VK_EXT_conditional_rendering")) return false;

  VkPhysicalDeviceConditionalRenderingFeaturesEXT Conditional{};
  Conditional.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONDITIONAL_RENDERING_FEATURES_EXT;

  VkPhysicalDeviceFeatures2 Features2{};
  Features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
  Features2.pNext = &Conditional;

  vkGetPhysicalDeviceFeatures2(PhysicalDevice, &Features2);
  return Conditional.conditionalRendering == VK_TRUE;
}

// Returns the largest power of two <= v, or 1 for 0.
// v: the upper bound.
uint32_t FloorPow2(uint32_t v) {
  uint32_t r = 1;
  while ((r << 1) != 0 && (r << 1) <= v) r <<= 1;
  return r;
}

// Returns the rank of a device type, higher being better; a software implementation never outranks real hardware.
// t: the device type.
int ScoreDeviceType(VkPhysicalDeviceType t) {
  switch (t) {
    case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return 4;
    case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return 3;
    case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: return 2;
    case VK_PHYSICAL_DEVICE_TYPE_CPU: return 1;
    default: return 1;
  }
}

// Returns true if the device has a compute queue family.
// Dev: the device.
bool HasComputeQueue(VkPhysicalDevice Dev) {
  uint32_t n = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(Dev, &n, nullptr);
  std::vector<VkQueueFamilyProperties> Qfs(n);
  vkGetPhysicalDeviceQueueFamilyProperties(Dev, &n, Qfs.data());
  for (const auto &qf : Qfs) {
    if (qf.queueFlags & VK_QUEUE_COMPUTE_BIT) return true;
  }
  return false;
}

}  // namespace

void CheckVk(VkResult Result, const char *pWhat) {
  if (Result != VK_SUCCESS) {
    throw DeviceError(std::string(pWhat) + " failed: " + VkResultName(Result) + " (" +
                             std::to_string(static_cast<int>(Result)) + ")");
  }
}

namespace {

// Returns a pipeline cache keyed by the embedded shaders' digest, or by the files in SHADER_DIR when none are embedded.
// Device: the logical device.
// PhysicalDevice: its physical device.
// Enabled: false gives a null cache.
// Verbose: prints what happens to the cache to stderr.
PipelineCache MakePipelineCache(VkDevice Device, VkPhysicalDevice PhysicalDevice, bool Enabled,
                                bool Verbose) {
  if (HasEmbeddedShaders()) {
    return PipelineCache(Device, PhysicalDevice, EmbeddedShaderCorpusHash(), Enabled, Verbose);
  }
  return PipelineCache(Device, PhysicalDevice, std::string(SHADER_DIR), Enabled, Verbose);
}

}  // namespace

Context::Context(const ContextOptions &ContextSettings) { Init(ContextSettings, nullptr); }

Context::Context(const std::string &DeviceName, const ContextOptions &ContextSettings) {
  Init(ContextSettings, &DeviceName);
}

void Context::Init(const ContextOptions &OptionsIn, const std::string *pDeviceName) {
  // Releases whatever was created so far if a later step throws.
  struct Cleanup {
    Context *pSelf;
    ~Cleanup() {
      if (pSelf != nullptr) pSelf->Destroy();
    }
  } Guard{this};
  ContextOptions ContextSettings = OptionsIn;
  // Environment variables and overrides, so the same binary can be retargeted at runtime.
  WarnIgnoredEnvironmentVariables();
  const Options Env = Options::Current();
  if (Env.Flag("APRILTAG_VK_ALLOW_CPU")) ContextSettings.AllowCpuDevice = true;
  if (Env.Flag("APRILTAG_VK_VALIDATION")) ContextSettings.EnableValidation = true;
  if (const auto v = Env.StrictInt("APRILTAG_VK_DEVICE")) ContextSettings.DeviceIndex = *v;
  if (const auto v = Env.StrictInt("wg"); v && *v > 0) {
    ContextSettings.WorkgroupSizeOverride = static_cast<uint32_t>(*v);
  }
  if (const auto v = Env.WxH("wg2d")) {
    ContextSettings.WorkgroupSize2dX = v->first;
    ContextSettings.WorkgroupSize2dY = v->second;
  }
  if (Env.Flag("force_no_8bit")) ContextSettings.ForceNo8bitStorage = true;
  if (Env.Flag("force_no_subgroup")) ContextSettings.ForceNoSubgroup = true;
  if (Env.Flag("force_no_int64_atomic")) ContextSettings.ForceNoInt64Atomics = true;
  if (Env.Flag("force_no_conditional_rendering")) {
    ContextSettings.ForceNoConditionalRendering = true;
  }
  if (const auto v = Env.StrictInt("max_invocations"); v && *v > 0) {
    ContextSettings.MaxInvocationsOverride = static_cast<uint32_t>(*v);
  }
  if (Env.Has("APRILTAG_VK_PIPELINE_CACHE") && !Env.Flag("APRILTAG_VK_PIPELINE_CACHE")) {
    ContextSettings.UsePipelineCache = false;
  }

  CreateInstance(ContextSettings);
  SelectPhysicalDevice(ContextSettings, pDeviceName);
  CreateLogicalDevice(ContextSettings);
  QueryCaps(ContextSettings);
  m_PipelineCache = MakePipelineCache(m_Device, m_PhysicalDevice, ContextSettings.UsePipelineCache,
                                     ContextSettings.Verbose);
  CreateCommandResources();

  if (ContextSettings.Verbose) {
    std::cerr << DescribeDevice() << std::endl;
  }
  Guard.pSelf = nullptr;
}

Context::~Context() { Destroy(); }

void Context::Destroy() {
  if (m_Device) {
    // Nothing may still be in flight when we start destroying pools.
    vkDeviceWaitIdle(m_Device);
    // Must precede vkDestroyDevice; the member's own destructor would run after the device is gone.
    m_PipelineCache.ReleaseBeforeDeviceDestruction();
    m_pDefaultLane.reset();
    vkDestroyDevice(m_Device, nullptr);
    m_Device = VK_NULL_HANDLE;
  }
  if (m_Instance) vkDestroyInstance(m_Instance, nullptr);
  m_Instance = VK_NULL_HANDLE;
}

void Context::CreateInstance(const ContextOptions &ContextSettings) {
  VkApplicationInfo AppInfo{};
  AppInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
  AppInfo.pApplicationName = "apriltag_vulkan";
  // Nothing uses a 1.2 core entry point, so 1.1 keeps older mobile drivers eligible.
  AppInfo.apiVersion = VK_API_VERSION_1_1;

  std::vector<const char *> pLayers;
  if (ContextSettings.EnableValidation) {
    uint32_t LayerCount = 0;
    vkEnumerateInstanceLayerProperties(&LayerCount, nullptr);
    std::vector<VkLayerProperties> Available(LayerCount);
    vkEnumerateInstanceLayerProperties(&LayerCount, Available.data());
    const char *kValidation = "VK_LAYER_KHRONOS_validation";
    for (const auto &l : Available) {
      if (std::strcmp(l.layerName, kValidation) == 0) {
        pLayers.push_back(kValidation);
        break;
      }
    }
    if (pLayers.empty()) {
      std::cerr << "apriltag_vulkan: APRILTAG_VK_VALIDATION set but "
                   "VK_LAYER_KHRONOS_validation is not installed; continuing without it."
                << std::endl;
    }
  }

  VkInstanceCreateInfo CreateInfo{};
  CreateInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  CreateInfo.pApplicationInfo = &AppInfo;
  CreateInfo.enabledLayerCount = static_cast<uint32_t>(pLayers.size());
  CreateInfo.ppEnabledLayerNames = pLayers.empty() ? nullptr : pLayers.data();

  CheckVk(vkCreateInstance(&CreateInfo, nullptr, &m_Instance), "vkCreateInstance");
}

void Context::SelectPhysicalDevice(const ContextOptions &ContextSettings, const std::string *pDeviceName) {
  uint32_t Count = 0;
  vkEnumeratePhysicalDevices(m_Instance, &Count, nullptr);
  if (Count == 0) {
    throw DeviceError(
        "No Vulkan physical devices found. No usable Vulkan driver (ICD) is installed - "
        "check that a *_icd.json for your GPU exists under /usr/share/vulkan/icd.d and that "
        "vulkaninfo --summary lists your device.");
  }
  std::vector<VkPhysicalDevice> pDevices(Count);
  vkEnumeratePhysicalDevices(m_Instance, &Count, pDevices.data());

  // Gather properties once, for both selection and the diagnostic message.
  std::vector<VkPhysicalDeviceProperties> Props(Count);
  for (uint32_t i = 0; i < Count; ++i) {
    vkGetPhysicalDeviceProperties(pDevices[i], &Props[i]);
  }

  auto DescribeAll = [&]() {
    std::ostringstream os;
    for (uint32_t i = 0; i < Count; ++i) {
      os << "\n  [" << i << "] " << Props[i].deviceName << " ("
         << DeviceTypeName(Props[i].deviceType) << ", Vulkan "
         << VK_API_VERSION_MAJOR(Props[i].apiVersion) << "."
         << VK_API_VERSION_MINOR(Props[i].apiVersion) << ")";
    }
    return os.str();
  };

  // Why device i cannot be used, or nullptr if it can.
  static constexpr const char *kCpuRefused =
      "is a CPU implementation (set APRILTAG_VK_ALLOW_CPU=1 to allow it)";
  auto Unusable = [&](uint32_t i) -> const char * {
    if (!HasComputeQueue(pDevices[i])) return "has no compute queue family";
    if (Props[i].apiVersion < VK_API_VERSION_1_1) return "supports only Vulkan 1.0";
    if (Props[i].deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU && !ContextSettings.AllowCpuDevice) {
      return kCpuRefused;
    }
    return nullptr;
  };
  auto UseRequested = [&](uint32_t i) {
    if (const char *pWhy = Unusable(i)) {
      throw DeviceError(std::string("Requested device '") + Props[i].deviceName + "' " +
                               pWhy + "; devices are:" + DescribeAll());
    }
    m_PhysicalDevice = pDevices[i];
  };

  // An explicit index wins, then a name; either still has to be usable.
  if (ContextSettings.DeviceIndex >= 0) {
    if (static_cast<uint32_t>(ContextSettings.DeviceIndex) >= Count) {
      throw std::invalid_argument("device index " + std::to_string(ContextSettings.DeviceIndex) +
                               " is out of range; devices are:" + DescribeAll());
    }
    UseRequested(static_cast<uint32_t>(ContextSettings.DeviceIndex));
    return;
  }
  if (pDeviceName != nullptr) {
    for (uint32_t i = 0; i < Count; ++i) {
      if (*pDeviceName == Props[i].deviceName) {
        UseRequested(i);
        return;
      }
    }
    throw DeviceError("No Vulkan device named '" + *pDeviceName + "'; devices are:" +
                             DescribeAll());
  }

  int BestScore = -1;
  bool SawCpuOnlyCandidate = false;
  for (uint32_t i = 0; i < Count; ++i) {
    if (const char *pWhy = Unusable(i)) {
      if (pWhy == kCpuRefused) SawCpuOnlyCandidate = true;
      continue;
    }

    int Score = ScoreDeviceType(Props[i].deviceType);
    if (Score > BestScore) {
      BestScore = Score;
      m_PhysicalDevice = pDevices[i];
    }
  }

  if (m_PhysicalDevice == VK_NULL_HANDLE) {
    if (SawCpuOnlyCandidate) {
      // Say exactly what happened and how to proceed.
      throw DeviceError(
          "The only Vulkan device available is a CPU/software implementation (e.g. Mesa "
          "lavapipe/llvmpipe). Running this detector there is typically 50-500x slower than "
          "real hardware, so it is refused by default.\n"
          "  * To fix properly: install the Vulkan driver (ICD) for your GPU. On WSL2 with an "
          "NVIDIA card this means the driver's nvidia_icd.json; on Linux with AMD/Intel it "
          "means mesa-vulkan-drivers plus a working /dev/dri. Verify with "
          "'vulkaninfo --summary'.\n"
          "  * To benchmark or test on the CPU anyway: set APRILTAG_VK_ALLOW_CPU=1.\n"
          "Devices seen:" +
          DescribeAll());
    }
    throw DeviceError("No Vulkan 1.1+ device with a compute queue found. Devices seen:" +
                             DescribeAll());
  }
}

void Context::CreateLogicalDevice(const ContextOptions &ContextSettings) {
  uint32_t QfCount = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(m_PhysicalDevice, &QfCount, nullptr);
  std::vector<VkQueueFamilyProperties> Qfs(QfCount);
  vkGetPhysicalDeviceQueueFamilyProperties(m_PhysicalDevice, &QfCount, Qfs.data());

  // A COMPUTE-capable family implicitly supports transfer, which is all that is needed.
  m_QueueFamily = UINT32_MAX;
  if (ContextSettings.QueueFamily >= 0) {
    const uint32_t Requested = static_cast<uint32_t>(ContextSettings.QueueFamily);
    if (Requested >= QfCount || !(Qfs[Requested].queueFlags & VK_QUEUE_COMPUTE_BIT)) {
      throw DeviceError("Requested queue family " + std::to_string(Requested) +
                               " does not support compute");
    }
    m_QueueFamily = Requested;
  }
  for (uint32_t i = 0; i < QfCount && m_QueueFamily == UINT32_MAX; ++i) {
    if (Qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) m_QueueFamily = i;
  }
  if (m_QueueFamily == UINT32_MAX) {
    throw DeviceError("No compute queue family found");
  }

  std::vector<uint32_t> Families{m_QueueFamily};
  if (ContextSettings.UseSecondaryComputeFamily || ContextSettings.ExpectedStreams > 1) {
    for (uint32_t i = 0; i < QfCount; ++i) {
      if (i != m_QueueFamily && (Qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT)) {
        Families.push_back(i);
        break;
      }
    }
  }
  // One queue per expected stream when a second family exists; otherwise one shared queue.
  m_SpreadStreams = ContextSettings.ExpectedStreams > 1 && Families.size() > 1;
  const uint32_t PerStreamQueues =
      m_SpreadStreams ? (ContextSettings.ExpectedStreams + static_cast<uint32_t>(Families.size()) - 1) /
                            static_cast<uint32_t>(Families.size())
                      : 1u;
  const uint32_t WantedQueues = std::max({1u, ContextSettings.QueuesPerFamily, PerStreamQueues});
  std::vector<uint32_t> QueueCounts;
  for (uint32_t f : Families) QueueCounts.push_back(std::min(WantedQueues, Qfs[f].queueCount));
  uint32_t TransferFamily = UINT32_MAX, TransferCount = 0;
  if (ContextSettings.UseTransferFamily) {
    for (uint32_t i = 0; i < QfCount; ++i) {
      const VkQueueFlags f = Qfs[i].queueFlags;
      if ((f & VK_QUEUE_TRANSFER_BIT) && !(f & (VK_QUEUE_COMPUTE_BIT | VK_QUEUE_GRAPHICS_BIT))) {
        TransferFamily = i;
        TransferCount = std::min(WantedQueues, Qfs[i].queueCount);
        break;
      }
    }
  }
  const uint32_t MaxQueues =
      std::max(*std::max_element(QueueCounts.begin(), QueueCounts.end()), TransferCount);
  const std::vector<float> Priorities(MaxQueues, 1.0f);
  std::vector<uint32_t> AllFamilies = Families;
  std::vector<uint32_t> AllCounts = QueueCounts;
  if (TransferFamily != UINT32_MAX) {
    AllFamilies.push_back(TransferFamily);
    AllCounts.push_back(TransferCount);
  }
  m_QueueFamilies = AllFamilies;
  std::vector<VkDeviceQueueCreateInfo> QueueInfos(AllFamilies.size());
  for (size_t k = 0; k < AllFamilies.size(); ++k) {
    QueueInfos[k] = {};
    QueueInfos[k].sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    QueueInfos[k].queueFamilyIndex = AllFamilies[k];
    QueueInfos[k].queueCount = AllCounts[k];
    QueueInfos[k].pQueuePriorities = Priorities.data();
  }

  // Shaders target core Vulkan 1.1 compute with no optional features, except the optional
  // 8-bit-storage variants selected via GetCaps().Has8bitStorage.
  m_Supports8bitStorage = !ContextSettings.ForceNo8bitStorage && Supports8BitStorage(m_PhysicalDevice);

  // Optional feature with a shader variant behind it; see reduce_extents_hash_atomic64_x4.comp.
  m_SupportsInt64Atomics =
      !ContextSettings.ForceNoInt64Atomics && SupportsInt64Atomics(m_PhysicalDevice);

  // Enabled when supported and not forced off.
  m_SupportsConditionalRendering = !ContextSettings.ForceNoConditionalRendering &&
                                    SupportsConditionalRendering(m_PhysicalDevice);

  m_SupportsExternalMemoryHost = DeviceHasExtension(m_PhysicalDevice, "VK_EXT_external_memory_host");
#ifdef VK_AMD_device_coherent_memory
  m_SupportsDeviceCoherentMemory =
      DeviceHasExtension(m_PhysicalDevice, "VK_AMD_device_coherent_memory");
  VkPhysicalDeviceCoherentMemoryFeaturesAMD CoherentMemory{};
  CoherentMemory.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COHERENT_MEMORY_FEATURES_AMD;
  if (m_SupportsDeviceCoherentMemory) {
    VkPhysicalDeviceFeatures2 Query{};
    Query.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    Query.pNext = &CoherentMemory;
    vkGetPhysicalDeviceFeatures2(m_PhysicalDevice, &Query);
    m_SupportsDeviceCoherentMemory = CoherentMemory.deviceCoherentMemory == VK_TRUE;
  }
  CoherentMemory.deviceCoherentMemory = VK_TRUE;
#else
  m_SupportsDeviceCoherentMemory = false;
#endif
  m_SupportsDmaBuf = DeviceHasExtension(m_PhysicalDevice, "VK_EXT_external_memory_dma_buf") &&
                      DeviceHasExtension(m_PhysicalDevice, "VK_KHR_external_memory_fd");

  VkPhysicalDeviceShaderFloat16Int8FeaturesKHR Int8{};
  Int8.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES_KHR;
  Int8.shaderInt8 = VK_TRUE;

  VkPhysicalDevice8BitStorageFeaturesKHR Storage8bit{};
  Storage8bit.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES_KHR;
  Storage8bit.pNext = &Int8;
  Storage8bit.storageBuffer8BitAccess = VK_TRUE;

  VkPhysicalDeviceShaderAtomicInt64FeaturesKHR Atomic64{};
  Atomic64.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES_KHR;
  Atomic64.shaderBufferInt64Atomics = VK_TRUE;

  VkPhysicalDeviceConditionalRenderingFeaturesEXT Conditional{};
  Conditional.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONDITIONAL_RENDERING_FEATURES_EXT;
  Conditional.conditionalRendering = VK_TRUE;

  m_SupportsIntegerDotProduct =
      DeviceHasExtension(m_PhysicalDevice, "VK_KHR_shader_integer_dot_product");
  VkPhysicalDeviceShaderIntegerDotProductFeaturesKHR DotProduct{};
  DotProduct.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES_KHR;
  if (m_SupportsIntegerDotProduct) {
    VkPhysicalDeviceFeatures2 Query{};
    Query.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    Query.pNext = &DotProduct;
    vkGetPhysicalDeviceFeatures2(m_PhysicalDevice, &Query);
    m_SupportsIntegerDotProduct = DotProduct.shaderIntegerDotProduct == VK_TRUE;
  }
  DotProduct.shaderIntegerDotProduct = VK_TRUE;

  VkPhysicalDeviceFeatures2 Features2{};
  Features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
  // Features2.features stays zeroed; pEnabledFeatures must be NULL when a
  // VkPhysicalDeviceFeatures2 is chained in.
  if (m_Supports8bitStorage) {
    Features2.pNext = &Storage8bit;
  }
  if (m_SupportsInt64Atomics) {
    // shaderInt64 is a core feature, so it goes in Features2.features, not the pNext chain.
    Features2.features.shaderInt64 = VK_TRUE;
    Atomic64.pNext = Features2.pNext;
    Features2.pNext = &Atomic64;
  }
  if (m_SupportsConditionalRendering) {
    Conditional.pNext = Features2.pNext;
    Features2.pNext = &Conditional;
  }

  if (m_SupportsIntegerDotProduct) {
    DotProduct.pNext = Features2.pNext;
    Features2.pNext = &DotProduct;
  }

#ifdef VK_AMD_device_coherent_memory
  if (m_SupportsDeviceCoherentMemory) {
    CoherentMemory.pNext = Features2.pNext;
    Features2.pNext = &CoherentMemory;
  }
#endif

  std::vector<const char *> pEnabledExtensions;
  if (m_SupportsDeviceCoherentMemory) {
    pEnabledExtensions.push_back("VK_AMD_device_coherent_memory");
  }
  if (m_SupportsIntegerDotProduct) pEnabledExtensions.push_back("VK_KHR_shader_integer_dot_product");
  if (m_Supports8bitStorage) {
    pEnabledExtensions.push_back("VK_KHR_8bit_storage");
    pEnabledExtensions.push_back("VK_KHR_shader_float16_int8");
    // VK_KHR_8bit_storage depends on VK_KHR_storage_buffer_storage_class, which must be named
    // explicitly before Vulkan 1.2.
    if (DeviceHasExtension(m_PhysicalDevice, "VK_KHR_storage_buffer_storage_class")) {
      pEnabledExtensions.push_back("VK_KHR_storage_buffer_storage_class");
    }
  }
  if (m_SupportsInt64Atomics) {
    pEnabledExtensions.push_back("VK_KHR_shader_atomic_int64");
  }
  if (m_SupportsConditionalRendering) {
    pEnabledExtensions.push_back("VK_EXT_conditional_rendering");
  }
  if (m_SupportsExternalMemoryHost) {
    pEnabledExtensions.push_back("VK_EXT_external_memory_host");
  }
  if (m_SupportsDmaBuf) {
    pEnabledExtensions.push_back("VK_KHR_external_memory_fd");
    pEnabledExtensions.push_back("VK_EXT_external_memory_dma_buf");
  }

  VkDeviceCreateInfo DeviceInfo{};
  DeviceInfo.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  DeviceInfo.pNext = &Features2;
  DeviceInfo.queueCreateInfoCount = static_cast<uint32_t>(QueueInfos.size());
  DeviceInfo.pQueueCreateInfos = QueueInfos.data();
  DeviceInfo.pEnabledFeatures = nullptr;
  DeviceInfo.enabledExtensionCount = static_cast<uint32_t>(pEnabledExtensions.size());
  DeviceInfo.ppEnabledExtensionNames =
      pEnabledExtensions.empty() ? nullptr : pEnabledExtensions.data();

  CheckVk(vkCreateDevice(m_PhysicalDevice, &DeviceInfo, nullptr, &m_Device), "vkCreateDevice");
  for (uint32_t Index = 0; Index < Priorities.size(); ++Index) {
    for (size_t k = 0; k < Families.size(); ++k) {
      if (Index >= QueueCounts[k]) continue;
      QueueSlot Slot;
      Slot.Family = Families[k];
      Slot.Index = Index;
      vkGetDeviceQueue(m_Device, Slot.Family, Slot.Index, &Slot.Queue);
      Slot.pSubmitMutex = std::make_unique<std::mutex>();
      m_Queues.push_back(std::move(Slot));
    }
  }
  m_Queue = m_Queues.front().Queue;
  if (TransferFamily != UINT32_MAX) {
    for (uint32_t Index = 0; Index < TransferCount; ++Index) {
      QueueSlot Slot;
      Slot.Family = TransferFamily;
      Slot.Index = Index;
      vkGetDeviceQueue(m_Device, Slot.Family, Slot.Index, &Slot.Queue);
      Slot.pSubmitMutex = std::make_unique<std::mutex>();
      m_TransferQueues.push_back(std::move(Slot));
    }
  }

  if (m_SupportsExternalMemoryHost) {
    m_GetHostPointerProperties = reinterpret_cast<PFN_vkGetMemoryHostPointerPropertiesEXT>(
        vkGetDeviceProcAddr(m_Device, "vkGetMemoryHostPointerPropertiesEXT"));
    if (m_GetHostPointerProperties == nullptr) m_SupportsExternalMemoryHost = false;
  }
  if (m_SupportsDmaBuf) {
    m_GetFdProperties = reinterpret_cast<PFN_vkGetMemoryFdPropertiesKHR>(
        vkGetDeviceProcAddr(m_Device, "vkGetMemoryFdPropertiesKHR"));
    if (m_GetFdProperties == nullptr) m_SupportsDmaBuf = false;
  }

  if (m_SupportsConditionalRendering) {
    m_BeginConditionalRendering = reinterpret_cast<PFN_vkCmdBeginConditionalRenderingEXT>(
        vkGetDeviceProcAddr(m_Device, "vkCmdBeginConditionalRenderingEXT"));
    m_EndConditionalRendering = reinterpret_cast<PFN_vkCmdEndConditionalRenderingEXT>(
        vkGetDeviceProcAddr(m_Device, "vkCmdEndConditionalRenderingEXT"));
    // Disables the feature if either entry point fails to resolve.
    if (m_BeginConditionalRendering == nullptr || m_EndConditionalRendering == nullptr) {
      m_SupportsConditionalRendering = false;
    }
  }
}

void Context::CmdBeginConditionalRendering(VkCommandBuffer Cmd, VkBuffer ConditionBuffer,
                                           VkDeviceSize Offset, bool Inverted) const {
  VkConditionalRenderingBeginInfoEXT Info{};
  Info.sType = VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT;
  Info.buffer = ConditionBuffer;
  Info.offset = Offset;
  Info.flags = Inverted ? VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT : 0;
  m_BeginConditionalRendering(Cmd, &Info);
}

void Context::CmdEndConditionalRendering(VkCommandBuffer Cmd) const {
  m_EndConditionalRendering(Cmd);
}

void Context::QueryCaps(const ContextOptions &ContextSettings) {
  VkPhysicalDeviceProperties Props{};
  vkGetPhysicalDeviceProperties(m_PhysicalDevice, &Props);
  VkPhysicalDeviceFeatures Features{};
  vkGetPhysicalDeviceFeatures(m_PhysicalDevice, &Features);
  vkGetPhysicalDeviceMemoryProperties(m_PhysicalDevice, &m_MemProps);

  m_Caps.Name = Props.deviceName;
  m_Caps.Type = Props.deviceType;
  m_Caps.ApiVersion = Props.apiVersion;
  m_Caps.VendorId = Props.vendorID;
  // Set by CreateLogicalDevice (the only place that can request+enable the
  // extension), not re-queried here.
  m_Caps.Has8bitStorage = m_Supports8bitStorage;
  m_Caps.HasInt64Atomics = m_SupportsInt64Atomics;
  m_Caps.HasConditionalRendering = m_SupportsConditionalRendering;
  m_Caps.HasDeviceCoherentMemory = m_SupportsDeviceCoherentMemory;
  m_Caps.HasExternalMemoryHost = m_SupportsExternalMemoryHost;
  m_Caps.HasIntegerDotProduct = m_SupportsIntegerDotProduct;
  m_Caps.HasExternalMemoryDmaBuf = m_SupportsDmaBuf;
  if (m_SupportsExternalMemoryHost) {
    VkPhysicalDeviceExternalMemoryHostPropertiesEXT HostProps{};
    HostProps.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT;
    VkPhysicalDeviceProperties2 Props2{};
    Props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    Props2.pNext = &HostProps;
    vkGetPhysicalDeviceProperties2(m_PhysicalDevice, &Props2);
    m_Caps.MinHostPointerAlignment = HostProps.minImportedHostPointerAlignment;
  }

  // Subgroup properties via the VkPhysicalDeviceProperties2 pNext chain (core 1.1).
  {
    VkPhysicalDeviceSubgroupProperties SubgroupProps{};
    SubgroupProps.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    VkPhysicalDeviceProperties2 Props2{};
    Props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    Props2.pNext = &SubgroupProps;
    vkGetPhysicalDeviceProperties2(m_PhysicalDevice, &Props2);
    const bool BallotInCompute = (SubgroupProps.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
                                   (SubgroupProps.supportedOperations & VK_SUBGROUP_FEATURE_BALLOT_BIT);
    const bool ArithmeticInCompute =
        (SubgroupProps.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
        (SubgroupProps.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT);
    const bool ShuffleInCompute =
        (SubgroupProps.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
        (SubgroupProps.supportedOperations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT);
    m_Caps.HasSubgroupBallot = BallotInCompute;
    m_Caps.HasSubgroupArithmetic = ArithmeticInCompute;
    m_Caps.HasSubgroupShuffle = ShuffleInCompute;
    m_Caps.SubgroupSize = SubgroupProps.subgroupSize;
    if (ContextSettings.ForceNoSubgroup) {
      m_Caps.HasSubgroupBallot = false;
      m_Caps.HasSubgroupArithmetic = false;
      m_Caps.HasSubgroupShuffle = false;
    }
  }

  const VkPhysicalDeviceLimits &l = Props.limits;
  m_Caps.MaxWorkgroupInvocations = l.maxComputeWorkGroupInvocations;
  for (int i = 0; i < 3; ++i) {
    m_Caps.MaxWorkgroupSize[i] = l.maxComputeWorkGroupSize[i];
    m_Caps.MaxWorkgroupCount[i] = l.maxComputeWorkGroupCount[i];
  }
  m_Caps.MaxSharedMemoryBytes = l.maxComputeSharedMemorySize;

  // Testing aid: simulate a more constrained device so the launch geometry a
  // Mali-class part would receive can be exercised on desktop hardware.
  if (ContextSettings.MaxInvocationsOverride > 0) {
    m_Caps.MaxWorkgroupInvocations =
        std::min(m_Caps.MaxWorkgroupInvocations, ContextSettings.MaxInvocationsOverride);
    m_Caps.MaxWorkgroupSize[0] =
        std::min(m_Caps.MaxWorkgroupSize[0], ContextSettings.MaxInvocationsOverride);
  }
  m_Caps.HasShaderFloat64 = Features.shaderFloat64 == VK_TRUE;
  m_Caps.HasShaderInt64 = Features.shaderInt64 == VK_TRUE;

  // Timestamp support: needs a non-zero period and a queue family that can
  // actually write timestamps.
  uint32_t QfCount = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(m_PhysicalDevice, &QfCount, nullptr);
  std::vector<VkQueueFamilyProperties> Qfs(QfCount);
  vkGetPhysicalDeviceQueueFamilyProperties(m_PhysicalDevice, &QfCount, Qfs.data());
  const uint32_t ValidBits =
      (m_QueueFamily < QfCount) ? Qfs[m_QueueFamily].timestampValidBits : 0;
  m_Caps.TimestampPeriodNs = l.timestampPeriod;
  m_Caps.TimestampsSupported = ValidBits > 0 && l.timestampPeriod > 0.0f;

  // Memory topology.
  m_Caps.UnifiedMemory = Props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ||
                         Props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU;
  m_Caps.HasHostCached = false;
  for (uint32_t i = 0; i < m_MemProps.memoryTypeCount; ++i) {
    const VkMemoryPropertyFlags f = m_MemProps.memoryTypes[i].propertyFlags;
    if ((f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) && (f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT)) {
      m_Caps.HasHostCached = true;
    }
  }
  m_Caps.NonCoherentAtomSize = std::max<VkDeviceSize>(l.nonCoherentAtomSize, 1);

  // --- Derived launch geometry ---
  // 1D: 256 is a good default on desktop; Mali-class parts do better with
  // 128, and the hard ceiling is whatever the device reports.
  uint32_t Want1d = (m_Caps.Type == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) ? 128u : 256u;
  if (ContextSettings.WorkgroupSizeOverride > 0) Want1d = ContextSettings.WorkgroupSizeOverride;
  Want1d = std::min(Want1d, m_Caps.MaxWorkgroupInvocations);
  Want1d = std::min(Want1d, m_Caps.MaxWorkgroupSize[0]);
  // bitonic_local.comp stages three uint32 arrays of one element per
  // invocation in shared memory, so the workgroup must also fit that budget.
  Want1d = std::min(Want1d, std::max<uint32_t>(m_Caps.MaxSharedMemoryBytes / 12u, 1u));
  m_Caps.Wg1d = std::max(FloorPow2(Want1d), 1u);

  // 2D: prefer 16x16, else 8x8 if 256 invocations are unsupported; integrated GPUs get 8x8.
  // ContextSettings.WorkgroupSize2dX/Y overrides this.
  if (ContextSettings.WorkgroupSize2dX > 0 && ContextSettings.WorkgroupSize2dY > 0) {
    m_Caps.Wg2dX = ContextSettings.WorkgroupSize2dX;
    m_Caps.Wg2dY = ContextSettings.WorkgroupSize2dY;
  } else if (m_Caps.Type == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) {
    m_Caps.Wg2dX = 8;
    m_Caps.Wg2dY = 8;
  } else if (m_Caps.MaxWorkgroupInvocations >= 256 && m_Caps.MaxWorkgroupSize[0] >= 16 &&
      m_Caps.MaxWorkgroupSize[1] >= 16) {
    m_Caps.Wg2dX = 16;
    m_Caps.Wg2dY = 16;
  } else {
    m_Caps.Wg2dX = 8;
    m_Caps.Wg2dY = 8;
  }

  // Scan: a bigger block means fewer scan levels, but it must fit both the
  // invocation limit and the shared-memory budget (4 bytes per element).
  uint32_t WantScan = std::min<uint32_t>(1024, m_Caps.MaxWorkgroupInvocations);
  WantScan = std::min(WantScan, m_Caps.MaxWorkgroupSize[0]);
  WantScan = std::min(WantScan, std::max<uint32_t>(m_Caps.MaxSharedMemoryBytes / 4u, 1u));
  m_Caps.ScanWg = std::max(FloorPow2(WantScan), 1u);
}

std::vector<DeviceCaps> Context::EnumerateDevices() {
    VkApplicationInfo AppInfo{};
    AppInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    AppInfo.pApplicationName = "apriltag_vulkan";
    // 1.1 keeps older mobile drivers eligible.
    AppInfo.apiVersion = VK_API_VERSION_1_1;

    VkInstanceCreateInfo CreateInfo{};
    CreateInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    CreateInfo.pApplicationInfo = &AppInfo;

    VkInstance Instance;
    CheckVk(vkCreateInstance(&CreateInfo, nullptr, &Instance), "vkCreateInstance");
    // Destroys the instance on every return and throw below.
    struct InstanceGuard {
        VkInstance Instance;
        ~InstanceGuard() { vkDestroyInstance(Instance, nullptr); }
    } Guard{Instance};

    
    uint32_t Count = 0;
    vkEnumeratePhysicalDevices(Instance, &Count, nullptr);
    if (Count == 0) {
        throw DeviceError(
            "No Vulkan physical devices found. No usable Vulkan driver (ICD) is installed - "
            "check that a *_icd.json for your GPU exists under /usr/share/vulkan/icd.d and that "
            "vulkaninfo --summary lists your device.");
    }
    std::vector<VkPhysicalDevice> pDevices(Count);
    vkEnumeratePhysicalDevices(Instance, &Count, pDevices.data());

    // Gather properties once, for both selection and the diagnostic message.
    std::vector<VkPhysicalDeviceProperties> Props(Count);
    for (uint32_t i = 0; i < Count; ++i) {
        vkGetPhysicalDeviceProperties(pDevices[i], &Props[i]);
    }

	std::vector<DeviceCaps> CapsList;
    CapsList.reserve(Count);

    for (const VkPhysicalDevice& Device : pDevices) {
		DeviceCaps Caps;
		VkPhysicalDeviceProperties DeviceProps;
        vkGetPhysicalDeviceProperties(Device, &DeviceProps);
    
        VkPhysicalDeviceProperties Props{};
        vkGetPhysicalDeviceProperties(Device, &Props);
        VkPhysicalDeviceFeatures Features{};
        vkGetPhysicalDeviceFeatures(Device, &Features);
        VkPhysicalDeviceMemoryProperties MemProps{};
        vkGetPhysicalDeviceMemoryProperties(Device, &MemProps);

        Caps.Name = Props.deviceName;
        Caps.Type = Props.deviceType;
        Caps.ApiVersion = Props.apiVersion;
        Caps.VendorId = Props.vendorID;

        const VkPhysicalDeviceLimits& l = Props.limits;
        Caps.MaxWorkgroupInvocations = l.maxComputeWorkGroupInvocations;
        for (int i = 0; i < 3; ++i) {
            Caps.MaxWorkgroupSize[i] = l.maxComputeWorkGroupSize[i];
            Caps.MaxWorkgroupCount[i] = l.maxComputeWorkGroupCount[i];
        }
        Caps.MaxSharedMemoryBytes = l.maxComputeSharedMemorySize;

        // Testing aid: simulate a more constrained device.
        //if (options.MaxInvocationsOverride > 0) {
        //    caps.MaxWorkgroupInvocations =
        //        std::min(caps.MaxWorkgroupInvocations, options.MaxInvocationsOverride);
        //    caps.MaxWorkgroupSize[0] =
        //        std::min(caps.MaxWorkgroupSize[0], options.MaxInvocationsOverride);
        //}

        Caps.HasShaderFloat64 = Features.shaderFloat64 == VK_TRUE;
        Caps.HasShaderInt64 = Features.shaderInt64 == VK_TRUE;

        // Timestamp support: needs a non-zero period and a queue family that can
        // actually write timestamps.
        uint32_t QfCount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(Device, &QfCount, nullptr);
        std::vector<VkQueueFamilyProperties> Qfs(QfCount);
        vkGetPhysicalDeviceQueueFamilyProperties(Device, &QfCount, Qfs.data());

        int QueueFamily = UINT32_MAX;
        for (uint32_t i = 0; i < QfCount; ++i) {
            if (Qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                QueueFamily = i;
                break;
            }
        }
        if (QueueFamily == UINT32_MAX) {
			std::cerr << "Device " << Props.deviceName << " has no compute queue family; skipping." << std::endl;
            continue;
        }

        const uint32_t ValidBits =
            (QueueFamily < QfCount) ? Qfs[QueueFamily].timestampValidBits : 0;
        Caps.TimestampPeriodNs = l.timestampPeriod;
        Caps.TimestampsSupported = ValidBits > 0 && l.timestampPeriod > 0.0f;

        // Memory topology.
        Caps.UnifiedMemory = Props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ||
            Props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU;
        Caps.HasHostCached = false;
        for (uint32_t i = 0; i < MemProps.memoryTypeCount; ++i) {
            const VkMemoryPropertyFlags f = MemProps.memoryTypes[i].propertyFlags;
            if ((f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) && (f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT)) {
                Caps.HasHostCached = true;
            }
        }
        Caps.NonCoherentAtomSize = std::max<VkDeviceSize>(l.nonCoherentAtomSize, 1);

        // --- Derived launch geometry ---
        // 1D: 256 is a good default on desktop; Mali-class parts do better with
        // 128, and the hard ceiling is whatever the device reports.
        uint32_t Want1d = (Caps.Type == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) ? 128u : 256u;
        //if (options.WorkgroupSizeOverride > 0) Want1d = options.WorkgroupSizeOverride;
        Want1d = std::min(Want1d, Caps.MaxWorkgroupInvocations);
        Want1d = std::min(Want1d, Caps.MaxWorkgroupSize[0]);
        // bitonic_local.comp stages three uint32 arrays of one element per
        // invocation in shared memory, so the workgroup must also fit that budget.
        Want1d = std::min(Want1d, std::max<uint32_t>(Caps.MaxSharedMemoryBytes / 12u, 1u));
        Caps.Wg1d = std::max(FloorPow2(Want1d), 1u);

        // 2D: prefer 16x16, else 8x8 if 256 invocations are unsupported.
        if (Caps.MaxWorkgroupInvocations >= 256 && Caps.MaxWorkgroupSize[0] >= 16 &&
            Caps.MaxWorkgroupSize[1] >= 16) {
            Caps.Wg2dX = 16;
            Caps.Wg2dY = 16;
        }
        else {
            Caps.Wg2dX = 8;
            Caps.Wg2dY = 8;
        }

        // Scan: a bigger block means fewer scan levels, but it must fit both the
        // invocation limit and the shared-memory budget (4 bytes per element).
        uint32_t WantScan = std::min<uint32_t>(1024, Caps.MaxWorkgroupInvocations);
        WantScan = std::min(WantScan, Caps.MaxWorkgroupSize[0]);
        WantScan = std::min(WantScan, std::max<uint32_t>(Caps.MaxSharedMemoryBytes / 4u, 1u));
        Caps.ScanWg = std::max(FloorPow2(WantScan), 1u);
    
		CapsList.push_back(Caps);
    }

    return CapsList;
}

void Context::CreateCommandResources() {
  m_pDefaultLane = CreateLane(0);
}

uint32_t Context::HostPointerMemoryTypeBits(const void *pMemory) const {
  if (!m_SupportsExternalMemoryHost) throw UnsupportedError("External host memory unsupported");
  VkMemoryHostPointerPropertiesEXT Props{};
  Props.sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT;
  CheckVk(m_GetHostPointerProperties(m_Device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
                                     const_cast<void *>(pMemory), &Props),
          "vkGetMemoryHostPointerPropertiesEXT");
  return Props.memoryTypeBits;
}

uint32_t Context::DmaBufMemoryTypeBits(int fd) const {
  if (!m_SupportsDmaBuf) throw UnsupportedError("dma-buf import unsupported");
  VkMemoryFdPropertiesKHR Props{};
  Props.sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR;
  CheckVk(m_GetFdProperties(m_Device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, fd, &Props),
          "vkGetMemoryFdPropertiesKHR");
  return Props.memoryTypeBits;
}

std::unique_ptr<Lane> Context::CreateTransferLane(size_t Index) const {
  if (m_TransferQueues.empty()) throw std::runtime_error("No transfer-only queue family");
  const QueueSlot &q = m_TransferQueues[Index % m_TransferQueues.size()];
  return std::unique_ptr<Lane>(new Lane(m_Device, q.Queue, q.Family, q.pSubmitMutex.get()));
}

std::unique_ptr<Lane> Context::CreateLane(size_t Slot) const {
  if (Slot >= m_Queues.size()) throw std::runtime_error("Queue slot out of range");
  const QueueSlot &q = m_Queues[Slot];
  return std::unique_ptr<Lane>(new Lane(m_Device, q.Queue, q.Family, q.pSubmitMutex.get()));
}

std::unique_ptr<Lane> Context::CreateSiblingLane(const Lane &QueueLane) const {
  for (size_t Slot = 0; Slot < m_Queues.size(); ++Slot) {
    if (m_Queues[Slot].Queue == QueueLane.GetQueue()) return CreateLane(Slot);
  }
  return nullptr;
}

Lane::Lane(VkDevice Device, VkQueue Queue, uint32_t Family, std::mutex *pSubmitMutex)
    : m_Device(Device), m_Queue(Queue), m_Family(Family), m_pSubmitMutex(pSubmitMutex) {
  // Releases whatever was created so far if a later step throws.
  struct Cleanup {
    Lane *pSelf;
    ~Cleanup() {
      if (pSelf != nullptr) pSelf->Destroy();
    }
  } Guard{this};
  VkCommandPoolCreateInfo PoolInfo{};
  PoolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
  PoolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  PoolInfo.queueFamilyIndex = m_Family;
  CheckVk(vkCreateCommandPool(m_Device, &PoolInfo, nullptr, &m_CommandPool),
          "vkCreateCommandPool");

  VkCommandBufferAllocateInfo AllocInfo{};
  AllocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  AllocInfo.commandPool = m_CommandPool;
  AllocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  AllocInfo.commandBufferCount = static_cast<uint32_t>(kCommandRing);
  CheckVk(vkAllocateCommandBuffers(m_Device, &AllocInfo, m_pCmdRing),
          "vkAllocateCommandBuffers");

  // Created signalled so the first BeginCommands() wait is a no-op.
  VkFenceCreateInfo FenceInfo{};
  FenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
  FenceInfo.flags = VK_FENCE_CREATE_SIGNALED_BIT;
  for (size_t i = 0; i < kCommandRing; ++i) {
    CheckVk(vkCreateFence(m_Device, &FenceInfo, nullptr, &m_pFenceRing[i]), "vkCreateFence");
  }
  Guard.pSelf = nullptr;
}

Lane::~Lane() { Destroy(); }

void Lane::Destroy() {
  if (m_PersistentPending) vkWaitForFences(m_Device, 1, &m_PersistentFence, VK_TRUE, UINT64_MAX);
  for (size_t i = 0; i < kCommandRing; ++i) {
    if (m_pFenceRing[i]) vkDestroyFence(m_Device, m_pFenceRing[i], nullptr);
  }
  if (m_PersistentFence) vkDestroyFence(m_Device, m_PersistentFence, nullptr);
  if (m_CommandPool) vkDestroyCommandPool(m_Device, m_CommandPool, nullptr);
}

uint32_t Context::FindMemoryType(uint32_t TypeBits, VkMemoryPropertyFlags Required,
                                 VkMemoryPropertyFlags Preferred) const {
  // Two passes: an exact match on required|preferred first, then required only.
  for (int Pass = 0; Pass < 2; ++Pass) {
    const VkMemoryPropertyFlags Want = (Pass == 0) ? (Required | Preferred) : Required;
    if (Pass == 0 && Preferred == 0) continue;
    for (uint32_t i = 0; i < m_MemProps.memoryTypeCount; ++i) {
      if ((TypeBits & (1u << i)) == 0) continue;
      if ((m_MemProps.memoryTypes[i].propertyFlags & Want) == Want) return i;
    }
  }
  return UINT32_MAX;
}

uint32_t Context::FindMemoryTypeOrThrow(uint32_t TypeBits, VkMemoryPropertyFlags Required,
                                        VkMemoryPropertyFlags Preferred) const {
  uint32_t Index = FindMemoryType(TypeBits, Required, Preferred);
  if (Index == UINT32_MAX) {
    throw std::runtime_error("No Vulkan memory type satisfies the required properties (0x" +
                             std::to_string(Required) + ")");
  }
  return Index;
}

namespace {

// Waits for a fence without a timeout. Throws DeviceError on failure.
// Device: the logical device.
// Fence: the fence.
void WaitFence(VkDevice Device, VkFence Fence) {
  CheckVk(vkWaitForFences(Device, 1, &Fence, VK_TRUE, UINT64_MAX), "vkWaitForFences");
}

}  // namespace

VkCommandBuffer Context::BeginCommands() const { return m_pDefaultLane->BeginCommands(); }

void Context::SubmitAndWait(VkCommandBuffer Cmd) const { m_pDefaultLane->SubmitAndWait(Cmd); }

VkCommandBuffer Lane::BeginCommands() {
  const size_t i = m_RingNext % kCommandRing;
  m_RingNext = (m_RingNext + 1) % kCommandRing;
  m_RingActive = i;

  // Wait for this slot's previous submission (if any) before reusing its command buffer. The fence
  // is reset only at the next submit (SubmitRing), so a throw before then leaves it signalled.
  CheckVk(vkWaitForFences(m_Device, 1, &m_pFenceRing[i], VK_TRUE, UINT64_MAX),
          "vkWaitForFences");
  CheckVk(vkResetCommandBuffer(m_pCmdRing[i], 0), "vkResetCommandBuffer");

  VkCommandBufferBeginInfo BeginInfo{};
  BeginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  BeginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  CheckVk(vkBeginCommandBuffer(m_pCmdRing[i], &BeginInfo), "vkBeginCommandBuffer");
  return m_pCmdRing[i];
}

void Lane::SubmitSignal(VkCommandBuffer Cmd, VkSemaphore Signal) {
  const size_t i = m_RingActive;
  CheckVk(vkEndCommandBuffer(Cmd), "vkEndCommandBuffer");

  VkSubmitInfo SubmitInfo{};
  SubmitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  SubmitInfo.commandBufferCount = 1;
  SubmitInfo.pCommandBuffers = &Cmd;
  SubmitInfo.signalSemaphoreCount = 1;
  SubmitInfo.pSignalSemaphores = &Signal;
  SubmitRing(i, SubmitInfo);
}

void Lane::Submit(VkCommandBuffer Cmd) {
  const size_t i = m_RingActive;
  CheckVk(vkEndCommandBuffer(Cmd), "vkEndCommandBuffer");
  VkSubmitInfo SubmitInfo{};
  SubmitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  SubmitInfo.commandBufferCount = 1;
  SubmitInfo.pCommandBuffers = &Cmd;
  SubmitRing(i, SubmitInfo);
}

void Lane::WaitIdle() {
  // Every ring fence is signalled or pending (see SubmitRing); the persistent fence is waited on
  // at each submit, or here when a flag-polled submission left it pending.
  CheckVk(vkWaitForFences(m_Device, static_cast<uint32_t>(kCommandRing), m_pFenceRing, VK_TRUE,
                          UINT64_MAX),
          "vkWaitForFences");
  if (m_PersistentPending) {
    WaitFence(m_Device, m_PersistentFence);
    m_PersistentPending = false;
  }
}

void Lane::SubmitRing(size_t i, const VkSubmitInfo &SubmitInfo) {
  CheckVk(vkResetFences(m_Device, 1, &m_pFenceRing[i]), "vkResetFences");
  VkResult Result;
  {
    std::lock_guard<std::mutex> Lock(*m_pSubmitMutex);
    Result = vkQueueSubmit(m_Queue, 1, &SubmitInfo, m_pFenceRing[i]);
  }
  if (Result != VK_SUCCESS) {
    VkFenceCreateInfo FenceInfo{};
    FenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    FenceInfo.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    VkFence Signalled = VK_NULL_HANDLE;
    if (vkCreateFence(m_Device, &FenceInfo, nullptr, &Signalled) == VK_SUCCESS) {
      vkDestroyFence(m_Device, m_pFenceRing[i], nullptr);
      m_pFenceRing[i] = Signalled;
    }
    CheckVk(Result, "vkQueueSubmit");
  }
  ++SubmitCount;
  if (DispatchTrace::Active()) DispatchTrace::Note("submit");
}

void Lane::SubmitAndWait(VkCommandBuffer Cmd, VkSemaphore Wait, VkPipelineStageFlags WaitStage) {
  const size_t i = m_RingActive;
  CheckVk(vkEndCommandBuffer(Cmd), "vkEndCommandBuffer");

  VkSubmitInfo SubmitInfo{};
  SubmitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  SubmitInfo.commandBufferCount = 1;
  SubmitInfo.pCommandBuffers = &Cmd;
  if (Wait != VK_NULL_HANDLE) {
    SubmitInfo.waitSemaphoreCount = 1;
    SubmitInfo.pWaitSemaphores = &Wait;
    SubmitInfo.pWaitDstStageMask = &WaitStage;
  }
  SubmitRing(i, SubmitInfo);
  WaitFence(m_Device, m_pFenceRing[i]);
}

VkCommandBuffer Lane::BeginPersistentCommands() {
  if (m_PersistentFence == VK_NULL_HANDLE) {
    VkFenceCreateInfo FenceInfo{};
    FenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    CheckVk(vkCreateFence(m_Device, &FenceInfo, nullptr, &m_PersistentFence), "vkCreateFence");
  }
  VkCommandBufferAllocateInfo AllocInfo{};
  AllocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  AllocInfo.commandPool = m_CommandPool;
  AllocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  AllocInfo.commandBufferCount = 1;
  VkCommandBuffer Cmd = VK_NULL_HANDLE;
  CheckVk(vkAllocateCommandBuffers(m_Device, &AllocInfo, &Cmd), "vkAllocateCommandBuffers");

  VkCommandBufferBeginInfo BeginInfo{};
  BeginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  CheckVk(vkBeginCommandBuffer(Cmd, &BeginInfo), "vkBeginCommandBuffer");
  return Cmd;
}

void Lane::FreePersistentCommands(VkCommandBuffer Cmd) {
  // A flag-polled submission leaves its fence pending until the next submission or this wait.
  if (m_PersistentPending) {
    WaitFence(m_Device, m_PersistentFence);
    m_PersistentPending = false;
  }
  vkFreeCommandBuffers(m_Device, m_CommandPool, 1, &Cmd);
}

void Lane::EndCommands(VkCommandBuffer Cmd) {
  CheckVk(vkEndCommandBuffer(Cmd), "vkEndCommandBuffer");
}

void Lane::SubmitPersistentAndWait(VkCommandBuffer Cmd, VkSemaphore Wait,
                                   VkPipelineStageFlags WaitStage, CompletionFlag *pFlag,
                                   const std::function<void()> *pMeanwhile) {
  if (m_PersistentPending) {
    WaitFence(m_Device, m_PersistentFence);
    m_PersistentPending = false;
  }
  VkSubmitInfo SubmitInfo{};
  SubmitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  SubmitInfo.commandBufferCount = 1;
  SubmitInfo.pCommandBuffers = &Cmd;
  if (Wait != VK_NULL_HANDLE) {
    SubmitInfo.waitSemaphoreCount = 1;
    SubmitInfo.pWaitSemaphores = &Wait;
    SubmitInfo.pWaitDstStageMask = &WaitStage;
  }

  CheckVk(vkResetFences(m_Device, 1, &m_PersistentFence), "vkResetFences");
  if (pFlag != nullptr) pFlag->Arm();
  {
    std::lock_guard<std::mutex> Lock(*m_pSubmitMutex);
    CheckVk(vkQueueSubmit(m_Queue, 1, &SubmitInfo, m_PersistentFence), "vkQueueSubmit");
  }
  ++SubmitCount;
  if (DispatchTrace::Active()) DispatchTrace::Note("submit");
  if (pMeanwhile != nullptr) (*pMeanwhile)();
  if (pFlag != nullptr && pFlag->Wait(std::chrono::milliseconds(2))) {
    m_PersistentPending = true;
    return;
  }
  WaitFence(m_Device, m_PersistentFence);
}

std::string Context::DescribeDevice() const {
  std::ostringstream os;
  os << "apriltag_vulkan: using " << m_Caps.Name << " (" << DeviceTypeName(m_Caps.Type)
     << ", Vulkan " << VK_API_VERSION_MAJOR(m_Caps.ApiVersion) << "."
     << VK_API_VERSION_MINOR(m_Caps.ApiVersion) << "."
     << VK_API_VERSION_PATCH(m_Caps.ApiVersion) << ")";
  if (m_Caps.IsCpuDevice()) {
    os << "\n  WARNING: this is a SOFTWARE Vulkan implementation running on the CPU. "
          "Timings here say nothing about GPU performance.";
  }
  os << "\n  limits: maxComputeWorkGroupInvocations=" << m_Caps.MaxWorkgroupInvocations
     << ", maxComputeWorkGroupSize.x=" << m_Caps.MaxWorkgroupSize[0]
     << ", maxComputeSharedMemorySize=" << m_Caps.MaxSharedMemoryBytes
     << ", float64=" << (m_Caps.HasShaderFloat64 ? "yes" : "no")
     << ", int64=" << (m_Caps.HasShaderInt64 ? "yes" : "no")
     << ", 8bit_storage=" << (m_Caps.Has8bitStorage ? "yes" : "no")
     << ", int64_atomics=" << (m_Caps.HasInt64Atomics ? "yes" : "no")
     << ", conditional_rendering=" << (m_Caps.HasConditionalRendering ? "yes" : "no")
     << ", external_memory_host=" << (m_Caps.HasExternalMemoryHost ? "yes" : "no")
     << ", external_memory_dma_buf=" << (m_Caps.HasExternalMemoryDmaBuf ? "yes" : "no")
     << ", subgroup_ballot=" << (m_Caps.HasSubgroupBallot ? "yes" : "no")
     << ", subgroup_arithmetic=" << (m_Caps.HasSubgroupArithmetic ? "yes" : "no");
  os << "\n  chosen geometry: wg1d=" << m_Caps.Wg1d << ", wg2d=" << m_Caps.Wg2dX << "x"
     << m_Caps.Wg2dY << ", scan_wg=" << m_Caps.ScanWg
     << ", unified_memory=" << (m_Caps.UnifiedMemory ? "yes" : "no")
     << ", host_cached=" << (m_Caps.HasHostCached ? "yes" : "no")
     << ", timestamps=" << (m_Caps.TimestampsSupported ? "yes" : "no");
  return os.str();
}

std::string Context::DescribeDevice(const DeviceCaps &Caps) {
    std::ostringstream os;
    os << "apriltag_vulkan: using " << Caps.Name << " (" << DeviceTypeName(Caps.Type)
        << ", Vulkan " << VK_API_VERSION_MAJOR(Caps.ApiVersion) << "."
        << VK_API_VERSION_MINOR(Caps.ApiVersion) << "."
        << VK_API_VERSION_PATCH(Caps.ApiVersion) << ")";
    if (Caps.IsCpuDevice()) {
        os << "\n  WARNING: this is a SOFTWARE Vulkan implementation running on the CPU. "
            "Timings here say nothing about GPU performance.";
    }
    os << "\n  limits: maxComputeWorkGroupInvocations=" << Caps.MaxWorkgroupInvocations
        << ", maxComputeWorkGroupSize.x=" << Caps.MaxWorkgroupSize[0]
        << ", maxComputeSharedMemorySize=" << Caps.MaxSharedMemoryBytes
        << ", float64=" << (Caps.HasShaderFloat64 ? "yes" : "no")
        << ", int64=" << (Caps.HasShaderInt64 ? "yes" : "no");
    os << "\n  chosen geometry: wg1d=" << Caps.Wg1d << ", wg2d=" << Caps.Wg2dX << "x"
        << Caps.Wg2dY << ", scan_wg=" << Caps.ScanWg
        << ", unified_memory=" << (Caps.UnifiedMemory ? "yes" : "no")
        << ", host_cached=" << (Caps.HasHostCached ? "yes" : "no")
        << ", timestamps=" << (Caps.TimestampsSupported ? "yes" : "no");
    return os.str();
}

}  // namespace vkat::vk
