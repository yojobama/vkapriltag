#pragma once

#include <vulkan/vulkan.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>

namespace vkat::vk {

// Source of a shader module's SPIR-V: a file on disk or an embedded blob. Implicitly constructible
// from a path.
struct ShaderSource {
  // Names a SPIR-V file to load.
  // SpvPath: path of the .spv file.
  ShaderSource(std::string SpvPath) : Path(SpvPath), Label(std::move(SpvPath)) {}

  // Refers to SPIR-V in memory.
  // pSpvCode: the words; not copied, so they must stay valid while the source is used.
  // SpvBytes: size in bytes.
  // SpvLabel: name for diagnostics.
  ShaderSource(const uint32_t *pSpvCode, size_t SpvBytes, std::string SpvLabel)
      : pCode(pSpvCode), Bytes(SpvBytes), Label(std::move(SpvLabel)) {}

  // Returns true if the SPIR-V is in memory.
  bool IsEmbedded() const { return pCode != nullptr; }

  std::string Path;  // used when pCode == nullptr
  const uint32_t *pCode = nullptr;
  size_t Bytes = 0;
  std::string Label;  // for diagnostics; the path, or the shader name
};

// Wraps a VkShaderModule built from SPIR-V.
class Shader {
 public:
  Shader() = default;

  // Creates the shader module. Throws std::runtime_error if the file cannot be opened or the size is not a nonzero
  // multiple of 4, DeviceError if Vulkan fails.
  // Device: the logical device.
  // Source: where the SPIR-V is.
  Shader(VkDevice Device, const ShaderSource &Source);

  // Destroys the shader module.
  ~Shader();

  Shader(const Shader &) = delete;
  Shader &operator=(const Shader &) = delete;

  // Takes over the module of another object, leaving it empty.
  // Other: the source.
  Shader(Shader &&Other) noexcept;

  // Destroys this module and takes over that of another object.
  // Other: the source.
  Shader &operator=(Shader &&Other) noexcept;

  // Returns the shader module; VK_NULL_HANDLE when empty.
  VkShaderModule GetModule() const { return m_Module; }

 private:
  VkDevice m_Device = VK_NULL_HANDLE;
  VkShaderModule m_Module = VK_NULL_HANDLE;
};

}  // namespace vkat::vk
