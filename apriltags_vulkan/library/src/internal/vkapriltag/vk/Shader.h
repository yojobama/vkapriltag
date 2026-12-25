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
  ShaderSource(std::string SpvPath) : Path(SpvPath), Label(std::move(SpvPath)) {}
  ShaderSource(const uint32_t *pSpvCode, size_t SpvBytes, std::string SpvLabel)
      : pCode(pSpvCode), Bytes(SpvBytes), Label(std::move(SpvLabel)) {}

  bool IsEmbedded() const { return pCode != nullptr; }

  std::string Path;  // used when code == nullptr
  const uint32_t *pCode = nullptr;
  size_t Bytes = 0;
  std::string Label;  // for diagnostics; the path, or the shader name
};

// Wraps a VkShaderModule built from SPIR-V.
class Shader {
 public:
  Shader() = default;
  Shader(VkDevice Device, const ShaderSource &Source);
  ~Shader();

  Shader(const Shader &) = delete;
  Shader &operator=(const Shader &) = delete;
  Shader(Shader &&Other) noexcept;
  Shader &operator=(Shader &&Other) noexcept;

  VkShaderModule GetModule() const { return m_Module; }

 private:
  VkDevice m_Device = VK_NULL_HANDLE;
  VkShaderModule m_Module = VK_NULL_HANDLE;
};

}  // namespace vkat::vk
