#include "vkapriltag/vk/Shader.h"

#include <fstream>
#include <stdexcept>
#include <vector>

#include "vkapriltag/vk/Context.h"

namespace vkat::vk {

namespace {
// Returns the contents of a file. Throws std::runtime_error if it cannot be opened.
// Path: the file.
std::vector<char> ReadFile(const std::string &Path) {
  std::ifstream File(Path, std::ios::ate | std::ios::binary);
  if (!File.is_open()) {
    throw std::runtime_error("Failed to open shader file: " + Path);
  }
  size_t Size = static_cast<size_t>(File.tellg());
  std::vector<char> Buffer(Size);
  File.seekg(0);
  File.read(Buffer.data(), static_cast<std::streamsize>(Size));
  return Buffer;
}
}  // namespace

Shader::Shader(VkDevice Device, const ShaderSource &Source) : m_Device(Device) {
  VkShaderModuleCreateInfo CreateInfo{};
  CreateInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;

  // Kept alive until vkCreateShaderModule returns.
  std::vector<char> FileContents;

  if (Source.IsEmbedded()) {
    CreateInfo.codeSize = Source.Bytes;
    CreateInfo.pCode = Source.pCode;
  } else {
    FileContents = ReadFile(Source.Path);
    CreateInfo.codeSize = FileContents.size();
    CreateInfo.pCode = reinterpret_cast<const uint32_t *>(FileContents.data());
  }

  if (CreateInfo.codeSize == 0 || CreateInfo.codeSize % 4 != 0) {
    throw std::runtime_error("Shader SPIR-V size is not a nonzero multiple of 4: " + Source.Label);
  }

  CheckVk(vkCreateShaderModule(m_Device, &CreateInfo, nullptr, &m_Module),
          "vkCreateShaderModule");
}

Shader::~Shader() {
  if (m_Module) vkDestroyShaderModule(m_Device, m_Module, nullptr);
}

Shader::Shader(Shader &&Other) noexcept : m_Device(Other.m_Device), m_Module(Other.m_Module) {
  Other.m_Module = VK_NULL_HANDLE;
}

Shader &Shader::operator=(Shader &&Other) noexcept {
  if (this != &Other) {
    if (m_Module) vkDestroyShaderModule(m_Device, m_Module, nullptr);
    m_Device = Other.m_Device;
    m_Module = Other.m_Module;
    Other.m_Module = VK_NULL_HANDLE;
  }
  return *this;
}

}  // namespace vkat::vk
