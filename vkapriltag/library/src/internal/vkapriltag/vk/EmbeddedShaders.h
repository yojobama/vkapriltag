#pragma once

#include <cstddef>
#include <cstdint>

namespace vkat::vk {

// SPIR-V compiled into the binary at build time. With VKAPRILTAG_EMBED_SHADERS=OFF the table is
// empty and HasEmbeddedShaders() is false.
struct EmbeddedShader {
  const char *pName;      // shader base name, e.g. "decimate"
  const uint32_t *pCode;  // SPIR-V words
  size_t Bytes;           // byte count, always a multiple of 4
};

// Returns the embedded shader of that name, or nullptr if embedding is disabled or the name is unknown.
// pName: the shader base name, e.g. "decimate".
const EmbeddedShader *FindEmbeddedShader(const char *pName);

// Returns true when this build has shaders compiled into it.
bool HasEmbeddedShaders();

// Returns the build-time digest of every embedded shader's name and contents; 0 if embedding is disabled.
uint64_t EmbeddedShaderCorpusHash();

}  // namespace vkat::vk
