#pragma once

// Captures chosen frames with RenderDoc's in-application API when the tool runs under RenderDoc
// (built with VKAPRILTAG_HAVE_RENDERDOC); otherwise every call does nothing.

#include <cstdint>
#include <cstdio>
#include <string>

#ifdef VKAPRILTAG_HAVE_RENDERDOC
#include <renderdoc_app.h>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#endif

namespace vkat::validate {

class RenderDocCapture {
 public:
  // `Frame` < 0 disables; `PathTemplate` empty keeps RenderDoc's default.
  RenderDocCapture(int Frame, const std::string &PathTemplate) : m_Frame(Frame) {
#ifdef VKAPRILTAG_HAVE_RENDERDOC
    if (m_Frame < 0) return;
    pRENDERDOC_GetAPI Get = nullptr;
#ifdef _WIN32
    if (HMODULE m = GetModuleHandleA("renderdoc.dll")) {
      Get = reinterpret_cast<pRENDERDOC_GetAPI>(GetProcAddress(m, "RENDERDOC_GetAPI"));
    }
#else
    if (void *m = dlopen("librenderdoc.so", RTLD_NOW | RTLD_NOLOAD)) {
      Get = reinterpret_cast<pRENDERDOC_GetAPI>(dlsym(m, "RENDERDOC_GetAPI"));
    }
#endif
    if (Get == nullptr || Get(eRENDERDOC_API_Version_1_6_0, reinterpret_cast<void **>(&m_pApi)) != 1) {
      m_pApi = nullptr;
      std::fprintf(stderr, "--renderdoc-capture: not running under RenderDoc; no capture taken\n");
      return;
    }
    if (!PathTemplate.empty()) m_pApi->SetCaptureFilePathTemplate(PathTemplate.c_str());
#else
    if (m_Frame >= 0) {
      std::fprintf(stderr, "--renderdoc-capture: built without renderdoc_app.h; no capture taken\n");
    }
#endif
  }

  void BeforeFrame(int Index) {
#ifdef VKAPRILTAG_HAVE_RENDERDOC
    if (m_pApi != nullptr && Index == m_Frame) m_pApi->StartFrameCapture(nullptr, nullptr);
#else
    (void)Index;
#endif
  }

  void AfterFrame(int Index) {
#ifdef VKAPRILTAG_HAVE_RENDERDOC
    if (m_pApi != nullptr && Index == m_Frame) {
      std::printf("RenderDoc capture of frame %d: %s\n", Index,
                  m_pApi->EndFrameCapture(nullptr, nullptr) == 1 ? "written" : "failed");
    }
#else
    (void)Index;
#endif
  }

 private:
  int m_Frame;
#ifdef VKAPRILTAG_HAVE_RENDERDOC
  RENDERDOC_API_1_6_0 *m_pApi = nullptr;
#endif
};

}  // namespace vkat::validate
