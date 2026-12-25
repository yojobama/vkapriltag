#include "vkapriltag/common/Options.h"

#include <atomic>
#include <cerrno>
#include <climits>
#include <cstdlib>
#include <cstdio>
#include <iterator>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <unordered_map>

#if defined(__APPLE__)
#include <crt_externs.h>
#elif !defined(_WIN32)
extern char **environ;
#endif

namespace vkat {
namespace {

using T = OptionType;
using C = OptionCategory;
using P = OptionPrecedence;

// Grouped by category; within a group, by the file that reads them.
const OptionDescriptor kTable[] = {
    // --- Environment variables. ---
    {"APRILTAG_VK_ALLOW_CPU", T::kBool, "off", C::kEnvironment, P::kEnableOnly, "ContextOptions::allow_cpu_device",
     "Permit a software Vulkan device (benchmarking and CI only)."},
    {"APRILTAG_VK_DEVICE", T::kInt, "-1 (best score)", C::kEnvironment, P::kWins, "ContextOptions::device_index",
     "Pick a physical device by index."},
    {"APRILTAG_VK_PIPELINE_CACHE", T::kBool, "on", C::kEnvironment, P::kDisableOnly, "ContextOptions::use_pipeline_cache",
     "Any value other than a non-zero one disables the on-disk pipeline cache."},
    {"APRILTAG_VK_CACHE_DIR", T::kString, "platform cache directory", C::kEnvironment, P::kAlone, "",
     "Directory of the on-disk pipeline cache."},
    {"APRILTAG_VK_VALIDATION", T::kBool, "off", C::kEnvironment, P::kEnableOnly, "ContextOptions::enable_validation",
     "Enable the Khronos validation layer if installed."},
    {"APRILTAG_VK_TIMESTAMPS", T::kInt, "off", C::kEnvironment, P::kAlone, "",
     "Non-zero emits the per-dispatch GPU timestamp breakdown (tracing also enables it)."},
    {"APRILTAG_VK_TRACE", T::kString, "off", C::kEnvironment, P::kAlone, "",
     "Write a Chrome-trace JSON of the CPU and GPU spans to this file."},

    // --- Platform variables the library reads (not APRILTAG switches). ---
    {"LOCALAPPDATA", T::kString, "unset", C::kPlatform, P::kFallback, "",
     "Windows: the pipeline cache is kept under %LOCALAPPDATA%\\vkapriltag."},
    {"XDG_CACHE_HOME", T::kString, "unset", C::kPlatform, P::kFallback, "",
     "Elsewhere: the pipeline cache is kept under $XDG_CACHE_HOME/vkapriltag."},
    {"HOME", T::kString, "unset", C::kPlatform, P::kFallback, "",
     "Elsewhere, without XDG_CACHE_HOME: the cache is kept under $HOME/.cache/vkapriltag."},

    // --- Internal settings: set through Options::Override, never read from the environment. ---
    {"quadfit", T::kEnum, "dp", C::kInternal, P::kWins, "DetectorConfig::quad_fit_method",
     "Corner seeding: dp or peaks (other values are ignored)."},
    {"box_decimate", T::kBool, "on", C::kInternal, P::kWins, "DetectorConfig::box_decimate",
     "Average each decimation block instead of copying its top-left pixel."},
    {"adaptive_floor", T::kFloat, "2.0", C::kInternal, P::kWins, "DetectorConfig::adaptive_floor_scale",
     "Contrast floor as a multiple of the frame's median block range; 0 keeps the fixed floor."},
    {"max_points", T::kInt, "0 (dense worst case)", C::kInternal, P::kWins, "DetectorConfig::max_boundary_points",
     "Cap on boundary points per frame; must be positive."},
    {"sort_wg", T::kInt, "device maximum (256 integrated, 1024 other)", C::kInternal, P::kAlone, "",
     "Workgroup size of the point sort."},
    {"sort_split", T::kInt, "1024 (bounded by shared memory)", C::kInternal, P::kAlone, "",
     "Blobs above this many points are sorted in runs of this length (power of two)."},
    {"sort_counting", T::kBool, "on for integrated GPUs, off with sort_split", C::kInternal, P::kAlone, "",
     "Sort blobs of more than 256 points by counting points per angle bin, in place of runs and merges."},
    {"sort_rank_all", T::kInt, "256", C::kInternal, P::kAlone, "",
     "Blobs of at most this many points are sorted by ranking every key; 0 disables."},
    {"keepalive_ms", T::kInt, "-1 (6 integrated, 0 other)", C::kInternal, P::kWins, "DetectorConfig::keepalive_ms",
     "Milliseconds between keep-alive dispatches; 0 disables."},
    {"prewarm_lead_us", T::kInt, "-1 (3000)", C::kInternal, P::kWins, "DetectorConfig::prewarm_lead_us",
     "Microseconds before the next frame is due that a pre-warm burst starts; 0 disables."},
    {"fuse_submits", T::kBool, "on when the readbacks are direct", C::kInternal, P::kDisableOnly, "",
     "Record the last three submissions of a frame as one; 0 keeps the unfused flow."},
    {"uf_verify", T::kBool, "off", C::kInternal, P::kAlone, "",
     "Run a second merge that checks the labelling converged, with a retry path."},
    {"prerecord", T::kBool, "on when fused without a transfer lane", C::kInternal, P::kDisableOnly, "",
     "Replay pre-recorded command buffers; 0 records every frame."},
    {"cpu_decimate", T::kBool, "on where the decimated buffer is mapped", C::kInternal, P::kDisableOnly, "",
     "Decimate on the CPU while uploading, instead of uploading the frame and decimating on the GPU; 0 keeps the GPU decimation."},
    {"dot", T::kBool, "on where supported", C::kInternal, P::kDisableOnly, "",
     "Integer dot product box decimation; 0 uses the plain shader."},
    {"fused_threshold", T::kBool, "on with 8-bit storage", C::kInternal, P::kDisableOnly, "",
     "Fused block min/max and threshold; 0 keeps the separate passes."},
    {"uf_init_scan", T::kBool, "on where supported", C::kInternal, P::kDisableOnly, "",
     "Initialise the labelling with a workgroup scan; 0 uses uf_init and a compression."},
    {"count_runs", T::kBool, "on for integrated GPUs", C::kInternal, P::kAlone, "",
     "Count blob sizes per run piece (needs the init scan)."},
    {"bit_runs", T::kBool, "on for integrated GPUs", C::kInternal, P::kAlone, "",
     "Label run starts found on bit masks instead of pixels (needs sparse labelling and a width of at least 4)."},
    {"sparse", T::kBool, "on", C::kInternal, P::kWins, "DetectorConfig::sparse_labelling",
     "Dispatch the labelling over the cells that hold contrast only (needs fused threshold, init scan, count runs)."},
    {"merge_x4", T::kBool, "on for integrated GPUs", C::kInternal, P::kAlone, "",
     "Merge four pixels per thread (needs 8-bit storage and a width divisible by 4)."},
    {"merge_band", T::kInt, "8 discrete, 0 integrated or sparse", C::kInternal, P::kAlone, "",
     "Rows merged in bands of this many (power of two) before the band boundaries; 0 is one pass."},
    {"lean_tail", T::kMask, "3 integrated, 0 other", C::kInternal, P::kAlone, "",
     "Leaner tail: bit 1 fixed-grid kernels, bit 2 offsets from select."},
    {"wg", T::kInt, "device", C::kInternal, P::kWins, "ContextOptions::workgroup_size_override",
     "1D workgroup size (power of two, clamped to limits); must be positive."},
    {"wg2d", T::kSize, "device", C::kInternal, P::kWins, "ContextOptions::workgroup_size_2d_x/y",
     "2D workgroup size as <w>x<h>."},
    {"force_no_8bit", T::kBool, "off", C::kInternal, P::kEnableOnly, "ContextOptions::force_no_8bit_storage",
     "Use the 32-bit-per-pixel shader family even where 8-bit storage exists."},
    {"force_no_subgroup", T::kBool, "off", C::kInternal, P::kEnableOnly, "ContextOptions::force_no_subgroup",
     "Use the scalar shader variants even where subgroup operations exist."},
    {"force_no_int64_atomic", T::kBool, "off", C::kInternal, P::kEnableOnly, "ContextOptions::force_no_int64_atomics",
     "Use the 32-bit atomic extents reduction."},
    {"force_no_conditional_rendering", T::kBool, "off", C::kInternal, P::kEnableOnly,
     "ContextOptions::force_no_conditional_rendering", "Skip converged compression passes with the in-shader guard."},
    {"max_invocations", T::kInt, "device", C::kInternal, P::kWins, "ContextOptions::max_invocations_override",
     "Pretend the device caps workgroups at this many invocations; must be positive."},
    {"gpu_polish_tags", T::kInt, "16", C::kInternal, P::kAlone, "",
     "Tags the last frame must have had for the GPU to polish this one."},
    {"gpu_polish_quota", T::kInt, "0", C::kInternal, P::kAlone, "",
     "Tags the GPU polishes per frame; 0 balances them against the CPU."},
};

// Returns the map from each setting's name to its row in kTable, built on first use.
const std::unordered_map<std::string_view, size_t> &Index() {
  static const std::unordered_map<std::string_view, size_t> s_Index = [] {
    std::unordered_map<std::string_view, size_t> m;
    for (size_t i = 0; i < std::size(kTable); ++i) m.emplace(kTable[i].pName, i);
    return m;
  }();
  return s_Index;
}

// The overrides, indexed as kTable.
struct Overrides {
  std::mutex Mutex;
  std::optional<std::string> Values[std::size(kTable)];
};

// Returns the process-wide overrides.
Overrides &TheOverrides() {
  static Overrides s_Overrides;
  return s_Overrides;
}

// Returns the row of a setting in kTable. Throws std::logic_error if the name is not registered.
// pName: the name of the setting.
size_t IndexOf(const char *pName) {
  const auto it = Index().find(pName);
  if (it == Index().end()) throw std::logic_error(std::string("setting is not in the options registry: ") + pName);
  return it->second;
}

// Returns the process environment as a null-terminated array of "NAME=value" strings; the array may itself be null.
char **ProcessEnvironment() {
#if defined(_WIN32)
  return _environ;
#elif defined(__APPLE__)
  return *_NSGetEnviron();
#else
  return environ;
#endif
}

}  // namespace

std::span<const OptionDescriptor> OptionTable() { return kTable; }

const char *OptionTypeName(OptionType Type) {
  switch (Type) {
    case T::kBool: return "bool";
    case T::kInt: return "int";
    case T::kFloat: return "float";
    case T::kEnum: return "enum";
    case T::kString: return "string";
    case T::kMask: return "bit mask";
    case T::kSize: return "WxH";
  }
  return "";
}

const char *OptionCategoryName(OptionCategory Category) {
  switch (Category) {
    case C::kEnvironment: return "Environment variables";
    case C::kPlatform: return "Platform variables read";
    case C::kInternal: return "Internal settings";
  }
  return "";
}

const char *OptionPrecedenceName(OptionPrecedence Precedence) {
  switch (Precedence) {
    case P::kWins: return "overrides the field";
    case P::kAlone: return "no field";
    case P::kEnableOnly: return "can only enable";
    case P::kDisableOnly: return "can only disable";
    case P::kFallback: return "fallback";
  }
  return "";
}

std::string OptionsMarkdown() {
  std::string Out;
  for (const bool Internal : {false, true}) {
    Out += Internal ? "### Internal settings (`vk_eval --set name=value`)\n\n| Setting" : "### Environment variables\n\n| Variable";
    Out += " | Type | Default | Configuration field | Precedence | Effect |\n| --- | --- | --- | --- | --- | --- |\n";
    for (const OptionDescriptor &d : kTable) {
      if ((d.Category == C::kInternal) != Internal) continue;
      Out += "| `";
      Out += d.pName;
      Out += "` | ";
      Out += OptionTypeName(d.Type);
      Out += " | ";
      Out += d.pDefaultText;
      Out += " | ";
      if (d.pConfig[0] != '\0') {
        Out += "`";
        Out += d.pConfig;
        Out += "`";
      }
      Out += " | ";
      Out += OptionPrecedenceName(d.Precedence);
      Out += " | ";
      Out += d.pDoc;
      Out += " |\n";
    }
    Out += "\n";
  }
  return Out;
}

Options Options::Current() {
  Options o;
  o.m_Values.resize(std::size(kTable));
  Overrides &OverrideSet = TheOverrides();
  std::lock_guard<std::mutex> Lock(OverrideSet.Mutex);
  for (size_t i = 0; i < std::size(kTable); ++i) {
    if (kTable[i].Category != C::kInternal) {
      if (const char *v = std::getenv(kTable[i].pName)) o.m_Values[i] = v;
    }
    if (OverrideSet.Values[i]) o.m_Values[i] = OverrideSet.Values[i];
  }
  return o;
}

void Options::Override(const char *pName, const char *pValue) {
  const size_t i = IndexOf(pName);
  Overrides &OverrideSet = TheOverrides();
  std::lock_guard<std::mutex> Lock(OverrideSet.Mutex);
  if (pValue != nullptr) {
    OverrideSet.Values[i] = pValue;
  } else {
    OverrideSet.Values[i].reset();
  }
}

const std::optional<std::string> &Options::Raw(const char *pName) const { return m_Values.at(IndexOf(pName)); }

bool Options::Has(const char *pName) const { return Raw(pName).has_value(); }

bool Options::Bool(const char *pName, bool Fallback) const {
  const auto &v = Raw(pName);
  return v ? (*v)[0] != '0' : Fallback;
}

bool Options::Flag(const char *pName) const {
  const auto &v = Raw(pName);
  return v && !v->empty() && (*v)[0] != '0';
}

int Options::Int(const char *pName, int Fallback) const {
  const auto &v = Raw(pName);
  return v ? std::atoi(v->c_str()) : Fallback;
}

std::optional<long> Options::Long(const char *pName) const {
  const auto &v = Raw(pName);
  if (!v) return std::nullopt;
  return std::strtol(v->c_str(), nullptr, 10);
}

std::optional<unsigned long> Options::ULong(const char *pName) const {
  const auto &v = Raw(pName);
  if (!v) return std::nullopt;
  return std::strtoul(v->c_str(), nullptr, 10);
}

double Options::Float(const char *pName, double Fallback) const {
  const auto &v = Raw(pName);
  return v ? std::atof(v->c_str()) : Fallback;
}

std::optional<int> Options::StrictInt(const char *pName) const {
  const auto &v = Raw(pName);
  if (!v || v->empty()) return std::nullopt;
  char *pEnd = nullptr;
  errno = 0;
  const long Parsed = std::strtol(v->c_str(), &pEnd, 10);
  if (pEnd == v->c_str() || *pEnd != '\0' || errno == ERANGE || Parsed < INT_MIN || Parsed > INT_MAX) {
    throw std::runtime_error(std::string(pName) + "=" + *v + " is not an integer");
  }
  return static_cast<int>(Parsed);
}

std::optional<std::pair<uint32_t, uint32_t>> Options::WxH(const char *pName) const {
  const auto &v = Raw(pName);
  if (!v || v->empty()) return std::nullopt;
  char *pEnd = nullptr;
  const long w = std::strtol(v->c_str(), &pEnd, 10);
  if (pEnd == v->c_str() || *pEnd != 'x' || w <= 0) return std::nullopt;
  const char *pHStart = pEnd + 1;
  const long h = std::strtol(pHStart, &pEnd, 10);
  if (pEnd == pHStart || *pEnd != '\0' || h <= 0) return std::nullopt;
  return std::make_pair(static_cast<uint32_t>(w), static_cast<uint32_t>(h));
}

int Options::Choice(const char *pName, std::initializer_list<const char *> Values) const {
  const auto &v = Raw(pName);
  if (!v) return -1;
  int i = 0;
  for (const char *pCandidate : Values) {
    if (*v == pCandidate) return i;
    ++i;
  }
  return -1;
}

std::optional<std::string> Options::String(const char *pName) const { return Raw(pName); }

std::vector<std::string> IgnoredEnvironmentVariables() {
  std::vector<std::string> Ignored;
  char **const pEnvironment = ProcessEnvironment();
  for (char **pEntry = pEnvironment; pEntry != nullptr && *pEntry != nullptr; ++pEntry) {
    const std::string_view Text(*pEntry);
    const std::string_view Name = Text.substr(0, Text.find('='));
    if (!Name.starts_with("APRILTAG_VK_") && !Name.starts_with("APRILTAG_CPU_")) continue;
    if (!Index().contains(Name)) Ignored.emplace_back(Name);
  }
  return Ignored;
}

void WarnIgnoredEnvironmentVariables() {
  static std::atomic<bool> s_Warned{false};
  const std::vector<std::string> Ignored = IgnoredEnvironmentVariables();
  if (Ignored.empty() || s_Warned.exchange(true)) return;
  std::string Line = "vkapriltag: these environment variables no longer have an effect:";
  for (const std::string &Name : Ignored) Line += " " + Name;
  std::fprintf(stderr, "%s\n", Line.c_str());
}

}  // namespace vkat
