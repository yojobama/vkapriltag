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

namespace apriltag_vulkan {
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

const std::unordered_map<std::string_view, size_t> &Index() {
  static const std::unordered_map<std::string_view, size_t> index = [] {
    std::unordered_map<std::string_view, size_t> m;
    for (size_t i = 0; i < std::size(kTable); ++i) m.emplace(kTable[i].name, i);
    return m;
  }();
  return index;
}

// The overrides, indexed as kTable.
struct Overrides {
  std::mutex mutex;
  std::optional<std::string> values[std::size(kTable)];
};
Overrides &TheOverrides() {
  static Overrides overrides;
  return overrides;
}

size_t IndexOf(const char *name) {
  const auto it = Index().find(name);
  if (it == Index().end()) throw std::logic_error(std::string("setting is not in the options registry: ") + name);
  return it->second;
}

// The process environment as "NAME=value" strings, null-terminated; may itself be null.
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

const char *OptionTypeName(OptionType type) {
  switch (type) {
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

const char *OptionCategoryName(OptionCategory category) {
  switch (category) {
    case C::kEnvironment: return "Environment variables";
    case C::kPlatform: return "Platform variables read";
    case C::kInternal: return "Internal settings";
  }
  return "";
}

const char *OptionPrecedenceName(OptionPrecedence precedence) {
  switch (precedence) {
    case P::kWins: return "overrides the field";
    case P::kAlone: return "no field";
    case P::kEnableOnly: return "can only enable";
    case P::kDisableOnly: return "can only disable";
    case P::kFallback: return "fallback";
  }
  return "";
}

std::string OptionsMarkdown() {
  std::string out;
  for (const bool internal : {false, true}) {
    out += internal ? "### Internal settings (`vk_eval --set name=value`)\n\n| Setting" : "### Environment variables\n\n| Variable";
    out += " | Type | Default | Configuration field | Precedence | Effect |\n| --- | --- | --- | --- | --- | --- |\n";
    for (const OptionDescriptor &d : kTable) {
      if ((d.category == C::kInternal) != internal) continue;
      out += "| `";
      out += d.name;
      out += "` | ";
      out += OptionTypeName(d.type);
      out += " | ";
      out += d.default_text;
      out += " | ";
      if (d.config[0] != '\0') {
        out += "`";
        out += d.config;
        out += "`";
      }
      out += " | ";
      out += OptionPrecedenceName(d.precedence);
      out += " | ";
      out += d.doc;
      out += " |\n";
    }
    out += "\n";
  }
  return out;
}

Options Options::Current() {
  Options o;
  o.values_.resize(std::size(kTable));
  Overrides &overrides = TheOverrides();
  std::lock_guard<std::mutex> lock(overrides.mutex);
  for (size_t i = 0; i < std::size(kTable); ++i) {
    if (kTable[i].category != C::kInternal) {
      if (const char *v = std::getenv(kTable[i].name)) o.values_[i] = v;
    }
    if (overrides.values[i]) o.values_[i] = overrides.values[i];
  }
  return o;
}

void Options::Override(const char *name, const char *value) {
  const size_t i = IndexOf(name);
  Overrides &overrides = TheOverrides();
  std::lock_guard<std::mutex> lock(overrides.mutex);
  if (value != nullptr) {
    overrides.values[i] = value;
  } else {
    overrides.values[i].reset();
  }
}

const std::optional<std::string> &Options::Raw(const char *name) const { return values_.at(IndexOf(name)); }

bool Options::Has(const char *name) const { return Raw(name).has_value(); }

bool Options::Bool(const char *name, bool fallback) const {
  const auto &v = Raw(name);
  return v ? (*v)[0] != '0' : fallback;
}

bool Options::Flag(const char *name) const {
  const auto &v = Raw(name);
  return v && !v->empty() && (*v)[0] != '0';
}

int Options::Int(const char *name, int fallback) const {
  const auto &v = Raw(name);
  return v ? std::atoi(v->c_str()) : fallback;
}

std::optional<long> Options::Long(const char *name) const {
  const auto &v = Raw(name);
  if (!v) return std::nullopt;
  return std::strtol(v->c_str(), nullptr, 10);
}

std::optional<unsigned long> Options::ULong(const char *name) const {
  const auto &v = Raw(name);
  if (!v) return std::nullopt;
  return std::strtoul(v->c_str(), nullptr, 10);
}

double Options::Float(const char *name, double fallback) const {
  const auto &v = Raw(name);
  return v ? std::atof(v->c_str()) : fallback;
}

std::optional<int> Options::StrictInt(const char *name) const {
  const auto &v = Raw(name);
  if (!v || v->empty()) return std::nullopt;
  char *end = nullptr;
  errno = 0;
  const long parsed = std::strtol(v->c_str(), &end, 10);
  if (end == v->c_str() || *end != '\0' || errno == ERANGE || parsed < INT_MIN || parsed > INT_MAX) {
    throw std::runtime_error(std::string(name) + "=" + *v + " is not an integer");
  }
  return static_cast<int>(parsed);
}

std::optional<std::pair<uint32_t, uint32_t>> Options::WxH(const char *name) const {
  const auto &v = Raw(name);
  if (!v || v->empty()) return std::nullopt;
  char *end = nullptr;
  const long w = std::strtol(v->c_str(), &end, 10);
  if (end == v->c_str() || *end != 'x' || w <= 0) return std::nullopt;
  const char *h_start = end + 1;
  const long h = std::strtol(h_start, &end, 10);
  if (end == h_start || *end != '\0' || h <= 0) return std::nullopt;
  return std::make_pair(static_cast<uint32_t>(w), static_cast<uint32_t>(h));
}

int Options::Choice(const char *name, std::initializer_list<const char *> values) const {
  const auto &v = Raw(name);
  if (!v) return -1;
  int i = 0;
  for (const char *candidate : values) {
    if (*v == candidate) return i;
    ++i;
  }
  return -1;
}

std::optional<std::string> Options::String(const char *name) const { return Raw(name); }

std::vector<std::string> IgnoredEnvironmentVariables() {
  std::vector<std::string> ignored;
  char **const environment = ProcessEnvironment();
  for (char **entry = environment; entry != nullptr && *entry != nullptr; ++entry) {
    const std::string_view text(*entry);
    const std::string_view name = text.substr(0, text.find('='));
    if (!name.starts_with("APRILTAG_VK_") && !name.starts_with("APRILTAG_CPU_")) continue;
    if (!Index().contains(name)) ignored.emplace_back(name);
  }
  return ignored;
}

void WarnIgnoredEnvironmentVariables() {
  static std::atomic<bool> warned{false};
  const std::vector<std::string> ignored = IgnoredEnvironmentVariables();
  if (ignored.empty() || warned.exchange(true)) return;
  std::string line = "vkapriltag: these environment variables no longer have an effect:";
  for (const std::string &name : ignored) line += " " + name;
  std::fprintf(stderr, "%s\n", line.c_str());
}

}  // namespace apriltag_vulkan
