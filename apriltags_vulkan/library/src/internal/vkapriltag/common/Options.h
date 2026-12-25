#pragma once

#include <cstdint>
#include <initializer_list>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace apriltag_vulkan {

// The one place the library reads the environment. Every setting is a row of OptionTable(); using an
// unregistered name throws std::logic_error.
//
// Environment variables (and the platform ones) are read from the process environment. Internal settings
// are never read from it: Options::Override() sets them.
//
// Resolution: Options::Current() copies the environment variables and applies the overrides once; the
// accessors then read that copy. A detector, decoder or context takes one copy at construction. A
// process-wide static takes one at first use, so it is read once per process.

enum class OptionType { kBool, kInt, kFloat, kEnum, kString, kMask, kSize };
enum class OptionCategory { kEnvironment, kPlatform, kInternal };
// How a value relates to the configuration field it names.
enum class OptionPrecedence { kWins, kAlone, kEnableOnly, kDisableOnly, kFallback };

struct OptionDescriptor {
  const char *name;
  OptionType type;
  const char *default_text;  // the value used when unset; may depend on the device
  OptionCategory category;
  OptionPrecedence precedence;
  const char *config;  // the configuration field it overrides ("" if none)
  const char *doc;     // one line
};

// Every registered setting, grouped by category.
std::span<const OptionDescriptor> OptionTable();
const char *OptionTypeName(OptionType type);
const char *OptionCategoryName(OptionCategory category);
const char *OptionPrecedenceName(OptionPrecedence precedence);

// The switch reference as markdown: a table of environment variables and one of internal settings.
std::string OptionsMarkdown();

class Options {
 public:
  // The environment variables plus the overrides.
  static Options Current();
  // Sets a registered setting for the whole process, or removes the override if `value` is null. Thread safe.
  static void Override(const char *name, const char *value);

  // Set, even to an empty string.
  bool Has(const char *name) const;
  // Set: true unless the first character is '0' (an empty value is true); unset: `fallback`.
  bool Bool(const char *name, bool fallback) const;
  // Set, non-empty and not starting with '0'.
  bool Flag(const char *name) const;
  // Set: atoi of the value; unset: `fallback`.
  int Int(const char *name, int fallback) const;
  // Set: strtol / strtoul of the value (base 10, no error check).
  std::optional<long> Long(const char *name) const;
  std::optional<unsigned long> ULong(const char *name) const;
  // Set: atof of the value; unset: `fallback`.
  double Float(const char *name, double fallback) const;
  // Unset or empty: nothing. Otherwise the integer, or throws std::runtime_error if malformed.
  std::optional<int> StrictInt(const char *name) const;
  // "<w>x<h>" with both positive; nothing if unset or malformed.
  std::optional<std::pair<uint32_t, uint32_t>> WxH(const char *name) const;
  // Index in `values` of the exact value, or -1 (unset or not listed).
  int Choice(const char *name, std::initializer_list<const char *> values) const;
  // The raw value if set.
  std::optional<std::string> String(const char *name) const;

 private:
  const std::optional<std::string> &Raw(const char *name) const;
  std::vector<std::optional<std::string>> values_;
};

// The APRILTAG_VK_ and APRILTAG_CPU_ variables of the process environment that are not registered.
std::vector<std::string> IgnoredEnvironmentVariables();
// Prints one line naming them to stderr, the first time it finds any.
void WarnIgnoredEnvironmentVariables();

}  // namespace apriltag_vulkan
