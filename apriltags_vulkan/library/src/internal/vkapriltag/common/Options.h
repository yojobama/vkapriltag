#pragma once

#include <cstdint>
#include <initializer_list>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace vkat {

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
  const char *pName;
  OptionType Type;
  const char *pDefaultText;  // the value used when unset; may depend on the device
  OptionCategory Category;
  OptionPrecedence Precedence;
  const char *pConfig;  // the configuration field it overrides ("" if none)
  const char *pDoc;     // one line
};

// Returns every registered setting, grouped by category.
std::span<const OptionDescriptor> OptionTable();

// Returns the name of a setting's value type as shown in the switch reference.
// Type: the value type; an unlisted value gives an empty string.
const char *OptionTypeName(OptionType Type);

// Returns the heading of a setting category.
// Category: the category; an unlisted value gives an empty string.
const char *OptionCategoryName(OptionCategory Category);

// Returns the words for how a setting relates to its configuration field.
// Precedence: the relation; an unlisted value gives an empty string.
const char *OptionPrecedenceName(OptionPrecedence Precedence);

// Returns the switch reference as markdown: a table of environment variables and one of internal settings.
std::string OptionsMarkdown();

class Options {
 public:
  // Returns a copy of the environment variables with the overrides applied.
  static Options Current();

  // Sets or removes the override of a registered setting for the whole process. Thread safe.
  // pName: the registered name of the setting; an unknown one throws std::logic_error.
  // pValue: the value text; null removes the override.
  static void Override(const char *pName, const char *pValue);

  // Returns true if the setting is set, even to an empty string.
  // pName: the registered name of the setting.
  bool Has(const char *pName) const;

  // Returns true if the set value does not start with '0' (an empty value is true).
  // pName: the registered name of the setting.
  // Fallback: returned when the setting is unset.
  bool Bool(const char *pName, bool Fallback) const;

  // Returns true if the value is set, non-empty and does not start with '0'.
  // pName: the registered name of the setting.
  bool Flag(const char *pName) const;

  // Returns atoi of the value.
  // pName: the registered name of the setting.
  // Fallback: returned when the setting is unset.
  int Int(const char *pName, int Fallback) const;

  // Returns strtol of the value (base 10, no error check), or nothing when unset.
  // pName: the registered name of the setting.
  std::optional<long> Long(const char *pName) const;

  // Returns strtoul of the value (base 10, no error check), or nothing when unset.
  // pName: the registered name of the setting.
  std::optional<unsigned long> ULong(const char *pName) const;

  // Returns atof of the value.
  // pName: the registered name of the setting.
  // Fallback: returned when the setting is unset.
  double Float(const char *pName, double Fallback) const;

  // Returns the value as an integer, or nothing when unset or empty. Throws std::runtime_error if it is malformed or
  // out of range.
  // pName: the registered name of the setting.
  std::optional<int> StrictInt(const char *pName) const;

  // Returns the width and height of a "<w>x<h>" value with both positive, or nothing if unset or malformed.
  // pName: the registered name of the setting.
  std::optional<std::pair<uint32_t, uint32_t>> WxH(const char *pName) const;

  // Returns the index in `Values` of the exact value, or -1 when unset or not listed.
  // pName: the registered name of the setting.
  // Values: the accepted value texts.
  int Choice(const char *pName, std::initializer_list<const char *> Values) const;

  // Returns the raw value, or nothing when unset.
  // pName: the registered name of the setting.
  std::optional<std::string> String(const char *pName) const;

 private:
  // Returns the stored value of a setting; empty when unset.
  // pName: the registered name of the setting; an unknown one throws std::logic_error.
  const std::optional<std::string> &Raw(const char *pName) const;
  std::vector<std::optional<std::string>> m_Values;
};

// Returns the names of the APRILTAG_VK_ and APRILTAG_CPU_ variables of the process environment that are not registered.
std::vector<std::string> IgnoredEnvironmentVariables();

// Prints one line naming the unregistered variables to stderr, the first time it finds any.
void WarnIgnoredEnvironmentVariables();

}  // namespace vkat
