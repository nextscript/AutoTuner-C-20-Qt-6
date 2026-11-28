#pragma once
// YAML -> ordered JSON conversion that reproduces PyYAML's SafeLoader
// (YAML 1.1) implicit scalar resolution: yes/no/on/off are booleans,
// 0x/0b/0-prefixed octal and sexagesimal integers, floats need a dot,
// "~"/null/empty are None. Quoted scalars always stay strings.

#include "core/PyCompat.h"

#include <QString>

#include <optional>
#include <string>

namespace autotuner::profiles {

// Parse a YAML document. Returns nullopt and sets *error on a syntax error.
// An empty document yields JSON null (PyYAML returns None).
std::optional<Json> parseYaml(const std::string &text, std::string *error = nullptr);

// Resolve one plain (unquoted) scalar exactly like PyYAML 1.1 would.
Json resolvePlainScalar(const std::string &value);

} // namespace autotuner::profiles
