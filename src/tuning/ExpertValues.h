#pragma once
// Port of the qt_launcher.py module-level Expert helpers that turn a saved
// Expert snapshot ("values" / "pins") into a TunedConfig:
// _expert_sampling_from_values, _reasoning_flags_from_values,
// _expert_extras_from_values, _expert_load_mode_from_values,
// _expert_cascading_pins, apply_expert_values, expert_cfg_from_values,
// _is_turbo_kv_type. No widgets involved, so they live in the core library.

#include "core/PyCompat.h"
#include "tuning/TunedConfig.h"

#include <QStringList>

#include <stdexcept>

namespace autotuner::tuning {

// Raised where the Python code raises TypeError/ValueError out of
// expert_cfg_from_values (the caller falls back to Auto).
struct ExpertValueError : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};

Json expertSamplingFromValues(const Json &vals);                       // may throw ExpertValueError
QStringList reasoningFlagsFromValues(const Json &reasoning, const Json &thinkBudget);
QStringList expertExtrasFromValues(const Json &vals);
QString expertLoadModeFromValues(const TunedConfig &cfg, const Json &vals);
Json expertCascadingPins(const Json &snapshot);
TunedConfig &applyExpertValues(TunedConfig &cfg, const Json &vals);
TunedConfig expertCfgFromValues(const TunedConfig &base, const Json &vals); // throws ExpertValueError
bool isTurboKvType(const QString &value);

} // namespace autotuner::tuning
