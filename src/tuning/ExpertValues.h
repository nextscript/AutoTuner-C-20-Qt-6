#pragma once
// Port of the qt_launcher.py module-level Expert helpers that turn a saved
// Expert snapshot ("values" / "pins") into a TunedConfig:
// _expert_sampling_from_values, _reasoning_flags_from_values, _split_extra_cli_flags,
// _format_extra_cli_flags,
// _expert_extras_from_values, _expert_load_mode_from_values,
// _expert_cascading_pins, apply_expert_values, expert_cfg_from_values,
// _is_turbo_kv_type. No widgets involved, so they live in the core library.

#include "core/PyCompat.h"
#include "tuning/TunedConfig.h"

#include <QSet>
#include <QStringList>

#include <optional>
#include <stdexcept>

namespace autotuner::tuning {

// Raised where the Python code raises TypeError/ValueError out of
// expert_cfg_from_values (the caller falls back to Auto).
struct ExpertValueError : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};

Json expertSamplingFromValues(const Json &vals);                       // may throw ExpertValueError
// thinkBudgetMin is emitted only with allowBudgetMin (the probed binary lists
// --reasoning-budget-min; mainline llama.cpp has no minimum).
QStringList reasoningFlagsFromValues(const Json &reasoning, const Json &thinkBudget,
                                     const Json &reasoningFormat = Json("auto"), const Json &thinkBudgetMessage = Json(""),
                                     const Json &thinkBudgetMin = Json(-1), bool allowBudgetMin = false);
// _split_extra_cli_flags: shlex.split(posix=False) with the outer quotes of a token removed;
// an unclosed quote falls back to a plain whitespace split.
QStringList splitExtraCliFlags(const QString &raw);
// _format_extra_cli_flags: quote tokens that contain whitespace.
QString formatExtraCliFlags(const QStringList &flags);
QStringList expertExtrasFromValues(const Json &vals);
QString expertLoadModeFromValues(const TunedConfig &cfg, const Json &vals);
Json expertCascadingPins(const Json &snapshot);
// editedNoncascading (5.8.0): when given, threads / batch_threads / batch / ubatch / load_mode
// are applied only for the keys the user edited; the rest keeps the auto-tuned plan.
TunedConfig &applyExpertValues(TunedConfig &cfg, const Json &vals, const QSet<QString> *editedNoncascading = nullptr);
// _snapshot_edited_noncascading (5.8.9): the edit set a saved snapshot recorded. Unset for older,
// measured and Control API snapshots, whose values all apply. Values kept in the native MoE mode
// count as edited (native-only).
std::optional<QSet<QString>> snapshotEditedNoncascading(const Json &snapshot);
// applyExpertValues with the edit set of `snapshot`: replays a saved Auto snapshot on a fresh plan.
TunedConfig &replayExpertSnapshot(TunedConfig &cfg, const Json &snapshot);
TunedConfig expertCfgFromValues(const TunedConfig &base, const Json &vals); // throws ExpertValueError
bool isTurboKvType(const QString &value);

} // namespace autotuner::tuning
