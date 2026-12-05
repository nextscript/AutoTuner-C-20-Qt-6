#pragma once
// Port of tuner.py's llama.cpp CLI compatibility helpers:
// _ARG_FLAGS_WITH_VALUES, _ARG_FLAGS_WITH_TWO_VALUES, _REPEATABLE_VALUE_FLAGS, _FLAG_ALIAS_GROUPS,
// _MERGE_ALIAS_GROUPS, ServerHelpOption / parse_server_help_options,
// _FLAG_RE, _expand_supported_flag_aliases, _flag_name,
// _filter_command_for_supported_flags, _probe_supported_flags.

#include <QSet>
#include <QString>
#include <QStringList>

#include <optional>
#include <utility>

namespace autotuner::tuning {

const QSet<QString> &argFlagsWithValues();
const QSet<QString> &repeatableValueFlags();
const QList<QSet<QString>> &flagAliasGroups();
// _ARG_FLAGS_WITH_TWO_VALUES (START END) and _MERGE_ALIAS_GROUPS (only for merging).
const QSet<QString> &argFlagsWithTwoValues();
const QList<QSet<QString>> &mergeAliasGroups();

// re.findall(_FLAG_RE, text)
QSet<QString> findFlags(const QString &text);
bool isFlagToken(const QString &token); // _FLAG_RE.match and not "-"/"--"
QSet<QString> expandSupportedFlagAliases(const QSet<QString> &flags);
QString flagName(const QString &token);

// (filtered command, removed chunks)
std::pair<QStringList, QStringList> filterCommandForSupportedFlags(const QStringList &cmd,
                                                                   const QSet<QString> &supportedFlags);

// _probe_supported_flags: `<binary> --help` (merged output, 6 s timeout,
// exit code 0 required), cached by (path, mtime, size). nullopt = unknown.
std::optional<QSet<QString>> probeSupportedFlags(const QString &binary);

// ServerHelpOption: one option of a `llama-server --help` dump (live flag browser).
struct ServerHelpOption {
    QString section;
    QStringList flags;
    QString valueHint;
    QString description;
    bool isRemoved = false;
    // Canonical long --flag (not --no-...), else any --flag, else the first spelling.
    QString primaryFlag() const;
    bool takesValue() const { return !valueHint.trimmed().isEmpty(); }
};
QList<ServerHelpOption> parseServerHelpOptions(const QString &helpText);
// Native-only: ready-made values for flags whose value is a free pattern (flag
// browser "Examples"), e.g. --override-tensor per_layer_token_embd=CPU.
struct FlagValuePreset {
    QString value;
    QString note;
};
QList<FlagValuePreset> flagValuePresets(const QString &primaryFlag);
// probe_server_help_options: parsed `<binary> --help` (cached by path, mtime and size).
QList<ServerHelpOption> probeServerHelpOptions(const QString &binary);

// qwen4exp QSA graph buffers (VRAM GB, RAM GB) and per-tier ubatch.
int qwen4expUbatchForTarget(const QString &targetName);
std::pair<double, double> qwen4expComputeBuffersGb(long long ctx, long long ubatch = 512, long long nParallel = 1);
// The context-independent part and the per-context-token slope of the above.
std::pair<double, double> qwen4expComputeBuffersBaseGb();
std::pair<double, double> qwen4expComputeBuffersPerCtxGb(long long ubatch, long long nParallel = 1);

} // namespace autotuner::tuning
