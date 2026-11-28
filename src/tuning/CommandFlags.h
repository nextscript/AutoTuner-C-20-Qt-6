#pragma once
// Port of tuner.py's llama.cpp CLI compatibility helpers:
// _ARG_FLAGS_WITH_VALUES, _REPEATABLE_VALUE_FLAGS, _FLAG_ALIAS_GROUPS,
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

// qwen4exp QSA graph buffers (VRAM GB, RAM GB) and per-tier ubatch.
int qwen4expUbatchForTarget(const QString &targetName);
std::pair<double, double> qwen4expComputeBuffersGb(long long ctx, long long ubatch = 256, long long nParallel = 1);

} // namespace autotuner::tuning
