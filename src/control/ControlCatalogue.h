#pragma once
// Port of the qt_launcher control-API catalogue helpers: stable external
// model/runtime IDs, quant labels, backend classification, command parsing.

#include "control/ControlApi.h"
#include "gguf/ModelEntry.h"
#include "profiles/ModelProfile.h"

#include <optional>

namespace autotuner::control {

QString controlModelId(const QString &name, const QString &path);        // _control_model_id
QString controlQuantLabel(const QString &name);                          // _control_quant_label
QString controlRuntimeId(const QString &label);                          // _control_runtime_id
QString controlRuntimeBackend(const QString &label, const QString &binary); // _control_runtime_backend
std::optional<QString> commandValue(const QStringList &command, const QStringList &flags); // _command_value
std::optional<QString> extractServerApiKey(const QStringList &command);  // _extract_server_api_key
QStringList redactedCommandList(const QStringList &command);             // _redacted_command_list
QString redactedCommand(const QStringList &command);                     // _redacted_command

// _control_api_catalogue
QList<ApiModel> controlApiCatalogue(const QList<gguf::ModelEntry> &entries, const QList<profiles::ModelProfile> &profiles,
                                    const QString &defaultRuntimeId = {});

} // namespace autotuner::control
