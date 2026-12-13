#pragma once
// LoRA adapter helpers shared by the CLI, the GUI and the control API (5.7.9):
// saved selection -> model entry, and the live adapter list of a running
// llama-server (GET /lora-adapters).

#include "gguf/ModelEntry.h"

#include <QString>
#include <QStringList>

namespace autotuner::gguf {

// _apply_persisted_lora_selection: `selection` is the settings entry
// {"adapters": [{"path", "scale", "enabled"}], "init_without_apply"}. Relative
// paths are looked up among the adapters found on disk, then beside the model.
void applyLoraSelection(ModelEntry &entry, const Json &selection);
// [{"path", "scale", "enabled"}] of the entry, as stored in the settings.
Json loraSelectionJson(const ModelEntry &entry);
QStringList missingLoraFiles(const ModelEntry &entry);

// Adapters the server is started with, in /lora-adapters order.
Json configuredLoras(const ModelEntry &entry);
// _normalise_live_lora_list: adds filename, name and the active flag.
Json normaliseLiveLoras(const Json &raw);
int activeLoraCount(const Json &adapters);

// "None (2 compatible)", "style.gguf @ 0.80", "3 loaded · 2 active (a@1, b@0.5)".
QString loraSummaryText(const ModelEntry &entry);

} // namespace autotuner::gguf
