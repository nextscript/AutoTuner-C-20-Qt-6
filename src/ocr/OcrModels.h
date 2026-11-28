#pragma once
// Port of ocr_workflow's model-family detection: OcrModelPreset, _PRESETS,
// ocr_model_family, is_ocr_model, ocr_model_preset, ocr_projector_warning.

#include "gguf/ModelEntry.h"

#include <QString>

#include <optional>

namespace autotuner::ocr {

struct OcrModelPreset {
    QString family;
    QString label;
    QString prompt;
    int maxTokens = 4096;
    int minLlamaBuild = 0;
    bool stripGrounding = false;
    QString notes;
};

std::optional<QString> ocrModelFamily(const gguf::ModelEntry &model);
bool isOcrModel(const gguf::ModelEntry &model);
const OcrModelPreset &ocrModelPreset(const gguf::ModelEntry &model);
const OcrModelPreset &presetForFamily(const QString &family);
QString ocrProjectorWarning(const gguf::ModelEntry &model);

} // namespace autotuner::ocr
