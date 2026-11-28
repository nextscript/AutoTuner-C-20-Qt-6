#include "ocr/OcrModels.h"

#include "gguf/MetadataCache.h"

#include <QFileInfo>

#include <map>

namespace autotuner::ocr {

namespace {

const std::map<QString, OcrModelPreset> &presets()
{
    static const std::map<QString, OcrModelPreset> table = [] {
        std::map<QString, OcrModelPreset> t;
        auto add = [&](OcrModelPreset p) { t[p.family] = std::move(p); };
        add({QStringLiteral("unlimited-ocr"), QStringLiteral("Unlimited OCR"), QStringLiteral("document parsing."), 4096,
             10287, true,
             QStringLiteral("Uses b10287+'s corrected 32-tile preprocessing and b10285+'s multi-row DeepSeek-OCR "
                            "batching. PDF and Office pages are rendered before inference.")});
        add({QStringLiteral("deepseek-ocr"), QStringLiteral("DeepSeek OCR"), QStringLiteral("Free OCR."), 4096, 0, true,
             {}});
        add({QStringLiteral("paddleocr-vl"), QStringLiteral("PaddleOCR-VL"), QStringLiteral("OCR:"), 4096, 0, false, {}});
        add({QStringLiteral("glm-ocr"), QStringLiteral("GLM-OCR"), QStringLiteral("Text Recognition:"), 4096, 0, false,
             {}});
        add({QStringLiteral("dots-ocr"), QStringLiteral("Dots.OCR"),
             QStringLiteral("Extract the text content from this image."), 4096, 0, false, {}});
        add({QStringLiteral("hunyuan-ocr"), QStringLiteral("HunyuanOCR"), QStringLiteral("OCR"), 4096, 0, false, {}});
        add({QStringLiteral("lighton-ocr"), QStringLiteral("LightOnOCR"), QString(), 4096, 0, false, {}});
        add({QStringLiteral("qianfan-ocr"), QStringLiteral("Qianfan-OCR"),
             QStringLiteral("Parse this document to Markdown."), 4096, 0, false, {}});
        add({QStringLiteral("docling"), QStringLiteral("Docling vision"),
             QStringLiteral("Convert this document page to clean Markdown."), 4096, 0, false, {}});
        add({QStringLiteral("generic-ocr"), QStringLiteral("OCR / document vision"),
             QStringLiteral("Extract all text from this document image as clean Markdown. Preserve headings, lists, "
                            "tables, and reading order."),
             4096, 0, false, {}});
        return t;
    }();
    return table;
}

// _model_search_text
std::pair<QString, QString> searchText(const gguf::ModelEntry &model)
{
    const Json &md = model.metadata;
    const QString name = model.name;
    QString generalName;
    if (const Json *v = py::get(md, "general.name"))
        generalName = QString::fromStdString(py::strOrEmpty(*v));
    QString arch;
    if (const Json *v = py::get(md, "general.architecture"))
        arch = QString::fromStdString(py::strOrEmpty(*v));
    else
        arch = model.architecture();
    return {(name + QLatin1Char(' ') + generalName).toLower(), arch.toLower().trimmed()};
}

} // namespace

std::optional<QString> ocrModelFamily(const gguf::ModelEntry &model)
{
    const auto [text, arch] = searchText(model);
    auto has = [](const QString &s, const char *needle) { return s.contains(QLatin1String(needle)); };
    if (has(text, "unlimited") && has(text, "ocr"))
        return QStringLiteral("unlimited-ocr");
    if ((has(text, "deepseek") && has(text, "ocr")) || (has(arch, "deepseek") && has(arch, "ocr")))
        return QStringLiteral("deepseek-ocr");
    if (has(text, "paddleocr") || has(arch, "paddleocr"))
        return QStringLiteral("paddleocr-vl");
    if ((has(text, "glm") && has(text, "ocr")) || has(arch, "glm-ocr"))
        return QStringLiteral("glm-ocr");
    if (has(text, "dots.ocr") || has(text, "dots-ocr") || has(arch, "dotsocr"))
        return QStringLiteral("dots-ocr");
    if ((has(text, "hunyuan") && has(text, "ocr")) || has(arch, "hunyuan-ocr"))
        return QStringLiteral("hunyuan-ocr");
    if (has(text, "lightonocr") || has(text, "lighton-ocr"))
        return QStringLiteral("lighton-ocr");
    if (has(text, "qianfan") && has(text, "ocr"))
        return QStringLiteral("qianfan-ocr");
    if (has(text, "docling") || has(arch, "docling"))
        return QStringLiteral("docling");
    if (has(text, "ocr") || has(arch, "ocr"))
        return QStringLiteral("generic-ocr");
    return std::nullopt;
}

bool isOcrModel(const gguf::ModelEntry &model)
{
    return ocrModelFamily(model).has_value();
}

const OcrModelPreset &presetForFamily(const QString &family)
{
    const auto &t = presets();
    const auto it = t.find(family);
    return it != t.end() ? it->second : t.at(QStringLiteral("generic-ocr"));
}

const OcrModelPreset &ocrModelPreset(const gguf::ModelEntry &model)
{
    return presetForFamily(ocrModelFamily(model).value_or(QStringLiteral("generic-ocr")));
}

QString ocrProjectorWarning(const gguf::ModelEntry &model)
{
    if (ocrModelFamily(model) != QStringLiteral("unlimited-ocr"))
        return {};
    if (!model.mmproj)
        return QStringLiteral("Unlimited-OCR requires its matching mmproj projector.");
    long long maxTiles = 0;
    try {
        const Json md = gguf::MetadataCache::instance().read(*model.mmproj);
        if (const Json *v = py::get(md, "clip.vision.preproc_max_tiles"); v && py::truthy(*v))
            maxTiles = py::toInt(*v).value_or(0);
    } catch (...) {
        maxTiles = 0;
    }
    if (maxTiles >= 32)
        return {};
    return QStringLiteral("%1 does not declare clip.vision.preproc_max_tiles=32. llama.cpp will fall back to the older "
                          "9-tile DeepSeek-OCR limit, reducing quality on tall/dense pages. Use a projector "
                          "converted/re-uploaded with llama.cpp b10287 or newer before relying on reference-quality "
                          "Unlimited-OCR results.")
        .arg(QFileInfo(*model.mmproj).fileName());
}

} // namespace autotuner::ocr
