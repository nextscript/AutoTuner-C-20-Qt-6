// Port of diagnostics.py (audit + diagnostic report).

#include "diagnostics/Diagnostics.h"

#include "gguf/ModelMetadata.h"
#include "tuning/CommandAdapt.h"
#include "tuning/KvMath.h"
#include "tuning/Placement.h"
#include "tuning/Preflight.h"

#include <QFileInfo>

namespace autotuner::diagnostics {

namespace {

// _md_int
long long mdInt(const Json &md, const std::string &key)
{
    const Json *v = py::get(md, key);
    if (v == nullptr || v->is_null())
        return 0;
    return py::toInt(*v).value_or(0);
}

QString archString(const Json &md, const char *fallback)
{
    const Json *v = py::get(md, "general.architecture");
    if (v == nullptr)
        return QString::fromLatin1(fallback);
    return QString::fromStdString(py::str(*v));
}

QString thousands(long long n)
{
    QString digits = QString::number(n < 0 ? -n : n);
    for (qsizetype i = digits.size() - 3; i > 0; i -= 3)
        digits.insert(i, QLatin1Char(','));
    return n < 0 ? QLatin1Char('-') + digits : digits;
}

QString padLeft(const QString &s, int width)
{
    return s.size() >= width ? s : QString(width - s.size(), QLatin1Char(' ')) + s;
}

QString fixed(double v, int digits)
{
    return tuning::pyFixed(v, digits);
}

bool endsWithAny(const QString &s, const QStringList &suffixes)
{
    for (const QString &suffix : suffixes)
        if (s.endsWith(suffix))
            return true;
    return false;
}

} // namespace

QList<DiagnosticWarning> auditModelMetadata(const gguf::ModelEntry &model)
{
    QList<DiagnosticWarning> warnings;
    const Json &md = model.metadata;
    if (!py::truthy(md)) {
        warnings << DiagnosticWarning{QStringLiteral("GGUF-NO-METADATA"),
                                      QStringLiteral("%1: GGUF metadata empty or unreadable. Tuner falls back to "
                                                     "filename + params heuristics; KV sizing and MoE placement will be "
                                                     "approximate.")
                                          .arg(model.name)};
        return warnings;
    }
    const Json *archValue = py::get(md, "general.architecture");
    const QString arch = archValue ? QString::fromStdString(py::str(*archValue)) : QString();
    const bool archTruthy = archValue != nullptr && py::truthy(*archValue);
    const long long blockCount = gguf::layerCount(md);
    const QString archL = archValue ? QString::fromStdString(py::strOrEmpty(*archValue)).toLower() : QString();

    const long long nKv = archTruthy ? tuning::metadataArchInt(md, arch, tuning::kvHeadCountSuffixes()) : 0;
    if (nKv <= 0 && !gguf::isRecurrentArch(arch.toLower().toStdString())) {
        bool alternates = false;
        for (auto it = md.begin(); it != md.end(); ++it) {
            const QString k = QString::fromStdString(it.key()).toLower();
            if (k.endsWith(QLatin1String(".head_count_kv")) || k.endsWith(QLatin1String(".kv_head_count"))
                || k.endsWith(QLatin1String(".num_key_value_heads")))
                alternates = true;
        }
        if (!alternates)
            warnings << DiagnosticWarning{
                QStringLiteral("KV-HEAD-COUNT-MISSING"),
                QStringLiteral("%1: head_count_kv not found in metadata. KV size estimate will use head_count instead "
                               "(GQA reduction lost). Run diag_kv_v2.py to find the real key name if one exists.")
                    .arg(model.name)};
    }
    if (blockCount <= 0)
        warnings << DiagnosticWarning{QStringLiteral("KV-LAYERS-MISSING"),
                                      QStringLiteral("%1: block_count is zero. Layer placement falls back to a 50-layer "
                                                     "estimate which may over- or under-commit VRAM significantly.")
                                          .arg(model.name)};

    const long long expertCount = tuning::moeExpertCount(model);
    bool hasExpertKey = false;
    for (auto it = md.begin(); it != md.end(); ++it)
        if (endsWithAny(QString::fromStdString(it.key()).toLower(), tuning::moeAltKeySuffixes()))
            hasExpertKey = true;
    const bool knownMoe = tuning::knownMoeArchs().contains(archL);
    if (knownMoe && expertCount == 2 && !hasExpertKey)
        warnings << DiagnosticWarning{
            QStringLiteral("MOE-ARCH-FALLBACK"),
            QStringLiteral("%1: architecture '%2' is MoE but expert_count is missing. Expert-aware placement is "
                           "enabled with an unknown count; re-quantize from authoritative metadata if possible.")
                .arg(model.name, archL)};
    const bool moeByFilename = tuning::moeFilenameRegex().match(model.name).hasMatch();
    if (moeByFilename && expertCount == 2 && !knownMoe) {
        bool canonical = false;
        for (auto it = md.begin(); it != md.end(); ++it)
            if (QString::fromStdString(it.key()).endsWith(QLatin1String(".expert_count")))
                canonical = true;
        if (!canonical)
            warnings << DiagnosticWarning{
                QStringLiteral("MOE-FILENAME-FALLBACK"),
                QStringLiteral("%1: detected as MoE from filename only (no expert_count in metadata). Placement "
                               "routed through MoE path but expert distribution is approximate. Consider "
                               "re-quantizing from upstream if performance is unsatisfactory.")
                    .arg(model.name)};
    }
    return warnings;
}

QString formatDiagnosticReport(const gguf::ModelEntry &model)
{
    const Json &md = model.metadata;
    const QString arch = archString(md, "?");
    const long long blockCount = gguf::layerCount(md);
    const long long attLayers = gguf::attentionLayerCount(md);
    const bool isHybrid = gguf::isHybridArchitecture(md);
    auto archInt = [&](const QStringList &suffixes) { return tuning::metadataArchInt(md, arch, suffixes); };
    const long long nHeads = archInt({QStringLiteral("attention.head_count")});
    const long long nKv = archInt(tuning::kvHeadCountSuffixes());
    const long long embd = archInt({QStringLiteral("embedding_length")});
    const long long kl = archInt({QStringLiteral("attention.key_length")});
    const long long vl = archInt({QStringLiteral("attention.value_length")});
    const long long ctxNative = mdInt(md, (arch + QStringLiteral(".context_length")).toStdString());
    QStringList expertKeys;
    for (const QString &s : tuning::moeAltKeySuffixes())
        expertKeys << (s.startsWith(QLatin1Char('.')) ? s.mid(1) : s);
    const long long expertCountMd = archInt(expertKeys);
    const long long expertCountEff = tuning::moeExpertCount(model);

    long long klEff = kl, vlEff = vl;
    QString headDimNote;
    if ((kl <= 0 || vl <= 0) && nHeads > 0 && embd > 0) {
        klEff = vlEff = std::max<long long>(1, embd / nHeads);
        headDimNote = QStringLiteral(" (derived from embd/n_heads)");
    }

    const double paramsB = tuning::extractParamsBillion(model.name);
    const double f16Md = py::truthy(md) ? tuning::kvPerTokenMbFromMetadata(md) : 0.0;
    const double f16Heur = tuning::kvPerTokenMbF16(paramsB);
    double f16 = 0.0;
    QString kvSource;
    const bool recurrent = gguf::isRecurrentArch(arch.toLower().toStdString());
    if (recurrent) {
        const auto [k, v] = tuning::resolveKvPerTokenPartsMb(model, paramsB);
        f16 = k + v;
        kvSource = QStringLiteral("pure recurrent (no context-growing attention KV)");
    } else {
        f16 = f16Md > 0 ? f16Md : f16Heur;
        kvSource = f16Md > 0 ? QStringLiteral("metadata") : QStringLiteral("heuristic (no metadata)");
    }
    const double q4 = f16 * tuning::kvQuantFactor(QStringLiteral("q4_0"));
    const double q5 = f16 * tuning::kvQuantFactor(QStringLiteral("q5_0"));
    const double q8 = f16 * tuning::kvQuantFactor(QStringLiteral("q8_0"));

    QStringList lines;
    lines << QString::fromUtf8("━━━ %1 ━━━").arg(model.name);
    lines << QStringLiteral("  file size             : %1 GB").arg(fixed(model.sizeGb(), 2));
    lines << QStringLiteral("  architecture          : %1").arg(arch);
    lines << QStringLiteral("  block_count           : %1").arg(blockCount);
    QString line = QStringLiteral("  attention_layer_count : %1").arg(attLayers);
    if (isHybrid)
        line += QStringLiteral("  (HYBRID architecture detected)");
    lines << line;
    lines << QStringLiteral("  head_count            : %1").arg(nHeads);
    line = QStringLiteral("  head_count_kv         : %1").arg(nKv);
    if (nKv > 0 && nHeads > 0)
        line += QStringLiteral("   (GQA ratio %1:1)").arg(fixed(double(nHeads) / double(nKv), 1));
    lines << line;
    lines << QStringLiteral("  embedding_length      : %1").arg(embd);
    lines << QStringLiteral("  key_length            : %1%2").arg(klEff).arg(headDimNote);
    lines << QStringLiteral("  value_length          : %1%2").arg(vlEff).arg(headDimNote);
    lines << QStringLiteral("  context_length        : %1").arg(thousands(ctxNative));
    line = QStringLiteral("  expert_count (md)     : %1").arg(expertCountMd);
    if (expertCountEff > 1 && expertCountMd == 0)
        line += tuning::knownMoeArchs().contains(arch.toLower()) ? QString::fromUtf8("   ← from architecture fallback")
                                                                : QString::fromUtf8("   ← from filename fallback");
    lines << line;
    lines << QString::fromUtf8("  ── KV size per token (source: %1) ──").arg(kvSource);
    lines << QStringLiteral("  f16 base              : %1 MB/token").arg(fixed(f16, 4));
    lines << QStringLiteral("  q8_0                  : %1 MB/token").arg(fixed(q8, 4));
    lines << QStringLiteral("  q5_0                  : %1 MB/token").arg(fixed(q5, 4));
    lines << QStringLiteral("  q4_0                  : %1 MB/token").arg(fixed(q4, 4));
    lines << QString::fromUtf8("  ── Capacity at q5_0 (the AutoTuner's preferred quant) ──");
    for (const long long ctx : {32768LL, 65536LL, 131072LL, 262144LL}) {
        const double gb = double(ctx) * q5 / 1024.0;
        lines << QString::fromUtf8("  → %1 ctx          : %2 GB KV cache")
                     .arg(padLeft(thousands(ctx), 7), padLeft(fixed(gb, 2), 6));
    }
    const double recurrentGb = tuning::recurrentStateGbFromMetadata(md);
    if (recurrentGb > 0)
        lines << QStringLiteral("  recurrent state (1 slot): %1 GB fixed F32").arg(padLeft(fixed(recurrentGb, 2), 6));
    if (model.mmproj) {
        const QFileInfo fi(*model.mmproj);
        if (fi.exists())
            lines << QStringLiteral("  vision projector      : %1 (%2 GB)")
                         .arg(fi.fileName(), fixed(double(fi.size()) / (1024.0 * 1024.0 * 1024.0), 2));
        else
            lines << QStringLiteral("  vision projector      : %1").arg(fi.fileName());
    }
    if (model.draft)
        lines << QStringLiteral("  draft model           : %1").arg(QFileInfo(*model.draft).fileName());
    const QList<DiagnosticWarning> warnings = auditModelMetadata(model);
    if (!warnings.isEmpty()) {
        lines << QString::fromUtf8("  ── Active warnings ──");
        for (const DiagnosticWarning &w : warnings)
            lines << QString::fromUtf8("  ⚠ [%1] %2").arg(w.id, w.message);
    } else {
        lines << QString::fromUtf8("  ── No warnings (tuner has a complete picture) ──");
    }
    return lines.join(QLatin1Char('\n'));
}

QList<gguf::ModelEntry> findModelBySubstring(const QList<gguf::ModelEntry> &models, const QString &needle)
{
    if (needle.isEmpty())
        return models;
    const QString n = needle.toLower();
    QList<gguf::ModelEntry> out;
    for (const auto &m : models)
        if (m.name.toLower().contains(n))
            out << m;
    return out;
}

} // namespace autotuner::diagnostics
