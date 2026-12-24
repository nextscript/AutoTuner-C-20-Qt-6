#include "gguf/ModelScanner.h"

#include "gguf/EngramScanner.h"
#include "gguf/GgufReader.h"
#include "gguf/MetadataCache.h"
#include "gguf/ModelMetadata.h"

#include <QDir>
#include <QDirIterator>
#include <QFileInfo>
#include <QHash>
#include <QRegularExpression>

#include <algorithm>
#include <cmath>
#include <set>
#include <tuple>

namespace autotuner::gguf {

namespace {

using RE = QRegularExpression;
constexpr auto CI = QRegularExpression::CaseInsensitiveOption;

constexpr qint64 kDraftMaxSizeBytes = qint64(1.5 * 1024.0 * 1024.0 * 1024.0);

QString fileName(const QString &path)
{
    return QFileInfo(path).fileName();
}

QString parentOf(const QString &path)
{
    return QFileInfo(path).path();
}

QString rstripChars(QString s, const QString &chars)
{
    while (!s.isEmpty() && chars.contains(s.back()))
        s.chop(1);
    return s;
}

QString stripChars(QString s, const QString &chars)
{
    s = rstripChars(s, chars);
    while (!s.isEmpty() && chars.contains(s.front()))
        s.remove(0, 1);
    return s;
}

int commonPrefixLen(const QString &a, const QString &b)
{
    const qsizetype n = std::min(a.size(), b.size());
    int i = 0;
    while (i < n && a.at(i) == b.at(i))
        ++i;
    return i;
}

// Python Path ordering: Windows compares lower-cased components, POSIX
// compares components case-sensitively.
QStringList pathKey(const QString &path)
{
    QString p = QDir::fromNativeSeparators(path);
#ifdef Q_OS_WIN
    p = p.toLower();
#endif
    return p.split(QLatin1Char('/'));
}

bool pathLess(const QString &a, const QString &b)
{
    const QStringList ka = pathKey(a);
    const QStringList kb = pathKey(b);
    return std::lexicographical_compare(ka.begin(), ka.end(), kb.begin(), kb.end());
}

QString parentKey(const QString &path)
{
    // str(p.parent) as dictionary key: exact, separator-normalised.
    return QDir::fromNativeSeparators(parentOf(path));
}

} // namespace

namespace naming {

const RE &quantPattern()
{
    static const RE re(QStringLiteral("[-._]"
                                      "(?:UD-)?"
                                      "(?:i\\d+-)?"
                                      "(?:Q\\d+(?:_[A-Z0-9]+)*"
                                      "|IQ\\d+(?:_[A-Z0-9]+)*"
                                      "|MXFP4(?:_MOE)?"
                                      "|NVFP4|F8_E4M3|FP8"
                                      "|PTQ1_0|TQ\\d+(?:_[A-Z0-9]+)*"
                                      "|BF16|F16|F32"
                                      ")"
                                      "(?:[-._][0-9.]+bpw)?"
                                      "(?:[-._](?:bf16|f16|f32))?"
                                      "\\.gguf$"),
                       CI);
    return re;
}

const RE &quantCorePattern()
{
    static const RE re(QStringLiteral("[-._]"
                                      "(?:i\\d+-)?"
                                      "(?:Q\\d+(?:_[A-Z0-9]+)*"
                                      "|IQ\\d+(?:_[A-Z0-9]+)*"
                                      "|MXFP4(?:_MOE)?"
                                      "|NVFP4|F8_E4M3|FP8"
                                      "|PTQ1_0|TQ\\d+(?:_[A-Z0-9]+)*"
                                      "|BF16|F16|F32"
                                      ")"
                                      "(?:[-._][0-9.]+bpw)?"
                                      "(?:[-._](?:bf16|f16|f32))?"
                                      "\\.gguf$"),
                       CI);
    return re;
}

std::optional<SplitKey> splitGgufKey(const QString &filename)
{
    static const RE re(QStringLiteral("-(\\d{5})-of-(\\d{5})\\.gguf$"), CI);
    const auto m = re.match(filename);
    if (!m.hasMatch())
        return std::nullopt;
    return SplitKey{filename.left(m.capturedStart()), m.captured(1).toInt(), m.captured(2).toInt()};
}

QString stripQuant(const QString &filename)
{
    const QString low = filename.toLower();
    if (low.endsWith(QLatin1String(".gguf"))) {
        QString stripped = filename;
        stripped.replace(quantPattern(), QString());
        if (stripped != filename)
            return rstripChars(stripped, QStringLiteral(".-_"));
        return rstripChars(filename.left(filename.size() - 5), QStringLiteral(".-_"));
    }
    if (low.endsWith(QLatin1String(".mmproj"))) {
        static const RE prec(QStringLiteral("[-._](?:bf16|f16|f32)$"), CI);
        QString stem = filename.left(filename.size() - 7);
        stem.replace(prec, QString());
        return rstripChars(stem, QStringLiteral(".-_"));
    }
    return filename;
}

QString canonicalSep(const QString &s)
{
    static const RE re(QStringLiteral("[-_.]+"));
    QString out = s.toLower();
    out.replace(re, QStringLiteral("-"));
    return stripChars(out, QStringLiteral("-"));
}

QString normalizeModel(const QString &filename)
{
    return stripQuant(filename).toLower();
}

bool isMmprojFilename(const QString &name)
{
    static const RE re(QStringLiteral("(?:^|[-_.])mmproj(?:[-_.]|$)"), CI);
    const QString low = name.toLower();
    if (low.endsWith(QLatin1String(".mmproj")))
        return true;
    return re.match(low).hasMatch();
}

QString normalizeMmproj(const QString &filename)
{
    // 5.7.7: whitespace after the prefix ("mmproj- Llama-4-Scout-...") too.
    static const RE prefix(QStringLiteral("^mmproj[-_.\\s]+"), CI);
    static const RE embedded(QStringLiteral("[-_.\\s]mmproj(?=[-_.\\s]|$)"), CI);
    QString base = stripQuant(filename);
    base.replace(prefix, QString());
    base.replace(embedded, QString());
    // Unrenamed Hugging Face / Unsloth projectors (mmproj-F32.gguf, mmproj-BF16.gguf) collapse to a bare
    // "mmproj"; treat them as generic so metadata matching can pair them.
    if (base.compare(QLatin1String("mmproj"), Qt::CaseInsensitive) == 0)
        base.clear();
    return stripChars(base.toLower(), QStringLiteral(" .-_\t"));
}

int mmprojPrecisionScore(const QString &name)
{
    static const std::vector<std::pair<QString, int>> ranks = {
        {QStringLiteral("f32"), 3}, {QStringLiteral("fp32"), 3}, {QStringLiteral("f16"), 2},
        {QStringLiteral("fp16"), 2}, {QStringLiteral("bf16"), 1},
    };
    const QString low = name.toLower();
    for (const auto &[tok, score] : ranks) {
        const RE re(QStringLiteral("(?<![a-z0-9])%1(?![a-z0-9])").arg(tok));
        if (re.match(low).hasMatch())
            return score;
    }
    return 0;
}

int genericMmprojOverlap(const QString &modelPath, const QString &mmprojPath, const Json *modelMetadata)
{
    const Json mmMd = MetadataCache::instance().read(mmprojPath);
    const Json *mmName = py::get(mmMd, "general.name");
    const QString rawMmName = mmName == nullptr ? QString() : py::q(py::strOrEmpty(*mmName)).trimmed();
    if (rawMmName.isEmpty())
        return 0;
    const QString mmCanon = canonicalSep(normalizeModel(rawMmName + QStringLiteral(".gguf")));
    if (mmCanon.isEmpty())
        return 0;
    const QString modelName = fileName(modelPath);
    QList<std::pair<QString, QString>> targets = {{modelName, canonicalSep(normalizeModel(modelName))}};
    const Json *modelGeneralName = modelMetadata == nullptr ? nullptr : py::get(*modelMetadata, "general.name");
    const QString rawModelName =
        modelGeneralName == nullptr ? QString() : py::q(py::strOrEmpty(*modelGeneralName)).trimmed();
    if (!rawModelName.isEmpty()) {
        const QString raw = rawModelName + QStringLiteral(".gguf");
        targets.append({raw, canonicalSep(normalizeModel(raw))});
    }
    int best = 0;
    for (const auto &[targetRaw, targetCanon] : targets) {
        if (targetCanon.isEmpty())
            continue;
        if (sizeLabelsConflict(targetRaw, rawMmName + QStringLiteral(".gguf")))
            continue;
        if (targetCanon.startsWith(mmCanon) || mmCanon.startsWith(targetCanon))
            best = std::max(best, int(std::min(targetCanon.size(), mmCanon.size())));
    }
    return best;
}

QStringList findMmprojCandidates(const QString &modelPath, const QStringList &candidates, const Json *modelMetadata)
{
    const QString modelCanon = canonicalSep(normalizeModel(fileName(modelPath)));
    const QString modelParent = parentKey(modelPath);
    struct Scored {
        int explicitMatch;
        int overlap;
        int precision;
        QString lowerName;
        QString path;
    };
    std::vector<Scored> scored;
    for (const QString &c : candidates) {
        if (parentKey(c) != modelParent)
            continue;
        const QString cNorm = normalizeMmproj(fileName(c));
        if (cNorm.isEmpty()) {
            if (const int overlap = genericMmprojOverlap(modelPath, c, modelMetadata); overlap > 0)
                scored.push_back({0, overlap, mmprojPrecisionScore(fileName(c)), fileName(c).toLower(), c});
            continue;
        }
        const QString cCanon = canonicalSep(cNorm);
        if (modelCanon.startsWith(cCanon) || cCanon.startsWith(modelCanon)) {
            const int overlap = int(std::min(modelCanon.size(), cCanon.size()));
            scored.push_back({1, overlap, mmprojPrecisionScore(fileName(c)), fileName(c).toLower(), c});
        }
    }
    // Explicit filename match, longest prefix, highest precision, name.
    std::stable_sort(scored.begin(), scored.end(), [](const Scored &a, const Scored &b) {
        if (a.explicitMatch != b.explicitMatch)
            return a.explicitMatch > b.explicitMatch;
        if (a.overlap != b.overlap)
            return a.overlap > b.overlap;
        if (a.precision != b.precision)
            return a.precision > b.precision;
        return a.lowerName < b.lowerName;
    });
    QStringList out;
    for (const auto &s : scored)
        out << s.path;
    return out;
}

std::optional<QString> findMmproj(const QString &modelPath, const QStringList &candidates, const Json *modelMetadata)
{
    const QStringList ranked = findMmprojCandidates(modelPath, candidates, modelMetadata);
    if (ranked.isEmpty())
        return std::nullopt;
    return ranked.first();
}

const RE &pleShardFilenamePattern()
{
    static const RE re(QStringLiteral("(?:^|[-_.])(?:engram|ngram|ple)"
                                      "(?:[-_.](?:table|embd|bf16|f16|f32|fp16|fp32|q\\d+[a-z0-9_]*|iq\\d+[a-z0-9_]*"
                                      "|tq\\d+[a-z0-9_]*|mxfp4|fp8|f8_e4m3))*"
                                      "(?:-\\d{5}-of-\\d{5})?\\.gguf$"),
                       CI);
    return re;
}

const RE &pleShardPrefixPattern()
{
    static const RE re(QStringLiteral("^(?:engram|ngram|ple)[-_.]"), CI);
    return re;
}

bool isPleShardFilename(const QString &filename)
{
    return pleShardFilenamePattern().match(filename).hasMatch()
           || (filename.endsWith(QLatin1String(".gguf"), Qt::CaseInsensitive)
               && pleShardPrefixPattern().match(filename).hasMatch());
}

QString pleShardBaseStem(const QString &filename)
{
    static const RE split(QStringLiteral("-\\d{5}-of-\\d{5}\\.gguf$"), CI);
    QString cleaned = filename;
    cleaned.replace(split, QStringLiteral(".gguf"));
    if (const auto m = pleShardFilenamePattern().match(cleaned); m.hasMatch())
        return canonicalSep(cleaned.left(m.capturedStart()));
    if (const auto m = pleShardPrefixPattern().match(cleaned); m.hasMatch())
        return canonicalSep(stripQuant(cleaned.mid(m.capturedEnd())));
    return canonicalSep(stripQuant(cleaned)); // orphan shard recognised by its header
}

// _ple_shard_precision_rank: the file name decides, else the tensor type.
int plePrecisionRank(const QString &path, const Json &metadata)
{
    const QString low = fileName(path).toLower();
    auto has = [&](const char *s) { return low.contains(QLatin1String(s)); };
    if (has("bf16"))
        return 0;
    if (has("f16") || has("fp16"))
        return 1;
    if (has("f32") || has("fp32"))
        return 2;
    if (has("q8"))
        return 3;
    if (has("q6"))
        return 4;
    if (has("q5"))
        return 5;
    if (has("q4"))
        return 6;
    const Json *type = py::get(metadata, "__ple_tensor_type__");
    if (type != nullptr && !type->is_null()) {
        switch (py::toInt(*type).value_or(-1)) {
        case 30: return 0;                                  // BF16
        case 1: return 1;                                   // F16
        case 0: return 2;                                   // F32
        case 8: return 3;                                   // Q8_0
        case 14: return 4;                                  // Q6_K
        case 13: case 6: case 7: return 5;                  // Q5_K, Q5_0, Q5_1
        case 20: case 23: case 12: case 2: return 6;        // IQ4_NL, IQ4_XS, Q4_K, Q4_0
        default: return 7;
        }
    }
    return 7;
}

namespace {

bool isPleSidecarDir(const QString &name)
{
    static const QSet<QString> s{QStringLiteral("ngram"), QStringLiteral("ngrams"), QStringLiteral("engram"),
                                 QStringLiteral("engrams"), QStringLiteral("ple")};
    return s.contains(name.toLower());
}

bool isLoraSidecarDir(const QString &name)
{
    static const QSet<QString> s{QStringLiteral("lora"), QStringLiteral("loras"), QStringLiteral("adapter"),
                                 QStringLiteral("adapters")};
    return s.contains(name.toLower());
}

// Model folder first, then its sidecar subfolders, then the family folder.
int pleDirRank(const QString &modelPath, const QString &cand)
{
    const QString modelDir = parentOf(modelPath), candDir = parentOf(cand);
    if (parentKey(cand) == parentKey(modelPath))
        return 0;
    if (parentKey(candDir) == QDir::fromNativeSeparators(modelDir) && isPleSidecarDir(fileName(candDir)))
        return 1;
    return 2;
}

int loraDirRank(const QString &modelPath, const QString &cand)
{
    const QString modelDir = QDir::fromNativeSeparators(parentOf(modelPath));
    const QString familyDir = QDir::fromNativeSeparators(parentOf(modelDir));
    const QString candDir = QDir::fromNativeSeparators(parentOf(cand));
    const QString candGrand = QDir::fromNativeSeparators(parentOf(candDir));
    const bool sidecar = isLoraSidecarDir(fileName(candDir));
    if (candDir == modelDir || (candGrand == modelDir && sidecar))
        return 0;
    if ((candGrand == familyDir && sidecar) || candDir == familyDir)
        return 1;
    return 2;
}

struct StemMatch {
    int prefix = 0;
    bool ok = false;
};
StemMatch pleStemMatch(const QString &modelPath, const QString &cand, QString *candStemOut = nullptr)
{
    const QString modelStem = canonicalSep(stripQuantKeepVariant(fileName(modelPath)));
    const QString candStem = pleShardBaseStem(fileName(cand));
    if (candStemOut)
        *candStemOut = candStem;
    StemMatch m;
    m.prefix = (!modelStem.isEmpty() && !candStem.isEmpty()) ? commonPrefixLen(modelStem, candStem) : 0;
    const int len = int(candStem.size());
    m.ok = !candStem.isEmpty() && m.prefix >= std::min(len, std::max(5, len / 2));
    return m;
}

} // namespace

bool isPleCompatible(const QString &modelPath, const Json &modelMd, const QString &candidate, const Json &candidateMd,
                     bool singleCandidate)
{
    if (!declaresReadLazyTable(modelMd))
        return false;
    if (py::truthy(candidateMd) && !isPleOnlyShard(candidateMd))
        return false;
    bool dimsMatch = false;
    const auto expected = expectedPleTensorSpec(modelMd);
    const auto dims = pleTensorDims(candidateMd);
    if (expected && dims) {
        if (!pleDimsCompatible(*expected, dims->first, dims->second))
            return false;
        dimsMatch = true;
    }
    if (sizeLabelsConflict(fileName(modelPath), fileName(candidate)))
        return false;
    QString candStem;
    if (pleStemMatch(modelPath, candidate, &candStem).ok)
        return true;
    // A file name without a model prefix ("engram-Q8_0.gguf") needs a matching
    // tensor shape or split.tensors.count.
    auto splitTensors = [](const Json &md) -> std::optional<long long> {
        const Json *v = py::get(md, "split.tensors.count");
        return (v == nullptr || v->is_null()) ? std::nullopt : py::toInt(*v);
    };
    const auto modelSplit = splitTensors(modelMd), candSplit = splitTensors(candidateMd);
    const bool splitMatch = modelSplit && candSplit && *modelSplit == *candSplit;
    if (candStem.isEmpty() && (dimsMatch || splitMatch))
        return true;
    return splitMatch && singleCandidate;
}

QStringList findPleCandidates(const QString &modelPath, const Json &modelMd, const QStringList &candidates,
                              const QHash<QString, Json> &metadataByPath, bool allowOverride)
{
    if (candidates.isEmpty() || !declaresReadLazyTable(modelMd))
        return {};
    if (!allowOverride) {
        const Json *v = py::get(modelMd, "__read_lazy_tensor_bytes__");
        if (v != nullptr && py::truthy(*v) && py::toInt(*v).value_or(0) > 0)
            return {};
    }
    struct Scored {
        int prefixRank, namedRank, dirRank, precision, negCp;
        QString key;
        QString path;
    };
    std::vector<Scored> scored;
    for (const QString &cand : candidates) {
        const Json candMd = metadataByPath.value(cand, Json::object());
        if (!isPleCompatible(modelPath, modelMd, cand, candMd, candidates.size() == 1))
            continue;
        const StemMatch m = pleStemMatch(modelPath, cand);
        scored.push_back({m.ok ? 0 : 1, isPleShardFilename(fileName(cand)) ? 0 : 1, pleDirRank(modelPath, cand),
                          plePrecisionRank(cand, candMd), -m.prefix, fileName(cand).toLower(), cand});
    }
    std::stable_sort(scored.begin(), scored.end(), [](const Scored &a, const Scored &b) {
        return std::tie(a.prefixRank, a.namedRank, a.dirRank, a.precision, a.negCp, a.key)
               < std::tie(b.prefixRank, b.namedRank, b.dirRank, b.precision, b.negCp, b.key);
    });
    QStringList out;
    for (const auto &s : scored)
        out << s.path;
    return out;
}

// ---- LoRA adapters (5.7.9) ----------------------------------------------------

bool isLoraFilename(const QString &filename, const QString &parentName)
{
    if (!filename.endsWith(QLatin1String(".gguf"), Qt::CaseInsensitive))
        return false;
    if (isLoraSidecarDir(parentName))
        return true;
    static const RE re(QStringLiteral("(?:^|[-_.\\s])lora(?:[-_.\\s]|$)"), CI);
    return re.match(filename.left(filename.size() - 5)).hasMatch();
}

namespace {
QString lowerText(const Json &md, const char *key)
{
    const Json *v = py::get(md, key);
    return v == nullptr ? QString() : py::q(py::strOrEmpty(*v)).trimmed().toLower();
}
} // namespace

bool isLoraCompatible(const QString &modelPath, const Json &modelMd, const QString &candidate, const Json &candidateMd)
{
    if (py::truthy(candidateMd) && !isLoraAdapter(candidateMd))
        return false;
    const QString modelArch = lowerText(modelMd, "general.architecture");
    const QString candArch = lowerText(candidateMd, "general.architecture");
    if (!modelArch.isEmpty() && !candArch.isEmpty() && modelArch != candArch)
        return false;
    if (sizeLabelsConflict(fileName(modelPath), fileName(candidate)))
        return false;
    const QString baseName = lowerText(candidateMd, "general.base_model.0.name");
    if (!baseName.isEmpty()) {
        static const RE sep(QStringLiteral("[\\s/\\\\]+"));
        QString norm = baseName;
        norm.replace(sep, QStringLiteral("-"));
        if (sizeLabelsConflict(fileName(modelPath), norm))
            return false;
    }
    if (!modelArch.isEmpty() && modelArch == candArch)
        return true;
    // Without architecture metadata the file or base model name must match.
    const QString modelStem = canonicalSep(stripQuantKeepVariant(fileName(modelPath)));
    const QString candStem = canonicalSep(QFileInfo(candidate).completeBaseName());
    if (!modelStem.isEmpty() && !candStem.isEmpty()
        && commonPrefixLen(modelStem, candStem) >= std::min({int(modelStem.size()), int(candStem.size()), 5}))
        return true;
    const QString baseStem = canonicalSep(baseName);
    return !modelStem.isEmpty() && !baseStem.isEmpty() && commonPrefixLen(modelStem, baseStem) >= 5;
}

QStringList findLoraCandidates(const QString &modelPath, const Json &modelMd, const QStringList &candidates,
                               const QHash<QString, Json> &metadataByPath)
{
    const QString modelStem = canonicalSep(stripQuantKeepVariant(fileName(modelPath)));
    struct Scored {
        int dirRank, prefixRank, negCp;
        QString key;
        QString path;
    };
    std::vector<Scored> scored;
    for (const QString &cand : candidates) {
        if (!isLoraCompatible(modelPath, modelMd, cand, metadataByPath.value(cand, Json::object())))
            continue;
        const int cp = commonPrefixLen(modelStem, canonicalSep(QFileInfo(cand).completeBaseName()));
        scored.push_back({loraDirRank(modelPath, cand), cp >= 5 ? 0 : 1, -cp, fileName(cand).toLower(), cand});
    }
    std::stable_sort(scored.begin(), scored.end(), [](const Scored &a, const Scored &b) {
        return std::tie(a.dirRank, a.prefixRank, a.negCp, a.key) < std::tie(b.dirRank, b.prefixRank, b.negCp, b.key);
    });
    QStringList out;
    for (const auto &s : scored)
        out << s.path;
    return out;
}

QString stripQuantKeepVariant(const QString &filename)
{
    QString s = filename;
    s.replace(quantCorePattern(), QString());
    if (s == filename && filename.toLower().endsWith(QLatin1String(".gguf")))
        s = filename.left(filename.size() - 5);
    return rstripChars(s, QStringLiteral(".-_"));
}

QString draftMatchBase(const QString &filename)
{
    static const RE marker(
        QStringLiteral("(?:^|[-_.])(?:assistant|draft|mtp|eagle3|eagle|dflash2?|dspark|lilicorr)(?=[-_.]|$)"), CI);
    QString s = stripQuantKeepVariant(filename);
    s.replace(marker, QString());
    return canonicalSep(s);
}

QSet<QString> sizeLabels(const QString &text)
{
    static const RE re(QStringLiteral("(?<![a-z0-9.])(\\d+(?:\\.\\d+)?)b(?:[-_.]?a(\\d+(?:\\.\\d+)?)b)?(?![a-z0-9])"),
                       CI);
    QSet<QString> out;
    auto it = re.globalMatch(text.toLower());
    while (it.hasNext()) {
        const auto m = it.next();
        const QString total = m.captured(1);
        const QString active = m.captured(2);
        out.insert(total + QStringLiteral("b") + (active.isEmpty() ? QString() : QStringLiteral("-a") + active + QStringLiteral("b")));
    }
    return out;
}

bool sizeLabelsConflict(const QString &modelName, const QString &draftName)
{
    const QSet<QString> modelSizes = sizeLabels(stripQuantKeepVariant(modelName));
    const QSet<QString> draftSizes = sizeLabels(stripQuantKeepVariant(draftName));
    if (modelSizes.isEmpty() || draftSizes.isEmpty() || modelSizes.intersects(draftSizes))
        return false;
    // 5.8.9: OpenBMB names the MiniCPM5 target "2B" and its official DSpark draft "2.6B" (same checkpoint).
    const QString family = QStringLiteral("minicpm5");
    return !(modelName.contains(family, Qt::CaseInsensitive) && draftName.contains(family, Qt::CaseInsensitive)
             && modelSizes + draftSizes == QSet<QString>{QStringLiteral("2b"), QStringLiteral("2.6b")});
}

bool isDraftFilename(const QString &name, std::optional<qint64> sizeBytes)
{
    static const QStringList tokens = {
        QStringLiteral("assistant"), QStringLiteral("draft"),  QStringLiteral("mtp"),
        QStringLiteral("eagle3"),    QStringLiteral("eagle"),  QStringLiteral("dflash2"),
        QStringLiteral("dflash"),    QStringLiteral("dspark"), QStringLiteral("lilicorr"),
    };
    static const std::vector<RE> infix = [] {
        std::vector<RE> v;
        for (const QString &tok : tokens)
            v.emplace_back(QStringLiteral("[-_.]%1[-_.]").arg(RE::escape(tok)));
        return v;
    }();
    const QString n = name.toLower();
    bool matched = false;
    for (int i = 0; i < tokens.size(); ++i) {
        const QString &tok = tokens[i];
        if (infix[size_t(i)].match(n).hasMatch() || n.startsWith(tok + QLatin1Char('-'))
            || n.startsWith(tok + QLatin1Char('_')) || n.startsWith(tok + QLatin1Char('.'))) {
            matched = true;
            break;
        }
    }
    if (!matched)
        return false;
    const bool explicitMtpHead = n.startsWith(QLatin1String("mtp-")) || n.startsWith(QLatin1String("mtp_"))
                                 || n.startsWith(QLatin1String("mtp."));
    if (sizeBytes && *sizeBytes > kDraftMaxSizeBytes && !explicitMtpHead)
        return false;
    return true;
}

std::optional<QString> findDraft(const QString &modelPath, const QStringList &candidates)
{
    const QString modelName = fileName(modelPath);
    const QString mainBase = canonicalSep(stripQuantKeepVariant(modelName));
    const QString modelParent = parentKey(modelPath);
    std::optional<QString> best;
    int bestScore = -1;
    qint64 bestSize = -1;
    for (const QString &c : candidates) {
        if (parentKey(c) != modelParent)
            continue;
        const QString cName = fileName(c);
        const QString cBase = draftMatchBase(cName);
        if (cBase.isEmpty())
            continue;
        if (sizeLabelsConflict(modelName, cName))
            continue;
        const int cp = commonPrefixLen(mainBase, cBase);
        if (cp < std::max<int>(8, int(std::min(mainBase.size(), cBase.size()) / 2)))
            continue;
        const QFileInfo info(c);
        if (!info.exists())
            continue;
        const qint64 sz = info.size();
        if (cp > bestScore || (cp == bestScore && sz < bestSize)) {
            best = c;
            bestScore = cp;
            bestSize = sz;
        }
    }
    return best;
}

bool isMmprojCompatible(const QString &modelPath, const QString &mmprojPath, const Json *modelMetadata)
{
    const QString modelCanon = canonicalSep(normalizeModel(fileName(modelPath)));
    const QString cCanon = canonicalSep(normalizeMmproj(fileName(mmprojPath)));
    if (cCanon.isEmpty())
        return genericMmprojOverlap(modelPath, mmprojPath, modelMetadata) > 0;
    if (modelCanon.isEmpty())
        return false;
    return modelCanon.startsWith(cCanon) || cCanon.startsWith(modelCanon);
}

bool isDraftCompatible(const QString &modelPath, const QString &draftPath, const Json *draftMetadata)
{
    const QString modelName = fileName(modelPath);
    const QString draftName = fileName(draftPath);
    const QString mainBase = canonicalSep(stripQuantKeepVariant(modelName));
    const QString dBase = draftMatchBase(draftName);
    if (!dBase.isEmpty() && !mainBase.isEmpty() && !sizeLabelsConflict(modelName, draftName)) {
        const int cp = commonPrefixLen(mainBase, dBase);
        if (cp >= std::max<int>(8, int(std::min(mainBase.size(), dBase.size()) / 2)))
            return true;
    }
    if (draftMetadata != nullptr && isStandaloneDrafter(*draftMetadata)) {
        const QString dArch = py::q(py::lower(architectureOf(*draftMetadata)));
        auto rsplitHead = [](const QString &s, const QString &sep) {
            const qsizetype idx = s.lastIndexOf(sep);
            return idx < 0 ? s : s.left(idx);
        };
        const QString family = rsplitHead(rsplitHead(dArch, QStringLiteral("-assistant")), QStringLiteral("_assistant"));
        if (!family.isEmpty()) {
            static const RE seps(QStringLiteral("[-_.]"));
            QString famCanon = family;
            famCanon.replace(seps, QString());
            QString modelCanon = normalizeModel(modelName);
            modelCanon.replace(seps, QString());
            if (!famCanon.isEmpty() && modelCanon.contains(famCanon))
                return true;
        }
    }
    return false;
}

} // namespace naming

namespace {

QMap<QString, QStringList> byParent(QStringList paths)
{
    std::stable_sort(paths.begin(), paths.end(),
                     [](const QString &a, const QString &b) { return fileName(a).toLower() < fileName(b).toLower(); });
    QMap<QString, QStringList> idx;
    for (const QString &p : paths)
        idx[parentKey(p)].append(p);
    return idx;
}

QString groupFor(const QString &root, const QString &path)
{
    const QString rel = QDir(root).relativeFilePath(path);
    if (rel.startsWith(QLatin1String("..")) || QDir::isAbsolutePath(rel))
        return QDir::fromNativeSeparators(parentOf(path));
    const QStringList parts = rel.split(QLatin1Char('/'), Qt::SkipEmptyParts);
    if (parts.size() > 1)
        return parts.mid(0, parts.size() - 1).join(QLatin1Char('/'));
    return QStringLiteral(".");
}

bool declaresNextnPositive(const Json &md)
{
    for (auto it = md.begin(); it != md.end(); ++it) {
        if (py::lower(it.key()).find("nextn_predict") == std::string::npos)
            continue;
        if (auto n = py::toInt(it.value()); n && *n > 0)
            return true;
    }
    return false;
}

QStringList globFiles(const QString &root, const QString &pattern)
{
    QDir::Filters filters = QDir::Files | QDir::Hidden | QDir::System | QDir::NoDotAndDotDot;
#ifndef Q_OS_WIN
    filters |= QDir::CaseSensitive;
#endif
    QStringList out;
    QDirIterator it(root, {pattern}, filters, QDirIterator::Subdirectories);
    while (it.hasNext())
        out << it.next();
    std::stable_sort(out.begin(), out.end(), pathLess);
    return out;
}

} // namespace

void applyPleShardSelection(ModelEntry &entry, const std::optional<QString> &shard, const Json *shardMetadata)
{
    if (!entry.metadata.is_object())
        entry.metadata = Json::object();
    if (entry.ple || entry.metadata.contains("__ple_base_size__"))
        applyEngramSelection(entry, nullptr); // an Engram selection works on top of the shard
    if (!entry.baseSizeBytes)
        entry.baseSizeBytes = entry.sizeBytes;
    if (!entry.baseReadLazyBytes)
        entry.baseReadLazyBytes = entry.readLazySizeBytes();
    const qint64 baseSize = std::max<qint64>(0, *entry.baseSizeBytes);
    const qint64 baseLazy = std::clamp<qint64>(*entry.baseReadLazyBytes, 0, baseSize);
    qint64 size = baseSize;
    qint64 lazy = baseLazy;
    if (shard) {
        const QFileInfo info(*shard);
        const qint64 shardSize = info.exists() ? info.size() : 0;
        const Json md = shardMetadata ? *shardMetadata : MetadataCache::instance().read(*shard);
        long long shardLazy = 0;
        if (const Json *v = py::get(md, "__read_lazy_tensor_bytes__"); v != nullptr && py::truthy(*v))
            shardLazy = py::toInt(*v).value_or(0);
        if (shardLazy <= 0)
            shardLazy = shardSize;
        // llama.cpp replaces the model's own table, it never loads both.
        size = baseSize - baseLazy + shardSize;
        lazy = shardSize ? std::min<qint64>(shardLazy, shardSize) : shardLazy;
    }
    entry.pleShard = shard;
    entry.sizeBytes = size;
    if (lazy > 0)
        entry.metadata["__read_lazy_tensor_bytes__"] = lazy;
    else
        entry.metadata.erase("__read_lazy_tensor_bytes__");
}

std::optional<QString> autoPleShard(const ModelEntry &entry)
{
    if (entry.baseReadLazyBytes.value_or(0) > 0)
        return std::nullopt;
    return entry.pleCandidates.isEmpty() ? std::nullopt : std::optional<QString>(entry.pleCandidates.first());
}

QString pleTensorTypeLabel(const Json &metadata, const QString &path)
{
    const Json *type = py::get(metadata, "__ple_tensor_type__");
    if (type != nullptr && !type->is_null())
        if (const auto id = py::toInt(*type); id && *id >= 0)
            if (const QString name = ggmlTypeName(uint32_t(*id)); !name.isEmpty())
                return name;
    return path.isEmpty() ? QString() : quantFromFileName(fileName(path));
}

EngramInfo engramInfo(const ModelEntry &entry)
{
    if (const auto external = entry.launchPle())
        return {pleTensorTypeLabel(MetadataCache::instance().read(*external), *external), QStringLiteral("external"),
                fileName(*external)};
    if (entry.baseReadLazyBytes.value_or(0) > 0 || entry.readLazySizeBytes() > 0
        || entry.metadata.contains("__ple_tensor_type__"))
        return {pleTensorTypeLabel(entry.metadata), QStringLiteral("embedded"), fileName(entry.path)};
    return {};
}

Json loraMetadataSummary(const QString &path, const Json *metadata)
{
    const Json md = metadata ? *metadata : MetadataCache::instance().read(path);
    const QFileInfo info(path);
    auto text = [&](const char *key) {
        const Json *v = py::get(md, key);
        return v == nullptr ? std::string() : py::strOrEmpty(*v);
    };
    Json alpha = nullptr, rank = nullptr, dtype = nullptr;
    if (const Json *v = py::get(md, "adapter.lora.alpha"); !py::isNone(v))
        if (const auto f = py::toFloat(*v); f && std::isfinite(*f))
            alpha = *f;
    if (const Json *v = py::get(md, "__lora_rank__"); !py::isNone(v))
        if (const auto n = py::toInt(*v))
            rank = *n;
    if (const Json *v = py::get(md, "__lora_tensor_type__"); !py::isNone(v))
        if (const auto n = py::toInt(*v); n && *n >= 0)
            if (const QString label = ggmlTypeName(uint32_t(*n)); !label.isEmpty())
                dtype = py::s(label);
    const Json *count = py::get(md, "__lora_tensors__");
    const std::string name = text("general.name");
    return Json{{"path", py::s(QDir::toNativeSeparators(path))},
                {"filename", py::s(info.fileName())},
                {"name", name.empty() ? py::s(info.completeBaseName()) : name},
                {"architecture", text("general.architecture")},
                {"base_model", text("general.base_model.0.name")},
                {"alpha", alpha},
                {"rank", rank},
                {"dtype", dtype},
                {"tensor_count", count ? py::toInt(*count).value_or(0) : 0},
                {"size_bytes", info.exists() ? info.size() : 0}};
}

QList<ModelEntry> scanModels(const QString &rootIn, const ScanOptions &options)
{
    const QFileInfo rootInfo(rootIn);
    if (!rootInfo.exists() || !rootInfo.isDir())
        return {};
    const QString root = QDir::fromNativeSeparators(rootIn);
    auto cancelled = [&] { return options.cancel != nullptr && options.cancel->load(); };

    // Files in an engram/ folder are never models, drafters or projectors; only
    // the ones holding nothing but the table take part in the pairing.
    QStringList allGguf;
    QStringList engramFiles;
    for (const QString &f : globFiles(root, QStringLiteral("*.gguf")))
        (isInEngramFolder(f) ? engramFiles : allGguf) << f;
    const QStringList allMmprojExt = globFiles(root, QStringLiteral("*.mmproj"));
    QStringList mmprojs = allMmprojExt;
    QStringList drafts;
    QStringList models;
    QHash<QString, qint64> fileSizes;
    for (const QString &f : allGguf) {
        if (cancelled())
            return {};
        if (naming::isMmprojFilename(fileName(f))) {
            mmprojs << f;
            continue;
        }
        std::optional<qint64> size;
        const QFileInfo info(f);
        if (info.exists()) {
            size = info.size();
            fileSizes.insert(f, *size);
        }
        if (naming::isDraftFilename(fileName(f), size))
            drafts << f;
        else
            models << f;
    }

    struct SplitGroup {
        QString parent;
        QString base;
        QMap<int, QString> parts;
    };
    QList<SplitGroup> splitGroups; // insertion-ordered like the Python dict
    QStringList singleModels;
    for (const QString &m : models) {
        const auto info = naming::splitGgufKey(fileName(m));
        if (!info) {
            singleModels << m;
            continue;
        }
        const QString parent = parentKey(m);
        auto it = std::find_if(splitGroups.begin(), splitGroups.end(),
                               [&](const SplitGroup &g) { return g.parent == parent && g.base == info->base; });
        if (it == splitGroups.end()) {
            splitGroups.append(SplitGroup{parent, info->base, {}});
            it = splitGroups.end() - 1;
        }
        it->parts[info->part] = m;
    }

    auto primaryOf = [](const SplitGroup &g) { return g.parts.contains(1) ? g.parts.value(1) : g.parts.first(); };

    QHash<QString, Json> metadataByPath;
    auto readInto = [&](const QStringList &paths) {
        const QList<Json> values = MetadataCache::instance().readMany(paths);
        for (qsizetype i = 0; i < paths.size(); ++i)
            metadataByPath.insert(paths[i], values[i]);
    };
    if (options.readMetadata) {
        QStringList toRead = singleModels;
        toRead << drafts << engramFiles;
        for (const auto &g : splitGroups)
            toRead << primaryOf(g);
        readInto(toRead);
    }
    if (cancelled())
        return {};

    const QMap<QString, QStringList> mmprojByParent = byParent(mmprojs);

    struct SingleMeta {
        QString path;
        qint64 size;
        Json md;
    };
    std::vector<SingleMeta> singleMeta;
    QStringList pleShards;
    QStringList loraFiles;
    // LoRA adapters and PLE / engram / n-gram tables are never models; they
    // attach to a target via --lora / --ple.
    auto isLora = [&](const QString &f, const Json &md) {
        return options.readMetadata ? isLoraAdapter(md)
                                    : naming::isLoraFilename(fileName(f), fileName(parentOf(f)));
    };
    auto isPleTable = [&](const QString &f, const Json &md) {
        return options.readMetadata ? isPleOnlyShard(md) : naming::isPleShardFilename(fileName(f));
    };
    for (const QString &f : engramFiles)
        if (isPleTable(f, metadataByPath.value(f, Json::object())))
            pleShards << f;
    QStringList sortedSingles = singleModels;
    std::stable_sort(sortedSingles.begin(), sortedSingles.end(), pathLess);
    for (const QString &m : sortedSingles) {
        qint64 size = 0;
        if (fileSizes.contains(m)) {
            size = fileSizes.value(m);
        } else {
            const QFileInfo info(m);
            if (!info.exists())
                continue;
            size = info.size();
        }
        Json md = options.readMetadata ? metadataByPath.value(m, Json::object()) : Json::object();
        if (py::truthy(md) && isDrafterFile(md)) {
            if (!drafts.contains(m))
                drafts << m;
            continue;
        }
        if (isLora(m, md)) {
            loraFiles << m;
            continue;
        }
        if (isPleTable(m, md)) {
            pleShards << m;
            continue;
        }
        singleMeta.push_back({m, size, md});
    }

    // A lone "-0000N-of-0000M" part holding only the table (or a LoRA) is a
    // sidecar as well, not an incomplete model.
    for (qsizetype i = splitGroups.size() - 1; i >= 0; --i) {
        if (splitGroups[i].parts.size() != 1)
            continue;
        const QString sole = splitGroups[i].parts.first();
        const Json md = metadataByPath.value(sole, Json::object());
        if (isLora(sole, md))
            loraFiles << sole;
        else if (isPleTable(sole, md))
            pleShards << sole;
        else
            continue;
        splitGroups.removeAt(i);
    }

    // Split models: read every remaining shard of models declaring MTP or a
    // read-lazy row table, in one bounded pool.
    if (options.readMetadata) {
        QStringList extraShards;
        for (const auto &g : splitGroups) {
            if (g.parts.size() <= 1)
                continue;
            const QString part1 = primaryOf(g);
            const Json primaryMd = metadataByPath.value(part1, Json::object());
            // b13007 TENSOR_READ_LAZY architectures plus PLE / engram keys (5.7.2).
            if (declaresNextnPositive(primaryMd) || declaresReadLazyTable(primaryMd))
                for (const QString &p : g.parts)
                    if (p != part1)
                        extraShards << p;
        }
        if (!extraShards.isEmpty())
            readInto(extraShards);

        // 5.7.8: a single-file model misnamed "*-00001-of-00002" that embeds its
        // table does not load a table copied beside it as part 2 (llama.cpp
        // reads split.count), so that file is a sidecar and not counted.
        for (auto &g : splitGroups) {
            if (g.parts.size() <= 1 || !g.parts.contains(1))
                continue;
            const Json p1 = metadataByPath.value(g.parts.value(1), Json::object());
            if (!py::truthy(p1) || py::intOr(p1, "split.count", 0).value_or(0) > 1
                || py::intOr(p1, "__read_lazy_tensor_bytes__", 0).value_or(0) <= 0)
                continue;
            for (const int part : g.parts.keys()) {
                const QString extra = g.parts.value(part);
                if (part != 1 && isPleOnlyShard(metadataByPath.value(extra, Json::object()))) {
                    g.parts.remove(part);
                    pleShards << extra;
                }
            }
        }
    }

    // Sidecars by folder; those in an engram/, ngram/, ple/ or loras/ subfolder
    // also count for the folder above it.
    auto indexSidecars = [](QStringList files, auto isSidecarDir) {
        std::stable_sort(files.begin(), files.end(), pathLess);
        std::stable_sort(files.begin(), files.end(),
                         [](const QString &a, const QString &b) { return fileName(a).toLower() < fileName(b).toLower(); });
        QMap<QString, QStringList> index;
        for (const QString &f : files) {
            index[parentKey(f)].append(f);
            if (isSidecarDir(fileName(parentOf(f))))
                index[parentKey(parentOf(f))].append(f);
        }
        return index;
    };
    const QMap<QString, QStringList> pleByParent = indexSidecars(pleShards, naming::isPleSidecarDir);
    const QMap<QString, QStringList> loraByParent = indexSidecars(loraFiles, naming::isLoraSidecarDir);
    // Model folder first, then its parent (family) folder unless it is the root.
    auto localPool = [&root](const QMap<QString, QStringList> &index, const QString &modelDir) {
        QStringList out = index.value(modelDir);
        const QString up = parentKey(modelDir);
        if (QDir::cleanPath(modelDir) != QDir::cleanPath(root) && up != modelDir)
            for (const QString &f : index.value(up))
                if (!out.contains(f))
                    out << f;
        return out;
    };
    // Attaches the LoRA adapters and PLE tables in reach to a finished entry.
    auto attachSidecars = [&](ModelEntry &e, const QString &pairingPath, const QString &parent) {
        e.folderPleShards = localPool(pleByParent, parent);
        e.folderLoras = localPool(loraByParent, parent);
        e.baseSizeBytes = e.sizeBytes;
        e.baseReadLazyBytes = e.readLazySizeBytes();
        if (!options.readMetadata) {
            e.loraCandidates = e.folderLoras;
            return;
        }
        e.loraCandidates = naming::findLoraCandidates(pairingPath, e.metadata, e.folderLoras, metadataByPath);
        e.pleCandidates = naming::findPleCandidates(pairingPath, e.metadata, e.folderPleShards, metadataByPath, true);
        const QStringList automatic =
            naming::findPleCandidates(pairingPath, e.metadata, e.folderPleShards, metadataByPath);
        if (!automatic.isEmpty()) {
            const Json shardMd = metadataByPath.value(automatic.first(), Json::object());
            applyPleShardSelection(e, automatic.first(), &shardMd);
        }
    };

    const QMap<QString, QStringList> draftByParent = byParent(drafts);
    QList<ModelEntry> entries;
    for (const auto &sm : singleMeta) {
        const QString parent = parentKey(sm.path);
        const QStringList localMmprojs = mmprojByParent.value(parent);
        const QStringList localDrafts = draftByParent.value(parent);
        ModelEntry e;
        e.path = sm.path;
        e.name = QFileInfo(sm.path).completeBaseName();
        e.group = groupFor(root, sm.path);
        e.sizeBytes = sm.size;
        const Json &md = sm.md;
        e.mmproj = naming::findMmproj(sm.path, localMmprojs, &md);
        e.mmprojCandidates = naming::findMmprojCandidates(sm.path, localMmprojs, &md);
        e.draft = naming::findDraft(sm.path, localDrafts);
        e.folderMmprojs = localMmprojs;
        e.folderDrafts = localDrafts;
        e.metadata = md;
        e.partPaths = {sm.path};
        attachSidecars(e, sm.path, parent);
        entries << e;
    }

    QList<SplitGroup> sortedGroups = splitGroups;
    std::stable_sort(sortedGroups.begin(), sortedGroups.end(),
                     [](const SplitGroup &a, const SplitGroup &b) { return a.base.toLower() < b.base.toLower(); });
    for (const auto &g : sortedGroups) {
        if (cancelled())
            return {};
        const QString part1 = primaryOf(g);
        qint64 totalSize = 0;
        for (const QString &p : g.parts) {
            if (fileSizes.contains(p))
                totalSize += fileSizes.value(p);
            else if (QFileInfo(p).exists())
                totalSize += QFileInfo(p).size();
        }
        if (totalSize == 0)
            continue;
        const QStringList orderedParts = g.parts.values(); // QMap iterates by part index
        const QString pairingPath = parentOf(part1) + QLatin1Char('/') + g.base + QStringLiteral(".gguf");
        Json md = options.readMetadata ? metadataByPath.value(part1, Json::object()) : Json::object();
        if (options.readMetadata && orderedParts.size() > 1) {
            std::vector<Json> shardMd;
            for (const QString &p : orderedParts)
                shardMd.push_back(metadataByPath.value(p, Json::object()));
            long long lazyBytes = 0;
            for (const auto &item : shardMd) {
                const Json *v = py::get(item, "__read_lazy_tensor_bytes__");
                const Json value = (v == nullptr || !py::truthy(*v)) ? Json(0) : *v;
                lazyBytes += std::max<long long>(0, py::toInt(value).value_or(0));
            }
            if (lazyBytes > 0)
                md["__read_lazy_tensor_bytes__"] = lazyBytes;
            for (const char *key : {"__ple_tensor_type__", "__ple_tensor_dims__"}) // 5.7.8
                if (!md.contains(key))
                    for (const auto &item : shardMd)
                        if (const Json *v = py::get(item, key)) {
                            md[key] = *v;
                            break;
                        }
            // 5.8.2: a metadata-only first shard (0 tensors) knows neither the tensor types nor the
            // highest block index; take both from the other shards.
            if (const Json *types = py::get(md, "__ggml_types__"); types == nullptr || !py::truthy(*types)) {
                std::set<long long> merged;
                for (const auto &item : shardMd)
                    if (const Json *v = py::get(item, "__ggml_types__"); v != nullptr && v->is_array())
                        for (const auto &id : *v)
                            if (const auto n = py::toInt(id))
                                merged.insert(*n);
                if (!merged.empty())
                    md["__ggml_types__"] = Json(merged);
            }
            {
                auto maxBlockOf = [](const Json &item) -> long long {
                    const Json *v = py::get(item, "__max_block_index__");
                    return v == nullptr || !py::truthy(*v) ? -1 : py::toInt(*v).value_or(-1);
                };
                if (maxBlockOf(md) < 0) {
                    long long best = -1;
                    for (const auto &item : shardMd)
                        best = std::max(best, maxBlockOf(item));
                    if (best >= 0)
                        md["__max_block_index__"] = best;
                }
            }
            // Native-only: exact MoE expert bytes per layer for split models.
            // The header reader (like Python) skips them for shards, which
            // left split MoE models without exact expert placement and
            // without the device MoE cache consolidation. Sum every shard.
            if (!md.contains("__moe_expert_bytes_by_layer__")) {
                const std::string arch = architectureOf(md);
                const long long nLayers = py::intOr(md, arch + ".block_count", 0).value_or(0);
                const long long nExperts = py::intOr(md, arch + ".expert_count", 0).value_or(0);
                if (nLayers > 0 && nExperts > 0) {
                    std::vector<int64_t> total(size_t(nLayers), 0);
                    bool ok = true;
                    for (const QString &p : orderedParts) {
                        const auto spans = readShardMoeExpertBytes(p, nLayers);
                        if (!spans) {
                            ok = false;
                            break;
                        }
                        for (size_t i = 0; i < total.size(); ++i)
                            total[i] += (*spans)[i];
                    }
                    if (ok && std::any_of(total.begin(), total.end(), [](int64_t v) { return v > 0; })) {
                        Json arr = Json::array();
                        for (int64_t v : total)
                            arr.push_back(v);
                        md["__moe_expert_bytes_by_layer__"] = arr;
                    }
                }
            }
            if (declaresNextnPositive(md)) {
                bool scansComplete = true;
                for (const auto &item : shardMd) {
                    const Json *v = py::get(item, "__tensor_scan_complete__");
                    if (v == nullptr || !v->is_boolean() || !v->get<bool>())
                        scansComplete = false;
                }
                if (scansComplete) {
                    const std::string arch = architectureOf(md);
                    const long long blockCount = py::intOr(md, arch + ".block_count", 0).value_or(0);
                    bool found = false;
                    for (const auto &item : shardMd) {
                        const Json *scan = py::get(item, "__mtp_scan__");
                        if (scan != nullptr && scan->is_string() && scan->get<std::string>() == "found")
                            found = true;
                    }
                    if (!found && blockCount > 0) {
                        for (const auto &item : shardMd) {
                            const Json *mb = py::get(item, "__max_block_index__");
                            const long long maxBlock = mb == nullptr ? -1 : py::toInt(*mb).value_or(-1);
                            if (maxBlock >= blockCount)
                                found = true;
                        }
                    }
                    md["__mtp_scan__"] = found ? "found" : "absent";
                }
            }
        }
        const QStringList localMmprojs = mmprojByParent.value(g.parent);
        const QStringList localDrafts = draftByParent.value(g.parent);
        ModelEntry e;
        e.path = part1;
        e.name = g.base;
        e.group = groupFor(root, part1);
        e.sizeBytes = totalSize;
        e.mmproj = naming::findMmproj(pairingPath, localMmprojs, &md);
        e.mmprojCandidates = naming::findMmprojCandidates(pairingPath, localMmprojs, &md);
        e.draft = naming::findDraft(pairingPath, localDrafts);
        e.folderMmprojs = localMmprojs;
        e.folderDrafts = localDrafts;
        e.metadata = md;
        e.partPaths = orderedParts;
        attachSidecars(e, pairingPath, g.parent);
        entries << e;
    }

    for (auto &e : entries) {
        if (!e.draft)
            continue;
        const Json *scan = py::get(e.metadata, "__mtp_scan__");
        const bool found = scan != nullptr && scan->is_string() && scan->get<std::string>() == "found";
        const QString dn = fileName(*e.draft).toLower();
        if (found && e.hasEmbeddedMtp()
            && (dn.startsWith(QLatin1String("mtp-")) || dn.startsWith(QLatin1String("mtp_"))
                || dn.startsWith(QLatin1String("mtp."))))
            e.draft.reset();
    }

    if (options.readMetadata)
        MetadataCache::instance().flush();
    return entries;
}

QMap<QString, QList<ModelEntry>> groupEntries(const QList<ModelEntry> &entries)
{
    QMap<QString, QList<ModelEntry>> out;
    for (const auto &e : entries)
        out[e.group].append(e);
    return out;
}

} // namespace autotuner::gguf
