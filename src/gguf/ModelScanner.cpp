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
    static const RE re(
        QStringLiteral("(?:^|[-_.])(?:ngram|ple)(?:[-_.](?:bf16|f16|f32|q\\d+[a-z0-9_]*|iq\\d+[a-z0-9_]*))?\\.gguf$"), CI);
    return re;
}

bool isPleShardFilename(const QString &filename)
{
    return pleShardFilenamePattern().match(filename).hasMatch();
}

QString pleShardBaseStem(const QString &filename)
{
    const auto m = pleShardFilenamePattern().match(filename);
    const QString stem = m.hasMatch() ? filename.left(m.capturedStart()) : QFileInfo(filename).completeBaseName();
    return canonicalSep(stem);
}

int plePrecisionRank(const QString &path)
{
    const QString low = fileName(path).toLower();
    if (low.contains(QLatin1String("bf16")))
        return 0;
    if (low.contains(QLatin1String("f16")) || low.contains(QLatin1String("fp16")))
        return 1;
    if (low.contains(QLatin1String("f32")) || low.contains(QLatin1String("fp32")))
        return 2;
    if (low.contains(QLatin1String("q8_0")) || low.contains(QLatin1String("q8")))
        return 3;
    return 4;
}

QStringList findPleCandidates(const QString &modelPath, const Json &modelMd, const QStringList &candidates,
                              const QHash<QString, Json> &metadataByPath)
{
    if (candidates.isEmpty() || !declaresReadLazyTable(modelMd))
        return {};
    {
        const Json *v = py::get(modelMd, "__read_lazy_tensor_bytes__");
        const long long existing = (v == nullptr || !py::truthy(*v)) ? 0 : py::toInt(*v).value_or(0);
        if (existing > 0)
            return {};
    }
    const QString modelStem = canonicalSep(stripQuantKeepVariant(fileName(modelPath)));
    auto splitTensors = [](const Json &md) -> std::optional<long long> {
        const Json *v = py::get(md, "split.tensors.count");
        if (v == nullptr || v->is_null())
            return std::nullopt;
        return py::toInt(*v);
    };
    const auto modelSplit = splitTensors(modelMd);
    struct Scored {
        int prefixRank, dirRank, precision, negCp;
        QString key;
        QString path;
    };
    std::vector<Scored> scored;
    for (const QString &cand : candidates) {
        const auto candSplit = splitTensors(metadataByPath.value(cand, Json::object()));
        if (modelSplit && candSplit && *modelSplit != *candSplit)
            continue;
        if (sizeLabelsConflict(fileName(modelPath), fileName(cand)))
            continue;
        const QString candStem = pleShardBaseStem(fileName(cand));
        const int cp = (!modelStem.isEmpty() && !candStem.isEmpty()) ? commonPrefixLen(modelStem, candStem) : 0;
        const int len = int(candStem.size());
        const bool prefixOk = !candStem.isEmpty() && cp >= std::min(len, std::max(5, len / 2));
        const bool splitMatch = modelSplit && candSplit && *modelSplit == *candSplit;
        if (!prefixOk && !(splitMatch && candidates.size() == 1))
            continue;
        const int dirRank = parentKey(cand) == parentKey(modelPath) ? 0 : 1;
        scored.push_back({prefixOk ? 0 : 1, dirRank, plePrecisionRank(cand), -cp, fileName(cand).toLower(), cand});
    }
    std::stable_sort(scored.begin(), scored.end(), [](const Scored &a, const Scored &b) {
        return std::tie(a.prefixRank, a.dirRank, a.precision, a.negCp, a.key)
               < std::tie(b.prefixRank, b.dirRank, b.precision, b.negCp, b.key);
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
        QStringLiteral("(?:^|[-_.])(?:assistant|draft|mtp|eagle3|eagle|dflash|dspark|lilicorr)(?=[-_.]|$)"), CI);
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
    return !modelSizes.isEmpty() && !draftSizes.isEmpty() && !modelSizes.intersects(draftSizes);
}

bool isDraftFilename(const QString &name, std::optional<qint64> sizeBytes)
{
    static const QStringList tokens = {
        QStringLiteral("assistant"), QStringLiteral("draft"),  QStringLiteral("mtp"),
        QStringLiteral("eagle3"),    QStringLiteral("eagle"),  QStringLiteral("dflash"),
        QStringLiteral("dspark"),    QStringLiteral("lilicorr"),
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

QList<ModelEntry> scanModels(const QString &rootIn, const ScanOptions &options)
{
    const QFileInfo rootInfo(rootIn);
    if (!rootInfo.exists() || !rootInfo.isDir())
        return {};
    const QString root = QDir::fromNativeSeparators(rootIn);
    auto cancelled = [&] { return options.cancel != nullptr && options.cancel->load(); };

    // External per-layer embedding files (<model>/engram/) are offered by the
    // Engram selector only, never as models, drafters or projectors.
    QStringList allGguf;
    for (const QString &f : globFiles(root, QStringLiteral("*.gguf")))
        if (!isInEngramFolder(f))
            allGguf << f;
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
        toRead << drafts;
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
        // 5.7.6: standalone PLE / n-gram table shards are never models; they
        // pair onto a target via --ple.
        if ((py::truthy(md) && isPleOnlyShard(md))
            || (!options.readMetadata && naming::isPleShardFilename(fileName(m)))) {
            pleShards << m;
            continue;
        }
        singleMeta.push_back({m, size, md});
    }

    // Shards beside the model, or in an ngram/ or ple/ subfolder next to it.
    QMap<QString, QStringList> pleByParent;
    {
        QStringList sorted = pleShards;
        std::stable_sort(sorted.begin(), sorted.end(),
                         [](const QString &a, const QString &b) { return fileName(a).toLower() < fileName(b).toLower(); });
        for (const QString &p : sorted) {
            pleByParent[parentKey(p)].append(p);
            const QString dirName = QFileInfo(parentOf(p)).fileName().toLower();
            if (dirName == QLatin1String("ngram") || dirName == QLatin1String("ple"))
                pleByParent[parentKey(parentOf(p))].append(p);
        }
    }
    // Pairs the best shard onto an entry and folds its size into the entry.
    auto pairPle = [&](ModelEntry &e, const QString &pairingPath, Json &md, const QString &parent) {
        if (!options.readMetadata)
            return;
        const QStringList matched =
            naming::findPleCandidates(pairingPath, md, pleByParent.value(parent), metadataByPath);
        if (matched.isEmpty())
            return;
        const QString &paired = matched.first();
        qint64 pleSize = fileSizes.contains(paired) ? fileSizes.value(paired) : QFileInfo(paired).size();
        const Json pleMd = metadataByPath.value(paired, Json::object());
        long long pleLazy = 0;
        if (const Json *v = py::get(pleMd, "__read_lazy_tensor_bytes__"); v != nullptr && py::truthy(*v))
            pleLazy = py::toInt(*v).value_or(0);
        if (pleLazy <= 0)
            pleLazy = pleSize;
        e.sizeBytes += pleSize;
        if (pleLazy > 0)
            md["__read_lazy_tensor_bytes__"] = pleSize ? std::min<long long>(pleLazy, pleSize) : pleLazy;
        e.pleShard = paired;
        e.pleCandidates = matched;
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
        Json md = sm.md;
        pairPle(e, sm.path, md, parent);
        e.mmproj = naming::findMmproj(sm.path, localMmprojs, &md);
        e.mmprojCandidates = naming::findMmprojCandidates(sm.path, localMmprojs, &md);
        e.draft = naming::findDraft(sm.path, localDrafts);
        e.folderMmprojs = localMmprojs;
        e.folderDrafts = localDrafts;
        e.metadata = md;
        e.partPaths = {sm.path};
        entries << e;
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
            const bool declaresNextn = declaresNextnPositive(primaryMd);
            // b13007 TENSOR_READ_LAZY architectures plus PLE / engram keys (5.7.2).
            const bool lazyTable = declaresReadLazyTable(primaryMd);
            if (declaresNextn || lazyTable)
                for (const QString &p : g.parts)
                    if (p != part1)
                        extraShards << p;
        }
        if (!extraShards.isEmpty())
            readInto(extraShards);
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
        pairPle(e, pairingPath, md, g.parent);
        e.mmproj = naming::findMmproj(pairingPath, localMmprojs, &md);
        e.mmprojCandidates = naming::findMmprojCandidates(pairingPath, localMmprojs, &md);
        e.draft = naming::findDraft(pairingPath, localDrafts);
        e.folderMmprojs = localMmprojs;
        e.folderDrafts = localDrafts;
        e.metadata = md;
        e.partPaths = orderedParts;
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
