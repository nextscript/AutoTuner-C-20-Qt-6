#include "settings/AppSettings.h"

#include "core/AppPaths.h"
#include "gguf/MetadataCache.h" // statSignature (st_size, st_mtime_ns like CPython)

#include <QCoreApplication>
#include <QCryptographicHash>
#include <QDateTime>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QRandomGenerator>
#include <QRecursiveMutex>
#include <QRegularExpression>
#include <QStringDecoder>

#include <algorithm>
#include <cmath>
#include <memory>

namespace autotuner::settings {

namespace {

const QString kFileName = QStringLiteral("autotuner_settings.json");
constexpr int kMigrationSchema = 1;

QRecursiveMutex &lock()
{
    static QRecursiveMutex m;
    return m;
}

// Immutable snapshots: readers keep the one they started with alive, a save
// only swaps the pointer (Python relies on the GIL for the same guarantee).
using Snapshot = std::shared_ptr<const Json>;

struct Cache {
    QString pathKey;
    qint64 size = -1;
    long long mtime = -1;
    Snapshot data = std::make_shared<const Json>(Json::object());
};
Cache &cache()
{
    static Cache c;
    return c;
}
QSet<QString> &migratedTargets()
{
    static QSet<QString> s;
    return s;
}

using Guard = QMutexLocker<QRecursiveMutex>;

std::string ss(const QString &s)
{
    return py::s(s);
}

QString qq(const std::string &s)
{
    return py::q(s);
}

bool isDict(const Json *v)
{
    return v != nullptr && v->is_object();
}

// value if isinstance(value, dict) else {}
Json dictOrEmpty(const Json &settings, const QString &key)
{
    const Json *v = py::get(settings, ss(key));
    return isDict(v) ? *v : Json::object();
}

// str(Path(p)) - pathlib's lexical normalisation (no filesystem access).
QString pyPathStr(const QString &raw)
{
    if (raw.isEmpty())
        return QStringLiteral(".");
#ifdef Q_OS_WIN
    QString p = raw;
    p.replace(QLatin1Char('/'), QLatin1Char('\\'));
    QString prefix;
    if (p.startsWith(QStringLiteral("\\\\"))) {
        prefix = QStringLiteral("\\\\");
        p = p.mid(2);
    } else if (p.size() >= 2 && p.at(1) == QLatin1Char(':')) {
        prefix = p.left(2);
        p = p.mid(2);
        if (p.startsWith(QLatin1Char('\\'))) {
            prefix += QLatin1Char('\\');
            p = p.mid(1);
        }
    } else if (p.startsWith(QLatin1Char('\\'))) {
        prefix = QStringLiteral("\\");
        p = p.mid(1);
    }
    QStringList parts;
    for (const QString &part : p.split(QLatin1Char('\\'), Qt::SkipEmptyParts))
        if (part != QLatin1String("."))
            parts << part;
    const QString joined = prefix + parts.join(QLatin1Char('\\'));
    return joined.isEmpty() ? QStringLiteral(".") : joined;
#else
    const bool abs = raw.startsWith(QLatin1Char('/'));
    const bool doubleSlash = raw.startsWith(QStringLiteral("//")) && !raw.startsWith(QStringLiteral("///"));
    QStringList parts;
    for (const QString &part : raw.split(QLatin1Char('/'), Qt::SkipEmptyParts))
        if (part != QLatin1String("."))
            parts << part;
    const QString joined = (doubleSlash ? QStringLiteral("//") : abs ? QStringLiteral("/") : QString())
                           + parts.join(QLatin1Char('/'));
    return joined.isEmpty() ? QStringLiteral(".") : joined;
#endif
}

Json readJsonDict(const QString &path)
{
    QFile f(path);
    if (!f.exists() || f.size() > 64LL * 1024 * 1024 || !f.open(QIODevice::ReadOnly))
        return Json::object();
    const QByteArray b = f.readAll();
    Json v = Json::parse(b.constData(), b.constData() + b.size(), nullptr, false);
    return (!v.is_discarded() && v.is_object()) ? v : Json::object();
}

// Python json.dump(payload, indent=2, ensure_ascii=False): same layout.
QByteArray dumpPython(const Json &payload)
{
    return QByteArray::fromStdString(payload.dump(2, ' ', false, Json::error_handler_t::replace));
}

bool atomicWriteJson(const QString &path, const Json &payload)
{
    return writeFileAtomically(path, dumpPython(payload));
}

Json deepMerge(const Json &older, const Json &newer)
{
    Json merged = older;
    for (auto it = newer.begin(); it != newer.end(); ++it) {
        const Json *prev = py::get(merged, it.key());
        if (isDict(prev) && it.value().is_object())
            merged[it.key()] = deepMerge(*prev, it.value());
        else
            merged[it.key()] = it.value();
    }
    return merged;
}

bool envTruthy(const char *name)
{
    const QString v = qEnvironmentVariable(name).trimmed().toLower();
    return v == QLatin1String("1") || v == QLatin1String("true") || v == QLatin1String("yes") || v == QLatin1String("on");
}

QStringList legacyCandidates()
{
    if (!qEnvironmentVariable("AUTOTUNER_DATA_DIR").trimmed().isEmpty() && !envTruthy("AUTOTUNER_MIGRATE_LEGACY"))
        return {};
    QStringList roots{pyHome()};
    // The native build behaves like the frozen (PyInstaller) build: the
    // executable directory and, for repository builds, its "dist" parent.
    if (QCoreApplication::instance() != nullptr) {
        const QString exeDir = QCoreApplication::applicationDirPath();
        roots << exeDir;
        if (QFileInfo(exeDir).fileName().toCaseFolded() == QLatin1String("dist"))
            roots << QFileInfo(exeDir).path();
    }
    const QString target = pyResolve(appDataDir());
    QStringList candidates;
    QSet<QString> seen;
    for (const QString &root : roots) {
        const QString path = pyResolve(root + QLatin1Char('/') + kFileName);
        const QString key = normcase(path);
        if (seen.contains(key) || normcase(QFileInfo(path).path()) == normcase(target))
            continue;
        seen.insert(key);
        candidates << path;
    }
    return candidates;
}

QString legacySignature(const QString &path)
{
    qint64 size = 0;
    long long mtime = 0;
    if (!gguf::statSignature(path, &size, &mtime))
        return {};
    const QString identity = QStringLiteral("%1|%2|%3").arg(normcase(pyResolve(path))).arg(size).arg(mtime);
    return QString::fromLatin1(QCryptographicHash::hash(identity.toUtf8(), QCryptographicHash::Sha256).toHex());
}

void copyLegacyBackup(const QString &source, const QString &signature, const QString &targetDir)
{
    if (signature.isEmpty())
        return;
    const QString dir = targetDir + QStringLiteral("/migrations");
    QString parentName = QFileInfo(QFileInfo(source).path()).fileName();
    if (parentName.isEmpty())
        parentName = QStringLiteral("home");
    const QString backup = dir + QLatin1Char('/') + parentName + QLatin1Char('-') + signature.left(12) + QStringLiteral(".json");
    QDir().mkpath(dir);
    if (QFileInfo::exists(backup))
        return;
    if (QFile::copy(source, backup)) { // shutil.copy2: keep the timestamp
        QFile b(backup);
        if (b.open(QIODevice::ReadWrite))
            b.setFileTime(QFileInfo(source).lastModified(), QFileDevice::FileModificationTime);
    }
}

void migrateLegacySettings(const QString &target)
{
    const QString targetDir = QFileInfo(target).path();
    const QString statePath = targetDir + QStringLiteral("/.migration-state.json");
    Json state = readJsonDict(statePath);
    const Json *schema = py::get(state, "schema");
    if (schema == nullptr || !(schema->is_number_integer() || schema->is_number_unsigned())
        || py::toInt(*schema).value_or(-1) != kMigrationSchema) {
        state = Json::object();
        state["schema"] = kMigrationSchema;
        state["sources"] = Json::object();
    }
    if (!isDict(py::get(state, "sources")))
        state["sources"] = Json::object();

    // Python reads the target unconditionally; it is only used when a legacy
    // file has to be merged, so read it then (saves a second parse of a large
    // settings file on every start).
    long long currentMtime = -1;
    {
        qint64 sz = 0;
        if (!gguf::statSignature(target, &sz, &currentMtime))
            currentMtime = -1;
    }
    struct Candidate {
        long long mtime;
        QString source;
        QString signature;
        Json incoming;
    };
    std::vector<Candidate> candidates;
    for (const QString &source : legacyCandidates()) {
        const QString signature = legacySignature(source);
        const Json *known = py::get(state["sources"], ss(normcase(source)));
        if (signature.isEmpty() || (known != nullptr && known->is_string() && qq(known->get<std::string>()) == signature))
            continue;
        Json incoming = readJsonDict(source);
        if (incoming.empty())
            continue;
        qint64 sz = 0;
        long long mtime = 0;
        if (!gguf::statSignature(source, &sz, &mtime))
            mtime = 0;
        candidates.push_back({mtime, source, signature, incoming});
    }
    std::stable_sort(candidates.begin(), candidates.end(), [](const Candidate &a, const Candidate &b) {
        if (a.mtime != b.mtime)
            return a.mtime < b.mtime;
        return normcase(a.source) < normcase(b.source);
    });
    bool imported = false;
    Json current = candidates.empty() ? Json::object() : readJsonDict(target);
    for (const auto &c : candidates) {
        copyLegacyBackup(c.source, c.signature, targetDir);
        if (c.mtime >= currentMtime) {
            current = deepMerge(current, c.incoming);
            currentMtime = c.mtime;
        } else {
            current = deepMerge(c.incoming, current);
        }
        state["sources"][ss(normcase(c.source))] = ss(c.signature);
        imported = true;
    }
    if (imported && atomicWriteJson(target, current))
        atomicWriteJson(statePath, state);
}

QString settingsFile()
{
    const QString target = appDataDir() + QLatin1Char('/') + kFileName;
    const QString key = normcase(pyResolve(target));
    Guard g(&lock());
    if (!migratedTargets().contains(key)) {
        migrateLegacySettings(target);
        migratedTargets().insert(key);
    }
    return target;
}

// _read_settings_shared(): the process cache, re-parsed only when the file
// signature changed. The snapshot must not be mutated.
Snapshot snapshot()
{
    const QString path = settingsFile();
    const QString key = normcase(pyResolve(path));
    qint64 size = 0;
    long long mtime = 0;
    if (!gguf::statSignature(path, &size, &mtime)) {
        size = 0;
        mtime = 0;
    }
    {
        Guard g(&lock());
        const Cache &c = cache();
        if (key == c.pathKey && size == c.size && mtime == c.mtime)
            return c.data;
    }
    Json data = Json::object();
    if (!(size == 0 && mtime == 0)) {
        QFile f(path);
        if (f.open(QIODevice::ReadOnly)) {
            const QByteArray b = f.readAll();
            Json parsed = Json::parse(b.constData(), b.constData() + b.size(), nullptr, false);
            if (!parsed.is_discarded() && parsed.is_object())
                data = parsed;
        }
    }
    Guard g(&lock());
    Cache &c = cache();
    c.pathKey = key;
    c.size = size;
    c.mtime = mtime;
    c.data = std::make_shared<const Json>(std::move(data));
    return c.data;
}

void update(const QString &key, const Json &value)
{
    Guard g(&lock());
    Json s = loadSettings();
    s[ss(key)] = value;
    saveSettings(s);
}

QString osPathKey(const QString &key)
{
    return key + QLatin1Char('.') + osKeySuffix();
}

std::optional<QString> getOsPath(const QString &key)
{
    const Snapshot held = snapshot();
    const Json &s = *held;
    for (const QString &k : {osPathKey(key), key}) {
        const Json *p = py::get(s, ss(k));
        if (p != nullptr && py::truthy(*p) && p->is_string()) {
            const QString pp = pyPathStr(qq(p->get<std::string>()));
            if (QFileInfo::exists(pp))
                return pp;
        }
    }
    return std::nullopt;
}

void setOsPath(const QString &key, const QString &value)
{
    Guard g(&lock());
    Json s = loadSettings();
    s[ss(osPathKey(key))] = ss(value);
    s[ss(key)] = ss(value);
    saveSettings(s);
}

QList<PathEnabled> readPathList(const QString &key)
{
    const Snapshot held = snapshot();
    const Json &s = *held;
    const Json *raw = py::get(s, ss(osPathKey(key)));
    if (raw == nullptr || !raw->is_array() || raw->empty())
        raw = py::get(s, ss(key));
    if (raw == nullptr || !raw->is_array())
        return {};
    QList<PathEnabled> out;
    QSet<QString> seen;
    for (const auto &item : *raw) {
        Json pRaw;
        bool enabled = true;
        if (item.is_object()) {
            const Json *p = py::get(item, "path");
            pRaw = p ? *p : Json(nullptr);
            const Json *e = py::get(item, "enabled");
            enabled = e == nullptr || py::truthy(*e);
        } else {
            pRaw = item;
        }
        if (!py::truthy(pRaw))
            continue;
        const QString rp = pyResolve(expandUser(qq(py::str(pRaw))));
        const QString k = normcase(rp);
        if (seen.contains(k))
            continue;
        seen.insert(k);
        out.append({rp, enabled});
    }
    return out;
}

void writePathList(const QString &key, const QList<PathEnabled> &paths)
{
    Guard g(&lock());
    Json clean = Json::array();
    QSet<QString> seen;
    for (const auto &[path, enabled] : paths) {
        const QString rp = pyResolve(expandUser(path));
        const QString k = normcase(rp);
        if (seen.contains(k))
            continue;
        seen.insert(k);
        Json e = Json::object();
        e["path"] = ss(rp);
        e["enabled"] = enabled;
        clean.push_back(e);
    }
    Json s = loadSettings();
    s[ss(osPathKey(key))] = clean;
    s[ss(key)] = clean;
    saveSettings(s);
}

// --- target maps ---------------------------------------------------------------

void setTargetValue(Json &settings, const QString &storageKey, const QString &identity, const QString &target,
                    const Json &value)
{
    Json outer = dictOrEmpty(settings, storageKey);
    Json perModel = dictOrEmpty(outer, identity);
    perModel[ss(target)] = value;
    outer[ss(identity)] = perModel;
    settings[ss(storageKey)] = outer;
}

std::pair<bool, Json> getTargetValue(const Json &settings, const QString &storageKey, const QString &identity,
                                     const QString &target)
{
    const Json *outer = py::get(settings, ss(storageKey));
    if (identity.isEmpty() || !isDict(outer))
        return {false, Json(nullptr)};
    const Json *perModel = py::get(*outer, ss(identity));
    if (!isDict(perModel))
        return {false, Json(nullptr)};
    const Json *v = py::get(*perModel, ss(target));
    return {true, v ? *v : Json(nullptr)};
}

const QStringList &validTargets()
{
    static const QStringList t = {QStringLiteral("safe"), QStringLiteral("balanced"), QStringLiteral("throughput"),
                                  QStringLiteral("low_vram")};
    return t;
}

const QStringList &validBackends()
{
    static const QStringList b = {QStringLiteral("vulkan"), QStringLiteral("hip"),  QStringLiteral("cuda"),
                                  QStringLiteral("metal"),  QStringLiteral("sycl"), QStringLiteral("cpu"),
                                  QStringLiteral("other")};
    return b;
}

QString strOrEmpty(const Json *v)
{
    return v == nullptr ? QString() : qq(py::strOrEmpty(*v));
}

// --- profile banks ------------------------------------------------------------------

QString normaliseProfileSlot(const QString &value)
{
    const QString slot = value.trimmed().toLower();
    return profileSlots().contains(slot) ? slot : kProfileAuto;
}

QString normaliseProfileSlotJson(const Json *v)
{
    return normaliseProfileSlot(strOrEmpty(v));
}

QString normaliseDrafterKey(const QString &value)
{
    const QString key = value.trimmed();
    return key.isEmpty() ? kNoDrafterKey : key.left(1024);
}

Json defaultProfileBank()
{
    Json bank = Json::object();
    bank["schema"] = 2;
    bank["selected"] = ss(kProfileAuto);
    bank["selected_by_drafter"] = Json::object();
    Json names = Json::object();
    int i = 1;
    for (const QString &slot : customProfileSlots())
        names[ss(slot)] = ss(QStringLiteral("Custom %1").arg(i++));
    bank["names"] = names;
    Json snapshots = Json::object();
    snapshots[ss(kProfilePerform)] = Json::object();
    bank["snapshots"] = snapshots;
    return bank;
}

Json normaliseProfileBank(const Json &raw)
{
    Json bank = defaultProfileBank();
    if (!raw.is_object())
        return bank;
    bank["selected"] = ss(normaliseProfileSlotJson(py::get(raw, "selected")));
    if (const Json *sbd = py::get(raw, "selected_by_drafter"); isDict(sbd)) {
        Json out = Json::object();
        for (auto it = sbd->begin(); it != sbd->end(); ++it)
            out[ss(normaliseDrafterKey(qq(it.key())))] = ss(normaliseProfileSlotJson(&it.value()));
        bank["selected_by_drafter"] = out;
    }
    if (const Json *names = py::get(raw, "names"); isDict(names)) {
        int i = 1;
        for (const QString &slot : customProfileSlots()) {
            const QString name = strOrEmpty(py::get(*names, ss(slot))).trimmed();
            bank["names"][ss(slot)] = ss(name.isEmpty() ? QStringLiteral("Custom %1").arg(i) : name.left(64));
            ++i;
        }
    }
    if (const Json *snapshots = py::get(raw, "snapshots"); isDict(snapshots)) {
        QStringList slotList{kProfilePerform};
        for (const QString &b : validBackends())
            slotList << QStringLiteral("perform:") + b;
        slotList << customProfileSlots();
        for (const QString &slot : slotList) {
            const Json *perDrafter = py::get(*snapshots, ss(slot));
            if (!isDict(perDrafter))
                continue;
            Json clean = Json::object();
            for (auto it = perDrafter->begin(); it != perDrafter->end(); ++it)
                if (validExpertSnapshot(it.value()))
                    clean[ss(normaliseDrafterKey(qq(it.key())))] = it.value();
            if (!clean.empty() || slot == kProfilePerform)
                bank["snapshots"][ss(slot)] = clean;
        }
    }
    return bank;
}

bool profileBankHasUserData(const Json &bank)
{
    if (const Json *snapshots = py::get(bank, "snapshots"); isDict(snapshots))
        for (auto it = snapshots->begin(); it != snapshots->end(); ++it)
            if (it.value().is_object() && !it.value().empty())
                return true;
    if (const Json *names = py::get(bank, "names"); isDict(names)) {
        int i = 1;
        for (const QString &slot : customProfileSlots()) {
            const Json *n = py::get(*names, ss(slot));
            const QString v = n == nullptr ? QString() : qq(py::strOrEmpty(*n));
            if (v != QStringLiteral("Custom %1").arg(i++))
                return true;
        }
    }
    return false;
}

QList<std::pair<QString, QString>> profileBankLocations(const QString &modelPath)
{
    QList<std::pair<QString, QString>> out;
    const QString exact = favoriteModelKey(modelPath);
    if (!exact.isEmpty())
        out.append({osPathKey(QStringLiteral("setting_profile_banks")), exact});
    const QString portable = portableModelKey(modelPath);
    if (!portable.isEmpty())
        out.append({osPathKey(QStringLiteral("setting_profile_banks_portable")), portable});
    return out;
}

std::optional<Json> readProfileBank(const Json &settings, const QString &modelPath, const QString &performanceTarget)
{
    const QString target = normalisePerformanceTarget(performanceTarget);
    if (target.isEmpty())
        return std::nullopt;
    for (const auto &[storageKey, identity] : profileBankLocations(modelPath)) {
        const Json *outer = py::get(settings, ss(storageKey));
        if (!isDict(outer))
            continue;
        const Json *perModel = py::get(*outer, ss(identity));
        if (!isDict(perModel))
            continue;
        const Json *raw = py::get(*perModel, ss(target));
        if (isDict(raw))
            return normaliseProfileBank(*raw);
    }
    return std::nullopt;
}

void writeProfileBank(Json &settings, const QString &modelPath, const QString &performanceTarget, const Json &bank)
{
    const QString target = normalisePerformanceTarget(performanceTarget);
    if (target.isEmpty())
        return;
    const Json clean = normaliseProfileBank(bank);
    for (const auto &[storageKey, identity] : profileBankLocations(modelPath))
        setTargetValue(settings, storageKey, identity, target, clean);
}

Json legacyProfileBank(const Json &settings, const QString &modelName, const QString &modelPath, const QString &target)
{
    Json bank = defaultProfileBank();
    std::optional<Json> snapshot;
    const QString exact = favoriteModelKey(modelPath);
    if (!exact.isEmpty()) {
        auto [found, raw] = getTargetValue(settings, osPathKey(QStringLiteral("expert_overrides_by_performance")), exact, target);
        if (found && validExpertSnapshot(raw))
            snapshot = raw;
    }
    if (!snapshot) {
        const QString portable = portableModelKey(modelPath);
        if (!portable.isEmpty()) {
            auto [found, raw] = getTargetValue(settings, osPathKey(QStringLiteral("expert_overrides_portable_by_performance")),
                                               portable, target);
            if (found && validExpertSnapshot(raw))
                snapshot = raw;
        }
    }
    if (!snapshot && !modelName.isEmpty()) {
        auto [found, raw] = getTargetValue(settings, QStringLiteral("expert_overrides_by_name_by_performance"), modelName, target);
        if (found && validExpertSnapshot(raw))
            snapshot = raw;
    }
    bool measured = false;
    if (!exact.isEmpty()) {
        auto [found, record] = getTargetValue(settings, osPathKey(QStringLiteral("performance_tuning_results_by_performance")),
                                              exact, target);
        measured = found && record.is_object();
    }
    if (!snapshot)
        return bank;
    const QString source = strOrEmpty(py::get(*snapshot, "source")).toLower();
    if (measured) {
        Json per = Json::object();
        per[ss(kDefaultDrafterKey)] = *snapshot;
        bank["snapshots"][ss(kProfilePerform)] = per;
    }
    if (!measured || !source.startsWith(QLatin1String("measured-"))) {
        Json per = Json::object();
        per[ss(kDefaultDrafterKey)] = *snapshot;
        bank["snapshots"][ss(customProfileSlots().first())] = per;
        bank["selected"] = ss(customProfileSlots().first());
    } else if (measured) {
        bank["selected"] = ss(kProfilePerform);
    }
    return bank;
}

std::optional<Json> profileBankSnapshot(const Json &bank, const QString &slot, const QString &drafterKey)
{
    const Json *snapshots = py::get(bank, "snapshots");
    const Json *perDrafter = isDict(snapshots) ? py::get(*snapshots, ss(slot)) : nullptr;
    if (!isDict(perDrafter))
        return std::nullopt;
    const Json *snap = py::get(*perDrafter, ss(drafterKey));
    if (snap == nullptr || !validExpertSnapshot(*snap))
        snap = py::get(*perDrafter, ss(kDefaultDrafterKey));
    if (snap != nullptr && validExpertSnapshot(*snap))
        return *snap;
    return std::nullopt;
}

Json loadBankForMutation(const Json &settings, const QString &modelName, const QString &modelPath,
                         const QString &performanceTarget)
{
    if (auto bank = readProfileBank(settings, modelPath, performanceTarget))
        return *bank;
    return legacyProfileBank(settings, modelName, modelPath, normalisePerformanceTarget(performanceTarget));
}

void dropBackendSelections(Json &selectedByDrafter, const QString &drafterKey)
{
    const QString plain = normaliseDrafterKey(drafterKey);
    QStringList keys;
    for (auto it = selectedByDrafter.begin(); it != selectedByDrafter.end(); ++it)
        keys << qq(it.key());
    for (const QString &stored : keys) {
        const auto [backend, drafter] = splitBackendDrafterProfileKey(stored);
        if (!backend.isEmpty() && drafter == plain)
            selectedByDrafter.erase(ss(stored));
    }
}

Json &setdefaultObject(Json &obj, const char *key)
{
    if (!obj.contains(key))
        obj[key] = Json::object();
    return obj[key];
}

bool isB64Strict(const QString &v)
{
    static const QRegularExpression re(QStringLiteral("^[A-Za-z0-9+/]*={0,2}$"));
    return v.size() % 4 == 0 && re.match(v).hasMatch();
}

std::optional<QString> getB64(const QString &key)
{
    const Snapshot held = snapshot();
    const Json *v = py::get(*held, ss(key));
    if (v == nullptr || !v->is_string() || v->get_ref<const std::string &>().empty())
        return std::nullopt;
    const QString val = qq(v->get<std::string>());
    return isB64Strict(val) ? std::optional<QString>(val) : std::nullopt;
}

int clampedInt(const char *key, int dflt, int lo, int hi, bool shared = false)
{
    (void)shared; // load_settings and _read_settings_shared read the same cache
    const Snapshot held = snapshot();
    const Json *v = py::get(*held, key);
    long long n = dflt;
    if (!py::isNone(v)) {
        auto i = py::toInt(*v);
        if (!i)
            return dflt;
        n = *i;
    }
    return int(std::max<long long>(lo, std::min<long long>(hi, n)));
}

std::optional<QString> perModelString(const char *bucketKey, const QString &modelName)
{
    if (modelName.isEmpty())
        return std::nullopt;
    const Snapshot held = snapshot();
    const Json *bucket = py::get(*held, bucketKey);
    if (!isDict(bucket))
        return std::nullopt;
    const Json *v = py::get(*bucket, ss(modelName));
    if (v == nullptr || !v->is_string() || v->get_ref<const std::string &>().empty())
        return std::nullopt;
    return qq(v->get<std::string>());
}

void setPerModelString(const char *bucketKey, const QString &modelName, const QString &filename)
{
    if (modelName.isEmpty())
        return;
    Guard g(&lock());
    Json s = loadSettings();
    Json bucket = dictOrEmpty(s, QString::fromLatin1(bucketKey));
    if (filename.isEmpty())
        bucket.erase(ss(modelName));
    else
        bucket[ss(modelName)] = ss(filename);
    s[bucketKey] = bucket;
    saveSettings(s);
}

std::optional<bool> envBool(const char *name)
{
    if (!qEnvironmentVariableIsSet(name))
        return std::nullopt;
    const QString n = qEnvironmentVariable(name).trimmed().toCaseFolded();
    if (n == QLatin1String("1") || n == QLatin1String("true") || n == QLatin1String("yes") || n == QLatin1String("on"))
        return true;
    if (n == QLatin1String("0") || n == QLatin1String("false") || n == QLatin1String("no") || n == QLatin1String("off"))
        return false;
    return std::nullopt;
}

QString tokenUrlsafe32()
{
    QByteArray bytes(32, Qt::Uninitialized);
    QRandomGenerator::system()->generate(bytes.begin(), bytes.end());
    return QString::fromLatin1(bytes.toBase64(QByteArray::Base64UrlEncoding | QByteArray::OmitTrailingEquals));
}

} // namespace

// =============================================================================
// Core storage

QString settingsFileLocation()
{
    return pyPathStr(settingsFile());
}

Json loadSettings()
{
    return *snapshot(); // deep copy, like copy.deepcopy(_read_settings_shared())
}

bool saveSettings(const Json &data)
{
    Guard g(&lock());
    const QString path = settingsFile();
    if (!atomicWriteJson(path, data))
        return false;
    qint64 size = 0;
    long long mtime = 0;
    if (!gguf::statSignature(path, &size, &mtime))
        size = mtime = 0;
    Cache &c = cache();
    c.pathKey = normcase(pyResolve(path));
    c.size = size;
    c.mtime = mtime;
    c.data = std::make_shared<const Json>(data);
    return true;
}

void resetForTests()
{
    Guard g(&lock());
    cache() = Cache{};
    migratedTargets().clear();
}

// =============================================================================
// Path helpers

QString osKeySuffix()
{
#if defined(Q_OS_WIN)
    return QStringLiteral("windows");
#elif defined(Q_OS_MACOS)
    return QStringLiteral("macos");
#else
    return QStringLiteral("linux");
#endif
}

QString pyResolve(const QString &pathIn)
{
    // os.path.realpath(strict=False): resolve the longest existing prefix
    // (symlinks, on-disk case on Windows), keep the remaining tail lexically.
    QString abs = QDir::cleanPath(QFileInfo(pyPathStr(expandUser(pathIn))).absoluteFilePath());
    QString head = abs;
    QStringList tail;
    while (!head.isEmpty() && !QFileInfo::exists(head)) {
        const QFileInfo fi(head);
        const QString parent = fi.path();
        if (parent == head)
            break;
        tail.prepend(fi.fileName());
        head = parent;
    }
    QString resolved = QFileInfo::exists(head) ? QFileInfo(head).canonicalFilePath() : head;
    if (resolved.isEmpty())
        resolved = head;
    for (const QString &t : tail) {
        if (t == QLatin1String("..")) {
            resolved = QFileInfo(resolved).path();
        } else {
            if (!resolved.endsWith(QLatin1Char('/')))
                resolved += QLatin1Char('/');
            resolved += t;
        }
    }
    return pyPathStr(QDir::toNativeSeparators(resolved));
}

QString pathStr(const QString &path)
{
    return pyPathStr(path);
}

QString normcase(const QString &path)
{
#ifdef Q_OS_WIN
    QString p = path;
    p.replace(QLatin1Char('/'), QLatin1Char('\\'));
    return p.toLower();
#else
    return path;
#endif
}

QString favoriteModelKey(const QString &modelPath)
{
    if (modelPath.isEmpty())
        return normcase(pyResolve(QStringLiteral(".")));
    return normcase(pyResolve(modelPath));
}

QString portableModelKey(const QString &modelPath, std::optional<qint64> modelSize)
{
    const QString path = pyPathStr(expandUser(modelPath));
    qint64 size = 0;
    if (modelSize) {
        size = *modelSize;
    } else {
        const QFileInfo fi(path);
        size = fi.exists() ? fi.size() : 0;
    }
    const QString name = QFileInfo(path).fileName().trimmed().toCaseFolded();
    return name.isEmpty() ? QString() : QStringLiteral("%1|%2").arg(name).arg(std::max<qint64>(0, size));
}

// =============================================================================
// Paths

std::optional<QString> getModelsPath()
{
    return getOsPath(QStringLiteral("models_path"));
}

void setModelsPath(const QString &path)
{
    setOsPath(QStringLiteral("models_path"), pyResolve(path));
}

QList<PathEnabled> getModelPaths()
{
    return readPathList(QStringLiteral("model_paths"));
}

void setModelPaths(const QList<PathEnabled> &paths)
{
    Guard g(&lock());
    writePathList(QStringLiteral("model_paths"), paths);
    std::optional<QString> first;
    for (const auto &[p, enabled] : paths)
        if (enabled) {
            first = p;
            break;
        }
    if (!first && !paths.isEmpty())
        first = paths.first().first;
    if (first)
        setModelsPath(*first);
}

std::optional<QString> getForkPath()
{
    return getOsPath(QStringLiteral("fork_path"));
}

void setForkPath(const QString &path)
{
    setOsPath(QStringLiteral("fork_path"), pyResolve(path));
}

std::optional<QString> getForkContainerPath()
{
    return getOsPath(QStringLiteral("fork_container_path"));
}

void setForkContainerPath(const QString &path)
{
    setOsPath(QStringLiteral("fork_container_path"), pyResolve(path));
}

void clearForkContainerPath()
{
    Guard g(&lock());
    Json s = loadSettings();
    bool changed = false;
    for (const QString &k : {osPathKey(QStringLiteral("fork_container_path")), QStringLiteral("fork_container_path")}) {
        if (s.contains(ss(k))) {
            s.erase(ss(k));
            changed = true;
        }
    }
    if (changed)
        saveSettings(s);
}

QList<PathEnabled> getLlamaBuildPaths()
{
    return readPathList(QStringLiteral("llama_build_paths"));
}

void setLlamaBuildPaths(const QList<PathEnabled> &paths)
{
    writePathList(QStringLiteral("llama_build_paths"), paths);
}

// =============================================================================
// Overrides & favourites

namespace {
const QStringList &overrideKeys()
{
    static const QStringList k = {QStringLiteral("vision"), QStringLiteral("mmproj_cpu"), QStringLiteral("draft"),
                                  QStringLiteral("thinking"), QStringLiteral("ngram"),   QStringLiteral("prompt_cache")};
    return k;
}
} // namespace

Json getModelOverrides(const QString &modelName)
{
    Json out = Json::object();
    if (modelName.isEmpty())
        return out;
    const Snapshot held = snapshot();
    const Json *overrides = py::get(*held, "model_overrides");
    if (!isDict(overrides))
        return out;
    const Json *raw = py::get(*overrides, ss(modelName));
    if (!isDict(raw))
        return out;
    for (const QString &k : overrideKeys())
        if (const Json *v = py::get(*raw, ss(k)))
            out[ss(k)] = py::truthy(*v);
    return out;
}

void setModelOverride(const QString &modelName, const QString &key, bool value)
{
    if (modelName.isEmpty() || !overrideKeys().contains(key))
        return;
    Guard g(&lock());
    Json s = loadSettings();
    Json overrides = dictOrEmpty(s, QStringLiteral("model_overrides"));
    Json cur = dictOrEmpty(overrides, modelName);
    cur[ss(key)] = value;
    overrides[ss(modelName)] = cur;
    s["model_overrides"] = overrides;
    saveSettings(s);
}

void clearModelOverrides(const QString &modelName)
{
    if (modelName.isEmpty())
        return;
    Guard g(&lock());
    Json s = loadSettings();
    const Json *ov = py::get(s, "model_overrides");
    if (isDict(ov) && ov->contains(ss(modelName))) {
        Json overrides = *ov;
        overrides.erase(ss(modelName));
        s["model_overrides"] = overrides;
        saveSettings(s);
    }
}

QSet<QString> getFavoriteModels()
{
    QSet<QString> favorites;
    const Snapshot held = snapshot();
    const Json *raw = py::get(*held, ss(osPathKey(QStringLiteral("favorite_models"))));
    if (raw == nullptr || !raw->is_array())
        return favorites;
    for (const auto &v : *raw) {
        if (!v.is_string() || qq(v.get<std::string>()).trimmed().isEmpty())
            continue;
        const QString key = favoriteModelKey(qq(v.get<std::string>()));
        if (!key.isEmpty())
            favorites.insert(key);
    }
    return favorites;
}

void setModelFavorite(const QString &modelPath, bool favorite)
{
    const QString key = favoriteModelKey(modelPath);
    if (key.isEmpty())
        return;
    Guard g(&lock());
    QSet<QString> favorites = getFavoriteModels();
    if (favorite)
        favorites.insert(key);
    else
        favorites.remove(key);
    QStringList sorted = favorites.values();
    std::sort(sorted.begin(), sorted.end(), [](const QString &a, const QString &b) {
        const QString fa = a.toCaseFolded(), fb = b.toCaseFolded();
        return fa != fb ? fa < fb : a < b;
    });
    Json arr = Json::array();
    for (const QString &f : sorted)
        arr.push_back(ss(f));
    Json s = loadSettings();
    s[ss(osPathKey(QStringLiteral("favorite_models")))] = arr;
    saveSettings(s);
}

// =============================================================================
// Target / backend helpers

QString normalisePerformanceTarget(const QString &value)
{
    const QString t = value.toLower().trimmed();
    return validTargets().contains(t) ? t : QString();
}

QString normalisePerformanceBackend(const QString &value)
{
    QString backend = value.trimmed().toLower();
    static const QHash<QString, QString> aliases = {
        {QStringLiteral("rocm"), QStringLiteral("hip")},        {QStringLiteral("amd hip"), QStringLiteral("hip")},
        {QStringLiteral("hipblas"), QStringLiteral("hip")},     {QStringLiteral("vk"), QStringLiteral("vulkan")},
        {QStringLiteral("ggml_vulkan"), QStringLiteral("vulkan")}, {QStringLiteral("nvidia"), QStringLiteral("cuda")},
        {QStringLiteral("oneapi"), QStringLiteral("sycl")},     {QStringLiteral("mps"), QStringLiteral("metal")},
        {QStringLiteral("none"), QStringLiteral("cpu")},
    };
    backend = aliases.value(backend, backend);
    for (const QString &c : validBackends())
        if (backend == c || backend.startsWith(c))
            return c;
    return {};
}

QString performanceBackendLabel(const QString &value)
{
    static const QHash<QString, QString> labels = {
        {QStringLiteral("vulkan"), QStringLiteral("Vulkan")}, {QStringLiteral("hip"), QStringLiteral("HIP")},
        {QStringLiteral("cuda"), QStringLiteral("CUDA")},     {QStringLiteral("metal"), QStringLiteral("Metal")},
        {QStringLiteral("sycl"), QStringLiteral("SYCL")},     {QStringLiteral("cpu"), QStringLiteral("CPU")},
        {QStringLiteral("other"), QStringLiteral("Other")},
    };
    return labels.value(normalisePerformanceBackend(value), QStringLiteral("Unknown"));
}

QString normaliseBenchmarkType(const QString &value)
{
    const QString t = value.toLower().trimmed();
    if (t == QLatin1String("normal"))
        return QStringLiteral("custom");
    if (t == QLatin1String("standard"))
        return QStringLiteral("quick");
    return (t == QLatin1String("fast") || t == QLatin1String("quick") || t == QLatin1String("custom")) ? t : QString();
}

QStringList benchmarkStorageKeys(const QString &benchmarkType)
{
    const QString c = normaliseBenchmarkType(benchmarkType);
    if (c == QLatin1String("custom"))
        return {QStringLiteral("custom"), QStringLiteral("normal")};
    if (c == QLatin1String("quick"))
        return {QStringLiteral("quick"), QStringLiteral("standard")};
    return c.isEmpty() ? QStringList{} : QStringList{c};
}

bool validExpertSnapshot(const Json &snapshot)
{
    if (!snapshot.is_object() || !snapshot.contains("mode"))
        return false;
    const Json *values = py::get(snapshot, "values");
    return isDict(values);
}

// =============================================================================
// Expert overrides

std::optional<Json> getExpertOverride(const QString &modelName, const std::optional<QString> &modelPath,
                                      const QString &performanceTarget)
{
    const Snapshot held = snapshot();
    const Json &settings = *held;
    const QString target = normalisePerformanceTarget(performanceTarget);
    const QString key = modelPath ? favoriteModelKey(*modelPath) : QString();
    auto valid = [](const Json &snap) { return validExpertSnapshot(snap) ? std::optional<Json>(snap) : std::nullopt; };
    if (!target.isEmpty()) {
        if (!key.isEmpty()) {
            auto [found, snap] = getTargetValue(settings, osPathKey(QStringLiteral("expert_overrides_by_performance")), key, target);
            if (found)
                return valid(snap);
        }
        const QString portable = modelPath ? portableModelKey(*modelPath) : QString();
        if (!portable.isEmpty()) {
            auto [found, snap] = getTargetValue(
                settings, osPathKey(QStringLiteral("expert_overrides_portable_by_performance")), portable, target);
            if (found)
                return valid(snap);
        }
        if (!modelName.isEmpty()) {
            auto [found, snap] =
                getTargetValue(settings, QStringLiteral("expert_overrides_by_name_by_performance"), modelName, target);
            if (found)
                return valid(snap);
        }
    }
    if (!key.isEmpty()) {
        const Json *byPath = py::get(settings, ss(osPathKey(QStringLiteral("expert_overrides_by_path"))));
        if (isDict(byPath)) {
            const Json *snap = py::get(*byPath, ss(key));
            if (snap != nullptr && validExpertSnapshot(*snap))
                return *snap;
        }
    }
    if (modelName.isEmpty())
        return std::nullopt;
    const Json *raw = py::get(settings, "expert_overrides");
    if (!isDict(raw))
        return std::nullopt;
    const Json *snap = py::get(*raw, ss(modelName));
    return (snap != nullptr && validExpertSnapshot(*snap)) ? std::optional<Json>(*snap) : std::nullopt;
}

void setExpertOverride(const QString &modelName, const Json &snapshot, const std::optional<QString> &modelPath,
                       const QString &performanceTarget)
{
    if (modelName.isEmpty() || !validExpertSnapshot(snapshot))
        return;
    Guard g(&lock());
    Json settings = loadSettings();
    const QString key = modelPath ? favoriteModelKey(*modelPath) : QString();
    const QString target = normalisePerformanceTarget(performanceTarget);
    if (!target.isEmpty()) {
        if (!key.isEmpty()) {
            setTargetValue(settings, osPathKey(QStringLiteral("expert_overrides_by_performance")), key, target, snapshot);
            const QString portable = modelPath ? portableModelKey(*modelPath) : QString();
            if (!portable.isEmpty())
                setTargetValue(settings, osPathKey(QStringLiteral("expert_overrides_portable_by_performance")), portable,
                               target, snapshot);
        } else {
            setTargetValue(settings, QStringLiteral("expert_overrides_by_name_by_performance"), modelName, target, snapshot);
        }
    } else if (!key.isEmpty()) {
        const QString storage = osPathKey(QStringLiteral("expert_overrides_by_path"));
        Json overrides = dictOrEmpty(settings, storage);
        overrides[ss(key)] = snapshot;
        settings[ss(storage)] = overrides;
    } else {
        Json overrides = dictOrEmpty(settings, QStringLiteral("expert_overrides"));
        overrides[ss(modelName)] = snapshot;
        settings["expert_overrides"] = overrides;
    }
    saveSettings(settings);
}

void clearExpertOverride(const QString &modelName, const std::optional<QString> &modelPath,
                         const QString &performanceTarget)
{
    if (modelName.isEmpty())
        return;
    Guard g(&lock());
    Json settings = loadSettings();
    const QString target = normalisePerformanceTarget(performanceTarget);
    const QString key = modelPath ? favoriteModelKey(*modelPath) : QString();
    if (!target.isEmpty()) {
        if (!key.isEmpty()) {
            setTargetValue(settings, osPathKey(QStringLiteral("expert_overrides_by_performance")), key, target, Json(nullptr));
            const QString portable = modelPath ? portableModelKey(*modelPath) : QString();
            if (!portable.isEmpty())
                setTargetValue(settings, osPathKey(QStringLiteral("expert_overrides_portable_by_performance")), portable,
                               target, Json(nullptr));
        } else {
            setTargetValue(settings, QStringLiteral("expert_overrides_by_name_by_performance"), modelName, target,
                           Json(nullptr));
        }
        saveSettings(settings);
        return;
    }
    bool changed = false;
    if (!key.isEmpty()) {
        const QString storage = osPathKey(QStringLiteral("expert_overrides_by_path"));
        const Json *byPath = py::get(settings, ss(storage));
        if (isDict(byPath) && byPath->contains(ss(key))) {
            Json copy = *byPath;
            copy.erase(ss(key));
            settings[ss(storage)] = copy;
            changed = true;
        }
    }
    const Json *ov = py::get(settings, "expert_overrides");
    if (isDict(ov) && ov->contains(ss(modelName))) {
        Json copy = *ov;
        copy.erase(ss(modelName));
        settings["expert_overrides"] = copy;
        changed = true;
    }
    if (changed)
        saveSettings(settings);
}

// =============================================================================
// Profile slots

QStringList customProfileSlots()
{
    return {QStringLiteral("custom1"), QStringLiteral("custom2"), QStringLiteral("custom3"), QStringLiteral("custom4")};
}

QStringList profileSlots()
{
    QStringList s{kProfileAuto, kProfilePerform};
    for (const QString &b : validBackends())
        s << QStringLiteral("perform:") + b;
    s << customProfileSlots();
    return s;
}

QString performanceProfileSlot(const QString &backend)
{
    const QString n = normalisePerformanceBackend(backend);
    return n.isEmpty() ? kProfilePerform : QStringLiteral("perform:") + n;
}

QString performanceProfileBackend(const QString &slot)
{
    const QString v = slot.trimmed().toLower();
    if (!v.startsWith(QLatin1String("perform:")))
        return {};
    return normalisePerformanceBackend(v.mid(8));
}

bool isPerformProfileSlot(const QString &slot)
{
    const QString v = slot.trimmed().toLower();
    return v == kProfilePerform || !performanceProfileBackend(v).isEmpty();
}

QString settingProfileLabel(const QString &slot)
{
    const QString v = slot.trimmed().toLower();
    const QString backend = performanceProfileBackend(v);
    if (!backend.isEmpty())
        return QStringLiteral("Perform ") + performanceBackendLabel(backend);
    return v == kProfilePerform ? QStringLiteral("Perform (legacy)") : v;
}

QString backendDrafterProfileKey(const QString &drafterKey, const QString &backend, const QString &runtimeKey)
{
    const QString key = normaliseDrafterKey(drafterKey);
    const QString n = normalisePerformanceBackend(backend);
    if (n.isEmpty())
        return key;
    const QString runtime = runtimeKey.trimmed();
    QString marker;
    if (!runtime.isEmpty())
        marker = QStringLiteral(";runtime:")
                 + QString::fromLatin1(QCryptographicHash::hash(runtime.toUtf8(), QCryptographicHash::Sha256).toHex()).left(20);
    return (QStringLiteral("<backend:") + n + marker + QStringLiteral(">|") + key).left(1024);
}

std::pair<QString, QString> splitBackendDrafterProfileKey(const QString &value)
{
    const QString key = normaliseDrafterKey(value);
    if (!key.startsWith(QLatin1String("<backend:")))
        return {QString(), key};
    const QString payload = key.mid(9);
    const qsizetype sep = payload.indexOf(QStringLiteral(">|"));
    if (sep < 0)
        return {QString(), key};
    const QString backendText = payload.left(sep);
    const QString drafter = payload.mid(sep + 2);
    const QString backendName = backendText.section(QStringLiteral(";runtime:"), 0, 0);
    const QString backend = normalisePerformanceBackend(backendName);
    if (backend.isEmpty())
        return {QString(), key};
    return {backend, normaliseDrafterKey(drafter)};
}

QString benchmarkStorageRuntimeKey(const QString &value)
{
    const QString key = normaliseDrafterKey(value);
    if (!key.startsWith(QLatin1String("<backend:")))
        return {};
    const QString payload = key.mid(9);
    const qsizetype sep = payload.indexOf(QStringLiteral(">|"));
    if (sep < 0)
        return {};
    const QString backendText = payload.left(sep);
    const qsizetype m = backendText.indexOf(QStringLiteral(";runtime:"));
    return m < 0 ? QString() : backendText.mid(m + 9);
}

// =============================================================================
// Profile banks

Json getSettingProfileBank(const QString &modelName, const QString &modelPath, const QString &performanceTarget)
{
    Guard g(&lock());
    const Snapshot held = snapshot();
    const Json settings = *held;
    const QString target = normalisePerformanceTarget(performanceTarget);
    if (target.isEmpty())
        return defaultProfileBank();
    if (auto bank = readProfileBank(settings, modelPath, target))
        return *bank;
    Json bank = legacyProfileBank(settings, modelName, modelPath, target);
    if (profileBankHasUserData(bank)) {
        Json mutableSettings = loadSettings();
        writeProfileBank(mutableSettings, modelPath, target, bank);
        saveSettings(mutableSettings);
    }
    return bank;
}

QString getSelectedSettingProfile(const QString &modelName, const QString &modelPath, const QString &performanceTarget,
                                  const QString &drafterKey, const QString &backend)
{
    const Json bank = getSettingProfileBank(modelName, modelPath, performanceTarget);
    const QString key = normaliseDrafterKey(drafterKey);
    const QString nb = normalisePerformanceBackend(backend);
    const QString selectionKey = backendDrafterProfileKey(key, nb);
    QString selected;
    const Json *sbd = py::get(bank, "selected_by_drafter");
    if (isDict(sbd)) {
        if (const Json *v = py::get(*sbd, ss(selectionKey)))
            return normaliseProfileSlotJson(v);
        if (const Json *v = py::get(*sbd, ss(key)))
            selected = normaliseProfileSlotJson(v);
        else
            selected = normaliseProfileSlotJson(py::get(bank, "selected"));
    } else {
        selected = normaliseProfileSlotJson(py::get(bank, "selected"));
    }
    if (!nb.isEmpty() && isPerformProfileSlot(selected)) {
        const QString backendSlot = performanceProfileSlot(nb);
        if (profileBankSnapshot(bank, backendSlot, key))
            return backendSlot;
        if (selected != kProfilePerform)
            return kProfileAuto;
    }
    if (customProfileSlots().contains(selected) && !profileBankSnapshot(bank, selected, key))
        return kProfileAuto;
    return selected;
}

std::optional<Json> getSettingProfileSnapshot(const QString &modelName, const QString &modelPath,
                                              const QString &performanceTarget, const QString &slot,
                                              const QString &drafterKey)
{
    const QString selected = normaliseProfileSlot(slot);
    if (selected == kProfileAuto)
        return std::nullopt;
    const Json bank = getSettingProfileBank(modelName, modelPath, performanceTarget);
    return profileBankSnapshot(bank, selected, normaliseDrafterKey(drafterKey));
}

bool hasSettingProfileSnapshot(const QString &modelName, const QString &modelPath, const QString &performanceTarget,
                               const QString &slot, const QString &drafterKey)
{
    return getSettingProfileSnapshot(modelName, modelPath, performanceTarget, slot, drafterKey).has_value();
}

bool setSelectedSettingProfile(const QString &modelName, const QString &modelPath, const QString &performanceTarget,
                               const QString &slot, const QString &drafterKey, const QString &backend)
{
    Guard g(&lock());
    const QString selected = normaliseProfileSlot(slot);
    if (isPerformProfileSlot(selected)
        && !hasSettingProfileSnapshot(modelName, modelPath, performanceTarget, selected, drafterKey))
        return false;
    Json settings = loadSettings();
    Json bank = loadBankForMutation(settings, modelName, modelPath, performanceTarget);
    QString selectedBackend = performanceProfileBackend(selected);
    if (selectedBackend.isEmpty())
        selectedBackend = normalisePerformanceBackend(backend);
    const QString key = backendDrafterProfileKey(drafterKey, selectedBackend);
    bank["selected"] = ss(selected);
    Json &sbd = setdefaultObject(bank, "selected_by_drafter");
    sbd[ss(key)] = ss(selected);
    if (selectedBackend.isEmpty())
        dropBackendSelections(sbd, drafterKey);
    writeProfileBank(settings, modelPath, performanceTarget, bank);
    return saveSettings(settings);
}

bool setSettingProfileSnapshot(const QString &modelName, const QString &modelPath, const QString &performanceTarget,
                               const QString &slot, const Json &snapshot, const QString &drafterKey, bool select,
                               const QString &selectionBackend)
{
    Guard g(&lock());
    const QString selected = normaliseProfileSlot(slot);
    if (!(isPerformProfileSlot(selected) || customProfileSlots().contains(selected)) || !validExpertSnapshot(snapshot))
        return false;
    Json settings = loadSettings();
    Json bank = loadBankForMutation(settings, modelName, modelPath, performanceTarget);
    Json &snapshots = setdefaultObject(bank, "snapshots");
    Json perDrafter = dictOrEmpty(snapshots, selected);
    perDrafter[ss(normaliseDrafterKey(drafterKey))] = snapshot;
    snapshots[ss(selected)] = perDrafter;
    if (select) {
        QString backend = performanceProfileBackend(selected);
        if (backend.isEmpty())
            backend = normalisePerformanceBackend(selectionBackend);
        const QString key = backendDrafterProfileKey(drafterKey, backend);
        bank["selected"] = ss(selected);
        Json &sbd = setdefaultObject(bank, "selected_by_drafter");
        sbd[ss(key)] = ss(selected);
        if (backend.isEmpty())
            dropBackendSelections(sbd, drafterKey);
    }
    writeProfileBank(settings, modelPath, performanceTarget, bank);
    return saveSettings(settings);
}

bool clearCustomSettingProfile(const QString &modelName, const QString &modelPath, const QString &performanceTarget,
                               const QString &slot, const QString &drafterKey, const QString &backend)
{
    Guard g(&lock());
    const QString selected = normaliseProfileSlot(slot);
    if (!customProfileSlots().contains(selected))
        return false;
    Json settings = loadSettings();
    Json bank = loadBankForMutation(settings, modelName, modelPath, performanceTarget);
    if (bank.contains("snapshots") && bank["snapshots"].is_object() && bank["snapshots"].contains(ss(selected))
        && bank["snapshots"][ss(selected)].is_object()) {
        Json &perDrafter = bank["snapshots"][ss(selected)];
        perDrafter.erase(ss(normaliseDrafterKey(drafterKey)));
        perDrafter.erase(ss(kDefaultDrafterKey));
        if (perDrafter.empty())
            bank["snapshots"].erase(ss(selected));
    }
    bank["selected"] = ss(kProfileAuto);
    Json &sbd = setdefaultObject(bank, "selected_by_drafter");
    sbd[ss(backendDrafterProfileKey(drafterKey, backend))] = ss(kProfileAuto);
    if (normalisePerformanceBackend(backend).isEmpty())
        dropBackendSelections(sbd, drafterKey);
    writeProfileBank(settings, modelPath, performanceTarget, bank);
    return saveSettings(settings);
}

bool renameCustomSettingProfile(const QString &modelName, const QString &modelPath, const QString &performanceTarget,
                                const QString &slot, const QString &name)
{
    Guard g(&lock());
    const QString selected = normaliseProfileSlot(slot);
    const QString clean = name.simplified();
    if (!customProfileSlots().contains(selected) || clean.isEmpty())
        return false;
    Json settings = loadSettings();
    Json bank = loadBankForMutation(settings, modelName, modelPath, performanceTarget);
    Json &names = setdefaultObject(bank, "names");
    names[ss(selected)] = ss(clean.left(64));
    writeProfileBank(settings, modelPath, performanceTarget, bank);
    return saveSettings(settings);
}

// =============================================================================
// Remembered targets & global choices

std::optional<QString> getModelPerformanceTarget(const QString &modelPath, const QString &benchmarkBackend)
{
    const Snapshot held = snapshot();
    const Json &settings = *held;
    const QString key = favoriteModelKey(modelPath);
    const QString portable = portableModelKey(modelPath);
    const QString backend = normalisePerformanceBackend(benchmarkBackend);
    auto targetFrom = [&](const char *storage, const QString &identity, const QString &sub) -> QString {
        const Json *outer = py::get(settings, ss(osPathKey(QString::fromLatin1(storage))));
        if (identity.isEmpty() || !isDict(outer))
            return {};
        const Json *v = py::get(*outer, ss(identity));
        if (!sub.isEmpty()) {
            if (!isDict(v))
                return {};
            v = py::get(*v, ss(sub));
        }
        return normalisePerformanceTarget(strOrEmpty(v));
    };
    if (!backend.isEmpty()) {
        if (QString t = targetFrom("model_performance_targets_by_backend", key, backend); !t.isEmpty())
            return t;
        if (QString t = targetFrom("model_performance_targets_portable_by_backend", portable, backend); !t.isEmpty())
            return t;
    }
    if (QString t = targetFrom("model_performance_targets", key, {}); !t.isEmpty())
        return t;
    if (QString t = targetFrom("model_performance_targets_portable", portable, {}); !t.isEmpty())
        return t;
    return std::nullopt;
}

void setModelPerformanceTarget(const QString &modelPath, const QString &performanceTarget, const QString &benchmarkBackend)
{
    const QString target = normalisePerformanceTarget(performanceTarget);
    const QString key = favoriteModelKey(modelPath);
    if (target.isEmpty() || key.isEmpty())
        return;
    Guard g(&lock());
    Json settings = loadSettings();
    const QString storage = osPathKey(QStringLiteral("model_performance_targets"));
    Json byPath = dictOrEmpty(settings, storage);
    byPath[ss(key)] = ss(target);
    settings[ss(storage)] = byPath;
    const QString portable = portableModelKey(modelPath);
    if (!portable.isEmpty()) {
        const QString pk = osPathKey(QStringLiteral("model_performance_targets_portable"));
        Json byPortable = dictOrEmpty(settings, pk);
        byPortable[ss(portable)] = ss(target);
        settings[ss(pk)] = byPortable;
    }
    const QString backend = normalisePerformanceBackend(benchmarkBackend);
    const QString bk = osPathKey(QStringLiteral("model_performance_targets_by_backend"));
    const QString pbk = osPathKey(QStringLiteral("model_performance_targets_portable_by_backend"));
    if (backend.isEmpty()) {
        if (const Json *b = py::get(settings, ss(bk)); isDict(b)) {
            Json copy = *b;
            copy.erase(ss(key));
            settings[ss(bk)] = copy;
        }
        if (!portable.isEmpty()) {
            if (const Json *b = py::get(settings, ss(pbk)); isDict(b)) {
                Json copy = *b;
                copy.erase(ss(portable));
                settings[ss(pbk)] = copy;
            }
        }
    } else {
        Json byBackend = dictOrEmpty(settings, bk);
        Json perModel = dictOrEmpty(byBackend, key);
        perModel[ss(backend)] = ss(target);
        byBackend[ss(key)] = perModel;
        settings[ss(bk)] = byBackend;
        if (!portable.isEmpty()) {
            Json pb = dictOrEmpty(settings, pbk);
            Json per = dictOrEmpty(pb, portable);
            per[ss(backend)] = ss(target);
            pb[ss(portable)] = per;
            settings[ss(pbk)] = pb;
        }
    }
    saveSettings(settings);
}

std::optional<QString> getPerformanceTarget()
{
    const Snapshot held = snapshot();
    const Json *v = py::get(*held, "performance_target");
    if (v == nullptr || !py::truthy(*v))
        return std::nullopt;
    const QString t = qq(py::str(*v)).toLower().trimmed();
    return validTargets().contains(t) ? std::optional<QString>(t) : std::nullopt;
}

void setPerformanceTarget(const QString &name)
{
    const QString n = name.toLower().trimmed();
    if (n.isEmpty() || validTargets().contains(n))
        update(QStringLiteral("performance_target"), ss(n));
}

std::optional<QString> getMode()
{
    const Snapshot held = snapshot();
    const Json *v = py::get(*held, "mode");
    if (v == nullptr || !py::truthy(*v))
        return std::nullopt;
    const QString m = qq(py::str(*v)).toLower().trimmed();
    return (m == QLatin1String("chat") || m == QLatin1String("coding")) ? std::optional<QString>(m) : std::nullopt;
}

void setMode(const QString &name)
{
    const QString n = name.toLower().trimmed();
    if (n.isEmpty() || n == QLatin1String("chat") || n == QLatin1String("coding"))
        update(QStringLiteral("mode"), ss(n));
}

QString getModelViewMode()
{
    const Snapshot held = snapshot();
    const Json *v = py::get(*held, "model_view_mode");
    const QString value = v == nullptr ? QStringLiteral("list") : qq(py::str(*v)).toLower().trimmed();
    return (value == QLatin1String("list") || value == QLatin1String("tree")) ? value : QStringLiteral("list");
}

void setModelViewMode(const QString &mode)
{
    const QString v = mode.toLower().trimmed();
    if (v == QLatin1String("list") || v == QLatin1String("tree"))
        update(QStringLiteral("model_view_mode"), ss(v));
}

namespace {
bool validTreePath(const Json &v)
{
    if (!v.is_string())
        return false;
    const QString s = qq(v.get<std::string>());
    return s == QLatin1String("favorites") || (s.startsWith(QLatin1String("folder:")) && s.size() > 7);
}
} // namespace

QSet<QString> getModelTreeCollapsedPaths()
{
    const Snapshot held = snapshot();
    const Json &s = *held;
    const Json *raw = py::get(s, ss(osPathKey(QStringLiteral("model_tree_collapsed_paths"))));
    if (raw == nullptr || !raw->is_array())
        raw = py::get(s, "model_tree_collapsed_paths");
    QSet<QString> out;
    if (raw == nullptr || !raw->is_array())
        return out;
    for (const auto &v : *raw)
        if (validTreePath(v))
            out.insert(qq(v.get<std::string>()));
    return out;
}

void setModelTreeCollapsedPaths(const QSet<QString> &paths)
{
    QStringList clean;
    for (const QString &p : paths)
        if (validTreePath(Json(ss(p))))
            clean << p;
    std::sort(clean.begin(), clean.end(), [](const QString &a, const QString &b) {
        const QString fa = a.toCaseFolded(), fb = b.toCaseFolded();
        return fa != fb ? fa < fb : a < b;
    });
    Guard g(&lock());
    Json arr = Json::array();
    for (const QString &c : clean)
        arr.push_back(ss(c));
    Json s = loadSettings();
    s[ss(osPathKey(QStringLiteral("model_tree_collapsed_paths")))] = arr;
    saveSettings(s);
}

// =============================================================================
// Window / layout

std::optional<QString> getWindowGeometry()
{
    return getB64(QStringLiteral("window_geometry"));
}

void setWindowGeometry(const QString &b64)
{
    update(QStringLiteral("window_geometry"), ss(b64));
}

std::optional<QString> getWindowState()
{
    return getB64(QStringLiteral("window_state"));
}

void setWindowState(const QString &b64)
{
    update(QStringLiteral("window_state"), ss(b64));
}

std::optional<QString> getSplitterState(const QString &name)
{
    if (name.isEmpty())
        return std::nullopt;
    const Snapshot held = snapshot();
    const Json *bucket = py::get(*held, "splitter_states");
    if (!isDict(bucket))
        return std::nullopt;
    const Json *v = py::get(*bucket, ss(name));
    if (v == nullptr || !v->is_string() || v->get_ref<const std::string &>().empty())
        return std::nullopt;
    const QString val = qq(v->get<std::string>());
    return isB64Strict(val) ? std::optional<QString>(val) : std::nullopt;
}

void setSplitterState(const QString &name, const QString &b64)
{
    if (name.isEmpty())
        return;
    Guard g(&lock());
    Json s = loadSettings();
    Json bucket = dictOrEmpty(s, QStringLiteral("splitter_states"));
    bucket[ss(name)] = ss(b64);
    s["splitter_states"] = bucket;
    saveSettings(s);
}

// =============================================================================
// Per-model selections

std::optional<QString> getMmprojSelection(const QString &modelName)
{
    return perModelString("mmproj_selection", modelName);
}

void setMmprojSelection(const QString &modelName, const QString &filename)
{
    setPerModelString("mmproj_selection", modelName, filename);
}

std::optional<QString> getDraftSelection(const QString &modelName)
{
    return perModelString("draft_selection", modelName);
}

void setDraftSelection(const QString &modelName, const QString &filename)
{
    setPerModelString("draft_selection", modelName, filename);
}

std::optional<QString> getPleSelection(const QString &modelName)
{
    return perModelString("ple_selection", modelName);
}

void setPleSelection(const QString &modelName, const QString &filename)
{
    setPerModelString("ple_selection", modelName, filename);
}

namespace {
// _normalise_lora_entries: valid, unique adapters with a bounded scale.
Json normaliseLoraEntries(const Json &raw)
{
    Json out = Json::array();
    if (!raw.is_array())
        return out;
    QSet<QString> seen;
    for (const auto &item : raw) {
        QString path;
        double scale = 1.0;
        bool enabled = true;
        if (item.is_string()) {
            path = qq(item.get<std::string>()).trimmed();
        } else if (item.is_object()) {
            if (const Json *p = py::get(item, "path"))
                path = qq(py::strOrEmpty(*p)).trimmed();
            if (const Json *s = py::get(item, "scale"))
                scale = py::toFloat(*s).value_or(1.0);
            if (std::isnan(scale))
                scale = 1.0;
            scale = std::clamp(scale, -10.0, 10.0);
            if (const Json *e = py::get(item, "enabled"))
                enabled = py::truthy(*e);
        }
        if (path.isEmpty())
            continue;
#ifdef Q_OS_WIN
        const QString key = path.toLower();
#else
        const QString key = path;
#endif
        if (seen.contains(key))
            continue;
        seen.insert(key);
        out.push_back(Json{{"path", ss(path)}, {"scale", std::round(scale * 10000.0) / 10000.0}, {"enabled", enabled}});
    }
    return out;
}
} // namespace

Json getLoraSelection(const QString &modelName)
{
    Json out{{"adapters", Json::array()}, {"init_without_apply", false}};
    if (modelName.isEmpty())
        return out;
    const Snapshot held = snapshot();
    const Json *bucket = py::get(*held, "lora_selection");
    const Json *entry = isDict(bucket) ? py::get(*bucket, ss(modelName)) : nullptr;
    if (entry == nullptr || !entry->is_object())
        return out;
    if (const Json *a = py::get(*entry, "adapters"))
        out["adapters"] = normaliseLoraEntries(*a);
    if (const Json *i = py::get(*entry, "init_without_apply"))
        out["init_without_apply"] = py::truthy(*i);
    return out;
}

void setLoraSelection(const QString &modelName, const Json &adapters, bool initWithoutApply)
{
    if (modelName.isEmpty())
        return;
    const Json cleaned = normaliseLoraEntries(adapters);
    Guard g(&lock());
    Json s = loadSettings();
    Json bucket = dictOrEmpty(s, QStringLiteral("lora_selection"));
    if (cleaned.empty() && !initWithoutApply)
        bucket.erase(ss(modelName));
    else
        bucket[ss(modelName)] = Json{{"adapters", cleaned}, {"init_without_apply", initWithoutApply}};
    s["lora_selection"] = bucket;
    saveSettings(s);
}

std::optional<EngramSelection> getEngramSelection(const QString &modelName)
{
    if (modelName.isEmpty())
        return std::nullopt;
    const Snapshot held = snapshot();
    const Json *bucket = py::get(*held, "engram_selection");
    const Json *v = isDict(bucket) ? py::get(*bucket, ss(modelName)) : nullptr;
    EngramSelection sel;
    if (v == nullptr || !v->is_object()) {
        const auto name = getPleSelection(modelName);
        if (!name)
            return std::nullopt;
        sel.none = *name == kPleBuiltinSentinel || *name == kPleNoneSentinel;
        if (!sel.none)
            sel.relativePath = *name;
        return sel;
    }
    if (const Json *n = py::get(*v, "none"); n && n->is_boolean() && n->get<bool>()) {
        sel.none = true;
        return sel;
    }
    auto str = [&](const char *k) {
        const Json *x = py::get(*v, k);
        return x && x->is_string() ? qq(x->get<std::string>()) : QString();
    };
    sel.relativePath = str("file");
    sel.absolutePath = str("path");
    if (const Json *s = py::get(*v, "size"); s && s->is_number_integer())
        sel.sizeBytes = s->get<qint64>();
    if (sel.relativePath.isEmpty() && sel.absolutePath.isEmpty())
        return std::nullopt;
    return sel;
}

void setEngramSelection(const QString &modelName, const std::optional<EngramSelection> &selection)
{
    if (modelName.isEmpty())
        return;
    Guard g(&lock());
    Json s = loadSettings();
    Json bucket = dictOrEmpty(s, QStringLiteral("engram_selection"));
    if (!selection) {
        bucket.erase(ss(modelName));
    } else if (selection->none) {
        bucket[ss(modelName)] = Json{{"none", true}};
    } else {
        Json v = Json::object();
        v["file"] = ss(selection->relativePath);
        v["path"] = ss(selection->absolutePath);
        v["size"] = selection->sizeBytes;
        bucket[ss(modelName)] = v;
    }
    s["engram_selection"] = bucket;
    Json names = dictOrEmpty(s, QStringLiteral("ple_selection"));
    if (!selection) {
        names.erase(ss(modelName));
    } else {
        const QString &file = selection->relativePath.isEmpty() ? selection->absolutePath : selection->relativePath;
        names[ss(modelName)] = ss(selection->none ? kPleBuiltinSentinel : QFileInfo(file).fileName());
    }
    s["ple_selection"] = names;
    saveSettings(s);
}

namespace {
const QStringList &validReasoning()
{
    static const QStringList v = {QStringLiteral("auto"), QStringLiteral("off"),  QStringLiteral("minimal"),
                                  QStringLiteral("low"),  QStringLiteral("medium"), QStringLiteral("high"),
                                  QStringLiteral("xhigh"), QStringLiteral("extra_high"), QStringLiteral("max")};
    return v;
}
} // namespace

std::optional<QString> getReasoningEffort(const QString &modelName)
{
    if (modelName.isEmpty())
        return std::nullopt;
    const Snapshot held = snapshot();
    const Json *bucket = py::get(*held, "reasoning_effort");
    if (!isDict(bucket))
        return std::nullopt;
    const Json *v = py::get(*bucket, ss(modelName));
    if (v == nullptr || !v->is_string())
        return std::nullopt;
    const QString val = qq(v->get<std::string>()).toLower().trimmed();
    return validReasoning().contains(val) ? std::optional<QString>(val) : std::nullopt;
}

void setReasoningEffort(const QString &modelName, const QString &value)
{
    if (modelName.isEmpty())
        return;
    Guard g(&lock());
    Json s = loadSettings();
    Json bucket = dictOrEmpty(s, QStringLiteral("reasoning_effort"));
    if (value.isEmpty()) {
        bucket.erase(ss(modelName));
    } else {
        const QString v = value.toLower().trimmed();
        if (!validReasoning().contains(v))
            return;
        bucket[ss(modelName)] = ss(v);
    }
    s["reasoning_effort"] = bucket;
    saveSettings(s);
}

// =============================================================================
// Numeric / flag preferences

int getBasePort()
{
    return clampedInt("base_port", 1234, 1, 65535);
}

void setBasePort(long long port)
{
    update(QStringLiteral("base_port"), std::max<long long>(1, std::min<long long>(65535, port)));
}

int getPortOffset()
{
    return clampedInt("port_offset", 0, 0, 10);
}

void setPortOffset(long long offset)
{
    update(QStringLiteral("port_offset"), std::max<long long>(0, std::min<long long>(10, offset)));
}

int getPromptCacheRamMib()
{
    return clampedInt("prompt_cache_ram_mib", 2048, -1, 65536, true);
}

void setPromptCacheRamMib(long long value)
{
    update(QStringLiteral("prompt_cache_ram_mib"), std::max<long long>(-1, std::min<long long>(65536, value)));
}

bool getTurboKvWarningSuppressed()
{
    const Snapshot held = snapshot();
    const Json *v = py::get(*held, "turbo_kv_warning_suppressed");
    return v != nullptr && v->is_boolean() && v->get<bool>();
}

void setTurboKvWarningSuppressed(bool suppressed)
{
    update(QStringLiteral("turbo_kv_warning_suppressed"), suppressed);
}

int getFontSize()
{
    return clampedInt("font_size", 10, 7, 22);
}

void setFontSize(long long size)
{
    update(QStringLiteral("font_size"), std::max<long long>(7, std::min<long long>(22, size)));
}

QString getThemeId()
{
    const Snapshot held = snapshot();
    const Json *v = py::get(*held, "theme_id");
    return (v != nullptr && v->is_string() && !v->get_ref<const std::string &>().empty()) ? qq(v->get<std::string>())
                                                                                         : QStringLiteral("builtin:system");
}

void setThemeId(const QString &themeId)
{
    if (!themeId.isEmpty())
        update(QStringLiteral("theme_id"), ss(themeId));
}

QString getLanguageId()
{
    const Snapshot held = snapshot();
    const Json *v = py::get(*held, "language_id");
    return (v != nullptr && v->is_string() && !v->get_ref<const std::string &>().empty()) ? qq(v->get<std::string>())
                                                                                         : QStringLiteral("builtin:en-GB");
}

void setLanguageId(const QString &languageId)
{
    if (!languageId.isEmpty())
        update(QStringLiteral("language_id"), ss(languageId));
}

bool getMinimizeOnClose()
{
    const Snapshot held = snapshot();
    const Json *v = py::get(*held, "minimize_on_close");
    return v != nullptr && v->is_boolean() && v->get<bool>();
}

void setMinimizeOnClose(bool enabled)
{
    update(QStringLiteral("minimize_on_close"), enabled);
}

bool startMinimizedAtLoginIsExplicit()
{
    const Snapshot held = snapshot();
    const Json *v = py::get(*held, "start_minimized_at_login");
    return v != nullptr && v->is_boolean();
}

bool getStartMinimizedAtLogin()
{
    const Snapshot held = snapshot();
    const Json *v = py::get(*held, "start_minimized_at_login");
    if (v != nullptr && v->is_boolean())
        return v->get<bool>();
    return getMinimizeOnClose();
}

void setStartMinimizedAtLogin(bool enabled)
{
    update(QStringLiteral("start_minimized_at_login"), enabled);
}

bool getDebugMode()
{
    const Snapshot held = snapshot();
    const Json *v = py::get(*held, "debug_mode");
    return v != nullptr && v->is_boolean() && v->get<bool>();
}

void setDebugMode(bool enabled)
{
    update(QStringLiteral("debug_mode"), enabled);
}

// =============================================================================
// Control API

bool getControlApiEnabled()
{
    if (auto o = envBool("AUTOTUNER_CONTROL_API_ENABLED"))
        return *o;
    const Snapshot held = snapshot();
    const Json *v = py::get(*held, "control_api_enabled");
    return v != nullptr && py::truthy(*v);
}

void setControlApiEnabled(bool enabled)
{
    Guard g(&lock());
    Json s = loadSettings();
    s["control_api_enabled"] = enabled;
    if (!saveSettings(s))
        throw SettingsIoError("could not persist the control API enabled state");
}

int getControlApiPort()
{
    Json raw;
    if (qEnvironmentVariableIsSet("AUTOTUNER_CONTROL_API_PORT")) {
        raw = ss(qEnvironmentVariable("AUTOTUNER_CONTROL_API_PORT"));
    } else {
        const Snapshot held = snapshot();
        const Json *v = py::get(*held, "control_api_port");
        raw = v ? *v : Json(1233);
    }
    const auto n = py::toInt(raw);
    if (!n)
        return 1233;
    return (1024 <= *n && *n <= 65535) ? int(*n) : 1233;
}

void setControlApiPort(long long port)
{
    if (!(1024 <= port && port <= 65535))
        throw SettingsValueError("control API port must be between 1024 and 65535");
    Guard g(&lock());
    Json s = loadSettings();
    s["control_api_port"] = port;
    if (!saveSettings(s))
        throw SettingsIoError("could not persist the control API port");
}

void setControlApiConfig(bool enabled, long long port, const std::optional<QString> &token)
{
    if (!(1024 <= port && port <= 65535))
        throw SettingsValueError("control API port must be between 1024 and 65535");
    if (token && token->size() < 16)
        throw SettingsValueError("control API token must be at least 16 characters");
    Guard g(&lock());
    Json s = loadSettings();
    s["control_api_enabled"] = enabled;
    s["control_api_port"] = port;
    if (token)
        s["control_api_token"] = ss(*token);
    if (!saveSettings(s))
        throw SettingsIoError("could not persist the control API configuration");
}

bool controlApiTokenIsOverridden()
{
    return !qEnvironmentVariable("AUTOTUNER_CONTROL_API_KEY").trimmed().isEmpty();
}

QString getControlApiToken()
{
    const QString o = qEnvironmentVariable("AUTOTUNER_CONTROL_API_KEY").trimmed();
    if (!o.isEmpty())
        return o;
    const Snapshot held = snapshot();
    const Json *v = py::get(*held, "control_api_token");
    if (v != nullptr && v->is_string()) {
        const QString t = qq(v->get<std::string>());
        if (t.size() >= 16)
            return t;
    }
    return {};
}

void setControlApiToken(const QString &token)
{
    if (token.size() < 16)
        throw SettingsValueError("control API token must be at least 16 characters");
    Guard g(&lock());
    Json s = loadSettings();
    s["control_api_token"] = ss(token);
    if (!saveSettings(s))
        throw SettingsIoError("could not persist the control API token");
}

QString ensureControlApiToken()
{
    Guard g(&lock());
    const QString o = qEnvironmentVariable("AUTOTUNER_CONTROL_API_KEY").trimmed();
    if (!o.isEmpty()) {
        if (o.size() < 16)
            throw SettingsValueError("AUTOTUNER_CONTROL_API_KEY must be at least 16 characters");
        return o;
    }
    Json s = loadSettings();
    if (const Json *cur = py::get(s, "control_api_token"); cur != nullptr && cur->is_string()) {
        const QString t = qq(cur->get<std::string>());
        if (t.size() >= 16)
            return t;
    }
    const QString token = tokenUrlsafe32();
    s["control_api_token"] = ss(token);
    if (!saveSettings(s))
        throw SettingsIoError("could not persist the control API token");
    return token;
}

QString newControlApiToken()
{
    return tokenUrlsafe32();
}

QString regenerateControlApiToken()
{
    Guard g(&lock());
    if (controlApiTokenIsOverridden())
        return ensureControlApiToken();
    Json s = loadSettings();
    const QString token = tokenUrlsafe32();
    s["control_api_token"] = ss(token);
    if (!saveSettings(s))
        throw SettingsIoError("could not persist the control API token");
    return token;
}

// =============================================================================
// GPU preferences

Json getGpuPriorities()
{
    Json result = Json::object();
    const Snapshot held = snapshot();
    const Json *ov = py::get(*held, "gpu_overrides");
    if (!isDict(ov))
        return result;
    for (auto it = ov->begin(); it != ov->end(); ++it) {
        if (!it.value().is_object())
            continue;
        const Json *p = py::get(it.value(), "priority");
        const auto n = py::toInt(p ? *p : Json(1));
        result[it.key()] = n ? std::max<long long>(1, *n) : 1;
    }
    return result;
}

int getGpuPriority(const QString &gpuName)
{
    if (gpuName.isEmpty())
        return 1;
    const Snapshot held = snapshot();
    const Json *ov = py::get(*held, "gpu_overrides");
    const Json *entry = isDict(ov) ? py::get(*ov, ss(gpuName)) : nullptr;
    if (!isDict(entry))
        return 1;
    const Json *p = py::get(*entry, "priority");
    const auto n = py::toInt(p ? *p : Json(1));
    return n ? int(std::max<long long>(1, *n)) : 1;
}

void setGpuPriority(const QString &gpuName, long long priority)
{
    if (gpuName.isEmpty())
        return;
    Guard g(&lock());
    Json s = loadSettings();
    Json overrides = dictOrEmpty(s, QStringLiteral("gpu_overrides"));
    Json entry = dictOrEmpty(overrides, gpuName);
    entry["priority"] = std::max<long long>(1, priority);
    overrides[ss(gpuName)] = entry;
    s["gpu_overrides"] = overrides;
    saveSettings(s);
}

std::optional<QString> getForcedGpu()
{
    const Snapshot held = snapshot();
    const Json *v = py::get(*held, "forced_gpu");
    if (v != nullptr && v->is_string()) {
        const QString t = qq(v->get<std::string>()).trimmed();
        if (!t.isEmpty())
            return t;
    }
    return std::nullopt;
}

void setForcedGpu(const QString &gpuName)
{
    Guard g(&lock());
    Json s = loadSettings();
    if (!gpuName.trimmed().isEmpty())
        s["forced_gpu"] = ss(gpuName.trimmed());
    else
        s.erase("forced_gpu");
    saveSettings(s);
}

// =============================================================================
// Performance-profile bundles (app_settings._profile_bundle_entry,
// export_performance_profiles, import_performance_profiles)

namespace {

const std::string kBundleFormat = "autotuner-performance-profiles";
constexpr int kBundleSchema = 3;
constexpr qint64 kBundleMaxBytes = 32LL * 1024 * 1024;
constexpr size_t kBundleMaxModels = 10000;

// pathlib.Path(raw).name
QString pyName(const QString &raw)
{
    QString p = pyPathStr(raw);
#ifdef Q_OS_WIN
    if (p.size() >= 2 && p.at(1) == QLatin1Char(':'))
        p = p.mid(2);
    const qsizetype sep = p.lastIndexOf(QLatin1Char('\\'));
#else
    const qsizetype sep = p.lastIndexOf(QLatin1Char('/'));
#endif
    const QString name = sep >= 0 ? p.mid(sep + 1) : p;
    return name == QLatin1String(".") ? QString() : name;
}

// pathlib.PurePath.stem for an already extracted name
QString pyStem(const QString &name)
{
    const qsizetype dot = name.lastIndexOf(QLatin1Char('.'));
    return (dot > 0 && dot < name.size() - 1) ? name.left(dot) : name;
}

// str(d.get(key, "")) - a present None becomes "None", like Python.
QString pyStrGet(const Json &object, const char *key)
{
    const Json *v = py::get(object, key);
    return v == nullptr ? QString() : qq(py::str(*v));
}

// Python repr() for the values a bundle's "schema" field can hold.
QString pyRepr(const Json &v)
{
    if (v.is_string()) {
        const QString s = qq(v.get<std::string>());
        const QChar quote = (s.contains(QLatin1Char('\'')) && !s.contains(QLatin1Char('"'))) ? QLatin1Char('"')
                                                                                               : QLatin1Char('\'');
        QString body = s;
        body.replace(QLatin1Char('\\'), QStringLiteral("\\\\"));
        if (quote == QLatin1Char('\''))
            body.replace(QLatin1Char('\''), QStringLiteral("\\'"));
        body.replace(QLatin1Char('\n'), QStringLiteral("\\n"));
        body.replace(QLatin1Char('\r'), QStringLiteral("\\r"));
        body.replace(QLatin1Char('\t'), QStringLiteral("\\t"));
        return quote + body + quote;
    }
    return qq(py::str(v));
}

std::optional<qint64> fileSize(const QString &path)
{
    const QFileInfo fi(path);
    if (!fi.exists())
        return std::nullopt;
    return fi.size();
}

// settings[key] = (settings[key] if dict else {}) | {identity: value}
void setDictEntry(Json &settings, const QString &storageKey, const QString &identity, const Json &value)
{
    Json outer = dictOrEmpty(settings, storageKey);
    outer[ss(identity)] = value;
    settings[ss(storageKey)] = outer;
}

void setBenchmarkResultValue(Json &settings, const QString &storageKey, const QString &identity,
                             const QString &benchmarkType, const QString &target, const Json &value)
{
    Json outer = dictOrEmpty(settings, storageKey);
    Json perModel = dictOrEmpty(outer, identity);
    Json perTest = dictOrEmpty(perModel, benchmarkType);
    perTest[ss(target)] = value;
    perModel[ss(benchmarkType)] = perTest;
    outer[ss(identity)] = perModel;
    settings[ss(storageKey)] = outer;
}

void setDrafterBenchmarkResultValue(Json &settings, const QString &storageKey, const QString &identity,
                                    const QString &benchmarkType, const QString &target, const QString &drafterKey,
                                    const Json &value)
{
    Json outer = dictOrEmpty(settings, storageKey);
    Json perModel = dictOrEmpty(outer, identity);
    Json perTest = dictOrEmpty(perModel, benchmarkType);
    Json perTarget = dictOrEmpty(perTest, target);
    perTarget[ss(normaliseDrafterKey(drafterKey))] = value;
    perTest[ss(target)] = perTarget;
    perModel[ss(benchmarkType)] = perTest;
    outer[ss(identity)] = perModel;
    settings[ss(storageKey)] = outer;
}

// {test_type: record} with normalised benchmark types
Json cleanRuns(const Json *raw)
{
    Json out = Json::object();
    if (!isDict(raw))
        return out;
    for (auto it = raw->begin(); it != raw->end(); ++it) {
        const QString testType = normaliseBenchmarkType(qq(it.key()));
        if (!testType.isEmpty() && it.value().is_object())
            out[ss(testType)] = it.value();
    }
    return out;
}

// {test_type: {drafter_key: record}}
Json cleanDrafterRuns(const Json *raw)
{
    Json out = Json::object();
    if (!isDict(raw))
        return out;
    for (auto it = raw->begin(); it != raw->end(); ++it) {
        const QString testType = normaliseBenchmarkType(qq(it.key()));
        if (testType.isEmpty() || !it.value().is_object())
            continue;
        Json clean = Json::object();
        for (auto d = it.value().begin(); d != it.value().end(); ++d)
            if (d.value().is_object())
                clean[ss(normaliseDrafterKey(qq(d.key())))] = d.value();
        if (!clean.empty())
            out[ss(testType)] = clean;
    }
    return out;
}

// runs_for_target: per_model[test_type][target]
Json runsForTarget(const Json *perModel, const QString &target)
{
    Json collected = Json::object();
    if (!isDict(perModel))
        return collected;
    for (auto it = perModel->begin(); it != perModel->end(); ++it) {
        const QString testType = normaliseBenchmarkType(qq(it.key()));
        if (testType.isEmpty() || !it.value().is_object())
            continue;
        const Json *record = py::get(it.value(), ss(target));
        if (isDict(record))
            collected[ss(testType)] = *record;
    }
    return collected;
}

// drafter_runs_for_target: per_model[test_type][target][drafter]
Json drafterRunsForTarget(const Json *perModel, const QString &target)
{
    Json collected = Json::object();
    if (!isDict(perModel))
        return collected;
    for (auto it = perModel->begin(); it != perModel->end(); ++it) {
        const QString testType = normaliseBenchmarkType(qq(it.key()));
        if (testType.isEmpty() || !it.value().is_object())
            continue;
        const Json *perDrafter = py::get(it.value(), ss(target));
        if (!isDict(perDrafter))
            continue;
        Json clean = Json::object();
        for (auto d = perDrafter->begin(); d != perDrafter->end(); ++d)
            if (d.value().is_object())
                clean[ss(normaliseDrafterKey(qq(d.key())))] = d.value();
        if (!clean.empty())
            collected[ss(testType)] = clean;
    }
    return collected;
}

std::optional<Json> profileBundleEntry(const QString &filename, long long modelSize, const QString &sourcePath,
                                       const QString &modelName, const Json &modes, const QString &preferredTarget,
                                       const Json *preferredTargetsByBackend)
{
    Json cleanModes = Json::object();
    for (auto it = modes.begin(); it != modes.end(); ++it) {
        const QString targetName = normalisePerformanceTarget(qq(it.key()));
        if (targetName.isEmpty() || !it.value().is_object())
            continue;
        const Json &payload = it.value();
        const Json *snapshot = py::get(payload, "snapshot");
        const Json *result = py::get(payload, "result");
        const Json *rawBank = py::get(payload, "profile_bank");
        std::optional<Json> bank;
        if (isDict(rawBank))
            bank = normaliseProfileBank(*rawBank);
        if (bank && !profileBankHasUserData(*bank))
            bank.reset();
        const bool validSnapshot = snapshot != nullptr && validExpertSnapshot(*snapshot);
        if (!validSnapshot && !bank)
            continue;
        const Json runs = cleanRuns(py::get(payload, "runs"));
        const Json drafterRuns = cleanDrafterRuns(py::get(payload, "runs_by_drafter"));
        Json mode = Json::object();
        mode["result"] = isDict(result) ? *result : Json::object();
        if (validSnapshot)
            mode["snapshot"] = *snapshot;
        if (bank)
            mode["profile_bank"] = *bank;
        if (!runs.empty())
            mode["runs"] = runs;
        if (!drafterRuns.empty())
            mode["runs_by_drafter"] = drafterRuns;
        cleanModes[ss(targetName)] = mode;
    }
    const QString cleanFilename = pyName(filename);
    if (cleanFilename.isEmpty() || cleanModes.empty())
        return std::nullopt;
    Json backendTargets = Json::object();
    if (isDict(preferredTargetsByBackend)) {
        for (auto it = preferredTargetsByBackend->begin(); it != preferredTargetsByBackend->end(); ++it) {
            const QString backend = normalisePerformanceBackend(qq(it.key()));
            const QString target = normalisePerformanceTarget(qq(py::str(it.value())));
            if (!backend.isEmpty() && !target.isEmpty())
                backendTargets[ss(backend)] = ss(target);
        }
    }
    Json entry = Json::object();
    entry["model_name"] = ss(modelName.isEmpty() ? pyStem(cleanFilename) : modelName);
    entry["filename"] = ss(cleanFilename);
    entry["model_size"] = std::max<long long>(0, modelSize);
    entry["source_path"] = ss(sourcePath);
    entry["preferred_target"] = ss(normalisePerformanceTarget(preferredTarget));
    entry["preferred_targets_by_backend"] = backendTargets;
    entry["modes"] = cleanModes;
    return entry;
}

// sorted(keys, key=str.casefold) over the union of several dicts
QStringList sortedUnionKeys(std::initializer_list<const Json *> maps)
{
    QStringList keys;
    QSet<QString> seen;
    for (const Json *m : maps) {
        if (!isDict(m))
            continue;
        for (auto it = m->begin(); it != m->end(); ++it) {
            const QString k = qq(it.key());
            if (!seen.contains(k)) {
                seen.insert(k);
                keys << k;
            }
        }
    }
    std::stable_sort(keys.begin(), keys.end(),
                     [](const QString &a, const QString &b) { return a.toCaseFolded() < b.toCaseFolded(); });
    return keys;
}

// target names present in any of the per-model collections (insertion order)
QStringList targetNames(std::initializer_list<const Json *> collections)
{
    QStringList names;
    for (const Json *c : collections) {
        if (!isDict(c))
            continue;
        for (auto it = c->begin(); it != c->end(); ++it)
            if (!names.contains(qq(it.key())))
                names << qq(it.key());
    }
    return names;
}

Json modePayload(const Json *perExpert, const Json *perResult, const Json *perRuns, const Json *perDrafterRuns,
                 const Json *perBanks, const QString &target)
{
    Json payload = Json::object();
    const Json *snapshot = isDict(perExpert) ? py::get(*perExpert, ss(target)) : nullptr;
    payload["snapshot"] = snapshot ? *snapshot : Json(nullptr);
    if (isDict(perResult)) {
        const Json *result = py::get(*perResult, ss(target));
        payload["result"] = result ? *result : Json(nullptr);
    } else {
        payload["result"] = Json::object();
    }
    payload["runs"] = runsForTarget(perRuns, target);
    payload["runs_by_drafter"] = drafterRunsForTarget(perDrafterRuns, target);
    const Json *bank = isDict(perBanks) ? py::get(*perBanks, ss(target)) : nullptr;
    payload["profile_bank"] = bank ? *bank : Json(nullptr);
    return payload;
}

const Json *child(const Json &map, const QString &key)
{
    return py::get(map, ss(key));
}

} // namespace

ProfileTransferResult exportPerformanceProfiles(const QString &destination)
{
    const Snapshot held = snapshot();
    const Json &settings = *held;
    auto tmap = [&settings](const char *key) { return dictOrEmpty(settings, osPathKey(QString::fromLatin1(key))); };
    const Json expertsByPath = tmap("expert_overrides_by_performance");
    const Json resultsByPath = tmap("performance_tuning_results_by_performance");
    const Json runsByPath = tmap("performance_run_results_by_test");
    const Json drafterRunsByPath = tmap("performance_run_results_by_drafter");
    const Json banksByPath = tmap("setting_profile_banks");
    const Json legacyExperts = tmap("expert_overrides_by_path");
    const Json legacyResults = tmap("performance_tuning_results");
    const Json preferredByPath = tmap("model_performance_targets");
    const Json preferredByPathBackend = tmap("model_performance_targets_by_backend");

    Json entries = Json::array();
    QSet<QString> representedPortable;
    for (const QString &pathKey : sortedUnionKeys({&expertsByPath, &resultsByPath, &runsByPath, &drafterRunsByPath,
                                                   &banksByPath, &legacyExperts, &preferredByPathBackend})) {
        const Json *perExpert = child(expertsByPath, pathKey);
        const Json *perResult = child(resultsByPath, pathKey);
        const Json *perRuns = child(runsByPath, pathKey);
        const Json *perDrafterRuns = child(drafterRunsByPath, pathKey);
        const Json *perBanks = child(banksByPath, pathKey);
        Json modes = Json::object();
        for (const QString &target : targetNames({perExpert, perResult, perBanks}))
            modes[ss(target)] = modePayload(perExpert, perResult, perRuns, perDrafterRuns, perBanks, target);
        const Json *legacySnapshot = child(legacyExperts, pathKey);
        const Json *legacyRecord = child(legacyResults, pathKey);
        if (legacySnapshot != nullptr && validExpertSnapshot(*legacySnapshot)) {
            QString inferred =
                normalisePerformanceTarget(isDict(legacyRecord) ? pyStrGet(*legacyRecord, "performance_target") : QString());
            if (inferred.isEmpty())
                inferred = QStringLiteral("balanced");
            if (!modes.contains(ss(inferred))) {
                Json payload = Json::object();
                payload["snapshot"] = *legacySnapshot;
                payload["result"] = isDict(legacyRecord) ? *legacyRecord : Json::object();
                payload["runs"] = runsForTarget(perRuns, inferred);
                payload["runs_by_drafter"] = drafterRunsForTarget(perDrafterRuns, inferred);
                modes[ss(inferred)] = payload;
            }
        }
        long long size = 0;
        if (const auto s = fileSize(pathKey)) {
            size = *s;
        } else {
            if (isDict(perResult)) {
                for (auto it = perResult->begin(); it != perResult->end(); ++it) {
                    const Json *ms = it.value().is_object() ? py::get(it.value(), "model_size") : nullptr;
                    if (ms == nullptr || ms->is_null())
                        continue;
                    if (const auto v = py::toInt(*ms))
                        size = *v;
                    if (size > 0)
                        break;
                }
            }
            if (size <= 0 && isDict(legacyRecord)) {
                const Json *ms = py::get(*legacyRecord, "model_size");
                size = (ms == nullptr || !py::truthy(*ms)) ? 0 : py::toInt(*ms).value_or(0);
            }
        }
        const Json *backendPrefs = child(preferredByPathBackend, pathKey);
        const QString name = pyName(pathKey);
        auto item = profileBundleEntry(name, size, pathKey, pyStem(name), modes, pyStrGet(preferredByPath, ss(pathKey).c_str()),
                                       isDict(backendPrefs) ? backendPrefs : nullptr);
        if (item) {
            entries.push_back(*item);
            const QString portable = portableModelKey(pathKey, size);
            if (!portable.isEmpty())
                representedPortable.insert(portable);
        }
    }

    // Imported profiles may intentionally have no currently-scanned local
    // path; keep them in later exports via their portable identity.
    const Json portableExperts = tmap("expert_overrides_portable_by_performance");
    const Json portableResults = tmap("performance_tuning_results_portable_by_performance");
    const Json portableRuns = tmap("performance_run_results_portable_by_test");
    const Json portableDrafterRuns = tmap("performance_run_results_portable_by_drafter");
    const Json portableBanks = tmap("setting_profile_banks_portable");
    const Json preferredPortable = tmap("model_performance_targets_portable");
    const Json preferredPortableBackend = tmap("model_performance_targets_portable_by_backend");
    for (const QString &portable : sortedUnionKeys({&portableExperts, &portableResults, &portableRuns,
                                                    &portableDrafterRuns, &portableBanks, &preferredPortableBackend})) {
        if (representedPortable.contains(portable))
            continue;
        const qsizetype bar = portable.lastIndexOf(QLatin1Char('|'));
        if (bar < 0)
            continue;
        const QString filename = portable.left(bar);
        const auto parsed = py::toInt(Json(ss(portable.mid(bar + 1))));
        if (!parsed)
            continue;
        const long long size = std::max<long long>(0, *parsed);
        const Json *perExpert = child(portableExperts, portable);
        const Json *perResult = child(portableResults, portable);
        const Json *perRuns = child(portableRuns, portable);
        const Json *perDrafterRuns = child(portableDrafterRuns, portable);
        const Json *perBanks = child(portableBanks, portable);
        Json modes = Json::object();
        for (const QString &target : targetNames({perExpert, perResult, perBanks}))
            modes[ss(target)] = modePayload(perExpert, perResult, perRuns, perDrafterRuns, perBanks, target);
        const Json *backendPrefs = child(preferredPortableBackend, portable);
        auto item = profileBundleEntry(filename, size, QString(), pyStem(pyName(filename)), modes,
                                       pyStrGet(preferredPortable, ss(portable).c_str()),
                                       isDict(backendPrefs) ? backendPrefs : nullptr);
        if (item)
            entries.push_back(*item);
    }

    int profileCount = 0;
    for (const auto &item : entries)
        profileCount += int(item["modes"].size());
    Json bundle = Json::object();
    bundle["format"] = kBundleFormat;
    bundle["schema"] = kBundleSchema;
    bundle["profile_count"] = profileCount;
    bundle["models"] = entries;

    const QString target = pyPathStr(destination);
    QString error;
    const QString parent = QFileInfo(target).absolutePath();
    if (!QDir().mkpath(parent))
        error = QStringLiteral("Could not create directory '%1'").arg(QDir::toNativeSeparators(parent));
    else if (!writeFileAtomically(target, dumpPython(bundle), false, &error) && error.isEmpty())
        error = QStringLiteral("Could not write '%1'").arg(QDir::toNativeSeparators(target));
    if (!error.isEmpty())
        return {false, QStringLiteral("Could not export profiles: %1").arg(error), 0};
    return {true, QStringLiteral("Exported %1 performance profile(s).").arg(profileCount), profileCount};
}

ProfileTransferResult importPerformanceProfiles(const QString &sourceIn, const QStringList &availableModelPaths)
{
    Guard g(&lock());
    const QString source = pyPathStr(sourceIn);
    auto readError = [](const QString &why) {
        return ProfileTransferResult{false, QStringLiteral("Could not read profile bundle: %1").arg(why), 0};
    };
    const auto size = fileSize(source);
    if (!size)
        return readError(QStringLiteral("No such file or directory: '%1'").arg(source));
    if (*size > kBundleMaxBytes)
        return {false, QStringLiteral("Profile bundle is larger than 32 MiB."), 0};
    QFile file(source);
    if (!file.open(QIODevice::ReadOnly))
        return readError(file.errorString());
    const QByteArray raw = file.readAll();
    // Python read_text(encoding="utf-8") + json.loads: invalid UTF-8 and a
    // leading BOM are both rejected (nlohmann would silently skip the BOM).
    if (raw.startsWith("\xEF\xBB\xBF"))
        return readError(QStringLiteral("Unexpected UTF-8 BOM (decode using utf-8-sig)"));
    QStringDecoder decoder(QStringConverter::Utf8, QStringConverter::Flag::Stateless);
    [[maybe_unused]] const QString decoded = decoder(raw);
    if (decoder.hasError())
        return readError(QStringLiteral("'utf-8' codec can't decode the bundle"));
    Json payload;
    try {
        payload = Json::parse(raw.constData(), raw.constData() + raw.size());
    } catch (const Json::exception &exc) {
        return readError(QString::fromUtf8(exc.what()));
    }
    if (!payload.is_object())
        return {false, QStringLiteral("Profile bundle root must be a JSON object."), 0};
    const Json *format = py::get(payload, "format");
    if (format == nullptr || !format->is_string() || format->get<std::string>() != kBundleFormat)
        return {false, QStringLiteral("This is not an AutoTuner performance-profile bundle."), 0};
    const Json *schema = py::get(payload, "schema");
    bool schemaOk = false;
    if (schema != nullptr && (schema->is_number() || schema->is_boolean())) {
        const double v = schema->is_boolean() ? (schema->get<bool>() ? 1.0 : 0.0) : schema->get<double>();
        schemaOk = v == 1.0 || v == 2.0 || v == double(kBundleSchema);
    }
    if (!schemaOk)
        return {false,
                QStringLiteral("Unsupported profile bundle schema: %1.").arg(schema ? pyRepr(*schema) : QStringLiteral("None")),
                0};
    const Json *models = py::get(payload, "models");
    if (models == nullptr || !models->is_array() || models->size() > kBundleMaxModels)
        return {false, QStringLiteral("Profile bundle has an invalid models list."), 0};

    QHash<QString, QStringList> byFilename;
    for (const QString &p : availableModelPaths) {
        const QString path = pyPathStr(p);
        const QString key = pyName(path).toCaseFolded();
        byFilename[key].append(path);
    }

    Json settings = loadSettings();
    int imported = 0;
    int mapped = 0;
    for (const auto &item : *models) {
        if (!item.is_object())
            continue;
        const Json *fn = py::get(item, "filename");
        const QString filename = (fn ? qq(py::strOrEmpty(*fn)) : QString()).trimmed();
        if (filename.isEmpty() || pyName(filename) != filename)
            continue;
        const Json *ms = py::get(item, "model_size");
        long long modelSize = 0;
        if (ms != nullptr && py::truthy(*ms)) {
            const auto v = py::toInt(*ms);
            if (!v)
                continue;
            modelSize = std::max<long long>(0, *v);
        }
        const Json *mn = py::get(item, "model_name");
        const QString modelName = (mn != nullptr && py::truthy(*mn)) ? qq(py::str(*mn)) : pyStem(filename);
        const Json *modes = py::get(item, "modes");
        if (!isDict(modes))
            continue;
        const QString portable = portableModelKey(filename, modelSize);
        if (portable.isEmpty())
            continue;

        const QStringList candidates = byFilename.value(filename.toCaseFolded());
        std::optional<QString> localPath;
        QStringList exactSizeMatches;
        for (const QString &candidate : candidates) {
            const auto s = fileSize(candidate);
            if (s && modelSize > 0 && *s == modelSize)
                exactSizeMatches << candidate;
        }
        if (exactSizeMatches.size() == 1) {
            localPath = exactSizeMatches.first();
        } else if (modelSize == 0 && candidates.size() == 1) {
            localPath = candidates.first();
        } else {
            const Json *sp = py::get(item, "source_path");
            const QString sourcePath = sp ? qq(py::strOrEmpty(*sp)) : QString();
            if (!sourcePath.isEmpty()) {
                const QString candidate = pyPathStr(sourcePath);
                const QFileInfo fi(candidate);
                if (fi.isFile() && (modelSize == 0 || fi.size() == modelSize))
                    localPath = candidate;
            }
        }
        const QString localKey = localPath ? favoriteModelKey(*localPath) : QString();

        const QString preferredTarget = normalisePerformanceTarget(pyStrGet(item, "preferred_target"));
        if (!preferredTarget.isEmpty()) {
            setDictEntry(settings, osPathKey(QStringLiteral("model_performance_targets_portable")), portable,
                         ss(preferredTarget));
            if (!localKey.isEmpty())
                setDictEntry(settings, osPathKey(QStringLiteral("model_performance_targets")), localKey,
                             ss(preferredTarget));
        }
        Json backendPreferences = Json::object();
        if (const Json *rawPrefs = py::get(item, "preferred_targets_by_backend"); isDict(rawPrefs)) {
            for (auto it = rawPrefs->begin(); it != rawPrefs->end(); ++it) {
                const QString backend = normalisePerformanceBackend(qq(it.key()));
                const QString target = normalisePerformanceTarget(qq(py::str(it.value())));
                if (!backend.isEmpty() && !target.isEmpty())
                    backendPreferences[ss(backend)] = ss(target);
            }
        }
        if (!backendPreferences.empty()) {
            setDictEntry(settings, osPathKey(QStringLiteral("model_performance_targets_portable_by_backend")), portable,
                         backendPreferences);
            if (!localKey.isEmpty())
                setDictEntry(settings, osPathKey(QStringLiteral("model_performance_targets_by_backend")), localKey,
                             backendPreferences);
        }

        for (auto it = modes->begin(); it != modes->end(); ++it) {
            const QString targetName = normalisePerformanceTarget(qq(it.key()));
            if (targetName.isEmpty() || !it.value().is_object())
                continue;
            const Json &modePayloadIn = it.value();
            const Json *snapshot = py::get(modePayloadIn, "snapshot");
            const Json *result = py::get(modePayloadIn, "result");
            const Json *rawBank = py::get(modePayloadIn, "profile_bank");
            const bool validSnapshot = snapshot != nullptr && validExpertSnapshot(*snapshot);
            std::optional<Json> profileBank;
            if (isDict(rawBank))
                profileBank = normaliseProfileBank(*rawBank);
            if (!validSnapshot && !profileBank)
                continue;
            const Json record = isDict(result) ? *result : Json::object();
            Json importedRuns = cleanRuns(py::get(modePayloadIn, "runs"));
            if (importedRuns.empty() && !record.empty()) {
                QString testType = normaliseBenchmarkType(strOrEmpty(py::get(record, "benchmark_type")));
                if (testType.isEmpty())
                    testType = QStringLiteral("custom");
                importedRuns[ss(testType)] = record;
            }
            const Json importedDrafterRuns = cleanDrafterRuns(py::get(modePayloadIn, "runs_by_drafter"));
            auto writeRuns = [&](const QString &identity, const char *runsKey, const char *drafterKey) {
                for (auto r = importedRuns.begin(); r != importedRuns.end(); ++r)
                    setBenchmarkResultValue(settings, osPathKey(QString::fromLatin1(runsKey)), identity, qq(r.key()),
                                            targetName, r.value());
                for (auto r = importedDrafterRuns.begin(); r != importedDrafterRuns.end(); ++r)
                    for (auto d = r.value().begin(); d != r.value().end(); ++d)
                        setDrafterBenchmarkResultValue(settings, osPathKey(QString::fromLatin1(drafterKey)), identity,
                                                       qq(r.key()), targetName, qq(d.key()), d.value());
            };
            if (validSnapshot)
                setTargetValue(settings, osPathKey(QStringLiteral("expert_overrides_portable_by_performance")), portable,
                               targetName, *snapshot);
            if (profileBank)
                setTargetValue(settings, osPathKey(QStringLiteral("setting_profile_banks_portable")), portable,
                               targetName, *profileBank);
            setTargetValue(settings, osPathKey(QStringLiteral("performance_tuning_results_portable_by_performance")),
                           portable, targetName, record);
            writeRuns(portable, "performance_run_results_portable_by_test",
                      "performance_run_results_portable_by_drafter");
            if (localPath) {
                if (!localKey.isEmpty()) {
                    if (validSnapshot)
                        setTargetValue(settings, osPathKey(QStringLiteral("expert_overrides_by_performance")), localKey,
                                       targetName, *snapshot);
                    if (profileBank)
                        writeProfileBank(settings, *localPath, targetName, *profileBank);
                    setTargetValue(settings, osPathKey(QStringLiteral("performance_tuning_results_by_performance")),
                                   localKey, targetName, record);
                    writeRuns(localKey, "performance_run_results_by_test", "performance_run_results_by_drafter");
                }
            } else if (!modelName.isEmpty() && validSnapshot) {
                // Name fallback is only used until a matching filename+size
                // is scanned; the portable identity stays authoritative.
                setTargetValue(settings, QStringLiteral("expert_overrides_by_name_by_performance"), modelName,
                               targetName, *snapshot);
            }
            ++imported;
        }
        if (localPath)
            ++mapped;
    }

    if (imported <= 0)
        return {false, QStringLiteral("The bundle contained no valid performance profiles."), 0};
    if (!saveSettings(settings))
        return {false, QStringLiteral("Profiles were valid, but settings could not be saved."), 0};
    return {true,
            QStringLiteral("Imported %1 performance profile(s); mapped %2 model file(s).").arg(imported).arg(mapped),
            imported};
}

// =============================================================================
// Measured performance evidence (app_settings.py get_performance_tuning_result,
// list_performance_run_results, save_performance_tuning_result,
// save_performance_failure_result, clear_performance_campaign_data)

namespace {

// _get_benchmark_result_value
std::pair<bool, Json> getBenchmarkResultValue(const Json &settings, const QString &storageKey, const QString &identity,
                                              const QString &benchmarkType, const QString &target)
{
    const Json *outer = py::get(settings, ss(storageKey));
    if (identity.isEmpty() || !isDict(outer))
        return {false, Json(nullptr)};
    const Json *perModel = py::get(*outer, ss(identity));
    if (!isDict(perModel))
        return {false, Json(nullptr)};
    const Json *perTest = py::get(*perModel, ss(benchmarkType));
    if (!isDict(perTest))
        return {false, Json(nullptr)};
    const Json *v = py::get(*perTest, ss(target));
    return {true, v ? *v : Json(nullptr)};
}

// _get_drafter_benchmark_result_value
std::pair<bool, Json> getDrafterBenchmarkResultValue(const Json &settings, const QString &storageKey,
                                                     const QString &identity, const QString &benchmarkType,
                                                     const QString &target, const QString &drafterKey)
{
    const Json *outer = py::get(settings, ss(storageKey));
    if (identity.isEmpty() || !isDict(outer))
        return {false, Json(nullptr)};
    const Json *perModel = py::get(*outer, ss(identity));
    if (!isDict(perModel))
        return {false, Json(nullptr)};
    const Json *perTest = py::get(*perModel, ss(benchmarkType));
    if (!isDict(perTest))
        return {false, Json(nullptr)};
    const Json *perTarget = py::get(*perTest, ss(target));
    if (!isDict(perTarget))
        return {false, Json(nullptr)};
    const Json *v = py::get(*perTarget, ss(normaliseDrafterKey(drafterKey)));
    return {v != nullptr, v ? *v : Json(nullptr)};
}

// portable_model_key(model_path, record.get("model_size")) - None stats the file.
QString portableKeyFor(const QString &modelPath, const Json *modelSize)
{
    if (modelSize == nullptr || modelSize->is_null())
        return portableModelKey(modelPath);
    if (const auto v = py::toInt(*modelSize))
        return portableModelKey(modelPath, *v);
    // Python: the fallback int(model_size or 0) raises again for e.g. "abc".
    if (!py::truthy(*modelSize))
        return portableModelKey(modelPath, 0);
    throw SettingsValueError("invalid literal for int(): model_size");
}

void setDefault(Json &item, const char *key, const Json &value)
{
    if (!item.contains(key))
        item[key] = value;
}

// The runtime/backend shadowing rules shared by both drafter stores.
struct DrafterKeyFilter {
    QSet<QString> runtimeEvidence; // "backend\x1fplain"
    QSet<QString> concreteDrafters;
    explicit DrafterKeyFilter(const Json &perDrafter)
    {
        for (auto it = perDrafter.begin(); it != perDrafter.end(); ++it) {
            const QString k = qq(it.key());
            const auto [backend, plain] = splitBackendDrafterProfileKey(k);
            if (!benchmarkStorageRuntimeKey(k).isEmpty())
                runtimeEvidence.insert(backend + QChar(0x1f) + plain);
            if (!backend.isEmpty())
                concreteDrafters.insert(plain);
        }
    }
    bool skip(const QString &key) const
    {
        const auto [backend, plain] = splitBackendDrafterProfileKey(key);
        return (benchmarkStorageRuntimeKey(key).isEmpty() && runtimeEvidence.contains(backend + QChar(0x1f) + plain))
               || (backend.isEmpty() && concreteDrafters.contains(plain));
    }
};

// One drafter-store record as listed by list_performance_run_results.
Json drafterListItem(const Json &raw, const QString &drafterKey, const QString &target, const QString &testType,
                     const char *defaultKey, const QString &defaultValue)
{
    const auto [keyBackend, plain] = splitBackendDrafterProfileKey(drafterKey);
    Json item = raw;
    setDefault(item, defaultKey, ss(defaultValue));
    item["performance_target"] = ss(target);
    item["benchmark_type"] = ss(testType);
    QString recordBackend = normalisePerformanceBackend(strOrEmpty(py::get(item, "benchmark_backend")));
    if (recordBackend.isEmpty())
        recordBackend = keyBackend;
    item["drafter_key"] = ss(plain);
    if (!recordBackend.isEmpty())
        item["benchmark_backend"] = ss(recordBackend);
    return item;
}

QString tupleKey(const QString &identity, const QString &testType, const QString &target)
{
    return identity + QChar(0x1f) + testType + QChar(0x1f) + target;
}

} // namespace

std::optional<Json> getPerformanceTuningResult(const QString &modelPath, const QString &performanceTarget,
                                               const QString &benchmarkType, const std::optional<QString> &drafterKey,
                                               const QString &benchmarkBackend)
{
    Guard g(&lock());
    const Snapshot held = snapshot();
    const Json settings = *held;
    const QString key = favoriteModelKey(modelPath);
    const QString target = normalisePerformanceTarget(performanceTarget);
    const QString testType = normaliseBenchmarkType(benchmarkType);
    const QStringList storageTypes = benchmarkStorageKeys(testType);
    const QString requestedBackend = normalisePerformanceBackend(benchmarkBackend);
    const QString portable = portableModelKey(modelPath);
    const QString byDrafter = osPathKey(QStringLiteral("performance_run_results_by_drafter"));
    const QString portableByDrafter = osPathKey(QStringLiteral("performance_run_results_portable_by_drafter"));
    QSet<QString> concreteBackends;
    if (!requestedBackend.isEmpty() && !target.isEmpty() && !storageTypes.isEmpty()) {
        for (const auto &[storageName, identity] :
             {std::pair{byDrafter, key}, std::pair{portableByDrafter, portable}}) {
            const Json *outer = py::get(settings, ss(storageName));
            const Json *perModel = (!identity.isEmpty() && isDict(outer)) ? py::get(*outer, ss(identity)) : nullptr;
            if (!isDict(perModel))
                continue;
            for (const QString &storedType : storageTypes) {
                const Json *perTest = py::get(*perModel, ss(storedType));
                const Json *perTarget = isDict(perTest) ? py::get(*perTest, ss(target)) : nullptr;
                if (!isDict(perTarget))
                    continue;
                for (auto it = perTarget->begin(); it != perTarget->end(); ++it) {
                    const auto [keyBackend, plain] = splitBackendDrafterProfileKey(qq(it.key()));
                    if (drafterKey && plain != normaliseDrafterKey(*drafterKey))
                        continue;
                    const QString recordBackend =
                        it.value().is_object()
                            ? normalisePerformanceBackend(strOrEmpty(py::get(it.value(), "benchmark_backend")))
                            : QString();
                    const QString concrete = recordBackend.isEmpty() ? keyBackend : recordBackend;
                    if (!concrete.isEmpty())
                        concreteBackends.insert(concrete);
                }
            }
        }
    }
    auto backendMatches = [&](const Json &record) {
        if (requestedBackend.isEmpty() || !record.is_object())
            return true;
        const QString stored = normalisePerformanceBackend(strOrEmpty(py::get(record, "benchmark_backend")));
        if (!stored.isEmpty())
            return stored == requestedBackend;
        // Backendless records predate backend-qualified persistence; usable only
        // while no concrete backend evidence makes the old lane ambiguous.
        return concreteBackends.isEmpty();
    };
    auto dictOrNone = [](const Json &record) -> std::optional<Json> {
        return record.is_object() ? std::optional<Json>(record) : std::nullopt;
    };

    if (!target.isEmpty() && !key.isEmpty() && !storageTypes.isEmpty() && drafterKey) {
        QStringList storageKeys;
        if (!requestedBackend.isEmpty())
            storageKeys << backendDrafterProfileKey(*drafterKey, requestedBackend);
        if (!storageKeys.contains(normaliseDrafterKey(*drafterKey)))
            storageKeys << normaliseDrafterKey(*drafterKey);
        for (const QString &storedType : storageTypes) {
            for (const QString &storageDrafter : storageKeys) {
                auto [found, record] = getDrafterBenchmarkResultValue(settings, byDrafter, key, storedType, target,
                                                                      storageDrafter);
                if (found && backendMatches(record))
                    return dictOrNone(record);
                std::tie(found, record) = getDrafterBenchmarkResultValue(settings, portableByDrafter, portable,
                                                                         storedType, target, storageDrafter);
                if (found && backendMatches(record))
                    return dictOrNone(record);
            }
        }
        const QString plain = normaliseDrafterKey(*drafterKey);
        if (plain != kNoDrafterKey && plain != kDefaultDrafterKey)
            return std::nullopt;
    }

    if (!target.isEmpty() && !key.isEmpty() && !storageTypes.isEmpty()) {
        for (const QString &storedType : storageTypes) {
            auto [found, record] = getBenchmarkResultValue(
                settings, osPathKey(QStringLiteral("performance_run_results_by_test")), key, storedType, target);
            if (found && backendMatches(record))
                return dictOrNone(record);
            std::tie(found, record) =
                getBenchmarkResultValue(settings, osPathKey(QStringLiteral("performance_run_results_portable_by_test")),
                                        portable, storedType, target);
            if (found && backendMatches(record))
                return dictOrNone(record);
        }
    }

    Json latest(nullptr);
    bool foundCurrent = false;
    if (!target.isEmpty() && !key.isEmpty()) {
        std::tie(foundCurrent, latest) = getTargetValue(
            settings, osPathKey(QStringLiteral("performance_tuning_results_by_performance")), key, target);
        if (!foundCurrent)
            std::tie(foundCurrent, latest) = getTargetValue(
                settings, osPathKey(QStringLiteral("performance_tuning_results_portable_by_performance")), portable,
                target);
    }
    if (!foundCurrent) {
        const Json *records = py::get(settings, ss(osPathKey(QStringLiteral("performance_tuning_results"))));
        if (!key.isEmpty() && isDict(records)) {
            const Json *r = py::get(*records, ss(key));
            latest = r ? *r : Json(nullptr);
        }
    }
    if (!latest.is_object() || !backendMatches(latest))
        return std::nullopt;
    if (!testType.isEmpty()) {
        QString storedType = normaliseBenchmarkType(strOrEmpty(py::get(latest, "benchmark_type")));
        if (storedType.isEmpty())
            storedType = QStringLiteral("custom");
        return storedType == testType ? std::optional<Json>(latest) : std::nullopt;
    }
    return latest;
}

Json listPerformanceRunResults()
{
    const Snapshot held = snapshot();
    const Json &settings = *held;
    Json grouped = Json::object();
    grouped["fast"] = Json::array();
    grouped["quick"] = Json::array();
    grouped["custom"] = Json::array();
    QSet<QString> seen;
    QSet<QString> representedNewPortable;

    if (const Json *exactDrafters = py::get(settings, ss(osPathKey(QStringLiteral("performance_run_results_by_drafter"))));
        isDict(exactDrafters)) {
        for (auto m = exactDrafters->begin(); m != exactDrafters->end(); ++m) {
            if (!m.value().is_object())
                continue;
            const QString identity = qq(m.key());
            for (auto t = m.value().begin(); t != m.value().end(); ++t) {
                const QString testType = normaliseBenchmarkType(qq(t.key()));
                if (testType.isEmpty() || !t.value().is_object())
                    continue;
                for (auto g = t.value().begin(); g != t.value().end(); ++g) {
                    const QString target = normalisePerformanceTarget(qq(g.key()));
                    if (target.isEmpty() || !g.value().is_object())
                        continue;
                    const DrafterKeyFilter filter(g.value());
                    for (auto d = g.value().begin(); d != g.value().end(); ++d) {
                        if (!d.value().is_object() || filter.skip(qq(d.key())))
                            continue;
                        grouped[ss(testType)].push_back(
                            drafterListItem(d.value(), qq(d.key()), target, testType, "model_path", identity));
                    }
                    seen.insert(tupleKey(identity, testType, target));
                    long long size = 0;
                    for (auto d = g.value().begin(); d != g.value().end(); ++d) {
                        if (!d.value().is_object())
                            continue;
                        const Json *ms = py::get(d.value(), "model_size");
                        size = (ms == nullptr || !py::truthy(*ms)) ? 0 : py::toInt(*ms).value_or(0);
                        break;
                    }
                    const QString portable = portableModelKey(identity, size);
                    if (!portable.isEmpty())
                        representedNewPortable.insert(portable);
                }
            }
        }
    }

    if (const Json *portableDrafters =
            py::get(settings, ss(osPathKey(QStringLiteral("performance_run_results_portable_by_drafter"))));
        isDict(portableDrafters)) {
        for (auto m = portableDrafters->begin(); m != portableDrafters->end(); ++m) {
            const QString portable = qq(m.key());
            if (representedNewPortable.contains(portable) || !m.value().is_object())
                continue;
            const qsizetype bar = portable.lastIndexOf(QLatin1Char('|'));
            const QString filename = bar >= 0 ? portable.left(bar) : QString();
            for (auto t = m.value().begin(); t != m.value().end(); ++t) {
                const QString testType = normaliseBenchmarkType(qq(t.key()));
                if (testType.isEmpty() || !t.value().is_object())
                    continue;
                for (auto g = t.value().begin(); g != t.value().end(); ++g) {
                    const QString target = normalisePerformanceTarget(qq(g.key()));
                    if (target.isEmpty() || !g.value().is_object())
                        continue;
                    const DrafterKeyFilter filter(g.value());
                    for (auto d = g.value().begin(); d != g.value().end(); ++d) {
                        if (!d.value().is_object() || filter.skip(qq(d.key())))
                            continue;
                        grouped[ss(testType)].push_back(drafterListItem(d.value(), qq(d.key()), target, testType,
                                                                        "model_name", pyStem(pyName(filename))));
                    }
                    seen.insert(tupleKey(QStringLiteral("portable:") + portable, testType, target));
                }
            }
            representedNewPortable.insert(portable);
        }
    }

    auto addPlain = [&](const Json &raw, const QString &identity, const QString &testType, const QString &target,
                        const char *defaultKey, const QString &defaultValue, const QString &marker) {
        Json item = raw;
        setDefault(item, defaultKey, ss(defaultValue));
        item["performance_target"] = ss(target);
        item["benchmark_type"] = ss(testType);
        grouped[ss(testType)].push_back(item);
        seen.insert(marker);
        Q_UNUSED(identity);
    };
    auto legacyType = [](const Json &record) {
        const QString t = normaliseBenchmarkType(strOrEmpty(py::get(record, "benchmark_type")));
        return t.isEmpty() ? QStringLiteral("custom") : t;
    };

    if (const Json *exact = py::get(settings, ss(osPathKey(QStringLiteral("performance_run_results_by_test"))));
        isDict(exact)) {
        for (auto m = exact->begin(); m != exact->end(); ++m) {
            if (!m.value().is_object())
                continue;
            const QString identity = qq(m.key());
            for (auto t = m.value().begin(); t != m.value().end(); ++t) {
                const QString testType = normaliseBenchmarkType(qq(t.key()));
                if (testType.isEmpty() || !t.value().is_object())
                    continue;
                for (auto g = t.value().begin(); g != t.value().end(); ++g) {
                    const QString target = normalisePerformanceTarget(qq(g.key()));
                    if (target.isEmpty() || !g.value().is_object())
                        continue;
                    const QString marker = tupleKey(identity, testType, target);
                    if (seen.contains(marker))
                        continue;
                    addPlain(g.value(), identity, testType, target, "model_path", identity, marker);
                }
            }
        }
    }

    if (const Json *legacy =
            py::get(settings, ss(osPathKey(QStringLiteral("performance_tuning_results_by_performance"))));
        isDict(legacy)) {
        for (auto m = legacy->begin(); m != legacy->end(); ++m) {
            if (!m.value().is_object())
                continue;
            const QString identity = qq(m.key());
            for (auto g = m.value().begin(); g != m.value().end(); ++g) {
                const QString target = normalisePerformanceTarget(qq(g.key()));
                if (target.isEmpty() || !g.value().is_object())
                    continue;
                const QString testType = legacyType(g.value());
                const QString marker = tupleKey(identity, testType, target);
                if (seen.contains(marker))
                    continue;
                addPlain(g.value(), identity, testType, target, "model_path", identity, marker);
            }
        }
    }

    if (const Json *single = py::get(settings, ss(osPathKey(QStringLiteral("performance_tuning_results"))));
        isDict(single)) {
        for (auto m = single->begin(); m != single->end(); ++m) {
            if (!m.value().is_object())
                continue;
            const QString identity = qq(m.key());
            const QString target = normalisePerformanceTarget(strOrEmpty(py::get(m.value(), "performance_target")));
            if (target.isEmpty())
                continue;
            const QString testType = legacyType(m.value());
            const QString marker = tupleKey(identity, testType, target);
            if (seen.contains(marker))
                continue;
            addPlain(m.value(), identity, testType, target, "model_path", identity, marker);
        }
    }

    QSet<QString> representedPortable;
    for (auto it = grouped.begin(); it != grouped.end(); ++it) {
        for (const auto &record : it.value()) {
            const QString rawPath = strOrEmpty(py::get(record, "model_path"));
            const Json *ms = py::get(record, "model_size");
            const long long modelSize = (ms == nullptr || !py::truthy(*ms)) ? 0 : py::toInt(*ms).value_or(0);
            if (!rawPath.isEmpty()) {
                const QString portable = portableModelKey(rawPath, modelSize);
                if (!portable.isEmpty())
                    representedPortable.insert(portable);
            }
        }
    }

    if (const Json *portableExact =
            py::get(settings, ss(osPathKey(QStringLiteral("performance_run_results_portable_by_test"))));
        isDict(portableExact)) {
        for (auto m = portableExact->begin(); m != portableExact->end(); ++m) {
            const QString portable = qq(m.key());
            if (representedPortable.contains(portable) || !m.value().is_object())
                continue;
            const qsizetype bar = portable.lastIndexOf(QLatin1Char('|'));
            const QString filename = bar >= 0 ? portable.left(bar) : QString();
            for (auto t = m.value().begin(); t != m.value().end(); ++t) {
                const QString testType = normaliseBenchmarkType(qq(t.key()));
                if (testType.isEmpty() || !t.value().is_object())
                    continue;
                for (auto g = t.value().begin(); g != t.value().end(); ++g) {
                    const QString target = normalisePerformanceTarget(qq(g.key()));
                    const QString marker = tupleKey(QStringLiteral("portable:") + portable, testType, target);
                    if (target.isEmpty() || !g.value().is_object() || seen.contains(marker))
                        continue;
                    addPlain(g.value(), portable, testType, target, "model_name", pyStem(pyName(filename)), marker);
                }
            }
            representedPortable.insert(portable);
        }
    }

    if (const Json *portableLegacy =
            py::get(settings, ss(osPathKey(QStringLiteral("performance_tuning_results_portable_by_performance"))));
        isDict(portableLegacy)) {
        for (auto m = portableLegacy->begin(); m != portableLegacy->end(); ++m) {
            const QString portable = qq(m.key());
            if (representedPortable.contains(portable) || !m.value().is_object())
                continue;
            const qsizetype bar = portable.lastIndexOf(QLatin1Char('|'));
            const QString filename = bar >= 0 ? portable.left(bar) : QString();
            for (auto g = m.value().begin(); g != m.value().end(); ++g) {
                const QString target = normalisePerformanceTarget(qq(g.key()));
                if (target.isEmpty() || !g.value().is_object())
                    continue;
                const QString testType = legacyType(g.value());
                const QString marker = tupleKey(QStringLiteral("portable:") + portable, testType, target);
                if (seen.contains(marker))
                    continue;
                addPlain(g.value(), portable, testType, target, "model_name", pyStem(pyName(filename)), marker);
            }
        }
    }
    return grouped;
}

bool savePerformanceTuningResult(const QString &modelName, const QString &modelPath, const Json &result,
                                 const Json &snapshot, const QString &performanceTarget, const QString &benchmarkType,
                                 const QString &drafterKey, const QString &benchmarkBackend)
{
    Guard g(&lock());
    const QString key = favoriteModelKey(modelPath);
    if (modelName.isEmpty() || key.isEmpty() || !result.is_object() || !validExpertSnapshot(snapshot))
        return false;
    Json settings = loadSettings();
    const QString target =
        normalisePerformanceTarget(!performanceTarget.isEmpty() ? performanceTarget : pyStrGet(result, "performance_target"));
    QString testType = normaliseBenchmarkType(!benchmarkType.isEmpty() ? benchmarkType : pyStrGet(result, "benchmark_type"));
    if (testType.isEmpty())
        testType = QStringLiteral("custom");
    Json historyRecord = result;
    setDefault(historyRecord, "benchmark_type", ss(testType));
    const QString profileDrafter =
        normaliseDrafterKey(!drafterKey.isEmpty() ? drafterKey : strOrEmpty(py::get(result, "drafter_key")));
    setDefault(historyRecord, "drafter_key", ss(profileDrafter));
    const QString backend = normalisePerformanceBackend(
        !benchmarkBackend.isEmpty() ? benchmarkBackend : strOrEmpty(py::get(result, "benchmark_backend")));
    const QString profileSlot = performanceProfileSlot(backend);
    const QString storageDrafter = backendDrafterProfileKey(profileDrafter, backend);
    QString runtimeKey = strOrEmpty(py::get(result, "runtime_key")).trimmed();
    if (const Json *ws = py::get(result, "workload_signature"); runtimeKey.isEmpty() && isDict(ws))
        runtimeKey = strOrEmpty(py::get(*ws, "runtime_key")).trimmed();
    const QString runtimeStorageDrafter = backendDrafterProfileKey(profileDrafter, backend, runtimeKey);
    Json resultToSave = result;
    Json snapshotToSave = snapshot;
    if (!backend.isEmpty()) {
        historyRecord["benchmark_backend"] = ss(backend);
        resultToSave["benchmark_backend"] = ss(backend);
        snapshotToSave["benchmark_backend"] = ss(backend);
    }
    QStringList evidenceDrafters{storageDrafter};
    if (runtimeStorageDrafter != storageDrafter)
        evidenceDrafters << runtimeStorageDrafter;

    if (!target.isEmpty()) {
        // Capture/migrate the pre-benchmark bank before the legacy mirrors
        // below receive the new measured snapshot.
        std::optional<Json> read = readProfileBank(settings, modelPath, target);
        Json bank = read ? *read : legacyProfileBank(settings, modelName, modelPath, target);
        if (!bank.contains("snapshots") || !bank["snapshots"].is_object())
            bank["snapshots"] = Json::object();
        const Json *perDrafterRaw = py::get(bank["snapshots"], ss(profileSlot));
        Json perDrafter = isDict(perDrafterRaw) ? *perDrafterRaw : Json::object();
        const Json *existing = py::get(perDrafter, ss(profileDrafter));
        const bool existingIsValidated = existing != nullptr && existing->is_object() && validExpertSnapshot(*existing)
                                         && strOrEmpty(py::get(*existing, "confidence")).toLower()
                                                != QLatin1String("provisional");
        // A Quick pass is provisional and never replaces a validated snapshot.
        const bool promote = !(testType == QLatin1String("fast") && existingIsValidated);
        historyRecord["profile_promoted"] = promote;
        if (promote) {
            setTargetValue(settings, osPathKey(QStringLiteral("performance_tuning_results_by_performance")), key, target,
                           resultToSave);
            setTargetValue(settings, osPathKey(QStringLiteral("expert_overrides_by_performance")), key, target,
                           snapshotToSave);
        }
        setBenchmarkResultValue(settings, osPathKey(QStringLiteral("performance_run_results_by_test")), key, testType,
                                target, historyRecord);
        for (const QString &d : evidenceDrafters)
            setDrafterBenchmarkResultValue(settings, osPathKey(QStringLiteral("performance_run_results_by_drafter")), key,
                                           testType, target, d, historyRecord);
        const QString portable = portableKeyFor(modelPath, py::get(result, "model_size"));
        if (!portable.isEmpty()) {
            if (promote) {
                setTargetValue(settings, osPathKey(QStringLiteral("performance_tuning_results_portable_by_performance")),
                               portable, target, resultToSave);
                setTargetValue(settings, osPathKey(QStringLiteral("expert_overrides_portable_by_performance")), portable,
                               target, snapshotToSave);
            }
            setBenchmarkResultValue(settings, osPathKey(QStringLiteral("performance_run_results_portable_by_test")),
                                    portable, testType, target, historyRecord);
            for (const QString &d : evidenceDrafters)
                setDrafterBenchmarkResultValue(settings,
                                               osPathKey(QStringLiteral("performance_run_results_portable_by_drafter")),
                                               portable, testType, target, d, historyRecord);
        }
        if (promote) {
            // The measured snapshot belongs to the immutable Perform slot.
            perDrafter[ss(profileDrafter)] = snapshotToSave;
            bank["snapshots"][ss(profileSlot)] = perDrafter;
            bank["selected"] = ss(profileSlot);
            if (!bank.contains("selected_by_drafter") || !bank["selected_by_drafter"].is_object())
                bank["selected_by_drafter"] = Json::object();
            bank["selected_by_drafter"][ss(storageDrafter)] = ss(profileSlot);
            writeProfileBank(settings, modelPath, target, bank);
        }
    } else {
        setDictEntry(settings, osPathKey(QStringLiteral("performance_tuning_results")), key, result);
        setDictEntry(settings, osPathKey(QStringLiteral("expert_overrides_by_path")), key, snapshot);
    }
    return saveSettings(settings);
}

bool savePerformanceFailureResult(const QString &modelPath, const Json &record, const QString &performanceTarget,
                                  const QString &benchmarkType, const QString &drafterKey,
                                  const QString &benchmarkBackend)
{
    Guard g(&lock());
    const QString key = favoriteModelKey(modelPath);
    const QString target = normalisePerformanceTarget(performanceTarget);
    QString testType = normaliseBenchmarkType(benchmarkType);
    if (testType.isEmpty())
        testType = QStringLiteral("custom");
    if (key.isEmpty() || target.isEmpty() || !record.is_object())
        return false;
    const QString backend = normalisePerformanceBackend(
        !benchmarkBackend.isEmpty() ? benchmarkBackend : strOrEmpty(py::get(record, "benchmark_backend")));
    const QString plain = normaliseDrafterKey(drafterKey);
    const QString runtimeKey = strOrEmpty(py::get(record, "runtime_key")).trimmed();
    const QString storageDrafter = backendDrafterProfileKey(plain, backend, runtimeKey);
    Json failure = record;
    failure["status"] = "failed";
    failure["performance_target"] = ss(target);
    failure["benchmark_type"] = ss(testType);
    failure["drafter_key"] = ss(plain);
    if (!backend.isEmpty())
        failure["benchmark_backend"] = ss(backend);
    Json settings = loadSettings();
    setDrafterBenchmarkResultValue(settings, osPathKey(QStringLiteral("performance_run_results_by_drafter")), key,
                                   testType, target, storageDrafter, failure);
    const QString portable = portableKeyFor(modelPath, py::get(failure, "model_size"));
    if (!portable.isEmpty())
        setDrafterBenchmarkResultValue(settings, osPathKey(QStringLiteral("performance_run_results_portable_by_drafter")),
                                       portable, testType, target, storageDrafter, failure);
    return saveSettings(settings);
}

std::pair<bool, int> clearPerformanceCampaignData(const QList<CampaignModel> &models,
                                                  const QStringList &performanceTargets)
{
    Guard g(&lock());
    QStringList targets;
    for (const QString &value : performanceTargets) {
        const QString t = normalisePerformanceTarget(value);
        if (!t.isEmpty() && !targets.contains(t))
            targets << t;
    }
    if (models.isEmpty() || targets.isEmpty())
        return {false, 0};
    QSet<QString> exactIdentities;
    QSet<QString> portableIdentities;
    QSet<QString> modelNames;
    for (const CampaignModel &m : models) {
        const QString exact = favoriteModelKey(m.path);
        if (!exact.isEmpty())
            exactIdentities.insert(exact);
        for (const QString &portable : {portableModelKey(m.path, m.size), portableModelKey(m.path)})
            if (!portable.isEmpty())
                portableIdentities.insert(portable);
        if (!m.name.isEmpty())
            modelNames.insert(m.name);
    }
    Json settings = loadSettings();
    int removed = 0;

    auto removeBenchmarkTargets = [&](const QString &storageKey, const QSet<QString> &identities) {
        Json *outer = settings.contains(ss(storageKey)) ? &settings[ss(storageKey)] : nullptr;
        if (outer == nullptr || !outer->is_object())
            return;
        for (const QString &identity : identities) {
            if (!outer->contains(ss(identity)) || !(*outer)[ss(identity)].is_object())
                continue;
            Json &perModel = (*outer)[ss(identity)];
            QList<std::string> testTypes;
            for (auto it = perModel.begin(); it != perModel.end(); ++it)
                testTypes << it.key();
            for (const std::string &testType : testTypes) {
                Json &perTest = perModel[testType];
                if (!perTest.is_object())
                    continue;
                for (const QString &target : targets)
                    if (perTest.contains(ss(target))) {
                        perTest.erase(ss(target));
                        ++removed;
                    }
                if (perTest.empty())
                    perModel.erase(testType);
            }
            if (perModel.empty())
                outer->erase(ss(identity));
        }
    };
    removeBenchmarkTargets(osPathKey(QStringLiteral("performance_run_results_by_test")), exactIdentities);
    removeBenchmarkTargets(osPathKey(QStringLiteral("performance_run_results_by_drafter")), exactIdentities);
    removeBenchmarkTargets(osPathKey(QStringLiteral("performance_run_results_portable_by_test")), portableIdentities);
    removeBenchmarkTargets(osPathKey(QStringLiteral("performance_run_results_portable_by_drafter")), portableIdentities);

    auto removeTargetValues = [&](const QString &storageKey, const QSet<QString> &identities, bool measuredOnly) {
        Json *outer = settings.contains(ss(storageKey)) ? &settings[ss(storageKey)] : nullptr;
        if (outer == nullptr || !outer->is_object())
            return;
        for (const QString &identity : identities) {
            if (!outer->contains(ss(identity)) || !(*outer)[ss(identity)].is_object())
                continue;
            Json &perModel = (*outer)[ss(identity)];
            for (const QString &target : targets) {
                const Json *value = py::get(perModel, ss(target));
                if (measuredOnly && value != nullptr && value->is_object()) {
                    const QString source = strOrEmpty(py::get(*value, "source")).toLower();
                    if (!source.startsWith(QLatin1String("measured-")))
                        continue;
                }
                if (perModel.contains(ss(target))) {
                    perModel.erase(ss(target));
                    ++removed;
                }
            }
            if (perModel.empty())
                outer->erase(ss(identity));
        }
    };
    removeTargetValues(osPathKey(QStringLiteral("performance_tuning_results_by_performance")), exactIdentities, false);
    removeTargetValues(osPathKey(QStringLiteral("performance_tuning_results_portable_by_performance")),
                       portableIdentities, false);
    removeTargetValues(osPathKey(QStringLiteral("expert_overrides_by_performance")), exactIdentities, true);
    removeTargetValues(osPathKey(QStringLiteral("expert_overrides_portable_by_performance")), portableIdentities, true);
    removeTargetValues(QStringLiteral("expert_overrides_by_name_by_performance"), modelNames, true);

    auto clearProfileBanks = [&](const QString &storageKey, const QSet<QString> &identities) {
        Json *outer = settings.contains(ss(storageKey)) ? &settings[ss(storageKey)] : nullptr;
        if (outer == nullptr || !outer->is_object())
            return;
        for (const QString &identity : identities) {
            if (!outer->contains(ss(identity)) || !(*outer)[ss(identity)].is_object())
                continue;
            Json &perModel = (*outer)[ss(identity)];
            for (const QString &target : targets) {
                const Json *rawBank = py::get(perModel, ss(target));
                if (!isDict(rawBank))
                    continue;
                Json bank = normaliseProfileBank(*rawBank);
                Json &snapshots = bank["snapshots"];
                QList<std::string> slotNames;
                for (auto it = snapshots.begin(); it != snapshots.end(); ++it)
                    slotNames << it.key();
                for (const std::string &slot : slotNames) {
                    if (!isPerformProfileSlot(qq(slot)))
                        continue;
                    if (snapshots[slot].is_object())
                        removed += int(snapshots[slot].size());
                    snapshots.erase(slot);
                }
                if (!snapshots.contains(ss(kProfilePerform)))
                    snapshots[ss(kProfilePerform)] = Json::object();
                if (isPerformProfileSlot(strOrEmpty(py::get(bank, "selected"))))
                    bank["selected"] = ss(kProfileAuto);
                if (bank["selected_by_drafter"].is_object())
                    for (auto it = bank["selected_by_drafter"].begin(); it != bank["selected_by_drafter"].end(); ++it)
                        if (isPerformProfileSlot(qq(py::strOrEmpty(it.value()))))
                            it.value() = ss(kProfileAuto);
                perModel[ss(target)] = bank;
            }
        }
    };
    clearProfileBanks(osPathKey(QStringLiteral("setting_profile_banks")), exactIdentities);
    clearProfileBanks(osPathKey(QStringLiteral("setting_profile_banks_portable")), portableIdentities);

    // Remove pre-profile-bank fallbacks so a cancelled rerun cannot resurrect
    // them after the scoped records above were cleared.
    for (const QString &storageKey :
         {osPathKey(QStringLiteral("performance_tuning_results")), osPathKey(QStringLiteral("expert_overrides_by_path"))}) {
        Json *outer = settings.contains(ss(storageKey)) ? &settings[ss(storageKey)] : nullptr;
        if (outer == nullptr || !outer->is_object())
            continue;
        const bool experts = storageKey.contains(QLatin1String("expert_overrides_by_path"));
        for (const QString &identity : exactIdentities) {
            const Json *value = py::get(*outer, ss(identity));
            if (experts && value != nullptr && value->is_object()) {
                const QString source = strOrEmpty(py::get(*value, "source")).toLower();
                if (!source.isEmpty() && !source.startsWith(QLatin1String("measured-")))
                    continue;
            }
            if (outer->contains(ss(identity))) {
                outer->erase(ss(identity));
                ++removed;
            }
        }
    }
    if (!saveSettings(settings))
        return {false, 0};
    return {true, removed};
}

} // namespace autotuner::settings
