#include "gguf/LoraAdapters.h"

#include <QDir>
#include <QFileInfo>

#include <algorithm>
#include <cmath>

namespace autotuner::gguf {

namespace {

double round4(double v)
{
    return std::round(v * 10000.0) / 10000.0;
}

// File name of a path reported by a server on any platform.
QString baseName(const QString &path)
{
    return path.mid(std::max(path.lastIndexOf(QLatin1Char('/')), path.lastIndexOf(QLatin1Char('\\'))) + 1);
}

QString stemOf(const QString &fileName)
{
    const qsizetype dot = fileName.lastIndexOf(QLatin1Char('.'));
    return dot > 0 ? fileName.left(dot) : fileName;
}

QString scaleText(double v)
{
    return QString::number(v, 'g', 6);
}

Json liveEntry(long long id, const QString &path, double scale)
{
    const QString fallback = QStringLiteral("adapter-%1").arg(id);
    const QString file = path.isEmpty() ? fallback : baseName(path);
    return Json{{"id", id},
                {"path", path.toStdString()},
                {"filename", file.toStdString()},
                {"name", (path.isEmpty() ? fallback : stemOf(file)).toStdString()},
                {"scale", round4(scale)},
                {"active", std::abs(scale) > 1e-9}};
}

} // namespace

void applyLoraSelection(ModelEntry &entry, const Json &selection)
{
    entry.loraAdapters.clear();
    entry.loraInitWithoutApply = false;
    if (!selection.is_object())
        return;
    const QDir modelDir = QFileInfo(entry.path).dir();
    if (const Json *adapters = py::get(selection, "adapters"); adapters != nullptr && adapters->is_array()) {
        for (const Json &item : *adapters) {
            const Json *p = item.is_object() ? py::get(item, "path") : nullptr;
            QString path = p ? QDir::fromNativeSeparators(QString::fromStdString(py::strOrEmpty(*p)).trimmed()) : QString();
            if (path.isEmpty())
                continue;
            if (QDir::isRelativePath(path)) {
                const QString wanted = baseName(path);
                const auto known = std::find_if(entry.folderLoras.begin(), entry.folderLoras.end(), [&](const QString &f) {
                    return baseName(f).compare(wanted, Qt::CaseInsensitive) == 0;
                });
                path = known != entry.folderLoras.end() ? *known : modelDir.filePath(path);
            }
            LoraAdapterSpec spec;
            spec.path = path;
            if (const Json *s = py::get(item, "scale"))
                spec.scale = py::toFloat(*s).value_or(1.0);
            if (const Json *e = py::get(item, "enabled"))
                spec.enabled = py::truthy(*e);
            entry.loraAdapters << spec;
        }
    }
    if (const Json *init = py::get(selection, "init_without_apply"))
        entry.loraInitWithoutApply = py::truthy(*init);
}

Json loraSelectionJson(const ModelEntry &entry)
{
    Json out = Json::array();
    for (const LoraAdapterSpec &a : entry.loraAdapters)
        out.push_back(Json{{"path", QDir::toNativeSeparators(a.path).toStdString()},
                           {"scale", round4(a.scale)},
                           {"enabled", a.enabled}});
    return out;
}

QStringList missingLoraFiles(const ModelEntry &entry)
{
    QStringList missing;
    for (const LoraAdapterSpec &a : entry.loraAdapters)
        if (!QFileInfo(a.path).isFile())
            missing << QDir::toNativeSeparators(a.path);
    return missing;
}

Json configuredLoras(const ModelEntry &entry)
{
    Json out = Json::array();
    for (qsizetype i = 0; i < entry.loraAdapters.size(); ++i) {
        const LoraAdapterSpec &a = entry.loraAdapters[i];
        out.push_back(liveEntry(i, QDir::toNativeSeparators(a.path), entry.loraInitWithoutApply ? 0.0 : a.effectiveScale()));
    }
    return out;
}

Json normaliseLiveLoras(const Json &raw)
{
    Json out = Json::array();
    if (!raw.is_array())
        return out;
    for (size_t i = 0; i < raw.size(); ++i) {
        const Json &item = raw[i];
        if (!item.is_object())
            continue;
        const Json *id = py::get(item, "id");
        const Json *path = py::get(item, "path");
        const Json *scale = py::get(item, "scale");
        double value = scale ? py::toFloat(*scale).value_or(0.0) : 0.0;
        if (!std::isfinite(value))
            value = 0.0;
        out.push_back(liveEntry(id ? py::toInt(*id).value_or(static_cast<long long>(i)) : static_cast<long long>(i),
                                path ? QString::fromStdString(py::strOrEmpty(*path)) : QString(), value));
    }
    return out;
}

int activeLoraCount(const Json &adapters)
{
    if (!adapters.is_array())
        return 0;
    return int(std::count_if(adapters.begin(), adapters.end(),
                             [](const Json &a) { return a.is_object() && a.contains("active") && py::truthy(a["active"]); }));
}

QString loraSummaryText(const ModelEntry &entry)
{
    const auto &specs = entry.loraAdapters;
    if (specs.isEmpty())
        return entry.loraCandidates.isEmpty() ? QStringLiteral("None")
                                              : QStringLiteral("None (%1 compatible)").arg(entry.loraCandidates.size());
    if (entry.loraInitWithoutApply)
        return QStringLiteral("%1 preloaded (hot-swap, scale 0.0)").arg(specs.size());
    QList<LoraAdapterSpec> active;
    std::copy_if(specs.begin(), specs.end(), std::back_inserter(active), [](const auto &s) { return s.isActive(); });
    if (active.isEmpty())
        return QStringLiteral("%1 preloaded (0 active, hot-swap ready)").arg(specs.size());
    if (specs.size() == 1)
        return QStringLiteral("%1 @ %2").arg(baseName(active.first().path), QString::number(active.first().scale, 'f', 2));
    QStringList names;
    for (const auto &s : active.mid(0, 2))
        names << stemOf(baseName(s.path)) + QLatin1Char('@') + scaleText(s.scale);
    QString text = names.join(QStringLiteral(", "));
    if (active.size() > 2)
        text += QStringLiteral(" +%1").arg(active.size() - 2);
    return QString::fromUtf8("%1 loaded · %2 active (%3)").arg(specs.size()).arg(active.size()).arg(text);
}

} // namespace autotuner::gguf
