#pragma once
// Small helpers shared by the two translation units of the advanced
// optimization (OptimizerModel.cpp, Optimizer.cpp). Not a public interface.

#include "core/PyCompat.h"

#include <QCryptographicHash>
#include <QList>
#include <QString>
#include <QStringList>

#include <algorithm>
#include <optional>

namespace autotuner::tuning::opt::detail {

inline QString qs(const std::string &s)
{
    return QString::fromStdString(s);
}

inline double median(QList<double> v)
{
    if (v.isEmpty())
        return 0.0;
    std::sort(v.begin(), v.end());
    const qsizetype n = v.size();
    return n % 2 ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2.0;
}

inline QString sha(const QByteArray &bytes)
{
    return QString::fromLatin1(QCryptographicHash::hash(bytes, QCryptographicHash::Sha256).toHex());
}

inline Json optNum(const std::optional<double> &v)
{
    return v ? Json(*v) : Json(nullptr);
}

inline Json strings(const QStringList &l)
{
    Json a = Json::array();
    for (const QString &s : l)
        a.push_back(s.toStdString());
    return a;
}

inline QString str(const Json &o, const char *key, const QString &dflt = {})
{
    const Json *v = o.is_object() ? py::get(o, key) : nullptr;
    return v != nullptr && v->is_string() ? qs(v->get<std::string>()) : dflt;
}

inline std::optional<double> optNumOf(const Json &o, const char *key)
{
    const Json *v = o.is_object() ? py::get(o, key) : nullptr;
    return v != nullptr && v->is_number() ? std::optional<double>(v->get<double>()) : std::nullopt;
}

inline double num(const Json &o, const char *key, double dflt = 0.0)
{
    return optNumOf(o, key).value_or(dflt);
}

} // namespace autotuner::tuning::opt::detail
