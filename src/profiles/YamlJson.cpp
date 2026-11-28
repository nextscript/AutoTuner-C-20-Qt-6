#include "profiles/YamlJson.h"

#include <yaml-cpp/yaml.h>

#include <QRegularExpression>

#include <cmath>
#include <limits>

namespace autotuner::profiles {

namespace {

const QRegularExpression &boolRe()
{
    static const QRegularExpression re(
        QStringLiteral("^(?:yes|Yes|YES|no|No|NO|true|True|TRUE|false|False|FALSE|on|On|ON|off|Off|OFF)$"));
    return re;
}

const QRegularExpression &intRe()
{
    static const QRegularExpression re(QStringLiteral("^(?:[-+]?0b[0-1_]+"
                                                      "|[-+]?0[0-7_]+"
                                                      "|[-+]?(?:0|[1-9][0-9_]*)"
                                                      "|[-+]?0x[0-9a-fA-F_]+"
                                                      "|[-+]?[1-9][0-9_]*(?::[0-5]?[0-9])+)$"));
    return re;
}

const QRegularExpression &floatRe()
{
    static const QRegularExpression re(QStringLiteral("^(?:[-+]?(?:[0-9][0-9_]*)\\.[0-9_]*(?:[eE][-+][0-9]+)?"
                                                      "|\\.[0-9][0-9_]*(?:[eE][-+][0-9]+)?"
                                                      "|[-+]?[0-9][0-9_]*(?::[0-5]?[0-9])+\\.[0-9_]*"
                                                      "|[-+]?\\.(?:inf|Inf|INF)"
                                                      "|\\.(?:nan|NaN|NAN))$"));
    return re;
}

const QRegularExpression &nullRe()
{
    static const QRegularExpression re(QStringLiteral("^(?:~|null|Null|NULL|)$"));
    return re;
}

// PyYAML SafeConstructor.construct_yaml_int
Json constructInt(std::string v)
{
    std::erase(v, '_');
    long long sign = 1;
    if (!v.empty() && (v[0] == '-' || v[0] == '+')) {
        if (v[0] == '-')
            sign = -1;
        v.erase(0, 1);
    }
    if (v == "0")
        return Json(0);
    auto parse = [&](const std::string &digits, int base) -> Json {
        bool ok = false;
        const qlonglong n = QString::fromStdString(digits).toLongLong(&ok, base);
        if (!ok)
            return Json(sign * (long long)std::numeric_limits<long long>::max());
        return Json(sign * n);
    };
    if (v.rfind("0b", 0) == 0)
        return parse(v.substr(2), 2);
    if (v.rfind("0x", 0) == 0)
        return parse(v.substr(2), 16);
    if (v[0] == '0')
        return parse(v.substr(1), 8);
    if (v.find(':') != std::string::npos) {
        long long base = 1;
        long long value = 0;
        QStringList parts = QString::fromStdString(v).split(QLatin1Char(':'));
        for (qsizetype i = parts.size() - 1; i >= 0; --i) {
            value += parts[i].toLongLong() * base;
            base *= 60;
        }
        return Json(sign * value);
    }
    return parse(v, 10);
}

// PyYAML SafeConstructor.construct_yaml_float
Json constructFloat(std::string v)
{
    std::erase(v, '_');
    std::string lowered = py::lower(v);
    double sign = 1.0;
    if (!lowered.empty() && (lowered[0] == '-' || lowered[0] == '+')) {
        if (lowered[0] == '-')
            sign = -1.0;
        lowered.erase(0, 1);
    }
    if (lowered == ".inf")
        return Json(sign * std::numeric_limits<double>::infinity());
    if (lowered == ".nan")
        return Json(std::numeric_limits<double>::quiet_NaN());
    if (lowered.find(':') != std::string::npos) {
        QStringList parts = QString::fromStdString(lowered).split(QLatin1Char(':'));
        double base = 1.0;
        double value = 0.0;
        for (qsizetype i = parts.size() - 1; i >= 0; --i) {
            value += parts[i].toDouble() * base;
            base *= 60.0;
        }
        return Json(sign * value);
    }
    return Json(sign * QString::fromStdString(lowered).toDouble());
}

Json convert(const YAML::Node &node, int depth)
{
    if (depth > 200)
        throw YAML::Exception(YAML::Mark::null_mark(), "YAML nesting too deep");
    switch (node.Type()) {
    case YAML::NodeType::Undefined:
    case YAML::NodeType::Null:
        return Json(nullptr);
    case YAML::NodeType::Scalar: {
        const std::string &tag = node.Tag();
        const std::string &value = node.Scalar();
        if (tag == "!" || tag == "tag:yaml.org,2002:str")
            return Json(value);
        if (tag == "tag:yaml.org,2002:int")
            return constructInt(value);
        if (tag == "tag:yaml.org,2002:float")
            return constructFloat(value);
        if (tag == "tag:yaml.org,2002:bool")
            return resolvePlainScalar(value);
        return resolvePlainScalar(value);
    }
    case YAML::NodeType::Sequence: {
        Json arr = Json::array();
        for (const auto &child : node)
            arr.push_back(convert(child, depth + 1));
        return arr;
    }
    case YAML::NodeType::Map: {
        Json obj = Json::object();
        for (const auto &kv : node) {
            // PyYAML allows non-string keys; AutoTuner only ever uses string
            // keys, and str() of a scalar key is its literal text.
            const Json key = convert(kv.first, depth + 1);
            const std::string k = key.is_string() ? key.get<std::string>() : py::str(key);
            obj[k] = convert(kv.second, depth + 1);
        }
        return obj;
    }
    }
    return Json(nullptr);
}

} // namespace

Json resolvePlainScalar(const std::string &value)
{
    const QString q = QString::fromStdString(value);
    if (nullRe().match(q).hasMatch())
        return Json(nullptr);
    if (boolRe().match(q).hasMatch()) {
        const std::string l = py::lower(value);
        return Json(l == "yes" || l == "true" || l == "on");
    }
    if (intRe().match(q).hasMatch())
        return constructInt(value);
    if (floatRe().match(q).hasMatch())
        return constructFloat(value);
    return Json(value);
}

std::optional<Json> parseYaml(const std::string &text, std::string *error)
{
    try {
        const YAML::Node root = YAML::Load(text);
        return convert(root, 0);
    } catch (const YAML::Exception &e) {
        if (error)
            *error = e.what();
        return std::nullopt;
    }
}

} // namespace autotuner::profiles
