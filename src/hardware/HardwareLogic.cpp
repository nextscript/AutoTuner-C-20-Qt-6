#include "hardware/HardwareLogic.h"

#include <QRegularExpression>

#include <algorithm>

namespace autotuner::hardware {

namespace {

using RE = QRegularExpression;
constexpr auto CI = QRegularExpression::CaseInsensitiveOption;

QString collapseWs(QString s)
{
    static const RE ws(QStringLiteral("\\s+"));
    s.replace(ws, QStringLiteral(" "));
    return s;
}

bool hasDigit(const QString &s)
{
    for (const QChar c : s)
        if (c.isDigit())
            return true;
    return false;
}

std::optional<int> parseHex(const QString &s)
{
    bool ok = false;
    const int v = s.toInt(&ok, 16);
    return ok ? std::optional<int>(v) : std::nullopt;
}

// Python int(str) for nvidia-smi fields.
std::optional<long long> pyIntText(const QString &s)
{
    return py::toInt(Json(py::s(s)));
}

std::optional<double> pyFloatText(const QString &s)
{
    return py::toFloat(Json(py::s(s)));
}

// Ordered dict with Python overwrite-in-place semantics.
template <typename V> class OrderedMap {
public:
    void set(const QString &key, const V &value)
    {
        if (auto it = m_index.constFind(key); it != m_index.constEnd()) {
            m_items[*it].second = value;
            return;
        }
        m_index.insert(key, m_items.size());
        m_items.append({key, value});
    }
    const QList<std::pair<QString, V>> &items() const { return m_items; }

private:
    QList<std::pair<QString, V>> m_items;
    QHash<QString, qsizetype> m_index;
};

} // namespace

// ---------------------------------------------------------------------------
// Types

Json GpuInfo::toJson() const
{
    Json j = Json::object();
    j["index"] = index;
    j["name"] = py::s(name);
    j["vendor"] = py::s(vendor);
    j["total_vram_mb"] = totalVramMb;
    j["free_vram_mb"] = freeVramMb;
    j["gpu_util_percent"] = gpuUtilPercent;
    j["hip_index"] = hipIndex ? Json(*hipIndex) : Json(nullptr);
    j["pci_device_id"] = pciDeviceId ? Json(*pciDeviceId) : Json(nullptr);
    j["runtime_backend"] = runtimeBackend ? Json(py::s(*runtimeBackend)) : Json(nullptr);
    j["runtime_device"] = runtimeDevice ? Json(py::s(*runtimeDevice)) : Json(nullptr);
    j["unified_memory"] = unifiedMemory;
    j["is_integrated"] = isIntegrated ? Json(*isIntegrated) : Json(nullptr);
    return j;
}

GpuInfo GpuInfo::fromJson(const Json &j)
{
    GpuInfo g;
    g.index = j.value("index", 0);
    g.name = py::q(j.value("name", std::string()));
    g.vendor = py::q(j.value("vendor", std::string("unknown")));
    g.totalVramMb = j.value("total_vram_mb", 0LL);
    g.freeVramMb = j.value("free_vram_mb", 0LL);
    g.gpuUtilPercent = j.value("gpu_util_percent", 0.0);
    if (j.contains("hip_index") && !j["hip_index"].is_null())
        g.hipIndex = j["hip_index"].get<int>();
    if (j.contains("pci_device_id") && !j["pci_device_id"].is_null())
        g.pciDeviceId = j["pci_device_id"].get<int>();
    if (j.contains("runtime_backend") && !j["runtime_backend"].is_null())
        g.runtimeBackend = py::q(j["runtime_backend"].get<std::string>());
    if (j.contains("runtime_device") && !j["runtime_device"].is_null())
        g.runtimeDevice = py::q(j["runtime_device"].get<std::string>());
    g.unifiedMemory = j.value("unified_memory", false);
    if (j.contains("is_integrated") && !j["is_integrated"].is_null())
        g.isIntegrated = j["is_integrated"].get<bool>();
    return g;
}

double SystemInfo::totalVramGb() const
{
    double s = 0;
    for (const auto &g : gpus)
        s += g.totalVramGb();
    return s;
}

double SystemInfo::freeVramGb() const
{
    double s = 0;
    for (const auto &g : gpus)
        s += g.freeVramGb();
    return s;
}

QString SystemInfo::primaryVendor() const
{
    if (gpus.isEmpty())
        return QStringLiteral("cpu");
    // max() returns the first maximal element.
    const GpuInfo *best = &gpus.first();
    for (const auto &g : gpus)
        if (g.totalVramMb > best->totalVramMb)
            best = &g;
    return best->vendor;
}

bool SystemInfo::hasUnifiedMemory() const
{
    return !gpus.isEmpty() && std::all_of(gpus.begin(), gpus.end(), [](const GpuInfo &g) { return g.unifiedMemory; });
}

QStringList SystemInfo::runtimeBackends() const
{
    QStringList out;
    for (const auto &g : gpus)
        if (g.runtimeBackend && !g.runtimeBackend->isEmpty() && !out.contains(*g.runtimeBackend))
            out << *g.runtimeBackend;
    return out;
}

Json SystemInfo::toJson() const
{
    Json j = Json::object();
    j["os_name"] = py::s(osName);
    j["cpu_name"] = py::s(cpuName);
    j["cpu_cores_physical"] = cpuCoresPhysical;
    j["cpu_cores_logical"] = cpuCoresLogical;
    j["total_ram_gb"] = totalRamGb;
    j["free_ram_gb"] = freeRamGb;
    Json g = Json::array();
    for (const auto &x : gpus)
        g.push_back(x.toJson());
    j["gpus"] = g;
    Json ig = Json::array();
    for (const auto &x : ignoredGpus)
        ig.push_back(x.toJson());
    j["ignored_gpus"] = ig;
    return j;
}

// ---------------------------------------------------------------------------
// Classification and matching

QString vendorFromName(const QString &name)
{
    const QString n = name.toLower();
    auto any = [&](std::initializer_list<const char *> needles) {
        for (const char *s : needles)
            if (n.contains(QLatin1String(s)))
                return true;
        return false;
    };
    if (any({"nvidia", "geforce", "rtx", "gtx", "quadro", "tesla"}))
        return QStringLiteral("nvidia");
    if (any({"amd", "radeon", "rx ", "rdna"}))
        return QStringLiteral("amd");
    if (any({"intel", "arc"}))
        return QStringLiteral("intel");
    if (any({"qualcomm", "adreno"}))
        return QStringLiteral("qualcomm");
    return QStringLiteral("unknown");
}

std::optional<bool> inferIntegratedGpu(const QString &name, const QString &vendor, long long totalVramMb,
                                       const QString &pciSlot)
{
    const QString n = name.toLower();
    if (vendor == QLatin1String("apple"))
        return true;
    if (vendor == QLatin1String("qualcomm") || n.contains(QLatin1String("adreno")) || n.contains(QLatin1String("tegra")))
        return true;
    const QString slot = pciSlot.toLower();
    if (vendor == QLatin1String("amd")) {
        static const RE discrete(QStringLiteral("\\b(?:radeon\\s+)?(?:rx\\s+\\d{3,4}|pro\\s+w\\d+|ai\\s+pro|instinct)\\b"));
        if (discrete.match(n).hasMatch())
            return false;
        static const RE apu1(QStringLiteral("\\bradeon(?:\\(tm\\))?\\s+(?:\\d{3,4}[ms]|80[56]0s)\\b"));
        static const RE apu2(QStringLiteral("\\bradeon\\s+(?:rx\\s+)?vega\\s+\\d+\\b"));
        const QString stripped = n.trimmed();
        if (n.contains(QLatin1String("radeon(tm) graphics")) || apu1.match(n).hasMatch() || apu2.match(n).hasMatch()
            || stripped == QLatin1String("amd radeon graphics") || stripped == QLatin1String("radeon graphics"))
            return true;
        return std::nullopt;
    }
    if (vendor != QLatin1String("intel"))
        return std::nullopt;
    static const RE igpuSlot(QStringLiteral("(?:^|:)00:02\\.0$"));
    if (igpuSlot.match(slot).hasMatch())
        return true;
    static const RE arcDiscrete(QStringLiteral("\\barc(?:\\(tm\\))?\\s+(?:pro\\s+)?[ab]\\d{2,4}m?\\b"));
    if (arcDiscrete.match(n).hasMatch())
        return false;
    static const RE arcModel(QStringLiteral("\\b[ab]\\d{2,4}m?\\b"));
    if (n.contains(QLatin1String("arc")) && n.contains(QLatin1String("graphics")) && !arcModel.match(n).hasMatch())
        return true;
    for (const char *token :
         {"uhd graphics", "hd graphics", "iris", "integrated", "built-in", "intel(r) graphics", "intel graphics"})
        if (n.contains(QLatin1String(token)))
            return true;
    if (totalVramMb >= 2048)
        return false;
    if (0 < totalVramMb && totalVramMb <= 1024)
        return true;
    return std::nullopt;
}

QSet<QString> gpuMatchTokens(const QString &name)
{
    static const QSet<QString> generic = {
        QStringLiteral("advanced"),  QStringLiteral("amd"),       QStringLiteral("ati"),       QStringLiteral("compatible"),
        QStringLiteral("controller"), QStringLiteral("corporation"), QStringLiteral("devices"), QStringLiteral("geforce"),
        QStringLiteral("graphics"),  QStringLiteral("gpu"),       QStringLiteral("inc"),       QStringLiteral("intel"),
        QStringLiteral("micro"),     QStringLiteral("navi"),      QStringLiteral("nvidia"),    QStringLiteral("processor"),
        QStringLiteral("radeon"),    QStringLiteral("series"),    QStringLiteral("the"),
    };
    static const RE tok(QStringLiteral("[a-z0-9]+"));
    QSet<QString> out;
    auto it = tok.globalMatch(name.toLower());
    while (it.hasNext()) {
        const QString t = it.next().captured(0);
        if (!generic.contains(t) && t.size() > 2)
            out.insert(t);
    }
    return out;
}

std::optional<int> bestGpuNameMatch(const QString &gpuName, const QStringList &candidates)
{
    const QString gpuLower = gpuName.toLower();
    for (int i = 0; i < candidates.size(); ++i) {
        const QString c = candidates[i].toLower();
        if (c.contains(gpuLower) || gpuLower.contains(c))
            return i;
    }
    const QSet<QString> gpuTokens = gpuMatchTokens(gpuName);
    if (gpuTokens.isEmpty())
        return std::nullopt;
    QSet<QString> gpuDigits;
    for (const QString &t : gpuTokens)
        if (hasDigit(t))
            gpuDigits.insert(t);
    std::optional<int> bestIdx;
    int bestScore = 0;
    for (int i = 0; i < candidates.size(); ++i) {
        const QSet<QString> candTokens = gpuMatchTokens(candidates[i]);
        const QSet<QString> overlap = gpuTokens & candTokens;
        if (overlap.isEmpty())
            continue;
        QSet<QString> candDigits;
        for (const QString &t : candTokens)
            if (hasDigit(t))
                candDigits.insert(t);
        if (!gpuDigits.isEmpty() && !candDigits.isEmpty() && !gpuDigits.intersects(candDigits))
            continue;
        const int score = int(overlap.size()) * 2 + int((gpuDigits & candDigits).size());
        if (score > bestScore) {
            bestScore = score;
            bestIdx = i;
        }
    }
    return bestScore > 0 ? bestIdx : std::nullopt;
}

std::pair<QList<GpuInfo>, QList<GpuInfo>> filterInferenceGpus(const QList<GpuInfo> &gpus)
{
    if (gpus.size() < 2)
        return {gpus, {}};
    QList<GpuInfo> measured, unmeasured;
    for (const auto &g : gpus)
        (g.totalVramMb > 0 ? measured : unmeasured).append(g);
    QList<GpuInfo> keptPool, ignored;
    if (!measured.isEmpty() && !unmeasured.isEmpty()) {
        keptPool = measured;
        ignored = unmeasured;
    } else {
        keptPool = gpus;
    }
    QList<GpuInfo> discrete, integrated;
    for (const auto &g : keptPool)
        (g.isIntegrated == std::optional<bool>(true) ? integrated : discrete).append(g);
    if (!discrete.isEmpty() && !integrated.isEmpty()) {
        ignored.append(integrated);
        keptPool = discrete;
    }
    if (keptPool.size() < 2)
        return {keptPool, ignored};
    QList<GpuInfo> sorted = keptPool;
    std::stable_sort(sorted.begin(), sorted.end(),
                     [](const GpuInfo &a, const GpuInfo &b) { return a.totalVramMb > b.totalVramMb; });
    const GpuInfo largest = sorted.first();
    QList<GpuInfo> used{largest};
    for (qsizetype i = 1; i < sorted.size(); ++i) {
        if (sorted[i].totalVramMb * 3 >= largest.totalVramMb)
            used.append(sorted[i]);
        else
            ignored.append(sorted[i]);
    }
    return {used, ignored};
}

QMap<int, LlamaDeviceTuple> mapGpusToLlamaDevices(const QList<GpuInfo> &gpus, const QList<LlamaDeviceTuple> &devices)
{
    QMap<int, LlamaDeviceTuple> mapping;
    if (gpus.isEmpty() || devices.isEmpty())
        return mapping;
    QSet<int> claimed;
    QStringList devNames;
    for (const auto &d : devices)
        devNames << d.name;
    QList<int> unmatched;
    for (int gi = 0; gi < gpus.size(); ++gi) {
        const auto idx = bestGpuNameMatch(gpus[gi].name, devNames);
        if (idx && !claimed.contains(devices[*idx].index)) {
            mapping.insert(gi, devices[*idx]);
            claimed.insert(devices[*idx].index);
        } else {
            unmatched << gi;
        }
    }
    QList<int> stillUnmatched;
    for (int gi : unmatched) {
        const auto &gpu = gpus[gi];
        if (gpu.totalVramMb <= 0) {
            stillUnmatched << gi;
            continue;
        }
        const long long tol = std::max<long long>(512, (long long)(double(gpu.totalVramMb) * 0.06));
        QList<LlamaDeviceTuple> cands;
        for (const auto &d : devices)
            if (!claimed.contains(d.index) && std::llabs(d.totalMb - gpu.totalVramMb) <= tol)
                cands << d;
        if (cands.size() == 1) {
            mapping.insert(gi, cands.first());
            claimed.insert(cands.first().index);
        } else {
            stillUnmatched << gi;
        }
    }
    if (stillUnmatched.size() == 1) {
        QList<LlamaDeviceTuple> leftover;
        for (const auto &d : devices)
            if (!claimed.contains(d.index))
                leftover << d;
        if (leftover.size() == 1)
            mapping.insert(stillUnmatched.first(), leftover.first());
    }
    return mapping;
}

// ---------------------------------------------------------------------------
// Parsers

QList<GpuInfo> parseNvidiaSmi(const QString &out)
{
    QList<GpuInfo> gpus;
    for (const QString &line : out.trimmed().split(QLatin1Char('\n'))) {
        QStringList parts = line.split(QLatin1Char(','));
        for (QString &p : parts)
            p = p.trimmed();
        if (parts.size() < 5)
            continue;
        QString utilText = parts[4];
        utilText.remove(QLatin1Char('%'));
        const double util = pyFloatText(utilText.trimmed()).value_or(0.0);
        const auto idx = pyIntText(parts[0]);
        const auto total = pyIntText(parts[2]);
        const auto freeMb = pyIntText(parts[3]);
        if (!idx || !total || !freeMb)
            continue;
        GpuInfo g;
        g.index = int(*idx);
        g.name = parts[1];
        g.vendor = QStringLiteral("nvidia");
        g.totalVramMb = *total;
        g.freeVramMb = *freeMb;
        g.gpuUtilPercent = util;
        g.isIntegrated = false;
        gpus << g;
    }
    return gpus;
}

QHash<QString, double> parseNvidiaSmiUtilization(const QString &out)
{
    QHash<QString, double> result;
    for (const QString &line : out.trimmed().split(QLatin1Char('\n'))) {
        QStringList parts = line.split(QLatin1Char(','));
        for (QString &p : parts)
            p = p.trimmed();
        if (parts.size() < 3)
            continue;
        QString t = parts[2];
        t.remove(QLatin1Char('%'));
        if (auto v = pyFloatText(t.trimmed()))
            result.insert(parts[1].toLower(), *v);
    }
    return result;
}

std::optional<QList<GpuInfo>> parseRocmSmiJson(const QString &out)
{
    const QByteArray bytes = out.toUtf8();
    Json data = Json::parse(bytes.constData(), bytes.constData() + bytes.size(), nullptr, false);
    if (data.is_discarded() || !data.is_object())
        return std::nullopt;
    static const RE cardRe(QStringLiteral("^card(\\d+)"), CI);
    QList<GpuInfo> gpus;
    for (auto it = data.begin(); it != data.end(); ++it) {
        const auto m = cardRe.match(py::q(it.key()));
        if (!m.hasMatch())
            continue;
        if (!it.value().is_object())
            return std::nullopt;
        const int idx = m.captured(1).toInt();
        const Json &info = it.value();
        long long totalB = 0, usedB = 0;
        double pct = 0.0;
        QString name;
        for (const char *k : {"Card Series", "Card model", "Card SKU"}) {
            const Json *v = py::get(info, k);
            if (v != nullptr && py::truthy(*v)) {
                name = py::q(py::str(*v));
                break;
            }
        }
        if (name.isEmpty())
            name = QStringLiteral("AMD GPU %1").arg(idx);
        auto firstToken = [](const Json &v) {
            const QStringList toks = py::q(py::str(v)).trimmed().split(QRegularExpression(QStringLiteral("\\s+")),
                                                                    Qt::SkipEmptyParts);
            return toks.isEmpty() ? std::optional<long long>() : pyIntText(toks.first());
        };
        for (auto kv = info.begin(); kv != info.end(); ++kv) {
            const QString k = py::q(kv.key());
            if (k.contains(QLatin1String("VRAM Total Memory")) || k == QLatin1String("Total Memory (B)")) {
                if (auto n = firstToken(kv.value()))
                    totalB = *n;
            } else if (k.contains(QLatin1String("VRAM Total Used")) || k == QLatin1String("Used Memory (B)")) {
                if (auto n = firstToken(kv.value()))
                    usedB = *n;
            } else if (k.contains(QLatin1String("GPU Item")) || k.contains(QLatin1String("System Total"))
                       || k.toLower().contains(QLatin1String("gpu utilization"))) {
                QString t = py::q(py::str(kv.value())).trimmed();
                t.remove(QLatin1Char('%'));
                if (auto f = pyFloatText(t))
                    pct = *f;
            }
        }
        const long long totalMb = totalB / (1024 * 1024);
        const long long usedMb = usedB / (1024 * 1024);
        GpuInfo g;
        g.index = idx;
        g.name = name;
        g.vendor = QStringLiteral("amd");
        g.totalVramMb = totalMb;
        g.freeVramMb = std::max<long long>(0, totalMb - usedMb);
        g.gpuUtilPercent = pct;
        gpus << g;
    }
    if (gpus.isEmpty())
        return std::nullopt;
    return gpus;
}

QList<GpuInfo> parseRocmSmiText(const QString &out)
{
    static const RE totalRe(QStringLiteral("^GPU\\[(\\d+)\\].*?VRAM\\s+Total\\s+Memory.*?(\\d+)\\s*$"), CI);
    static const RE usedRe(QStringLiteral("^GPU\\[(\\d+)\\].*?VRAM\\s+Total\\s+Used\\s+Memory.*?(\\d+)\\s*$"), CI);
    struct Info {
        std::optional<long long> total, used;
    };
    QList<int> order;
    QHash<int, Info> byIdx;
    for (const QString &line : out.split(QLatin1Char('\n'))) {
        QString l = line;
        if (l.endsWith(QLatin1Char('\r')))
            l.chop(1);
        if (const auto m = totalRe.match(l); m.hasMatch()) {
            const int i = m.captured(1).toInt();
            if (!byIdx.contains(i))
                order << i;
            byIdx[i].total = m.captured(2).toLongLong();
        }
        if (const auto m = usedRe.match(l); m.hasMatch()) {
            const int i = m.captured(1).toInt();
            if (!byIdx.contains(i))
                order << i;
            byIdx[i].used = m.captured(2).toLongLong();
        }
    }
    QList<GpuInfo> gpus;
    for (int i : order) {
        const Info &info = byIdx[i];
        const long long total = info.total.value_or(0);
        if (total <= 0)
            continue;
        GpuInfo g;
        g.index = i;
        g.name = QStringLiteral("AMD GPU %1").arg(i);
        g.vendor = QStringLiteral("amd");
        g.totalVramMb = total / (1024 * 1024);
        g.freeVramMb = info.used ? std::max<long long>(0, total - *info.used) / (1024 * 1024) : 0;
        gpus << g;
    }
    return gpus;
}

QString cleanLspciLabel(const QString &label)
{
    static const RE suffix(QStringLiteral("\\s*\\[[0-9a-fA-F]{4,}\\]\\s*$"));
    QString l = label;
    l.replace(suffix, QString());
    return collapseWs(l.trimmed());
}

QString shortenGpuDisplayName(const QString &nameIn, std::optional<int> pciDeviceId)
{
    if (pciDeviceId == 0x7550)
        return QStringLiteral("Radeon RX 9070 XT");
    if (pciDeviceId == 0x7551)
        return QStringLiteral("Radeon AI PRO R9700");
    static const RE radeon(QStringLiteral("\\[(Radeon[^\\]]+)\\]"), CI);
    if (const auto m = radeon.match(nameIn); m.hasMatch())
        return collapseWs(m.captured(1)).trimmed();
    static const RE intelCorp(QStringLiteral("\\bIntel Corporation\\b"), CI);
    if (intelCorp.match(nameIn).hasMatch()) {
        static const RE bracket(QStringLiteral("\\[([^\\]]+)\\]"));
        if (const auto b = bracket.match(nameIn); b.hasMatch()) {
            const QString label = collapseWs(b.captured(1)).trimmed();
            if (label.toLower().startsWith(QLatin1String("intel")))
                return label;
            return QStringLiteral("Intel ") + label;
        }
        QString n = collapseWs(nameIn);
        n.replace(intelCorp, QStringLiteral("Intel"));
        return n.trimmed();
    }
    QString name = nameIn;
    static const RE amdAti(QStringLiteral("\\bAdvanced Micro Devices,\\s*Inc\\.\\s*\\[AMD/ATI\\]"), CI);
    name.replace(amdAti, QStringLiteral("AMD"));
    // Python's r"...Inc\.\b" needs a word char right after the dot.
    static const RE amdWord(QStringLiteral("\\bAdvanced Micro Devices,\\s*Inc\\.(?=\\w)"), CI);
    name.replace(amdWord, QStringLiteral("AMD"));
    return collapseWs(name).trimmed();
}

std::optional<LspciLine> parseLspciMmLine(const QString &line)
{
    static const RE slotRe(QStringLiteral("^(\\S+)\\s+"));
    const auto ms = slotRe.match(line);
    if (!ms.hasMatch())
        return std::nullopt;
    static const RE quotedRe(QStringLiteral("\"[^\"]*\""));
    QStringList quoted;
    auto it = quotedRe.globalMatch(line);
    while (it.hasNext()) {
        QString q = it.next().captured(0);
        quoted << q.mid(1, q.size() - 2);
    }
    if (quoted.size() < 3)
        return std::nullopt;
    const QString cls = cleanLspciLabel(quoted[0]);
    const QString vendor = cleanLspciLabel(quoted[1]);
    const QString deviceRaw = quoted[2];
    std::optional<int> devId;
    static const RE devRe(QStringLiteral("\\[([0-9a-fA-F]{4,})\\]\\s*$"));
    if (const auto md = devRe.match(deviceRaw); md.hasMatch())
        devId = parseHex(md.captured(1));
    const QString device = cleanLspciLabel(deviceRaw);
    const QString name = shortenGpuDisplayName((vendor + QLatin1Char(' ') + device).trimmed(), devId);
    return LspciLine{ms.captured(1), cls, name, devId};
}

QList<std::pair<QString, std::pair<QString, std::optional<int>>>> parseLspciGpuMap(const QString &out)
{
    OrderedMap<std::pair<QString, std::optional<int>>> result;
    static const RE gpuCls(QStringLiteral("^(VGA|3D|Display)"), CI);
    static const RE shortSlot(QStringLiteral("^[0-9a-fA-F]{2}:"));
    for (QString line : out.split(QLatin1Char('\n'))) {
        if (line.endsWith(QLatin1Char('\r')))
            line.chop(1);
        const auto parsed = parseLspciMmLine(line);
        if (!parsed || !gpuCls.match(parsed->cls).hasMatch())
            continue;
        const auto value = std::make_pair(parsed->name, parsed->deviceId);
        result.set(parsed->slot, value);
        if (parsed->slot.startsWith(QLatin1String("0000:")))
            result.set(parsed->slot.mid(5), value);
        else if (shortSlot.match(parsed->slot).hasMatch())
            result.set(QStringLiteral("0000:") + parsed->slot, value);
    }
    return result.items();
}

QList<VulkanDevice> parseVulkanSummary(const QString &out)
{
    static const RE gpuRe(QStringLiteral("^\\s*GPU(\\d+)\\s*:"), CI);
    static const RE nameRe(QStringLiteral("deviceName\\s*=\\s*(.+?)\\s*$"));
    static const RE devRe(QStringLiteral("deviceID\\s*=\\s*0x([0-9a-fA-F]+)"));
    QList<VulkanDevice> devices;
    std::optional<int> curIdx;
    QString curName;
    std::optional<int> curDev;
    auto flush = [&] {
        if (curIdx && !curName.isEmpty())
            devices << VulkanDevice{*curIdx, curName.toLower(), curDev};
        curIdx.reset();
        curName.clear();
        curDev.reset();
    };
    for (QString line : out.split(QLatin1Char('\n'))) {
        if (line.endsWith(QLatin1Char('\r')))
            line.chop(1);
        if (const auto gm = gpuRe.match(line); gm.hasMatch()) {
            flush();
            bool ok = false;
            const int i = gm.captured(1).toInt(&ok);
            if (ok)
                curIdx = i;
            continue;
        }
        if (!curIdx)
            continue;
        if (const auto nm = nameRe.match(line); nm.hasMatch() && curName.isEmpty()) {
            curName = nm.captured(1).trimmed();
            continue;
        }
        if (const auto dm = devRe.match(line); dm.hasMatch() && !curDev)
            curDev = parseHex(dm.captured(1));
    }
    flush();
    std::stable_sort(devices.begin(), devices.end(),
                     [](const VulkanDevice &a, const VulkanDevice &b) { return a.index < b.index; });
    return devices;
}

std::optional<QStringList> parseVulkanJsonOrder(const QString &out)
{
    const qsizetype start = out.indexOf(QLatin1Char('{'));
    if (start < 0)
        return std::nullopt;
    const QByteArray bytes = out.mid(start).toUtf8();
    Json data = Json::parse(bytes.constData(), bytes.constData() + bytes.size(), nullptr, false);
    if (data.is_discarded() || !data.is_object())
        return std::nullopt;
    QStringList names;
    const Json *arr = py::get(data, "ArrayOfVkPhysicalDeviceProperties");
    if (arr != nullptr && arr->is_array()) {
        for (const auto &dev : *arr) {
            if (!dev.is_object())
                return std::nullopt;
            const Json *props = py::get(dev, "VkPhysicalDeviceProperties");
            if (props == nullptr || !py::truthy(*props))
                props = py::get(dev, "properties");
            if (props == nullptr || !props->is_object())
                continue;
            const Json *n = py::get(*props, "deviceName");
            if (n != nullptr && n->is_string()) {
                const QString name = py::q(n->get<std::string>()).trimmed();
                if (!name.isEmpty())
                    names << name.toLower();
            }
        }
    }
    if (names.isEmpty())
        return std::nullopt;
    return names;
}

QStringList parseVulkanTextOrder(const QString &out)
{
    QStringList names;
    QSet<QString> seen;
    for (const QString &line : out.split(QLatin1Char('\n'))) {
        const QString s = line.trimmed();
        if (s.contains(QLatin1String("deviceName")) && s.contains(QLatin1Char('='))) {
            const QString name = s.section(QLatin1Char('='), 1).trimmed();
            const QString l = name.toLower();
            if (!name.isEmpty() && !seen.contains(l)) {
                seen.insert(l);
                names << l;
            }
        }
    }
    return names;
}

QString formatSystem(const SystemInfo &info)
{
    auto f1 = [](double v) { return QString::number(v, 'f', 1); };
    QStringList lines;
    lines << QStringLiteral("OS:   %1").arg(info.osName);
    lines << QStringLiteral("CPU:  %1 (%2C/%3T)").arg(info.cpuName).arg(info.cpuCoresPhysical).arg(info.cpuCoresLogical);
    if (info.hasUnifiedMemory()) {
        const double sharedFree = std::min(info.freeRamGb, info.freeVramGb());
        lines << QStringLiteral("MEM:  %1 GB unified, %2 GB accelerator-addressable/available (CPU + GPU shared)")
                     .arg(f1(info.totalRamGb), f1(sharedFree));
    } else {
        lines << QStringLiteral("RAM:  %1 GB total, %2 GB free").arg(f1(info.totalRamGb), f1(info.freeRamGb));
    }
    if (!info.gpus.isEmpty()) {
        for (const auto &g : info.gpus) {
            const QString tag = QStringLiteral("[%1]").arg(g.vendor);
            if (g.totalVramMb > 0) {
                const QString backend = g.runtimeBackend ? QStringLiteral(", ") + *g.runtimeBackend : QString();
                if (g.unifiedMemory)
                    lines << QStringLiteral("GPU%1: %2 %3 (unified/shared memory%4)").arg(g.index).arg(tag, g.name, backend);
                else
                    lines << QStringLiteral("GPU%1: %2 %3 (%4 GB total, %5 GB free%6)")
                                 .arg(g.index)
                                 .arg(tag, g.name, f1(g.totalVramGb()), f1(g.freeVramGb()), backend);
            } else {
                lines << QStringLiteral("GPU%1: %2 %3 (VRAM unknown)").arg(g.index).arg(tag, g.name);
            }
        }
    } else {
        lines << QStringLiteral("GPU:  none detected (CPU-only inference)");
    }
    for (const auto &g : info.ignoredGpus) {
        const QString size = g.totalVramMb > 0 ? QStringLiteral("%1 GB").arg(f1(g.totalVramGb())) : QStringLiteral("VRAM unknown");
        lines << QStringLiteral("      (not used by selected runtime: [%1] %2, %3)").arg(g.vendor, g.name, size);
    }
    return lines.join(QLatin1Char('\n'));
}

// ---------------------------------------------------------------------------
// Orchestration

namespace {

QList<LlamaDeviceTuple> legacyTuples(const QList<llama::DeviceRecord> &records)
{
    QList<LlamaDeviceTuple> out;
    for (const auto &r : records)
        out << LlamaDeviceTuple{r.index, r.name, r.totalMb, r.freeMb};
    return out;
}

const llama::DeviceRecord *recordByKey(const QList<llama::DeviceRecord> &records, int index, const QString &name)
{
    const llama::DeviceRecord *found = nullptr; // dict comprehension: last wins
    for (const auto &r : records)
        if (r.index == index && r.name == name)
            found = &r;
    return found;
}

template <typename F> auto callOr(const F &f, decltype(f()) fallback) -> decltype(f())
{
    return f ? f() : fallback;
}

} // namespace

void assignHipIndices(QList<GpuInfo> &gpus, const QString &llamaBinary, const HostProbes &probes)
{
    if (gpus.isEmpty())
        return;
    llama::DeviceProbe probe;
    if (!llamaBinary.isEmpty() && probes.llamaDevices)
        probe = probes.llamaDevices(llamaBinary);
    if (!probe.devices.isEmpty()) {
        const auto mapped = mapGpusToLlamaDevices(gpus, legacyTuples(probe.devices));
        for (auto it = mapped.begin(); it != mapped.end(); ++it) {
            GpuInfo &gpu = gpus[it.key()];
            gpu.hipIndex = it.value().index;
            if (const auto *r = recordByKey(probe.devices, it.value().index, it.value().name)) {
                gpu.runtimeBackend = r->backend;
                gpu.runtimeDevice = r->identifier();
            }
        }
        if (probe.authoritative)
            return;
    } else if (probe.authoritative) {
        return;
    }
    const QList<VulkanDevice> summary = callOr(probes.vulkanSummary, QList<VulkanDevice>{});
    QHash<int, int> devidToIdx;
    QStringList summaryNames;
    for (const auto &d : summary) {
        if (d.deviceId)
            devidToIdx.insert(*d.deviceId, d.index);
        summaryNames << d.name;
    }
    for (auto &gpu : gpus)
        if (!gpu.hipIndex && gpu.pciDeviceId && devidToIdx.contains(*gpu.pciDeviceId))
            gpu.hipIndex = devidToIdx.value(*gpu.pciDeviceId);
    const QStringList legacyNames = !summaryNames.isEmpty() ? summaryNames : callOr(probes.vulkanOrder, QStringList{});
    QSet<int> taken;
    for (const auto &g : gpus)
        if (g.hipIndex)
            taken.insert(*g.hipIndex);
    for (auto &gpu : gpus) {
        if (gpu.hipIndex)
            continue;
        const auto idx = bestGpuNameMatch(gpu.name, legacyNames);
        if (idx && !taken.contains(*idx)) {
            gpu.hipIndex = *idx;
            taken.insert(*idx);
        }
    }
}

SystemInfo detectSystemWith(const HostProbes &probes, const QString &llamaBinaryIn)
{
    const std::optional<MemoryStatus> vm = probes.memory ? probes.memory() : std::nullopt;

    QList<GpuInfo> raw;
    QList<int> origins;
    {
        int origin = 0;
        for (const auto *detector : {&probes.nvidia, &probes.amdRocm, &probes.apple}) {
            if (*detector) {
                for (const auto &g : (*detector)()) {
                    raw << g;
                    origins << origin;
                }
            }
            ++origin;
        }
        auto names = [&] {
            QSet<QString> s;
            for (const auto &g : raw)
                s.insert(g.name.toLower());
            return s;
        };
        QSet<QString> found = names();
        for (const auto *detector : {&probes.windowsGpus, &probes.linuxDrmGpus, &probes.linuxOtherGpus}) {
            if (*detector) {
                for (const auto &g : (*detector)(found)) {
                    raw << g;
                    origins << origin;
                }
                found = names();
            }
            ++origin;
        }
    }

    // Merge duplicate detections from different detectors.
    QList<GpuInfo> merged;
    QList<int> mergedOrigins;
    for (qsizetype r = 0; r < raw.size(); ++r) {
        const GpuInfo &g = raw[r];
        const int origin = origins[r];
        QList<int> candidates;
        for (int i = 0; i < merged.size(); ++i) {
            const GpuInfo &old = merged[i];
            if (mergedOrigins[i] != origin
                && !(old.pciDeviceId && g.pciDeviceId && *old.pciDeviceId != *g.pciDeviceId))
                candidates << i;
        }
        std::optional<int> matchIdx;
        if (g.pciDeviceId) {
            for (int i : candidates)
                if (merged[i].pciDeviceId == g.pciDeviceId) {
                    matchIdx = i;
                    break;
                }
        }
        if (!matchIdx && !candidates.isEmpty()) {
            QStringList names;
            for (int i : candidates)
                names << merged[i].name;
            if (const auto f = bestGpuNameMatch(g.name, names))
                matchIdx = candidates[*f];
        }
        if (!matchIdx) {
            merged << g;
            mergedOrigins << origin;
            continue;
        }
        GpuInfo &old = merged[*matchIdx];
        if (old.totalVramMb <= 0 && g.totalVramMb > 0) {
            old.totalVramMb = g.totalVramMb;
            old.freeVramMb = g.freeVramMb;
        } else if (g.freeVramMb > old.freeVramMb && g.totalVramMb >= old.totalVramMb) {
            old.totalVramMb = g.totalVramMb;
            old.freeVramMb = g.freeVramMb;
        }
        if (old.gpuUtilPercent <= 0 && g.gpuUtilPercent > 0)
            old.gpuUtilPercent = g.gpuUtilPercent;
        if (!old.pciDeviceId)
            old.pciDeviceId = g.pciDeviceId;
        if (old.vendor == QLatin1String("unknown") && g.vendor != QLatin1String("unknown"))
            old.vendor = g.vendor;
        if (!old.isIntegrated)
            old.isIntegrated = g.isIntegrated;
        old.unifiedMemory = old.unifiedMemory || g.unifiedMemory;
    }
    raw = merged;
    for (int i = 0; i < raw.size(); ++i)
        raw[i].index = i;

    if (probes.pciDeviceIds) {
        const auto pci = probes.pciDeviceIds();
        if (!pci.isEmpty())
            for (auto &g : raw)
                if (!g.pciDeviceId && pci.contains(g.name.toLower()))
                    g.pciDeviceId = pci.value(g.name.toLower());
    }

    QString llamaBin = llamaBinaryIn;
    if (llamaBin.isEmpty() && probes.resolveLlamaBinary)
        llamaBin = probes.resolveLlamaBinary(QString());
    bool runtimeAuthoritative = false;
    QSet<int> runtimeMapped;
    {
        llama::DeviceProbe probe;
        if (!llamaBin.isEmpty() && probes.llamaDevices)
            probe = probes.llamaDevices(llamaBin);
        runtimeAuthoritative = probe.authoritative;
        if (!probe.devices.isEmpty()) {
            const auto mapped = mapGpusToLlamaDevices(raw, legacyTuples(probe.devices));
            const long long sharedAvailableMb = vm ? vm->availableBytes / (1024 * 1024) : 0;
            QSet<std::pair<int, QString>> mappedKeys;
            for (auto it = mapped.begin(); it != mapped.end(); ++it) {
                GpuInfo &g = raw[it.key()];
                const auto &dev = it.value();
                runtimeMapped.insert(it.key());
                mappedKeys.insert({dev.index, dev.name});
                g.hipIndex = dev.index;
                if (const auto *rec = recordByKey(probe.devices, dev.index, dev.name)) {
                    g.runtimeBackend = rec->backend;
                    g.runtimeDevice = rec->identifier();
                }
                if (dev.totalMb > 0) {
                    g.totalVramMb = dev.totalMb;
                    g.freeVramMb = dev.freeMb;
                }
                if (g.unifiedMemory && sharedAvailableMb > 0)
                    g.freeVramMb = std::min(g.freeVramMb, sharedAvailableMb);
            }
            for (const auto &record : probe.devices) {
                if (mappedKeys.contains({record.index, record.name}) || record.totalMb <= 0)
                    continue;
                const QString backendL = record.backend.toLower();
                if (backendL.startsWith(QLatin1String("cpu")) || backendL.startsWith(QLatin1String("rpc")))
                    continue;
                QString vendor = vendorFromName(record.name);
                if (vendor == QLatin1String("unknown")) {
                    if (backendL.startsWith(QLatin1String("cuda")))
                        vendor = QStringLiteral("nvidia");
                    else if (backendL.startsWith(QLatin1String("sycl")) || backendL.startsWith(QLatin1String("openvino")))
                        vendor = QStringLiteral("intel");
                }
                const auto integrated = inferIntegratedGpu(record.name, vendor, record.totalMb);
                const bool unified = backendL.startsWith(QLatin1String("metal"))
                                     || backendL.startsWith(QLatin1String("openvino")) || integrated == std::optional<bool>(true);
                long long freeMb = record.freeMb;
                if (unified && sharedAvailableMb > 0)
                    freeMb = std::min(freeMb, sharedAvailableMb);
                GpuInfo s;
                s.index = record.index;
                s.name = backendL.startsWith(QLatin1String("openvino")) ? QStringLiteral("OpenVINO Runtime") : record.name;
                s.vendor = vendor;
                s.totalVramMb = record.totalMb;
                s.freeVramMb = freeMb;
                s.hipIndex = record.index;
                s.runtimeBackend = record.backend;
                s.runtimeDevice = record.identifier();
                s.unifiedMemory = unified;
                s.isIntegrated = integrated;
                runtimeMapped.insert(int(raw.size()));
                raw << s;
            }
        }
    }

    QList<GpuInfo> used, ignored;
    if (runtimeAuthoritative) {
        QList<GpuInfo> supported, unsupported;
        for (int i = 0; i < raw.size(); ++i)
            (runtimeMapped.contains(i) ? supported : unsupported).append(raw[i]);
        std::tie(used, ignored) = filterInferenceGpus(supported);
        ignored.append(unsupported);
    } else {
        std::tie(used, ignored) = filterInferenceGpus(raw);
        if (used.size() + ignored.size() > 1) {
            QList<GpuInfo> all = used + ignored;
            assignHipIndices(all, llamaBin, probes);
            used = all.mid(0, used.size());
            ignored = all.mid(used.size());
        }
    }

    SystemInfo info;
    info.osName = callOr(probes.osName, QString());
    info.cpuName = callOr(probes.cpuName, QStringLiteral("Unknown CPU"));
    if (info.cpuName.isEmpty())
        info.cpuName = QStringLiteral("Unknown CPU");
    info.cpuCoresPhysical = std::max(1, callOr(probes.coresPhysical, 1));
    info.cpuCoresLogical = std::max(1, callOr(probes.coresLogical, 1));
    if (vm) {
        info.totalRamGb = double(vm->totalBytes) / (1024.0 * 1024.0 * 1024.0);
        info.freeRamGb = double(vm->availableBytes) / (1024.0 * 1024.0 * 1024.0);
    }
    info.gpus = used;
    info.ignoredGpus = ignored;
    return info;
}

Json StorageInfo::toJson() const
{
    Json j = Json::object();
    j["path"] = py::s(path);
    j["mount_point"] = py::s(mountPoint);
    j["type"] = py::s(type);
    j["local"] = local;
    j["rotational"] = rotational;
    j["solid_state"] = solidState;
    j["nvme"] = nvme;
    j["total_bytes"] = totalBytes;
    j["free_bytes"] = freeBytes;
    return j;
}

StorageInfo classifyStorage(const QString &path, const QString &mountPoint, const StorageTraits &traits,
                            quint64 totalBytes, quint64 freeBytes)
{
    StorageInfo s;
    s.path = path;
    s.mountPoint = mountPoint;
    s.totalBytes = totalBytes;
    s.freeBytes = freeBytes;
    s.local = !traits.remote;
    s.rotational = traits.rotational.value_or(false);
    if (traits.remote)
        s.type = QStringLiteral("network");
    else if (traits.removable)
        s.type = QStringLiteral("removable");
    else if (traits.nvme && traits.rotational != std::optional<bool>(true))
        s.type = QStringLiteral("nvme");
    else if (traits.rotational == std::optional<bool>(true))
        s.type = QStringLiteral("hdd");
    else if (traits.rotational == std::optional<bool>(false))
        s.type = QStringLiteral("ssd");
    else
        s.type = QStringLiteral("unknown");
    s.nvme = s.type == QLatin1String("nvme");
    s.solidState = s.nvme || s.type == QLatin1String("ssd");
    return s;
}

} // namespace autotuner::hardware
