#include "report/OptimizerReport.h"

#include "core/AppPaths.h"
#include "report/PerformanceReport.h" // redactLocalPaths, validatePublicReportHtml
#include "tuning/Optimizer.h"
#include "tuning/OptimizerDetail.h"
#include "tuning/Placement.h" // pyFixed

#include <QDir>
#include <QFileInfo>

#include <algorithm>
#include <cmath>
#include <map>
#include <set>

namespace autotuner::report {

using namespace tuning::opt::detail;
using tuning::pyFixed;

namespace {

const QString kNone = QString::fromUtf8("–");

QString fixed(const std::optional<double> &v, int digits, const QString &unit = {})
{
    if (!v || !std::isfinite(*v))
        return kNone;
    return pyFixed(*v, digits) + (unit.isEmpty() ? QString() : QLatin1Char(' ') + unit);
}

QString whole(double v)
{
    QString digits = QString::number(std::llround(v));
    for (qsizetype i = digits.size() - 3; i > 0 && digits[i - 1].isDigit(); i -= 3)
        digits.insert(i, QChar(0x202f)); // narrow no-break space
    return digits;
}

const Json &at(const Json &o, const char *key)
{
    static const Json null = nullptr;
    const Json *v = o.is_object() ? py::get(o, key) : nullptr;
    return v != nullptr ? *v : null;
}

const Json *statsOf(const Json &candidate, const QString &load)
{
    for (const auto &s : at(candidate, "stats"))
        if (str(s, "load") == load)
            return &s;
    return nullptr;
}

std::optional<double> minFreeVram(const Json &candidate)
{
    std::optional<double> low;
    for (const auto &d : at(at(candidate, "memory"), "devices"))
        if (const auto v = optNumOf(d, "min_free_mb"))
            low = low ? std::min(*low, *v) : *v;
    return low;
}

std::optional<double> ramPercent(const Json &candidate)
{
    const Json &m = at(candidate, "memory");
    const double total = num(m, "ram_total_gb");
    return total > 0 ? std::optional<double>(100.0 * num(m, "ram_max_used_gb") / total) : std::nullopt;
}

QString percentChange(const std::optional<double> &v)
{
    if (!v)
        return kNone;
    const QString s = pyFixed(*v, 1);
    return (s.startsWith(QLatin1Char('-')) ? s : QLatin1Char('+') + s) + QStringLiteral(" %");
}

} // namespace

const Json *optimizerCandidate(const Json &record, const QString &id)
{
    const Json &list = at(record, "candidates");
    if (!id.isEmpty() && list.is_array())
        for (const auto &c : list)
            if (str(c, "id") == id)
                return &c;
    return nullptr;
}

QString optimizerRecommendedId(const Json &record)
{
    return str(record, "recommended_id");
}

OptimizerReport buildOptimizerReport(const Json &record, const Translate &translate)
{
    const Translate tr = translate ? translate : [](const QString &s) { return s; };
    auto t = [&tr](const char *s) { return tr(QString::fromUtf8(s)); };
    OptimizerReport out;
    out.modelName = str(record, "model_name");
    const Json *base = optimizerCandidate(record, str(record, "baseline_id"));
    const Json *best = optimizerCandidate(record, optimizerRecommendedId(record));
    const bool unchanged = best != nullptr && best == base;
    auto label = [&](const Json *c) { return c != nullptr ? tr(str(*c, "label")) : kNone; };

    if (best == nullptr)
        out.headline = t("No recommendation from this run");
    else if (unchanged)
        out.headline = t("The current profile is the best tested candidate");
    else
        out.headline = t("Best tested candidate") + QStringLiteral(": ") + label(best);
    out.verdict = tr(str(record, "recommended_reason"));

    const Json &target = at(record, "target");
    const QString targetStatus = str(target, "status");
    if (const auto tps = optNumOf(target, "tps")) {
        out.targetLine = QStringLiteral("%1 %2 tok/s: %3")
                             .arg(t("Target"), pyFixed(*tps, 1),
                                  targetStatus == QLatin1String("met")      ? t("met in every required load")
                                  : targetStatus == QLatin1String("missed") ? t("missed")
                                                                            : t("not decided"));
        out.targetMissed = targetStatus == QLatin1String("missed");
        for (const auto &o : at(target, "observed"))
            if (o.is_string())
                out.notices << tr(qs(o.get<std::string>()));
    }

    // ---- notices
    const QString status = str(record, "status");
    if (status != QLatin1String("complete") && !str(record, "status_reason").isEmpty())
        out.notices << tr(str(record, "status_reason"));
    const Json &cmp = at(record, "comparison");
    if (best != nullptr && at(cmp, "kv_changed") == true)
        out.notices << t("The KV cache type changes. This can affect the answer quality, which was not measured.");
    if (best != nullptr && at(cmp, "build_changed") == true)
        out.notices << t("The result belongs to another llama-server build than the current one.");
    if (base != nullptr && at(record, "baseline_valid") != true)
        out.notices << t("The current profile has no confirmed measurement, so no gain is stated.");
    for (const auto &n : at(record, "limitations"))
        if (n.is_string())
            out.notices << tr(qs(n.get<std::string>()));

    // ---- overview
    out.overview.title = t("Overview");
    out.overview.headers = {QString(), t("Current profile"), t("Best tested candidate"), t("Change")};
    auto overview = [&](const char *name, const char *key, const QString &unit, int digits) {
        const Json &row = at(cmp, key);
        std::optional<double> a = optNumOf(row, "base");
        out.overview.rows << QStringList{t(name), fixed(a, digits, unit), fixed(optNumOf(row, "best"), digits, unit),
                                         percentChange(optNumOf(row, "change_percent"))};
    };
    overview("Generation, weighted", "generation_tps", QStringLiteral("tok/s"), 1);
    overview("Response time, weighted", "response_s", QStringLiteral("s"), 2);
    auto pair = [&](const char *name, auto value, int digits, const QString &unit) {
        const std::optional<double> a = base != nullptr ? value(*base) : std::nullopt;
        const std::optional<double> b = best != nullptr ? value(*best) : std::nullopt;
        if (a || b)
            out.overview.rows << QStringList{t(name), fixed(a, digits, unit), fixed(b, digits, unit), QString()};
    };
    pair("Lowest free VRAM", minFreeVram, 0, QStringLiteral("MiB"));
    pair("Highest RAM use", ramPercent, 0, QStringLiteral("%"));
    pair("Context per slot", [](const Json &c) { return optNumOf(c, "ctx_per_slot"); }, 0, t("tokens"));
    pair("Server start", [](const Json &c) { return optNumOf(c, "startup_s"); }, 1, QStringLiteral("s"));
    pair("First request", [](const Json &c) { return optNumOf(c, "first_request_s"); }, 2, QStringLiteral("s"));

    // ---- charts and the table behind them
    OptimizerTable perLoad;
    perLoad.title = t("Results by load");
    perLoad.headers = {t("Load"),       t("Candidate"),     t("Prompt tokens"),    t("Generated tokens"), t("Prompt tok/s"),
                       t("Generation tok/s"), t("First token"), t("Response time"), t("Draft acceptance"), t("Measurements"),
                       t("Spread")};
    OptimizerChart gen{t("Generation rate"), QStringLiteral("tok/s"), {}};
    OptimizerChart resp{t("Response time"), QStringLiteral("s"), {}};
    QList<std::pair<QString, const Json *>> shown;
    if (base != nullptr)
        shown.append({t("Current profile"), base});
    if (best != nullptr && !unchanged)
        shown.append({t("Best tested candidate"), best});
    const Json &loads = at(record, "loads");
    for (const auto &[name, c] : shown) {
        std::map<double, std::pair<QList<double>, QList<double>>> byFill;
        for (const auto &l : loads)
            if (const Json *s = statsOf(*c, str(l, "id")); s != nullptr && num(*s, "valid") > 0 && at(l, "reuse_prefix") != true) {
                auto &p = byFill[num(*s, "prompt_tokens")];
                p.first << num(*s, "generation_tps");
                p.second << num(*s, "response_s");
            }
        OptimizerSeries g{name, {}}, r{name, {}};
        for (const auto &[fill, values] : byFill) {
            g.points << QPointF(fill, median(values.first));
            r.points << QPointF(fill, median(values.second));
        }
        if (!g.points.isEmpty()) {
            gen.series << g;
            resp.series << r;
        }
    }
    for (const auto &l : loads) {
        const QString name = tr(str(l, "label"));
        if (at(l, "valid") == false) {
            perLoad.rows << QStringList{name, tr(str(l, "reason"))};
            continue;
        }
        for (const auto &[who, c] : shown) {
            const Json *s = statsOf(*c, str(l, "id"));
            if (s == nullptr)
                continue;
            const auto acceptance = optNumOf(*s, "draft_acceptance");
            const auto ttft = optNumOf(*s, "ttft_s");
            QString count = QString::number(int(num(*s, "valid")));
            if (num(*s, "discarded") > 0)
                count += QStringLiteral(" (+%1 %2)").arg(int(num(*s, "discarded"))).arg(t("discarded"));
            perLoad.rows << QStringList{name,
                                        who,
                                        whole(num(*s, "prompt_tokens")),
                                        whole(num(*s, "generated_tokens")),
                                        fixed(optNumOf(*s, "prompt_tps"), 0),
                                        fixed(optNumOf(*s, "generation_tps"), 1),
                                        ttft ? fixed(ttft, 2, QStringLiteral("s")) : t("not available"),
                                        fixed(optNumOf(*s, "response_s"), 2, QStringLiteral("s")),
                                        acceptance ? pyFixed(*acceptance * 100, 0) + QStringLiteral(" %") : kNone,
                                        count,
                                        pyFixed(num(*s, "spread") * 100, 0) + QStringLiteral(" %")};
        }
    }
    if (!gen.series.isEmpty())
        out.charts = {gen, resp};

    if (const Json &rows = at(target, "loads"); rows.is_array()) {
        OptimizerTable x;
        x.title = t("Target by load");
        x.headers = {t("Load"), t("Generation tok/s"), t("Difference"), t("Result")};
        for (const auto &r : rows) {
            QString name = str(r, "load");
            for (const auto &l : loads)
                if (str(l, "id") == name)
                    name = tr(str(l, "label"));
            x.rows << QStringList{name, fixed(optNumOf(r, "generation_tps"), 1), fixed(optNumOf(r, "difference_tps"), 1),
                                  at(r, "met") == true ? t("met") : t("missed")};
        }
        out.tables << x;
    }
    out.tables << perLoad;

    if (const Json &rows = at(cmp, "settings"); rows.is_array() && !rows.empty()) {
        OptimizerTable x;
        x.title = t("Changed settings");
        x.note = t("Effective values from the started command, not the requested ones.");
        x.headers = {t("Setting"), t("Current profile"), t("Best tested candidate")};
        for (const auto &r : rows) {
            const QString a = str(r, "base"), b = str(r, "best");
            x.rows << QStringList{tr(tuning::opt::parameterLabel(str(r, "key"))), a.isEmpty() ? kNone : a, b.isEmpty() ? kNone : b};
        }
        out.tables << x;
    }

    {
        OptimizerTable x;
        x.title = t("Chosen by llama.cpp");
        x.note = t("Values of the native MoE automatic as the server reported them. It measures again at every start.");
        x.headers = {t("Setting"), t("Current profile"), t("Best tested candidate")};
        const tuning::MoeFitReport a = tuning::MoeFitReport::fromJson(base != nullptr ? at(*base, "moe_fit") : Json());
        const tuning::MoeFitReport b = tuning::MoeFitReport::fromJson(best != nullptr ? at(*best, "moe_fit") : Json());
        if (a.applied() || b.applied()) {
            const Json ja = a.toJson(), jb = b.toJson();
            auto cell = [&](const Json &j, const QString &key) {
                if (key == QLatin1String("n_cpu_moe"))
                    return at(j, "experts_in_cpu") == true ? t("all") : kNone;
                const Json &v = at(j, key.toUtf8().constData());
                return v.is_string() ? qs(v.get<std::string>()) : v.is_number() ? QString::number(v.get<long long>()) : kNone;
            };
            for (const QString &key : tuning::moeFitManagedKeys())
                x.rows << QStringList{tr(tuning::opt::parameterLabel(key)), cell(ja, key), cell(jb, key)};
            out.tables << x;
        }
    }

    if (const Json &builds = at(record, "build_comparison"); builds.is_object()) {
        auto rowsOf = [&](const char *key, const char *title) {
            OptimizerTable x;
            x.title = t(title);
            x.headers = {t("Build"), t("Generation tok/s"), t("Response time"), t("Remark")};
            for (const auto &r : at(builds, key)) {
                QStringList remark;
                if (!str(r, "problem").isEmpty())
                    remark << tr(str(r, "problem"));
                for (const auto &d : at(r, "differences"))
                    remark << QStringLiteral("%1: %2 → %3").arg(tr(tuning::opt::parameterLabel(str(d, "key"))), str(d, "base"),
                                                                str(d, "best"));
                if (!str(r, "state").isEmpty())
                    remark << t(str(r, "state").toUtf8().constData());
                x.rows << QStringList{str(r, "label"), fixed(optNumOf(r, "generation_tps"), 1),
                                      fixed(optNumOf(r, "response_s"), 2, QStringLiteral("s")), remark.join(QStringLiteral("; "))};
            }
            out.tables << x;
        };
        rowsOf("identical", "Builds with the same settings");
        rowsOf("best", "Best candidate of each build");
    }

    OptimizerTable all;
    all.title = t("All candidates");
    all.headers = {t("Candidate"),        t("Build"), t("Status"),           t("Generation tok/s"),
                   t("Response time"), t("Lowest free VRAM"), t("Remark")};
    QHash<QString, QString> buildNames;
    for (const auto &b : at(at(record, "request"), "builds"))
        buildNames.insert(str(b, "id"), str(b, "label"));
    const QString firstLoad = [&] {
        // The load every candidate has: the shortest required one.
        QString id;
        double least = 0;
        for (const auto &l : loads)
            if (at(l, "valid") != false && at(l, "required") == true && (id.isEmpty() || num(l, "prompt_tokens") < least)) {
                id = str(l, "id");
                least = num(l, "prompt_tokens");
            }
        return id;
    }();
    all.note = t("Rates of the shortest required load. Only confirmed candidates can be recommended.");
    for (const auto &c : at(record, "candidates")) {
        const Json *s = statsOf(c, firstLoad);
        QStringList remark;
        for (const char *key : {"reason", "limit_note"})
            if (const QString v = str(c, key); !v.isEmpty())
                remark << tr(v);
        for (const auto &n : at(c, "also_requested"))
            remark << t("same command as") + QStringLiteral(" \"") + tr(qs(n.get<std::string>())) + QLatin1Char('"');
        for (const auto &n : at(c, "notes"))
            if (const QString v = qs(n.get<std::string>()); v.contains(QLatin1String("MiB used")))
                remark << tr(v);
        const auto vram = minFreeVram(c);
        all.rows << QStringList{tr(str(c, "label")),
                                buildNames.value(str(c, "build")),
                                t(str(c, "state").toUtf8().constData()),
                                s != nullptr && num(*s, "valid") > 0 ? fixed(optNumOf(*s, "generation_tps"), 1) : kNone,
                                s != nullptr && num(*s, "valid") > 0 ? fixed(optNumOf(*s, "response_s"), 2, QStringLiteral("s")) : kNone,
                                fixed(vram, 0, QStringLiteral("MiB")),
                                remark.join(QStringLiteral("; "))};
    }
    out.tables << all;

    if (const Json &skipped = at(record, "skipped"); skipped.is_array() && !skipped.empty()) {
        OptimizerTable x;
        x.title = t("Not tested");
        x.headers = {t("Option"), t("Reason")};
        for (const auto &s : skipped)
            x.rows << QStringList{tr(str(s, "option")), tr(str(s, "reason"))};
        out.tables << x;
    }

    OptimizerTable env;
    env.title = t("Test conditions");
    env.headers = {QString(), QString()};
    const Json &identity = at(record, "identity");
    const Json &hw = at(identity, "hardware");
    QStringList gpus;
    for (const auto &g : at(hw, "gpus"))
        gpus << QStringLiteral("%1 (%2 MiB)").arg(str(g, "name"), whole(num(g, "vram_mb")));
    env.rows << QStringList{t("Processor"), str(hw, "cpu")};
    env.rows << QStringList{t("Graphics card"), gpus.isEmpty() ? kNone : gpus.join(QStringLiteral(", "))};
    if (!str(hw, "driver").isEmpty())
        env.rows << QStringList{t("Driver"), str(hw, "driver")};
    env.rows << QStringList{t("Operating system"), str(hw, "os")};
    for (const auto &b : at(at(record, "request"), "builds"))
        env.rows << QStringList{t("Build"), QStringLiteral("%1 %2 %3").arg(str(b, "label"), str(b, "version"), str(b, "backend")).simplified()};
    const Json *any = best != nullptr ? best : base;
    if (any != nullptr) {
        const Json &m = at(*any, "memory");
        QStringList sources;
        for (const char *key : {"ram_source", "vram_source"})
            if (!str(m, key).isEmpty())
                sources << tr(str(m, key));
        env.rows << QStringList{t("Memory measurement"),
                                sources.isEmpty() ? t("not available")
                                                  : sources.join(QStringLiteral(", ")) + QStringLiteral(", %1 s").arg(num(m, "interval_s"))};
    }
    env.rows << QStringList{t("Started"), str(record, "started_at")};
    env.rows << QStringList{t("Duration"), pyFixed(num(record, "elapsed_s") / 60.0, 1) + QStringLiteral(" min")};
    env.rows << QStringList{t("Search version"), QString::number(int(num(record, "search_version")))};
    out.tables << env;
    return out;
}

// =============================================================================
// HTML

namespace {

QString esc(const QString &s)
{
    return redactLocalPaths(s).toHtmlEscaped();
}

QString tableHtml(const OptimizerTable &t)
{
    QString h;
    if (!t.title.isEmpty())
        h += QStringLiteral("<h2>%1</h2>").arg(esc(t.title));
    if (!t.note.isEmpty())
        h += QStringLiteral("<p class='note'>%1</p>").arg(esc(t.note));
    h += QStringLiteral("<div class='wrap'><table>");
    if (std::any_of(t.headers.begin(), t.headers.end(), [](const QString &x) { return !x.isEmpty(); })) {
        h += QStringLiteral("<thead><tr>");
        for (const QString &x : t.headers)
            h += QStringLiteral("<th scope='col'>%1</th>").arg(esc(x));
        h += QStringLiteral("</tr></thead>");
    }
    h += QStringLiteral("<tbody>");
    for (const QStringList &row : t.rows) {
        h += QStringLiteral("<tr>");
        for (qsizetype i = 0; i < row.size(); ++i) {
            // A short row is a remark that takes the rest of the line.
            const qsizetype span = i + 1 == row.size() ? t.headers.size() - i : 1;
            h += span > 1 ? QStringLiteral("<td colspan='%1'>%2</td>").arg(span).arg(esc(row[i]))
                          : QStringLiteral("<td>%1</td>").arg(esc(row[i]));
        }
        h += QStringLiteral("</tr>");
    }
    return h + QStringLiteral("</tbody></table></div>");
}

double niceStep(double range)
{
    const double raw = range / 4.0, power = std::pow(10.0, std::floor(std::log10(raw)));
    for (const double m : {1.0, 2.0, 5.0})
        if (m * power >= raw)
            return m * power;
    return 10.0 * power;
}

QString chartSvg(const OptimizerChart &c, const QString &xLabel)
{
    constexpr double W = 640, H = 260, L = 56, R = 18, T = 14, B = 42;
    double xMax = 0, yMax = 0;
    for (const auto &s : c.series)
        for (const QPointF &p : s.points) {
            xMax = std::max(xMax, p.x());
            yMax = std::max(yMax, p.y());
        }
    if (xMax <= 0 || yMax <= 0)
        return {};
    const double step = niceStep(yMax);
    yMax = std::ceil(yMax * 1.05 / step) * step;
    auto X = [&](double v) { return L + v / (xMax * 1.04) * (W - L - R); };
    auto Y = [&](double v) { return H - B - v / yMax * (H - T - B); };
    auto n = [](double v) { return QString::number(v, 'f', 1); };
    QString s = QStringLiteral("<svg viewBox='0 0 %1 %2' role='img' aria-label='%3'>").arg(W).arg(H).arg(esc(c.title));
    for (double v = 0; v <= yMax + step / 2; v += step)
        s += QStringLiteral("<line class='grid' x1='%1' x2='%2' y1='%3' y2='%3'/><text class='tick' x='%4' y='%5' "
                            "text-anchor='end'>%6</text>")
                 .arg(n(L), n(W - R), n(Y(v)), n(L - 8), n(Y(v) + 4), QString::number(v, 'g', 6));
    std::set<double> fills;
    for (const auto &x : c.series)
        for (const QPointF &p : x.points)
            fills.insert(p.x());
    double lastX = -1000;
    for (const double f : fills) {
        if (X(f) - lastX < 60)
            continue;
        lastX = X(f);
        s += QStringLiteral("<text class='tick' x='%1' y='%2' text-anchor='middle'>%3</text>").arg(n(X(f)), n(H - B + 18), whole(f));
    }
    s += QStringLiteral("<text class='tick' x='%1' y='%2' text-anchor='end'>%3</text>").arg(n(W - R), n(H - 6), esc(xLabel));
    for (qsizetype i = 0; i < c.series.size(); ++i) {
        QStringList points;
        for (const QPointF &p : c.series[i].points)
            points << n(X(p.x())) + QLatin1Char(',') + n(Y(p.y()));
        s += QStringLiteral("<polyline class='line s%1' points='%2'/>").arg(i).arg(points.join(QLatin1Char(' ')));
        for (const QPointF &p : c.series[i].points)
            s += QStringLiteral("<circle class='dot s%1' cx='%2' cy='%3' r='5'><title>%4: %5 %6, %7 %8</title></circle>")
                     .arg(i)
                     .arg(n(X(p.x())), n(Y(p.y())), esc(c.series[i].name), pyFixed(p.y(), 2), esc(c.unit), whole(p.x()), esc(xLabel));
    }
    return s + QStringLiteral("</svg>");
}

} // namespace

QString optimizerReportHtml(const Json &record, const Translate &translate)
{
    const OptimizerReport r = buildOptimizerReport(record, translate);
    const QString fillLabel = [&] {
        const QString source = QStringLiteral("prompt tokens in the context");
        return translate ? translate(source) : source;
    }();
    const QString pageTitle = [&] {
        const QString source = QStringLiteral("Advanced optimization");
        return translate ? translate(source) : source;
    }();
    QString h = QStringLiteral(
        "<!DOCTYPE html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<title>%1</title><style>"
        ":root{--bg:#fff;--ink:#191919;--dim:#666;--grid:#e7e7e7;--soft:#f6f6f6;--s0:#257de0;--s1:#e76624;--warn:#9a4b00}"
        "@media(prefers-color-scheme:dark){:root{--bg:#191919;--ink:#efefef;--dim:#9c9c9c;--grid:#303030;--soft:#222;"
        "--s0:#338ced;--s1:#e76624;--warn:#ffb46b}}"
        "body{background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,sans-serif;max-width:1100px;margin:0 auto;"
        "padding:24px 16px}h1{font-size:22px;margin:0 0 4px}h2{font-size:17px;margin:28px 0 6px}"
        ".model,.note{color:var(--dim);margin:0 0 8px}.missed{color:var(--warn);font-weight:600}"
        "ul{padding-left:20px}.wrap{overflow-x:auto}table{border-collapse:collapse;width:100%}"
        "th,td{text-align:left;padding:6px 10px;border-bottom:1px solid var(--grid);vertical-align:top;"
        "font-variant-numeric:tabular-nums;overflow-wrap:break-word}th{color:var(--dim);font-weight:600}"
        ".charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:20px}"
        "svg{width:100%;height:auto}.grid{stroke:var(--grid)}.tick{fill:var(--dim);font-size:12px}"
        ".line{fill:none;stroke-width:2}.line.s0{stroke:var(--s0)}.line.s1{stroke:var(--s1)}"
        ".dot{stroke:var(--bg);stroke-width:2}.dot.s0{fill:var(--s0)}.dot.s1{fill:var(--s1)}"
        ".key{display:inline-block;width:14px;height:3px;vertical-align:middle;margin-right:6px}"
        ".key.s0{background:var(--s0)}.key.s1{background:var(--s1)}.legend span{margin-right:18px}"
        "</style></head><body>")
                    .arg(esc(pageTitle));
    h += QStringLiteral("<h1>%1</h1><p class='model'>%2</p>").arg(esc(r.headline), esc(r.modelName));
    if (!r.verdict.isEmpty())
        h += QStringLiteral("<p>%1</p>").arg(esc(r.verdict));
    if (!r.targetLine.isEmpty())
        h += QStringLiteral("<p class='%1'>%2</p>")
                 .arg(r.targetMissed ? QStringLiteral("missed") : QStringLiteral("met"), esc(r.targetLine));
    if (!r.notices.isEmpty()) {
        h += QStringLiteral("<ul>");
        for (const QString &n : r.notices)
            h += QStringLiteral("<li>%1</li>").arg(esc(n));
        h += QStringLiteral("</ul>");
    }
    h += tableHtml(r.overview);
    if (!r.charts.isEmpty()) {
        h += QStringLiteral("<div class='charts'>");
        for (const OptimizerChart &c : r.charts) {
            h += QStringLiteral("<div><h2>%1 (%2)</h2><p class='legend'>").arg(esc(c.title), esc(c.unit));
            for (qsizetype i = 0; i < c.series.size(); ++i)
                h += QStringLiteral("<span><i class='key s%1'></i>%2</span>").arg(i).arg(esc(c.series[i].name));
            h += QStringLiteral("</p>") + chartSvg(c, fillLabel) + QStringLiteral("</div>");
        }
        h += QStringLiteral("</div>");
    }
    for (const OptimizerTable &t : r.tables)
        h += tableHtml(t);
    return h + QStringLiteral("</body></html>\n");
}

QString writeOptimizerReport(const Json &record, const QString &destination, const Translate &translate, QString *error)
{
    QString id;
    for (const QChar c : str(record, "run_id"))
        if (c.isLetterOrNumber() || c == QLatin1Char('-'))
            id += c;
    const QString path =
        destination.isEmpty() ? appDataDir() + QStringLiteral("/reports/optimization-%1.html").arg(id) : destination;
    const QString html = optimizerReportHtml(record, translate);
    if (const auto problem = validatePublicReportHtml(html)) {
        if (error)
            *error = *problem;
        return {};
    }
    QDir().mkpath(QFileInfo(path).absolutePath());
    return writeFileAtomically(path, html.toUtf8(), false, error) ? path : QString();
}

} // namespace autotuner::report
