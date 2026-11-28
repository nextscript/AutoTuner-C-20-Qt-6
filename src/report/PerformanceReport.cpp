// Port of performance_report.py. Function names follow the Python module
// (_float -> pyFloat, _record_detail -> recordDetail, ...); the HTML is
// produced byte-identically (tests/parity/test_report.cpp).

#include "report/PerformanceReport.h"

#include "core/AppPaths.h"
#include "settings/AppSettings.h"

#include <QDir>
#include <QFileInfo>
#include <QHash>
#include <QList>
#include <QRegularExpression>
#include <QSet>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <tuple>
#include <vector>

#ifndef AUTOTUNER_APP_VERSION
#  define AUTOTUNER_APP_VERSION "0.0.0"
#endif

namespace autotuner::report {

namespace {

using py::q;

const QStringList kTestOrder = {QStringLiteral("fast"), QStringLiteral("quick"), QStringLiteral("custom")};

QString testTitle(const QString &testType)
{
    if (testType == QLatin1String("fast"))
        return QStringLiteral("Quick pass · ≤3.125% context");
    if (testType == QLatin1String("quick"))
        return QStringLiteral("Standard benchmark · 12.5% context");
    return QStringLiteral("Custom context benchmark");
}

int targetOrder(const QString &target)
{
    static const QHash<QString, int> order = {{QStringLiteral("safe"), 0},
                                              {QStringLiteral("balanced"), 1},
                                              {QStringLiteral("throughput"), 2},
                                              {QStringLiteral("low_vram"), 3}};
    return order.value(target, 99);
}

constexpr int kMaxChartCandidates = 12;
const QString kPublicPathMarker = QStringLiteral("[local path omitted]");

// --- Python coercions -----------------------------------------------------

const Json &field(const Json &object, const char *key)
{
    static const Json none;
    const Json *v = py::get(object, key);
    return v != nullptr ? *v : none;
}

// _float(): float(value) if finite and > 0, else 0.0.
double pyFloat(const Json &value)
{
    const auto parsed = py::toFloat(value);
    if (!parsed || !std::isfinite(*parsed) || *parsed <= 0.0)
        return 0.0;
    return *parsed;
}

// _integer(): max(0, int(value)), 0 where int() raises.
long long pyInteger(const Json &value)
{
    const auto parsed = py::toInt(value);
    return parsed ? std::max(0LL, *parsed) : 0;
}

// _text(): str(value or "").strip() or default.
QString text(const Json &value, const QString &dflt = QString())
{
    const QString t = q(py::strFullOrEmpty(value)).trimmed();
    return t.isEmpty() ? dflt : t;
}

QString text(const QString &value, const QString &dflt = QString())
{
    const QString t = value.trimmed();
    return t.isEmpty() ? dflt : t;
}

// f"{value}" / str(value).
QString strOf(const Json &value)
{
    return q(py::strFull(value));
}

// f"{settings.get(key, '—')}".
QString getOrDash(const Json &settings, const char *key)
{
    const Json *v = py::get(settings, key);
    return v != nullptr ? strOf(*v) : QStringLiteral("—");
}

QString cformat(const char *fmt, double value)
{
    char buf[512];
    std::snprintf(buf, sizeof buf, fmt, value);
    return QString::fromLatin1(buf);
}

QString f1(double v) { return cformat("%.1f", v); }
QString f2(double v) { return cformat("%.2f", v); }
QString f3(double v) { return cformat("%.3f", v); }

QString thousands(long long n)
{
    QString digits = QString::number(n < 0 ? -n : n);
    for (qsizetype i = digits.size() - 3; i > 0; i -= 3)
        digits.insert(i, QLatin1Char(','));
    return n < 0 ? QLatin1Char('-') + digits : digits;
}

QString E(const QString &value) { return py::htmlEscape(value); }

QString casefold(const QString &value) { return py::casefold(value); }

// --- paths ------------------------------------------------------------------

// _path_name(): one filename for either Windows or POSIX path text.
QString pathName(const QString &value)
{
    QString t = text(value);
    t.replace(QLatin1Char('\\'), QLatin1Char('/'));
    while (t.endsWith(QLatin1Char('/')))
        t.chop(1);
    if (t.isEmpty())
        return QString();
    return t.mid(t.lastIndexOf(QLatin1Char('/')) + 1);
}

// pathlib.Path(filename).stem for a name without separators (Windows).
QString pathStem(QString name)
{
    if (name.size() >= 2 && name[1] == QLatin1Char(':'))
        name = name.mid(2); // "C:x.gguf" -> drive-relative name
    const qsizetype dot = name.lastIndexOf(QLatin1Char('.'));
    if (dot > 0 && dot < name.size() - 1)
        return name.left(dot);
    return name;
}

QString modelName(const Json &record)
{
    const QString name = text(field(record, "model_name"));
    if (!name.isEmpty())
        return name;
    const QString filename = pathName(text(field(record, "model_path")));
    return filename.isEmpty() ? QStringLiteral("Unknown model") : pathStem(filename);
}

const QList<QRegularExpression> &publicPathPatterns()
{
    static const QList<QRegularExpression> patterns = [] {
        const auto opts = QRegularExpression::UseUnicodePropertiesOption;
        return QList<QRegularExpression>{
            // _FILE_URI, _UNC_ABSOLUTE_PATH, _WINDOWS_ABSOLUTE_PATH, _POSIX_ABSOLUTE_PATH
            QRegularExpression(QStringLiteral(R"((?i)\bfile:(?:/+|\\+)[^<>\r\n]+)"), opts),
            QRegularExpression(QStringLiteral(R"((?<![:\\/])(?:\\\\|//)(?![\\/])[^<>\r\n]+)"), opts),
            QRegularExpression(QStringLiteral(R"((?i)(?<![\w])(?:[a-z]:[\\/])[^<>\r\n]+)"), opts),
            QRegularExpression(QStringLiteral(R"((?<![\w:/])/(?!/)(?=[A-Za-z0-9._~-])[^<>\r\n]+)"), opts),
        };
    }();
    return patterns;
}

QString publicText(const Json &value, bool pub, const QString &dflt = QString())
{
    const QString t = text(value, dflt);
    return pub ? redactLocalPaths(t) : t;
}

QString publicText(const QString &value, bool pub, const QString &dflt = QString())
{
    const QString t = text(value, dflt);
    return pub ? redactLocalPaths(t) : t;
}

// _display_text(): free text without machine-local paths in public reports.
QString displayText(const Json &record, const QString &value, bool pub)
{
    QString t = text(value);
    if (!pub || t.isEmpty())
        return t;
    for (const char *key : {"model_path", "runtime_binary"}) {
        const QString localPath = text(field(record, key));
        if (localPath.isEmpty())
            continue;
        QString replacement = pathName(localPath);
        if (replacement.isEmpty())
            replacement = kPublicPathMarker;
        QStringList variants{localPath};
        for (const QString &v : {QString(localPath).replace(QLatin1Char('\\'), QLatin1Char('/')),
                                 QString(localPath).replace(QLatin1Char('/'), QLatin1Char('\\'))})
            if (!variants.contains(v))
                variants << v;
        // sorted(variants, key=len, reverse=True); all variants have equal length.
        for (const QString &variant : variants)
            t.replace(variant, replacement);
    }
    return redactLocalPaths(t);
}

QString displayText(const Json &record, const Json &value, bool pub)
{
    return displayText(record, text(value), pub);
}

QString backendText(const Json &record)
{
    const QString label = settings::performanceBackendLabel(text(field(record, "benchmark_backend")));
    const QString runtimeLabel = text(field(record, "runtime_label"));
    return runtimeLabel.isEmpty() ? label : runtimeLabel;
}

QString modelDisplay(const Json &record, bool pub) { return displayText(record, modelName(record), pub); }
QString backendDisplay(const Json &record, bool pub) { return displayText(record, backendText(record), pub); }

QString targetText(const Json &record, bool pub)
{
    return publicText(field(record, "performance_target"), pub, QStringLiteral("unknown"));
}

QString drafterText(const Json &record, bool pub)
{
    const QString d = displayText(record, field(record, "drafter_label"), pub);
    return d.isEmpty() ? QStringLiteral("No drafter") : d;
}

// --- candidates ---------------------------------------------------------------

const Json *winnerOf(const Json &record)
{
    const Json &candidates = field(record, "candidates");
    if (!candidates.is_array())
        return nullptr;
    const QString winnerId = text(field(record, "winner_id"));
    const Json *first = nullptr;
    for (const Json &c : candidates) {
        if (!c.is_object())
            continue;
        if (first == nullptr)
            first = &c;
        if (!winnerId.isEmpty() && text(field(c, "id")) == winnerId)
            return &c;
    }
    return first;
}

struct Acceptance {
    long long drafted = 0;
    long long accepted = 0;
    double ratio = 0.0;
};

Acceptance acceptanceOf(const Json *candidate)
{
    Acceptance a;
    if (candidate == nullptr || !candidate->is_object())
        return a;
    a.drafted = pyInteger(field(*candidate, "draft_tokens"));
    a.accepted = std::min(a.drafted, pyInteger(field(*candidate, "draft_tokens_accepted")));
    a.ratio = pyFloat(field(*candidate, "draft_acceptance"));
    if (a.ratio <= 0.0 && a.drafted > 0)
        a.ratio = double(a.accepted) / double(a.drafted);
    a.ratio = std::min(1.0, a.ratio);
    return a;
}

const Json &candidateSettings(const Json &candidate)
{
    static const Json empty = Json::object();
    const Json &v = field(candidate, "settings");
    return v.is_object() ? v : empty;
}

std::vector<const Json *> candidateRows(const Json &record)
{
    std::vector<const Json *> rows;
    const Json &candidates = field(record, "candidates");
    if (!candidates.is_array())
        return rows;
    const QString winnerId = text(field(record, "winner_id"));
    for (const Json &c : candidates)
        if (c.is_object())
            rows.push_back(&c);
    std::stable_sort(rows.begin(), rows.end(), [&](const Json *a, const Json *b) {
        const QString ia = text(field(*a, "id"));
        const QString ib = text(field(*b, "id"));
        const int wa = ia == winnerId ? 0 : 1;
        const int wb = ib == winnerId ? 0 : 1;
        if (wa != wb)
            return wa < wb;
        const double oa = -pyFloat(field(*a, "overall_tps"));
        const double ob = -pyFloat(field(*b, "overall_tps"));
        if (oa != ob)
            return oa < ob;
        return py::less(ia, ib);
    });
    return rows;
}

QString candidateLabel(const Json &candidate)
{
    return text(field(candidate, "label"), text(field(candidate, "id"), QStringLiteral("candidate")));
}

QString formatTps(const Json &value)
{
    const double parsed = pyFloat(value);
    return parsed > 0.0 ? f2(parsed) : QStringLiteral("—");
}

QString formatTps(const Json *candidate, const char *key)
{
    return candidate != nullptr ? formatTps(field(*candidate, key)) : formatTps(Json());
}

QString settingsCaption(const Json &candidate, bool pub)
{
    const Json &settings = candidateSettings(candidate);
    if (settings.empty())
        return QString();
    const auto value = [&](const char *key) {
        const Json *v = py::get(settings, key);
        return publicText(v != nullptr ? *v : Json("—"), pub, QStringLiteral("—"));
    };
    QStringList parts{QStringLiteral("threads ") + value("threads") + QStringLiteral(" / ") + value("batch_threads"),
                      QStringLiteral("batch ") + value("batch") + QStringLiteral(" / ") + value("ubatch")};
    const long long draft = pyInteger(field(settings, "draft_n_max"));
    if (draft != 0)
        parts << QStringLiteral("draft ") + QString::number(draft);
    return parts.join(QStringLiteral(" · "));
}

QString winnerSettingsText(const Json *candidate)
{
    const Json &settings = candidate != nullptr ? candidateSettings(*candidate) : candidateSettings(Json());
    if (settings.empty())
        return QStringLiteral("—");
    QString t = QStringLiteral("threads ") + getOrDash(settings, "threads") + QStringLiteral(" / batch threads ")
        + getOrDash(settings, "batch_threads") + QStringLiteral(" · batch ") + getOrDash(settings, "batch")
        + QStringLiteral(" / ubatch ") + getOrDash(settings, "ubatch");
    const long long draft = pyInteger(field(settings, "draft_n_max"));
    if (draft != 0)
        t += QStringLiteral(" · draft n-max ") + QString::number(draft);
    return t;
}

QString throughputChart(const Json &record, const QString &chartId, bool pub)
{
    std::vector<const Json *> rows;
    for (const Json *row : candidateRows(record))
        if (!py::truthy(field(*row, "error")))
            rows.push_back(row);
    if (rows.size() > size_t(kMaxChartCandidates))
        rows.resize(kMaxChartCandidates);
    if (rows.empty())
        return QStringLiteral("<p class=\"muted\">No valid candidate timings to graph.</p>");
    struct Metric {
        const char *label;
        const char *field;
        const char *css;
    };
    const Metric metrics[] = {{"PP", "prompt_tps", "bar-pp"},
                              {"Decode", "generation_tps", "bar-decode"},
                              {"End-to-end", "overall_tps", "bar-overall"}};
    double maxima[3] = {0.0, 0.0, 0.0};
    for (int m = 0; m < 3; ++m)
        for (const Json *row : rows)
            maxima[m] = std::max(maxima[m], pyFloat(field(*row, metrics[m].field)));
    const QString winnerId = text(field(record, "winner_id"));
    QString groups;
    for (const Json *row : rows) {
        const QString identifier = displayText(record, candidateLabel(*row), pub);
        const bool winner = text(field(*row, "id")) == winnerId;
        QString bars;
        for (int m = 0; m < 3; ++m) {
            const double value = pyFloat(field(*row, metrics[m].field));
            const double height = maxima[m] > 0.0 ? value / maxima[m] * 100.0 : 0.0;
            const QString label = QString::fromLatin1(metrics[m].label);
            bars += QStringLiteral("<div class=\"mini-metric\"><span class=\"bar-number\">") + f1(value)
                + QStringLiteral("</span><div class=\"bar-stage\"><div class=\"vertical-bar ")
                + QString::fromLatin1(metrics[m].css) + QStringLiteral("\" style=\"height:") + f3(height)
                + QStringLiteral("%\" title=\"") + E(label) + QStringLiteral(": ") + f2(value)
                + QStringLiteral(" tok/s\"></div></div><span class=\"bar-caption\">") + E(label)
                + QStringLiteral("</span></div>");
        }
        const QString caption = settingsCaption(*row, pub);
        groups += QStringLiteral("<div class=\"candidate-column") + (winner ? QStringLiteral(" is-winner") : QString())
            + QStringLiteral("\"><div class=\"candidate-bars\">") + bars
            + QStringLiteral("</div><div class=\"column-label\"><b>") + (winner ? QStringLiteral("★ ") : QString())
            + E(identifier) + QStringLiteral("</b>")
            + (caption.isEmpty() ? QString() : QStringLiteral("<br><span>") + E(caption) + QStringLiteral("</span>"))
            + QStringLiteral("</div></div>");
    }
    const QString titleId = QStringLiteral("throughput-title-") + chartId;
    const QString descId = QStringLiteral("throughput-desc-") + chartId;
    return QStringLiteral("<div class=\"vertical-scroll chart\" role=\"img\" aria-labelledby=\"") + titleId
        + QLatin1Char(' ') + descId + QStringLiteral("\" tabindex=\"0\"><span class=\"sr-only\" id=\"") + titleId
        + QStringLiteral("\">Candidate throughput comparison</span><span class=\"sr-only\" id=\"") + descId
        + QStringLiteral("\">Vertical prompt processing, decode, and end-to-end bars. Candidates are side by side; "
                         "each metric is normalized only against the same metric.</span><div class=\"candidate-chart\">")
        + groups + QStringLiteral("</div></div>");
}

QString acceptanceChart(const Json &record, const QString &chartId, bool pub)
{
    struct Row {
        const Json *candidate;
        Acceptance a;
    };
    std::vector<Row> rows;
    for (const Json *c : candidateRows(record)) {
        const Acceptance a = acceptanceOf(c);
        if (a.drafted > 0)
            rows.push_back({c, a});
    }
    if (rows.empty())
        return QStringLiteral("<p class=\"muted\">This run reported no drafted-token counters. "
                              "Throughput remains available above.</p>");
    const QString winnerId = text(field(record, "winner_id"));
    QString columns;
    for (size_t i = 0; i < rows.size() && i < size_t(kMaxChartCandidates); ++i) {
        const Row &r = rows[i];
        const QString label = displayText(record, candidateLabel(*r.candidate), pub);
        const bool winner = text(field(*r.candidate, "id")) == winnerId;
        columns += QStringLiteral("<div class=\"acceptance-column\"><span class=\"bar-number\">") + f1(r.a.ratio * 100)
            + QStringLiteral("%</span><div class=\"bar-stage acceptance-stage\"><div class=\"vertical-bar bar-accept\" "
                             "style=\"height:")
            + f3(r.a.ratio * 100) + QStringLiteral("%\" title=\"") + QString::number(r.a.accepted) + QLatin1Char('/')
            + QString::number(r.a.drafted) + QStringLiteral(" accepted (") + f1(r.a.ratio * 100)
            + QStringLiteral("%)\"></div></div><div class=\"column-label\"><b>")
            + (winner ? QStringLiteral("★ ") : QString()) + E(label) + QStringLiteral("</b><br><span>")
            + QString::number(r.a.accepted) + QLatin1Char('/') + QString::number(r.a.drafted)
            + QStringLiteral("</span></div></div>");
    }
    const QString titleId = QStringLiteral("acceptance-title-") + chartId;
    const QString descId = QStringLiteral("acceptance-desc-") + chartId;
    return QStringLiteral("<div class=\"vertical-scroll chart\" role=\"img\" aria-labelledby=\"") + titleId
        + QLatin1Char(' ') + descId + QStringLiteral("\" tabindex=\"0\"><span class=\"sr-only\" id=\"") + titleId
        + QStringLiteral("\">Drafted-token acceptance</span><span class=\"sr-only\" id=\"") + descId
        + QStringLiteral("\">Vertical acceptance percentage bars for side-by-side candidates.</span>"
                         "<div class=\"acceptance-chart\">")
        + columns + QStringLiteral("</div></div>");
}

double median(std::vector<double> values)
{
    std::sort(values.begin(), values.end());
    const size_t n = values.size();
    if (n % 2 == 1)
        return values[n / 2];
    return (values[n / 2 - 1] + values[n / 2]) / 2.0;
}

QString samplesSummary(const Json &candidate)
{
    const Json &samples = field(candidate, "samples");
    if (!samples.is_array())
        return QStringLiteral("—");
    std::vector<double> pp, decode, elapsed;
    for (const Json &s : samples) {
        if (!s.is_object())
            continue;
        pp.push_back(pyFloat(field(s, "prompt_tps")));
        decode.push_back(pyFloat(field(s, "generation_tps")));
        elapsed.push_back(pyFloat(field(s, "elapsed_s")));
    }
    if (pp.empty())
        return QStringLiteral("—");
    return QString::number(pp.size()) + QStringLiteral(" sample(s); median PP ") + f2(median(pp))
        + QStringLiteral(", decode ") + f2(median(decode)) + QStringLiteral(" tok/s, wall ") + f2(median(elapsed))
        + QLatin1Char('s');
}

QString acceptanceText(const Acceptance &a)
{
    return a.drafted != 0 ? f1(a.ratio * 100) + QStringLiteral("% (") + QString::number(a.accepted) + QLatin1Char('/')
            + QString::number(a.drafted) + QLatin1Char(')')
                          : QStringLiteral("—");
}

QString candidateTable(const Json &record, bool pub)
{
    const QString winnerId = text(field(record, "winner_id"));
    QString rows;
    for (const Json *c : candidateRows(record)) {
        const Json &settings = candidateSettings(*c);
        const Acceptance a = acceptanceOf(c);
        const QString identifier = displayText(record, candidateLabel(*c), pub);
        const bool winner = text(field(*c, "id")) == winnerId;
        const QString error = displayText(record, field(*c, "error"), pub);
        const QString cls = winner ? QStringLiteral(" class=\"winner\"")
                                   : (error.isEmpty() ? QString() : QStringLiteral(" class=\"failed\""));
        const QString settingsText = publicText(
            QStringLiteral("threads ") + getOrDash(settings, "threads") + QStringLiteral(" / batch threads ")
                + getOrDash(settings, "batch_threads") + QStringLiteral("; batch ") + getOrDash(settings, "batch")
                + QStringLiteral(" / ubatch ") + getOrDash(settings, "ubatch") + QStringLiteral("; draft n-max ")
                + getOrDash(settings, "draft_n_max"),
            pub);
        rows += QStringLiteral("<tr") + cls + QStringLiteral("><td>") + (winner ? QStringLiteral("★ ") : QString())
            + E(identifier) + QStringLiteral("</td><td>") + E(settingsText) + QStringLiteral("</td><td>")
            + formatTps(c, "prompt_tps") + QStringLiteral("</td><td>") + formatTps(c, "generation_tps")
            + QStringLiteral("</td><td>") + formatTps(c, "overall_tps") + QStringLiteral("</td><td>")
            + formatTps(c, "inference_s") + QStringLiteral("</td><td>") + acceptanceText(a)
            + QStringLiteral("</td><td>") + E(samplesSummary(*c)) + QStringLiteral("</td><td>")
            + (error.isEmpty() ? QStringLiteral("—") : E(error)) + QStringLiteral("</td></tr>");
    }
    if (rows.isEmpty())
        rows = QStringLiteral("<tr><td colspan=\"9\">No candidate details were stored.</td></tr>");
    return QStringLiteral(
               "<div class=\"table-wrap\" role=\"region\" aria-label=\"All candidate runs\" tabindex=\"0\"><table>"
               "<caption class=\"sr-only\">All benchmark candidates and their measured settings</caption><thead><tr>"
               "<th scope=\"col\">Candidate</th><th scope=\"col\">Runtime settings</th><th scope=\"col\">PP tok/s</th>"
               "<th scope=\"col\">Decode tok/s</th><th scope=\"col\">End-to-end tok/s</th><th scope=\"col\">Inference s</th>"
               "<th scope=\"col\">Draft acceptance</th><th scope=\"col\">Samples</th><th scope=\"col\">Error</th>"
               "</tr></thead><tbody>")
        + rows + QStringLiteral("</tbody></table></div>");
}

QString qualityText(const Json &record, bool pub)
{
    const Json &quality = field(record, "quality_frozen");
    if (!quality.is_object())
        return QStringLiteral("—");
    QStringList parts;
    for (const char *key : {"cache_k", "cache_v", "flash_attn", "ngl", "n_cpu_moe", "tensor_split", "main_gpu",
                            "rope_scaling", "rope_factor"})
        if (quality.contains(key))
            parts << QString::fromLatin1(key) + QLatin1Char('=') + strOf(quality.at(key));
    return publicText(parts.join(QStringLiteral(", ")), pub);
}

// `{value:.4g}`
QString g4(double v) { return cformat("%.4g", v); }

QString winnerLabelOf(const Json &record, const Json *winner, bool pub)
{
    return displayText(record,
                       winner != nullptr ? text(field(*winner, "label"), text(field(*winner, "id"), QStringLiteral("—")))
                                         : QStringLiteral("—"),
                       pub);
}

QString recordDetail(const Json &record, int index, bool pub)
{
    const QString model = modelDisplay(record, pub);
    const QString target = targetText(record, pub);
    const QString backend = backendDisplay(record, pub);
    const QString drafter = drafterText(record, pub);
    const long long context = pyInteger(field(record, "desired_context"));
    const double fraction = pyFloat(field(record, "prompt_context_fraction"));
    const double elapsed = pyFloat(field(record, "elapsed_s"));
    const Json *winner = winnerOf(record);
    const QString winnerLabel = winnerLabelOf(record, winner, pub);
    const bool failed = !text(field(record, "error")).isEmpty() || text(field(record, "status")) == QLatin1String("failed");
    const QString status = failed ? QStringLiteral("Failed") : QStringLiteral("Measured");
    const QString summary = model + QStringLiteral(" · ") + target + QStringLiteral(" · ") + backend
        + QStringLiteral(" · ") + drafter + QStringLiteral(" · ctx ") + thousands(context)
        + QStringLiteral(" · winner ") + winnerLabel;
    const QString rawPath = text(field(record, "model_path"));
    const QString path = pub ? pathName(rawPath) : rawPath;
    const QString rawRuntime = text(field(record, "runtime_binary"));
    const QString runtime = pub ? pathName(rawRuntime) : rawRuntime;
    const QString build = publicText(field(record, "runtime_build"), pub, QStringLiteral("—"));
    QString strategy = displayText(record, field(record, "search_strategy"), pub);
    if (strategy.isEmpty())
        strategy = QStringLiteral("legacy/full");
    QString confidence = displayText(record, field(record, "profile_confidence"), pub);
    if (confidence.isEmpty())
        confidence = QStringLiteral("unknown confidence");
    QString decision = displayText(record, field(record, "reason"), pub);
    if (decision.isEmpty())
        decision = QStringLiteral("—");
    const QString idx = QString::number(index);
    return QStringLiteral("<details class=\"run\" id=\"run-") + idx
        + QStringLiteral("\"><summary><span class=\"summary-copy\">") + E(summary)
        + QStringLiteral("</span><span class=\"status-pill ")
        + (failed ? QStringLiteral("failed-pill") : QStringLiteral("measured-pill")) + QStringLiteral("\">") + status
        + QStringLiteral("</span></summary><div class=\"run-body\"><div class=\"facts\"><div><b>")
        + (pub ? QStringLiteral("Model file") : QStringLiteral("Model path")) + QStringLiteral("</b><span>")
        + E(path.isEmpty() ? QStringLiteral("—") : path)
        + QStringLiteral("</span></div><div><b>Workload</b><span>") + g4(fraction * 100)
        + QStringLiteral("% context · ") + QString::number(pyInteger(field(record, "generated_token_target")))
        + QStringLiteral(" decode target</span></div><div><b>Elapsed</b><span>") + f1(elapsed)
        + QStringLiteral("s</span></div><div><b>Strategy</b><span>") + E(strategy) + QStringLiteral(" · ")
        + E(confidence) + QStringLiteral("</span></div><div><b>Runtime</b><span>") + E(backend)
        + QStringLiteral(" · ") + E(runtime.isEmpty() ? QStringLiteral("—") : runtime) + QStringLiteral(" · build ")
        + E(build) + QStringLiteral("</span></div><div><b>Decision</b><span>") + E(decision)
        + QStringLiteral("</span></div><div class=\"wide\"><b>Frozen quality/placement</b><span>")
        + E(qualityText(record, pub)) + QStringLiteral("</span></div></div><h4>All candidate runs</h4>")
        + candidateTable(record, pub) + QStringLiteral("</div></details>");
}

QString summaryTable(const std::vector<const Json *> &records, bool pub)
{
    QString rows;
    int index = 0;
    for (const Json *record : records) {
        ++index;
        const Json *winner = winnerOf(*record);
        const Acceptance a = acceptanceOf(winner);
        const QString model = modelDisplay(*record, pub);
        const QString target = targetText(*record, pub);
        const QString drafter = drafterText(*record, pub);
        // `if winner` - an empty dict is falsy.
        const Json *truthyWinner = winner != nullptr && !winner->empty() ? winner : nullptr;
        const QString winnerLabel = winnerLabelOf(*record, truthyWinner, pub);
        const QString settingsText = publicText(winnerSettingsText(winner), pub);
        rows += QStringLiteral("<tr><td><a href=\"#run-") + QString::number(index) + QStringLiteral("\">") + E(model)
            + QStringLiteral("</a></td><td>") + E(target) + QStringLiteral("</td><td>")
            + E(backendDisplay(*record, pub)) + QStringLiteral("</td><td>") + E(drafter) + QStringLiteral("</td><td>")
            + thousands(pyInteger(field(*record, "desired_context"))) + QStringLiteral("</td><td>") + E(winnerLabel)
            + QStringLiteral("</td><td class=\"settings-cell\">") + E(settingsText) + QStringLiteral("</td><td>")
            + formatTps(truthyWinner, "prompt_tps") + QStringLiteral("</td><td>")
            + formatTps(truthyWinner, "generation_tps") + QStringLiteral("</td><td>")
            + formatTps(truthyWinner, "overall_tps") + QStringLiteral("</td><td>") + acceptanceText(a)
            + QStringLiteral("</td></tr>");
    }
    if (rows.isEmpty())
        rows = QStringLiteral("<tr><td colspan=\"11\">No saved benchmark runs.</td></tr>");
    return QStringLiteral(
               "<div class=\"table-wrap\" role=\"region\" aria-label=\"Benchmark winner overview\" tabindex=\"0\"><table>"
               "<caption class=\"sr-only\">Winning result for every saved benchmark run</caption><thead><tr>"
               "<th scope=\"col\">Model</th><th scope=\"col\">Mode</th>"
               "<th scope=\"col\">Backend / build</th><th scope=\"col\">Drafter</th><th scope=\"col\">Context</th>"
               "<th scope=\"col\">Winner</th>"
               "<th scope=\"col\">Applied settings</th><th scope=\"col\">PP tok/s</th>"
               "<th scope=\"col\">Decode tok/s</th><th scope=\"col\">End-to-end tok/s</th>"
               "<th scope=\"col\">Draft acceptance</th>"
               "</tr></thead><tbody>")
        + rows + QStringLiteral("</tbody></table></div>");
}

struct WinnerRow {
    const Json *record;
    const Json *winner;
};

bool hasErrorOrMissing(const Json *winner)
{
    return winner == nullptr || py::truthy(field(*winner, "error"));
}

// _representative_winners(): one fastest end-to-end winner lane per model.
std::vector<WinnerRow> representativeWinners(const std::vector<const Json *> &records)
{
    std::vector<QString> order; // dict insertion order
    QHash<QString, WinnerRow> chosen;
    const auto score = [](const Json *w) {
        return std::make_tuple(pyFloat(field(*w, "overall_tps")), pyFloat(field(*w, "generation_tps")),
                               pyFloat(field(*w, "prompt_tps")));
    };
    for (const Json *record : records) {
        const Json *winner = winnerOf(*record);
        if (hasErrorOrMissing(winner))
            continue;
        const QString key = casefold(modelName(*record));
        const auto it = chosen.find(key);
        const auto current = it != chosen.end() ? score(it->winner) : std::make_tuple(-1.0, -1.0, -1.0);
        if (score(winner) > current) {
            if (it == chosen.end())
                order.push_back(key);
            chosen.insert(key, {record, winner});
        }
    }
    std::vector<WinnerRow> rows;
    for (const QString &key : order)
        rows.push_back(chosen.value(key));
    std::stable_sort(rows.begin(), rows.end(), [](const WinnerRow &a, const WinnerRow &b) {
        return py::less(casefold(modelName(*a.record)), casefold(modelName(*b.record)));
    });
    return rows;
}

QString settingCell(const Json &settings, const char *key, bool pub)
{
    const Json *v = py::get(settings, key);
    return E(publicText(v != nullptr ? *v : Json("—"), pub));
}

QString bestSettingsSection(const std::vector<const Json *> &records, bool pub)
{
    const std::vector<WinnerRow> rows = representativeWinners(records);
    if (rows.empty())
        return QString();
    QHash<QString, int> lanesByModel;
    for (const Json *record : records)
        lanesByModel[casefold(modelName(*record))] += 1;
    QString cards;
    for (const WinnerRow &row : rows) {
        const Json &record = *row.record;
        const Json &winner = *row.winner;
        const QString model = modelDisplay(record, pub);
        const QString target = targetText(record, pub);
        const QString backend = backendDisplay(record, pub);
        const QString drafter = drafterText(record, pub);
        const Json &settings = candidateSettings(winner);
        const Acceptance a = acceptanceOf(&winner);
        const int laneCount = lanesByModel.value(casefold(modelName(record)), 1);
        const long long draftDepth = pyInteger(field(settings, "draft_n_max"));
        QString chips;
        for (const QString &chip : {target, backend, drafter})
            if (!chip.isEmpty())
                chips += QStringLiteral("<span>") + E(chip) + QStringLiteral("</span>");
        const QString settingCells =
            QStringLiteral("<div><span>Threads</span><b>") + settingCell(settings, "threads", pub) + QStringLiteral(" / ")
            + settingCell(settings, "batch_threads", pub) + QStringLiteral("</b></div><div><span>Batch / ubatch</span><b>")
            + settingCell(settings, "batch", pub) + QStringLiteral(" / ") + settingCell(settings, "ubatch", pub)
            + QStringLiteral("</b></div><div><span>Draft n-max</span><b>")
            + (draftDepth != 0 ? QString::number(draftDepth) : QStringLiteral("off"))
            + QStringLiteral("</b></div><div><span>Context</span><b>")
            + thousands(pyInteger(field(record, "desired_context"))) + QStringLiteral("</b></div>");
        QString metrics = QStringLiteral("<div class=\"best-metric pp\"><span>PP</span><b>")
            + formatTps(field(winner, "prompt_tps"))
            + QStringLiteral("</b></div><div class=\"best-metric decode\"><span>Decode</span><b>")
            + formatTps(field(winner, "generation_tps"))
            + QStringLiteral("</b></div><div class=\"best-metric overall\"><span>End-to-end</span><b>")
            + formatTps(field(winner, "overall_tps")) + QStringLiteral("</b></div>");
        if (a.drafted != 0)
            metrics += QStringLiteral("<div class=\"best-metric accept\"><span>Accepted</span><b>")
                + cformat("%.0f", a.ratio * 100) + QStringLiteral("%</b></div>");
        cards += QStringLiteral("<article class=\"best-card\"><header><h4>") + E(model)
            + QStringLiteral("</h4><p class=\"best-lane\">") + chips + QStringLiteral("<span class=\"lane-count\">")
            + QString::number(laneCount) + QStringLiteral(" lane(s) measured</span></p></header>"
                                                          "<div class=\"best-metrics\">")
            + metrics + QStringLiteral("</div><div class=\"best-settings\">") + settingCells
            + QStringLiteral("</div></article>");
    }
    return QStringLiteral("<section class=\"best-section\" id=\"best-settings\" aria-labelledby=\"best-settings-title\">"
                          "<div class=\"subsection-heading\"><div><span class=\"section-kicker\">Apply these</span>"
                          "<h3 id=\"best-settings-title\">Recommended settings per model</h3></div>"
                          "<p>The fastest measured lane for each model and the exact runtime settings that won it. "
                          "Everything else in this report is the evidence behind these numbers.</p></div>"
                          "<div class=\"best-grid\">")
        + cards + QStringLiteral("</div></section>");
}

QString winnerOverview(const std::vector<const Json *> &records, const QString &chartId, bool pub)
{
    const std::vector<WinnerRow> rows = representativeWinners(records);
    if (rows.empty())
        return QStringLiteral("<p class=\"muted\">No valid winning timings to compare.</p>");
    struct Metric {
        const char *label;
        const char *field;
        const char *css;
    };
    const Metric metrics[] = {{"Prompt processing", "prompt_tps", "bar-pp"},
                              {"Decode", "generation_tps", "bar-decode"},
                              {"End-to-end", "overall_tps", "bar-overall"}};
    QString panels;
    for (int m = 0; m < 3; ++m) {
        double maximum = 0.0;
        for (const WinnerRow &row : rows)
            maximum = std::max(maximum, pyFloat(field(*row.winner, metrics[m].field)));
        const QString metricLabel = QString::fromLatin1(metrics[m].label);
        QString columns;
        for (const WinnerRow &row : rows) {
            const double value = pyFloat(field(*row.winner, metrics[m].field));
            const double height = maximum > 0.0 ? value / maximum * 100.0 : 0.0;
            const QString model = modelDisplay(*row.record, pub);
            const QString target = targetText(*row.record, pub);
            const QString backend = backendDisplay(*row.record, pub);
            const QString drafter = drafterText(*row.record, pub);
            QString lane = target + QStringLiteral(" · ") + backend;
            if (casefold(drafter) != QLatin1String("no drafter"))
                lane += QStringLiteral(" · ") + drafter;
            columns += QStringLiteral("<div class=\"model-column\"><span class=\"bar-number\">") + f1(value)
                + QStringLiteral("</span><div class=\"bar-stage overview-stage\"><div class=\"vertical-bar ")
                + QString::fromLatin1(metrics[m].css) + QStringLiteral("\" style=\"height:") + f3(height)
                + QStringLiteral("%\" title=\"") + E(model) + QStringLiteral(" · ") + E(metricLabel)
                + QStringLiteral(": ") + f2(value) + QStringLiteral(" tok/s\"></div></div><div class=\"column-label\"><b>")
                + E(model) + QStringLiteral("</b><br><span>") + E(lane) + QStringLiteral("</span></div></div>");
        }
        const QString titleId = QStringLiteral("overview-") + chartId + QLatin1Char('-') + QString::number(m);
        const QString descId = titleId + QStringLiteral("-desc");
        panels += QStringLiteral("<section class=\"metric-panel\"><h4 id=\"") + titleId + QStringLiteral("\">")
            + E(metricLabel) + QStringLiteral(" <small>tok/s</small></h4><span class=\"sr-only\" id=\"") + descId
            + QStringLiteral("\">The fastest end-to-end winner lane for each model, aligned across all three metric "
                             "panels.</span><div class=\"overview-chart\" role=\"img\" aria-labelledby=\"")
            + titleId + QLatin1Char(' ') + descId + QStringLiteral("\"><div class=\"model-chart\">") + columns
            + QStringLiteral("</div></div></section>");
    }
    const int chartWidth = std::max<int>(1, int(rows.size())) * 154 + 8;
    return QStringLiteral("<div class=\"overview-note\"><b>Fastest lane per model.</b> The report picks "
                          "each model’s highest end-to-end winner and keeps that exact lane aligned "
                          "for PP, decode, and end-to-end. Scroll the stacked panels together; each "
                          "model stays in the same column. Each panel has its own scale.</div>"
                          "<div class=\"overview-scroll\" role=\"region\" "
                          "aria-label=\"Synchronized model metric charts\" tabindex=\"0\">"
                          "<div class=\"overview-grid\" style=\"width:max(100%,")
        + QString::number(chartWidth) + QStringLiteral("px)\">") + panels + QStringLiteral("</div></div>");
}

QString winnerAcceptanceOverview(const std::vector<const Json *> &records, const QString &chartId, bool pub)
{
    struct Chosen {
        const Json *record;
        Acceptance a;
    };
    std::vector<QString> order;
    QHash<QString, Chosen> chosen;
    for (const Json *record : records) {
        const Json *winner = winnerOf(*record);
        if (hasErrorOrMissing(winner))
            continue;
        const Acceptance a = acceptanceOf(winner);
        if (a.drafted <= 0)
            continue;
        const QString key = casefold(modelName(*record));
        const auto it = chosen.find(key);
        if (it == chosen.end()
            || std::make_tuple(a.ratio, a.accepted, a.drafted) > std::make_tuple(it->a.ratio, it->a.accepted, it->a.drafted)) {
            if (it == chosen.end())
                order.push_back(key);
            chosen.insert(key, {record, a});
        }
    }
    std::vector<Chosen> rows;
    for (const QString &key : order)
        rows.push_back(chosen.value(key));
    std::stable_sort(rows.begin(), rows.end(), [](const Chosen &x, const Chosen &y) {
        return py::less(casefold(modelName(*x.record)), casefold(modelName(*y.record)));
    });
    if (rows.empty())
        return QString();
    QString columns;
    for (const Chosen &row : rows) {
        const QString model = modelDisplay(*row.record, pub);
        const QString target = targetText(*row.record, pub);
        const QString backend = backendDisplay(*row.record, pub);
        const QString counts = QString::number(row.a.accepted) + QLatin1Char('/') + QString::number(row.a.drafted);
        columns += QStringLiteral("<div class=\"acceptance-column\"><span class=\"bar-number\">") + f1(row.a.ratio * 100)
            + QStringLiteral("%</span><div class=\"bar-stage acceptance-stage\"><div class=\"vertical-bar bar-accept\" "
                             "style=\"height:")
            + f3(row.a.ratio * 100) + QStringLiteral("%\" title=\"") + E(model) + QStringLiteral(": ") + counts
            + QStringLiteral(" accepted\"></div></div><div class=\"column-label\"><b>") + E(model)
            + QStringLiteral("</b><br><span>") + E(target) + QStringLiteral(" · ") + E(backend) + QStringLiteral(" · ")
            + counts + QStringLiteral("</span></div></div>");
    }
    const QString titleId = QStringLiteral("winner-acceptance-") + chartId;
    const QString descId = titleId + QStringLiteral("-desc");
    const int chartWidth = std::max<int>(1, int(rows.size())) * 154 + 8;
    return QStringLiteral("<section class=\"acceptance-overview-panel\"><h4 id=\"") + titleId
        + QStringLiteral("\">Best winning speculative acceptance <small>%</small></h4><p class=\"muted\" id=\"") + descId
        + QStringLiteral("\">Highest winning drafted-token acceptance per model. Compare it with throughput; acceptance "
                         "alone is not speed.</p><div class=\"acceptance-overview-scroll\" role=\"region\" "
                         "aria-label=\"Winning drafted-token acceptance chart\" tabindex=\"0\">"
                         "<div class=\"acceptance-chart\" style=\"width:max(100%,")
        + QString::number(chartWidth) + QStringLiteral("px)\" role=\"img\" aria-labelledby=\"") + titleId
        + QLatin1Char(' ') + descId + QStringLiteral("\">") + columns + QStringLiteral("</div></div></section>");
}

QString leaderTail(const Json &record, bool pub)
{
    return QStringLiteral("<span>") + E(modelDisplay(record, pub)) + QStringLiteral("<br>") + E(targetText(record, pub))
        + QStringLiteral(" · ") + E(backendDisplay(record, pub)) + QStringLiteral("</span></div></article>");
}

QString leaderCards(const std::vector<const Json *> &records, bool pub)
{
    std::vector<WinnerRow> valid;
    for (const Json *record : records) {
        const Json *winner = winnerOf(*record);
        if (!hasErrorOrMissing(winner))
            valid.push_back({record, winner});
    }
    if (valid.empty())
        return QStringLiteral("<p class=\"muted\">No successful winner metrics are available yet.</p>");
    QString cards;
    struct Metric {
        const char *token;
        const char *label;
        const char *field;
        const char *css;
    };
    const Metric metrics[] = {{"PP", "Fastest prompt processing", "prompt_tps", "pp"},
                              {"TG", "Fastest decode", "generation_tps", "decode"},
                              {"E2E", "Fastest end-to-end", "overall_tps", "overall"}};
    for (const Metric &m : metrics) {
        // max() keeps the first of several equal maxima.
        const WinnerRow *best = &valid.front();
        for (const WinnerRow &row : valid)
            if (pyFloat(field(*row.winner, m.field)) > pyFloat(field(*best->winner, m.field)))
                best = &row;
        const double value = pyFloat(field(*best->winner, m.field));
        cards += QStringLiteral("<article class=\"leader-card\"><span class=\"metric-token ") + QString::fromLatin1(m.css)
            + QStringLiteral("\">") + QString::fromLatin1(m.token) + QStringLiteral("</span><div><span class=\"leader-label\">")
            + QString::fromLatin1(m.label) + QStringLiteral("</span><strong>") + f2(value)
            + QStringLiteral(" <small>tok/s</small></strong>") + leaderTail(*best->record, pub);
    }
    const WinnerRow *ctx = &valid.front();
    for (const WinnerRow &row : valid)
        if (pyInteger(field(*row.record, "desired_context")) > pyInteger(field(*ctx->record, "desired_context")))
            ctx = &row;
    cards += QStringLiteral("<article class=\"leader-card\"><span class=\"metric-token context\">CTX</span><div>"
                            "<span class=\"leader-label\">Largest measured context</span><strong>")
        + thousands(pyInteger(field(*ctx->record, "desired_context"))) + QStringLiteral(" <small>tokens</small></strong>")
        + leaderTail(*ctx->record, pub);

    const Json *accRecord = nullptr;
    Acceptance best;
    for (const WinnerRow &row : valid) {
        const Acceptance a = acceptanceOf(row.winner);
        if (a.drafted <= 0)
            continue;
        if (accRecord == nullptr
            || std::make_tuple(a.ratio, a.accepted, a.drafted) > std::make_tuple(best.ratio, best.accepted, best.drafted)) {
            accRecord = row.record;
            best = a;
        }
    }
    if (accRecord != nullptr)
        cards += QStringLiteral("<article class=\"leader-card\"><span class=\"metric-token acceptance\">MTP</span><div>"
                                "<span class=\"leader-label\">Highest winning acceptance</span><strong>")
            + f1(best.ratio * 100) + QStringLiteral("% <small>") + QString::number(best.accepted) + QLatin1Char('/')
            + QString::number(best.drafted) + QStringLiteral("</small></strong>") + leaderTail(*accRecord, pub);
    return QStringLiteral("<div class=\"leader-grid\">") + cards + QStringLiteral("</div>");
}

// `hardware.get("total_ram_gb") or hardware.get("ram_gb")`
const Json &ramValue(const Json &hardware)
{
    const Json &total = field(hardware, "total_ram_gb");
    return py::truthy(total) ? total : field(hardware, "ram_gb");
}

std::vector<const Json *> gpusOf(const Json &hardware)
{
    std::vector<const Json *> gpus;
    const Json &raw = field(hardware, "gpus");
    if (raw.is_array())
        for (const Json &g : raw)
            if (g.is_object())
                gpus.push_back(&g);
    return gpus;
}

// Python round(x, 2) for the signature (only used for equality).
QString round2(double x)
{
    return QString::number(std::nearbyint(x * 100.0) / 100.0, 'g', 17);
}

QString hardwareOverview(const std::vector<const Json *> &records, bool pub)
{
    struct Profile {
        QString signature;
        const Json *hardware;
        int count;
    };
    std::vector<Profile> profiles; // dict: insertion order, value replaced
    for (const Json *record : records) {
        const Json &hardware = field(*record, "hardware");
        if (!hardware.is_object())
            continue;
        QStringList sig{text(field(hardware, "os")), text(field(hardware, "cpu")),
                        QString::number(pyInteger(field(hardware, "physical_cores"))),
                        QString::number(pyInteger(field(hardware, "logical_cores"))),
                        round2(pyFloat(ramValue(hardware)))};
        for (const Json *gpu : gpusOf(hardware))
            sig << text(field(*gpu, "name")) << QString::number(pyInteger(field(*gpu, "vram_mb")));
        const QString signature = sig.join(QChar(0x1f));
        auto it = std::find_if(profiles.begin(), profiles.end(),
                               [&](const Profile &p) { return p.signature == signature; });
        if (it == profiles.end())
            profiles.push_back({signature, &hardware, 1});
        else {
            it->hardware = &hardware;
            it->count += 1;
        }
    }
    if (profiles.empty())
        return QStringLiteral("<section class=\"hardware-section\" id=\"hardware\"><div class=\"section-heading\">"
                              "<div><span class=\"section-kicker\">Test platform</span><h2>Hardware snapshot</h2></div></div>"
                              "<p class=\"muted\">Older records did not include a hardware snapshot.</p></section>");
    std::stable_sort(profiles.begin(), profiles.end(), [](const Profile &a, const Profile &b) {
        return py::less(casefold(text(field(*a.hardware, "cpu"))), casefold(text(field(*b.hardware, "cpu"))));
    });
    QString cards;
    int profileIndex = 0;
    for (const Profile &profile : profiles) {
        ++profileIndex;
        const Json &hardware = *profile.hardware;
        const std::vector<const Json *> gpus = gpusOf(hardware);
        QString gpuItems;
        for (const Json *gpu : gpus)
            gpuItems += QStringLiteral("<li><span class=\"device-dot\"></span><div><b>")
                + E(publicText(field(*gpu, "name"), pub, QStringLiteral("Unknown GPU"))) + QStringLiteral("</b><span>")
                + f1(double(pyInteger(field(*gpu, "vram_mb"))) / 1024.0) + QStringLiteral(" GiB VRAM</span></div></li>");
        if (gpuItems.isEmpty())
            gpuItems = QStringLiteral("<li><span class=\"device-dot cpu-dot\"></span><div><b>CPU-only</b>"
                                      "<span>No GPU snapshot stored</span></div></li>");
        const double ram = pyFloat(ramValue(hardware));
        const QString ramHtml = ram > 0.0 ? QStringLiteral("<div class=\"hardware-stat\"><span>RAM</span><b>") + f1(ram)
                + QStringLiteral(" GiB</b></div>")
                                          : QString();
        const QString idx = QString::number(profileIndex);
        const QString count = QString::number(profile.count);
        cards += QStringLiteral("<article class=\"hardware-card\" aria-labelledby=\"hardware-profile-") + idx
            + QStringLiteral("\"><div class=\"hardware-card-head\"><span class=\"hardware-index\">")
            + QStringLiteral("%1").arg(profileIndex, 2, 10, QLatin1Char('0'))
            + QStringLiteral("</span><div><h3 id=\"hardware-profile-") + idx + QStringLiteral("\">")
            + E(publicText(field(hardware, "os"), pub, QStringLiteral("Unknown OS"))) + QStringLiteral("</h3><p>")
            + count + QStringLiteral(" measured run(s) with this stored snapshot</p></div></div>"
                                     "<div class=\"hardware-cpu\"><span>CPU</span><b>")
            + E(publicText(field(hardware, "cpu"), pub, QStringLiteral("Unknown CPU"))) + QStringLiteral("</b><small>")
            + QString::number(pyInteger(field(hardware, "physical_cores"))) + QStringLiteral(" physical / ")
            + QString::number(pyInteger(field(hardware, "logical_cores")))
            + QStringLiteral(" logical cores</small></div><div class=\"hardware-stats\">"
                             "<div class=\"hardware-stat\"><span>GPU count</span><b>")
            + QString::number(gpus.size()) + QStringLiteral("</b></div>") + ramHtml
            + QStringLiteral("<div class=\"hardware-stat\"><span>Recorded lanes</span><b>") + count
            + QStringLiteral("</b></div></div><ul class=\"gpu-list\">") + gpuItems + QStringLiteral("</ul></article>");
    }
    return QStringLiteral("<section class=\"hardware-section\" id=\"hardware\"><div class=\"section-heading\">"
                          "<div><span class=\"section-kicker\">Test platform</span><h2>Hardware snapshot</h2></div>"
                          "<p>Static hardware captured with successful benchmark evidence.</p></div>"
                          "<div class=\"hardware-grid\">")
        + cards + QStringLiteral("</div></section>");
}

bool hasChartData(const Json &record)
{
    for (const Json *c : candidateRows(record)) {
        if (py::truthy(field(*c, "error")))
            continue;
        for (const char *key : {"prompt_tps", "generation_tps", "overall_tps"})
            if (pyFloat(field(*c, key)) > 0.0)
                return true;
        if (acceptanceOf(c).drafted > 0)
            return true;
    }
    return false;
}

QString runChartCard(const Json &record, int index, bool pub)
{
    const QString model = modelDisplay(record, pub);
    const QString target = targetText(record, pub);
    const QString backend = backendDisplay(record, pub);
    const QString drafter = drafterText(record, pub);
    const QString winnerLabel = winnerLabelOf(record, winnerOf(record), pub);
    const QString idx = QString::number(index);
    const QString titleId = QStringLiteral("run-chart-title-") + idx;
    return QStringLiteral("<article class=\"run-chart-card\" aria-labelledby=\"") + titleId
        + QStringLiteral("\"><header class=\"run-chart-head\"><div><h6 id=\"") + titleId + QStringLiteral("\"><a href=\"#run-")
        + idx + QStringLiteral("\">") + E(model) + QStringLiteral("</a></h6><p>Winner: ") + E(winnerLabel)
        + QStringLiteral("</p></div><div class=\"chips\"><span>") + E(target) + QStringLiteral("</span><span>") + E(backend)
        + QStringLiteral("</span><span>") + E(drafter)
        + QStringLiteral("</span></div></header><div class=\"chart-pair\"><div><p class=\"chart-label\">Candidate throughput</p>")
        + throughputChart(record, QStringLiteral("run-") + idx, pub)
        + QStringLiteral("</div><div><p class=\"chart-label\">Draft acceptance</p>")
        + acceptanceChart(record, QStringLiteral("run-") + idx, pub) + QStringLiteral("</div></div></article>");
}

struct Indexed {
    int index;
    const Json *record;
};

QString runChartGroups(const std::vector<Indexed> &indexed, const QString &testType, bool pub)
{
    std::vector<Indexed> chartRows;
    for (const Indexed &row : indexed)
        if (hasChartData(*row.record))
            chartRows.push_back(row);
    if (chartRows.empty())
        return QStringLiteral("<p class=\"muted\">No successful candidate diagrams for this workload.</p>");
    QStringList keys;
    QHash<QString, std::vector<Indexed>> grouped;
    QHash<QString, QString> displayNames;
    for (const Indexed &row : chartRows) {
        const QString key = casefold(modelName(*row.record));
        if (!grouped.contains(key)) {
            keys << key;
            displayNames.insert(key, modelDisplay(*row.record, pub));
        }
        grouped[key].push_back(row);
    }
    std::sort(keys.begin(), keys.end(), [](const QString &a, const QString &b) { return py::less(a, b); });
    QString groups;
    int groupIndex = 0;
    for (const QString &key : keys) {
        ++groupIndex;
        const QString headingId = QStringLiteral("run-chart-model-") + testType + QLatin1Char('-') + QString::number(groupIndex);
        QString cards;
        for (const Indexed &row : grouped.value(key))
            cards += runChartCard(*row.record, row.index, pub);
        groups += QStringLiteral("<section class=\"model-chart-group\" aria-labelledby=\"") + headingId
            + QStringLiteral("\"><div class=\"model-group-heading\"><h5 id=\"") + headingId + QStringLiteral("\">")
            + E(displayNames.value(key)) + QStringLiteral("</h5><span>") + QString::number(grouped.value(key).size())
            + QStringLiteral(" measured lane(s)</span></div><div class=\"run-chart-grid\">") + cards
            + QStringLiteral("</div></section>");
    }
    const qsizetype omitted = qsizetype(indexed.size()) - qsizetype(chartRows.size());
    const QString omittedNote = omitted != 0
        ? QStringLiteral("<p class=\"muted\">") + QString::number(omitted)
            + QStringLiteral(" failed run(s) have no diagram and remain in the detailed evidence below.</p>")
        : QString();
    return omittedNote + groups;
}

// _flatten_records(): copies with benchmark_type set, sorted for display.
std::vector<Json> flattenRecords(const Json &recordsByTest)
{
    std::vector<Json> records;
    for (const QString &testType : kTestOrder) {
        const Json &list = field(recordsByTest, py::s(testType).c_str());
        if (!list.is_array())
            continue;
        for (const Json &raw : list) {
            if (!raw.is_object())
                continue;
            Json item = raw;
            item["benchmark_type"] = py::s(testType);
            records.push_back(std::move(item));
        }
    }
    struct Key {
        int type;
        QString model;
        int target;
        QString drafter;
    };
    const auto keyOf = [](const Json &r) {
        const qsizetype type = kTestOrder.indexOf(text(field(r, "benchmark_type"), QStringLiteral("custom")));
        return Key{int(type), casefold(modelName(r)), targetOrder(text(field(r, "performance_target"))),
                   casefold(text(field(r, "drafter_label")))};
    };
    std::vector<std::pair<Key, size_t>> keyed;
    for (size_t i = 0; i < records.size(); ++i)
        keyed.push_back({keyOf(records[i]), i});
    std::stable_sort(keyed.begin(), keyed.end(), [](const auto &a, const auto &b) {
        const Key &x = a.first;
        const Key &y = b.first;
        if (x.type != y.type)
            return x.type < y.type;
        if (x.model != y.model)
            return py::less(x.model, y.model);
        if (x.target != y.target)
            return x.target < y.target;
        return py::less(x.drafter, y.drafter);
    });
    std::vector<Json> sorted;
    sorted.reserve(records.size());
    for (const auto &k : keyed)
        sorted.push_back(std::move(records[k.second]));
    return sorted;
}

const char *const kCss =
#include "report/PerformanceReportCss.inc"
    ;

// generated.astimezone(timezone.utc).isoformat(timespec="seconds")
QString isoSecondsUtc(const QDateTime &generated)
{
    return generated.toUTC().toString(QStringLiteral("yyyy-MM-ddTHH:mm:ss")) + QStringLiteral("+00:00");
}

// --- public report validation (html.parser.HTMLParser subset) ---------------

QString unescapeHtml(const QString &value)
{
    if (!value.contains(QLatin1Char('&')))
        return value;
    static const QHash<QString, QString> named = {
        {QStringLiteral("amp"), QStringLiteral("&")},   {QStringLiteral("lt"), QStringLiteral("<")},
        {QStringLiteral("gt"), QStringLiteral(">")},    {QStringLiteral("quot"), QStringLiteral("\"")},
        {QStringLiteral("apos"), QStringLiteral("'")},  {QStringLiteral("nbsp"), QString(QChar(0xa0))},
        {QStringLiteral("sol"), QStringLiteral("/")},   {QStringLiteral("bsol"), QStringLiteral("\\")},
        {QStringLiteral("colon"), QStringLiteral(":")}, {QStringLiteral("period"), QStringLiteral(".")},
    };
    static const QRegularExpression ref(QStringLiteral(R"(&(#[0-9]+;?|#[xX][0-9a-fA-F]+;?|[A-Za-z][A-Za-z0-9]*;?))"));
    QString out;
    qsizetype pos = 0;
    auto it = ref.globalMatch(value);
    while (it.hasNext()) {
        const auto m = it.next();
        out += value.mid(pos, m.capturedStart() - pos);
        QString body = m.captured(1);
        const bool semi = body.endsWith(QLatin1Char(';'));
        if (semi)
            body.chop(1);
        QString replacement;
        bool ok = false;
        if (body.startsWith(QLatin1Char('#'))) {
            const bool hex = body.size() > 1 && (body[1] == QLatin1Char('x') || body[1] == QLatin1Char('X'));
            const uint cp = body.mid(hex ? 2 : 1).toUInt(&ok, hex ? 16 : 10);
            if (ok && cp > 0 && cp <= 0x10ffff && !(cp >= 0xd800 && cp <= 0xdfff)) {
                const char32_t c[] = {char32_t(cp)};
                replacement = QString::fromUcs4(c, 1);
            } else if (ok) {
                replacement = QString(QChar(0xfffd));
            }
        } else if (named.contains(body) && (semi || body == QLatin1String("amp") || body == QLatin1String("lt")
                                            || body == QLatin1String("gt") || body == QLatin1String("quot"))) {
            replacement = named.value(body);
            ok = true;
        }
        out += ok ? replacement : m.captured(0);
        pos = m.capturedEnd();
    }
    return out + value.mid(pos);
}

bool containsLocalPath(const QString &value)
{
    if (value.isEmpty())
        return false;
    for (const QRegularExpression &pattern : publicPathPatterns())
        if (pattern.match(value).hasMatch())
            return true;
    return false;
}

bool isTagNameStart(QChar c)
{
    return (c >= QLatin1Char('a') && c <= QLatin1Char('z')) || (c >= QLatin1Char('A') && c <= QLatin1Char('Z'));
}

// Scans text, comments and attribute values like _PublicReportPathScanner.
bool htmlHasLocalPath(const QString &html)
{
    const qsizetype n = html.size();
    qsizetype i = 0;
    QString data;
    const auto flush = [&]() {
        const bool found = containsLocalPath(unescapeHtml(data));
        data.clear();
        return found;
    };
    while (i < n) {
        if (html[i] != QLatin1Char('<')) {
            const qsizetype j = html.indexOf(QLatin1Char('<'), i);
            const qsizetype end = j < 0 ? n : j;
            data += html.mid(i, end - i);
            i = end;
            continue;
        }
        if (html.mid(i, 4) == QLatin1String("<!--")) {
            if (flush())
                return true;
            const qsizetype end = html.indexOf(QLatin1String("-->"), i + 4);
            if (containsLocalPath(html.mid(i + 4, (end < 0 ? n : end) - i - 4)))
                return true;
            i = end < 0 ? n : end + 3;
            continue;
        }
        const QChar next = i + 1 < n ? html[i + 1] : QChar();
        if (next == QLatin1Char('!') || next == QLatin1Char('?')
            || (next == QLatin1Char('/') && i + 2 < n && isTagNameStart(html[i + 2]))) {
            if (flush())
                return true;
            const qsizetype end = html.indexOf(QLatin1Char('>'), i);
            i = end < 0 ? n : end + 1;
            continue;
        }
        if (!isTagNameStart(next)) {
            data += html[i];
            ++i;
            continue;
        }
        if (flush())
            return true;
        qsizetype k = i + 1;
        while (k < n && !html[k].isSpace() && html[k] != QLatin1Char('>') && html[k] != QLatin1Char('/'))
            ++k;
        const QString tag = html.mid(i + 1, k - i - 1).toLower();
        while (k < n && html[k] != QLatin1Char('>')) {
            if (html[k].isSpace() || html[k] == QLatin1Char('/')) {
                ++k;
                continue;
            }
            const qsizetype nameStart = k;
            while (k < n && !html[k].isSpace() && html[k] != QLatin1Char('=') && html[k] != QLatin1Char('>')
                   && !(html[k] == QLatin1Char('/') && k > nameStart))
                ++k;
            while (k < n && html[k].isSpace())
                ++k;
            if (k < n && html[k] == QLatin1Char('=')) {
                ++k;
                while (k < n && html[k].isSpace())
                    ++k;
                QString value;
                if (k < n && (html[k] == QLatin1Char('"') || html[k] == QLatin1Char('\''))) {
                    const QChar quote = html[k];
                    const qsizetype close = html.indexOf(quote, k + 1);
                    value = html.mid(k + 1, (close < 0 ? n : close) - k - 1);
                    k = close < 0 ? n : close + 1;
                } else {
                    const qsizetype start = k;
                    while (k < n && !html[k].isSpace() && html[k] != QLatin1Char('>'))
                        ++k;
                    value = html.mid(start, k - start);
                }
                if (containsLocalPath(unescapeHtml(value)))
                    return true;
            }
        }
        i = k < n ? k + 1 : n;
        if (tag == QLatin1String("style") || tag == QLatin1String("script")) {
            const qsizetype close = html.indexOf(QStringLiteral("</") + tag, i, Qt::CaseInsensitive);
            const qsizetype end = close < 0 ? n : close;
            if (containsLocalPath(html.mid(i, end - i)))
                return true;
            i = end;
        }
    }
    return flush();
}

QString writeHtml(const QString &path, const QString &html)
{
    QString error;
    if (!QDir().mkpath(QFileInfo(path).absolutePath()))
        return QStringLiteral("could not create %1").arg(QFileInfo(path).absolutePath());
    if (!writeFileAtomically(path, html.toUtf8(), false, &error))
        return error.isEmpty() ? QStringLiteral("could not write %1").arg(path) : error;
    return QString();
}

} // namespace

QString redactLocalPaths(const QString &value)
{
    QString t = text(value);
    for (const QRegularExpression &pattern : publicPathPatterns())
        t.replace(pattern, kPublicPathMarker);
    return t;
}

std::optional<QString> validatePublicReportHtml(const QString &html)
{
    if (casefold(html).contains(QLatin1String("<script")))
        return QStringLiteral("public benchmark report must not contain scripts");
    if (htmlHasLocalPath(html))
        return QStringLiteral("public benchmark report contains a machine-local path");
    return std::nullopt;
}

std::optional<QString> buildPerformanceReportHtml(const Json &recordsByTest, const QDateTime &generatedAt, bool pub,
                                                  QString *error)
{
    const QDateTime generated = generatedAt.isValid() ? generatedAt : QDateTime::currentDateTimeUtc();
    const std::vector<Json> storage = flattenRecords(recordsByTest);
    std::vector<const Json *> records;
    for (const Json &r : storage)
        records.push_back(&r);
    QString visualSections;
    QString detailSections;
    for (const QString &testType : kTestOrder) {
        std::vector<Indexed> typed;
        std::vector<const Json *> rawRecords;
        for (size_t i = 0; i < records.size(); ++i) {
            if (text(field(*records[i], "benchmark_type")) == testType) {
                typed.push_back({int(i) + 1, records[i]});
                rawRecords.push_back(records[i]);
            }
        }
        const QString count = QString::number(typed.size());
        const QString title = E(testTitle(testType));
        QString body;
        if (!typed.empty())
            body = winnerOverview(rawRecords, testType, pub) + winnerAcceptanceOverview(rawRecords, testType, pub)
                + QStringLiteral("<details class=\"candidate-diagrams\"><summary><span class=\"section-kicker\">Every "
                                 "successful lane</span><span class=\"summary-title\">Candidate comparison diagrams · ")
                + count
                + QStringLiteral(" run(s)</span><span class=\"summary-hint\">Throughput and drafted-token acceptance for "
                                 "every measured candidate, ranked fastest first.</span></summary>")
                + runChartGroups(typed, testType, pub) + QStringLiteral("</details>");
        else
            body = QStringLiteral("<p class=\"empty-state\">No saved runs for this workload.</p>");
        visualSections += QStringLiteral("<section class=\"visual-workload\" id=\"charts-") + testType
            + QStringLiteral("\" aria-labelledby=\"charts-") + testType
            + QStringLiteral("-title\"><div class=\"workload-heading\"><div><span class=\"section-kicker\">") + count
            + QStringLiteral(" saved run(s)</span><h3 id=\"charts-") + testType + QStringLiteral("-title\">") + title
            + QStringLiteral("</h3></div><a class=\"detail-jump\" href=\"#details-") + testType
            + QStringLiteral("\">Jump to evidence ↓</a></div>") + body + QStringLiteral("</section>");
        QString details;
        for (const Indexed &row : typed)
            details += recordDetail(*row.record, row.index, pub);
        detailSections += QStringLiteral("<section class=\"detail-workload\" id=\"details-") + testType
            + QStringLiteral("\" aria-labelledby=\"details-") + testType
            + QStringLiteral("-title\"><div class=\"workload-heading\"><div><span class=\"section-kicker\">") + count
            + QStringLiteral(" complete record(s)</span><h3 id=\"details-") + testType + QStringLiteral("-title\">") + title
            + QStringLiteral("</h3></div></div>")
            + (details.isEmpty() ? QStringLiteral("<p class=\"empty-state\">No saved runs for this workload.</p>") : details)
            + QStringLiteral("</section>");
    }

    const QString generatedText = isoSecondsUtc(generated);
    QSet<QString> models;
    QSet<QString> backendLabels;
    long long candidates = 0;
    long long failedCandidates = 0;
    for (const Json *record : records) {
        models.insert(casefold(modelName(*record)));
        const QString backend = backendDisplay(*record, pub);
        if (backend != QLatin1String("Unknown"))
            backendLabels.insert(backend);
        const Json &list = field(*record, "candidates");
        if (!list.is_array())
            continue;
        for (const Json &c : list) {
            if (!c.is_object())
                continue;
            ++candidates;
            if (!text(field(c, "error")).isEmpty())
                ++failedCandidates;
        }
    }
    const QString version = E(QStringLiteral(AUTOTUNER_APP_VERSION));
    const QString reportBadge = pub ? QStringLiteral("Public benchmark snapshot") : QStringLiteral("Local benchmark evidence");
    const QString heroCopy = pub ? QStringLiteral("Measured llama.cpp performance across models, modes, runtimes, and "
                                                  "speculative heads on the hardware shown below.")
                                 : QStringLiteral("Measured llama.cpp performance across every saved model, mode, runtime, "
                                                  "and speculative head.");
    const QString privacyNote = pub ? QStringLiteral("<span class=\"privacy-note\">Public-safe export · local filesystem "
                                                     "paths omitted</span>")
                                    : QString();
    const QString footerSource =
        pub ? QStringLiteral(" · <a href=\"https://github.com/DaWasteh/Auto-Tuner\">AutoTuner source</a>") : QString();
    const QString html =
        QStringLiteral("<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
                       "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
                       "<meta name=\"description\" content=\"Measured AutoTuner llama.cpp benchmark results across models "
                       "and runtimes on real hardware.\">"
                       "<meta name=\"theme-color\" content=\"#0b1018\">"
                       "<meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; style-src "
                       "'unsafe-inline'; img-src data:; base-uri 'none'; form-action 'none'\">"
                       "<title>AutoTuner benchmark dashboard</title><style>")
        + QString::fromUtf8(kCss)
        + QStringLiteral("</style></head><body><a class=\"skip-link\" href=\"#content\">Skip to benchmark content</a>"
                         "<main id=\"content\"><header class=\"hero\"><div class=\"hero-top\"><div class=\"eyebrow\">"
                         "Measured llama.cpp evidence</div><span class=\"report-badge\">")
        + reportBadge
        + QStringLiteral("</span></div><h1>AutoTuner benchmark dashboard</h1>"
                         "<p class=\"muted\">Historical measurements retain their recorded runtime and KV settings. "
                         "AutoTuner v5.4.3 defaults to Q8 KV where feasible; older Q4/F16 results "
                         "are not measurements of that new policy.</p><p class=\"hero-copy\">")
        + heroCopy + QStringLiteral("</p><p class=\"muted\">Generated ") + E(generatedText)
        + QStringLiteral(" · AutoTuner v") + version + QStringLiteral(" · dependency-free HTML</p>") + privacyNote
        + QStringLiteral("<div class=\"kpis\"><div class=\"kpi\"><b>") + QString::number(models.size())
        + QStringLiteral("</b><span>models</span></div><div class=\"kpi\"><b>") + QString::number(records.size())
        + QStringLiteral("</b><span>saved runs</span></div><div class=\"kpi\"><b>") + QString::number(candidates)
        + QStringLiteral("</b><span>candidate runs</span></div><div class=\"kpi\"><b>") + QString::number(failedCandidates)
        + QStringLiteral("</b><span>failed candidates retained</span></div><div class=\"kpi\"><b>")
        + QString::number(backendLabels.size())
        + QStringLiteral("</b><span>backend/build lanes</span></div></div></header>"
                         "<nav class=\"report-nav\" aria-label=\"Report sections\">"
                         "<a href=\"#hardware\">Hardware</a><a href=\"#visual-dashboard\">Highlights</a>"
                         "<a href=\"#best-settings\">Best settings</a>"
                         "<a href=\"#charts-fast\">Quick charts</a><a href=\"#charts-quick\">Standard charts</a>"
                         "<a href=\"#winner-overview\">Winner table</a><a href=\"#run-details\">Run details</a></nav>")
        + hardwareOverview(records, pub)
        + QStringLiteral("<section class=\"visual-dashboard\" id=\"visual-dashboard\" "
                         "aria-labelledby=\"visual-dashboard-title\"><div class=\"section-heading dashboard-head\"><div>"
                         "<span class=\"section-kicker\">Charts first</span>"
                         "<h2 id=\"visual-dashboard-title\">Visual performance overview</h2></div>"
                         "<p>Fastest per-model lanes first, followed by every successful candidate comparison. Complete "
                         "text and tables stay below.</p></div>")
        + leaderCards(records, pub)
        + QStringLiteral("<p class=\"metric-legend\" aria-label=\"Metric legend\">"
                         "<span><i class=\"swatch bar-pp\"></i>PP = prompt processing tok/s</span>"
                         "<span><i class=\"swatch bar-decode\"></i>Decode = generated tok/s</span>"
                         "<span><i class=\"swatch bar-overall\"></i>End-to-end = whole request tok/s</span>"
                         "<span><i class=\"swatch bar-accept\"></i>Accepted = drafted tokens kept</span></p>")
        + bestSettingsSection(records, pub) + visualSections
        + QStringLiteral(
            "</section><section class=\"results-section\" id=\"run-details\" aria-labelledby=\"run-details-title\">"
            "<div class=\"section-heading\"><div><span class=\"section-kicker\">Tables &amp; expandable evidence</span>"
            "<h2 id=\"run-details-title\">Results and run details</h2></div>"
            "<p>Use the compact table for scanning, then open only the records you need.</p></div>"
            "<p class=\"callout method-callout\"><b>How to read this report:</b> vertical bars place models and candidates "
            "side by side. Compare heights only within one metric panel. Each saved model/performance-mode/backend/drafter "
            "run expands below into every measured candidate, including failed settings. ★ marks the applied winner. "
            "Prompt processing, decode, end-to-end throughput, and drafted-token acceptance use native llama.cpp response "
            "timings/counters. Legacy 25% records are classified as Custom.</p>"
            "<h3 id=\"winner-overview\">Winner overview table</h3>")
        + summaryTable(records, pub) + detailSections
        + QStringLiteral("</section><footer class=\"report-footer\">Generated by AutoTuner v") + version + footerSource
        + QStringLiteral("</footer></main></body></html>");
    if (pub) {
        if (const auto invalid = validatePublicReportHtml(html)) {
            if (error != nullptr)
                *error = *invalid;
            return std::nullopt;
        }
    }
    return html;
}

QString writePublicPerformanceReport(const Json &recordsByTest, const QString &destination, const QDateTime &generatedAt,
                                     QString *error)
{
    QString failure;
    const auto html = buildPerformanceReportHtml(
        recordsByTest, generatedAt.isValid() ? generatedAt : QDateTime::currentDateTimeUtc(), true, &failure);
    if (!html) {
        if (error != nullptr)
            *error = failure;
        return QString();
    }
    failure = writeHtml(destination, *html);
    if (!failure.isEmpty()) {
        if (error != nullptr)
            *error = failure;
        return QString();
    }
    return destination;
}

QString pyPathName(const QString &path)
{
#ifdef Q_OS_WIN
    QString p = path;
    p.replace(QLatin1Char('/'), QLatin1Char('\\'));
    QStringList parts;
    if (p.startsWith(QLatin1String("\\\\"))) {
        // UNC: \\server\share is the anchor, never the name.
        parts = p.mid(2).split(QLatin1Char('\\'));
        parts = parts.mid(2);
    } else {
        if (p.size() >= 2 && p[1] == QLatin1Char(':'))
            p = p.mid(2);
        parts = p.split(QLatin1Char('\\'));
    }
#else
    const QStringList parts = path.split(QLatin1Char('/'));
#endif
    for (auto it = parts.crbegin(); it != parts.crend(); ++it)
        if (!it->isEmpty() && *it != QLatin1String("."))
            return *it;
    return QString();
}

Json performanceRecordsForModel(const Json &recordsByTest, const QString &modelPath, long long sizeBytes,
                                const QString &modelName)
{
    const QString exactKey = settings::favoriteModelKey(modelPath);
    const QString expectedName = casefold(pyPathName(modelPath));
    QSet<long long> expectedSizes{std::max(0LL, sizeBytes)};
    const QFileInfo info(modelPath);
    if (info.exists())
        expectedSizes.insert(std::max<long long>(0, info.size()));
    expectedSizes.remove(0);
    Json selected = Json::object();
    for (const QString &testType : kTestOrder) {
        Json &out = selected[py::s(testType)] = Json::array();
        const Json &raw = field(recordsByTest, py::s(testType).c_str());
        if (!raw.is_array())
            continue;
        for (const Json &record : raw) {
            if (!record.is_object())
                continue;
            const QString rawPath = text(field(record, "model_path"));
            if (!rawPath.isEmpty() && settings::favoriteModelKey(rawPath) == exactKey) {
                out.push_back(record);
                continue;
            }
            // max(0, int(record.get("model_size", 0) or 0)), 0 where int() raises
            const Json *sizeValue = py::get(record, "model_size");
            long long recordSize = 0;
            if (sizeValue != nullptr && py::truthy(*sizeValue))
                recordSize = std::max(0LL, py::toInt(*sizeValue).value_or(0));
            const QString recordFilename = rawPath.isEmpty() ? QString() : casefold(pyPathName(rawPath));
            if (recordSize > 0 && expectedSizes.contains(recordSize) && recordFilename == expectedName) {
                out.push_back(record);
                continue;
            }
            const QString recordName = text(field(record, "model_name"));
            if (rawPath.isEmpty() && recordSize > 0 && expectedSizes.contains(recordSize)
                && casefold(recordName) == casefold(modelName))
                out.push_back(record);
        }
    }
    return selected;
}

QString writePerformanceReport(const Json &recordsByTest, const QString &destination, QString *error)
{
    const QDateTime now = QDateTime::currentDateTimeUtc();
    QString path = destination;
    if (path.isEmpty())
        path = QDir(QDir(appDataDir(false)).filePath(QStringLiteral("reports")))
                   .filePath(now.toString(QStringLiteral("'performance-report-'yyyyMMdd-HHmmss'.html'")));
    const QString html = *buildPerformanceReportHtml(recordsByTest, now);
    QString failure = writeHtml(path, html);
    if (failure.isEmpty())
        failure = writeHtml(QDir(QFileInfo(path).absolutePath()).filePath(QStringLiteral("performance-report-latest.html")),
                            html);
    if (!failure.isEmpty()) {
        if (error != nullptr)
            *error = failure;
        return QString();
    }
    return path;
}

} // namespace autotuner::report
