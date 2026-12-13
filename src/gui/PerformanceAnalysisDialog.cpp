#include "gui/PerformanceAnalysisDialog.h"

#include "gui/GuiCommon.h"
#include "gui/LanguageUi.h"
#include "report/PerformanceReport.h"
#include "settings/AppSettings.h"
#include "tuning/PerformanceTarget.h"

#include <QComboBox>
#include <QDesktopServices>
#include <QDialogButtonBox>
#include <QFrame>
#include <QGridLayout>
#include <QHBoxLayout>
#include <QHash>
#include <QLabel>
#include <QProgressBar>
#include <QPushButton>
#include <QScrollArea>
#include <QTreeWidget>
#include <QUrl>
#include <QVBoxLayout>

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace autotuner::gui {

namespace {

using py::q;

const QStringList kTestOrder = {QStringLiteral("fast"), QStringLiteral("quick"), QStringLiteral("custom")};

QString testTitle(const QString &testType)
{
    if (testType == QLatin1String("fast"))
        return QStringLiteral("⚡ Quick pass · ≤3.125% context");
    if (testType == QLatin1String("quick"))
        return QStringLiteral("✅ Standard performance test · 12.5% context");
    return QString::fromUcs4(U"\U0001F9EA Custom context performance test");
}

const QString &metricHelp(int index)
{
    static const QString help[3] = {
        QStringLiteral("Prompt processing (PP): llama.cpp's native prompt_per_second timing "
                       "after an excluded warm-up (or prompt_n / prompt_ms when the direct "
                       "field is unavailable). The deterministic prompt uses each run's saved "
                       "context fraction. Only Standard is capped at 65,536 prompt tokens; "
                       "Custom is uncapped. Prompt caching is disabled."),
        QStringLiteral("n_decode: llama.cpp's native predicted_per_second timing (or "
                       "predicted_n / predicted_ms fallback). AutoTuner requests 256 "
                       "deterministic decode tokens with EOS ignored and uses the median of "
                       "the accepted samples."),
        QStringLiteral("End-to-end: (prompt tokens + generated tokens) divided by native "
                       "prompt time plus native decode time for this exact workload. This is "
                       "the score used to rank candidates and performance modes."),
    };
    return help[index];
}

const Json &field(const Json &object, const char *key)
{
    static const Json none;
    const Json *v = py::get(object, key);
    return v != nullptr ? *v : none;
}

// str(record.get(key, dflt))
QString strGet(const Json &object, const char *key, const QString &dflt = QString())
{
    const Json *v = py::get(object, key);
    return v != nullptr ? q(py::strFull(*v)) : dflt;
}

// str(record.get(key, "") or dflt)
QString strGetOr(const Json &object, const char *key, const QString &dflt = QString())
{
    const Json *v = py::get(object, key);
    return v != nullptr && py::truthy(*v) ? q(py::strFull(*v)) : dflt;
}

// _positive_float()
double positiveFloat(const Json &value)
{
    const auto parsed = py::toFloat(value);
    return parsed && *parsed > 0.0 && *parsed < INFINITY ? *parsed : 0.0;
}

// _nonnegative_int()
long long nonnegativeInt(const Json &value)
{
    const auto parsed = py::toInt(value);
    return parsed ? std::max(0LL, *parsed) : 0;
}

QString fixed(double value, int decimals)
{
    char buf[512];
    std::snprintf(buf, sizeof buf, "%.*f", decimals, value);
    return QString::fromLatin1(buf);
}

QString thousands(long long n)
{
    QString digits = QString::number(n < 0 ? -n : n);
    for (qsizetype i = digits.size() - 3; i > 0; i -= 3)
        digits.insert(i, QLatin1Char(','));
    return n < 0 ? QLatin1Char('-') + digits : digits;
}

// The candidate the winner metrics come from: first dict whose id matches a
// non-empty winner_id, or the first dict when winner_id is empty.
const Json *winnerCandidate(const Json &record, bool *haveCandidates)
{
    const QString winnerId = strGet(record, "winner_id");
    const Json &candidates = field(record, "candidates");
    *haveCandidates = candidates.is_array();
    if (!candidates.is_array())
        return nullptr;
    for (const Json &c : candidates) {
        if (!c.is_object())
            continue;
        if (!winnerId.isEmpty() && strGet(c, "id") != winnerId)
            continue;
        return &c;
    }
    return nullptr;
}

struct Metrics {
    double prompt = 0.0;
    double decode = 0.0;
    double overall = 0.0;
    double at(int i) const { return i == 0 ? prompt : i == 1 ? decode : overall; }
};

Metrics winnerMetrics(const Json &record)
{
    bool have = false;
    const Json *c = winnerCandidate(record, &have);
    const Json &src = c != nullptr ? *c : record;
    return {positiveFloat(field(src, "prompt_tps")), positiveFloat(field(src, "generation_tps")),
            positiveFloat(field(src, "overall_tps"))};
}

struct Workload {
    long long promptTokens = 0;
    long long generatedTokens = 0;
    int samples = 0;
};

Workload winnerWorkload(const Json &record)
{
    bool have = false;
    const Json *c = winnerCandidate(record, &have);
    if (c == nullptr)
        return {};
    const Json &samples = field(*c, "samples");
    if (!samples.is_array())
        return {};
    const Json *first = nullptr;
    int count = 0;
    for (const Json &s : samples) {
        if (!s.is_object())
            continue;
        if (first == nullptr)
            first = &s;
        ++count;
    }
    if (first == nullptr)
        return {};
    return {nonnegativeInt(field(*first, "prompt_tokens")), nonnegativeInt(field(*first, "generated_tokens")), count};
}

QString pathStem(const QString &name)
{
    const qsizetype dot = name.lastIndexOf(QLatin1Char('.'));
    return dot > 0 && dot < name.size() - 1 ? name.left(dot) : name;
}

QString modelIdentity(const Json &record)
{
    const QString path = strGetOr(record, "model_path").trimmed();
    const QString name = strGetOr(record, "model_name").trimmed();
    if (!path.isEmpty()) {
#ifdef Q_OS_WIN
        return QString(path).replace(QLatin1Char('/'), QLatin1Char('\\')).toLower(); // os.path.normcase
#else
        return path;
#endif
    }
    const QString folded = py::casefold(name);
    return folded.isEmpty() ? QStringLiteral("unknown-model") : folded;
}

QString modelName(const Json &record)
{
    const QString name = strGetOr(record, "model_name").trimmed();
    if (!name.isEmpty())
        return name;
    const QString path = strGetOr(record, "model_path").trimmed();
    return path.isEmpty() ? QStringLiteral("Unknown model") : pathStem(report::pyPathName(path));
}

QProgressBar *metricBar(double value, double maximum, const QString &help)
{
    auto *bar = new QProgressBar;
    bar->setRange(0, 1000);
    const double ratio = value > 0.0 && maximum > 0.0 ? value / maximum : 0.0;
    bar->setValue(std::clamp(int(std::nearbyint(ratio * 1000)), 0, 1000));
    bar->setFormat(value > 0.0 ? fixed(value, 1) + QStringLiteral(" tok/s") : QStringLiteral("no timing"));
    bar->setTextVisible(true);
    bar->setMinimumWidth(180);
    bar->setToolTip(settingTooltip(help, help));
    return bar;
}

const char *const kOrderedSettings[] = {"threads", "batch_threads", "batch", "ubatch", "draft_n_max"};

QString winnerSettingsText(const Json &record)
{
    const Json &settings = field(record, "winner_settings");
    const QString none = QStringLiteral("No winner settings were stored.");
    if (!settings.is_object())
        return none;
    QStringList parts;
    for (const char *key : kOrderedSettings)
        if (settings.contains(key))
            parts << QString::fromLatin1(key) + QLatin1Char('=') + q(py::strFull(settings.at(key)));
    return parts.isEmpty() ? none : parts.join(QStringLiteral(", "));
}

QString candidateSettingsText(const Json &candidate)
{
    const Json &settings = field(candidate, "settings");
    if (!settings.is_object())
        return QStringLiteral("—");
    QStringList keys;
    for (const char *key : kOrderedSettings)
        if (settings.contains(key))
            keys << QString::fromLatin1(key);
    QStringList rest;
    for (auto it = settings.begin(); it != settings.end(); ++it)
        if (!keys.contains(q(it.key())))
            rest << q(it.key());
    std::sort(rest.begin(), rest.end(), [](const QString &a, const QString &b) { return py::less(a, b); });
    keys += rest;
    QStringList parts;
    for (const QString &key : keys)
        parts << key + QLatin1Char('=') + q(py::strFull(settings.at(py::s(key))));
    return parts.isEmpty() ? QStringLiteral("—") : parts.join(QStringLiteral(", "));
}

QList<const Json *> dictCandidates(const Json &record)
{
    QList<const Json *> out;
    const Json &candidates = field(record, "candidates");
    if (candidates.is_array())
        for (const Json &c : candidates)
            if (c.is_object())
                out << &c;
    return out;
}

QString candidateError(const Json &candidate)
{
    return strGetOr(candidate, "error").trimmed();
}

QWidget *candidateTable(const Json &record)
{
    auto *container = new QWidget;
    auto *layout = new QVBoxLayout(container);
    layout->setContentsMargins(0, 4, 0, 8);
    const QList<const Json *> candidates = dictCandidates(record);
    const QString winnerId = strGetOr(record, "winner_id");
    QList<const Json *> successful;
    for (const Json *c : candidates)
        if (candidateError(*c).isEmpty())
            successful << c;
    const int failedCount = int(candidates.size() - successful.size());
    QList<double> overall;
    for (const Json *c : successful)
        if (positiveFloat(field(*c, "overall_tps")) > 0.0)
            overall << positiveFloat(field(*c, "overall_tps"));
    const QString range = overall.isEmpty()
        ? QString()
        : QStringLiteral(" · end-to-end ") + fixed(*std::min_element(overall.begin(), overall.end()), 1)
            + QStringLiteral("–") + fixed(*std::max_element(overall.begin(), overall.end()), 1) + QStringLiteral(" tok/s");
    auto *stats = new QLabel(QStringLiteral("Candidate runs: %1 · successful %2 · failed %3")
                                 .arg(candidates.size())
                                 .arg(successful.size())
                                 .arg(failedCount)
                             + range);
    stats->setObjectName(QStringLiteral("performanceCandidateStats"));
    layout->addWidget(stats);

    auto *tree = new QTreeWidget;
    tree->setObjectName(QStringLiteral("performanceCandidateRuns"));
    tree->setProperty("candidateCount", int(candidates.size()));
    tree->setProperty("failedCandidateCount", failedCount);
    tree->setColumnCount(8);
    tree->setHeaderLabels({QStringLiteral("Status"), QStringLiteral("Candidate"), QStringLiteral("Settings"),
                           QStringLiteral("PP tok/s"), QStringLiteral("Decode tok/s"), QStringLiteral("End-to-end"),
                           QStringLiteral("Samples"), QStringLiteral("Error")});
    tree->setRootIsDecorated(false);
    tree->setAlternatingRowColors(true);
    for (const Json *c : candidates) {
        // str(candidate.get("label") or candidate.get("id") or "candidate")
        QString identifier = QStringLiteral("candidate");
        for (const char *key : {"label", "id"}) {
            const Json *v = py::get(*c, key);
            if (v != nullptr && py::truthy(*v)) {
                identifier = q(py::strFull(*v));
                break;
            }
        }
        const QString error = candidateError(*c);
        const bool isWinner = !winnerId.isEmpty() && strGet(*c, "id") == winnerId;
        const QString status = !error.isEmpty() ? QStringLiteral("Failed")
            : isWinner                          ? QStringLiteral("Winner")
                                                : QStringLiteral("Measured");
        const Json &samples = field(*c, "samples");
        const int sampleCount = samples.is_array() ? int(samples.size()) : 0;
        auto *item = new QTreeWidgetItem(QStringList{
            status, identifier, candidateSettingsText(*c), fixed(positiveFloat(field(*c, "prompt_tps")), 2),
            fixed(positiveFloat(field(*c, "generation_tps")), 2), fixed(positiveFloat(field(*c, "overall_tps")), 2),
            QString::number(sampleCount), error.isEmpty() ? QStringLiteral("—") : error});
        const QString logTail = strGetOr(*c, "log_tail").trimmed();
        if (!logTail.isEmpty())
            item->setToolTip(7, logTail);
        if (const Json &notes = field(*c, "runtime_notes"); notes.is_array() && !notes.empty()) {
            QStringList lines;
            for (const auto &n : notes)
                if (n.is_string())
                    lines << QString::fromStdString(n.get<std::string>());
            item->setToolTip(2, lines.join(QLatin1Char('\n'))); // KV / MoE cache decisions of this candidate
        }
        tree->addTopLevelItem(item);
    }
    if (candidates.isEmpty())
        tree->addTopLevelItem(
            new QTreeWidgetItem(QStringList{QStringLiteral("Unavailable"), QStringLiteral("No candidate details stored")}));
    tree->setMinimumHeight(std::min(280, std::max(100, 54 + 28 * std::max(1, int(candidates.size())))));
    for (int column = 0; column < tree->columnCount(); ++column)
        tree->resizeColumnToContents(column);
    layout->addWidget(tree);
    return container;
}

} // namespace

PerformanceAnalysisDialog::PerformanceAnalysisDialog(const Json &recordsByTest, QWidget *parent, const QString &htmlPath,
                                                     const QString &selectedModelName)
    : QDialog(parent)
{
    setWindowTitle(QStringLiteral("Performance analysis"));
    resize(1100, 760);
    setMinimumSize(760, 520);

    auto *layout = new QVBoxLayout(this);
    const QString scope = py::htmlEscape(selectedModelName.isEmpty() ? QStringLiteral("selected model") : selectedModelName);
    auto *intro = new QLabel(QStringLiteral("<b>Selected model only: ") + scope
                             + QStringLiteral("</b><br>Quick pass, Standard 12.5%, "
                                              "and Custom records are separated below. Every candidate run is shown, "
                                              "including unsuccessful settings and its stored error. The detailed HTML "
                                              "report remains global and includes every model."));
    intro->setTextFormat(Qt::RichText);
    intro->setWordWrap(true);
    layout->addWidget(intro);

    auto *scroll = new QScrollArea;
    scroll->setWidgetResizable(true);
    auto *contents = new QWidget;
    auto *contentsLayout = new QVBoxLayout(contents);
    contentsLayout->setSpacing(14);
    for (const QString &testType : kTestOrder) {
        QList<const Json *> records;
        const Json &raw = field(recordsByTest, py::s(testType).c_str());
        if (raw.is_array())
            for (const Json &r : raw)
                if (r.is_object())
                    records << &r;
        QFrame *tile = buildTestTile(testType, records);
        testTiles.insert(testType, tile);
        recordCountByTest.insert(testType, int(records.size()));
        int candidates = 0;
        int failed = 0;
        for (const Json *record : records)
            for (const Json *c : dictCandidates(*record)) {
                ++candidates;
                if (!candidateError(*c).isEmpty())
                    ++failed;
            }
        candidateCountByTest.insert(testType, candidates);
        failedCandidateCountByTest.insert(testType, failed);
        contentsLayout->addWidget(tile);
    }
    contentsLayout->addStretch(1);
    scroll->setWidget(contents);
    layout->addWidget(scroll, 1);

    auto *buttons = new QDialogButtonBox(QDialogButtonBox::Close);
    if (!htmlPath.isEmpty()) {
        auto *reportButton = new QPushButton(QStringLiteral("Open detailed HTML report"));
        reportButton->setObjectName(QStringLiteral("openPerformanceHtmlReport"));
        connect(reportButton, &QPushButton::clicked, this,
                [htmlPath] { QDesktopServices::openUrl(QUrl::fromLocalFile(htmlPath)); });
        buttons->addButton(reportButton, QDialogButtonBox::ActionRole);
    }
    connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
    if (QPushButton *close = buttons->button(QDialogButtonBox::Close))
        connect(close, &QPushButton::clicked, this, &QDialog::accept);
    layout->addWidget(buttons);
}

void PerformanceAnalysisDialog::addOptimizationRuns(const QList<Json> &runs, const std::function<void(const Json &)> &open)
{
    if (runs.isEmpty())
        return;
    auto *row = new QHBoxLayout;
    auto *label = new QLabel(QStringLiteral("Advanced optimization runs:"));
    auto *combo = new QComboBox;
    combo->setObjectName(QStringLiteral("optimizationRuns"));
    combo->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Fixed);
    for (const Json &run : runs) {
        const QString started = QString::fromStdString(py::strOrEmpty(field(run, "started_at")));
        const QString status = QString::fromStdString(py::strOrEmpty(field(run, "status")));
        const QString mode = QString::fromStdString(py::strOrEmpty(field(field(run, "request"), "mode")));
        combo->addItem(QString::fromUtf8("%1 · %2 · %3")
                           .arg(QString(started).replace(QLatin1Char('T'), QLatin1Char(' ')).left(16), gui::tr(mode),
                                gui::tr(status)));
    }
    label->setBuddy(combo);
    auto *button = new QPushButton(QStringLiteral("Open result"));
    button->setObjectName(QStringLiteral("openOptimizationRun"));
    connect(button, &QPushButton::clicked, this, [this, runs, combo, open] {
        const int i = combo->currentIndex();
        if (i < 0)
            return;
        accept();
        open(runs[i]);
    });
    row->addWidget(label);
    row->addWidget(combo, 1);
    row->addWidget(button);
    qobject_cast<QVBoxLayout *>(layout())->insertLayout(1, row);
}

QFrame *PerformanceAnalysisDialog::buildTestTile(const QString &testType, const QList<const Json *> &records)
{
    auto *tile = new QFrame;
    tile->setObjectName(QStringLiteral("performanceAnalysisTile-") + testType);
    tile->setProperty("benchmarkType", testType);
    tile->setFrameShape(QFrame::StyledPanel);
    auto *tileLayout = new QVBoxLayout(tile);
    auto *title = new QLabel(QStringLiteral("<h2>") + py::htmlEscape(testTitle(testType)) + QStringLiteral("</h2>"));
    title->setTextFormat(Qt::RichText);
    tileLayout->addWidget(title);

    QStringList identities; // dict insertion order
    QHash<QString, QList<const Json *>> grouped;
    QHash<QString, QString> displayNames;
    for (const Json *record : records) {
        const QString identity = modelIdentity(*record);
        if (!grouped.contains(identity)) {
            identities << identity;
            displayNames.insert(identity, modelName(*record));
        }
        grouped[identity] << record;
    }
    QStringList names;
    for (const QString &identity : identities)
        names << displayNames.value(identity);
    std::stable_sort(names.begin(), names.end(),
                     [](const QString &a, const QString &b) { return py::less(py::casefold(a), py::casefold(b)); });
    modelNamesByTest.insert(testType, names);
    long long totalCandidates = 0;
    for (const Json *record : records) {
        const Json &c = field(*record, "candidates");
        if (c.is_array())
            totalCandidates += qsizetype(c.size());
    }
    auto *summary = new QLabel(QStringLiteral("%1 selected model(s) · %2 mode/backend record(s) · %3 candidate run(s). "
                                              "Winner bars are normalized only inside this tile and only against the "
                                              "same metric.")
                                   .arg(identities.size())
                                   .arg(records.size())
                                   .arg(totalCandidates));
    summary->setWordWrap(true);
    tileLayout->addWidget(summary);

    if (records.isEmpty()) {
        auto *empty = new QLabel(QStringLiteral("No saved results for this test yet. Run this test type from "
                                                "Performance test; results for the other tile remain untouched."));
        empty->setWordWrap(true);
        empty->setObjectName(QStringLiteral("performanceAnalysisEmpty"));
        tileLayout->addWidget(empty);
    } else {
        QHash<const Json *, Metrics> metrics;
        double maxima[3] = {0.0, 0.0, 0.0};
        for (const Json *record : records) {
            const Metrics m = winnerMetrics(*record);
            metrics.insert(record, m);
            for (int i = 0; i < 3; ++i)
                maxima[i] = std::max(maxima[i], m.at(i));
        }
        QHash<QString, int> targetOrder;
        const QStringList targets = tuning::listTargetNames();
        for (int i = 0; i < targets.size(); ++i)
            targetOrder.insert(targets[i], i);
        QStringList sortedIdentities = identities;
        std::stable_sort(sortedIdentities.begin(), sortedIdentities.end(), [&](const QString &a, const QString &b) {
            return py::less(py::casefold(displayNames.value(a)), py::casefold(displayNames.value(b)));
        });
        for (const QString &identity : sortedIdentities) {
            QList<const Json *> modelRecords = grouped.value(identity);
            std::stable_sort(modelRecords.begin(), modelRecords.end(), [&](const Json *a, const Json *b) {
                return targetOrder.value(strGet(*a, "performance_target"), 999)
                    < targetOrder.value(strGet(*b, "performance_target"), 999);
            });
            auto *card = new QFrame;
            card->setFrameShape(QFrame::StyledPanel);
            auto *cardLayout = new QVBoxLayout(card);
            cardLayout->addWidget(new QLabel(QStringLiteral("<b>") + py::htmlEscape(displayNames.value(identity))
                                             + QStringLiteral("</b>")));
            const QString modelPath = strGetOr(*modelRecords.front(), "model_path");
            if (!modelPath.isEmpty()) {
                auto *pathLabel = new QLabel(modelPath);
                pathLabel->setObjectName(QStringLiteral("mutedLabel"));
                pathLabel->setTextInteractionFlags(Qt::TextSelectableByMouse);
                cardLayout->addWidget(pathLabel);
            }

            auto *grid = new QGridLayout;
            const QString headers[] = {QStringLiteral("Mode / context"), QStringLiteral("Prompt processing"),
                                       QStringLiteral("n_decode"), QStringLiteral("End-to-end")};
            for (int column = 0; column < 4; ++column) {
                auto *header = new QLabel(QStringLiteral("<b>") + headers[column] + QStringLiteral("</b>"));
                if (column > 0)
                    header->setToolTip(settingTooltip(QStringLiteral("Hover for how this metric is collected."),
                                                      metricHelp(column - 1)));
                grid->addWidget(header, 0, column);
            }
            const Json *fastest = modelRecords.front();
            for (const Json *record : modelRecords)
                if (metrics.value(record).overall > metrics.value(fastest).overall)
                    fastest = record;
            for (int recordIndex = 0; recordIndex < modelRecords.size(); ++recordIndex) {
                const Json &record = *modelRecords[recordIndex];
                const int row = 1 + recordIndex * 2;
                const Metrics m = metrics.value(&record);
                const QString target = strGet(record, "performance_target", QStringLiteral("unknown"));
                const QString drafter = strGetOr(record, "drafter_label", QStringLiteral("No drafter"));
                const QString backend = settings::performanceBackendLabel(strGet(record, "benchmark_backend"));
                const long long context = nonnegativeInt(field(record, "desired_context"));
                const Workload workload = winnerWorkload(record);
                const QString marker = &record == fastest && m.overall > 0 ? QStringLiteral("★ ") : QString();
                QString workloadText = QStringLiteral("ctx ") + thousands(context);
                const double fraction = positiveFloat(field(record, "prompt_context_fraction"));
                if (fraction > 0.0)
                    workloadText += QStringLiteral(" · ") + fixed(fraction * 100, 2) + QLatin1Char('%');
                if (workload.promptTokens != 0 || workload.generatedTokens != 0)
                    workloadText += QStringLiteral(" · prompt ") + thousands(workload.promptTokens)
                        + QStringLiteral(" + decode ") + thousands(workload.generatedTokens);
                const QString runtimeLabel = strGetOr(record, "runtime_label").trimmed();
                const QString backendText = runtimeLabel.isEmpty() ? backend : runtimeLabel;
                auto *modeLabel = new QLabel(marker + py::htmlEscape(target) + QStringLiteral(" · ")
                                             + py::htmlEscape(backendText) + QStringLiteral(" · ")
                                             + py::htmlEscape(drafter) + QStringLiteral("<br><small>") + workloadText
                                             + QStringLiteral("</small>"));
                QString detail = winnerSettingsText(record);
                if (workload.samples != 0)
                    detail += QStringLiteral("; accepted samples=") + QString::number(workload.samples);
                modeLabel->setToolTip(settingTooltip(QStringLiteral("Winning runtime settings and measured workload."), detail));
                grid->addWidget(modeLabel, row, 0);
                for (int i = 0; i < 3; ++i)
                    grid->addWidget(metricBar(m.at(i), maxima[i], metricHelp(i)), row, 1 + i);
                grid->addWidget(candidateTable(record), row + 1, 0, 1, 4);
            }
            cardLayout->addLayout(grid);
            tileLayout->addWidget(card);
        }
    }

    auto *explanation = new QLabel(QStringLiteral("<b>How the metrics are collected</b><br>• ")
                                   + py::htmlEscape(metricHelp(0)) + QStringLiteral("<br>• ")
                                   + py::htmlEscape(metricHelp(1)) + QStringLiteral("<br>• ")
                                   + py::htmlEscape(metricHelp(2))
                                   + QStringLiteral("<br>★ marks the highest winner end-to-end value inside this test "
                                                    "tile. Candidate tables retain every measured and failed setting; use "
                                                    "the Status and Error columns rather than color alone."));
    explanation->setWordWrap(true);
    explanation->setTextFormat(Qt::RichText);
    tileLayout->addWidget(explanation);
    return tile;
}

} // namespace autotuner::gui
