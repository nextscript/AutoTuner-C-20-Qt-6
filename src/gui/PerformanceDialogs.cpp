#include "gui/PerformanceDialogs.h"

#include "gui/GuiCommon.h"
#include "settings/AppSettings.h"
#include "tuning/PerformanceTarget.h"

#include <QAbstractItemView>
#include <QApplication>
#include <QCheckBox>
#include <QCloseEvent>
#include <QComboBox>
#include <QDialogButtonBox>
#include <QDoubleSpinBox>
#include <QFrame>
#include <QGridLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QListWidget>
#include <QPlainTextEdit>
#include <QProgressBar>
#include <QPushButton>
#include <QScreen>
#include <QSpinBox>
#include <QStyle>
#include <QVBoxLayout>

namespace autotuner::gui {

// =============================================================================
// _PerformanceTuneSetupDialog

PerformanceTuneSetupDialog::PerformanceTuneSetupDialog(const QString &modelName, long long defaultContext,
                                                       long long maximumContext, int modelCount, QWidget *parent,
                                                       const QList<PerformanceRuntimeOption> &runtimeOptions)
    : QDialog(parent), m_runtimeOptions(runtimeOptions)
{
    setWindowTitle(QStringLiteral("Performance test options"));
    setModal(true);
    setMinimumWidth(620);
    auto *layout = new QVBoxLayout(this);

    auto *intro = new QLabel(QString::fromUtf8(
                                 "Tune <b>%1</b>. Every selected performance mode gets its own saved Perform profile. By "
                                 "default, every model, llama build, and performance mode uses its own safe maximum "
                                 "context, so a smaller next model cannot inherit an unsafe context from the first. "
                                 "Quick pass uses at most 3.125% context and a 128-token decode window without a global "
                                 "runtime cutoff, so every selected model and mode can finish. Standard uses 12.5% "
                                 "(capped at 65,536 prompt tokens); Custom accepts 0.01–100% without that cap.")
                                 .arg(modelName.toHtmlEscaped()));
    intro->setWordWrap(true);
    layout->addWidget(intro);

    auto *contextGroup = new QGroupBox(QStringLiteral("Context and validation"));
    auto *contextLayout = new QGridLayout(contextGroup);
    contextLayout->addWidget(new QLabel(QStringLiteral("Context policy:")), 0, 0);
    contextModeCombo = new QComboBox;
    contextModeCombo->addItem(QStringLiteral("Safe maximum for each model / build / mode (recommended)"),
                              QStringLiteral("adaptive"));
    contextModeCombo->addItem(QStringLiteral("One fixed context (advanced)"), QStringLiteral("fixed"));
    contextModeCombo->setToolTip(settingTooltip(
        QStringLiteral("Adaptive mode prevents a large first model or Safe profile from forcing the same context onto a "
                       "smaller model or Throughput profile."),
        QStringLiteral("For every suite job AutoTuner recomputes placement, KV precision, runtime buffers, native/YaRN "
                       "limits, and the safe context against the exact selected llama build and its detected backend.")));
    contextLayout->addWidget(contextModeCombo, 0, 1);
    contextLayout->addWidget(new QLabel(QStringLiteral("Fixed context:")), 1, 0);
    contextSpin = new QSpinBox;
    contextSpin->setRange(512, int(std::max<long long>(512, std::min<long long>(10000000, maximumContext))));
    contextSpin->setSingleStep(1024);
    contextSpin->setValue(int(std::max<long long>(512, std::min<long long>(defaultContext, contextSpin->maximum()))));
    contextSpin->setEnabled(false);
    contextSpin->setToolTip(QStringLiteral("Used only in fixed-context mode. Each model is still clamped to its native "
                                           "or explicitly enabled YaRN limit."));
    contextLayout->addWidget(contextSpin, 1, 1);
    contextLayout->addWidget(new QLabel(QStringLiteral("Test workload:")), 2, 0);
    testLengthCombo = new QComboBox;
    testLengthCombo->addItem(QString::fromUtf8("Quick pass — ≤3.125% context (recommended)"), QStringLiteral("fast"));
    testLengthCombo->addItem(QString::fromUtf8("Standard test — 12.5% context"), QStringLiteral("quick"));
    testLengthCombo->addItem(QStringLiteral("Custom context percentage"), QStringLiteral("custom"));
    testLengthCombo->setToolTip(settingTooltip(
        QStringLiteral("Quick pass is the default short search; Standard validates the 12.5% workload; Custom uses the "
                       "exact percentage below."),
        QString::fromUtf8("Quick pass uses at most 16,384 prompt tokens and 128 decode tokens with no overall model/suite "
                          "deadline. Startup and individual HTTP timeouts still detect stuck servers. Standard uses a "
                          "65,536 prompt cap. Custom values from 0.01% through 100% deliberately ignore it.")));
    contextLayout->addWidget(testLengthCombo, 2, 1);
    contextLayout->addWidget(new QLabel(QStringLiteral("Custom context:")), 3, 0);
    customPercentSpin = new QDoubleSpinBox;
    customPercentSpin->setRange(0.01, 100.0);
    customPercentSpin->setDecimals(2);
    customPercentSpin->setSingleStep(0.01);
    customPercentSpin->setSuffix(QStringLiteral(" %"));
    customPercentSpin->setValue(25.0);
    customPercentSpin->setEnabled(false);
    customPercentSpin->setToolTip(QStringLiteral("Custom prompt fraction. Its prompt is limited only by the selected "
                                                 "context minus the 256-token decode window and safety margin."));
    contextLayout->addWidget(customPercentSpin, 3, 1);
    connect(testLengthCombo, &QComboBox::currentIndexChanged, this, [this] { updateTestOptionStates(); });
    connect(contextModeCombo, &QComboBox::currentIndexChanged, this, [this] { updateContextOptionStates(); });
    realValidation = new QCheckBox(QStringLiteral("Try the exact fixed context in the isolated test server"));
    realValidation->setChecked(false);
    realValidation->setToolTip(QStringLiteral(
        "Fixed mode normally clamps the request to the static safe estimate. This advanced option lets the private "
        "benchmark server try the exact fixed value above that estimate; a bounded allocation failure affects only that "
        "job and the suite continues."));
    contextLayout->addWidget(realValidation, 4, 0, 1, 2);
    enableYarn = new QCheckBox(QStringLiteral("Enable YaRN when context exceeds native context"));
    enableYarn->setChecked(false);
    contextLayout->addWidget(enableYarn, 5, 0, 1, 2);
    layout->addWidget(contextGroup);

    auto *buildsGroup = new QGroupBox(QStringLiteral("llama builds (backend-specific profiles)"));
    auto *buildsLayout = new QVBoxLayout(buildsGroup);
    runtimeScopeCombo = new QComboBox;
    runtimeScopeCombo->addItem(QStringLiteral("Test only the active selected build"), QStringLiteral("active"));
    runtimeScopeCombo->addItem(QStringLiteral("Choose one or more installed builds"), QStringLiteral("multiple"));
    runtimeScopeCombo->setEnabled(m_runtimeOptions.size() > 1);
    buildsLayout->addWidget(runtimeScopeCombo);
    runtimeList = new QListWidget;
    runtimeList->setSelectionMode(QAbstractItemView::NoSelection);
    runtimeList->setMaximumHeight(150);
    bool anyActive = false;
    for (qsizetype index = 0; index < m_runtimeOptions.size(); ++index) {
        const PerformanceRuntimeOption &option = m_runtimeOptions[index];
        QString label = option.displayName;
        if (!option.backendHint.isEmpty())
            label = QString::fromUtf8("%1 · %2").arg(settings::performanceBackendLabel(option.backendHint), label);
        if (option.active)
            label += QString::fromUtf8(" · active");
        anyActive = anyActive || option.active;
        auto *item = new QListWidgetItem(label);
        item->setFlags(item->flags() | Qt::ItemIsUserCheckable);
        item->setCheckState(option.active ? Qt::Checked : Qt::Unchecked);
        item->setData(Qt::UserRole, int(index));
        item->setToolTip(option.binary);
        runtimeList->addItem(item);
    }
    if (!m_runtimeOptions.isEmpty() && !anyActive)
        runtimeList->item(0)->setCheckState(Qt::Checked);
    runtimeList->setEnabled(false);
    buildsLayout->addWidget(runtimeList);
    connect(runtimeScopeCombo, &QComboBox::currentIndexChanged, this, [this] { updateRuntimeOptionStates(); });
    auto *buildsHelp = new QLabel(QStringLiteral("HIP, Vulkan, CPU, and other execution backends are measured "
                                                 "independently. Results are saved as separate Perform profiles and are "
                                                 "never reused across backends."));
    buildsHelp->setWordWrap(true);
    buildsLayout->addWidget(buildsHelp);
    layout->addWidget(buildsGroup);

    auto *modesGroup = new QGroupBox(QStringLiteral("Performance modes (independent saved profiles)"));
    auto *modesLayout = new QGridLayout(modesGroup);
    int index = 0;
    for (const QString &name : tuning::listTargetNames()) {
        auto *check = new QCheckBox(name);
        check->setChecked(true);
        if (const auto target = tuning::getTarget(name))
            check->setToolTip(target->description);
        modeChecks.insert(name, check);
        modeOrder << name;
        modesLayout->addWidget(check, index / 2, index % 2);
        ++index;
    }
    layout->addWidget(modesGroup);

    auto *scopeGroup = new QGroupBox(QStringLiteral("Optional extended search"));
    auto *scopeLayout = new QVBoxLayout(scopeGroup);
    tuneMtp = new QCheckBox(QStringLiteral("Tune MTP/draft n-max (adds draft-depth runs)"));
    tuneMtp->setChecked(false);
    scopeLayout->addWidget(tuneMtp);
    testExternalDrafters = new QCheckBox(QStringLiteral("Test every compatible external drafter (Q4/Q8/BF16 etc.)"));
    testExternalDrafters->setChecked(false);
    testExternalDrafters->setEnabled(false);
    connect(tuneMtp, &QCheckBox::toggled, testExternalDrafters, &QCheckBox::setEnabled);
    scopeLayout->addWidget(testExternalDrafters);
    tryBestSettings = new QCheckBox(QStringLiteral("Try only best Settings from a stable Quick pass"));
    tryBestSettings->setChecked(false);
    tryBestSettings->setEnabled(false);
    tryBestSettings->setToolTip(QStringLiteral(
        "Opt-in conservative shortlist: baseline, top finalists, and thread/batch representatives are remeasured at "
        "the full workload. Missing, noisy, or single-sample Quick evidence automatically falls back to the full "
        "search."));
    scopeLayout->addWidget(tryBestSettings);
    allModels = new QCheckBox(QStringLiteral("Run all benchmarkable scanned models (%1 found)").arg(std::max(1, modelCount)));
    allModels->setChecked(false);
    scopeLayout->addWidget(allModels);
    rerunAllModels = new QCheckBox(QStringLiteral("Reset old measured data, then rerun all"));
    rerunAllModels->setChecked(false);
    rerunAllModels->setEnabled(false);
    rerunAllModels->setToolTip(QStringLiteral(
        "After final confirmation, atomically deletes all old Quick, Standard, and Custom evidence plus measured Perform "
        "backend profiles for the selected models/modes before any llama-server starts. Custom user profiles remain. "
        "Interruption leaves only newly completed checkpoints."));
    connect(allModels, &QCheckBox::toggled, this, [this](bool on) { updateAllModelsOptions(on); });
    scopeLayout->addWidget(rerunAllModels);
    auto *warning = new QLabel(QStringLiteral(
        "All modes or all models can require many model reloads. Runs are strictly sequential; every completed "
        "model/mode/drafter combination is saved immediately and skipped next time unless Rerun is enabled. A confirmed "
        "rerun resets old measured data first; cancellation never restores it."));
    warning->setWordWrap(true);
    scopeLayout->addWidget(warning);
    layout->addWidget(scopeGroup);
    updateTestOptionStates();
    updateContextOptionStates();

    auto *buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel);
    if (QPushButton *ok = buttons->button(QDialogButtonBox::Ok))
        ok->setText(QStringLiteral("Prepare performance test"));
    advancedButton = new QPushButton(QString::fromUtf8("Advanced optimization…"));
    advancedButton->setToolTip(QStringLiteral("Searches step by step for the best tested configuration of the selected model "
                                              "within your limits."));
    advancedButton->setAutoDefault(false);
    buttons->addButton(advancedButton, QDialogButtonBox::ActionRole);
    connect(advancedButton, &QPushButton::clicked, this, [this] {
        advancedRequested = true;
        QDialog::accept();
    });
    connect(buttons, &QDialogButtonBox::accepted, this, &PerformanceTuneSetupDialog::accept);
    connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
    layout->addWidget(buttons);
}

QStringList PerformanceTuneSetupDialog::selectedTargets() const
{
    QStringList out;
    for (const QString &name : modeOrder)
        if (modeChecks.value(name)->isChecked())
            out << name;
    return out;
}

void PerformanceTuneSetupDialog::updateRuntimeOptionStates()
{
    const bool multiple = runtimeScopeCombo->currentData().toString() == QLatin1String("multiple");
    runtimeList->setEnabled(multiple && m_runtimeOptions.size() > 1);
}

QList<PerformanceRuntimeOption> PerformanceTuneSetupDialog::selectedRuntimeOptions() const
{
    if (m_runtimeOptions.isEmpty())
        return {};
    const bool multiple = runtimeScopeCombo->currentData().toString() == QLatin1String("multiple");
    if (!multiple) {
        for (const auto &option : m_runtimeOptions)
            if (option.active)
                return {option};
        return {m_runtimeOptions.first()};
    }
    QList<PerformanceRuntimeOption> selected;
    for (int row = 0; row < runtimeList->count(); ++row) {
        const QListWidgetItem *item = runtimeList->item(row);
        if (item->checkState() != Qt::Checked)
            continue;
        bool ok = false;
        const int index = item->data(Qt::UserRole).toInt(&ok);
        if (ok && index >= 0 && index < m_runtimeOptions.size())
            selected.append(m_runtimeOptions[index]);
    }
    return selected;
}

void PerformanceTuneSetupDialog::updateAllModelsOptions(bool checked)
{
    rerunAllModels->setEnabled(checked);
    if (!checked)
        rerunAllModels->setChecked(false);
}

void PerformanceTuneSetupDialog::updateTestOptionStates()
{
    const QString type = benchmarkType();
    customPercentSpin->setEnabled(type == QLatin1String("custom"));
    tryBestSettings->setEnabled(type == QLatin1String("quick") || type == QLatin1String("custom"));
    if (type == QLatin1String("fast"))
        tryBestSettings->setChecked(false);
}

QString PerformanceTuneSetupDialog::benchmarkType() const
{
    const QString value = testLengthCombo->currentData().toString();
    return (value == QLatin1String("fast") || value == QLatin1String("quick") || value == QLatin1String("custom"))
               ? value
               : QStringLiteral("fast");
}

void PerformanceTuneSetupDialog::updateContextOptionStates()
{
    const bool fixed = contextModeCombo->currentData().toString() == QLatin1String("fixed");
    contextSpin->setEnabled(fixed);
    realValidation->setEnabled(fixed);
}

long long PerformanceTuneSetupDialog::desiredContext() const
{
    if (contextModeCombo->currentData().toString() != QLatin1String("fixed"))
        return 0;
    return std::max(512, contextSpin->value());
}

double PerformanceTuneSetupDialog::promptContextFraction() const
{
    if (benchmarkType() == QLatin1String("custom"))
        return std::max(0.0001, std::min(1.0, customPercentSpin->value() / 100.0));
    if (benchmarkType() == QLatin1String("fast"))
        return 0.03125;
    return 0.125;
}

void PerformanceTuneSetupDialog::accept()
{
    if (selectedTargets().isEmpty()) {
        QMessageBox::information(this, QStringLiteral("Select a mode"),
                                 QStringLiteral("Select at least one performance mode to test."));
        return;
    }
    if (!m_runtimeOptions.isEmpty() && selectedRuntimeOptions().isEmpty()) {
        QMessageBox::information(this, QStringLiteral("Select a llama build"),
                                 QStringLiteral("Select at least one installed llama build to test."));
        return;
    }
    QDialog::accept();
}

// =============================================================================
// _PerformanceTuneDialog

PerformanceTuneDialog::PerformanceTuneDialog(const QString &summary, int jobCount, QWidget *parent, bool allowModelStop)
    : QDialog(parent)
{
    setWindowTitle(QStringLiteral("AutoTuner performance test"));
    setModal(false);
    setMinimumWidth(620);
    auto *layout = new QVBoxLayout(this);
    auto *title = new QLabel(QStringLiteral("%1\n%2 model/mode profile(s) will be measured sequentially. Each candidate "
                                            "starts a fresh private llama-server.")
                                 .arg(summary)
                                 .arg(jobCount));
    title->setWordWrap(true);
    layout->addWidget(title);
    statusLabel = new QLabel(QString::fromUtf8("Preparing deterministic candidates…"));
    statusLabel->setWordWrap(true);
    layout->addWidget(statusLabel);
    progressBar = new QProgressBar;
    progressBar->setRange(0, 0);
    layout->addWidget(progressBar);
    auto *actions = new QHBoxLayout;
    stopAfterModelButton = new QPushButton(QStringLiteral("Stop after Model"));
    stopAfterModelButton->setEnabled(allowModelStop);
    stopAfterModelButton->setToolTip(QStringLiteral("Finish all remaining performance modes for the model currently being "
                                                    "tested, save each one, then stop before the next model."));
    connect(stopAfterModelButton, &QPushButton::clicked, this, &PerformanceTuneDialog::requestStopAfterModel);
    actions->addWidget(stopAfterModelButton);
    stopAfterModeButton = new QPushButton(QStringLiteral("Stop after Performance Mode"));
    stopAfterModeButton->setToolTip(QStringLiteral("Finish and save the active model/performance-mode run, then stop."));
    connect(stopAfterModeButton, &QPushButton::clicked, this, &PerformanceTuneDialog::requestStopAfterMode);
    actions->addWidget(stopAfterModeButton);
    actions->addStretch(1);
    cancelButton = new QPushButton(QStringLiteral("Cancel performance test"));
    connect(cancelButton, &QPushButton::clicked, this, &PerformanceTuneDialog::requestCancel);
    actions->addWidget(cancelButton);
    layout->addLayout(actions);
}

void PerformanceTuneDialog::requestStopAfterModel()
{
    if (m_finished || !stopAfterModelButton->isEnabled())
        return;
    stopAfterModelButton->setEnabled(false);
    statusLabel->setText(QString::fromUtf8("Stop requested: finishing and saving all modes for the current model…"));
    emit stopAfterModelRequested();
}

void PerformanceTuneDialog::requestStopAfterMode()
{
    if (m_finished || !stopAfterModeButton->isEnabled())
        return;
    stopAfterModeButton->setEnabled(false);
    stopAfterModelButton->setEnabled(false);
    statusLabel->setText(QString::fromUtf8("Stop requested: finishing and saving the active performance mode…"));
    emit stopAfterModeRequested();
}

void PerformanceTuneDialog::requestCancel()
{
    if (m_finished || !cancelButton->isEnabled())
        return;
    cancelButton->setEnabled(false);
    statusLabel->setText(QString::fromUtf8("Cancelling and stopping the active benchmark server…"));
    emit cancelRequested();
}

void PerformanceTuneDialog::updateProgress(int completed, int total, const QString &message)
{
    statusLabel->setText(message);
    if (total > 0) {
        progressBar->setRange(0, total);
        progressBar->setValue(std::max(0, std::min(completed, total)));
    } else {
        progressBar->setRange(0, 0);
    }
}

void PerformanceTuneDialog::markFinished()
{
    m_finished = true;
    stopAfterModelButton->setEnabled(false);
    stopAfterModeButton->setEnabled(false);
    cancelButton->setEnabled(false);
}

void PerformanceTuneDialog::closeEvent(QCloseEvent *event)
{
    if (!m_finished) {
        requestCancel();
        event->ignore();
        return;
    }
    QDialog::closeEvent(event);
}

// =============================================================================
// _LongMessageDialog

LongMessageDialog::LongMessageDialog(const QString &title, const QString &message, QMessageBox::Icon icon, QWidget *parent)
    : QDialog(parent)
{
    setWindowTitle(title);
    setModal(true);
    auto *layout = new QVBoxLayout(this);
    auto *header = new QHBoxLayout;
    auto *iconLabel = new QLabel;
    QStyle::StandardPixmap pixmap = QStyle::SP_MessageBoxInformation;
    if (icon == QMessageBox::Warning)
        pixmap = QStyle::SP_MessageBoxWarning;
    else if (icon == QMessageBox::Critical)
        pixmap = QStyle::SP_MessageBoxCritical;
    else if (icon == QMessageBox::Question)
        pixmap = QStyle::SP_MessageBoxQuestion;
    iconLabel->setPixmap(style()->standardIcon(pixmap).pixmap(32, 32));
    iconLabel->setAlignment(Qt::AlignTop);
    header->addWidget(iconLabel, 0);
    text = new QPlainTextEdit;
    text->setReadOnly(true);
    text->setPlainText(message);
    text->setLineWrapMode(QPlainTextEdit::WidgetWidth);
    text->setFrameShape(QFrame::NoFrame);
    header->addWidget(text, 1);
    layout->addLayout(header);
    auto *buttons = new QDialogButtonBox(QDialogButtonBox::Ok);
    connect(buttons, &QDialogButtonBox::accepted, this, &QDialog::accept);
    connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
    layout->addWidget(buttons);

    // Size to the content but never beyond ~75% of the available screen.
    const QFontMetrics metrics = text->fontMetrics();
    const qsizetype lines = message.count(QLatin1Char('\n')) + 1;
    int longest = 0;
    for (const QString &line : message.split(QLatin1Char('\n')))
        longest = std::max(longest, metrics.horizontalAdvance(line));
    int wantedWidth = std::min(std::max(520, longest + 96), 1100);
    int wantedHeight = int(std::min<qsizetype>(std::max<qsizetype>(200, lines * metrics.lineSpacing() + 110), 100000));
    QScreen *screen = this->screen() ? this->screen() : QApplication::primaryScreen();
    if (screen != nullptr) {
        const QRect available = screen->availableGeometry();
        wantedWidth = std::min(wantedWidth, int(available.width() * 0.9));
        wantedHeight = std::min(wantedHeight, int(available.height() * 0.75));
    }
    resize(wantedWidth, wantedHeight);
    if (QPushButton *ok = buttons->button(QDialogButtonBox::Ok)) {
        ok->setDefault(true);
        ok->setFocus();
    }
}

} // namespace autotuner::gui
