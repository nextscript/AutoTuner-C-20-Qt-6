#include "gui/OptimizerDialogs.h"

#include "gui/LanguageUi.h"
#include "tuning/Placement.h" // pyFixed

#include <QAbstractItemView>
#include <QApplication>
#include <QCheckBox>
#include <QCloseEvent>
#include <QComboBox>
#include <QDialogButtonBox>
#include <QDir>
#include <QDoubleSpinBox>
#include <QFormLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QHelpEvent>
#include <QLabel>
#include <QListWidget>
#include <QLocale>
#include <QPainter>
#include <QPainterPath>
#include <QPointer>
#include <QProgressBar>
#include <QPushButton>
#include <QScreen>
#include <QScrollArea>
#include <QSpinBox>
#include <QStyle>
#include <QTabWidget>
#include <QTableWidget>
#include <QThreadPool>
#include <QTimer>
#include <QToolButton>
#include <QToolTip>
#include <QTreeWidget>
#include <QVBoxLayout>

#include <algorithm>
#include <cmath>
#include <set>

namespace autotuner::gui {

using tuning::pyFixed;
using tuning::opt::LoadProfile;
using tuning::opt::ParameterLock;
using tuning::opt::SearchGoal;
using tuning::opt::SearchMode;

namespace {

enum LoadColumn { ColKind, ColShare, ColTokens, ColOutput, ColWeight, ColRequired, ColCount };

QString t(const char *source)
{
    return gui::tr(QString::fromUtf8(source));
}

QString number(double v)
{
    return QLocale().toString(qlonglong(std::llround(v)));
}

QString duration(double seconds)
{
    const long long minutes = std::max<long long>(1, std::llround(seconds / 60.0));
    if (minutes < 60)
        return t("%1 min").arg(minutes);
    return t("%1 h %2 min").arg(minutes / 60).arg(minutes % 60);
}

// Native table headers and tabs ignore the colours of the dark themes.
void useThemeColors(QDialog *dialog)
{
    dialog->setStyleSheet(QStringLiteral(
        "QHeaderView::section{background:palette(button);color:palette(button-text);border:0;"
        "border-right:1px solid palette(mid);border-bottom:1px solid palette(mid);padding:4px 6px}"
        "QTableCornerButton::section{background:palette(button);border:0}"
        "QTabWidget::pane{border:1px solid palette(mid)}"
        "QTabBar::tab{background:palette(button);color:palette(button-text);border:1px solid palette(mid);"
        "border-bottom:0;padding:5px 10px;margin-right:2px}"
        "QTabBar::tab:selected{background:palette(base);color:palette(text);border-top:2px solid palette(highlight)}"
        "QTabBar::tab:focus{text-decoration:underline}"
        "QProgressBar{background:palette(base);color:palette(text);border:1px solid palette(mid);text-align:center}"
        "QProgressBar::chunk{background:palette(highlight)}"));
}

void fitToScreen(QDialog *dialog, int width, int height)
{
    const QScreen *screen = dialog->screen() ? dialog->screen() : QApplication::primaryScreen();
    const QRect area = screen ? screen->availableGeometry() : QRect(0, 0, 1280, 800);
    dialog->resize(std::min(width, int(area.width() * 0.94)), std::min(height, int(area.height() * 0.9)));
}

QLabel *wrapped(const QString &text = {})
{
    auto *l = new QLabel(text);
    l->setWordWrap(true);
    l->setTextFormat(Qt::PlainText);
    return l;
}

void checkable(QListWidget *list, const QString &text, const QString &data, bool checked, bool fixed = false,
               const QString &tip = {})
{
    auto *item = new QListWidgetItem(text, list);
    item->setData(Qt::UserRole, data);
    item->setToolTip(tip);
    Qt::ItemFlags flags = Qt::ItemIsEnabled | Qt::ItemIsSelectable;
    if (!fixed)
        flags |= Qt::ItemIsUserCheckable;
    item->setFlags(flags);
    item->setCheckState(checked ? Qt::Checked : Qt::Unchecked);
}

QStringList checkedData(const QListWidget *list)
{
    QStringList out;
    for (int i = 0; i < list->count(); ++i)
        if (list->item(i)->checkState() == Qt::Checked)
            out << list->item(i)->data(Qt::UserRole).toString();
    return out;
}

void fitListHeight(QListWidget *list, int maxRows)
{
    const int row = std::max(list->sizeHintForRow(0), list->fontMetrics().height() + 6);
    list->setFixedHeight(std::clamp(list->count(), 1, maxRows) * row + 2 * list->frameWidth() + 4);
}

QString stageLabel(const QString &stage)
{
    static const QHash<QString, const char *> labels{{QStringLiteral("baseline"), "Current profile"},
                                                     {QStringLiteral("safe"), "Safe starting configuration"},
                                                     {QStringLiteral("build"), "Build comparison"},
                                                     {QStringLiteral("native"), "Native MoE automatic"},
                                                     {QStringLiteral("placement"), "GPU offload"},
                                                     {QStringLiteral("cache"), "MoE cache"},
                                                     {QStringLiteral("threads"), "Threads"},
                                                     {QStringLiteral("batch"), "Batch sizes"},
                                                     {QStringLiteral("kv"), "KV cache types"},
                                                     {QStringLiteral("speculation"), "Speculation (MTP / draft)"},
                                                     {QStringLiteral("load"), "Load mode"},
                                                     {QStringLiteral("priority"), "Process priority"},
                                                     {QStringLiteral("confirm"), "Confirmation"},
                                                     {QStringLiteral("plan"), "Planning"}};
    const char *label = labels.value(stage, nullptr);
    return label ? t(label) : stage;
}

} // namespace

// =============================================================================
// Setup

OptimizerSetupDialog::OptimizerSetupDialog(const OptimizerSetupContext &context, Planner planner, Describer describer,
                                           QWidget *parent)
    : QDialog(parent), m_context(context), m_planner(std::move(planner))
{
    setWindowTitle(QStringLiteral("Advanced optimization"));
    setModal(true);
    useThemeColors(this);
    auto *outer = new QVBoxLayout(this);
    auto *scroll = new QScrollArea;
    scroll->setWidgetResizable(true);
    scroll->setFrameShape(QFrame::NoFrame);
    scroll->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    auto *page = new QWidget;
    auto *layout = new QVBoxLayout(page);
    layout->setContentsMargins(0, 0, 6, 0);
    scroll->setWidget(page);
    outer->addWidget(scroll, 1);

    auto *intro = new QLabel(QStringLiteral("Looks for the best tested configuration for this model within your limits. Nothing is "
                                            "changed until you save or start a result."));
    intro->setWordWrap(true);
    layout->addWidget(intro);

    // ---- the compact part
    auto *form = new QFormLayout;
    form->setRowWrapPolicy(QFormLayout::WrapLongRows);
    form->setFieldGrowthPolicy(QFormLayout::ExpandingFieldsGrow);
    auto *model = wrapped(context.modelName);
    model->setTextInteractionFlags(Qt::TextSelectableByMouse);
    auto addRow = [form](const QString &label, QWidget *field) {
        auto *l = new QLabel(label);
        l->setBuddy(field);
        field->setAccessibleName(QString(label).remove(QLatin1Char('&')).remove(QLatin1Char(':')));
        form->addRow(l, field);
    };
    addRow(QStringLiteral("Model:"), model);

    buildList = new QListWidget;
    for (int i = 0; i < context.builds.size(); ++i) {
        const PerformanceRuntimeOption &b = context.builds[i];
        checkable(buildList, i == 0 ? b.displayName + QStringLiteral("  (") + t("current") + QLatin1Char(')') : b.displayName,
                  QString::number(i), i == 0, i == 0, QDir::toNativeSeparators(b.binary));
    }
    fitListHeight(buildList, 4);
    addRow(QStringLiteral("Builds:"), buildList);

    modeCombo = new QComboBox;
    for (const auto &[label, value, tip] :
         {std::tuple{"Quick", SearchMode::Quick, "Few candidates, short prompt, two confirmed results."},
          std::tuple{"Balanced", SearchMode::Balanced, "Lowest weighted response time with a medium effort."},
          std::tuple{"Maximum Performance", SearchMode::MaxPerformance,
                     "Highest confirmed generation rate; more candidates and repetitions."},
          std::tuple{"Deep", SearchMode::Deep, "Widest search with long prompts and repeated stages. Can take hours."}}) {
        modeCombo->addItem(t(label), int(value));
        modeCombo->setItemData(modeCombo->count() - 1, t(tip), Qt::ToolTipRole);
    }
    modeCombo->setCurrentIndex(1);
    addRow(QStringLiteral("Mode:"), modeCombo);

    targetCheck = new QCheckBox(QStringLiteral("Target speed"));
    targetSpin = new QDoubleSpinBox;
    targetSpin->setRange(0.5, 10000);
    targetSpin->setDecimals(1);
    targetSpin->setValue(30);
    targetSpin->setSuffix(QStringLiteral(" tok/s"));
    targetSpin->setEnabled(false);
    targetSpin->setAccessibleName(QStringLiteral("Target speed"));
    connect(targetCheck, &QCheckBox::toggled, targetSpin, &QWidget::setEnabled);
    auto *targetRow = new QHBoxLayout;
    targetRow->addWidget(targetCheck);
    targetRow->addWidget(targetSpin);
    targetRow->addStretch(1);
    form->addRow(new QLabel(QStringLiteral("Target:")), targetRow);

    const long long perSlot = contextPerSlot();
    minContextSpin = new QSpinBox;
    minContextSpin->setRange(1, 10000000);
    minContextSpin->setGroupSeparatorShown(true);
    minContextSpin->setValue(int(std::clamp<long long>(perSlot, 1, 10000000)));
    minContextSpin->setToolTip(QStringLiteral("Hard limit: no tested configuration offers less context per slot."));
    addRow(QStringLiteral("Minimum context per slot:"), minContextSpin);

    budgetSpin = new QSpinBox;
    budgetSpin->setRange(1, 24 * 60);
    budgetSpin->setSuffix(QStringLiteral(" min"));
    budgetSpin->setValue(int(context.defaults.budget(mode()).budgetMinutes));
    budgetSpin->setToolTip(QStringLiteral("A part of it is kept for the final confirmation."));
    addRow(QStringLiteral("Time budget:"), budgetSpin);
    layout->addLayout(form);

    // ---- limits
    auto *limits = new QWidget;
    auto *limitForm = new QFormLayout(limits);
    limitForm->setRowWrapPolicy(QFormLayout::WrapLongRows);
    auto addLimit = [limitForm](const QString &label, QWidget *field) {
        auto *l = new QLabel(label);
        l->setBuddy(field);
        field->setAccessibleName(QString(label).remove(QLatin1Char(':')));
        limitForm->addRow(l, field);
    };
    goalCombo = new QComboBox;
    goalCombo->addItem(t("Shortest response time"), int(SearchGoal::ResponseTime));
    goalCombo->addItem(t("Highest generation rate"), int(SearchGoal::Throughput));
    addLimit(QStringLiteral("Optimize for:"), goalCombo);
    reserveSpin = new QSpinBox;
    reserveSpin->setRange(0, 1024 * 1024);
    reserveSpin->setSingleStep(256);
    reserveSpin->setSuffix(QStringLiteral(" MiB"));
    reserveSpin->setValue(context.hasGpu ? int(context.defaults.vramReserveMib) : 0);
    reserveSpin->setEnabled(context.hasGpu);
    addLimit(QStringLiteral("Free VRAM on every graphics card:"), reserveSpin);
    ramSpin = new QSpinBox;
    ramSpin->setRange(1, 100);
    ramSpin->setSuffix(QStringLiteral(" %"));
    ramSpin->setValue(int(context.defaults.maxRamPercent));
    addLimit(QStringLiteral("Maximum RAM use:"), ramSpin);
    auto kvList = [&context](const QStringList &types, const QString &current) {
        auto *list = new QListWidget;
        QStringList all = types;
        if (!current.isEmpty() && !all.contains(current))
            all.prepend(current);
        for (const QString &type : all)
            checkable(list, type == current ? type + QStringLiteral("  (") + t("current") + QLatin1Char(')') : type, type,
                      type == current, type == current);
        fitListHeight(list, 4);
        return list;
    };
    kvListK = kvList(context.kvTypesK, context.cacheK);
    kvListV = kvList(context.kvTypesV, context.cacheV);
    addLimit(QStringLiteral("Allowed KV cache types K:"), kvListK);
    addLimit(QStringLiteral("Allowed KV cache types V:"), kvListV);
    auto *kvNote = new QLabel(QStringLiteral("Other KV cache types can change the answer quality. That is not measured."));
    kvNote->setWordWrap(true);
    limitForm->addRow(kvNote);
    loadModeCheck = new QCheckBox(QStringLiteral("Also test load modes"));
    limitForm->addRow(loadModeCheck);
    priorityCheck = new QCheckBox(QStringLiteral("Also test a higher process priority"));
    priorityCheck->setEnabled(context.windows);
    priorityCheck->setToolTip(context.windows ? QStringLiteral("Above normal and high only, never realtime.")
                                              : QStringLiteral("only available on Windows"));
    limitForm->addRow(priorityCheck);
    addSection(layout, QStringLiteral("Limits"), limits);

    // ---- loads
    auto *loads = new QWidget;
    auto *loadLayout = new QVBoxLayout(loads);
    auto *profileRow = new QHBoxLayout;
    auto *profileLabel = new QLabel(QStringLiteral("Load profile:"));
    profileCombo = new QComboBox;
    for (const auto &[label, value] : {std::pair{"Chat", "chat"}, std::pair{"Code", "code"}, std::pair{"Long document", "document"},
                                       std::pair{"Custom mix", "mixed"}})
        profileCombo->addItem(t(label), QString::fromLatin1(value));
    profileLabel->setBuddy(profileCombo);
    profileRow->addWidget(profileLabel);
    profileRow->addWidget(profileCombo);
    profileRow->addStretch(1);
    loadLayout->addLayout(profileRow);
    loadTable = new QTableWidget(0, ColCount);
    loadTable->setHorizontalHeaderLabels({t("Type"), t("Prompt share"), t("Prompt tokens"), t("Output tokens"), t("Weight"),
                                          t("Required")});
    loadTable->verticalHeader()->setVisible(false);
    loadTable->horizontalHeader()->setSectionResizeMode(QHeaderView::Stretch);
    loadTable->setSelectionBehavior(QAbstractItemView::SelectRows);
    loadTable->setAccessibleName(QStringLiteral("Loads"));
    loadLayout->addWidget(loadTable);
    auto *loadButtons = new QHBoxLayout;
    auto *addLoad = new QPushButton(QStringLiteral("Add load"));
    auto *removeLoad = new QPushButton(QStringLiteral("Remove load"));
    addLoad->setAutoDefault(false);
    removeLoad->setAutoDefault(false);
    loadButtons->addWidget(addLoad);
    loadButtons->addWidget(removeLoad);
    loadButtons->addStretch(1);
    loadLayout->addLayout(loadButtons);
    reuseCheck = new QCheckBox(QStringLiteral("Also measure a reused prompt prefix (reported separately)"));
    loadLayout->addWidget(reuseCheck);
    auto *loadNote = new QLabel(QStringLiteral("The test texts are generated. Your chats are never read."));
    loadNote->setWordWrap(true);
    loadLayout->addWidget(loadNote);
    addSection(layout, QStringLiteral("Loads"), loads);

    // ---- locks
    auto *locks = new QWidget;
    auto *lockLayout = new QVBoxLayout(locks);
    auto *lockNote = new QLabel(QStringLiteral("Checked values stay as they are. Values you set yourself are checked already."));
    lockNote->setWordWrap(true);
    lockLayout->addWidget(lockNote);
    lockList = new QListWidget;
    lockList->setAccessibleName(QStringLiteral("Locked settings"));
    for (int i = 0; i < context.locks.size(); ++i) {
        const ParameterLock &l = context.locks[i];
        const bool always = l.key == QLatin1String("ctx") || l.key == QLatin1String("parallel");
        checkable(lockList,
                  QStringLiteral("%1 = %2  (%3)").arg(t(tuning::opt::parameterLabel(l.key).toUtf8().constData()), l.value,
                                                      t(l.origin.toUtf8().constData())),
                  QString::number(i), always || context.presetLocks.contains(l.key), always);
    }
    fitListHeight(lockList, 8);
    lockLayout->addWidget(lockList);
    addSection(layout, QStringLiteral("Locked settings"), locks);

    // ---- preview
    summaryLabel = wrapped();
    summaryLabel->setAccessibleName(QStringLiteral("Preview"));
    layout->addWidget(summaryLabel);
    problemLabel = wrapped();
    problemLabel->setTextInteractionFlags(Qt::TextSelectableByMouse | Qt::TextSelectableByKeyboard);
    QFont bold = problemLabel->font();
    bold.setBold(true);
    problemLabel->setFont(bold);
    problemLabel->setVisible(false);
    layout->addWidget(problemLabel);
    planTree = new QTreeWidget;
    planTree->setColumnCount(2);
    planTree->setHeaderLabels({t("Test"), t("Remark")});
    planTree->header()->setSectionResizeMode(0, QHeaderView::ResizeToContents);
    planTree->setMinimumHeight(180);
    planTree->setAccessibleName(QStringLiteral("Planned tests"));
    addSection(layout, QStringLiteral("Planned tests"), planTree);
    layout->addStretch(1);

    resumeCheck = new QCheckBox;
    resumeCheck->setVisible(false);
    outer->addWidget(resumeCheck);
    auto *buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel);
    startButton = buttons->button(QDialogButtonBox::Ok);
    startButton->setText(QStringLiteral("Start optimization"));
    startButton->setEnabled(false);
    connect(buttons, &QDialogButtonBox::accepted, this, &OptimizerSetupDialog::accept);
    connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
    outer->addWidget(buttons);

    m_debounce = new QTimer(this);
    m_debounce->setSingleShot(true);
    m_debounce->setInterval(500);
    connect(m_debounce, &QTimer::timeout, this, &OptimizerSetupDialog::startPreview);

    resetLoads();
    connect(modeCombo, &QComboBox::currentIndexChanged, this, [this] {
        m_updating = true;
        if (!m_budgetEdited)
            budgetSpin->setValue(int(m_context.defaults.budget(mode()).budgetMinutes));
        if (!m_goalEdited)
            goalCombo->setCurrentIndex(mode() == SearchMode::MaxPerformance ? 1 : 0);
        m_updating = false;
        resetLoads();
        schedulePreview();
    });
    connect(budgetSpin, &QSpinBox::valueChanged, this, [this] {
        if (m_updating)
            return;
        m_budgetEdited = true;
        schedulePreview();
    });
    connect(goalCombo, &QComboBox::currentIndexChanged, this, [this] {
        if (m_updating)
            return;
        m_goalEdited = true;
        schedulePreview();
    });
    connect(profileCombo, &QComboBox::currentIndexChanged, this, [this] {
        resetLoads();
        schedulePreview();
    });
    connect(addLoad, &QPushButton::clicked, this, [this] {
        LoadProfile l;
        l.promptTokens = std::min<long long>(4096, std::max<long long>(16, contextPerSlot() / 2));
        l.outputTokens = std::min<long long>(256, std::max<long long>(16, contextPerSlot() / 8));
        addLoadRow(l);
        schedulePreview();
    });
    connect(removeLoad, &QPushButton::clicked, this, [this] {
        const int row = loadTable->currentRow() >= 0 ? loadTable->currentRow() : loadTable->rowCount() - 1;
        if (row >= 0 && loadTable->rowCount() > 1) {
            loadTable->removeRow(row);
            schedulePreview();
        }
    });
    for (QCheckBox *c : {targetCheck, loadModeCheck, priorityCheck, reuseCheck})
        connect(c, &QCheckBox::toggled, this, &OptimizerSetupDialog::schedulePreview);
    connect(targetSpin, &QDoubleSpinBox::valueChanged, this, &OptimizerSetupDialog::schedulePreview);
    for (QSpinBox *s : {minContextSpin, reserveSpin, ramSpin})
        connect(s, &QSpinBox::valueChanged, this, &OptimizerSetupDialog::schedulePreview);
    for (QListWidget *l : {buildList, kvListK, kvListV, lockList})
        connect(l, &QListWidget::itemChanged, this, [this] {
            if (!m_updating)
                schedulePreview();
        });

    if (describer) {
        // Versions need one process start per build: filled in when known.
        QPointer<OptimizerSetupDialog> self(this);
        QThreadPool::globalInstance()->start([self, describer, builds = context.builds, closed = m_closed] {
            for (int i = 0; i < builds.size() && !closed->load(); ++i) {
                const QString text = describer(builds[i]);
                QMetaObject::invokeMethod(qApp, [self, i, text] {
                    if (!self || text.isEmpty())
                        return;
                    self->m_updating = true;
                    QListWidgetItem *item = self->buildList->item(i);
                    item->setText(item->text() + QString::fromUtf8("  ·  ") + text);
                    self->m_updating = false;
                }, Qt::QueuedConnection);
            }
        });
    }
    fitToScreen(this, 760, 760);
    startPreview();
}

OptimizerSetupDialog::~OptimizerSetupDialog()
{
    m_closed->store(true);
}

QToolButton *OptimizerSetupDialog::addSection(QVBoxLayout *layout, const QString &title, QWidget *content, bool open)
{
    auto *toggle = new QToolButton;
    toggle->setText(title);
    toggle->setCheckable(true);
    toggle->setChecked(open);
    toggle->setAutoRaise(true);
    toggle->setToolButtonStyle(Qt::ToolButtonTextBesideIcon);
    toggle->setArrowType(open ? Qt::DownArrow : Qt::RightArrow);
    toggle->setFocusPolicy(Qt::StrongFocus);
    content->setVisible(open);
    connect(toggle, &QToolButton::toggled, content, [toggle, content](bool on) {
        toggle->setArrowType(on ? Qt::DownArrow : Qt::RightArrow);
        content->setVisible(on);
    });
    layout->addWidget(toggle);
    layout->addWidget(content);
    return toggle;
}

long long OptimizerSetupDialog::contextPerSlot() const
{
    return std::max<long long>(1, m_context.ctx / std::max<long long>(1, m_context.parallel));
}

SearchMode OptimizerSetupDialog::mode() const
{
    return SearchMode(modeCombo->currentData().toInt());
}

void OptimizerSetupDialog::resetLoads()
{
    m_updating = true;
    loadTable->setRowCount(0);
    for (const LoadProfile &l :
         tuning::opt::defaultLoads(profileCombo->currentData().toString(), mode(), contextPerSlot(), m_context.defaults))
        addLoadRow(l);
    m_updating = false;
}

void OptimizerSetupDialog::addLoadRow(const LoadProfile &load)
{
    const int row = loadTable->rowCount();
    loadTable->insertRow(row);
    auto *kind = new QComboBox;
    for (const auto &[label, value] :
         {std::pair{"Chat", "chat"}, std::pair{"Code", "code"}, std::pair{"Long document", "document"}})
        kind->addItem(t(label), QString::fromLatin1(value));
    kind->setCurrentIndex(std::max(0, kind->findData(load.kind)));
    // The label of the suggested load belongs to this row until its type changes.
    kind->setProperty("loadLabel", load.label);
    kind->setProperty("loadId", ++m_nextLoad);
    const double perSlot = double(contextPerSlot());
    auto *share = new QDoubleSpinBox;
    share->setRange(0.01, 100.0);
    share->setDecimals(2);
    share->setSuffix(QStringLiteral(" %"));
    share->setValue(100.0 * double(load.promptTokens) / perSlot);
    auto *tokens = new QSpinBox;
    tokens->setRange(1, 10000000);
    tokens->setGroupSeparatorShown(true);
    tokens->setValue(int(load.promptTokens));
    auto *output = new QSpinBox;
    output->setRange(1, 100000);
    output->setValue(int(load.outputTokens));
    auto *weight = new QDoubleSpinBox;
    weight->setRange(0.0, 100.0);
    weight->setDecimals(2);
    weight->setSingleStep(0.1);
    weight->setValue(load.weight);
    auto *required = new QCheckBox;
    required->setChecked(load.required);
    const QStringList names{t("Type"), t("Prompt share"), t("Prompt tokens"), t("Output tokens"), t("Weight"), t("Required")};
    const QList<QWidget *> cells{kind, share, tokens, output, weight, required};
    for (int c = 0; c < ColCount; ++c) {
        cells[c]->setAccessibleName(names[c]);
        loadTable->setCellWidget(row, c, cells[c]);
    }
    // The token count is what is measured; the share is another way to enter it.
    connect(share, &QDoubleSpinBox::valueChanged, tokens, [tokens, perSlot](double v) {
        const QSignalBlocker block(tokens);
        tokens->setValue(int(std::clamp(std::round(perSlot * v / 100.0), 1.0, 1e7)));
    });
    connect(tokens, &QSpinBox::valueChanged, share, [share, perSlot](int v) {
        const QSignalBlocker block(share);
        share->setValue(100.0 * v / perSlot);
    });
    connect(kind, &QComboBox::currentIndexChanged, kind, [kind] { kind->setProperty("loadLabel", QString()); });
    for (QSpinBox *s : {tokens, output})
        connect(s, &QSpinBox::valueChanged, this, &OptimizerSetupDialog::schedulePreview);
    for (QDoubleSpinBox *s : {share, weight})
        connect(s, &QDoubleSpinBox::valueChanged, this, &OptimizerSetupDialog::schedulePreview);
    connect(kind, &QComboBox::currentIndexChanged, this, &OptimizerSetupDialog::schedulePreview);
    connect(required, &QCheckBox::toggled, this, &OptimizerSetupDialog::schedulePreview);
    const int rowHeight = std::max(loadTable->rowHeight(row), kind->sizeHint().height() + 2);
    loadTable->setRowHeight(row, rowHeight);
    loadTable->setFixedHeight(loadTable->horizontalHeader()->sizeHint().height()
                              + rowHeight * std::clamp(loadTable->rowCount(), 2, 6) + 2 * loadTable->frameWidth() + 4);
}

OptimizerSetup OptimizerSetupDialog::setup() const
{
    OptimizerSetup s;
    s.mode = mode();
    s.goal = SearchGoal(goalCombo->currentData().toInt());
    if (targetCheck->isChecked())
        s.targetTps = targetSpin->value();
    s.minCtxPerSlot = minContextSpin->value();
    s.vramReserveMib = reserveSpin->value();
    s.maxRamPercent = ramSpin->value();
    s.allowedCacheK = checkedData(kvListK);
    s.allowedCacheV = checkedData(kvListV);
    s.budgetMinutes = budgetSpin->value();
    s.testLoadModes = loadModeCheck->isChecked();
    s.testPriority = priorityCheck->isChecked();
    for (const QString &i : checkedData(buildList))
        s.builds << m_context.builds[i.toInt()];
    for (const QString &i : checkedData(lockList))
        s.locks << m_context.locks[i.toInt()];
    QSet<QString> ids;
    for (int row = 0; row < loadTable->rowCount(); ++row) {
        auto *kind = qobject_cast<QComboBox *>(loadTable->cellWidget(row, ColKind));
        LoadProfile l;
        l.kind = kind->currentData().toString();
        l.promptTokens = qobject_cast<QSpinBox *>(loadTable->cellWidget(row, ColTokens))->value();
        l.outputTokens = qobject_cast<QSpinBox *>(loadTable->cellWidget(row, ColOutput))->value();
        l.weight = qobject_cast<QDoubleSpinBox *>(loadTable->cellWidget(row, ColWeight))->value();
        l.required = qobject_cast<QCheckBox *>(loadTable->cellWidget(row, ColRequired))->isChecked();
        l.id = QStringLiteral("%1-%2").arg(l.kind).arg(l.promptTokens);
        if (ids.contains(l.id))
            l.id += QStringLiteral("-%1").arg(row + 1);
        ids.insert(l.id);
        l.label = kind->property("loadLabel").toString();
        if (l.label.isEmpty())
            l.label = l.kind == QLatin1String("code")       ? QStringLiteral("Code")
                      : l.kind == QLatin1String("document") ? QStringLiteral("Long document")
                                                            : QStringLiteral("Chat");
        s.loads << l;
    }
    if (reuseCheck->isChecked() && !s.loads.isEmpty()) {
        LoadProfile l = s.loads.first();
        l.id = QStringLiteral("reuse-%1").arg(l.promptTokens);
        l.label = QStringLiteral("Reused prefix");
        l.reusePrefix = true;
        l.required = false;
        s.loads << l;
    }
    return s;
}

bool OptimizerSetupDialog::resumeRequested() const
{
    return !resumeCheck->isHidden() && resumeCheck->isChecked();
}

void OptimizerSetupDialog::accept()
{
    if (startButton->isEnabled())
        QDialog::accept();
}

void OptimizerSetupDialog::schedulePreview()
{
    if (m_updating)
        return;
    startButton->setEnabled(false);
    summaryLabel->setText(t("Preparing the preview…"));
    m_debounce->start();
}

void OptimizerSetupDialog::startPreview()
{
    if (m_planning) {
        m_replan = true; // the running preview is for older choices
        return;
    }
    if (!m_planner)
        return;
    m_planning = true;
    startButton->setEnabled(false);
    summaryLabel->setText(t("Preparing the preview…"));
    QPointer<OptimizerSetupDialog> self(this);
    QThreadPool::globalInstance()->start([self, planner = m_planner, choices = setup()] {
        OptimizerPreview preview;
        try {
            preview = planner(choices);
        } catch (const std::exception &exc) {
            preview.error = QString::fromUtf8(exc.what());
        }
        QMetaObject::invokeMethod(qApp, [self, preview] {
            if (self)
                self->showPreview(preview);
        }, Qt::QueuedConnection);
    });
}

void OptimizerSetupDialog::showPreview(const OptimizerPreview &preview)
{
    m_planning = false;
    if (m_replan || m_debounce->isActive()) {
        m_replan = false;
        if (!m_debounce->isActive())
            startPreview();
        return;
    }
    const tuning::opt::OptimizerPlan &plan = preview.plan;
    QStringList problems;
    if (!preview.error.isEmpty())
        problems << trFormatted(preview.error);
    for (const QString &c : plan.conflicts)
        problems << trFormatted(c);
    problemLabel->setText(problems.join(QLatin1Char('\n')));
    problemLabel->setVisible(!problems.isEmpty());

    planTree->clear();
    auto *planned = new QTreeWidgetItem(planTree, {t("Planned"), QString()});
    for (const auto &s : plan.steps) {
        const QString build = preview.buildLabels.size() > 1 ? preview.buildLabels.value(s.buildId) : QString();
        QString remark = stageLabel(s.stage);
        if (!build.isEmpty())
            remark += QString::fromUtf8(" · ") + build;
        new QTreeWidgetItem(planned, {trFormatted(s.label), remark});
    }
    if (!plan.skipped.isEmpty()) {
        auto *skipped = new QTreeWidgetItem(planTree, {t("Not tested"), QString()});
        for (const auto &[option, reason] : plan.skipped)
            new QTreeWidgetItem(skipped, {trFormatted(option), trFormatted(reason)});
        skipped->setExpanded(true);
    }
    planned->setExpanded(true);

    if (!problems.isEmpty()) {
        summaryLabel->setText(t("The optimization cannot start with these settings:"));
    } else {
        QStringList lines;
        lines << t("About %1 server starts, estimated runtime %2 (assumption until the first measurement).")
                     .arg(plan.sessions)
                     .arg(duration(plan.estimateS));
        for (const QString &w : plan.warnings)
            lines << trFormatted(w);
        summaryLabel->setText(lines.join(QLatin1Char('\n')));
    }
    resumeCheck->setVisible(!preview.resumableSince.isEmpty());
    if (!preview.resumableSince.isEmpty()) {
        resumeCheck->setText(t("Continue the interrupted run of %1").arg(preview.resumableSince));
        resumeCheck->setChecked(true);
    }
    startButton->setEnabled(problems.isEmpty());
    emit previewReady();
}

// =============================================================================
// Progress

OptimizerProgressDialog::OptimizerProgressDialog(const QString &modelName, QWidget *parent) : QDialog(parent)
{
    setWindowTitle(QStringLiteral("Advanced optimization"));
    setModal(false);
    useThemeColors(this);
    setMinimumWidth(560);
    auto *layout = new QVBoxLayout(this);
    layout->addWidget(wrapped(modelName));
    phaseLabel = wrapped(t("Preparing…"));
    QFont bold = phaseLabel->font();
    bold.setBold(true);
    phaseLabel->setFont(bold);
    layout->addWidget(phaseLabel);
    messageLabel = wrapped();
    layout->addWidget(messageLabel);
    progressBar = new QProgressBar;
    progressBar->setRange(0, 0);
    layout->addWidget(progressBar);
    timeLabel = wrapped();
    layout->addWidget(timeLabel);
    auto *note = new QLabel(QStringLiteral("Every test starts its own local server. Other programs that use the graphics card "
                                           "distort the results."));
    note->setWordWrap(true);
    layout->addWidget(note);
    auto *row = new QHBoxLayout;
    row->addStretch(1);
    cancelButton = new QPushButton(QStringLiteral("Stop and keep measurements"));
    connect(cancelButton, &QPushButton::clicked, this, &OptimizerProgressDialog::requestCancel);
    row->addWidget(cancelButton);
    layout->addLayout(row);
}

void OptimizerProgressDialog::updateProgress(const tuning::opt::OptimizerProgress &p)
{
    if (!cancelButton->isEnabled())
        return; // stopping
    phaseLabel->setText(stageLabel(p.phase));
    messageLabel->setText(trFormatted(p.message));
    progressBar->setRange(0, std::max(1, std::max(p.planned, p.done)));
    progressBar->setValue(p.done);
    timeLabel->setText((p.measuredEstimate ? t("Elapsed %1, about %2 remaining, time budget left %3")
                                           : t("Elapsed %1, about %2 remaining (assumption), time budget left %3"))
                           .arg(duration(p.elapsedS), duration(p.estimatedRemainingS), duration(p.remainingBudgetS)));
}

void OptimizerProgressDialog::markFinished()
{
    m_finished = true;
    cancelButton->setEnabled(false);
}

void OptimizerProgressDialog::requestCancel()
{
    if (m_finished || !cancelButton->isEnabled())
        return;
    cancelButton->setEnabled(false);
    phaseLabel->setText(t("Stopping the test server…"));
    messageLabel->clear();
    emit cancelRequested();
}

void OptimizerProgressDialog::reject() // Escape
{
    if (m_finished)
        QDialog::reject();
    else
        requestCancel();
}

void OptimizerProgressDialog::closeEvent(QCloseEvent *event)
{
    if (!m_finished) {
        requestCancel();
        event->ignore();
        return;
    }
    QDialog::closeEvent(event);
}

// =============================================================================
// Chart

OptimizerChartWidget::OptimizerChartWidget(const report::OptimizerChart &chart, QWidget *parent)
    : QWidget(parent), m_chart(chart)
{
    double x = 0, y = 0;
    QStringList spoken;
    for (const auto &s : chart.series)
        for (const QPointF &p : s.points) {
            x = std::max(x, p.x());
            y = std::max(y, p.y());
            spoken << QStringLiteral("%1, %2: %3 %4").arg(s.name, number(p.x()), pyFixed(p.y(), 2), chart.unit);
        }
    m_xMax = x > 0 ? x * 1.04 : 1.0;
    const double raw = (y > 0 ? y : 1.0) / 4.0, power = std::pow(10.0, std::floor(std::log10(raw)));
    m_yStep = 10 * power;
    for (const double m : {5.0, 2.0, 1.0})
        if (m * power >= raw)
            m_yStep = m * power;
    m_yMax = std::ceil((y > 0 ? y : 1.0) * 1.05 / m_yStep) * m_yStep;
    setAccessibleName(chart.title);
    setAccessibleDescription(spoken.join(QStringLiteral("; ")));
    setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Preferred);
    setMouseTracking(true);
}

QRectF OptimizerChartWidget::plotRect() const
{
    const QFontMetrics fm(font());
    const double left = fm.horizontalAdvance(QStringLiteral("00000")) + 14;
    const double top = 2.0 * fm.height() + 22;
    return {left, top, std::max(40.0, width() - left - 14), std::max(40.0, height() - top - 2.0 * fm.height() - 10)};
}

QPointF OptimizerChartWidget::position(const QPointF &v) const
{
    const QRectF r = plotRect();
    return {r.left() + v.x() / m_xMax * r.width(), r.bottom() - v.y() / m_yMax * r.height()};
}

void OptimizerChartWidget::paintEvent(QPaintEvent *)
{
    QPainter p(this);
    p.setRenderHint(QPainter::Antialiasing);
    const QColor base = palette().color(QPalette::Window), ink = palette().color(QPalette::WindowText);
    const bool dark = base.lightnessF() < 0.5;
    QColor dim = ink, grid = ink;
    dim.setAlphaF(0.7f);
    grid.setAlphaF(0.14f);
    const QList<QColor> colors{QColor(dark ? QStringLiteral("#338ced") : QStringLiteral("#257de0")), QColor(QStringLiteral("#e76624"))};
    const QFontMetrics fm(font());
    const QRectF r = plotRect();
    QFont bold = font();
    bold.setBold(true);
    p.setFont(bold);
    p.setPen(ink);
    p.drawText(QPointF(4, fm.ascent() + 2), QStringLiteral("%1 (%2)").arg(m_chart.title, m_chart.unit));
    p.setFont(font());
    double x = 4;
    const double legendY = fm.height() + 10 + fm.ascent();
    for (int i = 0; i < m_chart.series.size(); ++i) {
        p.setPen(QPen(colors[i % 2], 2));
        p.drawLine(QPointF(x, legendY - fm.ascent() / 2.5), QPointF(x + 18, legendY - fm.ascent() / 2.5));
        p.setPen(ink);
        p.drawText(QPointF(x + 24, legendY), m_chart.series[i].name);
        x += 24 + fm.horizontalAdvance(m_chart.series[i].name) + 18;
    }
    for (double v = 0; v <= m_yMax + m_yStep / 2; v += m_yStep) {
        const double y = position({0, v}).y();
        p.setPen(QPen(grid, 1));
        p.drawLine(QPointF(r.left(), y), QPointF(r.right(), y));
        p.setPen(dim);
        p.drawText(QRectF(0, y - fm.height() / 2.0, r.left() - 8, fm.height()), Qt::AlignRight | Qt::AlignVCenter,
                   QLocale().toString(v, 'g', 5));
    }
    std::set<double> fills;
    for (const auto &s : m_chart.series)
        for (const QPointF &q : s.points)
            fills.insert(q.x());
    double lastRight = -1000;
    for (const double f : fills) {
        const QString text = number(f);
        const double w = fm.horizontalAdvance(text), left = std::clamp(position({f, 0}).x() - w / 2, 0.0, width() - w);
        if (left < lastRight + 10)
            continue;
        lastRight = left + w;
        p.drawText(QPointF(left, r.bottom() + 6 + fm.ascent()), text);
    }
    p.drawText(QRectF(r.left(), r.bottom() + 6 + fm.height(), r.width(), fm.height() + 2), Qt::AlignRight | Qt::AlignTop,
               t("prompt tokens in the context"));
    for (int i = 0; i < m_chart.series.size(); ++i) {
        QPainterPath path;
        const auto &points = m_chart.series[i].points;
        for (int k = 0; k < points.size(); ++k)
            k == 0 ? path.moveTo(position(points[k])) : path.lineTo(position(points[k]));
        p.setBrush(Qt::NoBrush);
        p.setPen(QPen(colors[i % 2], 2));
        p.drawPath(path);
        p.setBrush(colors[i % 2]);
        p.setPen(QPen(base, 2));
        for (const QPointF &q : points)
            p.drawEllipse(position(q), 5, 5);
    }
}

bool OptimizerChartWidget::event(QEvent *e)
{
    if (e->type() != QEvent::ToolTip)
        return QWidget::event(e);
    auto *help = static_cast<QHelpEvent *>(e);
    double best = 24 * 24;
    QString text;
    for (const auto &s : m_chart.series)
        for (const QPointF &q : s.points) {
            const QPointF d = position(q) - QPointF(help->pos());
            const double distance = d.x() * d.x() + d.y() * d.y();
            if (distance < best) {
                best = distance;
                text = QStringLiteral("%1\n%2 %3\n%4 %5").arg(s.name, pyFixed(q.y(), 2), m_chart.unit, number(q.x()),
                                                               t("prompt tokens in the context"));
            }
        }
    text.isEmpty() ? QToolTip::hideText() : QToolTip::showText(help->globalPos(), text, this);
    return true;
}

// =============================================================================
// Result

namespace {

QTableWidget *tableOf(const report::OptimizerTable &data)
{
    auto *table = new QTableWidget(int(data.rows.size()), int(data.headers.size()));
    table->setHorizontalHeaderLabels(data.headers);
    table->horizontalHeader()->setVisible(
        std::any_of(data.headers.begin(), data.headers.end(), [](const QString &h) { return !h.isEmpty(); }));
    table->verticalHeader()->setVisible(false);
    table->setEditTriggers(QAbstractItemView::NoEditTriggers);
    table->setSelectionBehavior(QAbstractItemView::SelectRows);
    table->setWordWrap(true);
    table->setAccessibleName(data.title);
    for (int r = 0; r < data.rows.size(); ++r) {
        const QStringList &row = data.rows[r];
        for (int c = 0; c < row.size(); ++c) {
            auto *item = new QTableWidgetItem(row[c]);
            item->setToolTip(row[c]);
            table->setItem(r, c, item);
        }
        if (!row.isEmpty() && row.size() < data.headers.size())
            table->setSpan(r, int(row.size()) - 1, 1, int(data.headers.size() - row.size()) + 1);
    }
    table->resizeColumnsToContents();
    for (int c = 0; c < table->columnCount(); ++c)
        table->setColumnWidth(c, std::min(table->columnWidth(c), 340));
    table->horizontalHeader()->setStretchLastSection(true);
    table->resizeRowsToContents();
    return table;
}

QWidget *tabOf(const report::OptimizerTable &data)
{
    auto *page = new QWidget;
    auto *layout = new QVBoxLayout(page);
    if (!data.note.isEmpty())
        layout->addWidget(wrapped(data.note));
    layout->addWidget(tableOf(data), 1);
    return page;
}

} // namespace

OptimizerResultDialog::OptimizerResultDialog(const Json &record, const QString &adoptProblem, QWidget *parent)
    : QDialog(parent), m_record(record)
{
    const report::OptimizerReport r = report::buildOptimizerReport(record, [](const QString &s) { return trFormatted(s); });
    setWindowTitle(QStringLiteral("Advanced optimization result"));
    useThemeColors(this);
    auto *layout = new QVBoxLayout(this);
    headlineLabel = wrapped(r.headline);
    QFont big = headlineLabel->font();
    big.setPointSizeF(big.pointSizeF() * 1.3);
    big.setBold(true);
    headlineLabel->setFont(big);
    layout->addWidget(headlineLabel);
    layout->addWidget(wrapped(r.modelName));
    if (!r.verdict.isEmpty())
        layout->addWidget(wrapped(r.verdict));
    targetLabel = wrapped(r.targetLine);
    if (!r.targetLine.isEmpty()) {
        auto *row = new QHBoxLayout;
        auto *icon = new QLabel;
        const int size = style()->pixelMetric(QStyle::PM_SmallIconSize);
        icon->setPixmap(style()
                            ->standardIcon(r.targetMissed ? QStyle::SP_MessageBoxWarning : QStyle::SP_MessageBoxInformation)
                            .pixmap(size, size));
        row->addWidget(icon);
        QFont bold = targetLabel->font();
        bold.setBold(true);
        targetLabel->setFont(bold);
        row->addWidget(targetLabel, 1);
        layout->addLayout(row);
    } else {
        targetLabel->setParent(this);
        targetLabel->hide();
    }
    for (const QString &n : r.notices)
        layout->addWidget(wrapped(QString::fromUtf8("• ") + n));
    if (!adoptProblem.isEmpty())
        layout->addWidget(wrapped(QString::fromUtf8("• ") + trFormatted(adoptProblem)));

    auto *tabs = new QTabWidget;
    auto *overview = new QWidget;
    auto *overviewLayout = new QVBoxLayout(overview);
    overviewLayout->addWidget(tableOf(r.overview), 1);
    if (!r.charts.isEmpty()) {
        auto *charts = new QHBoxLayout;
        for (const auto &c : r.charts)
            charts->addWidget(new OptimizerChartWidget(c));
        overviewLayout->addLayout(charts, 1);
    }
    tabs->addTab(overview, r.overview.title);
    for (const auto &table : r.tables)
        tabs->addTab(tabOf(table), table.title);
    layout->addWidget(tabs, 1);

    const bool hasBest = !report::optimizerRecommendedId(record).isEmpty();
    const bool usable = hasBest && adoptProblem.isEmpty();
    auto *buttons = new QDialogButtonBox;
    auto add = [&](const QString &text, bool enabled, auto signal) {
        auto *b = new QPushButton(text);
        b->setEnabled(enabled);
        b->setAutoDefault(false);
        buttons->addButton(b, QDialogButtonBox::ActionRole);
        connect(b, &QPushButton::clicked, this, signal);
        return b;
    };
    saveButton = add(QStringLiteral("Save as new profile"), usable, &OptimizerResultDialog::saveRequested);
    launchButton = add(QStringLiteral("Launch once"), usable, &OptimizerResultDialog::launchRequested);
    copyButton = add(QStringLiteral("Copy command"), hasBest, &OptimizerResultDialog::copyRequested);
    exportButton = add(QStringLiteral("Export report"), true, &OptimizerResultDialog::exportRequested);
    discardButton = add(QStringLiteral("Discard"), true, &OptimizerResultDialog::discardRequested);
    auto *close = buttons->addButton(QDialogButtonBox::Close);
    connect(close, &QPushButton::clicked, this, &QDialog::accept);
    connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
    layout->addWidget(buttons);
    fitToScreen(this, 980, 760);
}

} // namespace autotuner::gui
