#include "gui/ExpertPanel.h"

#include "gui/FlagsBrowserDialog.h"
#include "gui/FlowLayout.h"
#include "gui/LanguageUi.h"
#include "gui/GuiCommon.h"
#include "gui/Widgets.h"
#include "settings/AppSettings.h"
#include "tuning/ExpertValues.h"
#include "tuning/KvCacheTypes.h"
#include "tuning/Placement.h"

#include <QStandardItemModel>
#include <QCheckBox>
#include <QComboBox>
#include <QDateTime>
#include <QDoubleSpinBox>
#include <QFileInfo>
#include <QFrame>
#include <QGridLayout>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QLocale>
#include <QLocale>
#include <QMessageBox>
#include <QPushButton>
#include <QRegularExpression>
#include <QScrollArea>
#include <QSignalBlocker>
#include <QSlider>
#include <QSpinBox>
#include <QTimer>
#include <QVBoxLayout>

#include <algorithm>

namespace autotuner::gui {
namespace {
QComboBox *dataCombo(std::initializer_list<std::pair<const char *, const char *>> items)
{
    auto *cb = new QComboBox;
    for (const auto &[label, data] : items)
        cb->addItem(QString::fromUtf8(label), QString::fromLatin1(data));
    return cb;
}

void setComboData(QComboBox *combo, const QString &data)
{
    const int idx = combo->findData(data);
    if (idx >= 0)
        combo->setCurrentIndex(idx);
}
} // namespace


namespace {

// The 2-bit types come first (smallest); they are experimental and checked
// against the selected build at launch (see tuning/KvCacheTypes).
const QStringList kKvQuantOptions{QStringLiteral("q2_0"),   QStringLiteral("q2_1"),   QStringLiteral("q8_0"),
                                  QStringLiteral("q4_0"),   QStringLiteral("q4_1"),   QStringLiteral("iq4_nl"),
                                  QStringLiteral("q5_0"),   QStringLiteral("q5_1"),   QStringLiteral("f16"),
                                  QStringLiteral("bf16"),   QStringLiteral("f8_e4m3"), QStringLiteral("turbo4"),
                                  QStringLiteral("turbo3"), QStringLiteral("turbo2")};
const QStringList kNumaOptions{QStringLiteral("off"), QStringLiteral("distribute"), QStringLiteral("isolate"),
                               QStringLiteral("numactl")};

QString tip(const char *summary, const char *technical)
{
    return settingTooltip(QString::fromUtf8(summary), QString::fromUtf8(technical));
}

double sampleOr(const Json &s, const char *key, double dflt)
{
    if (!s.is_object() || !s.contains(key))
        return dflt;
    return py::toFloat(s[key]).value_or(dflt);
}

} // namespace

const QStringList &expertKvQuantOptions()
{
    return kKvQuantOptions;
}

const QStringList &expertNumaOptions()
{
    return kNumaOptions;
}

bool showTurboKvForkWarning(QWidget *parent)
{
    if (settings::getTurboKvWarningSuppressed())
        return false;
    QMessageBox box(parent);
    box.setWindowTitle(QStringLiteral("TurboQuant fork required"));
    box.setIcon(QMessageBox::Warning);
    box.setText(QStringLiteral("Turbo KV-cache formats are not available in mainline llama.cpp yet."));
    box.setInformativeText(QStringLiteral("Select a compatible TurboQuant fork before launching with turbo2, turbo3, or "
                                          "turbo4. A normal mainline build will reject these cache types during startup."));
    QPushButton *dismiss = box.addButton(QStringLiteral("Dismiss"), QMessageBox::AcceptRole);
    QPushButton *never = box.addButton(QStringLiteral("Never Show Again"), QMessageBox::DestructiveRole);
    box.setDefaultButton(dismiss);
    box.exec();
    if (box.clickedButton() == never)
        settings::setTurboKvWarningSuppressed(true);
    return true;
}

ParsedReasoning parseReasoningFromExtras(const QStringList &extras)
{
    ParsedReasoning r;
    static const QRegularExpression effortRe(QStringLiteral("\"reasoning_effort\"\\s*:\\s*\"([^\"]+)\""));
    static const QStringList valid{QStringLiteral("off"),    QStringLiteral("none"), QStringLiteral("minimal"),
                                   QStringLiteral("low"),    QStringLiteral("medium"), QStringLiteral("high"),
                                   QStringLiteral("xhigh"),  QStringLiteral("extra_high"), QStringLiteral("max")};
    const qsizetype n = extras.size();
    qsizetype i = 0;
    while (i < n) {
        const QString &arg = extras[i];
        const QString low = arg.toLower();
        if ((low == QLatin1String("--reasoning") || low == QLatin1String("--think")) && i + 1 < n) {
            const QString val = extras[i + 1].trimmed().toLower();
            if (low == QLatin1String("--reasoning")) {
                if (QStringList{QStringLiteral("off"), QStringLiteral("false"), QStringLiteral("0"), QStringLiteral("no"),
                                QStringLiteral("disable")}
                        .contains(val))
                    r.reasoning = QStringLiteral("off");
            } else {
                const auto v = py::toInt(Json(val.toStdString()));
                if (v)
                    r.budget = int(*v);
                else
                    r.leftover << arg << extras[i + 1];
            }
            i += 2;
            continue;
        }
        if ((low == QLatin1String("--reasoning-budget") || low == QLatin1String("--think-budget")) && i + 1 < n) {
            const auto v = py::toInt(Json(extras[i + 1].toStdString()));
            if (v)
                r.budget = int(*v);
            else
                r.leftover << arg << extras[i + 1];
            i += 2;
            continue;
        }
        if (low == QLatin1String("--reasoning-effort") && i + 1 < n) {
            const QString candidate = extras[i + 1].trimmed().toLower();
            if (candidate == QLatin1String("default"))
                r.reasoning = QStringLiteral("auto");
            else if (candidate == QLatin1String("none"))
                r.reasoning = QStringLiteral("off");
            else if (valid.contains(candidate))
                r.reasoning = candidate;
            else
                r.leftover << arg << extras[i + 1];
            i += 2;
            continue;
        }
        if (low == QLatin1String("--chat-template-kwargs") && i + 1 < n) {
            const QString payload = extras[i + 1];
            const auto m = effortRe.match(payload);
            if (m.hasMatch()) {
                const QString candidate = m.captured(1).trimmed().toLower();
                if (valid.contains(candidate))
                    r.reasoning = candidate == QLatin1String("none") ? QStringLiteral("off") : candidate;
                i += 2;
                continue;
            }
            r.leftover << arg << payload;
            i += 2;
            continue;
        }
        r.leftover << arg;
        ++i;
    }
    return r;
}

ParsedReasoningBudget parseReasoningBudgetExtras(const QStringList &extras)
{
    ParsedReasoningBudget r;
    const qsizetype n = extras.size();
    qsizetype i = 0;
    while (i < n) {
        const QString &arg = extras[i];
        const QString low = arg.toLower();
        if (low == QLatin1String("--reasoning-budget-message") && i + 1 < n) {
            r.message = extras[i + 1];
            i += 2;
            continue;
        }
        if (low == QLatin1String("--reasoning-budget-min") && i + 1 < n) {
            if (const auto v = py::toInt(Json(extras[i + 1].toStdString())))
                r.budgetMin = int(std::clamp<long long>(*v, -1, 1048576));
            else
                r.leftover << arg << extras[i + 1];
            i += 2;
            continue;
        }
        r.leftover << arg;
        ++i;
    }
    return r;
}

ParsedModeledValues parseModeledValueExtras(const QStringList &extras)
{
    static const QStringList formats{QStringLiteral("auto"), QStringLiteral("none"), QStringLiteral("deepseek"),
                                     QStringLiteral("deepseek-legacy")};
    static const QStringList samplings{QStringLiteral("auto"), QStringLiteral("greedy"), QStringLiteral("probabilistic")};
    ParsedModeledValues r;
    // Python int(): optional sign, digits, surrounding whitespace and '_' separators.
    auto pyInt = [](const QString &text) { return py::toInt(Json(text.toStdString())); };
    const qsizetype n = extras.size();
    qsizetype i = 0;
    while (i < n) {
        const QString &arg = extras[i];
        const QString low = arg.toLower();
        if (i + 1 < n) {
            const QString next = extras[i + 1];
            if (low == QLatin1String("--reasoning-format")) {
                const QString cand = next.trimmed().toLower();
                if (formats.contains(cand))
                    r.reasoningFormat = cand;
                else
                    r.leftover << arg << next;
                i += 2;
                continue;
            }
            if (low == QLatin1String("--sleep-idle-seconds")) {
                if (const auto v = pyInt(next))
                    r.sleepIdleSeconds = int(std::clamp<long long>(*v, -1, 86400));
                else
                    r.leftover << arg << next;
                i += 2;
                continue;
            }
            if (low == QLatin1String("--spec-draft-sampling")) {
                const QString cand = next.trimmed().toLower();
                if (samplings.contains(cand))
                    r.specDraftSampling = cand;
                else
                    r.leftover << arg << next;
                i += 2;
                continue;
            }
            if (low == QLatin1String("--spec-draft-n-ubatch")) {
                if (const auto v = pyInt(next))
                    r.specDraftNUbatch = int(std::clamp<long long>(*v, 0, 16384));
                else
                    r.leftover << arg << next;
                i += 2;
                continue;
            }
        }
        r.leftover << arg;
        ++i;
    }
    return r;
}

ExpertPanel::ExpertPanel(QWidget *parent) : QWidget(parent)
{
    m_saveTimer = new QTimer(this);
    m_saveTimer->setSingleShot(true);
    m_saveTimer->setInterval(300);
    connect(m_saveTimer, &QTimer::timeout, this, &ExpertPanel::emitStateChanged);
    m_dragTimer = new QTimer(this);
    m_dragTimer->setSingleShot(true);
    m_dragTimer->setInterval(120);
    connect(m_dragTimer, &QTimer::timeout, this, &ExpertPanel::flushDragRecompute);
    m_hideSavedTimer = new QTimer(this);
    m_hideSavedTimer->setSingleShot(true);
    m_hideSavedTimer->setInterval(1500);
    connect(m_hideSavedTimer, &QTimer::timeout, this, [this] { m_savedLbl->setVisible(false); });

    auto *modeRow = new QHBoxLayout;
    modeRow->setContentsMargins(0, 0, 0, 4);
    modeRow->setSpacing(6);
    m_btnAuto = new QPushButton(QString::fromUtf8("⚙ Auto"));
    m_btnAuto->setCheckable(true);
    m_btnAuto->setChecked(true);
    m_btnAuto->setToolTip(tip("Change one value while AutoTuner safely adjusts related values to keep the configuration "
                              "practical for your hardware.",
                              "Each edited field becomes a pinned override and compute_config() re-runs around it. Context, "
                              "KV-cache precision, memory placement, and other dependent values may change so the resulting "
                              "VRAM/RAM plan still fits."));
    connect(m_btnAuto, &QPushButton::clicked, this, [this] { setMode(QStringLiteral("auto")); });
    modeRow->addWidget(m_btnAuto);
    m_btnManual = new QPushButton(QString::fromUtf8("✎ Manual"));
    m_btnManual->setCheckable(true);
    m_btnManual->setToolTip(tip("Keeps every value exactly as you enter it, without automatic safety adjustments.",
                                "The panel assembles a TunedConfig directly from the widget values; compute_config() is not "
                                "re-run. Invalid or overcommitted memory, thread, batch, or fork-specific combinations can "
                                "therefore make llama-server slow down or fail to start."));
    connect(m_btnManual, &QPushButton::clicked, this, [this] { setMode(QStringLiteral("manual")); });
    modeRow->addWidget(m_btnManual);
    m_btnReset = new QPushButton(QString::fromUtf8("⟲ Reset"));
    m_btnReset->setToolTip(tip("Removes this model's saved Expert changes and returns to the fully automatic recommendation.",
                               "The per-model Expert snapshot and pinned overrides are deleted, then compute_config() is run "
                               "again from the current model metadata, hardware state, performance target, and launch "
                               "options."));
    connect(m_btnReset, &QPushButton::clicked, this, &ExpertPanel::resetRequested);
    modeRow->addWidget(m_btnReset);
    m_savedLbl = new QLabel(QString::fromUtf8("✓ saved"));
    m_savedLbl->setProperty("themeRole", QStringLiteral("saved"));
    m_savedLbl->setVisible(false);
    modeRow->addWidget(m_savedLbl);
    modeRow->addStretch(1);
    m_btnClose = new QPushButton(QString::fromUtf8("✕"));
    m_btnClose->setFixedWidth(28);
    m_btnClose->setToolTip(tip("Closes the Expert editor and returns to the normal configuration preview.",
                               "This only changes the visible panel. Saved Expert overrides remain associated with the "
                               "selected model until you use Reset; no server is started or stopped."));
    connect(m_btnClose, &QPushButton::clicked, this, &ExpertPanel::closeRequested);
    modeRow->addWidget(m_btnClose);

    buildWidgets();

    auto *outer = new QVBoxLayout(this);
    outer->setContentsMargins(2, 2, 2, 2);
    outer->setSpacing(2);
    outer->addLayout(modeRow);
    auto *scroll = new QScrollArea;
    scroll->setWidgetResizable(true);
    scroll->setFrameShape(QFrame::NoFrame);
    scroll->setWidget(m_inner);
    outer->addWidget(scroll, 1);
}

void ExpertPanel::buildWidgets()
{
    m_inner = new QWidget;
    auto *grid = new QGridLayout(m_inner);
    grid->setContentsMargins(4, 0, 4, 0);
    grid->setHorizontalSpacing(8);
    grid->setVerticalSpacing(3);
    int row = 0;
    auto add = [&](const QString &label, QWidget *widget, const QString &tooltip) {
        auto *lw = new QLabel(label);
        lw->setProperty("themeRole", QStringLiteral("muted"));
        grid->addWidget(lw, row, 0);
        grid->addWidget(widget, row, 1);
        if (!tooltip.isEmpty()) {
            widget->setToolTip(tooltip);
            if (auto *sliderRow = qobject_cast<SliderSpinRow *>(widget))
                sliderRow->setRowToolTip(tooltip);
            lw->setToolTip(tooltip);
        }
        ++row;
    };
    // Slider + spin box (+ toggle pill for the special value) in one row. `kind`: the Auto-mode
    // pin this value belongs to, so a drag is recomputed debounced and once more on release.
    auto so = [](int spinWidth, const QList<int> &steps = {}, std::optional<double> special = std::nullopt,
                 const QString &specialLabel = QString(), const QString &specialTooltip = QString(),
                 std::optional<double> restore = std::nullopt, bool specialAtEnd = false, int stepAlign = 1) {
        SliderSpinRow::Options o;
        o.spinWidth = spinWidth;
        o.steps = steps;
        o.specialValue = special;
        o.specialLabel = specialLabel;
        o.specialTooltip = specialTooltip;
        o.defaultRestore = restore;
        o.specialAtEnd = specialAtEnd;
        o.stepAlign = stepAlign;
        return o;
    };
    auto slider = [this](QAbstractSpinBox *sp, const SliderSpinRow::Options &options, const char *kind) {
        auto *sliderRow = new SliderSpinRow(sp, options);
        m_sliderRows << sliderRow;
        const QString k = QString::fromLatin1(kind);
        if (!k.isEmpty()) {
            m_dragRows.insert(k, sliderRow);
            connect(sliderRow->slider(), &QSlider::sliderReleased, this, [this, k] { onSliderReleased(k); });
        }
        return sliderRow;
    };
    // A muted status line across both columns.
    auto addFull = [&](QLabel *label) {
        label->setWordWrap(true);
        label->setProperty("themeRole", QStringLiteral("muted"));
        label->setStyleSheet(QStringLiteral("font-size: 10px;"));
        grid->addWidget(label, row, 0, 1, 2);
        ++row;
    };
    auto section = [&](const QString &title) {
        auto *sl = new QLabel(QString::fromUtf8("── %1 ──").arg(title));
        sl->setProperty("themeRole", QStringLiteral("section"));
        grid->addWidget(sl, row, 0, 1, 2);
        ++row;
    };
    auto dspin = [](double lo, double hi, double step, int decimals) {
        auto *s = new QDoubleSpinBox;
        s->setRange(lo, hi);
        s->setSingleStep(step);
        s->setDecimals(decimals);
        return s;
    };
    auto spin = [](int lo, int hi, int step = 1) {
        auto *s = new QSpinBox;
        s->setRange(lo, hi);
        s->setSingleStep(step);
        return s;
    };

    section(QStringLiteral("Context & KV cache"));
    m_spCtx = spin(1024, 4194304, 1024);
    m_spCtx->setGroupSeparatorShown(true);
    connect(m_spCtx, &QSpinBox::valueChanged, this, [this] { onEdit(QStringLiteral("user_ctx")); });
    add(QStringLiteral("Context tokens"), slider(m_spCtx, so(116, {1024, 2048, 4096, 8192, 12288, 16384, 24576, 32768, 49152, 65536, 98304, 131072, 196608, 262144, 393216, 524288, 786432, 1048576, 2097152, 4194304}), "user_ctx"),
        tip("Sets the total KV-cache context pool shared or split across active slots. Larger values handle longer "
            "prompts and histories but consume more memory.",
            "Passed as llama-server --ctx-size (-c). This is the total KV pool across all parallel slots: non-unified "
            "divides -c across slots, while --kv-unified lets slots share the pool dynamically. In Auto mode, changing it "
            "replans KV precision and placement."));
    m_lblCtxParallelInfo = new QLabel;
    m_lblCtxParallelInfo->setWordWrap(true);
    m_lblCtxParallelInfo->setProperty("themeRole", QStringLiteral("muted"));
    m_lblCtxParallelInfo->setVisible(false);
    add(QString(), m_lblCtxParallelInfo, QString());
    m_lblPleModeStatus = new QLabel;
    m_lblPleModeStatus->setWordWrap(true);
    m_lblPleModeStatus->setProperty("themeRole", QStringLiteral("muted"));
    m_lblPleModeStatus->setVisible(false);
    add(QString(), m_lblPleModeStatus, QString());
    m_cbCacheK = new QComboBox;
    m_cbCacheK->addItems(kKvQuantOptions);
    connect(m_cbCacheK, &QComboBox::currentTextChanged, this,
            [this](const QString &v) { onKvQuantChanged(QStringLiteral("force_cache_k"), v); });
    add(QStringLiteral("K-quant"), m_cbCacheK,
        tip("Chooses the quality and memory use of the model's attention-key memory. Higher precision is safer for recall; "
            "lower precision saves VRAM or RAM.",
            "This maps to --cache-type-k. f16 uses the most memory, q8_0 is a high-quality compromise, and q4/q5 or "
            "TurboQuant formats compress more aggressively. q2_0 / q2_1 (experimental 2-bit, llama.cpp PR #33243) need a build "
            "that lists them and are implemented upstream for CPU and Vulkan; otherwise the launch falls back to q4_0. Flash Attention is required for quantized KV types on supported "
            "llama.cpp builds."));
    m_cbCacheV = new QComboBox;
    m_cbCacheV->addItems(kKvQuantOptions);
    connect(m_cbCacheV, &QComboBox::currentTextChanged, this,
            [this](const QString &v) { onKvQuantChanged(QStringLiteral("force_cache_v"), v); });
    add(QStringLiteral("V-quant"), m_cbCacheV,
        tip("Chooses the quality and memory use of the attention-value cache. Lower precision can free substantial memory "
            "for a longer context.",
            "This maps to --cache-type-v. With Flash Attention, compatible AMD/Vulkan builds can use an asymmetric K/V plan, "
            "often keeping K at higher precision than V. Some backends or older builds require matching types and may "
            "reject unsupported combinations."));

    section(QStringLiteral("Layer placement"));
    m_spNgl = spin(0, 999);
    connect(m_spNgl, &QSpinBox::valueChanged, this, [this] { onEdit(QStringLiteral("force_ngl")); });
    add(QStringLiteral("GPU layers (ngl)"), slider(m_spNgl, so(92, {}, 999.0, QStringLiteral("All"), QStringLiteral("Offload every layer to GPU (999)"), 32.0), "force_ngl"),
        tip("Controls how much of a regular dense model runs on the GPU. More GPU layers are usually faster but consume "
            "more VRAM.",
            "Passed as --n-gpu-layers. 0 keeps layers on CPU; 999 requests full offload and lets llama.cpp clamp to the "
            "model's actual layer count. Mixture-of-Experts placement is governed separately by n_cpu_moe."));
    m_spNcpumoe = spin(0, 999);
    connect(m_spNcpumoe, &QSpinBox::valueChanged, this, [this] { onEdit(QStringLiteral("force_n_cpu_moe")); });
    add(QStringLiteral("n_cpu_moe"), slider(m_spNcpumoe, so(92, {}, 0.0, QStringLiteral("GPU"), QStringLiteral("Keep all MoE expert layers on GPU (0)"), 8.0), "force_n_cpu_moe"),
        tip("For Mixture-of-Experts models, moves expert layers to system RAM when VRAM is limited. More CPU expert layers "
            "save VRAM but are usually slower.",
            "Passed as --n-cpu-moe. It affects MoE expert tensors rather than the dense shared layers controlled by "
            "--n-gpu-layers. 0 keeps eligible experts GPU-resident; larger values progressively offload them."));
    m_spExpertUsed = spin(0, 512);
    m_spExpertUsed->setObjectName(QStringLiteral("expertUsedCount"));
    m_spExpertUsed->setSpecialValueText(QStringLiteral("Default (0)"));
    connect(m_spExpertUsed, &QSpinBox::valueChanged, this,
            [this] { onEdit(QStringLiteral("force_expert_used_count")); });
    add(QStringLiteral("Active experts"), slider(m_spExpertUsed, so(108, {}, 0.0, QStringLiteral("Auto"), QStringLiteral("Use the model's GGUF default active expert count"), 8.0), "force_expert_used_count"),
        tip("Overrides how many routed experts a Mixture-of-Experts model activates per token. Fewer experts can speed up "
            "generation; more experts can improve quality at higher compute cost.",
            "Passed as --override-kv <arch>.expert_used_count=int:N when N > 0 (0 leaves the GGUF default untouched). Only "
            "available on MoE models with a scalar expert_used_count key; per-layer array keys (such as nemotron_h_moe) "
            "are disabled because llama.cpp ignores scalar overrides on arrays."));
    m_lblExpertUsedStatus = new QLabel;
    m_lblExpertUsedStatus->setObjectName(QStringLiteral("expertUsedStatus"));
    addFull(m_lblExpertUsedStatus);
    m_lblExpertUsedStatus->setVisible(false);

    section(QStringLiteral("Attention & context scaling"));
    m_spIndexerTopK = spin(0, 1048576, 4);
    m_spIndexerTopK->setObjectName(QStringLiteral("indexerTopK"));
    m_spIndexerTopK->setGroupSeparatorShown(true);
    m_spIndexerTopK->setSpecialValueText(QStringLiteral("Default (0)"));
    connect(m_spIndexerTopK, &QSpinBox::valueChanged, this, &ExpertPanel::onIndexerTopKChanged);
    add(QStringLiteral("Sparse attn top-k"), slider(m_spIndexerTopK, so(116, {128, 256, 512, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288, 16384, 24576, 32768, 49152, 65536, 98304, 131072, 196608, 262144, 524288, 1048576}, 0.0, QStringLiteral("Auto"), QStringLiteral("Use the model's GGUF default sparse-attention top-k"), 4096.0, false, 4), "force_indexer_top_k"),
        tip("Increases or reduces how many context tokens sparse-attention models (such as Qwen4 QSA, DeepSeek DSA, or "
            "GLM5-Next) attend to per query. Higher values improve long-context recall at some speed and HIP "
            "compute-buffer cost.",
            "Passed as --override-kv <arch>.attention.indexer.top_k=int:N when N > 0 (0 keeps the GGUF default, e.g. 2048 "
            "on Qwen4-35B-A3B). Automatically aligned to the model's compress_ratio / kpool block size (e.g. multiples of "
            "4 on qwen4exp) so llama-server never aborts on load."));
    m_lblIndexerStatus = new QLabel;
    addFull(m_lblIndexerStatus);
    m_lblIndexerStatus->setVisible(false);
    m_spYarnAttn = dspin(0.0, 4.0, 0.05, 2);
    m_spYarnAttn->setObjectName(QStringLiteral("yarnAttnFactor"));
    m_spYarnAttn->setSpecialValueText(QStringLiteral("Auto"));
    connect(m_spYarnAttn, &QDoubleSpinBox::valueChanged, this,
            [this] { onEdit(QStringLiteral("force_yarn_attn_factor")); });
    add(QStringLiteral("YaRN attn factor"), slider(m_spYarnAttn, so(92, {}, 0.0, QStringLiteral("Auto"), QStringLiteral("Leave --yarn-attn-factor at llama.cpp's default"), 1.10), "force_yarn_attn_factor"),
        tip("Adjusts the attention magnitude scaling used at extended contexts. Auto lets llama.cpp choose the model's "
            "default scaling.",
            "Passed as --yarn-attn-factor F when F > 0 (Auto omits the flag). Scales sqrt(t) / attention magnitude across "
            "RoPE/YaRN layers; values slightly above 1.0 (for example 1.05\u20131.25) sharpen attention logits on "
            "stretched contexts."));

    section(QStringLiteral("MoE cache"));
    m_cbMoeCacheMode = new QComboBox;
    m_cbMoeCacheMode->addItem(QStringLiteral("Auto"), QStringLiteral("auto"));
    m_cbMoeCacheMode->addItem(QStringLiteral("Manual"), QStringLiteral("manual"));
    m_cbMoeCacheMode->addItem(QStringLiteral("Off"), QStringLiteral("off"));
    m_cbMoeCacheMode->addItem(QStringLiteral("Native automatic (llama.cpp)"), QString::fromLatin1(tuning::kMoeModeNative));
    connect(m_cbMoeCacheMode, &QComboBox::currentIndexChanged, this, [this] {
        updateMoeCacheWidgets();
        onEdit(QStringLiteral("moe_cache"));
        scheduleSave();
    });
    add(QStringLiteral("Mode"), m_cbMoeCacheMode,
        tip("Controls the llama.cpp expert caches for Mixture-of-Experts models: a VRAM cache for experts kept in system "
            "RAM and, on supporting builds, a RAM cache that reads experts from the GGUF on demand. Auto decides both "
            "sizes; Off never adds them.",
            "Maps to --moe-cache-mib (device tier) and --moe-cache-host-mib (disk-backed host tier, llama.cpp PR #33248; "
            "requires the device tier). Both sizes are planned together right before each launch from free VRAM/RAM, the "
            "existing CPU-MoE placement, the KV cache and the GGUF's storage (NVMe/SSD only). Support is detected from "
            "the selected binary's --help; unsupported options are omitted. Native automatic passes --moe-cache-fit "
            "(llama.cpp PR #34318): the server measures the model at every start and picks the expert placement, cache size, "
            "load mode, threads and batch sizes itself. It needs a build that offers the option."));
    m_moeKeepBox = new QWidget;
    {
        auto *keepGrid = new QGridLayout(m_moeKeepBox);
        keepGrid->setContentsMargins(0, 0, 0, 0);
        int n = 0;
        for (const auto &[key, label] : {std::pair{"threads", "threads"}, std::pair{"batch_threads", "batch threads"},
                                         std::pair{"batch", "batch"}, std::pair{"ubatch", "ubatch"},
                                         std::pair{"load_mode", "Load mode"}, std::pair{"n_cpu_moe", "n-cpu-moe"},
                                         std::pair{"moe_device_cache", "Device cache (VRAM)"}}) {
            auto *box = new QCheckBox(QString::fromLatin1(label));
            box->setObjectName(QStringLiteral("moeKeep_") + QLatin1String(key));
            connect(box, &QCheckBox::toggled, this, [this] {
                updateMoeCacheWidgets();
                onEdit(QStringLiteral("moe_cache"));
                scheduleSave();
            });
            m_moeKeep.insert(QString::fromLatin1(key), box);
            keepGrid->addWidget(box, n / 2, n % 2);
            ++n;
        }
    }
    add(QStringLiteral("Keep my values"), m_moeKeepBox,
        tip("Only for Native automatic: checked values are passed as you set them, llama.cpp chooses the others. Changing a "
            "value here or below checks it.",
            "Unchecked: the argument is left out of the command, so --moe-cache-fit may pick it. Checked: the value from this "
            "panel is passed and llama.cpp keeps it. A value of 0 cannot be passed and stays automatic."));
    // 5.8.8: the third way of the MoE settings - reach a speed instead of setting values.
    m_btnMoeTarget = new QPushButton(QString::fromUtf8("Optimize for a target speed…"));
    m_btnMoeTarget->setObjectName(QStringLiteral("moeTargetSpeed"));
    connect(m_btnMoeTarget, &QPushButton::clicked, this, [this] {
        flushPendingSave();
        emit targetSpeedRequested();
    });
    add(QStringLiteral("Target speed"), m_btnMoeTarget,
        tip("Opens the advanced optimization with a target speed in tok/s. It measures your current settings and llama.cpp's "
            "native automatic first, then changes only the values you did not lock.",
            "Uses real measurements of the same model, context, KV cache types and quantization; none of them is changed. "
            "Native automatic is measured only on builds that offer --moe-cache-fit. The best stable result is shown and "
            "saved as a profile only when you confirm it. A target speed is not guaranteed; if it is missed, the report "
            "names the best candidate and the bottleneck."));
    auto mibSpin = [&]() {
        auto *sp = spin(0, 1 << 20, 256);
        sp->setSpecialValueText(QStringLiteral("Auto"));
        sp->setSuffix(QStringLiteral(" MiB"));
        sp->setGroupSeparatorShown(true);
        connect(sp, &QSpinBox::valueChanged, this, [this] {
            onEdit(QStringLiteral("moe_cache"));
            scheduleSave();
        });
        return sp;
    };
    m_spMoeDeviceMib = mibSpin();
    add(QStringLiteral("Device cache (VRAM)"), slider(m_spMoeDeviceMib, so(116, {512, 1024, 2048, 3072, 4096, 6144, 8192, 12288, 16384, 24576, 32768, 49152, 65536, 98304, 131072}, 0.0, QStringLiteral("Auto"), QStringLiteral("Let AutoTuner size the VRAM expert cache (0 MiB)"), 4096.0), "moe_cache"),
        tip("VRAM reserved for recently used experts that otherwise live in system RAM. Auto sizes it from the VRAM left "
            "after the placement plan.",
            "Passed as --moe-cache-mib. Editable in Manual mode; Auto (0) lets AutoTuner calculate it. A value above the "
            "safe VRAM headroom is reduced before launch and the change is logged."));
    m_spMoeHostMib = mibSpin();
    add(QStringLiteral("Host cache (RAM)"), slider(m_spMoeHostMib, so(116, {1024, 2048, 4096, 8192, 12288, 16384, 24576, 32768, 49152, 65536, 98304, 131072, 196608, 262144}, 0.0, QStringLiteral("Auto"), QStringLiteral("Let AutoTuner size the RAM expert cache (0 MiB)"), 8192.0), "moe_cache"),
        tip("RAM cache for experts read on demand from the GGUF file. Only used when RAM is tight, the model is on an "
            "SSD/NVMe drive and enough safe RAM remains.",
            "Passed as --moe-cache-host-mib on llama.cpp builds that expose it. Editable in Manual mode; Auto (0) lets "
            "AutoTuner decide. Never used on HDD, network or removable storage; the OS keeps max(4 GiB, 10 %) of RAM."));
    m_lblMoeStatus = new QLabel;
    m_lblMoeStatus->setWordWrap(true);
    m_lblMoeStatus->setProperty("themeRole", QStringLiteral("muted"));
    add(QStringLiteral("Status"), m_lblMoeStatus, QString());
    updateMoeCacheWidgets();

    section(QStringLiteral("Threads & batching"));
    m_spThreads = spin(1, 256);
    add(QStringLiteral("threads"), slider(m_spThreads, so(92), ""),
        tip("Sets how many CPU threads generate tokens. AutoTuner normally picks a sensible value for your processor.",
            "Passed as --threads / -t for the token-generation phase. Too few threads can bottleneck CPU work; too many can "
            "increase scheduling, cache, and hybrid-core overhead without improving speed."));
    m_spBatchThreads = spin(1, 256);
    add(QStringLiteral("batch threads"), slider(m_spBatchThreads, so(92), ""),
        tip("Sets CPU parallelism while the initial prompt is processed. A good value can reduce time to the first "
            "generated token.",
            "Passed as --threads-batch / -tb. Prompt ingestion can use different parallelism from token generation; "
            "excessive threads may hurt on hybrid CPUs or when several servers share the machine."));
    m_spBatch = spin(1, 16384, 64);
    add(QStringLiteral("batch"), slider(m_spBatch, so(92, {32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384}), ""),
        tip("Controls how many prompt tokens llama.cpp may prepare together. Larger batches can process prompts faster but "
            "need more temporary memory.",
            "Passed as --batch-size / -b. This is the logical maximum batch and must be at least as large as the physical "
            "micro-batch. Very high values can increase compute-buffer VRAM/RAM or fail on constrained backends."));
    m_spUbatch = spin(1, 16384, 64);
    add(QStringLiteral("ubatch"), slider(m_spUbatch, so(92, {32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384}), ""),
        tip("Sets the smaller chunks actually sent through the model during prompt processing. Smaller chunks use less "
            "peak memory; larger chunks may be faster.",
            "Passed as --ubatch-size / -ub. llama.cpp divides the logical batch into these physical micro-batches. It should "
            "not exceed batch size, and backend-specific memory limits often determine the best value."));

    section(QStringLiteral("Parallelism"));
    m_spParallel = spin(1, 32);
    m_spParallel->setEnabled(false);
    connect(m_spParallel, &QSpinBox::valueChanged, this, [this] { onEdit(QStringLiteral("force_n_parallel")); });
    m_chkParallel = new ToggleSwitch(QStringLiteral("Parallel slots (--parallel / -np)"));
    connect(m_chkParallel, &QCheckBox::toggled, m_spParallel, &QSpinBox::setEnabled);
    connect(m_chkParallel, &QCheckBox::toggled, this, [this] { onEdit(QStringLiteral("force_n_parallel")); });
    add(QString(), m_chkParallel,
        tip("Allows several requests or agents to run concurrently on this server. Multi-slot overhead comes from compute "
            "workspace and either splitting -c per slot or enabling Unified KV.",
            "Enables a manual --parallel / -np override. llama.cpp allocates -c as the total KV pool: non-unified splits -c "
            "equally per slot, whereas --kv-unified shares the full pool. Some architectures (Kolibri/Bienenelfe 1.1, "
            "encoder-decoder) force --parallel 1."));
    add(QStringLiteral("parallel slots"), slider(m_spParallel, so(92), "force_n_parallel"),
        tip("Chooses the exact number of simultaneous request slots after the parallel override is enabled.",
            "Passed as --parallel N. With Unified KV off, each slot gets floor(-c / N) tokens; increase Context tokens or "
            "enable Unified KV to preserve long per-slot windows. AutoTuner suggests 3 with at least 24 GiB free on the "
            "largest GPU and otherwise 2."));

    section(QStringLiteral("Flags"));
    m_chkFa = new ToggleSwitch(QStringLiteral("flash attention (-fa)"));
    add(QString(), m_chkFa,
        tip("Uses a faster, more memory-efficient attention implementation when the selected backend supports it.",
            "Passed as --flash-attn / -fa. It is required by llama.cpp for quantized KV-cache types and can reduce "
            "attention memory traffic. Unsupported GPU/backend combinations may ignore or reject it."));
    m_cbLoadMode = new QComboBox;
    m_cbLoadMode->addItem(QStringLiteral("auto (runtime/device default)"), QStringLiteral("auto"));
    m_cbLoadMode->addItem(QStringLiteral("none (normal reads)"), QStringLiteral("none"));
    m_cbLoadMode->addItem(QStringLiteral("mmap"), QStringLiteral("mmap"));
    m_cbLoadMode->addItem(QStringLiteral("mlock (without mmap, b10151+)"), QStringLiteral("mlock"));
    m_cbLoadMode->addItem(QStringLiteral("mmap + mlock"), QStringLiteral("mmap+mlock"));
    m_cbLoadMode->addItem(QStringLiteral("direct I/O"), QStringLiteral("dio"));
    add(QStringLiteral("model load mode"), m_cbLoadMode,
        tip("Chooses whether model weights are mapped, read normally, locked in RAM, or loaded through direct I/O. Auto "
            "keeps llama.cpp's default.",
            "Passed as --load-mode MODE. Since b10151, mlock means locking without mmap and mmap+mlock explicitly combines "
            "both. none disables mapping without locking; dio requests DirectIO when the platform supports it. Locking "
            "still requires sufficient RAM and OS privileges. AutoTuner blocks it on old or unprobeable GPU builds with the "
            "historic Vulkan host-buffer crash."));
    m_chkJinja = new ToggleSwitch(QStringLiteral("--jinja"));
    add(QString(), m_chkJinja,
        tip("Lets llama-server format messages using the chat template stored with the model, including supported "
            "reasoning output handling.",
            "Passed as --jinja. llama.cpp renders the GGUF/Jinja template for the OpenAI-compatible chat API and can "
            "separate supported <think> traces into reasoning_content. A missing or broken template may require a "
            "different template override."));
    m_chkVerbose = new ToggleSwitch(QStringLiteral("--verbose"));
    add(QString(), m_chkVerbose,
        tip("Prints much more server detail for troubleshooting. Leave it off for a quieter terminal during normal use.",
            "Passed as --verbose. The llama-server terminal includes additional request, scheduler, model, and backend "
            "diagnostics; this can produce large logs and may expose prompt/request metadata during debugging."));
    m_chkMetrics = new ToggleSwitch(QStringLiteral("--metrics (/metrics)"));
    add(QString(), m_chkMetrics,
        tip("Adds a monitoring page that tools such as Prometheus can read. It does not change model quality.",
            "Passed as --metrics and exposes GET /metrics on the same server host and port. The endpoint reports "
            "operational counters and timings; if you bind beyond localhost, protect it with the same network controls as "
            "the inference API."));
    m_chkSlotsApi = new ToggleSwitch(QStringLiteral("--slots (/slots API)"));
    add(QString(), m_chkSlotsApi,
        tip("Lets AutoTuner show how many request slots are busy or available. It is mainly useful when serving concurrent "
            "clients.",
            "Passed as --slots and enables llama-server's GET /slots endpoint. AutoTuner polls compatible builds for "
            "busy/total state. The endpoint can reveal runtime details, so avoid exposing it on an untrusted network."));
    m_cbChatAgent = dataCombo({{"default (browser tools in v1.2+)", "off"},
                               {"browser tools (legacy --ui-agent)", "ui-agent"},
                               {"server tools + MCP proxy (--agent)", "agent"}});
    add(QStringLiteral("Llama Chat agent"), m_cbChatAgent,
        tip("Llama Chat offers browser tools by default in llama.cpp v1.2.0+. Older builds can enable them with the "
            "legacy browser-tools setting. Full server agent mode grants local server tools and MCP proxy access.",
            "The legacy browser-tools setting passes --ui-agent to older builds; v1.2.0+ ignores that flag, so "
            "AutoTuner omits it. --agent enables the server's own tools and CORS proxy. Older builds prune unsupported "
            "flags automatically."));
    m_cbKvUnified = dataCombo({{"auto (llama.cpp default)", "auto"}, {"on (--kv-unified)", "on"},
                               {"off (--no-kv-unified)", "off"}});
    add(QStringLiteral("Unified KV cache"), m_cbKvUnified,
        tip("Controls whether parallel slots share one unified KV-cache pool or keep separate per-slot allocations.",
            "Passed as --kv-unified or --no-kv-unified. Auto enables --kv-unified for parallel sparse K-pool and "
            "hy_v4_flash models and keeps non-unified per-slot streams for standard architectures."));
    // 5.8.0: the unified-KV mode changes the context plan, so it cascades in Auto mode.
    connect(m_cbKvUnified, &QComboBox::currentIndexChanged, this, [this] { onEdit(QStringLiteral("kv_unified")); });
    m_chkBackendSampling = new ToggleSwitch(QStringLiteral("Backend sampling (-bs, experimental)"));
    add(QString(), m_chkBackendSampling,
        tip("Offloads token sampling onto the GPU backend instead of copying logits back to the CPU each step.",
            "Passed as --backend-sampling (experimental). Can reduce decode latency on supported backends, especially for "
            "large vocabularies."));
    m_chkSwaFull = new ToggleSwitch(QStringLiteral("Full SWA cache (--swa-full)"));
    add(QString(), m_chkSwaFull,
        tip("Keeps full-size KV cache for sliding-window attention models instead of compacting older tokens.",
            "Passed as --swa-full. Increases KV memory usage on SWA models (e.g. Gemma, Mellum) in exchange for reusing "
            "prompt prefixes across long sessions without re-evaluating evicted windows."));
    m_chkNoWarmup = new ToggleSwitch(QStringLiteral("Skip warmup (--no-warmup)"));
    add(QString(), m_chkNoWarmup,
        tip("Skips llama-server's empty startup warmup pass so the server becomes ready faster.",
            "Passed as --no-warmup. Reduces model startup time, though the first real prompt may take slightly longer while "
            "shaders or buffers initialize."));
    m_chkConnect = new ToggleSwitch(QStringLiteral("P2P tunnel (--connect)"));
    add(QString(), m_chkConnect,
        tip("Opens a peer-to-peer llama-connect tunnel so remote clients can reach this server without manual port "
            "forwarding.",
            "Passed as --connect (llama.cpp b12187+, requires llama-connect). Use --connect-code in Extra CLI flags only if "
            "you want a fixed 40-character tunnel code; AutoTuner redacts tunnel codes in logs."));
    m_spSleepIdle = spin(-1, 86400, 60);
    m_spSleepIdle->setValue(-1);
    m_spSleepIdle->setSpecialValueText(QStringLiteral("Disabled (-1)"));
    add(QStringLiteral("Idle sleep (s)"), slider(m_spSleepIdle, so(116, {0, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200, 14400, 28800, 86400}, -1.0, QStringLiteral("Off"), QStringLiteral("Keep server awake permanently (-1)"), 600.0), ""),
        tip("Puts the server to sleep after this many idle seconds to release resources until the next request arrives. "
            "-1 disables sleeping.",
            "Passed as --sleep-idle-seconds N when N >= 0. Setting -1 omits the flag and keeps the server permanently "
            "awake."));
    m_cbNuma = new QComboBox;
    m_cbNuma->addItems(kNumaOptions);
    add(QStringLiteral("NUMA"), m_cbNuma,
        tip("Controls how memory and CPU work are spread on systems with more than one memory node or CPU socket. Most "
            "desktop PCs should leave this off.",
            "Maps to llama.cpp --numa distribute, isolate, or numactl. These modes change thread and memory locality on NUMA "
            "hardware; a wrong policy can increase cross-node traffic and reduce performance."));
    m_chkRope = new ToggleSwitch(QStringLiteral("RoPE scaling (YaRN)"));
    connect(m_chkRope, &QCheckBox::toggled, this, [this] { onEdit(QStringLiteral("force_rope_scale")); });
    add(QString(), m_chkRope,
        tip("Extends supported models beyond their original context length. It can handle longer input, but may reduce "
            "quality if the model or profile was not designed for it.",
            "Forces YaRN/RoPE scaling instead of following the matched YAML profile. AutoTuner derives the required factor "
            "from requested versus native context and emits the corresponding rope-scaling arguments. Turning it off keeps "
            "the native positional scale."));
    m_spRopeFactor = dspin(1.0, 32.0, 0.5, 1);
    add(QStringLiteral("RoPE factor"), slider(m_spRopeFactor, so(92), ""),
        tip("Sets how far the model's positional range is stretched. 1.0 means no extension; higher values target "
            "proportionally longer context.",
            "Used as the YaRN/RoPE scale factor when scaling is active. A factor that is too low cannot cover the requested "
            "context; an unnecessarily high factor can harm short-context accuracy. Manual mode accepts the value exactly "
            "as entered."));

    section(QStringLiteral("Sampling"));
    m_spTemp = dspin(0.0, 5.0, 0.05, 2);
    add(QStringLiteral("temperature"), slider(m_spTemp, so(92), ""),
        tip("Controls randomness. Lower values are more predictable; higher values are more varied but can become less "
            "reliable.",
            "Passed as --temp and rescales token logits before sampling. 0 is effectively deterministic in common llama.cpp "
            "sampling paths; the best nonzero value depends on the model and the other samplers."));
    m_spTopK = spin(0, 1000);
    add(QStringLiteral("top_k"), slider(m_spTopK, so(92, {}, 0.0, QStringLiteral("Off"), QStringLiteral("Disable top-k filtering (0)"), 40.0), ""),
        tip("Limits each next-token choice to the K most likely candidates. Smaller values are more focused; 0 disables "
            "this filter.",
            "Passed as --top-k. The sampler removes every token outside the top K before later probability filters run. "
            "Very small K can make output repetitive; large K approaches an unrestricted candidate set."));
    m_spTopP = dspin(0.0, 1.0, 0.01, 3);
    add(QStringLiteral("top_p"), slider(m_spTopP, so(92), ""),
        tip("Keeps the smallest group of likely tokens whose combined chance reaches this value. Lower values are safer and "
            "narrower.",
            "Passed as --top-p for nucleus sampling. At 1.0 it removes almost nothing; lower thresholds dynamically trim the "
            "probability tail. It interacts with temperature, top-k, and min-p in sampler order."));
    m_spMinP = dspin(0.0, 1.0, 0.01, 3);
    add(QStringLiteral("min_p"), slider(m_spMinP, so(92), ""),
        tip("Drops tokens that are far less likely than the current best choice. Higher values make output more focused.",
            "Passed as --min-p. A candidate must meet a probability floor relative to the highest-probability token, making "
            "the filter adapt to model confidence. 0 disables it; excessive values can reduce diversity."));
    m_spRep = dspin(0.5, 2.5, 0.01, 3);
    add(QStringLiteral("repeat_penalty"), slider(m_spRep, so(92), ""),
        tip("Discourages the model from repeating recent words or patterns. 1.0 means no penalty; slightly higher values "
            "reduce loops.",
            "Passed as --repeat-penalty and modifies logits for tokens found in the repeat window. Values that are too high "
            "can damage code, names, formatting, and intentional repetition."));
    m_spPresence = dspin(-2.0, 2.0, 0.1, 2);
    add(QStringLiteral("presence_penalty"), slider(m_spPresence, so(92), ""),
        tip("Encourages introducing new tokens instead of reusing ones already present. Positive values increase novelty; "
            "0 leaves it neutral.",
            "Passed as --presence-penalty. Unlike a count-based frequency penalty, it applies based on whether a token "
            "appeared at all. Negative values encourage reuse; strong positive values can hurt coherent code or "
            "terminology."));

    section(QStringLiteral("Speculative decoding"));
    m_spDraftNMax = spin(0, 64);
    m_spDraftNMax->setSpecialValueText(QStringLiteral("Profil (auto)"));
    connect(m_spDraftNMax, &QSpinBox::valueChanged, this, [this] { onEdit(QStringLiteral("force_draft_n_max")); });
    add(QStringLiteral("draft n-max"), slider(m_spDraftNMax, so(108, {}, 0.0, QStringLiteral("Auto"), QStringLiteral("Use profile draft_max default (0)"), 3.0), "force_draft_n_max"),
        tip("Limits how many tokens the faster draft path may propose per step. 0 uses the tested model profile; larger "
            "values are not automatically faster.",
            "Passed as --spec-draft-n-max N when an external -md drafter or embedded MTP head is active. 0 uses draft_max "
            "from the matched YAML profile (fallback 2). The main model must verify every proposal, and on AMD/Vulkan "
            "values above roughly 2–3 often add overhead."));
    m_cbSpecDraftSampling =
        dataCombo({{"auto (llama.cpp default)", "auto"}, {"greedy", "greedy"}, {"probabilistic", "probabilistic"}});
    add(QStringLiteral("draft sampling"), m_cbSpecDraftSampling,
        tip("Chooses whether speculative drafts use greedy argmax or probabilistic rejection sampling.",
            "Passed as --spec-draft-sampling {greedy,probabilistic} on llama.cpp b11371+. Auto omits the flag and uses "
            "llama.cpp's default (greedy)."));
    m_spSpecDraftUbatch = spin(0, 16384, 64);
    m_spSpecDraftUbatch->setSpecialValueText(QStringLiteral("Auto (0)"));
    add(QStringLiteral("draft ubatch"), slider(m_spSpecDraftUbatch, so(108, {64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384}, 0.0, QStringLiteral("Auto"), QStringLiteral("Leave draft ubatch at Auto (0)"), 512.0), ""),
        tip("Caps the physical micro-batch size of the speculative draft context to save VRAM. 0 leaves AutoTuner or "
            "llama.cpp in charge.",
            "Passed as --spec-draft-n-ubatch N on llama.cpp b11629+ when N > 0. Smaller values reduce draft compute-buffer "
            "VRAM on external DFlash/MTP/sibling drafters."));

    section(QStringLiteral("Reasoning / thinking"));
    m_lblReasoningStatus = new QLabel;
    addFull(m_lblReasoningStatus);
    m_cbReasoning = new QComboBox;
    m_cbReasoning->addItems({QStringLiteral("auto"), QStringLiteral("off"), QStringLiteral("minimal"), QStringLiteral("low"),
                             QStringLiteral("medium"), QStringLiteral("high"), QStringLiteral("xhigh"),
                             QStringLiteral("extra_high"), QStringLiteral("max")});
    add(QStringLiteral("Effort"), m_cbReasoning,
        tip("Chooses how much internal reasoning a compatible model should use. Auto leaves the decision to the model; Off "
            "requests no reasoning.",
            "Minimal through extra_high are sent as reasoning_effort via --chat-template-kwargs. Off emits --reasoning off; "
            "Auto emits no override. Support and accepted names depend on the model's Jinja template and llama.cpp build."));
    m_cbReasoningFormat = dataCombo({{"auto (llama.cpp default)", "auto"},
                                     {"none (raw in content)", "none"},
                                     {"deepseek (separate reasoning_content)", "deepseek"},
                                     {"deepseek-legacy (keep tags + reasoning_content)", "deepseek-legacy"}});
    add(QStringLiteral("Reasoning format"), m_cbReasoningFormat,
        tip("Controls whether thought tags stay inside the answer or are extracted into the separate reasoning_content "
            "field.",
            "Passed as --reasoning-format {none,deepseek,deepseek-legacy}. Auto omits the flag and uses llama-server's "
            "template-driven default."));
    m_spThinkBudget = spin(-1, 1048576, 256);
    m_spThinkBudget->setValue(-1);
    m_spThinkBudget->setGroupSeparatorShown(true);
    m_spThinkBudget->setSpecialValueText(QString::fromUtf8("\u221e (-1)"));
    add(QStringLiteral("Think budget"), slider(m_spThinkBudget, so(116, {0, 128, 256, 512, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288, 16384, 24576, 32768, 49152, 65536, 131072, 262144, 524288, 1048576}, -1.0, QString::fromUtf8("\u221e"), QStringLiteral("Unlimited thinking budget (-1, omits --reasoning-budget)"), 4096.0, true), ""),
        tip("Caps how many tokens a reasoning model may spend thinking before it must answer. -1 leaves it unlimited; 0 "
            "asks it to skip thinking.",
            "Positive values emit --reasoning-budget N on compatible llama.cpp builds. -1 emits no budget flag. This budget "
            "consumes context/output tokens and is separate from the qualitative reasoning-effort hint."));
    m_spThinkBudgetMin = spin(-1, 1048576, 128);
    m_spThinkBudgetMin->setObjectName(QStringLiteral("thinkBudgetMin"));
    m_spThinkBudgetMin->setValue(-1);
    m_spThinkBudgetMin->setSpecialValueText(QStringLiteral("Off (-1)"));
    m_spThinkBudgetMin->setGroupSeparatorShown(true);
    m_spThinkBudgetMin->setEnabled(false);
    add(QStringLiteral("Think budget (min)"), slider(m_spThinkBudgetMin, so(116, {0, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072}, -1.0, QStringLiteral("Off"), QStringLiteral("Disable minimum thinking floor (-1)"), 512.0), ""),
        tip("Sets a minimum thinking-token floor when supported by a fork binary. Disabled on mainline llama.cpp, which "
            "only enforces an upper cap.",
            "Passed as --reasoning-budget-min N only when the selected llama-server binary advertises "
            "--reasoning-budget-min in --help. Mainline llama.cpp b13044 does not implement a hard minimum floor; use "
            "Effort (high / xhigh / max) to encourage deeper thinking."));
    m_leThinkBudgetMsg = new QLineEdit;
    m_leThinkBudgetMsg->setPlaceholderText(
        QString::fromUtf8("Optional text injected before </think> when budget ends\u2026"));
    m_leThinkBudgetMsg->setObjectName(QStringLiteral("thinkBudgetMessage"));
    m_leThinkBudgetMsg->setClearButtonEnabled(true);
    add(QStringLiteral("Wrap-up message"), m_leThinkBudgetMsg,
        tip("Optional transition sentence inserted right before the closing thinking tag when the maximum thinking budget "
            "is reached.",
            "Passed as --reasoning-budget-message TEXT (llama.cpp mainline). Helps models conclude smoothly instead of "
            "being cut off mid-sentence when --reasoning-budget N triggers."));
    m_chkReasoningPreserve = new ToggleSwitch(QStringLiteral("Preserve reasoning history (--reasoning-preserve)"));
    add(QString(), m_chkReasoningPreserve,
        tip("Keeps earlier assistant thinking traces available in later turns when the model supports that behaviour.",
            "Passed as --reasoning-preserve. Compatible chat templates retain reasoning content in conversation history "
            "instead of stripping it. This can improve continuity but increases prompt/context usage and may expose prior "
            "reasoning to clients. Since llama.cpp b10786 the server enables preserved reasoning by default whenever the "
            "template supports it; unticked leaves that default alone. Add --no-reasoning-preserve to Extra CLI flags to "
            "force it off."));

    section(QStringLiteral("Extra CLI flags"));
    m_leExtra = new QLineEdit;
    m_leExtra->setPlaceholderText(QStringLiteral("e.g.  --chat-template-kwargs '{\"reasoning_effort\":\"high\"}'"));
    {
        // 5.7.2: active flags as clickable chips plus quick-toggle preset pills.
        auto *extraWrap = new QWidget;
        auto *extraCol = new QVBoxLayout(extraWrap);
        extraCol->setContentsMargins(0, 0, 0, 0);
        extraCol->setSpacing(5);
        auto *extraRow = new QHBoxLayout;
        extraRow->setContentsMargins(0, 0, 0, 0);
        extraRow->setSpacing(4);
        extraRow->addWidget(m_leExtra, 1);
        m_btnBrowseFlags = new QPushButton(QString::fromUtf8("Browse flags…"));
        m_btnBrowseFlags->setToolTip(
            tip("Opens a searchable multi-select picker of every CLI flag supported by the currently selected "
                "llama-server build with checkboxes, category pills, clickable value choices, and live flag chips.",
                "Reads live option definitions from the selected llama-server binary's --help output (grouped by common, "
                "sampling, speculative, and server options) and keeps Extra CLI flags in sync."));
        connect(m_btnBrowseFlags, &QPushButton::clicked, this, [this] { browseServerFlags(); });
        extraRow->addWidget(m_btnBrowseFlags);
        m_btnClearFlags = new QPushButton(QStringLiteral("Clear"));
        m_btnClearFlags->setToolTip(QStringLiteral("Remove all extra CLI flags"));
        m_btnClearFlags->setEnabled(false);
        connect(m_btnClearFlags, &QPushButton::clicked, m_leExtra, &QLineEdit::clear);
        extraRow->addWidget(m_btnClearFlags);
        extraCol->addLayout(extraRow);

        m_extraChipsEmpty = new QLabel(
            QString::fromUtf8("No extra flags active — click a quick pill below or open Browse flags…"));
        m_extraChipsEmpty->setProperty("themeRole", QStringLiteral("muted"));
        m_extraChipsEmpty->setStyleSheet(QStringLiteral("font-size: 11px;"));
        extraCol->addWidget(m_extraChipsEmpty);

        m_extraChipsWrap = new QWidget;
        m_extraChipsFlow = new FlowLayout(m_extraChipsWrap);
        m_extraChipsWrap->setVisible(false);
        extraCol->addWidget(m_extraChipsWrap);

        auto *presetsWrap = new QWidget;
        auto *presetsFlow = new FlowLayout(presetsWrap);
        auto *presetLbl = new QLabel(QStringLiteral("Quick toggles:"));
        presetLbl->setProperty("themeRole", QStringLiteral("muted"));
        presetLbl->setStyleSheet(QStringLiteral("font-size: 11px; padding-right: 2px;"));
        presetsFlow->addWidget(presetLbl);
        for (const auto &preset : extraFlagQuickPresets()) {
            auto *btn = new QPushButton(preset.label);
            btn->setObjectName(QStringLiteral("extraFlagPreset"));
            btn->setCheckable(true);
            btn->setStyleSheet(QString::fromLatin1(kPillButtonQss));
            btn->setToolTip(preset.tooltip);
            btn->setCursor(Qt::PointingHandCursor);
            const QStringList toks = preset.tokens;
            connect(btn, &QPushButton::clicked, this, [this, toks](bool on) { toggleExtraFlagPreset(toks, on); });
            presetsFlow->addWidget(btn);
            m_extraPresetButtons.append({toks, btn});
        }
        extraCol->addWidget(presetsWrap);

        const QString extraTip =
            tip("Adds advanced llama-server options that AutoTuner does not expose elsewhere. Click quick pills, remove "
                "active chips with ×, or open Browse flags… to select multiple options interactively.",
                "The text is parsed into arguments and appended to the generated command after modeled settings. "
                "Unsupported, duplicated, or unsafe flags can override assumptions or make startup fail; normal shell "
                "expansion is not used.");
        m_leExtra->setToolTip(extraTip);
        add(QStringLiteral("extras"), extraWrap, extraTip);
    }
    grid->setRowStretch(row, 1);

    const std::pair<QSpinBox *, const char *> noncascading[] = {
        {m_spThreads, "threads"}, {m_spBatchThreads, "batch_threads"}, {m_spBatch, "batch"}, {m_spUbatch, "ubatch"}};
    for (const auto &[sp, key] : noncascading)
        connect(sp, &QSpinBox::valueChanged, this, [this, key] {
            if (!m_populating)
                m_noncascadingEdits.insert(QLatin1String(key));
            keepMoeValue(QLatin1String(key));
        });
    connect(m_spNcpumoe, &QSpinBox::valueChanged, this, [this] { keepMoeValue(QStringLiteral("n_cpu_moe")); });
    connect(m_spMoeDeviceMib, &QSpinBox::valueChanged, this, [this] { keepMoeValue(QStringLiteral("moe_device_cache")); });
    connect(m_cbLoadMode, &QComboBox::currentIndexChanged, this, [this] {
        if (!m_populating)
            m_noncascadingEdits.insert(QStringLiteral("load_mode"));
        keepMoeValue(QStringLiteral("load_mode"));
    });
    for (QSpinBox *sp : {m_spCtx, m_spNgl, m_spNcpumoe, m_spThreads, m_spBatchThreads, m_spBatch, m_spUbatch, m_spTopK,
                         m_spThinkBudget, m_spParallel, m_spDraftNMax, m_spSleepIdle, m_spSpecDraftUbatch,
                         m_spExpertUsed, m_spIndexerTopK, m_spThinkBudgetMin})
        connect(sp, &QSpinBox::valueChanged, this, &ExpertPanel::scheduleSave);
    for (QDoubleSpinBox *sp : {m_spRopeFactor, m_spTemp, m_spTopP, m_spMinP, m_spRep, m_spPresence, m_spYarnAttn})
        connect(sp, &QDoubleSpinBox::valueChanged, this, &ExpertPanel::scheduleSave);
    connect(m_leThinkBudgetMsg, &QLineEdit::textChanged, this, &ExpertPanel::scheduleSave);
    updateOverrideWidgets();
    for (QComboBox *cb : {m_cbCacheK, m_cbCacheV, m_cbLoadMode, m_cbChatAgent, m_cbKvUnified, m_cbNuma,
                          m_cbSpecDraftSampling, m_cbReasoning, m_cbReasoningFormat})
        connect(cb, &QComboBox::currentTextChanged, this, &ExpertPanel::scheduleSave);
    connect(m_chkFa, &QCheckBox::toggled, this, [this] { onEdit(QStringLiteral("force_flash_attn")); });
    for (QCheckBox *chk : {m_chkFa, m_chkJinja, m_chkVerbose, m_chkMetrics, m_chkSlotsApi, m_chkBackendSampling,
                           m_chkSwaFull, m_chkNoWarmup, m_chkConnect, m_chkReasoningPreserve, m_chkRope, m_chkParallel})
        connect(chk, &QCheckBox::toggled, this, &ExpertPanel::scheduleSave);
    connect(m_leExtra, &QLineEdit::textChanged, this, &ExpertPanel::syncExtraFlagChips);
    connect(m_leExtra, &QLineEdit::textChanged, this, &ExpertPanel::scheduleSave);
    syncExtraFlagChips();
    connect(m_btnAuto, &QPushButton::clicked, this, &ExpertPanel::scheduleSave);
    connect(m_btnManual, &QPushButton::clicked, this, &ExpertPanel::scheduleSave);
}

void ExpertPanel::setMode(const QString &mode)
{
    if (mode != QLatin1String("auto") && mode != QLatin1String("manual"))
        return;
    m_mode = mode;
    m_btnAuto->setChecked(mode == QLatin1String("auto"));
    m_btnManual->setChecked(mode == QLatin1String("manual"));
    if (mode == QLatin1String("auto")) {
        m_userPins = Json::object();
        m_noncascadingEdits.clear();
        recompute(Json::object());
    }
    emit modeChanged(mode);
}

void ExpertPanel::configureForModel(const tuning::TunedConfig &cfg, const hardware::SystemInfo &system, long long nativeCtx,
                                    long long profileMax, RecomputeFn recomputeFn)
{
    m_system = system;
    m_nativeCtx = nativeCtx;
    m_profileMax = profileMax;
    m_recompute = std::move(recomputeFn);
    m_userPins = Json::object();
    m_keptValues = Json::object();
    m_noncascadingEdits.clear();
    m_moeFitBinaryNote.clear();
    populateFromCfg(cfg);
}

std::optional<tuning::TunedConfig> ExpertPanel::currentConfig()
{
    if (m_mode == QLatin1String("auto"))
        return m_lastCfg;
    return buildManualConfig();
}

void ExpertPanel::setCombo(QComboBox *combo, const QString &value)
{
    int idx = combo->findText(value);
    if (idx < 0) {
        combo->addItem(value);
        idx = combo->findText(value);
    }
    if (idx >= 0)
        combo->setCurrentIndex(idx);
}

void ExpertPanel::populateFromCfg(const tuning::TunedConfig &cfg)
{
    m_lastCfg = cfg;
    const bool wasPopulating = m_populating;
    m_populating = true;
    // 5.8.0: -c is the total pool, so split slots may need N x the per-model maximum.
    const long long effSlots = (cfg.nParallel > 1 && !cfg.kvUnifiedEffective) ? cfg.nParallel : 1;
    const long long baseMax = std::max(m_profileMax, m_nativeCtx);
    const long long ctxMax = std::max({std::min<long long>(4194304, baseMax * effSlots), cfg.ctx, 8192LL});
    const SliderSpinRow *ctxRow = m_dragRows.value(QStringLiteral("user_ctx"));
    if (!(ctxRow && ctxRow->isDragging()) || ctxMax > m_spCtx->maximum())
        m_spCtx->setMaximum(int(std::min<long long>(ctxMax, std::numeric_limits<int>::max())));
    m_spCtx->setValue(int(cfg.ctx));
    updateCtxStatusLabels(cfg);
    setCombo(m_cbCacheK, cfg.cacheK);
    setCombo(m_cbCacheV, cfg.cacheV);
    m_spNgl->setValue(int(std::min<long long>(999, cfg.ngl)));
    m_spNcpumoe->setValue(int(cfg.nCpuMoe.value_or(0)));
    {
        // Active experts, sparse-attention top-k and the YaRN attention factor.
        long long expMax = m_expertOvInfo ? m_expertOvInfo->max : 0;
        if (expMax <= 0)
            expMax = cfg.expertCount > 0 ? cfg.expertCount : 512;
        expMax = std::max<long long>(1, expMax);
        m_spExpertUsed->setRange(0, int(expMax));
        m_spExpertUsed->setValue(int(std::clamp<long long>(cfg.expertUsedCount.value_or(0), 0, expMax)));
        const long long idxVal = cfg.indexerTopK.value_or(0);
        const long long idxMax = std::min<long long>(
            std::max({m_indexerOvInfo ? m_indexerOvInfo->max : 0LL, ctxMax, idxVal, 2048LL}),
            std::numeric_limits<int>::max());
        m_spIndexerTopK->setMaximum(int(idxMax));
        m_spIndexerTopK->setValue(int(std::clamp<long long>(idxVal, 0, idxMax)));
        const double yarnAttn = tuning::normalizeYarnAttnFactor(cfg.yarnAttnFactor);
        m_spYarnAttn->setValue(yarnAttn > 0.0 ? yarnAttn : 0.0);
    }
    {
        const int idx = m_cbMoeCacheMode->findData(cfg.moeCacheMode);
        m_cbMoeCacheMode->setCurrentIndex(idx >= 0 ? idx : 0);
        auto clampMib = [](const std::optional<long long> &v) {
            return int(std::clamp<long long>(v.value_or(0), 0, 1 << 20));
        };
        m_spMoeDeviceMib->setValue(clampMib(cfg.requestedMoeDeviceCacheMib));
        m_spMoeHostMib->setValue(clampMib(cfg.requestedMoeHostCacheMib));
        for (auto it = m_moeKeep.cbegin(); it != m_moeKeep.cend(); ++it)
            it.value()->setChecked(cfg.moeFitOverrides.contains(it.key()));
        updateMoeCacheWidgets();
    }
    m_spThreads->setValue(int(cfg.threads));
    m_spBatchThreads->setValue(int(cfg.batchThreads));
    m_spBatch->setValue(int(cfg.batch));
    m_spUbatch->setValue(int(cfg.ubatch));
    const bool parallelOn = cfg.nParallelForced && !cfg.nParallelClamped;
    m_chkParallel->setChecked(parallelOn);
    m_chkParallel->setEnabled(!cfg.nParallelClamped);
    m_spParallel->setEnabled(parallelOn);
    m_spParallel->setValue(parallelOn ? int(cfg.nParallel) : suggestedParallelCount());
    m_chkFa->setChecked(cfg.flashAttn);
    const QString loadMode = tuning::effectiveLoadMode(cfg).value_or(QStringLiteral("auto"));
    const int lmIdx = m_cbLoadMode->findData(loadMode);
    if (lmIdx >= 0)
        m_cbLoadMode->setCurrentIndex(lmIdx);
    const QStringList extrasIn = cfg.extraCliFlags;
    m_chkJinja->setChecked(extrasIn.contains(QStringLiteral("--jinja")));
    m_chkVerbose->setChecked(extrasIn.contains(QStringLiteral("--verbose")) || extrasIn.contains(QStringLiteral("-v")));
    m_chkMetrics->setChecked(cfg.metricsEnabled || extrasIn.contains(QStringLiteral("--metrics")));
    m_chkSlotsApi->setChecked(cfg.slotsApiEnabled || extrasIn.contains(QStringLiteral("--slots")));
    m_chkReasoningPreserve->setChecked(extrasIn.contains(QStringLiteral("--reasoning-preserve")));
    {
        QString agent = QStringLiteral("off");
        if (extrasIn.contains(QStringLiteral("--agent")) || extrasIn.contains(QStringLiteral("-ag")))
            agent = QStringLiteral("agent");
        else if (extrasIn.contains(QStringLiteral("--ui-agent")))
            agent = QStringLiteral("ui-agent");
        setComboData(m_cbChatAgent, agent);
        // 5.8.0: the config carries the mode; legacy configs keep it in the extras.
        QString kvu = cfg.kvUnified.trimmed().toLower();
        if (kvu != QLatin1String("on") && kvu != QLatin1String("off")) {
            kvu = QStringLiteral("auto");
            if (extrasIn.contains(QStringLiteral("--kv-unified")) || extrasIn.contains(QStringLiteral("-kvu")))
                kvu = QStringLiteral("on");
            else if (extrasIn.contains(QStringLiteral("--no-kv-unified")) || extrasIn.contains(QStringLiteral("-no-kvu")))
                kvu = QStringLiteral("off");
        }
        setComboData(m_cbKvUnified, kvu);
        m_chkBackendSampling->setChecked(extrasIn.contains(QStringLiteral("--backend-sampling"))
                                         || extrasIn.contains(QStringLiteral("-bs")));
        m_chkSwaFull->setChecked(extrasIn.contains(QStringLiteral("--swa-full")));
        m_chkNoWarmup->setChecked(extrasIn.contains(QStringLiteral("--no-warmup")));
        m_chkConnect->setChecked(extrasIn.contains(QStringLiteral("--connect")));
    }
    setCombo(m_cbNuma, cfg.numa && !cfg.numa->isEmpty() ? *cfg.numa : QStringLiteral("off"));
    m_chkRope->setChecked(cfg.ropeScaling);
    m_spRopeFactor->setValue(cfg.ropeScaleFactor > 0 ? cfg.ropeScaleFactor : 1.0);
    const Json &s = cfg.sampling;
    m_spTemp->setValue(sampleOr(s, "temperature", 0.7));
    m_spTopK->setValue(int(sampleOr(s, "top_k", 40)));
    m_spTopP->setValue(sampleOr(s, "top_p", 0.9));
    m_spMinP->setValue(sampleOr(s, "min_p", 0.05));
    m_spRep->setValue(sampleOr(s, "repeat_penalty", 1.05));
    m_spPresence->setValue(sampleOr(s, "presence_penalty", 0.0));
    m_spDraftNMax->setValue(int(cfg.draftNMax));
    const ParsedReasoning parsed = parseReasoningFromExtras(extrasIn);
    const ParsedReasoningBudget budgetExtras = parseReasoningBudgetExtras(parsed.leftover);
    const ParsedModeledValues values = parseModeledValueExtras(budgetExtras.leftover);
    setCombo(m_cbReasoning, parsed.reasoning);
    m_spThinkBudget->setValue(parsed.budget);
    m_spThinkBudgetMin->setValue(budgetExtras.budgetMin);
    m_leThinkBudgetMsg->setText(budgetExtras.message);
    setComboData(m_cbReasoningFormat, values.reasoningFormat);
    m_spSleepIdle->setValue(values.sleepIdleSeconds);
    setComboData(m_cbSpecDraftSampling, values.specDraftSampling);
    m_spSpecDraftUbatch->setValue(values.specDraftNUbatch);
    static const QSet<QString> modeled{
        QStringLiteral("--jinja"),        QStringLiteral("--verbose"),       QStringLiteral("-v"),
        QStringLiteral("--metrics"),      QStringLiteral("--slots"),         QStringLiteral("--reasoning-preserve"),
        QStringLiteral("--ui-agent"),     QStringLiteral("--agent"),         QStringLiteral("-ag"),
        QStringLiteral("--kv-unified"),   QStringLiteral("-kvu"),            QStringLiteral("--no-kv-unified"),
        QStringLiteral("-no-kvu"),        QStringLiteral("--backend-sampling"), QStringLiteral("-bs"),
        QStringLiteral("--swa-full"),     QStringLiteral("--no-warmup"),     QStringLiteral("--connect")};
    QStringList freeFlags;
    for (const QString &f : values.leftover)
        if (!modeled.contains(f))
            freeFlags << f;
    m_leExtra->setText(tuning::formatExtraCliFlags(freeFlags));
    m_populating = wasPopulating;
    updateOverrideWidgets();
    refreshSliders();
}

void ExpertPanel::onKvQuantChanged(const QString &kind, const QString &value)
{
    if (!m_populating && !m_turboWarningShown && tuning::isTurboKvType(value))
        m_turboWarningShown = showTurboKvForkWarning(this);
    onEdit(kind);
}

void ExpertPanel::refreshSliders()
{
    for (SliderSpinRow *sliderRow : std::as_const(m_sliderRows)) {
        sliderRow->refreshRange();
        sliderRow->syncFromSpin();
    }
}

void ExpertPanel::onSliderReleased(const QString &kind)
{
    if (m_populating || m_mode != QLatin1String("auto"))
        return;
    m_dragTimer->stop();
    m_pendingDragKind.clear();
    onEdit(kind, true);
}

void ExpertPanel::flushDragRecompute()
{
    const QString kind = m_pendingDragKind;
    m_pendingDragKind.clear();
    if (!kind.isEmpty() && !m_populating && m_mode == QLatin1String("auto"))
        onEdit(kind, true);
}

void ExpertPanel::onEdit(const QString &kind, bool forceImmediate)
{
    if (m_populating || m_mode != QLatin1String("auto"))
        return;
    if (!forceImmediate) {
        // A slider drag is recomputed at most every 120 ms so the memory plan follows smoothly.
        const SliderSpinRow *sliderRow = m_dragRows.value(kind);
        if (sliderRow && sliderRow->isDragging()) {
            m_pendingDragKind = kind;
            if (!m_dragTimer->isActive())
                m_dragTimer->start();
            return;
        }
    }
    const std::string k = kind.toStdString();
    if (kind == QLatin1String("user_ctx"))
        m_userPins[k] = m_spCtx->value();
    else if (kind == QLatin1String("force_cache_k"))
        m_userPins[k] = m_cbCacheK->currentText().toStdString();
    else if (kind == QLatin1String("force_cache_v"))
        m_userPins[k] = m_cbCacheV->currentText().toStdString();
    else if (kind == QLatin1String("force_ngl"))
        m_userPins[k] = m_spNgl->value();
    else if (kind == QLatin1String("force_n_cpu_moe"))
        m_userPins[k] = m_spNcpumoe->value() > 0 ? Json(m_spNcpumoe->value()) : Json(nullptr);
    else if (kind == QLatin1String("force_expert_used_count"))
        m_userPins[k] = m_spExpertUsed->value() > 0 ? Json(m_spExpertUsed->value()) : Json(nullptr);
    else if (kind == QLatin1String("force_indexer_top_k"))
        m_userPins[k] = m_spIndexerTopK->value() > 0 ? Json(m_spIndexerTopK->value()) : Json(nullptr);
    else if (kind == QLatin1String("force_yarn_attn_factor")) {
        const double fv = tuning::normalizeYarnAttnFactor(m_spYarnAttn->value());
        m_userPins[k] = fv > 0.0 ? Json(fv) : Json(nullptr);
    } else if (kind == QLatin1String("force_draft_n_max"))
        m_userPins[k] = m_spDraftNMax->value() > 0 ? Json(m_spDraftNMax->value()) : Json(nullptr);
    else if (kind == QLatin1String("force_n_parallel"))
        m_userPins[k] = m_chkParallel->isChecked() ? Json(std::max(1, m_spParallel->value())) : Json(nullptr);
    else if (kind == QLatin1String("force_rope_scale"))
        m_userPins[k] = m_chkRope->isChecked();
    else if (kind == QLatin1String("kv_unified"))
        m_userPins[k] = m_cbKvUnified->currentData().toString().toStdString();
    else if (kind == QLatin1String("moe_cache")) {
        const QString mode = m_cbMoeCacheMode->currentData().toString();
        m_userPins["moe_cache_mode"] = mode == QLatin1String("auto") ? Json(nullptr) : Json(mode.toStdString());
    }
    else if (kind == QLatin1String("force_flash_attn"))
        m_userPins[k] = m_chkFa->isChecked();
    recompute(m_userPins);
}

void ExpertPanel::recompute(const Json &forceOverrides, bool overlayWidgets)
{
    if (!m_recompute)
        return;
    std::optional<tuning::TunedConfig> cfg = m_recompute(forceOverrides);
    if (!cfg)
        return;
    if (overlayWidgets) {
        try {
            // 5.8.0: only the non-cascading values the user edited overlay the new plan.
            tuning::applyExpertValues(*cfg, widgetsToValues(), &m_noncascadingEdits);
        } catch (const std::exception &) {
            // apply_expert_values keeps partially applied values (Python parity)
        }
    } else {
        m_noncascadingEdits.clear();
    }
    populateFromCfg(*cfg);
    emit configChanged(*cfg);
}

std::optional<tuning::TunedConfig> ExpertPanel::buildManualConfig() const
{
    if (!m_lastCfg)
        return std::nullopt;
    return tuning::expertCfgFromValues(*m_lastCfg, widgetsToValues());
}

int ExpertPanel::suggestedParallelCount() const
{
    if (m_system && !m_system->gpus.isEmpty()) {
        double biggest = 0.0;
        for (const auto &g : m_system->gpus)
            biggest = std::max(biggest, g.freeVramGb());
        return biggest >= 24.0 ? 3 : 2;
    }
    return 2;
}

Json ExpertPanel::widgetsToValues() const
{
    Json v = Json::object();
    v["ctx"] = m_spCtx->value();
    v["cache_k"] = m_cbCacheK->currentText().toStdString();
    v["cache_v"] = m_cbCacheV->currentText().toStdString();
    v["ngl"] = m_spNgl->value();
    v["n_cpu_moe"] = m_spNcpumoe->value();
    v["expert_used_count"] = m_spExpertUsed->value();
    v["indexer_top_k"] = m_spIndexerTopK->value();
    v["yarn_attn_factor"] = m_spYarnAttn->value() > 0.0 ? tuning::pyRound(m_spYarnAttn->value(), 2) : -1.0;
    v["moe_cache_mode"] = m_cbMoeCacheMode->currentData().toString().toStdString();
    v["moe_device_cache_mib"] = m_spMoeDeviceMib->value();
    v["moe_host_cache_mib"] = m_spMoeHostMib->value();
    if (const QStringList keep = moeFitOverrides();
        !keep.isEmpty() || tuning::isNativeMoeMode(m_cbMoeCacheMode->currentData().toString())) {
        Json keys = Json::array();
        for (const QString &k : keep)
            keys.push_back(k.toStdString());
        v["moe_fit_overrides"] = keys;
    }
    v["threads"] = m_spThreads->value();
    v["batch_threads"] = m_spBatchThreads->value();
    v["batch"] = m_spBatch->value();
    v["ubatch"] = m_spUbatch->value();
    v["flash_attn"] = m_chkFa->isChecked();
    const QString lm = m_cbLoadMode->currentData().toString();
    v["load_mode"] = (lm.isEmpty() ? QStringLiteral("auto") : lm).toStdString();
    v["jinja"] = m_chkJinja->isChecked();
    v["verbose"] = m_chkVerbose->isChecked();
    v["metrics_enabled"] = m_chkMetrics->isChecked();
    v["slots_api_enabled"] = m_chkSlotsApi->isChecked();
    v["chat_agent"] = m_cbChatAgent->currentData().toString().toStdString();
    v["kv_unified"] = m_cbKvUnified->currentData().toString().toStdString();
    v["backend_sampling"] = m_chkBackendSampling->isChecked();
    v["swa_full"] = m_chkSwaFull->isChecked();
    v["no_warmup"] = m_chkNoWarmup->isChecked();
    v["connect"] = m_chkConnect->isChecked();
    v["sleep_idle_seconds"] = m_spSleepIdle->value();
    v["numa"] = m_cbNuma->currentText().toStdString();
    v["rope_scaling"] = m_chkRope->isChecked();
    v["rope_factor"] = m_spRopeFactor->value();
    v["temperature"] = m_spTemp->value();
    v["top_k"] = m_spTopK->value();
    v["top_p"] = m_spTopP->value();
    v["min_p"] = m_spMinP->value();
    v["repeat_penalty"] = m_spRep->value();
    v["presence_penalty"] = m_spPresence->value();
    v["reasoning"] = m_cbReasoning->currentText().toStdString();
    v["reasoning_format"] = m_cbReasoningFormat->currentData().toString().toStdString();
    v["think_budget"] = m_spThinkBudget->value();
    v["think_budget_min"] = m_spThinkBudgetMin->value();
    v["think_budget_min_supported"] = m_overrideCaps.known && m_overrideCaps.reasoningBudgetMin;
    v["think_budget_message"] = m_leThinkBudgetMsg->text().trimmed().toStdString();
    v["reasoning_preserve"] = m_chkReasoningPreserve->isChecked();
    v["parallel_enabled"] = m_chkParallel->isChecked();
    v["parallel_count"] = m_spParallel->value();
    v["draft_n_max"] = m_spDraftNMax->value();
    v["spec_draft_sampling"] = m_cbSpecDraftSampling->currentData().toString().toStdString();
    v["spec_draft_n_ubatch"] = m_spSpecDraftUbatch->value();
    v["extras"] = m_leExtra->text().trimmed().toStdString();
    // Values without a control here stay in the profile. A changed draft depth
    // is a wish for speculation.
    for (auto it = m_keptValues.begin(); it != m_keptValues.end(); ++it)
        if (it.key() != "speculation_disabled" || m_spDraftNMax->value() == m_keptDraftNMax)
            v[it.key()] = it.value();
    return v;
}

Json ExpertPanel::makeSnapshot() const
{
    Json snap = Json::object();
    snap["mode"] = m_mode.toStdString();
    snap["pins"] = m_userPins;
    snap["values"] = widgetsToValues();
    Json edits = Json::array();
    QStringList sortedEdits(m_noncascadingEdits.begin(), m_noncascadingEdits.end());
    sortedEdits.sort();
    for (const QString &e : sortedEdits)
        edits.push_back(e.toStdString());
    snap["noncascading_edits"] = edits;
    // 5.8.8: what llama.cpp picks in native mode depends on the build.
    if (tuning::isNativeMoeMode(m_cbMoeCacheMode->currentData().toString()))
        if (Json id = tuning::moeFitBinaryIdentity(m_serverBinary, m_serverBuild); !id.empty())
            snap["moe_fit_binary"] = std::move(id);
    snap["saved_at"] = QDateTime::currentDateTime().toString(Qt::ISODate).toStdString();
    return snap;
}

void ExpertPanel::scheduleSave()
{
    if (m_populating)
        return;
    m_saveTimer->start();
}

void ExpertPanel::emitStateChanged()
{
    if (m_populating)
        return;
    emit stateChanged(QString::fromStdString(makeSnapshot().dump()));
    m_savedLbl->setVisible(true);
    m_hideSavedTimer->start();
}

void ExpertPanel::flushPendingSave()
{
    if (m_saveTimer->isActive()) {
        m_saveTimer->stop();
        emitStateChanged();
    }
}

void ExpertPanel::stopPendingSave()
{
    m_saveTimer->stop();
}

void ExpertPanel::restoreFromSnapshot(const Json &snap)
{
    if (!snap.is_object() || !snap.contains("values"))
        return;
    const Json vals = py::truthy(snap["values"]) ? snap["values"] : Json::object();
    QString mode = snap.contains("mode") ? QString::fromStdString(py::strOrEmpty(snap["mode"])) : QStringLiteral("auto");
    if (mode != QLatin1String("auto") && mode != QLatin1String("manual"))
        mode = QStringLiteral("auto");
    const std::optional<tuning::TunedConfig> base = m_lastCfg;
    m_populating = true;
    try {
        m_userPins = tuning::expertCascadingPins(snap);
        m_noncascadingEdits.clear();
        if (snap.contains("noncascading_edits") && snap["noncascading_edits"].is_array())
            for (const auto &e : snap["noncascading_edits"])
                if (e.is_string())
                    m_noncascadingEdits.insert(QString::fromStdString(e.get<std::string>()));
        m_mode = mode;
        m_btnAuto->setChecked(mode == QLatin1String("auto"));
        m_btnManual->setChecked(mode == QLatin1String("manual"));
        if (py::truthy(vals) && base)
            populateFromCfg(tuning::expertCfgFromValues(*base, vals));
        m_keptValues = Json::object();
        for (const char *key : {"draft_p_min", "speculation_disabled", "process_priority"})
            if (vals.contains(key))
                m_keptValues[key] = vals[key];
        m_keptDraftNMax = m_spDraftNMax->value();
        m_moeFitBinaryNote.clear();
        if (const Json *saved = py::get(snap, "moe_fit_binary");
            saved != nullptr && tuning::isNativeMoeMode(m_cbMoeCacheMode->currentData().toString())) {
            const Json current = tuning::moeFitBinaryIdentity(m_serverBinary, m_serverBuild);
            m_moeFitBinaryNote = tuning::moeFitBinaryChange(*saved, current);
            const Json *oldBuild = py::get(*saved, "build");
            if (!m_moeFitBinaryNote.isEmpty() && oldBuild != nullptr && oldBuild->is_number_integer() && m_serverBuild
                && oldBuild->get<long long>() != *m_serverBuild)
                m_moeFitBinaryNote = gui::tr(m_moeFitBinaryNote)
                                     + QStringLiteral(" (b%1 \u2192 b%2)").arg(oldBuild->get<long long>()).arg(*m_serverBuild);
            else if (!m_moeFitBinaryNote.isEmpty())
                m_moeFitBinaryNote = gui::tr(m_moeFitBinaryNote);
            updateMoeCacheWidgets();
        }
    } catch (...) {
        m_populating = false;
        throw;
    }
    m_populating = false;
    if (mode == QLatin1String("auto"))
        recompute(m_userPins);
    else
        m_lastCfg = buildManualConfig();
    if (m_lastCfg) {
        emit configChanged(*m_lastCfg);
        if (!m_turboWarningShown && (tuning::isTurboKvType(m_lastCfg->cacheK) || tuning::isTurboKvType(m_lastCfg->cacheV)))
            m_turboWarningShown = showTurboKvForkWarning(this);
    }
}

void ExpertPanel::updateCtxStatusLabels(const tuning::TunedConfig &cfg)
{
    if (m_lblCtxParallelInfo) {
        QString text;
        if (cfg.nParallelClamped)
            text = gui::tr(QStringLiteral("Architecture requires --parallel 1 (clamped)"));
        else if (cfg.nParallel > 1 && cfg.kvUnifiedEffective)
            text = gui::tr(QStringLiteral("Unified pool: {total:,} shared across {n} slots"))
                       .replace(QStringLiteral("{total:,}"), QLocale(QLocale::English).toString(cfg.ctx))
                       .replace(QStringLiteral("{n}"), QString::number(cfg.nParallel));
        else if (cfg.nParallel > 1)
            text = gui::tr(QString::fromUtf8("Split pool: {per_slot:,} / slot \u00d7 {n} = {total:,} total"))
                       .replace(QStringLiteral("{per_slot:,}"),
                                QLocale(QLocale::English).toString(tuning::effectiveCtxPerSlot(cfg)))
                       .replace(QStringLiteral("{n}"), QString::number(cfg.nParallel))
                       .replace(QStringLiteral("{total:,}"), QLocale(QLocale::English).toString(cfg.ctx));
        m_lblCtxParallelInfo->setText(text);
        m_lblCtxParallelInfo->setVisible(!text.isEmpty());
    }
    if (m_lblPleModeStatus) {
        QString text;
        if (cfg.pleResidentInRam)
            text = gui::tr(QStringLiteral("PLE / n-gram table: Resident in RAM (--lazy-mode off)"));
        else if (cfg.pleAutoLazyForCtx)
            text = gui::tr(QString::fromUtf8("PLE / n-gram table: Auto Lazy-Load (--lazy-mode on \u2014 switched for high "
                                             "context / tight RAM/VRAM)"));
        else if (cfg.mappedModelRamGb > 0.05)
            text = gui::tr(QStringLiteral("PLE / n-gram table: Lazy-Load (--lazy-mode on)"));
        m_lblPleModeStatus->setText(text);
        m_lblPleModeStatus->setVisible(!text.isEmpty());
    }
}

void ExpertPanel::setComboItems(QComboBox *combo, const QStringList &items)
{
    const QString current = combo->currentText();
    QStringList wanted = items;
    if (!current.isEmpty() && !wanted.contains(current))
        wanted << current; // a saved type stays visible; the launch revalidates it
    QStringList have;
    for (int i = 0; i < combo->count(); ++i)
        have << combo->itemText(i);
    if (have == wanted)
        return;
    const QSignalBlocker block(combo);
    combo->clear();
    combo->addItems(wanted);
    combo->setCurrentIndex(std::max(0, int(combo->findText(current))));
}

void ExpertPanel::setRuntimeCapabilities(bool known, const llama::MoeCacheCapabilities &moe,
                                         const llama::KvCacheCapabilities &kv, const QStringList &runtimeBackends)
{
    m_capsKnown = known;
    m_moeCaps = moe;
    const bool wasPopulating = m_populating;
    m_populating = true;
    setComboItems(m_cbCacheK, tuning::availableKvTypes(kKvQuantOptions, kv, runtimeBackends, true));
    setComboItems(m_cbCacheV, tuning::availableKvTypes(kKvQuantOptions, kv, runtimeBackends, false));
    m_populating = wasPopulating;
    updateMoeCacheWidgets();
}

void ExpertPanel::updateMoeCacheWidgets()
{
    if (!m_cbMoeCacheMode || !m_lblMoeStatus)
        return;
    const QString mode = m_cbMoeCacheMode->currentData().toString();
    const bool manual = mode == QLatin1String("manual");
    const bool native = tuning::isNativeMoeMode(mode);
    const bool dense = m_lastCfg && !m_lastCfg->isMoe;
    // Not offered by this build: the entry stays visible and says so. A saved
    // choice is kept; the start then refuses instead of using another mode.
    const bool fitMissing = m_capsKnown && !m_moeCaps.cacheFit;
    if (auto *items = qobject_cast<QStandardItemModel *>(m_cbMoeCacheMode->model()))
        if (QStandardItem *item = items->item(m_cbMoeCacheMode->findData(QString::fromLatin1(tuning::kMoeModeNative)))) {
            item->setEnabled(!fitMissing);
            item->setToolTip(fitMissing ? gui::tr(QStringLiteral("The selected llama.cpp build does not offer --moe-cache-fit "
                                                                 "(added in b13435)."))
                                        : QString());
        }
    m_moeKeepBox->setEnabled(native && !dense);
    if (m_btnMoeTarget)
        m_btnMoeTarget->setEnabled(!dense);
    const bool keepDevice = native && m_moeKeep.value(QStringLiteral("moe_device_cache"))->isChecked();
    const bool deviceOk = !m_capsKnown || m_moeCaps.deviceCache;
    const bool hostOk = !m_capsKnown || m_moeCaps.hostCache;
    m_spMoeDeviceMib->setEnabled((manual || keepDevice) && deviceOk);
    m_spMoeHostMib->setEnabled(manual && deviceOk && hostOk);
    QString status;
    if (m_lastCfg && !m_lastCfg->isMoe)
        status = QStringLiteral("Dense model: no MoE cache");
    else if (mode == QLatin1String("off"))
        status = QStringLiteral("Off: no MoE cache flags are generated");
    else if (native && fitMissing)
        status = QStringLiteral("The selected llama.cpp build does not offer --moe-cache-fit (added in b13435). Select a newer "
                                "build or another mode; the server will not be started like this.");
    else if (native && !m_capsKnown)
        status = QStringLiteral("llama.cpp support is checked at launch");
    else if (native)
        status = m_moeFitSummary.isEmpty() ? QStringLiteral("llama.cpp chooses every value that is not kept, at each start")
                                           : gui::tr(QStringLiteral("Last start")) + QStringLiteral(": ") + m_moeFitSummary;
    else if (!m_capsKnown)
        status = QStringLiteral("Sizes and llama.cpp support are checked at launch");
    else if (!m_moeCaps.deviceCache)
        status = QStringLiteral("Unsupported by selected llama.cpp build");
    else if (!m_moeCaps.hostCache)
        status = QStringLiteral("Device cache: available. Host cache: unsupported by selected llama.cpp build");
    else
        status = QStringLiteral("Device + disk-backed host cache available; sizes are planned at launch");
    if (native && !dense && !m_moeFitBinaryNote.isEmpty())
        status = gui::tr(status) + QStringLiteral("\n")
                 + gui::tr(QStringLiteral("Saved setup: %1. llama.cpp chooses the MoE values anew at the next start."))
                       .arg(m_moeFitBinaryNote);
    m_lblMoeStatus->setText(status);
}

QStringList ExpertPanel::moeFitOverrides() const
{
    QStringList keys;
    for (auto it = m_moeKeep.cbegin(); it != m_moeKeep.cend(); ++it)
        if (it.value()->isChecked())
            keys << it.key();
    return tuning::normalizeMoeFitOverrides(keys);
}

void ExpertPanel::keepMoeValue(const QString &key)
{
    if (m_populating || !tuning::isNativeMoeMode(m_cbMoeCacheMode->currentData().toString()))
        return;
    if (QCheckBox *box = m_moeKeep.value(key); box && !box->isChecked()) {
        const QSignalBlocker block(box); // the edit itself is saved by its own handler
        box->setChecked(true);
        updateMoeCacheWidgets();
    }
}

void ExpertPanel::setMoeFitSummary(const QString &summary)
{
    m_moeFitSummary = summary;
    updateMoeCacheWidgets();
}

void ExpertPanel::setModelOverrideInfo(const tuning::ExpertOverrideInfo &expert, const tuning::IndexerTopKInfo &indexer)
{
    m_expertOvInfo = expert;
    m_indexerOvInfo = indexer;
    updateOverrideWidgets();
}

void ExpertPanel::setOverrideCapabilities(const llama::OverrideCapabilities &caps)
{
    m_overrideCaps = caps;
    updateOverrideWidgets();
}

// The 5.7.3 part of ExpertPanel.set_runtime_capabilities: gate the override
// controls by the model's GGUF and by what the probed binary advertises. An
// unprobed binary keeps them editable; the launch filters unsupported flags.
void ExpertPanel::updateOverrideWidgets()
{
    if (!m_spExpertUsed || !m_spThinkBudgetMin)
        return;
    const bool wasPopulating = m_populating;
    m_populating = true; // range / text changes below are not user edits
    const bool probed = m_overrideCaps.known;
    const bool supOv = !probed || m_overrideCaps.overrideKv;
    const bool isMoe = m_lastCfg && m_lastCfg->isMoe;
    const QLocale en(QLocale::English);

    if (m_expertOvInfo) {
        const auto &info = *m_expertOvInfo;
        m_spExpertUsed->setEnabled(info.overridable && supOv);
        if (info.overridable) {
            m_spExpertUsed->setRange(0, int(std::max<long long>(1, info.max)));
            m_spExpertUsed->setSpecialValueText(QStringLiteral("Default (%1)").arg(info.defaultUsed));
            m_spExpertUsed->setSuffix(QStringLiteral("  / %1").arg(info.max));
            m_lblExpertUsedStatus->setVisible(false);
        } else {
            m_spExpertUsed->setSuffix(QString());
            m_lblExpertUsedStatus->setText(info.reason);
            m_lblExpertUsedStatus->setVisible(info.isArray);
        }
    } else {
        m_spExpertUsed->setEnabled(isMoe && supOv);
        m_lblExpertUsedStatus->setVisible(false);
    }

    const QString noIndexer = QString::fromUtf8("Not applicable \u2014 this model has no sparse-attention indexer.");
    if (m_indexerOvInfo) {
        const auto &info = *m_indexerOvInfo;
        m_spIndexerTopK->setEnabled(info.supported && supOv);
        if (info.supported) {
            const long long idef = info.defaultTopK > 0 ? info.defaultTopK : 2048;
            const long long kpool = std::max<long long>(1, info.kpool);
            const long long imax = std::min<long long>(
                std::max({idef * 16, info.max, m_lastCfg ? m_lastCfg->ctx : 0LL, (long long)m_spIndexerTopK->value()}),
                std::numeric_limits<int>::max());
            m_spIndexerTopK->setRange(0, int(imax));
            m_spIndexerTopK->setSingleStep(int(kpool));
            m_spIndexerTopK->setSpecialValueText(QStringLiteral("Default (%1)").arg(en.toString(qlonglong(idef))));
            QString hint = QStringLiteral("Model default: %1 %2")
                               .arg(en.toString(qlonglong(idef)),
                                    info.isBlockCount ? QStringLiteral("blocks") : QStringLiteral("tok"));
            if (kpool > 1)
                hint += QString::fromUtf8(" \u00b7 multiples of %1").arg(kpool);
            m_lblIndexerStatus->setText(hint);
            m_lblIndexerStatus->setVisible(true);
        } else {
            m_lblIndexerStatus->setText(noIndexer);
            m_lblIndexerStatus->setVisible(true);
        }
    } else {
        const bool hasIdx = m_lastCfg && m_lastCfg->indexerTopKDefault > 0;
        m_spIndexerTopK->setEnabled(hasIdx && supOv);
        m_lblIndexerStatus->setText(noIndexer);
        m_lblIndexerStatus->setVisible(!hasIdx);
    }

    m_spYarnAttn->setEnabled(!probed || m_overrideCaps.yarnAttnFactor);
    const bool supMin = probed && m_overrideCaps.reasoningBudgetMin;
    m_spThinkBudgetMin->setEnabled(supMin);
    m_lblReasoningStatus->setText(
        supMin ? QString::fromUtf8("Upper cap (--reasoning-budget, \u221e = unlimited), minimum floor "
                                   "(--reasoning-budget-min), and wrap-up message supported by this binary.")
               : QString::fromUtf8("Effort steers depth down/up (off / low / high / xhigh). Think budget caps maximum "
                                   "tokens (0 = off, \u221e = unlimited); mainline llama.cpp has no hard minimum floor "
                                   "flag."));
    refreshSliders();
    m_populating = wasPopulating;
}

// ExpertPanel._on_indexer_top_k_changed: snap to the kpool block size first.
void ExpertPanel::onIndexerTopKChanged(int value)
{
    if (m_populating)
        return;
    long long kpool = m_indexerOvInfo ? m_indexerOvInfo->kpool : 0;
    if (kpool <= 0)
        kpool = m_lastCfg ? m_lastCfg->indexerKpool : 1;
    kpool = std::max<long long>(1, kpool);
    const long long minV = std::max(kpool, m_indexerOvInfo && m_indexerOvInfo->min > 0 ? m_indexerOvInfo->min : kpool);
    if (value > 0 && kpool > 1 && (value % kpool != 0 || value < minV)) {
        const long long aligned = tuning::alignIndexerTopK(value, kpool, minV);
        if (aligned != value) {
            m_populating = true;
            m_spIndexerTopK->setValue(int(aligned));
            m_populating = false;
        }
    }
    onEdit(QStringLiteral("force_indexer_top_k"));
}

void ExpertPanel::setServerBinary(const QString &binary, std::optional<int> buildNumber)
{
    m_serverBinary = binary;
    m_serverBuild = buildNumber;
}

void ExpertPanel::syncExtraFlagChips()
{
    if (m_syncingExtraChips || m_extraChipsFlow == nullptr)
        return;
    m_syncingExtraChips = true;
    const auto entries = groupExtraCliFlagEntries(tuning::splitExtraCliFlags(m_leExtra->text()));
    m_extraChipsFlow->clearWidgets();
    for (int i = 0; i < entries.size(); ++i) {
        const auto &[flag, vals] = entries[i];
        QString text = (!flag.isEmpty() && !vals.isEmpty()) ? QStringLiteral("%1 = %2").arg(flag, vals.join(QLatin1Char(' ')))
                                                            : (!flag.isEmpty() ? flag : vals.join(QLatin1Char(' ')));
        if (text.size() > 54)
            text = text.left(51) + QString::fromUtf8("…");
        QString tooltip = (flag + QLatin1Char(' ') + vals.join(QLatin1Char(' '))).trimmed();
        if (!flag.isEmpty())
            tooltip += QLatin1Char('\n') + gui::tr(QStringLiteral("Click to edit in flag browser"));
        std::function<void()> onClick;
        if (!flag.isEmpty())
            onClick = [this, flag] { browseServerFlags(flag); };
        m_extraChipsFlow->addWidget(makeFlagChip(text, [this, i] { removeExtraFlagEntry(i); }, onClick, tooltip));
    }
    const int count = int(entries.size());
    m_extraChipsWrap->setVisible(count > 0);
    m_extraChipsEmpty->setVisible(count == 0);
    m_btnClearFlags->setEnabled(count > 0);
    const QString base = gui::tr(QString::fromUtf8("Browse flags…"));
    m_btnBrowseFlags->setText(count > 0 ? QStringLiteral("%1 (%2)").arg(base).arg(count) : base);
    for (const auto &[tokens, btn] : m_extraPresetButtons) {
        const QString pFlag = tokens.first();
        const QStringList pVals = tokens.mid(1);
        bool matched = false;
        for (const auto &[f, v] : entries)
            if (f == pFlag && v == pVals)
                matched = true;
        const QSignalBlocker b(btn);
        btn->setChecked(matched);
    }
    m_syncingExtraChips = false;
}

void ExpertPanel::removeExtraFlagEntry(int entryIndex)
{
    auto entries = groupExtraCliFlagEntries(tuning::splitExtraCliFlags(m_leExtra->text()));
    if (entryIndex >= 0 && entryIndex < entries.size()) {
        entries.removeAt(entryIndex);
        m_leExtra->setText(tuning::formatExtraCliFlags(flattenExtraCliFlagEntries(entries)));
    }
}

void ExpertPanel::toggleExtraFlagPreset(const QStringList &presetTokens, bool checked)
{
    auto entries = groupExtraCliFlagEntries(tuning::splitExtraCliFlags(m_leExtra->text()));
    const QString pFlag = presetTokens.first();
    entries.removeIf([&](const FlagEntry &e) { return e.first == pFlag; });
    if (checked)
        entries.append({pFlag, presetTokens.mid(1)});
    m_leExtra->setText(tuning::formatExtraCliFlags(flattenExtraCliFlagEntries(entries)));
}

void ExpertPanel::browseServerFlags(const QString &focusFlag)
{
    const QList<tuning::ServerHelpOption> options =
        m_serverBinary.isEmpty() ? QList<tuning::ServerHelpOption>{} : tuning::probeServerHelpOptions(m_serverBinary);
    if (options.isEmpty()) {
        QMessageBox::information(this, QStringLiteral("Browse llama-server flags"),
                                 QStringLiteral("Select a working llama-server binary first so AutoTuner can read its "
                                                "supported CLI flags from --help."));
        return;
    }
    const QString buildTag = m_serverBuild && *m_serverBuild ? QStringLiteral(" (b%1)").arg(*m_serverBuild) : QString();
    const QString label = QString::fromUtf8("%1%2 — %3 option groups")
                              .arg(QFileInfo(m_serverBinary).fileName(), buildTag)
                              .arg(options.size());
    // 5.7.2: multi-select picker seeded with the current Extra CLI flags; the
    // result replaces them (chips and the text field stay in sync).
    FlagsBrowserDialog dlg(options, label, this, tuning::splitExtraCliFlags(m_leExtra->text()), focusFlag);
    if (dlg.exec() != QDialog::Accepted)
        return;
    m_leExtra->setText(tuning::formatExtraCliFlags(dlg.selectedTokens()));
}

void ExpertPanel::resetToAuto()
{
    m_populating = true;
    m_userPins = Json::object();
    m_mode = QStringLiteral("auto");
    m_btnAuto->setChecked(true);
    m_btnManual->setChecked(false);
    m_populating = false;
    recompute(Json::object(), false);
}

} // namespace autotuner::gui
