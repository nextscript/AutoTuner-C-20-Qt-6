#include "gui/LoraDialogs.h"

#include "gguf/EngramScanner.h"
#include "gguf/LoraAdapters.h"
#include "gguf/MetadataCache.h"
#include "gguf/ModelScanner.h"
#include "gui/GuiCommon.h"
#include "gui/Widgets.h"

#include <QDialogButtonBox>
#include <QDir>
#include <QDoubleSpinBox>
#include <QElapsedTimer>
#include <QFileDialog>
#include <QFileInfo>
#include <QFrame>
#include <QHBoxLayout>
#include <QLabel>
#include <QNetworkAccessManager>
#include <QNetworkReply>
#include <QNetworkRequest>
#include <QPointer>
#include <QPushButton>
#include <QScrollArea>
#include <QSignalBlocker>
#include <QSlider>
#include <QUrl>
#include <QVBoxLayout>

#include <algorithm>
#include <cmath>

namespace autotuner::gui {

namespace {

// The settings and the control API accept -10..10; the slider covers 0..2.
constexpr double kMaxScale = 10.0;

QDoubleSpinBox *scaleBox(double value)
{
    auto *box = new QDoubleSpinBox;
    box->setRange(-kMaxScale, kMaxScale);
    box->setSingleStep(0.05);
    box->setDecimals(2);
    box->setValue(value);
    box->setFixedWidth(108);
    return box;
}

QFrame *cardFrame(QHBoxLayout **layout)
{
    auto *frame = new QFrame;
    frame->setFrameShape(QFrame::StyledPanel);
    frame->setProperty("themeRole", QStringLiteral("card"));
    *layout = new QHBoxLayout(frame);
    (*layout)->setContentsMargins(8, 6, 8, 6);
    (*layout)->setSpacing(8);
    return frame;
}

QVBoxLayout *scrollList(QVBoxLayout *root)
{
    auto *scroll = new QScrollArea;
    scroll->setWidgetResizable(true);
    auto *host = new QWidget;
    auto *list = new QVBoxLayout(host);
    list->setContentsMargins(6, 6, 6, 6);
    list->setSpacing(6);
    list->addStretch(1);
    scroll->setWidget(host);
    root->addWidget(scroll, 1);
    return list;
}

double round4(double v)
{
    return std::round(v * 10000.0) / 10000.0;
}

} // namespace

void requestLoraAdapters(QNetworkAccessManager *net, QObject *context, const QString &baseUrl, const QString &apiKey,
                         const Json &scales, int timeoutMs,
                         std::function<void(const std::optional<Json> &adapters, const QString &error)> done)
{
    QString url = baseUrl;
    while (url.endsWith(QLatin1Char('/')))
        url.chop(1);
    QNetworkRequest req{QUrl(url + QStringLiteral("/lora-adapters"))};
    req.setTransferTimeout(timeoutMs);
    req.setAttribute(QNetworkRequest::RedirectPolicyAttribute, QNetworkRequest::ManualRedirectPolicy);
    req.setRawHeader("Accept", "application/json");
    if (!apiKey.isEmpty())
        req.setRawHeader("Authorization", "Bearer " + apiKey.toUtf8());

    if (scales.is_array() && !scales.empty()) {
        Json body = Json::array();
        for (const Json &s : scales)
            body.push_back(Json{{"id", s["id"]}, {"scale", s["scale"]}});
        QNetworkRequest post = req;
        post.setHeader(QNetworkRequest::ContentTypeHeader, QStringLiteral("application/json"));
        QNetworkReply *reply = net->post(post, QByteArray::fromStdString(body.dump()));
        QObject::connect(reply, &QNetworkReply::finished, reply, &QObject::deleteLater);
        QObject::connect(reply, &QNetworkReply::finished, context, [=] {
            if (reply->error() != QNetworkReply::NoError)
                done(std::nullopt, reply->errorString());
            else
                requestLoraAdapters(net, context, baseUrl, apiKey, Json(), timeoutMs, done);
        });
        return;
    }
    QNetworkReply *reply = net->get(req);
    QObject::connect(reply, &QNetworkReply::finished, reply, &QObject::deleteLater);
    QObject::connect(reply, &QNetworkReply::finished, context, [reply, done] {
        if (reply->error() != QNetworkReply::NoError) {
            done(std::nullopt, reply->errorString());
            return;
        }
        const QByteArray body = reply->readAll();
        const Json j = Json::parse(body.constData(), body.constData() + body.size(), nullptr, false);
        if (!j.is_array())
            done(std::nullopt, QStringLiteral("invalid response"));
        else
            done(gguf::normaliseLiveLoras(j), QString());
    });
}

// ---------------------------------------------------------------------------

LoraConfigDialog::LoraConfigDialog(const gguf::ModelEntry &entry, QWidget *parent) : QDialog(parent), m_entry(entry)
{
    setWindowTitle(QString::fromUtf8("LoRA Adapters — %1").arg(cleanModelName(entry.name)));
    setModal(true);
    resize(740, 520);
    auto *root = new QVBoxLayout(this);
    root->setSpacing(10);
    auto *intro = new QLabel(QStringLiteral(
        "Select one or more GGUF LoRA adapters to load with llama-server (--lora). Adapters preloaded with "
        "--lora-init-without-apply (or Active unchecked) start at scale 0.0 and can be toggled or rescaled live via "
        "/lora-adapters without reloading the base model."));
    intro->setWordWrap(true);
    root->addWidget(intro);

    m_list = scrollList(root);
    m_empty = new QLabel(QString::fromUtf8("No LoRA GGUF files discovered in this model folder or its loras/ subfolder. "
                                           "Use 'Add LoRA file…' below to pick any .gguf adapter."));
    m_empty->setWordWrap(true);
    m_list->insertWidget(0, m_empty);

    m_init = new ToggleSwitch(QStringLiteral(
        "Preload all selected LoRAs without applying (--lora-init-without-apply, scale 0.0 for live hot-swap)"));
    m_init->setChecked(entry.loraInitWithoutApply);
    connect(m_init, &QCheckBox::toggled, this, &LoraConfigDialog::syncRows);
    root->addWidget(m_init);

    auto *actions = new QHBoxLayout;
    auto *add = new QPushButton(QString::fromUtf8("+ Add LoRA file…"));
    connect(add, &QPushButton::clicked, this, &LoraConfigDialog::browse);
    actions->addWidget(add);
    auto *preload = new QPushButton(QStringLiteral("Preload all compatible (for live hot-swap)"));
    connect(preload, &QPushButton::clicked, this, &LoraConfigDialog::preloadAllCompatible);
    actions->addWidget(preload);
    auto *clear = new QPushButton(QStringLiteral("Clear all"));
    connect(clear, &QPushButton::clicked, this, &LoraConfigDialog::clearAll);
    actions->addWidget(clear);
    actions->addStretch(1);
    root->addLayout(actions);

    auto *buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel);
    connect(buttons, &QDialogButtonBox::accepted, this, &QDialog::accept);
    connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
    root->addWidget(buttons);

    // Compatible files first, then the other ones in reach, then own paths.
    for (const QString &path : entry.loraCandidates + entry.folderLoras) {
        const auto chosen = std::find_if(entry.loraAdapters.begin(), entry.loraAdapters.end(),
                                         [&](const auto &a) { return gguf::sameEngramFile(a.path, path); });
        const bool known = std::any_of(m_rows.begin(), m_rows.end(),
                                       [&](const Row &r) { return gguf::sameEngramFile(r.path, path); });
        if (known)
            continue;
        if (chosen != entry.loraAdapters.end())
            addAdapter(path, true, chosen->enabled, chosen->scale);
        else
            addAdapter(path, false, true, 1.0);
    }
    for (const auto &a : entry.loraAdapters)
        addAdapter(a.path, true, a.enabled, a.scale);
}

void LoraConfigDialog::addAdapter(const QString &path, bool loaded, bool enabled, double scale)
{
    for (const Row &r : m_rows)
        if (gguf::sameEngramFile(r.path, path)) {
            if (loaded)
                r.load->setChecked(true);
            return;
        }
    m_empty->setVisible(false);
    const QFileInfo info(path);
    const bool present = info.isFile();
    const Json md = present ? gguf::MetadataCache::instance().read(path) : Json::object();
    const Json summary = gguf::loraMetadataSummary(path, &md);

    Row row;
    row.path = path;
    row.compatible = std::any_of(m_entry.loraCandidates.begin(), m_entry.loraCandidates.end(),
                                 [&](const QString &c) { return gguf::sameEngramFile(c, path); })
                     || (present && gguf::naming::isLoraCompatible(m_entry.path, m_entry.metadata, path, md));

    QHBoxLayout *layout = nullptr;
    QFrame *frame = cardFrame(&layout);
    row.load = new ToggleSwitch;
    row.load->setChecked(loaded);
    row.load->setToolTip(QStringLiteral("Load this LoRA adapter via --lora at server launch"));
    layout->addWidget(row.load);

    auto *text = new QVBoxLayout;
    text->setSpacing(2);
    auto *title = new QLabel(row.compatible ? info.fileName() : QString::fromUtf8("⚠ ") + info.fileName());
    title->setToolTip(QDir::toNativeSeparators(path));
    text->addWidget(title);
    QStringList facts;
    if (!summary["rank"].is_null())
        facts << QStringLiteral("r=%1").arg(summary["rank"].get<long long>());
    if (!summary["alpha"].is_null())
        facts << QString::fromUtf8("α=%1").arg(summary["alpha"].get<double>());
    if (!summary["dtype"].is_null())
        facts << QString::fromStdString(summary["dtype"].get<std::string>());
    if (const auto arch = summary["architecture"].get<std::string>(); !arch.empty())
        facts << QString::fromStdString(arch);
    if (present && info.size() > 0)
        facts << QStringLiteral("%1 MB").arg(double(info.size()) / (1024.0 * 1024.0), 0, 'f', 1);
    if (!present)
        facts << QStringLiteral("missing on disk");
    else if (!row.compatible)
        facts << QString::fromUtf8("arch/size mismatch — experimental");
    auto *meta = new QLabel(facts.join(QString::fromUtf8(" · ")));
    meta->setProperty("themeRole", QStringLiteral("muted"));
    text->addWidget(meta);
    layout->addLayout(text, 1);

    row.active = new ToggleSwitch(QStringLiteral("Active"));
    row.active->setChecked(enabled);
    row.active->setToolTip(QStringLiteral("Apply this LoRA immediately on startup (uncheck to preload at scale 0.0)"));
    layout->addWidget(row.active);
    layout->addWidget(new QLabel(QStringLiteral("Scale:")));
    row.scale = scaleBox(scale);
    layout->addWidget(row.scale);
    connect(row.load, &QCheckBox::toggled, this, &LoraConfigDialog::syncRows);
    connect(row.active, &QCheckBox::toggled, this, &LoraConfigDialog::syncRows);

    m_list->insertWidget(std::max(0, m_list->count() - 1), frame);
    m_rows << row;
    syncRows();
}

void LoraConfigDialog::syncRows()
{
    for (const Row &r : m_rows) {
        const bool apply = r.load->isChecked() && !m_init->isChecked();
        r.active->setEnabled(apply);
        r.scale->setEnabled(apply && r.active->isChecked());
    }
}

void LoraConfigDialog::browse()
{
    const QDir modelDir = QFileInfo(m_entry.path).dir();
    const QString loras = modelDir.filePath(QStringLiteral("loras"));
    const QStringList files = QFileDialog::getOpenFileNames(
        this, QStringLiteral("Select LoRA adapter GGUF file(s)"), QFileInfo(loras).isDir() ? loras : modelDir.path(),
        QStringLiteral("GGUF LoRA Adapters (*.gguf);;All Files (*)"));
    for (const QString &f : files)
        addAdapter(f, true, true, 1.0);
}

void LoraConfigDialog::preloadAllCompatible()
{
    for (const Row &r : m_rows)
        if (r.compatible && QFileInfo(r.path).isFile()) {
            r.load->setChecked(true);
            r.active->setChecked(false);
        }
    m_init->setChecked(true);
}

void LoraConfigDialog::clearAll()
{
    for (const Row &r : m_rows)
        r.load->setChecked(false);
    m_init->setChecked(false);
}

QList<gguf::LoraAdapterSpec> LoraConfigDialog::adapters() const
{
    QList<gguf::LoraAdapterSpec> out;
    for (const Row &r : m_rows) {
        if (!r.load->isChecked())
            continue;
        gguf::LoraAdapterSpec spec;
        spec.path = r.path;
        spec.scale = round4(r.scale->value());
        spec.enabled = r.active->isChecked();
        out << spec;
    }
    return out;
}

bool LoraConfigDialog::initWithoutApply() const
{
    return m_init->isChecked();
}

// ---------------------------------------------------------------------------

LiveLoraDialog::LiveLoraDialog(const QString &title, const QString &baseUrl, const QString &apiKey,
                               std::function<void(const Json &)> onUpdated, QWidget *parent)
    : QDialog(parent), m_baseUrl(baseUrl), m_apiKey(apiKey), m_onUpdated(std::move(onUpdated)),
      m_net(new QNetworkAccessManager(this))
{
    setWindowTitle(QString::fromUtf8("Live LoRA Hot-Swap — %1").arg(title));
    setModal(false);
    setAttribute(Qt::WA_DeleteOnClose);
    resize(760, 460);
    auto *root = new QVBoxLayout(this);
    root->setSpacing(10);
    m_status = new QLabel;
    m_status->setWordWrap(true);
    root->addWidget(m_status);
    m_list = scrollList(root);

    auto *buttons = new QHBoxLayout;
    m_refresh = new QPushButton(QStringLiteral("Refresh"));
    connect(m_refresh, &QPushButton::clicked, this, &LiveLoraDialog::refresh);
    buttons->addWidget(m_refresh);
    m_disableAll = new QPushButton(QStringLiteral("Disable all (0.0)"));
    connect(m_disableAll, &QPushButton::clicked, this, [this] {
        Json scales = Json::array();
        for (const Row &r : m_rows)
            scales.push_back(Json{{"id", r.id}, {"scale", 0.0}});
        send(scales);
    });
    buttons->addWidget(m_disableAll);
    buttons->addStretch(1);
    m_apply = new QPushButton(QString::fromUtf8("⚡ Apply live"));
    connect(m_apply, &QPushButton::clicked, this, [this] {
        Json scales = Json::array();
        for (const Row &r : m_rows)
            scales.push_back(Json{{"id", r.id}, {"scale", r.active->isChecked() ? round4(r.scale->value()) : 0.0}});
        send(scales);
    });
    buttons->addWidget(m_apply);
    auto *close = new QPushButton(QStringLiteral("Close"));
    connect(close, &QPushButton::clicked, this, &QDialog::close);
    buttons->addWidget(close);
    root->addLayout(buttons);
    refresh();
}

void LiveLoraDialog::setActionsEnabled(bool enabled)
{
    m_apply->setEnabled(enabled && !m_rows.isEmpty());
    m_disableAll->setEnabled(enabled && !m_rows.isEmpty());
}

void LiveLoraDialog::populate(const Json &adapters)
{
    m_rows.clear();
    while (m_list->count() > 1) {
        QLayoutItem *item = m_list->takeAt(0);
        if (QWidget *w = item->widget())
            w->deleteLater();
        delete item;
    }
    if (adapters.empty()) {
        auto *label = new QLabel(QStringLiteral("No LoRA adapters are loaded on this server instance. Select one or more "
                                                "LoRAs in Launch options before starting the server."));
        label->setWordWrap(true);
        m_list->insertWidget(0, label);
    }
    for (const Json &a : adapters) {
        const double scale = a["scale"].get<double>();
        const bool active = a["active"].get<bool>();
        Row row;
        row.id = a["id"].get<long long>();
        QHBoxLayout *layout = nullptr;
        QFrame *frame = cardFrame(&layout);
        row.active = new ToggleSwitch(QStringLiteral("#%1").arg(row.id));
        row.active->setChecked(active);
        layout->addWidget(row.active);
        auto *name = new QLabel(QString::fromStdString(a["filename"].get<std::string>()));
        name->setToolTip(QString::fromStdString(a["path"].get<std::string>()));
        layout->addWidget(name, 1);
        auto *slider = new QSlider(Qt::Horizontal);
        slider->setRange(0, 200);
        slider->setFixedWidth(130);
        layout->addWidget(slider);
        row.scale = scaleBox(active ? scale : 1.0);
        layout->addWidget(row.scale);
        slider->setValue(int(std::lround(std::clamp(row.scale->value(), 0.0, 2.0) * 100)));
        QDoubleSpinBox *box = row.scale;
        auto setEnabledState = [slider, box](bool on) {
            slider->setEnabled(on);
            box->setEnabled(on);
            if (on && std::abs(box->value()) < 1e-6)
                box->setValue(1.0);
        };
        connect(slider, &QSlider::valueChanged, box, [box](int v) {
            const QSignalBlocker block(box);
            box->setValue(v / 100.0);
        });
        connect(box, &QDoubleSpinBox::valueChanged, slider, [slider](double v) {
            const QSignalBlocker block(slider);
            slider->setValue(int(std::lround(std::clamp(v, 0.0, 2.0) * 100)));
        });
        connect(row.active, &QCheckBox::toggled, box, setEnabledState);
        setEnabledState(active);
        m_list->insertWidget(m_list->count() - 1, frame);
        m_rows << row;
    }
    setActionsEnabled(true);
}

void LiveLoraDialog::refresh()
{
    m_status->setText(QString::fromUtf8("Querying /lora-adapters from running llama-server…"));
    m_refresh->setEnabled(false);
    setActionsEnabled(false);
    requestLoraAdapters(m_net, this, m_baseUrl, m_apiKey, Json(), 4000,
                        [this](const std::optional<Json> &adapters, const QString &error) {
                            m_refresh->setEnabled(true);
                            if (!adapters) {
                                m_status->setText(QStringLiteral("Could not read /lora-adapters: %1").arg(error));
                                return;
                            }
                            populate(*adapters);
                            m_status->setText(QString::fromUtf8("Loaded: %1 LoRA adapter(s) · Active: %2  (%3/lora-adapters)")
                                                  .arg(adapters->size())
                                                  .arg(gguf::activeLoraCount(*adapters))
                                                  .arg(m_baseUrl));
                            if (m_onUpdated)
                                m_onUpdated(*adapters);
                        });
}

void LiveLoraDialog::send(const Json &scales)
{
    if (scales.empty())
        return;
    setActionsEnabled(false);
    m_refresh->setEnabled(false);
    m_status->setText(QString::fromUtf8("Applying LoRA scales live…"));
    QElapsedTimer timer;
    timer.start();
    requestLoraAdapters(m_net, this, m_baseUrl, m_apiKey, scales, 6000,
                        [this, timer](const std::optional<Json> &adapters, const QString &error) {
                            m_refresh->setEnabled(true);
                            if (!adapters) {
                                setActionsEnabled(true);
                                m_status->setText(QStringLiteral("Live LoRA update failed: %1").arg(error));
                                return;
                            }
                            populate(*adapters);
                            m_status->setText(
                                QString::fromUtf8("✓ Applied live in %1 ms (no model reload) — %2/%3 active.")
                                    .arg(timer.elapsed())
                                    .arg(gguf::activeLoraCount(*adapters))
                                    .arg(adapters->size()));
                            if (m_onUpdated)
                                m_onUpdated(*adapters);
                        });
}

} // namespace autotuner::gui
