// LoRA adapters in the main window (5.7.9): the "LoRA:" row of the launch
// options and the live hot-swap button of the server bar.

#include "gui/MainWindow.h"

#include "control/ControlCatalogue.h"
#include "gguf/LoraAdapters.h"
#include "gui/GuiCommon.h"
#include "gui/LoraDialogs.h"

#include <QComboBox>
#include <QDir>
#include <QFileInfo>
#include <QHBoxLayout>
#include <QLabel>
#include <QPointer>
#include <QPushButton>
#include <QVBoxLayout>

namespace autotuner::gui {

void MainWindow::buildLoraRow(QVBoxLayout *layout)
{
    auto *row = new QWidget;
    auto *l = new QHBoxLayout(row);
    l->setContentsMargins(0, 0, 0, 0);
    l->setSpacing(6);
    l->addWidget(new QLabel(QStringLiteral("LoRA:")));
    m_lblLora = new QLabel(QStringLiteral("None"));
    m_lblLora->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Preferred);
    auto *configure = new QPushButton(QString::fromUtf8("Configure…"));
    configure->setFixedHeight(26);
    const QString tip = settingTooltip(
        QStringLiteral("Configures one or more LoRA adapters (--lora) and optional live hot-swap preloading for this model."),
        QStringLiteral("Selects GGUF LoRA adapters from the model folder, loras/ subfolder, or any custom path with "
                       "per-adapter scale. Enabling --lora-init-without-apply preloads adapters at scale 0.0 so they can be "
                       "toggled or rescaled live via /lora-adapters without reloading the model."));
    row->setToolTip(tip);
    m_lblLora->setToolTip(tip);
    configure->setToolTip(tip);
    connect(configure, &QPushButton::clicked, this, &MainWindow::openLoraConfig);
    l->addWidget(m_lblLora, 1);
    l->addWidget(configure);
    layout->addWidget(row);
}

void MainWindow::buildLiveLoraButton(QHBoxLayout *layout)
{
    m_btnLiveLora = new QPushButton(QString::fromUtf8("⚡ LoRAs…"));
    m_btnLiveLora->setFixedHeight(32);
    m_btnLiveLora->setEnabled(false);
    m_btnLiveLora->setToolTip(settingTooltip(
        QStringLiteral("Hot-swaps and scales preloaded LoRA adapters on the selected running server without reloading the "
                       "model."),
        QStringLiteral("Queries GET /lora-adapters on the running llama-server and applies scale or enable/disable changes "
                       "immediately via POST /lora-adapters. Only adapters loaded at startup (--lora / "
                       "--lora-init-without-apply) can be toggled live.")));
    connect(m_btnLiveLora, &QPushButton::clicked, this, &MainWindow::openLiveLoraDialog);
    connect(m_serverCombo, &QComboBox::currentIndexChanged, this, &MainWindow::updateLiveLoraButton);
    layout->addWidget(m_btnLiveLora);
}

void MainWindow::applySavedLoras(gguf::ModelEntry &entry) const
{
    gguf::applyLoraSelection(entry, settings::getLoraSelection(entry.name));
}

void MainWindow::openLoraConfig()
{
    if (!m_currentEntry)
        return;
    const QString path = m_currentEntry->path;
    LoraConfigDialog dialog(*m_currentEntry, this);
    if (dialog.exec() != QDialog::Accepted || !m_currentEntry || m_currentEntry->path != path)
        return;
    m_currentEntry->loraAdapters = dialog.adapters();
    m_currentEntry->loraInitWithoutApply = dialog.initWithoutApply();
    settings::setLoraSelection(m_currentEntry->name, gguf::loraSelectionJson(*m_currentEntry),
                               m_currentEntry->loraInitWithoutApply);
    m_lblLora->setText(gguf::loraSummaryText(*m_currentEntry));
    refreshConfigPreview();
}

std::shared_ptr<ServerRecord> MainWindow::selectedServerRecord() const
{
    if (m_servers.isEmpty())
        return nullptr;
    const QVariant id = m_serverCombo->currentData();
    for (const auto &r : m_servers)
        if (id.isValid() && r->id == id.toInt())
            return r;
    return m_servers.last();
}

void MainWindow::updateLiveLoraButton()
{
    if (!m_btnLiveLora)
        return;
    const auto record = selectedServerRecord();
    const bool usable = record && record->ready && record->hasLoras();
    m_btnLiveLora->setEnabled(usable);
    m_btnLiveLora->setText(usable && record->liveLoras && !record->liveLoras->empty()
                               ? QString::fromUtf8("⚡ LoRAs (%1/%2)")
                                     .arg(gguf::activeLoraCount(*record->liveLoras))
                                     .arg(record->liveLoras->size())
                               : QString::fromUtf8("⚡ LoRAs…"));
}

void MainWindow::setLiveLoras(const std::shared_ptr<ServerRecord> &record, const Json &adapters)
{
    record->liveLoras = adapters;
    refreshServerCombo();
}

void MainWindow::openLiveLoraDialog()
{
    const auto record = selectedServerRecord();
    if (!record || !record->ready)
        return;
    const std::weak_ptr<ServerRecord> weak = record;
    auto *dialog = new LiveLoraDialog(
        QStringLiteral("#%1 : %2 (%3)").arg(record->id).arg(record->port).arg(cleanModelName(record->model)),
        record->clientBaseUrl.isEmpty() ? record->baseUrl : record->clientBaseUrl,
        control::extractServerApiKey(record->command).value_or(QString()),
        [this, weak](const Json &adapters) {
            const auto r = weak.lock();
            if (!r || !m_servers.contains(r))
                return;
            if (m_controlApi && r == m_controlApiRecord)
                m_controlApi->syncLiveLoras(adapters);
            setLiveLoras(r, adapters);
        },
        this);
    dialog->show();
}

} // namespace autotuner::gui
