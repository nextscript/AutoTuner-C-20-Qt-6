// Port of qt_launcher.MainWindow: Expert-mode entry/exit, per-model Expert
// snapshot persistence (Custom slots only), Reset, and the in-memory
// copy/paste of Expert settings between models.

#include "gui/MainWindow.h"

#include "gui/ExpertPanel.h"
#include "gui/LanguageUi.h"
#include "llama/LlamaRuntime.h"
#include "tuning/ModelOverrides.h"
#include "tuning/PerformanceTarget.h"

#include <QComboBox>
#include <QDateTime>
#include <QMessageBox>
#include <QStackedWidget>
#include <QStatusBar>
#include <QTimer>

namespace autotuner::gui {

bool MainWindow::expertOpen() const
{
    return m_configStack && m_configStack->currentIndex() == 1;
}

void MainWindow::loadExpertPanel(const gguf::ModelEntry &entry, const profiles::ModelProfile &profile)
{
    if (!m_system)
        return;
    const QString target = currentPerformanceTargetName();
    const auto cfg = buildAutoConfig(entry, profile, Json::object(), target);
    if (!cfg)
        return;
    m_expertLoadedTarget = target;
    m_expertLoadedSlot = currentSettingProfileSlot();
    m_expertLoadedDrafter = currentDrafterProfileKey();
    m_expertLoadedBackend = currentPerformanceBackend();
    m_expertPanel->configureForModel(*cfg, *m_system, entry.nativeContext(), profile.maxContext,
                                     [this, entry, profile, target](const Json &overrides) {
                                         return buildAutoConfig(entry, profile, overrides, target);
                                     });
    m_expertPanel->setModelOverrideInfo(tuning::modelExpertOverrideInfo(entry), tuning::modelIndexerTopKInfo(entry));
    try {
        const QString binary = resolveBinary(profile, draftEnabled(), entry.name);
        const auto help = binary.isEmpty() ? std::nullopt : llama::probeHelpText(binary);
        m_expertPanel->setOverrideCapabilities(help ? llama::overrideCapabilitiesFromFlags(llama::parseHelpFlags(*help))
                                                    : llama::OverrideCapabilities{});
        m_expertPanel->setServerBinary(binary, binary.isEmpty() ? std::nullopt : llama::probeBuildNumber(binary));
        m_expertPanel->setRuntimeCapabilities(
            help.has_value(), help ? llama::moeCacheCapabilitiesFromFlags(llama::parseHelpFlags(*help)) : llama::MoeCacheCapabilities{},
            help ? llama::parseKvCacheCapabilities(*help) : llama::KvCacheCapabilities{}, m_system->runtimeBackends());
    } catch (const std::exception &) {
        m_expertPanel->setRuntimeCapabilities(false, {}, {}, m_system->runtimeBackends());
        m_expertPanel->setOverrideCapabilities({});
    }
    const auto override = settings::getSettingProfileSnapshot(entry.name, entry.path, target, m_expertLoadedSlot,
                                                              m_expertLoadedDrafter);
    if (override && py::truthy(*override)) {
        if (measuredSnapshotMatchesEnvironment(*override, *cfg)) {
            try {
                m_expertPanel->restoreFromSnapshot(*override);
            } catch (const std::exception &exc) {
                log(QStringLiteral("[Warning] Saved Expert override for %1 invalid (%2); falling back to Auto.")
                        .arg(entry.name, QString::fromStdString(exc.what())));
            }
        } else {
            log(QStringLiteral("[Performance] Measured Expert profile for %1 [%2] needs revalidation on this runtime.")
                    .arg(entry.name, target));
        }
    }
}

void MainWindow::enterExpertMode()
{
    if (!m_currentEntry || !m_system) {
        QMessageBox::information(this, QStringLiteral("No model selected"),
                                 QString::fromUtf8("Select a model first — the Expert panel needs a current "
                                                   "configuration to start from."));
        return;
    }
    const gguf::ModelEntry entry = *m_currentEntry;
    const auto profile = profileFor(entry);
    if (!buildAutoConfig(entry, profile, Json::object()))
        return;
    loadExpertPanel(entry, profile);
    m_configStack->setCurrentIndex(1);
    m_btnExpertRow->setVisible(false);
    const auto override = settings::getSettingProfileSnapshot(entry.name, entry.path, currentPerformanceTargetName(),
                                                              currentSettingProfileSlot(), currentDrafterProfileKey());
    if (override && py::truthy(*override)) {
        const QString mode = override->contains("mode") ? QString::fromStdString(py::str((*override)["mode"]))
                                                        : QStringLiteral("auto");
        log(QString::fromUtf8("[Expert] Entered %1 — restored %2 settings for %3.")
                .arg(m_settingProfileCombo->currentText(), mode, entry.name));
    } else {
        log(QStringLiteral("[Expert] Entered %1 from Auto defaults.").arg(m_settingProfileCombo->currentText()));
    }
}

void MainWindow::exitExpertMode()
{
    m_expertPanel->flushPendingSave();
    m_configStack->setCurrentIndex(0);
    m_btnExpertRow->setVisible(true);
    std::optional<tuning::TunedConfig> cfg;
    try {
        cfg = m_expertPanel->currentConfig();
    } catch (const std::exception &exc) {
        log(QStringLiteral("[Warning] Expert configuration invalid: %1").arg(QString::fromStdString(exc.what())));
    }
    if (cfg && m_currentEntry)
        renderCfgToPreview(*m_currentEntry, profileFor(*m_currentEntry), *cfg);
    log(QStringLiteral("[Expert] Returned to preview."));
}

void MainWindow::onExpertCfgChanged(const tuning::TunedConfig &cfg)
{
    if (m_currentEntry)
        renderCfgToPreview(*m_currentEntry, profileFor(*m_currentEntry), cfg);
}

void MainWindow::onExpertStateChanged(const QString &snapshotJson)
{
    if (!m_currentEntry)
        return;
    Json snapshot = Json::parse(snapshotJson.toStdString(), nullptr, false);
    if (!snapshot.is_object())
        return;
    const auto &entry = *m_currentEntry;
    const QString target = m_expertLoadedTarget;
    const QString drafter = m_expertLoadedDrafter;
    QString slot = m_expertLoadedSlot;
    if (!settings::customProfileSlots().contains(slot)) {
        slot.clear();
        for (const QString &candidate : settings::customProfileSlots())
            if (!settings::hasSettingProfileSnapshot(entry.name, entry.path, target, candidate, drafter)) {
                slot = candidate;
                break;
            }
        if (slot.isEmpty()) {
            m_status->showMessage(QStringLiteral("All four Custom profiles contain settings. Select the Custom profile you "
                                                 "want to edit first."),
                                  9000);
            log(QStringLiteral("[Profile] Auto/Perform edit was not saved because all Custom slots are occupied."));
            return;
        }
        snapshot["source"] = (QStringLiteral("forked-from-") + m_expertLoadedSlot).toStdString();
        m_expertLoadedSlot = slot;
    }
    if (!settings::setSettingProfileSnapshot(entry.name, entry.path, target, slot, snapshot, drafter, true,
                                             m_expertLoadedBackend)) {
        log(QStringLiteral("[Warning] Could not save Expert settings: profile settings write failed"));
        return;
    }
    QTimer::singleShot(0, this, &MainWindow::refreshSettingProfileSelector);
}

void MainWindow::onExpertReset()
{
    if (!m_currentEntry || !m_system)
        return;
    const gguf::ModelEntry entry = *m_currentEntry;
    const auto profile = profileFor(entry);
    m_expertPanel->stopPendingSave();
    const QString slot = m_expertLoadedSlot;
    if (settings::customProfileSlots().contains(slot)) {
        if (!settings::clearCustomSettingProfile(entry.name, entry.path, m_expertLoadedTarget, slot, m_expertLoadedDrafter,
                                                 m_expertLoadedBackend))
            log(QStringLiteral("[Warning] Could not reset profile settings: profile settings write failed"));
        m_expertLoadedSlot = settings::kProfileAuto;
    } else {
        settings::setSelectedSettingProfile(entry.name, entry.path, m_expertLoadedTarget, slot, m_expertLoadedDrafter,
                                            m_expertLoadedBackend);
    }
    refreshSettingProfileSelector();
    loadExpertPanel(entry, profile);
    if (const auto eff = effectiveConfig(entry, profile))
        renderCfgToPreview(entry, profile, *eff);
    log(QStringLiteral("[Expert] Reset %1.").arg(m_settingProfileCombo->currentText()));
}

void MainWindow::copyExpertSettings(const gguf::ModelEntry &entry)
{
    if (!m_currentEntry || m_currentEntry->path != entry.path)
        showConfig(entry);
    const QString target = currentPerformanceTargetName();
    if (expertOpen())
        m_expertPanel->flushPendingSave();
    const QString slot = currentSettingProfileSlot();
    const QString drafter = currentDrafterProfileKey();
    std::optional<Json> snapshot = settings::getSettingProfileSnapshot(entry.name, entry.path, target, slot, drafter);
    if (!snapshot && m_system) {
        loadExpertPanel(entry, profileFor(entry));
        Json snap = m_expertPanel->makeSnapshot();
        snap["source"] = "copied-auto-expert-settings";
        snapshot = snap;
    }
    if (!snapshot || !snapshot->is_object() || !snapshot->contains("values") || !(*snapshot)["values"].is_object()) {
        QMessageBox::information(this, gui::tr(QStringLiteral("Copy Expert settings")),
                                 gui::tr(QStringLiteral("No copyable Expert settings exist for this model yet. Wait for "
                                                        "hardware detection to finish or open Expert settings first.")));
        return;
    }
    Json clip = Json::object();
    clip["snapshot"] = *snapshot;
    clip["source_model"] = entry.name.toStdString();
    clip["source_path"] = entry.path.toStdString();
    clip["performance_target"] = target.toStdString();
    clip["profile_slot"] = slot.toStdString();
    clip["drafter_key"] = drafter.toStdString();
    m_expertClipboard = clip;
    m_status->showMessage(QStringLiteral("Expert Settings kopiert: %1 [%2]").arg(entry.name, target), 6000);
    log(QStringLiteral("[Expert] Copied %1 [%2] settings to the internal clipboard.").arg(entry.name, target));
}

void MainWindow::pasteExpertSettings(const gguf::ModelEntry &entry)
{
    if (!m_expertClipboard || !m_expertClipboard->is_object())
        return;
    const Json clip = *m_expertClipboard;
    const Json snapshot = clip.contains("snapshot") ? clip["snapshot"] : Json();
    if (!snapshot.is_object() || !snapshot.contains("values") || !snapshot["values"].is_object()) {
        m_expertClipboard.reset();
        QMessageBox::warning(this, QStringLiteral("Expert Settings einfügen"),
                             QStringLiteral("Die kopierten Expert Settings sind ungültig und wurden verworfen."));
        return;
    }
    QString target = clip.contains("performance_target") ? QString::fromStdString(py::str(clip["performance_target"]))
                                                         : QString();
    Json pasted = snapshot;
    pasted.erase("optimizer"); // confirmed for the source model only
    pasted["saved_at"] = QDateTime::currentDateTime().toString(Qt::ISODate).toStdString();
    pasted["source"] = "copied-expert-settings";
    pasted["copied_from"] = Json{{"model", clip.contains("source_model") ? py::str(clip["source_model"]) : std::string()},
                                 {"performance_target", target.toStdString()}};
    const QString drafter = currentDrafterProfileKey();
    QString slot = currentSettingProfileSlot();
    if (!settings::customProfileSlots().contains(slot)) {
        slot = settings::customProfileSlots().first();
        for (const QString &candidate : settings::customProfileSlots())
            if (!settings::hasSettingProfileSnapshot(entry.name, entry.path, target, candidate, drafter)) {
                slot = candidate;
                break;
            }
    }
    if (!settings::setSettingProfileSnapshot(entry.name, entry.path, target, slot, pasted, drafter, true)) {
        QMessageBox::warning(this, gui::tr(QStringLiteral("Paste Expert settings")),
                             QStringLiteral("%1\nprofile settings write failed")
                                 .arg(gui::tr(QStringLiteral("The Expert settings could not be saved:"))));
        return;
    }
    refreshSettingProfileSelector();
    if (!tuning::listTargetNames().contains(target))
        target = currentPerformanceTargetName();
    if (!m_currentEntry || m_currentEntry->path != entry.path)
        showConfig(entry);
    if (expertOpen())
        m_expertPanel->flushPendingSave();
    const int targetIndex = m_perfCombo->findText(target);
    if (targetIndex >= 0 && m_perfCombo->currentIndex() != targetIndex)
        m_perfCombo->setCurrentIndex(targetIndex);
    else if (expertOpen() && m_system)
        loadExpertPanel(entry, profileFor(entry));
    else
        refreshConfigPreview();
    const QString sourceName = clip.contains("source_model") ? QString::fromStdString(py::str(clip["source_model"]))
                                                             : QStringLiteral("model");
    m_status->showMessage(QStringLiteral("Expert Settings eingefügt: %1 → %2 [%3]").arg(sourceName, entry.name, target),
                          7000);
    log(QStringLiteral("[Expert] Pasted %1 [%2] settings into %3; source snapshot remains unchanged.")
            .arg(sourceName, target, entry.name));
}

} // namespace autotuner::gui
