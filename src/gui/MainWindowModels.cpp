// Port of qt_launcher.MainWindow: startup, fork/runtime selection, toolbar
// selectors, setting-profile bank, hardware + scan workers, model list/tree,
// selection, launch-option dropdowns, effective configuration and preview.

#include "gui/MainWindow.h"

#include "gguf/LoraAdapters.h"
#include "gui/BenchmarkPlan.h"

#include "core/AppPaths.h"
#include "diagnostics/Diagnostics.h"
#include "diagnostics/MetadataInventory.h"
#include "diagnostics/SupportReport.h"
#include "gguf/MetadataCache.h"
#include "gguf/ModelScanner.h"
#include "gui/ExpertPanel.h"
#include "gui/GuiCommon.h"
#include "gui/LanguageUi.h"
#include "gui/PathListDialog.h"
#include "gui/ThemeUi.h"
#include "gui/Widgets.h"
#include "hardware/HardwareLogic.h"
#include "hardware/HostProbes.h"
#include "tuning/CommandAdapt.h"
#include "tuning/ExpertValues.h"
#include "tuning/ModelOverrides.h"
#include "tuning/PerformanceTarget.h"
#include "tuning/Placement.h"

#include <QApplication>
#include <QCheckBox>
#include <QComboBox>
#include <QLocale>
#include <QDateTime>
#include <QDesktopServices>
#include <QDialog>
#include <QDialogButtonBox>
#include <QDir>
#include <QElapsedTimer>
#include <QFileInfo>
#include <QInputDialog>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QMenu>
#include <QMessageBox>
#include <QPushButton>
#include <QRegularExpression>
#include <QSpinBox>
#include <QStackedWidget>
#include <QStandardItemModel>
#include <QStatusBar>
#include <QStyle>
#include <QTextEdit>
#include <QThread>
#include <QTimer>
#include <QTreeWidget>
#include <QUrl>
#include <QVBoxLayout>
#include <QtConcurrent/QtConcurrentRun>

#include <algorithm>
#include <cmath>

namespace autotuner::gui {

namespace {

const QString kForkSummary =
    QStringLiteral("Selects which llama.cpp build starts the server. AutoTuner can choose a more compatible build for a "
                   "specific model when needed.");
const QString kForkTechnical =
    QStringLiteral("The selected directory supplies llama-server or the matching diffusion binary. Model YAML profiles "
                   "may override this default for required forks or features. Build discovery scans the enabled "
                   "llama.cpp roots configured with the adjacent llama Builds button.");

QString f1(double v)
{
    return tuning::pyFixed(v, 1);
}

QString fixedN(double v, int n)
{
    return tuning::pyFixed(v, n);
}

QString padLeft(const QString &s, int width)
{
    return s.size() >= width ? s : QString(width - s.size(), QLatin1Char(' ')) + s;
}

QString thousands(long long n)
{
    QString digits = QString::number(n < 0 ? -n : n);
    for (qsizetype i = digits.size() - 3; i > 0; i -= 3)
        digits.insert(i, QLatin1Char(','));
    return n < 0 ? QLatin1Char('-') + digits : digits;
}

QString sampleStr(const Json &s, const char *key)
{
    if (!s.is_object() || !s.contains(key))
        return QStringLiteral("None");
    return QString::fromStdString(py::str(s[key]));
}

bool looksLikeLlamaDirName(const QString &name)
{
    static const QRegularExpression re(QStringLiteral("(?:(?:^|[-_.])llama(?:[-_.]|$)|llama\\.cpp)"),
                                       QRegularExpression::CaseInsensitiveOption);
    return re.match(name).hasMatch();
}

bool windowsHost()
{
#ifdef Q_OS_WIN
    return true;
#else
    return false;
#endif
}

bool isLlamaBuildDir(const QString &path)
{
    if (!QFileInfo(path).isDir())
        return false;
    for (const QString &sub : launcher::serverSubpaths(windowsHost()))
        if (launcher::isRunnableBinary(QDir(path).filePath(sub), windowsHost()))
            return true;
    return false;
}


QString fileName(const QString &path)
{
    return QFileInfo(path).fileName();
}

} // namespace

// ---------------------------------------------------------------------------
// Forks / runtime

launcher::ResolverContext MainWindow::resolverContext() const
{
    launcher::ResolverContext ctx = launcher::ResolverContext::native();
    if (m_debugMode) {
        // auto_tuner._debug_print / debug_cat("llama_cpp") with the GUI log
        // as debug sink (Python: set_debug_sink(self._bg_log.emit)).
        QPointer<MainWindow> self(const_cast<MainWindow *>(this));
        ctx.debug = [self](const QString &line) {
            const QString text = line.startsWith(QLatin1String("fork-"))
                                     ? QStringLiteral("[DEBUG:LLAMA_CPP] %1").arg(line)
                                     : QStringLiteral("[DEBUG] %1").arg(line);
            if (self)
                QMetaObject::invokeMethod(self, [self, text] {
                    if (self)
                        self->log(text);
                });
        };
    }
    return ctx;
}

QList<launcher::Fork> MainWindow::expandForkContainer(const QString &path) const
{
    QList<launcher::Fork> result;
    QDir dir(path);
    QFileInfoList children = dir.entryInfoList(QDir::Dirs | QDir::NoDotAndDotDot);
    std::sort(children.begin(), children.end(), [](const QFileInfo &a, const QFileInfo &b) {
        return a.fileName().toLower() < b.fileName().toLower();
    });
    for (const QFileInfo &child : children) {
        if (!looksLikeLlamaDirName(child.fileName()))
            continue;
        if (isLlamaBuildDir(child.absoluteFilePath()))
            result.append({child.fileName(), QDir::toNativeSeparators(child.absoluteFilePath())});
    }
    return result;
}

QStringList MainWindow::activeLlamaRoots() const
{
    QStringList roots;
    QSet<QString> seen;
    for (const auto &[path, enabled] : m_forkRoots) {
        if (!enabled)
            continue;
        const QString rp = settings::pyResolve(path);
        const QString key = settings::normcase(rp);
        if (seen.contains(key) || !QFileInfo(rp).isDir())
            continue;
        seen.insert(key);
        roots << rp;
    }
    return roots;
}

QList<launcher::Fork> MainWindow::scanLlamaRoots(const QStringList &roots) const
{
    QList<launcher::Fork> forks;
    QSet<QString> seen;
    auto add = [&](const QString &name, const QString &path) {
        const QString rp = settings::pyResolve(path);
        const QString key = settings::normcase(rp);
        if (seen.contains(key))
            return;
        seen.insert(key);
        forks.append({name, rp});
    };
    for (const QString &root : roots) {
        if (looksLikeLlamaDirName(QFileInfo(root).fileName()) && isLlamaBuildDir(root))
            add(QFileInfo(root).fileName(), root);
        for (const auto &[name, p] : expandForkContainer(root))
            add(name, p);
    }
    std::stable_sort(forks.begin(), forks.end(), [](const launcher::Fork &x, const launcher::Fork &y) {
        const bool nx = x.first.toLower() != QLatin1String("llama.cpp");
        const bool ny = y.first.toLower() != QLatin1String("llama.cpp");
        if (nx != ny)
            return !nx;
        return launcher::forkNameSortKey(x.first) < launcher::forkNameSortKey(y.first);
    });
    return forks;
}

void MainWindow::populateForkCombo(const QList<launcher::Fork> &forks, const std::optional<QString> &preferred)
{
    m_forkCombo->blockSignals(true);
    m_forkCombo->clear();
    if (forks.isEmpty()) {
        m_forkCombo->addItem(QStringLiteral("not found"), QVariant());
        m_forkPath.reset();
        refreshForkComboWidth();
        m_forkCombo->blockSignals(false);
        return;
    }
    for (const auto &[name, path] : forks)
        m_forkCombo->addItem(name, path);
    const int selected = launcher::defaultForkIndex(forks, preferred);
    m_forkCombo->setCurrentIndex(selected);
    m_forkPath = forks[selected].second;
    m_forkCombo->blockSignals(false);
    applyFork(selected);
}

std::optional<QString> MainWindow::activeLlamaBinary() const
{
    if (m_forkPath)
        if (const auto direct = launcher::serverBinaryInFork(*m_forkPath, windowsHost()))
            return direct;
    const QString binary = launcher::resolveServerBinary(QStringLiteral("llama-server"), resolverContext());
    if (binary.isEmpty())
        return std::nullopt;
    return binary;
}

void MainWindow::refreshForkComboWidth()
{
    const QString text = m_forkCombo->currentText().trimmed();
    const int textWidth = text.isEmpty() ? 0 : m_forkCombo->fontMetrics().horizontalAdvance(text);
    m_forkCombo->setMinimumWidth(std::max(220, textWidth + 72));
    m_forkCombo->updateGeometry();
    QString technical = kForkTechnical;
    if (!text.isEmpty())
        technical += QStringLiteral("\nActive build: %1").arg(text);
    const QVariant path = m_forkCombo->currentData();
    if (path.isValid())
        technical += QStringLiteral("\nResolved path: %1").arg(path.toString());
    m_forkCombo->setToolTip(settingTooltip(kForkSummary, technical));
}

void MainWindow::onForkChanged(int index)
{
    m_forkManualOverride = true;
    applyFork(index);
    refreshControlRuntimes();
    const QVariant path = m_forkCombo->itemData(index);
    if (path.isValid())
        settings::setForkPath(path.toString());
}

void MainWindow::applyFork(int index)
{
    refreshForkComboWidth();
    const QVariant forkData = m_forkCombo->itemData(index);
    if (!forkData.isValid())
        return;
    const QString path = forkData.toString();
    const std::optional<QString> previous = m_forkPath;
    m_forkPath = path;
    qputenv("LLAMA_CPP_DIR", path.toLocal8Bit());
    log(QStringLiteral("[Fork] → %1").arg(fileName(path)));
    const bool changed = !previous || settings::normcase(settings::pyResolve(*previous))
                                          != settings::normcase(settings::pyResolve(path));
    if (changed && m_system) {
        m_sysinfoRefreshPreviewPending = true;
        if (m_sysinfoBusy)
            m_sysinfoRequeue = true;
        else
            QTimer::singleShot(0, this, &MainWindow::sysinfoAsync);
    }
}

void MainWindow::browseForkFolder()
{
    QList<settings::PathEnabled> initial = m_forkRoots;
    if (initial.isEmpty()) {
        if (m_forkContainer)
            initial = {{*m_forkContainer, true}};
        else if (m_forkPath)
            initial = {{*m_forkPath, true}};
        else if (!qEnvironmentVariable("LLAMA_CPP_DIR").isEmpty())
            initial = {{qEnvironmentVariable("LLAMA_CPP_DIR"), true}};
    }
    PathListDialog dlg(this, gui::tr(QStringLiteral("Manage llama.cpp build paths")), initial,
                       gui::tr(QStringLiteral("Select a llama.cpp build or container folder")));
    if (dlg.exec() != QDialog::Accepted)
        return;
    m_forkRoots = dlg.paths();
    settings::setLlamaBuildPaths(m_forkRoots);
    log(QStringLiteral("[Fork] Saved %1 llama path(s), %2 active.").arg(m_forkRoots.size()).arg(activeLlamaRoots().size()));
    reloadLlamaBuilds();
}

void MainWindow::reloadLlamaBuilds()
{
    const QStringList roots = activeLlamaRoots();
    const auto forks = scanLlamaRoots(roots);
    m_forks = forks;
    populateForkCombo(forks, m_forkPath ? m_forkPath : settings::getForkPath());
    refreshControlRuntimes();
    if (!forks.isEmpty()) {
        log(QStringLiteral("[Fork] Loaded %1 build(s) from %2 active llama path(s).").arg(forks.size()).arg(roots.size()));
        if (m_forkPath)
            settings::setForkPath(*m_forkPath);
    } else {
        log(QStringLiteral("[Warning] No llama.cpp builds found in active llama paths."));
    }
}

void MainWindow::refreshLlamaServers()
{
    llama::clearProbeCache();
    auto keyOf = [](const QString &path) { return settings::normcase(settings::pyResolve(path)); };
    QList<std::pair<QString, QString>> previous; // key, name
    for (const auto &[name, path] : m_forks)
        previous.append({keyOf(path), name});
    const std::optional<QString> preferred = m_forkPath ? m_forkPath : settings::getForkPath();

    if (m_forkRoots.isEmpty()) {
        const auto saved = settings::getLlamaBuildPaths();
        if (!saved.isEmpty())
            m_forkRoots = saved;
    }
    QList<launcher::Fork> forks;
    if (!m_forkRoots.isEmpty()) {
        forks = scanLlamaRoots(activeLlamaRoots());
    } else if (m_forkContainer && QFileInfo(*m_forkContainer).isDir()) {
        forks = scanLlamaRoots({*m_forkContainer});
    } else {
        forks = launcher::discoverLlamaForks(resolverContext());
        if (preferred && isLlamaBuildDir(*preferred)) {
            const QString key = keyOf(*preferred);
            const bool known = std::any_of(forks.cbegin(), forks.cend(),
                                           [&](const launcher::Fork &f) { return keyOf(f.second) == key; });
            if (!known)
                forks.append({QString::fromUcs4(U"\U0001F4C1 ") + QFileInfo(*preferred).fileName(), *preferred});
        }
    }
    m_forks = forks;
    // populateForkCombo re-reads the hardware when the selected build changed.
    populateForkCombo(forks, preferred);
    if (!forks.isEmpty() && m_forkPath)
        settings::setForkPath(*m_forkPath);

    QStringList added, removed;
    QSet<QString> now;
    for (const auto &[name, path] : m_forks) {
        const QString key = keyOf(path);
        now.insert(key);
        if (std::none_of(previous.cbegin(), previous.cend(), [&](const auto &p) { return p.first == key; }))
            added << name;
    }
    for (const auto &[key, name] : previous)
        if (!now.contains(key))
            removed << name;
    if (!m_forks.isEmpty()) {
        QStringList delta;
        if (!added.isEmpty())
            delta << QStringLiteral("+%1 new: %2").arg(added.size()).arg(added.join(QStringLiteral(", ")));
        if (!removed.isEmpty())
            delta << QStringLiteral("-%1 removed: %2").arg(removed.size()).arg(removed.join(QStringLiteral(", ")));
        log(QStringLiteral("[Fork] Refreshed %1 llama-server build(s)%2.")
                .arg(m_forks.size())
                .arg(delta.isEmpty() ? QString() : QStringLiteral(" (%1)").arg(delta.join(QStringLiteral("; ")))));
    } else {
        log(QStringLiteral("[Warning] No llama-server builds found on refresh."));
    }
    refreshControlRuntimes();

    // Reads version, options and devices again in the background, also for an in-place rebuild.
    if (m_system) {
        m_sysinfoRefreshPreviewPending = true;
        if (m_sysinfoBusy)
            m_sysinfoRequeue = true;
        else
            QTimer::singleShot(0, this, &MainWindow::sysinfoAsync);
    }

    // Running servers: probe /slots at once, then update the switcher and the Control API.
    for (const auto &record : m_servers)
        record->slotsNextProbeMs = 0;
    if (!m_servers.isEmpty())
        pollServer();
    refreshServerCombo();
    syncControlApiActiveServer();
}

void MainWindow::onRefreshClicked()
{
    if (!m_settingsPath.isEmpty() && QFileInfo(m_settingsPath).exists()) {
        try {
            m_profiles = profiles::loadProfiles(m_settingsPath).profiles;
        } catch (const std::exception &exc) {
            log(QStringLiteral("[Warning] Could not reload model profiles: %1").arg(QString::fromStdString(exc.what())));
        }
    }
    refreshLlamaServers();
    startScan();
}

void MainWindow::autoSelectFork(const profiles::ModelProfile &profile)
{
    if (!profile.serverBinary || profile.serverBinary->isEmpty())
        return;
    QString first = profile.serverBinary->split(QRegularExpression(QStringLiteral("[\\\\/]")), Qt::SkipEmptyParts).value(0);
    if (!first.endsWith(QLatin1String(".cpp")))
        first += QStringLiteral(".cpp");
    const QString requiredFamily = launcher::forkFamily(first);
    const auto requiredBackend = launcher::forkBackend(first);
    const QString currentText = m_forkCombo->currentText();
    const auto currentBackend = launcher::forkBackend(currentText);
    QList<int> matching;
    for (int i = 0; i < m_forkCombo->count(); ++i) {
        const QString item = m_forkCombo->itemText(i);
        if (launcher::forkFamily(item) != requiredFamily)
            continue;
        const auto itemBackend = launcher::forkBackend(item);
        if (requiredBackend && itemBackend && *itemBackend != *requiredBackend)
            continue;
        matching << i;
    }
    if (m_forkManualOverride) {
        if (matching.isEmpty())
            log(QStringLiteral("[Fork] Profile requires '%1' but it's not available. Keeping manual selection: %2")
                    .arg(first, currentText));
        return;
    }
    const bool familyOk = launcher::forkFamily(currentText) == requiredFamily;
    const bool backendOk = !requiredBackend || !currentBackend || *currentBackend == *requiredBackend;
    if ((familyOk && backendOk) || matching.isEmpty())
        return;
    const auto preferred = requiredBackend ? requiredBackend : currentBackend;
    std::stable_sort(matching.begin(), matching.end(), [&](int a, int b) {
        return launcher::forkNewestFirstKey(m_forkCombo->itemText(a), preferred)
               < launcher::forkNewestFirstKey(m_forkCombo->itemText(b), preferred);
    });
    const int chosen = matching.first();
    if (m_forkCombo->currentIndex() != chosen) {
        m_forkCombo->blockSignals(true);
        m_forkCombo->setCurrentIndex(chosen);
        m_forkCombo->blockSignals(false);
        applyFork(chosen);
        log(QStringLiteral("[Fork] Auto-selected: %1").arg(m_forkCombo->itemText(chosen)));
    }
}

QString MainWindow::resolveBinary(const profiles::ModelProfile &profile, bool useDraft, const QString &modelName)
{
    const launcher::ResolverContext ctx = resolverContext();
    const QString spec = profile.serverBinary && !profile.serverBinary->isEmpty() ? *profile.serverBinary
                                                                                  : QStringLiteral("llama-server");
    const QString resolved = launcher::resolveServerBinary(spec, ctx);
    if ((!profile.serverBinary || profile.serverBinary->isEmpty())
        && tuning::gemmaDraftNeedsIkFork(modelName, useDraft, resolved)) {
        const QString legacy = launcher::resolveServerBinary(QStringLiteral("ik_llama.cpp/llama-server"), ctx);
        log(QStringLiteral("[Binary] Ausgewählter Build kennt kein --spec-type (pre-b9190) — Gemma-4-Drafter "
                           "braucht dort ik_llama.cpp: → %1")
                .arg(legacy));
        return legacy;
    }
    log(QStringLiteral("[Binary] '%1' → %2").arg(spec, resolved));
    return resolved;
}

// ---------------------------------------------------------------------------
// Toolbar selectors

void MainWindow::onPerfChanged(int index)
{
    const QString name = m_perfCombo->itemText(index).trimmed();
    settings::setPerformanceTarget(name);
    if (m_currentEntry)
        settings::setModelPerformanceTarget(m_currentEntry->path, name, currentPerformanceBackend());
    log(QStringLiteral("[Perf] → %1").arg(name));
    refreshSettingProfileSelector();
    if (m_currentEntry && m_system)
        updateConfigText(*m_currentEntry, profileFor(*m_currentEntry));
}

QString MainWindow::currentMode() const
{
    const QString m = m_modeCombo ? m_modeCombo->currentText().trimmed().toLower() : QString();
    return (m == QLatin1String("chat") || m == QLatin1String("coding")) ? m : QStringLiteral("chat");
}

void MainWindow::onModeChanged(int index)
{
    const QString name = m_modeCombo->itemText(index).trimmed();
    settings::setMode(name);
    log(QStringLiteral("[Mode] → %1").arg(name));
    if (m_currentEntry && m_system)
        updateConfigText(*m_currentEntry, profileFor(*m_currentEntry));
}

void MainWindow::populateGpuCombo(const hardware::SystemInfo &s)
{
    QVariant prev = m_gpuCombo->currentData();
    QString prevToken = prev.isValid() ? prev.toString() : settings::getForcedGpu().value_or(QString());
    m_gpuCombo->blockSignals(true);
    m_gpuCombo->clear();
    m_gpuCombo->addItem(QStringLiteral("Auto"), QVariant());
    QSet<QString> seen;
    for (const auto &g : s.gpus) {
        QString token = gpuShortLabel(g.name);
        if (seen.contains(token.toLower()))
            token = g.name;
        seen.insert(token.toLower());
        m_gpuCombo->addItem(QStringLiteral("%1  (%2 GB)").arg(token, tuning::pyFixed(g.totalVramGb(), 0)), token);
    }
    int target = 0;
    if (!prevToken.isEmpty()) {
        const QString needle = prevToken.trimmed().toLower();
        for (int i = 1; i < m_gpuCombo->count(); ++i)
            if (m_gpuCombo->itemData(i).toString().toLower().contains(needle)) {
                target = i;
                break;
            }
    }
    m_gpuCombo->setCurrentIndex(target);
    m_gpuCombo->blockSignals(false);
}

void MainWindow::onGpuChanged(int index)
{
    const QVariant token = m_gpuCombo->itemData(index);
    settings::setForcedGpu(token.isValid() ? token.toString() : QString());
    log(QStringLiteral("[GPU] pin → %1").arg(token.isValid() ? token.toString() : QStringLiteral("Auto")));
    if (m_currentEntry && m_system)
        updateConfigText(*m_currentEntry, profileFor(*m_currentEntry));
}

QString MainWindow::currentPerformanceTargetName() const
{
    if (m_perfCombo) {
        const QString name = m_perfCombo->currentText().trimmed().toLower();
        if (tuning::listTargetNames().contains(name))
            return name;
    }
    return tuning::kDefaultTargetName;
}

QString MainWindow::currentPerformanceBackend() const
{
    const auto binary = activeLlamaBinary();
    if (!binary || !m_system)
        return {};
    return benchmarkBackendKey(*binary, *m_system, m_forkPath ? fileName(*m_forkPath) : QString());
}

QString MainWindow::currentDrafterProfileKey() const
{
    if (!m_cbDraft || m_cbDraft->currentIndex() < 0)
        return settings::kNoDrafterKey;
    const QVariant d = m_cbDraft->currentData();
    return drafterProfileKey(d.isValid() ? std::optional<QString>(d.toString()) : std::nullopt);
}

QString MainWindow::currentSettingProfileSlot() const
{
    if (!m_settingProfileCombo || m_settingProfileCombo->currentIndex() < 0)
        return settings::kProfileAuto;
    const QString slot = m_settingProfileCombo->currentData().toString();
    return settings::profileSlots().contains(slot) ? slot : settings::kProfileAuto;
}

void MainWindow::refreshSettingProfileSelector()
{
    if (!m_currentEntry) {
        m_settingProfileRow->setEnabled(false);
        return;
    }
    const auto &entry = *m_currentEntry;
    const QString target = currentPerformanceTargetName();
    const QString drafterKey = currentDrafterProfileKey();
    const Json bank = settings::getSettingProfileBank(entry.name, entry.path, target);
    const Json names = bank.is_object() && bank.contains("names") && bank["names"].is_object() ? bank["names"] : Json::object();
    const QString selected =
        settings::getSelectedSettingProfile(entry.name, entry.path, target, drafterKey, currentPerformanceBackend());
    m_settingProfileRefreshing = true;
    m_settingProfileCombo->blockSignals(true);
    auto *model = qobject_cast<QStandardItemModel *>(m_settingProfileCombo->model());
    for (int i = 0; i < m_settingProfileCombo->count(); ++i) {
        const QString slot = m_settingProfileCombo->itemData(i).toString();
        if (settings::customProfileSlots().contains(slot)) {
            const std::string key = slot.toStdString();
            if (names.contains(key))
                m_settingProfileCombo->setItemText(i, QString::fromStdString(py::str(names[key])));
        }
        if (model) {
            if (QStandardItem *item = model->item(i)) {
                const bool available = !settings::isPerformProfileSlot(slot)
                                       || settings::hasSettingProfileSnapshot(entry.name, entry.path, target, slot,
                                                                              drafterKey);
                item->setEnabled(available);
            }
        }
    }
    m_settingProfileCombo->setCurrentIndex(std::max(0, m_settingProfileCombo->findData(selected)));
    m_settingProfileCombo->blockSignals(false);
    m_settingProfileRefreshing = false;
    m_btnRenameSettingProfile->setEnabled(settings::customProfileSlots().contains(currentSettingProfileSlot()));
    m_settingProfileRow->setEnabled(true);
}

void MainWindow::onSettingProfileChanged(int)
{
    if (m_settingProfileRefreshing || !m_currentEntry)
        return;
    if (expertOpen())
        m_expertPanel->flushPendingSave();
    const auto &entry = *m_currentEntry;
    const QString target = currentPerformanceTargetName();
    const QString drafterKey = currentDrafterProfileKey();
    const QString slot = currentSettingProfileSlot();
    if (!settings::setSelectedSettingProfile(entry.name, entry.path, target, slot, drafterKey,
                                             currentPerformanceBackend())) {
        refreshSettingProfileSelector();
        return;
    }
    m_btnRenameSettingProfile->setEnabled(settings::customProfileSlots().contains(slot));
    log(QStringLiteral("[Profile] %1 [%2] %3 → %4.").arg(entry.name, target, drafterKey,
                                                           m_settingProfileCombo->currentText()));
    if (expertOpen() && m_system)
        loadExpertPanel(entry, profileFor(entry));
    else
        refreshConfigPreview();
}

void MainWindow::renameSettingProfile()
{
    const QString slot = currentSettingProfileSlot();
    if (!m_currentEntry || !settings::customProfileSlots().contains(slot))
        return;
    bool ok = false;
    const QString name = QInputDialog::getText(this, QStringLiteral("Rename Custom profile"),
                                               QStringLiteral("Profile name:"), QLineEdit::Normal,
                                               m_settingProfileCombo->currentText(), &ok);
    if (!ok || name.trimmed().isEmpty())
        return;
    if (!settings::renameCustomSettingProfile(m_currentEntry->name, m_currentEntry->path, currentPerformanceTargetName(),
                                              slot, name)) {
        QMessageBox::warning(this, QStringLiteral("Rename profile"),
                             QStringLiteral("The Custom profile name could not be saved."));
        return;
    }
    refreshSettingProfileSelector();
}

tuning::PerformanceTarget MainWindow::resolvePerfTargetForProfile(const profiles::ModelProfile &profile,
                                                                  const QString &performanceTarget) const
{
    const QString gui = performanceTarget.isEmpty() ? currentPerformanceTargetName() : performanceTarget;
    return tuning::resolvePerformanceTarget(gui, profile.performanceTarget);
}

// ---------------------------------------------------------------------------
// Startup, hardware, scan

void MainWindow::startupLoad()
{
    m_profiles = profiles::loadProfiles(m_settingsPath).profiles;
    const int n = int(m_profiles.size());
    log(n ? QStringLiteral("Loaded %1 profile(s) from %2").arg(n).arg(m_settingsPath)
          : QStringLiteral("[Warning] No profiles found in %1").arg(m_settingsPath));
    if (m_forkRoots.isEmpty())
        m_forks = launcher::discoverLlamaForks(resolverContext());
    if (!m_forkRoots.isEmpty()) {
        const QStringList roots = activeLlamaRoots();
        m_forks = scanLlamaRoots(roots);
        populateForkCombo(m_forks, settings::getForkPath());
        if (!m_forks.isEmpty())
            log(QStringLiteral("[Fork] Loaded %1 build(s) from %2 active llama path(s).").arg(m_forks.size()).arg(roots.size()));
        else
            log(QStringLiteral("[Warning] No llama.cpp builds found in active llama paths."));
        startScan();
        startHardwareDetection();
        return;
    }

    std::optional<QString> container = settings::getForkContainerPath();
    const std::optional<QString> active = settings::getForkPath();
    const QString envFork = qEnvironmentVariable("LLAMA_CPP_DIR");
    if (!container && active) {
        const QString parent = QFileInfo(*active).path();
        if (QFileInfo(parent).isDir() && !expandForkContainer(parent).isEmpty()) {
            container = parent;
            log(QStringLiteral("[Fork] Migrating: treating %1 as fork container (siblings found).").arg(parent));
        }
    }
    std::optional<QString> manual;
    QString source;
    if (container) {
        manual = settings::pyResolve(*container);
        source = QStringLiteral("container");
        log(QStringLiteral("[Fork] Loaded persisted container: %1").arg(*manual));
    } else if (active && QFileInfo(*active).isDir()) {
        manual = settings::pyResolve(*active);
        source = QStringLiteral("settings");
        log(QStringLiteral("[Fork] Loaded persisted path: %1").arg(*manual));
    } else if (!envFork.isEmpty() && QFileInfo(envFork).isDir()) {
        manual = settings::pyResolve(envFork);
        source = QStringLiteral("env");
    }
    const QList<launcher::Fork> children = manual ? expandForkContainer(*manual) : QList<launcher::Fork>{};
    const bool envContainsForks = !children.isEmpty();
    m_forkCombo->blockSignals(true);
    m_forkCombo->clear();
    int matched = -1;
    if (manual && !m_forks.isEmpty() && !envContainsForks)
        for (int i = 0; i < m_forks.size(); ++i)
            if (settings::normcase(settings::pyResolve(m_forks[i].second)) == settings::normcase(*manual)) {
                matched = i;
                break;
            }
    const QString srcLabel = source == QLatin1String("settings") ? QStringLiteral("persisted settings")
                                                                 : QStringLiteral("LLAMA_CPP_DIR");
    if (matched >= 0) {
        for (const auto &[name, path] : m_forks)
            m_forkCombo->addItem(name, path);
        m_forkCombo->setCurrentIndex(matched);
        m_forkPath = m_forks[matched].second;
        log(QStringLiteral("[Fork] Restored from %1: %2  →  %3").arg(srcLabel, m_forks[matched].first, *manual));
        applyFork(matched);
    } else if (envContainsForks) {
        m_forkContainer = manual;
        log(QStringLiteral("[Fork] Container '%1' contains %2 fork(s):").arg(fileName(*manual)).arg(children.size()));
        for (const auto &[name, path] : children) {
            log(QStringLiteral("  - %1 → %2").arg(name, path));
            m_forkCombo->addItem(name, path);
        }
        qputenv("LLAMA_CPP_DIR", manual->toLocal8Bit());
        const int idx = launcher::defaultForkIndex(children, active);
        m_forkCombo->setCurrentIndex(idx);
        m_forkPath = children[idx].second;
        applyFork(idx);
    } else if (manual) {
        m_forkCombo->addItem(QString::fromUcs4(U"\U0001F4C1 ") + fileName(*manual), *manual);
        m_forkPath = manual;
        m_forkCombo->setCurrentIndex(0);
        log(QStringLiteral("[Fork] Using manual path from %1: %2").arg(srcLabel, *manual));
    } else if (!m_forks.isEmpty()) {
        for (const auto &[name, path] : m_forks)
            m_forkCombo->addItem(name, path);
        const int idx = launcher::defaultForkIndex(m_forks);
        m_forkCombo->setCurrentIndex(idx);
        m_forkPath = m_forks[idx].second;
        log(QStringLiteral("Found %1 fork(s). Using: %2").arg(m_forks.size()).arg(m_forks[idx].first));
        applyFork(idx);
    } else {
        m_forkCombo->addItem(QStringLiteral("not found"), QVariant());
        m_forkPath.reset();
        log(QStringLiteral("[Warning] No llama.cpp forks found. Set LLAMA_CPP_DIR."));
    }
    m_forkCombo->blockSignals(false);
    refreshForkComboWidth();
    startScan();
    startHardwareDetection();
}

void MainWindow::startHardwareDetection()
{
    log(QString::fromUtf8("Detecting system hardware…"));
    m_hwDetectRunning = true;
    const QString binary = activeLlamaBinary().value_or(QString());
    auto *watcher = new QFutureWatcher<hardware::SystemInfo>(this);
    connect(watcher, &QFutureWatcher<hardware::SystemInfo>::finished, this, [this, watcher] {
        m_hwDetectRunning = false;
        try {
            hwDetectDone(watcher->result(), QString());
        } catch (const std::exception &exc) {
            hwDetectDone(std::nullopt, QString::fromStdString(exc.what()));
        }
        watcher->deleteLater();
    });
    watcher->setFuture(QtConcurrent::run([binary] {
        llama::warmProbeCache(binary); // version and options, so that the window never waits for them
        return hardware::detectSystem(binary);
    }));
}

void MainWindow::hwDetectDone(const std::optional<hardware::SystemInfo> &s, const QString &err)
{
    if (s) {
        m_system = s;
        updateSysinfoLabels(*s);
        log(QStringLiteral("Hardware detected (%1GB RAM, %2GB VRAM, %3 GPU(s)).")
                .arg(tuning::pyFixed(s->totalRamGb, 0), tuning::pyFixed(s->totalVramGb(), 0))
                .arg(s->gpus.size()));
    } else {
        log(QStringLiteral("[Warning] Hardware detection failed: %1").arg(err));
    }
    if (m_currentEntry && m_system)
        showConfig(*m_currentEntry);
}

void MainWindow::sysinfoAsync()
{
    if (m_sysinfoBusy || m_hwDetectRunning || m_closing || benchmarkRunning())
        return;
    m_sysinfoBusy = true;
    const QString binary = activeLlamaBinary().value_or(QString());
    auto *watcher = new QFutureWatcher<std::pair<hardware::SystemInfo, double>>(this);
    connect(watcher, &QFutureWatcher<std::pair<hardware::SystemInfo, double>>::finished, this, [this, watcher] {
        m_sysinfoBusy = false;
        try {
            const auto [s, elapsed] = watcher->result();
            updateSysinfoLabels(s);
            log(QStringLiteral("[SysInfo] Refreshed (%1s)").arg(f1(elapsed)));
        } catch (const std::exception &exc) {
            log(QStringLiteral("[Warning] Sysinfo detection failed: %1").arg(QString::fromStdString(exc.what())));
        }
        watcher->deleteLater();
    });
    watcher->setFuture(QtConcurrent::run([binary] {
        QElapsedTimer t;
        t.start();
        llama::warmProbeCache(binary);
        hardware::SystemInfo s = hardware::detectSystem(binary);
        return std::pair{s, double(t.elapsed()) / 1000.0};
    }));
}

namespace {
QStringList backendSignature(const hardware::SystemInfo &s)
{
    QStringList sig = s.runtimeBackends();
    sig << QStringLiteral("|");
    for (const auto &g : s.gpus)
        sig << g.runtimeBackend.value_or(QString()) + QLatin1Char('/') + g.name;
    return sig;
}
} // namespace

void MainWindow::updateSysinfoLabels(const hardware::SystemInfo &s)
{
    const std::optional<QStringList> prevSig = m_system ? std::optional(backendSignature(*m_system)) : std::nullopt;
    const QStringList newSig = backendSignature(s);
    m_system = s;
    if (s.hasUnifiedMemory()) {
        m_vramLbl->setText(QStringLiteral("Unified: %1 / %2 GB accelerator-addressable")
                               .arg(f1(std::min(s.freeRamGb, s.freeVramGb())), f1(s.totalRamGb)));
        m_ramLbl->setText(QStringLiteral("RAM/VRAM: shared physical pool"));
    } else if (s.totalVramGb() > 0) {
        m_vramLbl->setText(QStringLiteral("VRAM: %1 / %2 GB free").arg(f1(s.freeVramGb()), f1(s.totalVramGb())));
        m_ramLbl->setText(QStringLiteral("RAM: %1 / %2 GB free").arg(f1(s.freeRamGb), f1(s.totalRamGb)));
    } else {
        m_vramLbl->setText(QStringLiteral("VRAM: no GPU"));
        m_ramLbl->setText(QStringLiteral("RAM: %1 / %2 GB free").arg(f1(s.freeRamGb), f1(s.totalRamGb)));
    }
    if (!s.cpuName.isEmpty())
        m_cpuLbl->setText(QStringLiteral("CPU: %1").arg(s.cpuName.size() > 40 ? s.cpuName.left(40) + QStringLiteral("...")
                                                                               : s.cpuName));
    if (!s.gpus.isEmpty()) {
        QStringList parts;
        for (const auto &g : s.gpus) {
            const QString util = g.gpuUtilPercent > 0 ? tuning::pyFixed(g.gpuUtilPercent, 0) + QLatin1Char('%')
                                                      : QString::fromUtf8("—");
            parts << QStringLiteral("%1 (%2)").arg(g.name.size() > 25 ? g.name.left(25) + QStringLiteral("...") : g.name, util);
        }
        QString txt = QStringLiteral("GPU: ") + parts.join(QStringLiteral(", "));
        if (!s.ignoredGpus.isEmpty()) {
            QStringList ign;
            for (const auto &g : s.ignoredGpus) {
                const QString size = g.totalVramMb > 0 ? f1(g.totalVramGb()) + QStringLiteral(" GB") : QStringLiteral("VRAM unknown");
                ign << QStringLiteral("%1 (%2, ignored)").arg(g.name.size() > 20 ? g.name.left(20) + QStringLiteral("...") : g.name, size);
            }
            txt += QString::fromUtf8("  ·  ") + ign.join(QStringLiteral(", "));
        }
        m_gpuLbl->setText(txt);
    } else {
        m_gpuLbl->setText(QStringLiteral("GPU: none"));
    }
    m_sysbar->refreshLayout();
    QStringList names;
    for (const auto &g : s.gpus)
        names << QLatin1Char('\'') + g.name + QLatin1Char('\'');
    log(QStringLiteral("[SysInfo] CPU=%1, VRAM=%2/%3GB, RAM=%4/%5GB, GPU=[%6]")
            .arg(s.cpuName, f1(s.freeVramGb()), f1(s.totalVramGb()), f1(s.freeRamGb), f1(s.totalRamGb),
                 names.join(QStringLiteral(", "))));
    populateGpuCombo(s);
    updateBenchmarkButton();

    if (m_sysinfoRequeue) {
        m_sysinfoRequeue = false;
        QTimer::singleShot(0, this, &MainWindow::sysinfoAsync);
    } else {
        const bool refresh = m_sysinfoRefreshPreviewPending || (prevSig && *prevSig != newSig);
        m_sysinfoRefreshPreviewPending = false;
        if (refresh && m_currentEntry) {
            refreshSettingProfileSelector();
            refreshConfigPreview();
        }
    }
}

QStringList MainWindow::activeModelPaths() const
{
    QStringList roots;
    QSet<QString> seen;
    for (const auto &[path, enabled] : m_modelPaths) {
        if (!enabled)
            continue;
        const QString rp = settings::pyResolve(path);
        const QString key = settings::normcase(rp);
        if (seen.contains(key) || !QFileInfo(rp).isDir())
            continue;
        seen.insert(key);
        roots << rp;
    }
    return roots;
}

QString MainWindow::modelsLabel(const QStringList &paths) const
{
    if (paths.isEmpty())
        return QStringLiteral("no active model paths");
    if (paths.size() == 1)
        return paths.first();
    return QStringLiteral("%1 model paths").arg(paths.size());
}

void MainWindow::startScan()
{
    if (m_scanRunning)
        return;
    m_btnRefresh->setEnabled(false);
    m_btnLaunch->setEnabled(false);
    m_modelList->clear();
    m_modelTree->clear();
    const QStringList roots = activeModelPaths();
    m_lastScanRoots = roots;
    const QString label = modelsLabel(roots);
    m_status->showMessage(QString::fromUtf8("Scanning %1 …").arg(label));
    log(QStringLiteral("Scanning model folders: %1").arg(label));
    for (const QString &r : roots)
        log(QStringLiteral("  - %1").arg(r));
    if (roots.isEmpty()) {
        QStringList configured;
        for (const auto &[p, en] : m_modelPaths)
            configured << QStringLiteral("  - %1 %2").arg(p, en ? QString() : QStringLiteral("(deaktiviert)"));
        QString msg = QString::fromUtf8("Keine aktiven Model-Pfade verfügbar.\n\nAktiviere oder füge Pfade über "
                                        "'\U0001F4C2 Models folder' hinzu.");
        if (!configured.isEmpty())
            msg += QStringLiteral("\n\nKonfiguriert:\n") + configured.join(QLatin1Char('\n'));
        m_configPreview->setPlainText(msg);
        m_status->showMessage(QStringLiteral("No active model folders."));
        m_btnRefresh->setEnabled(true);
        return;
    }
    m_scanRunning = true;
    using Result = std::pair<QList<gguf::ModelEntry>, double>;
    auto *watcher = new QFutureWatcher<Result>(this);
    connect(watcher, &QFutureWatcher<Result>::finished, this, [this, watcher] {
        m_scanRunning = false;
        try {
            const auto [entries, elapsed] = watcher->result();
            onScanDone(entries, elapsed);
        } catch (const std::exception &exc) {
            m_btnRefresh->setEnabled(true);
            log(QStringLiteral("[Error] Scan failed: %1").arg(QString::fromStdString(exc.what())));
            m_status->showMessage(QStringLiteral("Scan error: %1").arg(QString::fromStdString(exc.what())));
        }
        watcher->deleteLater();
    });
    watcher->setFuture(QtConcurrent::run([roots] {
        QElapsedTimer t;
        t.start();
        gguf::MetadataCache::instance().resetForTests(); // fresh per-scan statistics
        QList<gguf::ModelEntry> all;
        for (const QString &r : roots)
            all << gguf::scanModels(r);
        gguf::MetadataCache::instance().flush();
        return Result{all, double(t.elapsed()) / 1000.0};
    }));
}

void MainWindow::onScanDone(const QList<gguf::ModelEntry> &entries, double elapsed)
{
    m_allEntries = entries;
    refreshControlApiCatalogue();
    m_btnRefresh->setEnabled(true);
    if (entries.isEmpty()) {
        QStringList lines;
        for (const QString &p : m_lastScanRoots)
            lines << QStringLiteral("  ") + p;
        m_configPreview->setPlainText(QStringLiteral("No *.gguf files found in active folders:\n") + lines.join(QLatin1Char('\n')));
        m_status->showMessage(QStringLiteral("No models found."));
        log(QStringLiteral("No models found in active folders."));
        return;
    }
    populateList(entries);
    enableLaunchWhenIdle();
    const auto stats = gguf::MetadataCache::instance().stats();
    m_status->showMessage(QStringLiteral("%1 model(s) loaded from %2 folder(s) in %3s.")
                              .arg(entries.size())
                              .arg(m_lastScanRoots.size())
                              .arg(f1(elapsed)));
    log(QStringLiteral("Found %1 model(s) from %2 active folder(s) in %3s (metadata cache %4 hit(s), %5 miss(es), up to %6 "
                       "worker(s)).")
            .arg(entries.size())
            .arg(m_lastScanRoots.size())
            .arg(fixedN(elapsed, 2))
            .arg(stats.hits)
            .arg(stats.misses)
            .arg(std::max(1, stats.workers)));
}

void MainWindow::browseModels()
{
    PathListDialog dlg(this, gui::tr(QStringLiteral("Manage model paths")), m_modelPaths, gui::tr(QStringLiteral("Select a model folder")));
    if (dlg.exec() != QDialog::Accepted)
        return;
    m_modelPaths = dlg.paths();
    std::optional<QString> first;
    for (const auto &[p, en] : m_modelPaths)
        if (en) {
            first = p;
            break;
        }
    if (!first && !m_modelPaths.isEmpty())
        first = m_modelPaths.first().first;
    if (first)
        m_modelsPath = *first;
    settings::setModelPaths(m_modelPaths);
    log(QStringLiteral("[Models] Saved %1 path(s), %2 active.").arg(m_modelPaths.size()).arg(activeModelPaths().size()));
    startScan();
}

// ---------------------------------------------------------------------------
// Model views

std::optional<gguf::ModelEntry> MainWindow::entryFromItem(QListWidgetItem *item)
{
    if (!item)
        return std::nullopt;
    const QVariant v = item->data(Qt::UserRole);
    return v.isValid() ? std::optional<gguf::ModelEntry>(v.value<gguf::ModelEntry>()) : std::nullopt;
}

std::optional<gguf::ModelEntry> MainWindow::entryFromItem(QTreeWidgetItem *item)
{
    if (!item)
        return std::nullopt;
    const QVariant v = item->data(0, Qt::UserRole);
    return v.isValid() ? std::optional<gguf::ModelEntry>(v.value<gguf::ModelEntry>()) : std::nullopt;
}

std::optional<QString> MainWindow::selectedModelPath() const
{
    const auto e = m_modelViewMode == QLatin1String("tree") ? entryFromItem(m_modelTree->currentItem())
                                                            : entryFromItem(m_modelList->currentItem());
    if (e)
        return e->path;
    if (m_currentEntry)
        return m_currentEntry->path;
    return std::nullopt;
}

void MainWindow::setModelView(const QString &mode, bool persist, bool repopulate)
{
    const QString normalized = mode == QLatin1String("tree") ? QStringLiteral("tree") : QStringLiteral("list");
    const std::optional<QString> selected = repopulate ? selectedModelPath() : std::nullopt;
    m_modelViewMode = normalized;
    m_modelViewStack->setCurrentIndex(normalized == QLatin1String("tree") ? 1 : 0);
    m_btnListView->setChecked(normalized == QLatin1String("list"));
    m_btnTreeView->setChecked(normalized == QLatin1String("tree"));
    if (persist)
        settings::setModelViewMode(normalized);
    if (selected)
        selectModelPath(*selected, normalized == QLatin1String("tree"));
}

void MainWindow::rememberTreeExpansion(QTreeWidgetItem *item, bool expanded)
{
    const QString key = item->data(0, kTreePathRole).toString();
    if (key.isEmpty())
        return;
    bool changed = false;
    if (expanded && m_treeCollapsedPaths.contains(key)) {
        m_treeCollapsedPaths.remove(key);
        changed = true;
    } else if (!expanded && !m_treeCollapsedPaths.contains(key)) {
        m_treeCollapsedPaths.insert(key);
        changed = true;
    }
    if (changed)
        settings::setModelTreeCollapsedPaths(m_treeCollapsedPaths);
}

void MainWindow::onTreeExpansionChanged(QTreeWidgetItem *item, bool expanded)
{
    rememberTreeExpansion(item, expanded);
    if (m_treeManualToggle)
        return;
    m_treeNativeToggleItem = item;
    QTimer::singleShot(0, this, [this, item] {
        if (m_treeNativeToggleItem == item)
            m_treeNativeToggleItem = nullptr;
    });
}

void MainWindow::onTreeItemClicked(QTreeWidgetItem *item)
{
    if (entryFromItem(item))
        return;
    if (item->data(0, kTreePathRole).toString().isEmpty())
        return;
    if (m_treeNativeToggleItem == item) {
        m_treeNativeToggleItem = nullptr;
        return;
    }
    m_treeManualToggle = true;
    item->setExpanded(!item->isExpanded());
    m_treeManualToggle = false;
}

QTreeWidgetItem *MainWindow::addTreeModelItem(QTreeWidgetItem *parent, const gguf::ModelEntry &entry)
{
    auto *item = parent ? new QTreeWidgetItem(parent, {modelDisplayText(entry)})
                        : new QTreeWidgetItem(m_modelTree, {modelDisplayText(entry)});
    const bool favorite = m_favoriteModels.contains(settings::favoriteModelKey(entry.path));
    item->setData(0, Qt::UserRole, QVariant::fromValue(entry));
    item->setData(0, kFavoriteRole, favorite);
    item->setToolTip(0, modelTooltip(entry, favorite, [this](const QString &s) { return m_language->translate(s); }));
    return item;
}

QTreeWidgetItem *MainWindow::populateTree(const QList<gguf::ModelEntry> &entries, const std::optional<QString> &selected,
                                          bool filtering)
{
    QTreeWidgetItem *selectedItem = nullptr;
    QList<gguf::ModelEntry> favorites;
    for (const auto &e : entries)
        if (m_favoriteModels.contains(settings::favoriteModelKey(e.path)))
            favorites << e;
    auto *favRoot = new QTreeWidgetItem(
        m_modelTree, {QStringLiteral("%1 (%2)").arg(m_language->translate(QString::fromUtf8("★ Favourites"))).arg(favorites.size())});
    favRoot->setData(0, kTreePathRole, QStringLiteral("favorites"));
    QFont bold = favRoot->font(0);
    bold.setBold(true);
    favRoot->setFont(0, bold);
    favRoot->setToolTip(0, m_language->translate(QStringLiteral("Favourite models stay directly reachable here regardless "
                                                                 "of their folder location.")));
    for (const auto &e : sortModelEntries(favorites, m_favoriteModels)) {
        QTreeWidgetItem *it = addTreeModelItem(favRoot, e);
        if (selected && e.path == *selected)
            selectedItem = it;
    }
    favRoot->setExpanded(filtering || !m_treeCollapsedPaths.contains(QStringLiteral("favorites")));

    const QStringList roots = m_lastScanRoots.isEmpty() ? activeModelPaths() : m_lastScanRoots;
    QList<std::pair<QStringList, gguf::ModelEntry>> ordered;
    for (const auto &e : entries)
        ordered.append({modelFolderParts(e, roots), e});
    std::stable_sort(ordered.begin(), ordered.end(), [](const auto &a, const auto &b) {
        QStringList fa, fb;
        for (const QString &p : a.first)
            fa << p.toCaseFolded();
        for (const QString &p : b.first)
            fb << p.toCaseFolded();
        if (fa != fb)
            return std::lexicographical_compare(fa.begin(), fa.end(), fb.begin(), fb.end());
        return a.second.name.toCaseFolded() < b.second.name.toCaseFolded();
    });
    QMap<QString, QTreeWidgetItem *> folderItems;
    for (const auto &[parts, e] : ordered) {
        QTreeWidgetItem *parent = nullptr;
        QStringList cumulative;
        for (const QString &folder : parts) {
            cumulative << folder;
            const QString key = cumulative.join(QChar(0x1f));
            QTreeWidgetItem *folderItem = folderItems.value(key, nullptr);
            if (!folderItem) {
                folderItem = parent ? new QTreeWidgetItem(parent, {folder}) : new QTreeWidgetItem(m_modelTree, {folder});
                const QString stateKey = QStringLiteral("folder:") + key;
                folderItem->setData(0, kTreePathRole, stateKey);
                folderItem->setIcon(0, style()->standardIcon(QStyle::SP_DirIcon));
                folderItem->setToolTip(0, QDir::toNativeSeparators(QFileInfo(e.path).path()));
                folderItem->setExpanded(filtering || !m_treeCollapsedPaths.contains(stateKey));
                folderItems.insert(key, folderItem);
            }
            parent = folderItem;
        }
        QTreeWidgetItem *it = addTreeModelItem(parent, e);
        if (!selectedItem && selected && e.path == *selected)
            selectedItem = it;
    }
    return selectedItem;
}

void MainWindow::selectModelPath(const QString &path, bool tree)
{
    if (!tree) {
        for (int row = 0; row < m_modelList->count(); ++row) {
            const auto e = entryFromItem(m_modelList->item(row));
            if (e && e->path == path) {
                m_modelList->setCurrentItem(m_modelList->item(row));
                return;
            }
        }
        return;
    }
    std::function<QTreeWidgetItem *(QTreeWidgetItem *)> visit = [&](QTreeWidgetItem *p) -> QTreeWidgetItem * {
        const auto e = entryFromItem(p);
        if (e && e->path == path)
            return p;
        for (int i = 0; i < p->childCount(); ++i)
            if (QTreeWidgetItem *f = visit(p->child(i)))
                return f;
        return nullptr;
    };
    for (int i = 0; i < m_modelTree->topLevelItemCount(); ++i)
        if (QTreeWidgetItem *f = visit(m_modelTree->topLevelItem(i))) {
            m_modelTree->setCurrentItem(f);
            return;
        }
}

void MainWindow::populateList(const QList<gguf::ModelEntry> &entries)
{
    const std::optional<QString> selected = selectedModelPath();
    const bool filtering = !m_search->text().trimmed().isEmpty();
    m_modelList->blockSignals(true);
    m_modelTree->blockSignals(true);
    m_modelList->clear();
    QListWidgetItem *selectedListItem = nullptr;
    for (const auto &e : sortModelEntries(entries, m_favoriteModels)) {
        auto *item = new QListWidgetItem(modelDisplayText(e));
        const bool favorite = m_favoriteModels.contains(settings::favoriteModelKey(e.path));
        item->setData(Qt::UserRole, QVariant::fromValue(e));
        item->setData(kFavoriteRole, favorite);
        item->setToolTip(modelTooltip(e, favorite, [this](const QString &s) { return m_language->translate(s); }));
        m_modelList->addItem(item);
        if (selected && e.path == *selected)
            selectedListItem = item;
    }
    if (selectedListItem)
        m_modelList->setCurrentItem(selectedListItem);
    m_modelTree->clear();
    if (QTreeWidgetItem *t = populateTree(entries, selected, filtering))
        m_modelTree->setCurrentItem(t);
    m_modelList->blockSignals(false);
    m_modelTree->blockSignals(false);
}

void MainWindow::setModelFavorite(const gguf::ModelEntry &entry, bool favorite)
{
    const QString key = settings::favoriteModelKey(entry.path);
    if (favorite)
        m_favoriteModels.insert(key);
    else
        m_favoriteModels.remove(key);
    settings::setModelFavorite(entry.path, favorite);
    if (m_favoriteRefreshPending)
        return;
    m_favoriteRefreshPending = true;
    QTimer::singleShot(0, this, [this] {
        m_favoriteRefreshPending = false;
        applyFilter(m_search->text());
    });
}

void MainWindow::applyFilter(const QString &text)
{
    const QString q = text.trimmed().toCaseFolded();
    if (q.isEmpty()) {
        populateList(m_allEntries);
        return;
    }
    QList<gguf::ModelEntry> filtered;
    for (const auto &e : m_allEntries)
        if (e.name.toCaseFolded().contains(q) || QDir::toNativeSeparators(QFileInfo(e.path).path()).toCaseFolded().contains(q))
            filtered << e;
    populateList(filtered);
}

void MainWindow::showModelContextMenu(const QPoint &pos, bool tree)
{
    std::optional<gguf::ModelEntry> entry;
    QWidget *viewport = nullptr;
    if (tree) {
        QTreeWidgetItem *item = m_modelTree->itemAt(pos);
        entry = entryFromItem(item);
        if (!item || !entry)
            return;
        m_modelTree->setCurrentItem(item);
        viewport = m_modelTree->viewport();
    } else {
        QListWidgetItem *item = m_modelList->itemAt(pos);
        entry = entryFromItem(item);
        if (!item || !entry)
            return;
        m_modelList->setCurrentItem(item);
        viewport = m_modelList->viewport();
    }
    QMenu menu(viewport);
    QAction *openFolder = menu.addAction(m_language->translate(QString::fromUcs4(U"\U0001F4C2 Open GGUF folder")));
    menu.addSeparator();
    QAction *copyExpert = menu.addAction(m_language->translate(QString::fromUcs4(U"\U0001F4CB Copy Expert settings")));
    QAction *pasteExpert = menu.addAction(m_language->translate(QString::fromUcs4(U"\U0001F4CC Paste Expert settings")));
    pasteExpert->setEnabled(m_expertClipboard.has_value());
    if (m_expertClipboard) {
        const QString sourceName = m_expertClipboard->contains("source_model")
                                       ? QString::fromStdString(py::str((*m_expertClipboard)["source_model"]))
                                       : QStringLiteral("model");
        const QString sourceTarget = m_expertClipboard->contains("performance_target")
                                         ? QString::fromStdString(py::str((*m_expertClipboard)["performance_target"]))
                                         : QString();
        pasteExpert->setToolTip(QStringLiteral("%1 [%2] → %3 [%2]").arg(sourceName, sourceTarget, entry->name));
    }
    QAction *chosen = menu.exec(viewport->mapToGlobal(pos));
    if (chosen == copyExpert) {
        copyExpertSettings(*entry);
        return;
    }
    if (chosen == pasteExpert) {
        pasteExpertSettings(*entry);
        return;
    }
    if (chosen != openFolder)
        return;
    const QString folder = QFileInfo(entry->path).path();
    if (!QFileInfo(folder).isDir() || !openLocalFolder(folder))
        QMessageBox::warning(this, gui::tr(QStringLiteral("Could not open folder")),
                             QStringLiteral("%1\n%2").arg(gui::tr(QStringLiteral("The GGUF folder could not be opened:")),
                                                          QDir::toNativeSeparators(folder)));
}

// ---------------------------------------------------------------------------
// Selection / preview

profiles::ModelProfile MainWindow::profileFor(const gguf::ModelEntry &entry) const
{
    return profiles::matchProfile(entry.name, m_profiles, entry.architecture());
}

void MainWindow::onSelectionChanged(const std::optional<gguf::ModelEntry> &entry)
{
    if (entry)
        showConfig(*entry);
    updateBenchmarkButton();
}

void MainWindow::showConfig(const gguf::ModelEntry &entryIn)
{
    if (!m_system) {
        m_currentEntry = entryIn;
        m_btnDiagnose->setEnabled(true);
        m_configPreview->setPlainText(gui::tr(QString::fromUtf8("Hardware detection is still running…")) + QStringLiteral("\n\n")
                                      + gui::tr(QStringLiteral("Please wait until the system information has been loaded."))
                                      + QLatin1Char('\n') + gui::tr(QStringLiteral("The configuration is updated automatically.")));
        return;
    }
    if (expertOpen()) {
        if (m_currentEntry && m_currentEntry->path != entryIn.path)
            m_expertPanel->flushPendingSave();
        m_configStack->setCurrentIndex(0);
        m_btnExpertRow->setVisible(true);
    }
    m_currentEntry = entryIn;
    if (const auto preferred = settings::getModelPerformanceTarget(entryIn.path, currentPerformanceBackend())) {
        const int idx = m_perfCombo->findText(*preferred);
        if (idx >= 0 && m_perfCombo->currentIndex() != idx) {
            m_perfCombo->blockSignals(true);
            m_perfCombo->setCurrentIndex(idx);
            m_perfCombo->blockSignals(false);
            settings::setPerformanceTarget(*preferred);
            log(QStringLiteral("[Perf] Restored %1's preferred/fastest mode: %2").arg(entryIn.name, *preferred));
        }
    }
    m_currentDraft = findDraftModel(*m_currentEntry);
    m_btnDiagnose->setEnabled(true);
    updateCheckboxes(*m_currentEntry);
    applySavedLoras(*m_currentEntry);
    m_lblLora->setText(gguf::loraSummaryText(*m_currentEntry));
    startEngramScan();
    refreshSettingProfileSelector();
    const auto profile = profileFor(*m_currentEntry);
    autoSelectFork(profile);
    if (!m_deferControlPreview)
        updateConfigText(*m_currentEntry, profile);
    enableLaunchWhenIdle();
}

void MainWindow::updateCheckboxes(gguf::ModelEntry &entry)
{
    Json ov = settings::getModelOverrides(entry.name);
    if (!ov.is_object())
        ov = Json::object();
    for (auto it = m_optionOverrides.value(entry.name).cbegin(); it != m_optionOverrides.value(entry.name).cend(); ++it)
        ov[it.key().toStdString()] = it.value();
    populateDraftCombo(entry, ov);
    populateMmprojCombo(entry, ov);
    auto flag = [&](const char *k, bool dflt) { return ov.contains(k) ? py::truthy(ov[k]) : dflt; };

    const bool mmprojCpuEnabled = visionEnabled();
    m_chkMmprojCpu->blockSignals(true);
    m_chkMmprojCpu->setEnabled(mmprojCpuEnabled);
    m_chkMmprojCpu->setChecked(mmprojCpuEnabled && flag("mmproj_cpu", false));
    m_chkMmprojCpu->blockSignals(false);

    const bool hasThinking = entry.supportsThinking();
    m_chkThinking->blockSignals(true);
    m_chkThinking->setEnabled(hasThinking);
    m_chkThinking->setChecked(hasThinking && flag("thinking", hasThinking));
    m_chkThinking->blockSignals(false);

    m_chkNgram->blockSignals(true);
    m_chkNgram->setEnabled(true);
    m_chkNgram->setChecked(flag("ngram", true));
    m_chkNgram->blockSignals(false);

    const bool pc = flag("prompt_cache", true);
    m_chkPromptCache->blockSignals(true);
    m_chkPromptCache->setEnabled(true);
    m_chkPromptCache->setChecked(pc);
    m_chkPromptCache->setText(QStringLiteral("Prompt caching (host RAM, -cram)"));
    m_chkPromptCache->blockSignals(false);
    m_spPromptCacheMib->setEnabled(pc);

    updateOcrButton(entry);
}

bool MainWindow::visionEnabled() const
{
    return !m_cbMmproj->currentData().toString().isEmpty() && m_currentEntry && m_currentEntry->mmproj.has_value();
}

bool MainWindow::draftEnabled() const
{
    return !m_cbDraft->currentData().toString().isEmpty();
}

void MainWindow::populateMmprojCombo(gguf::ModelEntry &entry, const Json &ov)
{
    const QString warn = QString::fromUtf8("⚠ ");
    const std::optional<QString> autoPick = entry.mmproj;
    m_cbMmproj->blockSignals(true);
    m_cbMmproj->clear();
    m_cbMmproj->addItem(QString::fromUtf8("— no mmproj —"), QString());
    const std::optional<QString> remembered = settings::getMmprojSelection(entry.name);
    int chosen = 0;
    const bool deliberateNone = remembered == settings::kMmprojNoneSentinel
                                || (!remembered && ov.contains("vision") && ov["vision"].is_boolean() && !ov["vision"].get<bool>());
    for (const QString &c : entry.folderMmprojs) {
        const bool compatible = gguf::naming::isMmprojCompatible(entry.path, c, &entry.metadata);
        const QFileInfo fi(c);
        const QString size = fi.exists() ? f1(double(fi.size()) / (1024.0 * 1024.0 * 1024.0)) + QStringLiteral(" GB")
                                         : QStringLiteral("size unavailable");
        QString label = QStringLiteral("%1   (%2)").arg(fi.fileName(), size);
        if (autoPick && c == *autoPick)
            label += QStringLiteral("   (auto)");
        if (!compatible)
            label = warn + label;
        m_cbMmproj->addItem(label, c);
        if (remembered && !remembered->isEmpty() && !deliberateNone && fi.fileName() == *remembered)
            chosen = m_cbMmproj->count() - 1;
    }
    if ((!remembered || remembered->isEmpty()) && !deliberateNone && autoPick)
        for (int i = 1; i < m_cbMmproj->count(); ++i)
            if (m_cbMmproj->itemData(i).toString() == *autoPick) {
                chosen = i;
                break;
            }
    m_cbMmproj->setCurrentIndex(chosen);
    const QString sel = m_cbMmproj->itemData(chosen).toString();
    entry.mmproj = sel.isEmpty() ? std::nullopt : std::optional<QString>(sel);
    m_mmprojRow->setVisible(true);
    m_cbMmproj->blockSignals(false);
}

void MainWindow::populateDraftCombo(gguf::ModelEntry &entry, const Json &ov)
{
    const QString warn = QString::fromUtf8("⚠ ");
    const std::optional<QString> autoPick = entry.draft;
    const bool hasEmbedded = entry.hasEmbeddedMtp();
    m_cbDraft->blockSignals(true);
    m_cbDraft->clear();
    m_cbDraft->addItem(QString::fromUtf8("— no draft —"), QString());
    if (hasEmbedded)
        m_cbDraft->addItem(QStringLiteral("MTP (embedded in GGUF)"), settings::kDraftEmbeddedSentinel);
    const std::optional<QString> remembered = settings::getDraftSelection(entry.name);
    const bool deliberateNone = remembered == settings::kDraftNoneSentinel
                                || (!remembered && ov.contains("draft") && ov["draft"].is_boolean() && !ov["draft"].get<bool>());
    int chosen = 0;
    if (remembered == settings::kDraftEmbeddedSentinel && hasEmbedded)
        chosen = 1;
    static const QRegularExpression dsparkRe(QStringLiteral("(?:^|[-_.])dspark(?:[-_.]|$)"),
                                             QRegularExpression::CaseInsensitiveOption);
    for (const QString &c : entry.folderDrafts) {
        const Json md = gguf::MetadataCache::instance().read(c);
        const bool compatible = gguf::naming::isDraftCompatible(entry.path, c, &md);
        const QString arch = md.contains("general.architecture")
                                 ? QString::fromStdString(py::strOrEmpty(md["general.architecture"])).toLower().trimmed()
                                 : QString();
        const QFileInfo fi(c);
        QString kind;
        // 5.7.2: after a complete tensor scan only markov_w1.weight counts, not the file name.
        const bool dsparkFound = md.contains("__dspark_scan__") && md["__dspark_scan__"] == "found";
        const bool scanComplete = md.contains("__tensor_scan_complete__") && py::truthy(md["__tensor_scan_complete__"]);
        const bool isDspark = arch == QLatin1String("dspark")
                              || (arch == QLatin1String("dflash")
                                  && (scanComplete ? dsparkFound
                                                   : (dsparkFound || dsparkRe.match(fi.fileName()).hasMatch())));
        if (isDspark)
            kind = QStringLiteral("  [DSpark]");
        else if (arch == QLatin1String("dflash"))
            kind = QStringLiteral("  [DFlash]");
        else if (arch == QLatin1String("eagle3"))
            kind = QStringLiteral("  [EAGLE-3]");
        else if (arch.endsWith(QLatin1String("-assistant")) || arch.endsWith(QLatin1String("_assistant")))
            kind = QStringLiteral("  [MTP]");
        const QString size = fi.exists() ? f1(double(fi.size()) / (1024.0 * 1024.0 * 1024.0)) + QStringLiteral(" GB")
                                         : QStringLiteral("size unavailable");
        QString label = QStringLiteral("%1%2   (%3)").arg(fi.fileName(), kind, size);
        if (autoPick && c == *autoPick)
            label += QStringLiteral("  (auto)");
        if (!compatible)
            label = warn + label;
        m_cbDraft->addItem(label, c);
        if (remembered && !remembered->isEmpty() && *remembered != settings::kDraftNoneSentinel
            && *remembered != settings::kDraftEmbeddedSentinel && fi.fileName() == *remembered)
            chosen = m_cbDraft->count() - 1;
    }
    const bool profileAutoDraft = profileFor(entry).autoDraft;
    if ((!remembered || remembered->isEmpty()) && !deliberateNone) {
        if (autoPick && !profileAutoDraft) {
        } else if (autoPick) {
            for (int i = 0; i < m_cbDraft->count(); ++i)
                if (m_cbDraft->itemData(i).toString() == *autoPick) {
                    chosen = i;
                    break;
                }
        } else if (hasEmbedded) {
            chosen = 1;
        }
    }
    m_cbDraft->setCurrentIndex(chosen);
    m_draftRow->setVisible(true);
    m_cbDraft->blockSignals(false);
    applyDraftSelection(entry, m_cbDraft->itemData(chosen).toString());
}

void MainWindow::applyDraftSelection(const gguf::ModelEntry &entry, const QString &selection)
{
    if (!selection.isEmpty() && selection != settings::kDraftEmbeddedSentinel)
        m_currentDraft = makeDraftEntry(selection, entry.group);
    else
        m_currentDraft.reset();
}

void MainWindow::recordOverride(const QString &key, bool checked)
{
    if (!m_currentEntry)
        return;
    m_optionOverrides[m_currentEntry->name][key] = checked;
    settings::setModelOverride(m_currentEntry->name, key, checked);
}

void MainWindow::onMmprojChanged(int index)
{
    if (!m_currentEntry || index < 0)
        return;
    const QString path = m_cbMmproj->itemData(index).toString();
    m_currentEntry->mmproj = path.isEmpty() ? std::nullopt : std::optional<QString>(path);
    settings::setMmprojSelection(m_currentEntry->name, path.isEmpty() ? settings::kMmprojNoneSentinel : fileName(path));
    updateCheckboxes(*m_currentEntry);
    refreshConfigPreview();
    refreshControlApiCatalogue();
}

void MainWindow::onDraftComboChanged(int index)
{
    if (!m_currentEntry || index < 0)
        return;
    const QString s = m_cbDraft->itemData(index).toString();
    QString selection;
    if (s.isEmpty())
        selection = settings::kDraftNoneSentinel;
    else if (s == settings::kDraftEmbeddedSentinel)
        selection = settings::kDraftEmbeddedSentinel;
    else
        selection = fileName(s);
    settings::setDraftSelection(m_currentEntry->name, selection);
    if (!s.isEmpty() && s != settings::kDraftEmbeddedSentinel) {
        const Json md = gguf::MetadataCache::instance().read(s);
        if (!gguf::naming::isDraftCompatible(m_currentEntry->path, s, &md))
            log(QString::fromUtf8("[Warning] Draft '%1' looks incompatible with '%2' (different model/architecture). "
                                  "Launching anyway — speculative decoding may fail or be slow.")
                    .arg(fileName(s), m_currentEntry->name));
    }
    applyDraftSelection(*m_currentEntry, s);
    updateCheckboxes(*m_currentEntry);
    refreshSettingProfileSelector();
    refreshConfigPreview();
}

void MainWindow::refreshConfigPreview()
{
    if (m_currentEntry && m_system)
        updateConfigText(*m_currentEntry, profileFor(*m_currentEntry));
}

tuning::ComputeArgs MainWindow::autoComputeArgs(const gguf::ModelEntry &entry, const profiles::ModelProfile &profile,
                                                const Json &forceOverrides, const QString &performanceTarget) const
{
    const bool useVision = visionEnabled();
    const bool useDraft = draftEnabled();
    tuning::ComputeArgs a;
    a.model = entry;
    if (!useVision)
        a.model.mmproj.reset();
    a.system = *m_system;
    a.profile = profile;
    if (useDraft && m_currentDraft)
        a.draftModel = m_currentDraft;
    a.forceMlock = false;
    a.perfTarget = resolvePerfTargetForProfile(profile, performanceTarget);
    a.mode = currentMode();
    a.noMmprojOffload = m_chkMmprojCpu->isChecked() && m_chkMmprojCpu->isEnabled();
    a.promptCacheRamMib = m_chkPromptCache->isChecked() && m_chkPromptCache->isEnabled() ? m_spPromptCacheMib->value() : 0;
    const Json gp = settings::getGpuPriorities();
    if (gp.is_object())
        for (auto it = gp.begin(); it != gp.end(); ++it)
            a.gpuPriorities.append({QString::fromStdString(it.key()), py::toInt(it.value()).value_or(1)});
    a.forceGpu = settings::getForcedGpu().value_or(QString());
    const QString runtimeBinary = profile.serverBinary && !profile.serverBinary->isEmpty()
                                      ? launcher::resolveServerBinary(*profile.serverBinary, resolverContext())
                                      : activeLlamaBinary().value_or(QString());
    a.moeRuntime = tuning::probeMoeStreamingRuntime(runtimeBinary, a.model, a.system);
    a.runtimeBuild = tuning::recurrentReplayRuntimeBuild(runtimeBinary, a.model);
    applyForceOverrides(a, forceOverrides);
    return a;
}

std::optional<tuning::TunedConfig> MainWindow::buildAutoConfig(const gguf::ModelEntry &entry,
                                                               const profiles::ModelProfile &profile,
                                                               const Json &forceOverrides, const QString &performanceTarget)
{
    if (!m_system)
        return std::nullopt;
    const tuning::ComputeArgs a = autoComputeArgs(entry, profile, forceOverrides, performanceTarget);
    m_configError.clear();
    try {
        return tuning::computeConfig(a);
    } catch (const std::exception &exc) {
        m_configError = QString::fromStdString(exc.what());
        log(QStringLiteral("[Warning] compute_config failed: %1").arg(m_configError));
        return std::nullopt;
    }
}

// compute_config(**force_overrides): the Expert pin keyword arguments.
void MainWindow::applyForceOverrides(tuning::ComputeArgs &a, const Json &forceOverrides)
{
    if (forceOverrides.is_object()) {
        auto optI = [&](const char *k) -> std::optional<long long> {
            if (!forceOverrides.contains(k) || forceOverrides[k].is_null())
                return std::nullopt;
            return py::toInt(forceOverrides[k]);
        };
        auto optB = [&](const char *k) -> std::optional<bool> {
            if (!forceOverrides.contains(k) || forceOverrides[k].is_null())
                return std::nullopt;
            return py::truthy(forceOverrides[k]);
        };
        auto optS = [&](const char *k) -> QString {
            if (!forceOverrides.contains(k) || forceOverrides[k].is_null())
                return {};
            return QString::fromStdString(py::str(forceOverrides[k]));
        };
        if (forceOverrides.contains("user_ctx"))
            a.userCtx = optI("user_ctx");
        a.turboKv = optB("turbo_kv").value_or(false);
        a.forceCacheK = optS("force_cache_k");
        a.forceCacheV = optS("force_cache_v");
        a.forceFlashAttn = optB("force_flash_attn");
        a.forceNgl = optI("force_ngl");
        a.forceNCpuMoe = optI("force_n_cpu_moe");
        if (const QString moeMode = optS("moe_cache_mode"); moeMode == QLatin1String("manual") || moeMode == QLatin1String("off")
                                                              || tuning::isNativeMoeMode(moeMode))
            a.moeRuntime.reset(); // the user or llama.cpp sizes the cache: no streaming plan
        a.forceNParallel = optI("force_n_parallel");
        if (const QString kvu = optS("kv_unified").trimmed().toLower(); !kvu.isEmpty())
            a.kvUnified = kvu;
        a.forceDraftNMax = optI("force_draft_n_max");
        a.forceRopeScale = optB("force_rope_scale");
        // 5.7.3 override pins
        a.forceExpertUsedCount = optI("force_expert_used_count");
        a.forceIndexerTopK = optI("force_indexer_top_k");
        if (forceOverrides.contains("force_yarn_attn_factor") && !forceOverrides["force_yarn_attn_factor"].is_null())
            a.forceYarnAttnFactor = py::toFloat(forceOverrides["force_yarn_attn_factor"]);
    }
}

std::optional<tuning::TunedConfig> MainWindow::effectiveConfig(const gguf::ModelEntry &entry,
                                                               const profiles::ModelProfile &profile,
                                                               const QString &performanceTarget)
{
    const QString target = performanceTarget.isEmpty() ? currentPerformanceTargetName() : performanceTarget;
    const auto base = buildAutoConfig(entry, profile, Json::object(), target);
    if (!base)
        return std::nullopt;
    const auto override = settings::getSettingProfileSnapshot(entry.name, entry.path, target, currentSettingProfileSlot(),
                                                              currentDrafterProfileKey());
    if (!override || !py::truthy(*override))
        return base;
    // Confirmed by the advanced optimization: exactly the measured values. The
    // launch checks build, files and hardware.
    if (const Json *optimized = py::get(*override, "optimizer"); optimized != nullptr && optimized->is_object())
        if (const Json *config = py::get(*optimized, "config"); config != nullptr && config->is_object())
            return tuning::opt::relaunchConfigFromJson(*config);
    if (!measuredSnapshotMatchesEnvironment(*override, *base)) {
        log(QStringLiteral("[Performance] Ignoring stale measured profile for %1 [%2]; binary/backend/search environment "
                           "changed.")
                .arg(entry.name, target));
        return base;
    }
    const Json vals = override->contains("values") && py::truthy((*override)["values"]) ? (*override)["values"] : Json::object();
    try {
        if (override->contains("mode") && (*override)["mode"] == "manual" && py::truthy(vals))
            return tuning::expertCfgFromValues(*base, vals);
        const Json pins = tuning::expertCascadingPins(*override);
        auto cascaded = buildAutoConfig(entry, profile, pins, target);
        tuning::TunedConfig cfg = cascaded ? *cascaded : *base;
        if (py::truthy(vals))
            tuning::replayExpertSnapshot(cfg, *override);
        return cfg;
    } catch (const std::exception &exc) {
        log(QStringLiteral("[Warning] Saved Expert override for %1 invalid (%2); falling back to Auto.")
                .arg(entry.name, QString::fromStdString(exc.what())));
        return base;
    }
}

void MainWindow::updateConfigText(const gguf::ModelEntry &entry, const profiles::ModelProfile &profile)
{
    const auto eff = effectiveConfig(entry, profile);
    if (!eff) {
        m_memoryBar->clearDisplay();
        m_configPreview->setPlainText(
            QStringLiteral("Model: %1\nNo safe automatic configuration.\n").arg(entry.name)
            + (m_configError.isEmpty() ? QStringLiteral("Insufficient memory or hardware information.") : m_configError));
        return;
    }
    renderCfgToPreview(entry, profile, *eff);
    if (expertOpen()) {
        m_expertPanel->flushPendingSave();
        loadExpertPanel(entry, profile);
    }
}

void MainWindow::renderCfgToPreview(const gguf::ModelEntry &entry, const profiles::ModelProfile &profile,
                                    const tuning::TunedConfig &cfg)
{
    const hardware::SystemInfo &sys = *m_system;
    const bool useVision = visionEnabled() && !cfg.memoryDisableVision;
    const bool useDraft = draftEnabled() && !cfg.memoryDisableDraft;
    const bool useNgram = m_chkNgram->isChecked() && m_chkNgram->isEnabled() && !cfg.memoryDisableDraft;
    const bool usePromptCache = m_chkPromptCache->isChecked() && m_chkPromptCache->isEnabled() && cfg.promptCacheRamMib != 0;
    const QString check = QString::fromUtf8("✓"), cross = QString::fromUtf8("✗");
    const int W = 64;
    const QString bar(W, QChar(0x2500));
    QStringList lines{bar};
    lines << QStringLiteral("Model   : %1").arg(entry.name);
    lines << QStringLiteral("Settings: %1 [%2]").arg(m_settingProfileCombo->currentText(), currentPerformanceTargetName());
    lines << QStringLiteral("Profile : %1").arg(profile.displayName)
                 + (profile.sourceFile && !profile.sourceFile->isEmpty() ? QStringLiteral("  (%1)").arg(*profile.sourceFile)
                                                                         : QString());
    const QString notes =
        m_language->catalog().profileNotes(profile.sourceFile.value_or(QString()), profile.notes).trimmed();
    if (!notes.isEmpty()) {
        // textwrap.wrap(width=W-10, break_long_words=True, break_on_hyphens=False)
        QStringList wrapped;
        QString cur;
        for (const QString &word : notes.split(QRegularExpression(QStringLiteral("\\s+")), Qt::SkipEmptyParts)) {
            QString w = word;
            while (!w.isEmpty()) {
                const int room = cur.isEmpty() ? W - 10 : W - 10 - int(cur.size()) - 1;
                if (int(w.size()) <= room) {
                    cur = cur.isEmpty() ? w : cur + QLatin1Char(' ') + w;
                    w.clear();
                } else if (cur.isEmpty()) {
                    wrapped << w.left(W - 10);
                    w = w.mid(W - 10);
                } else {
                    wrapped << cur;
                    cur.clear();
                }
            }
        }
        if (!cur.isEmpty())
            wrapped << cur;
        for (int i = 0; i < wrapped.size(); ++i)
            lines << (i == 0 ? QStringLiteral("Notes   : ") : QStringLiteral("          ")) + wrapped[i];
    }
    if (entry.mmproj)
        lines << QStringLiteral("Vision  : %1  [%2, %3]")
                     .arg(fileName(*entry.mmproj), useVision ? check : cross,
                          cfg.noMmprojOffload ? QStringLiteral("RAM") : QStringLiteral("VRAM"));
    if (m_currentDraft)
        lines << QStringLiteral("Draft   : %1  [%2]").arg(m_currentDraft->name, useDraft ? check : cross);
    if (entry.ple) {
        const Json *tableJson = py::get(entry.metadata, "__read_lazy_tensor_bytes__");
        const qint64 table = tableJson ? py::toInt(*tableJson).value_or(0) : 0;
        lines << (QFileInfo(*entry.ple).isFile()
                      ? QStringLiteral("Engram  : %1  [--ple, table %2 read lazily (RAM use estimated); replaces the embedded table]")
                            .arg(fileName(*entry.ple), gguf::formatGiB(table))
                      : QStringLiteral("Engram  : %1  [%2 missing - start blocked]").arg(fileName(*entry.ple), cross));
    } else if (entry.pleShard) {
        lines << QStringLiteral("PLE     : %1  [--ple]").arg(fileName(*entry.pleShard));
    }
    if (!entry.loraAdapters.isEmpty()) {
        QStringList parts;
        if (entry.loraInitWithoutApply) {
            for (const auto &a : entry.loraAdapters.mid(0, 3))
                parts << fileName(a.path);
            QString names = parts.join(QStringLiteral(", "));
            if (entry.loraAdapters.size() > 3)
                names += QStringLiteral(" (+%1)").arg(entry.loraAdapters.size() - 3);
            lines << QStringLiteral("LoRA    : %1  [preloaded 0.0, --lora-init-without-apply]").arg(names);
        } else {
            for (const auto &a : entry.loraAdapters)
                parts << (a.enabled ? QStringLiteral("%1@%2").arg(fileName(a.path), QString::number(a.scale, 'g', 6))
                                    : QStringLiteral("%1[preloaded 0.0]").arg(fileName(a.path)));
            lines << QStringLiteral("LoRA    : %1").arg(parts.join(QStringLiteral(", ")));
        }
    }
    if (std::any_of(cfg.envOverrides.begin(), cfg.envOverrides.end(),
                    [](const auto &kv) { return kv.first == QLatin1String("GGML_CUDA_DISABLE_GRAPHS"); }))
        lines << QStringLiteral("HIP Grph: Off (GGML_CUDA_DISABLE_GRAPHS=1)");
    if (useNgram)
        lines << QStringLiteral("n-gram  : ngram-mod (self-speculative)  [%1]").arg(check);
    const QString cacheLabel = cfg.promptCacheRamMib == -1 ? QStringLiteral("unlimited")
                                                           : QStringLiteral("%1 MiB").arg(cfg.promptCacheRamMib);
    lines << QStringLiteral("Prompt$ : host-RAM cache (-cram)  [%1] [%2]").arg(usePromptCache ? check : cross, cacheLabel)
                 + (useVision ? QStringLiteral(" (Vision requires b10045+)") : QString());
    if (profile.serverBinary && !profile.serverBinary->isEmpty())
        lines << QStringLiteral("Requires: %1").arg(*profile.serverBinary);
    lines << bar;
    const QString layers = entry.nLayers() ? QString::number(entry.nLayers()) : QStringLiteral("?");
    QString placement;
    if (cfg.fullOffload)
        placement = QStringLiteral("GPU full offload  (%1 layers)").arg(layers);
    else if (cfg.isMoe && cfg.nCpuMoe && *cfg.nCpuMoe)
        placement = QString::fromUtf8("MoE hybrid — %1 CPU expert layer(s) of %2 total").arg(*cfg.nCpuMoe).arg(layers);
    else if (cfg.ngl > 0)
        placement = QString::fromUtf8("Hybrid — %1/%2 layers GPU + CPU").arg(cfg.ngl).arg(layers);
    else
        placement = QStringLiteral("CPU only");
    QString kvLine = QStringLiteral("KV cache quant  : K=%1  V=%2").arg(cfg.cacheK, cfg.cacheV);
    if (!cfg.kvQuantStrategy.isEmpty() && cfg.kvQuantStrategy != QLatin1String("symmetric"))
        kvLine += QStringLiteral("  [%1]").arg(cfg.kvQuantStrategy);
    if (tuning::isTurboKvType(cfg.cacheK) || tuning::isTurboKvType(cfg.cacheV))
        kvLine += QStringLiteral("  [TurboQuant fork required]");
    // 5.8.0: -c is the total KV pool; show how the slots share it.
    const long long perSlotCtx = tuning::effectiveCtxPerSlot(cfg);
    QString ctxSuffix;
    if (cfg.nParallel > 1)
        ctxSuffix = cfg.kvUnifiedEffective
                        ? QStringLiteral(" (unified across %1 slots)").arg(cfg.nParallel)
                        : QString::fromUtf8(" (%1/slot × %2)").arg(thousands(perSlotCtx)).arg(cfg.nParallel);
    QString parallelTags;
    if (cfg.nParallelForced)
        parallelTags += QStringLiteral(" (manual)");
    if (cfg.nParallelClamped)
        parallelTags += QStringLiteral(" (clamped)");
    if (cfg.kvUnifiedEffective && cfg.nParallel > 1)
        parallelTags += QStringLiteral(" [kv-unified]");
    lines << QStringLiteral("Placement       : %1").arg(placement) << QStringLiteral("Perf target     : %1").arg(cfg.performanceTarget)
          << QStringLiteral("Mode            : %1").arg(currentMode())
          << QStringLiteral("Context         : %1 tokens").arg(thousands(cfg.ctx)) + ctxSuffix << kvLine
          << QStringLiteral("Threads         : %1  (batch: %2)").arg(cfg.threads).arg(cfg.batchThreads)
          << QStringLiteral("Batch / ubatch  : %1 / %2").arg(cfg.batch).arg(cfg.ubatch)
          << QStringLiteral("Parallel slots   : %1").arg(cfg.nParallel) + parallelTags
                 + QStringLiteral("  (--parallel / -np)")
          << QStringLiteral("HTTP diagnostics: metrics=%1  slots=%2")
                 .arg(cfg.metricsEnabled ? QStringLiteral("on") : QStringLiteral("off"),
                      cfg.slotsApiEnabled ? QStringLiteral("on") : QStringLiteral("off"))
          << QStringLiteral("Flash attention : %1").arg(cfg.flashAttn ? QStringLiteral("on") : QStringLiteral("off"));
    if (const auto lm = tuning::effectiveLoadMode(cfg))
        lines << QStringLiteral("load mode       : %1").arg(*lm);
    if (cfg.isMoe) {
        const QString moeMode = cfg.moeCacheMode.isEmpty() ? QStringLiteral("auto") : cfg.moeCacheMode;
        QString moeLine = QStringLiteral("MoE cache       : %1").arg(moeMode);
        if (moeMode == QLatin1String("manual")) {
            auto req = [](const std::optional<long long> &v) {
                return v ? QStringLiteral("%1 MiB").arg(*v) : QStringLiteral("auto");
            };
            moeLine += QStringLiteral("  (device %1, host %2)").arg(req(cfg.requestedMoeDeviceCacheMib), req(cfg.requestedMoeHostCacheMib));
        }
        if (tuning::isNativeMoeMode(moeMode)) {
            QStringList kept;
            for (const QString &key : tuning::moeFitManagedKeys())
                if (!tuning::moeFitPicks(cfg, key))
                    kept << key;
            moeLine += QStringLiteral("  [chosen by llama.cpp at launch, --moe-cache-fit]");
            if (!kept.isEmpty())
                moeLine += QStringLiteral("  kept: %1").arg(kept.join(QStringLiteral(", ")));
        } else if (moeMode != QLatin1String("off"))
            moeLine += QStringLiteral("  [device/host tiers planned at launch]");
        lines << moeLine;
    }
    if (cfg.noKvOffload)
        lines << QStringLiteral("KV in RAM       : on (--no-kv-offload)  [slower gen, max context]");
    if (cfg.ropeScaling)
        lines << QString::fromUtf8("RoPE scaling    : on (factor %1×)").arg(f1(cfg.ropeScaleFactor));
    const qsizetype overrideStart = lines.size();
    {
        // 5.7.3: modeled overrides and the reasoning budget.
        const QLocale en(QLocale::English);
        auto grouped = [&](long long v) { return en.toString(qlonglong(v)); };
        if (cfg.expertUsedCount && *cfg.expertUsedCount != 0) {
            const QString tag = (cfg.expertUsedCountDefault != 0 && cfg.expertCount != 0)
                                    ? QStringLiteral(" (default %1/%2)").arg(cfg.expertUsedCountDefault).arg(cfg.expertCount)
                                    : QString();
            lines << QStringLiteral("Active experts  : %1%2").arg(*cfg.expertUsedCount).arg(tag);
        }
        if (cfg.indexerTopK && *cfg.indexerTopK != 0) {
            QStringList parts;
            if (cfg.indexerTopKDefault != 0)
                parts << QStringLiteral("default %1").arg(grouped(cfg.indexerTopKDefault));
            if (cfg.indexerKpool > 1)
                parts << QString::fromUtf8("×%1").arg(cfg.indexerKpool);
            const QString tag = parts.isEmpty() ? QString() : QStringLiteral(" (%1)").arg(parts.join(QStringLiteral(", ")));
            lines << QStringLiteral("Sparse attn topk: %1%2").arg(grouped(*cfg.indexerTopK), tag);
        }
        if (tuning::normalizeYarnAttnFactor(cfg.yarnAttnFactor) > 0.0)
            lines << QStringLiteral("YaRN attn factor: %1").arg(tuning::pyFixed(cfg.yarnAttnFactor, 2));
        const ParsedReasoning reasoning = parseReasoningFromExtras(cfg.extraCliFlags);
        const ParsedReasoningBudget budget = parseReasoningBudgetExtras(reasoning.leftover);
        if (reasoning.reasoning != QLatin1String("auto") || reasoning.budget >= 0 || !budget.message.isEmpty()
            || budget.budgetMin >= 0) {
            QStringList parts;
            if (reasoning.reasoning != QLatin1String("auto"))
                parts << QStringLiteral("effort=%1").arg(reasoning.reasoning);
            if (reasoning.budget == 0)
                parts << QStringLiteral("budget=0 (off)");
            else if (reasoning.budget > 0)
                parts << QString::fromUtf8("budget≤%1").arg(grouped(reasoning.budget));
            if (budget.budgetMin >= 0)
                parts << QString::fromUtf8("min≥%1").arg(grouped(budget.budgetMin));
            if (!budget.message.isEmpty()) {
                const QString shortMsg = budget.message.size() <= 32 ? budget.message
                                                                      : budget.message.left(29) + QString::fromUtf8("…");
                parts << QStringLiteral("msg=\"%1\"").arg(shortMsg);
            }
            lines << QStringLiteral("Reasoning       : ") + parts.join(QStringLiteral("  "));
        }
    }
    const QStringList overrideLines = lines.mid(overrideStart);
    const Json &s = cfg.sampling;
    lines << QStringLiteral("Sampling        : temp=%1  top_k=%2  top_p=%3  min_p=%4  rep=%5")
                 .arg(sampleStr(s, "temperature"), sampleStr(s, "top_k"), sampleStr(s, "top_p"), sampleStr(s, "min_p"),
                      sampleStr(s, "repeat_penalty"));
    const double totalGpu = cfg.estimatedModelVramGb + cfg.visionVramGb + cfg.draftVramGb + cfg.loraVramGb + cfg.kvVramGb
                            + cfg.recurrentStateVramGb + cfg.runtimeVramOverheadGb + cfg.computeVramGb
                            + cfg.batchVramOverheadGb;
    const double mappedResident = cfg.mappedModelResidentGb;
    const double totalCpu = cfg.estimatedModelRamGb + mappedResident + cfg.visionRamGb + cfg.kvRamGb
                            + cfg.recurrentStateRamGb + cfg.runtimeRamOverheadGb + cfg.computeRamGb + cfg.promptCacheRamGb;
    auto gb = [](double v) { return padLeft(f1(v), 5); };
    lines << bar << QStringLiteral("Memory estimate (with current options):");
    lines << QStringLiteral("  Model GPU : ~%1 GB   (free VRAM: %2 GB)").arg(gb(cfg.estimatedModelVramGb), f1(sys.freeVramGb()));
    if (cfg.visionVramGb > 0.05)
        lines << QStringLiteral("  Vision GPU: ~%1 GB").arg(gb(cfg.visionVramGb));
    if (cfg.visionRamGb > 0.05)
        lines << QStringLiteral("  Vision RAM: ~%1 GB").arg(gb(cfg.visionRamGb));
    if (cfg.draftVramGb > 0.05)
        lines << QStringLiteral("  Draft GPU : ~%1 GB").arg(gb(cfg.draftVramGb));
    if (cfg.loraVramGb > 0.05)
        lines << QStringLiteral("  LoRA GPU  : ~%1 GB").arg(gb(cfg.loraVramGb));
    if (cfg.kvRamGb > 0.05)
        lines << QStringLiteral("  KV cache  : ~%1 GB   (VRAM %2 + RAM %3)").arg(gb(cfg.estimatedKvGb), f1(cfg.kvVramGb), f1(cfg.kvRamGb));
    else
        lines << QStringLiteral("  KV cache  : ~%1 GB").arg(gb(cfg.estimatedKvGb));
    const double recurrent = cfg.recurrentStateVramGb + cfg.recurrentStateRamGb;
    if (recurrent > 0.005)
        lines << QStringLiteral("  Recurrent : ~%1 GB (GPU %2 / RAM %3)")
                     .arg(padLeft(fixedN(recurrent, 2), 5), fixedN(cfg.recurrentStateVramGb, 2), fixedN(cfg.recurrentStateRamGb, 2));
    if (cfg.runtimeVramOverheadGb > 0.05)
        lines << QStringLiteral("  Runtime GPU: ~%1 GB").arg(gb(cfg.runtimeVramOverheadGb));
    if (cfg.runtimeRamOverheadGb > 0.05)
        lines << QStringLiteral("  Runtime RAM: ~%1 GB").arg(gb(cfg.runtimeRamOverheadGb));
    if (cfg.batchVramOverheadGb > 0.05)
        lines << QStringLiteral("  Batch GPU : ~%1 GB").arg(gb(cfg.batchVramOverheadGb));
    if (cfg.computeVramGb > 0.05)
        lines << QStringLiteral("  Compute GPU: ~%1 GB").arg(gb(cfg.computeVramGb));
    if (cfg.computeRamGb > 0.05)
        lines << QStringLiteral("  Compute RAM: ~%1 GB").arg(gb(cfg.computeRamGb));
    lines << QStringLiteral("  Model CPU : ~%1 GB").arg(gb(cfg.estimatedModelRamGb));
    if (cfg.mappedModelRamGb > 0.05)
        lines << QStringLiteral("  Lazy mmap : ~%1 GB file-backed   (active budget %2 GB)").arg(gb(cfg.mappedModelRamGb), f1(mappedResident));
    if (cfg.unifiedMemory) {
        lines << QStringLiteral("  Unified total: ~%1 GB   of %2 GB accelerator-addressable")
                     .arg(gb(totalGpu + totalCpu), f1(std::min(sys.freeRamGb, sys.freeVramGb())));
        lines << QStringLiteral("  (GPU and CPU allocations share this one physical pool.)");
    } else {
        lines << QStringLiteral("  Total GPU : ~%1 GB   of %2 GB free").arg(gb(totalGpu), f1(sys.freeVramGb()));
        lines << QStringLiteral("              (free RAM: %1 GB)").arg(f1(sys.freeRamGb));
    }
    if (cfg.promptCacheRamGb > 0.05)
        lines << QStringLiteral("  Prompt RAM: ~%1 GB").arg(gb(cfg.promptCacheRamGb));
    if (totalCpu > cfg.estimatedModelRamGb + 0.05)
        lines << QStringLiteral("  Total CPU : ~%1 GB").arg(gb(totalCpu));
    if (cfg.warning && !cfg.warning->isEmpty())
        lines << QString::fromUtf8("  ⚠ %1").arg(*cfg.warning);
    const long long nativeCtx = entry.nativeContext() ? entry.nativeContext() : 32768;
    const bool spareRamTip = !cfg.noKvOffload && sys.totalVramGb() <= 16.5 && sys.freeRamGb >= 16
                             && cfg.ctx < std::max<long long>(32768, std::min<long long>(nativeCtx, 131072));
    if (spareRamTip)
        lines << QString::fromUcs4(U"  \U0001F4A1 Spare RAM available: Performance → low_vram moves the KV cache into RAM "
                                   U"for larger context (slower n_decode). The Performance test stores a separate measured "
                                   U"profile for it.");
    lines << bar;

    // ── Structured summary for the card preview ──────────────────────────
    const auto T = [](const char *s) { return gui::tr(QString::fromUtf8(s)); };
    const QString onTxt = T("On"), offTxt = T("Off");
    const QString dot = QString::fromUtf8("  \u00b7  ");
    ConfigSummary sum;
    sum.modelName = entry.name;
    sum.settingsProfile = m_settingProfileCombo->currentText();
    sum.perfTarget = currentPerformanceTargetName();
    sum.mode = currentMode();
    sum.profileName = profile.displayName;
    sum.profileFile = profile.sourceFile.value_or(QString());
    sum.requiresBinary = profile.serverBinary.value_or(QString());
    sum.profileNotes = notes;

    if (entry.mmproj) {
        const QString place = cfg.noMmprojOffload ? QStringLiteral("RAM") : QStringLiteral("VRAM");
        const QString name = fileName(*entry.mmproj);
        sum.featureChips.append({useVision,
                                 useVision ? QString::fromUcs4(U"\U0001F441 Vision (%1) \u00b7 %2").arg(place, name)
                                           : QStringLiteral("Vision: %1").arg(offTxt),
                                 QStringLiteral("%1 (%2)").arg(name, place)});
    }
    if (m_currentDraft)
        sum.featureChips.append({useDraft,
                                 useDraft ? QString::fromUtf8("\u26a1 Draft \u00b7 %1").arg(m_currentDraft->name)
                                          : QStringLiteral("Draft: %1").arg(offTxt),
                                 m_currentDraft->name});
    if (entry.ple) {
        const bool present = QFileInfo(*entry.ple).isFile();
        const Json *tableJson = py::get(entry.metadata, "__read_lazy_tensor_bytes__");
        const qint64 table = tableJson ? py::toInt(*tableJson).value_or(0) : 0;
        sum.featureChips.append(
            {present, QString::fromUtf8("Engram \u00b7 %1").arg(fileName(*entry.ple)),
             present ? QStringLiteral("%1 (--ple, table %2 read lazily; replaces the embedded table)")
                           .arg(fileName(*entry.ple), gguf::formatGiB(table))
                     : QStringLiteral("%1 missing - start blocked").arg(fileName(*entry.ple))});
        if (!present)
            sum.callouts.append({QStringLiteral("error"),
                                 QString::fromUtf8("\u26a0  Engram: %1 missing - start blocked").arg(fileName(*entry.ple))});
    } else if (entry.pleShard) {
        sum.featureChips.append({true, QString::fromUcs4(U"\U0001F9E9 PLE (--ple) \u00b7 %1").arg(fileName(*entry.pleShard)),
                                 QStringLiteral("External PLE/n-gram shard loaded via --ple: %1")
                                     .arg(QDir::toNativeSeparators(*entry.pleShard))});
    }
    if (const auto &loras = entry.loraAdapters; !loras.isEmpty()) {
        QList<gguf::LoraAdapterSpec> active;
        QStringList tips;
        for (const auto &a : loras) {
            const double scale = entry.loraInitWithoutApply ? 0.0 : a.effectiveScale();
            tips << QStringLiteral("%1 (scale=%2)").arg(fileName(a.path), QString::number(scale, 'g', 6));
            if (!entry.loraInitWithoutApply && a.isActive())
                active << a;
        }
        const QString what = active.isEmpty()  ? QStringLiteral("%1 preloaded (hot-swap)").arg(loras.size())
                             : loras.size() == 1 ? QStringLiteral("%1@%2").arg(QFileInfo(active.first().path).completeBaseName(),
                                                                              QString::number(active.first().scale, 'g', 6))
                                                 : QStringLiteral("%1/%2 active").arg(active.size()).arg(loras.size());
        sum.featureChips.append({!active.isEmpty(), QString::fromUcs4(U"\U0001F39B LoRA \u00b7 %1").arg(what),
                                 tips.join(QLatin1Char('\n'))});
    }
    if (std::any_of(cfg.envOverrides.begin(), cfg.envOverrides.end(),
                    [](const auto &kv) { return kv.first == QLatin1String("GGML_CUDA_DISABLE_GRAPHS"); }))
        sum.featureChips.append({true, QString::fromUcs4(U"\U0001F6E1 %1").arg(T("HIP Graphs: Off")),
                                 QStringLiteral("GGML_CUDA_DISABLE_GRAPHS=1 (temporary Qwen4 HIP/ROCm stability "
                                                "workaround for amdhip64_7.dll+0x11897f)")});
    if (useNgram)
        sum.featureChips.append({true, QString::fromUcs4(U"\U0001F501 n-gram"), QStringLiteral("ngram-mod (self-speculative)")});
    sum.featureChips.append({usePromptCache,
                             QString::fromUcs4(U"\U0001F4BE %1: %2").arg(T("Prompt cache"), usePromptCache ? cacheLabel : offTxt),
                             QStringLiteral("host-RAM cache (-cram) [%1]").arg(cacheLabel)
                                 + (useVision ? QStringLiteral(" (Vision requires b10045+)") : QString())});

    QString placeShort, placeSub;
    if (cfg.fullOffload) {
        placeShort = QStringLiteral("GPU Full");
        placeSub = QStringLiteral("%1 layers").arg(layers);
    } else if (cfg.isMoe && cfg.nCpuMoe && *cfg.nCpuMoe) {
        placeShort = QStringLiteral("MoE Hybrid");
        placeSub = QStringLiteral("%1/%2 CPU exp.").arg(*cfg.nCpuMoe).arg(layers);
    } else if (cfg.ngl > 0) {
        placeShort = QStringLiteral("Hybrid");
        placeSub = QStringLiteral("%1/%2 GPU layers").arg(cfg.ngl).arg(layers);
    } else {
        placeShort = QStringLiteral("CPU Only");
        placeSub = QStringLiteral("%1 layers").arg(layers);
    }
    const bool turboKv = tuning::isTurboKvType(cfg.cacheK) || tuning::isTurboKvType(cfg.cacheV);
    const bool asymKv = !cfg.kvQuantStrategy.isEmpty() && cfg.kvQuantStrategy != QLatin1String("symmetric");
    QStringList kvSub{cfg.noKvOffload ? QStringLiteral("RAM") : (asymKv ? cfg.kvQuantStrategy : QStringLiteral("VRAM"))};
    if (turboKv)
        kvSub << QStringLiteral("TurboQuant");
    const QString sep = QString::fromUtf8(" \u00b7 ");
    QString ctxSub = cfg.ropeScaling ? QString::fromUtf8("tokens \u00b7 RoPE %1\u00d7").arg(f1(cfg.ropeScaleFactor))
                                     : QStringLiteral("tokens");
    if (cfg.nParallel > 1)
        ctxSub += sep
                  + (cfg.kvUnifiedEffective ? QString::fromUtf8("%1\u00d7 unified").arg(cfg.nParallel)
                                            : QString::fromUtf8("%1/slot \u00d7 %2")
                                                  .arg(thousands(tuning::effectiveCtxPerSlot(cfg)))
                                                  .arg(cfg.nParallel));
    sum.heroMetrics = {
        {T("Context"), thousands(cfg.ctx), ctxSub},
        {T("Placement"), placeShort, placeSub},
        {T("KV cache"), cfg.cacheK == cfg.cacheV ? cfg.cacheK : QStringLiteral("%1 / %2").arg(cfg.cacheK, cfg.cacheV),
         kvSub.join(sep)},
        {T("Compute"), QStringLiteral("%1 / %2").arg(cfg.batch).arg(cfg.ubatch),
         QString::fromUtf8("%1 thr \u00b7 FA %2 \u00b7 %3\u00d7").arg(cfg.threads).arg(cfg.flashAttn ? onTxt : offTxt).arg(cfg.nParallel)},
    };

    QString kvDetail = QString::fromUtf8("K=%1  \u00b7  V=%2").arg(cfg.cacheK, cfg.cacheV);
    if (asymKv)
        kvDetail += QStringLiteral("  [%1]").arg(cfg.kvQuantStrategy);
    if (turboKv)
        kvDetail += QStringLiteral("  [TurboQuant fork required]");
    sum.runtimeRows = {
        {T("Placement"), placement, QString()},
        {T("KV cache"), kvDetail, QString()},
        {T("Threads"), QStringLiteral("%1  (batch: %2)").arg(cfg.threads).arg(cfg.batchThreads), QString()},
        {T("Batch / ubatch"), QStringLiteral("%1 / %2").arg(cfg.batch).arg(cfg.ubatch), QString()},
        {T("Parallel slots"),
         QString::number(cfg.nParallel) + (cfg.nParallelForced ? QStringLiteral(" (manual)") : QString())
             + (cfg.nParallelClamped ? QStringLiteral(" (clamped)") : QString())
             + (cfg.kvUnifiedEffective && cfg.nParallel > 1 ? QString::fromUtf8(" \u00b7 kv-unified") : QString()),
         QString()},
        {T("Flash attention"), cfg.flashAttn ? QString::fromUtf8("\u25cf %1").arg(onTxt) : QString::fromUtf8("\u25cb %1").arg(offTxt),
         cfg.flashAttn ? QStringLiteral("success") : QString()},
        {T("HTTP diagnostics"),
         QString::fromUtf8("metrics=%1  \u00b7  slots=%2").arg(cfg.metricsEnabled ? onTxt : offTxt, cfg.slotsApiEnabled ? onTxt : offTxt),
         QString()},
    };
    if (cfg.isMoe) {
        const QString moeMode = cfg.moeCacheMode.isEmpty() ? QStringLiteral("auto") : cfg.moeCacheMode;
        QStringList parts{moeMode};
        if (moeMode == QLatin1String("manual")) {
            auto req = [](const std::optional<long long> &v) {
                return v ? QStringLiteral("%1 MiB").arg(*v) : QStringLiteral("auto");
            };
            parts << QStringLiteral("GPU %1").arg(req(cfg.requestedMoeDeviceCacheMib))
                  << QStringLiteral("Host %1").arg(req(cfg.requestedMoeHostCacheMib));
        }
        if (moeMode == QLatin1String("auto") && cfg.moeStreamingCacheMib > 0)
            parts << QStringLiteral("GPU %1 MiB").arg(cfg.moeStreamingCacheMib);
        if (tuning::isNativeMoeMode(moeMode))
            parts << T("chosen by llama.cpp at launch");
        else if (moeMode != QLatin1String("off"))
            parts << QStringLiteral("device/host tiers planned at launch");
        sum.runtimeRows.append({T("MoE cache"), parts.join(dot), QString()});
    }
    if (const auto lm = tuning::effectiveLoadMode(cfg))
        sum.runtimeRows.append({T("Load mode"), *lm, QString()});
    // 5.8.1: how the PLE / n-gram table is held (the launch plan decides resident vs. lazy).
    if (cfg.pleResidentInRam)
        sum.runtimeRows.append({T("PLE / n-gram"), T("Resident in RAM (--lazy-mode off)"), QStringLiteral("success")});
    else if (cfg.pleAutoLazyForCtx)
        sum.runtimeRows.append(
            {T("PLE / n-gram"), T("Auto Lazy-Load (--lazy-mode on \u2014 tight RAM/VRAM)"), QStringLiteral("warning")});
    else if (cfg.mappedModelRamGb > 0.05)
        sum.runtimeRows.append({T("PLE / n-gram"), T("Lazy-Load (--lazy-mode on)"), QString()});
    if (!cfg.runtimeNotes.isEmpty()) {
        QStringList capNotes;
        for (const QString &n : cfg.runtimeNotes)
            if (!capNotes.contains(n))
                capNotes << n;
        sum.runtimeRows.append({T("Runtime notes"), capNotes.join(QLatin1Char(' ')), QStringLiteral("warning")});
    }
    if (cfg.noKvOffload)
        sum.runtimeRows.append({T("KV in RAM"),
                                QString::fromUtf8("%1 (--no-kv-offload) \u2014 slower gen, max context").arg(onTxt),
                                QStringLiteral("warning")});
    if (cfg.ropeScaling)
        sum.runtimeRows.append(
            {T("RoPE scaling"), QString::fromUtf8("%1 (factor %2\u00d7)").arg(onTxt, f1(cfg.ropeScaleFactor)), QString()});
    for (const QString &line : std::as_const(overrideLines)) {
        // "Active experts  : 4 (default 8/128)" -> key / value of the 5.7.3 override rows
        const qsizetype colon = line.indexOf(QStringLiteral(": "));
        QString key = line.left(colon).trimmed();
        if (key == QLatin1String("Sparse attn topk"))
            key = QStringLiteral("Sparse attn top-k");
        QString value = line.mid(colon + 2);
        if (key == QLatin1String("Reasoning"))
            value.replace(QStringLiteral("  "), dot);
        sum.runtimeRows.append({gui::tr(key), value, QString()});
    }

    sum.samplingPills = {{QStringLiteral("temp"), sampleStr(s, "temperature")},
                         {QStringLiteral("top_k"), sampleStr(s, "top_k")},
                         {QStringLiteral("top_p"), sampleStr(s, "top_p")},
                         {QStringLiteral("min_p"), sampleStr(s, "min_p")},
                         {QStringLiteral("rep"), sampleStr(s, "repeat_penalty")}};

    auto approx = [](double v, int decimals = 1) { return QStringLiteral("~%1 GB").arg(fixedN(v, decimals)); };
    auto mem = [&](const char *key, const char *label, double v, const QString &detail = QString()) {
        sum.memoryRows.append({QString::fromLatin1(key), QString::fromLatin1(label), approx(v), detail});
    };
    mem("model", "Model GPU", cfg.estimatedModelVramGb, QStringLiteral("free VRAM: %1 GB").arg(f1(sys.freeVramGb())));
    if (cfg.visionVramGb > 0.05)
        mem("vision_draft", "Vision GPU", cfg.visionVramGb);
    if (cfg.visionRamGb > 0.05)
        mem("vision_draft", "Vision RAM", cfg.visionRamGb);
    if (cfg.draftVramGb > 0.05)
        mem("vision_draft", "Draft GPU", cfg.draftVramGb);
    if (cfg.loraVramGb > 0.05)
        mem("vision_draft", "LoRA GPU", cfg.loraVramGb);
    if (cfg.kvRamGb > 0.05)
        mem("kv", "KV cache", cfg.estimatedKvGb, QStringLiteral("VRAM %1 + RAM %2").arg(f1(cfg.kvVramGb), f1(cfg.kvRamGb)));
    else
        mem("kv", "KV cache", cfg.estimatedKvGb);
    if (recurrent > 0.005)
        sum.memoryRows.append({QStringLiteral("kv"), QStringLiteral("Recurrent state"), approx(recurrent, 2),
                               QStringLiteral("GPU %1 / RAM %2")
                                   .arg(fixedN(cfg.recurrentStateVramGb, 2), fixedN(cfg.recurrentStateRamGb, 2))});
    if (cfg.runtimeVramOverheadGb > 0.05)
        mem("compute", "Runtime GPU", cfg.runtimeVramOverheadGb);
    if (cfg.runtimeRamOverheadGb > 0.05)
        mem("compute", "Runtime RAM", cfg.runtimeRamOverheadGb);
    if (cfg.batchVramOverheadGb > 0.05)
        mem("compute", "Batch GPU", cfg.batchVramOverheadGb);
    if (cfg.computeVramGb > 0.05)
        mem("compute", "Compute GPU", cfg.computeVramGb);
    if (cfg.computeRamGb > 0.05)
        mem("compute", "Compute RAM", cfg.computeRamGb);
    mem("model", "Model CPU", cfg.estimatedModelRamGb);
    if (cfg.mappedModelRamGb > 0.05)
        mem("lazy", "Lazy mmap", cfg.mappedModelRamGb, QStringLiteral("active budget %1 GB").arg(f1(mappedResident)));
    if (cfg.promptCacheRamGb > 0.05)
        mem("prompt", "Prompt RAM", cfg.promptCacheRamGb);

    auto tone = [](double used, double cap) {
        if (cap > 0 && used > cap)
            return QStringLiteral("error");
        return cap > 0 && used / cap >= 0.88 ? QStringLiteral("warning") : QStringLiteral("success");
    };
    if (cfg.unifiedMemory) {
        const double used = totalGpu + totalCpu;
        const double cap = std::min(sys.freeRamGb, sys.freeVramGb());
        sum.memoryTotals.append({T("Unified total"), approx(used), QStringLiteral("of %1 GB addressable").arg(f1(cap))});
        sum.memoryFootnote = QStringLiteral("GPU and CPU allocations share this one physical pool.");
        sum.memorySummaryBadge = QStringLiteral("~%1 / %2 GB").arg(f1(used), f1(cap));
        sum.memorySummaryTone = tone(used, cap);
    } else {
        const double cap = sys.freeVramGb();
        sum.memoryTotals.append({T("Total GPU"), approx(totalGpu),
                                 QString::fromUtf8("of %1 GB free  \u00b7  free RAM: %2 GB").arg(f1(cap), f1(sys.freeRamGb))});
        if (totalCpu > cfg.estimatedModelRamGb + 0.05)
            sum.memoryTotals.append({T("Total CPU"), approx(totalCpu), QString()});
        sum.memorySummaryBadge = QStringLiteral("GPU ~%1 / %2 GB").arg(f1(totalGpu), f1(cap));
        sum.memorySummaryTone = tone(totalGpu, cap);
    }
    if (cfg.warning && !cfg.warning->isEmpty())
        sum.callouts.append({QStringLiteral("warning"), QString::fromUtf8("\u26a0  %1").arg(*cfg.warning)});
    if (spareRamTip)
        sum.callouts.append({QStringLiteral("info"),
                             QString::fromUcs4(U"\U0001F4A1 Spare RAM available: Performance \u2192 low_vram moves the KV cache "
                                               U"into RAM for larger context (slower n_decode). The Performance test stores a "
                                               U"separate measured profile for it.")});

    m_configPreview->setConfigSummary(sum, lines.join(QLatin1Char('\n')));
    m_memoryBar->updateMemory(cfg, m_system);
}

void MainWindow::showDiagnosticReport()
{
    if (!m_currentEntry) {
        QMessageBox::information(this, QStringLiteral("No model selected"),
                                 QString::fromUtf8("Select a model first — the diagnostic report needs a model to analyse."));
        return;
    }
    const QString report = diagnostics::formatDiagnosticReport(*m_currentEntry);
    QDialog dlg(this);
    dlg.setWindowTitle(QString::fromUtf8("Diagnose — %1").arg(m_currentEntry->name));
    dlg.resize(720, 560);
    auto *layout = new QVBoxLayout(&dlg);
    auto *view = new QTextEdit;
    view->setReadOnly(true);
    view->setPlainText(report);
    applyMonoFont(view);
    layout->addWidget(view, 1);

    auto *hint = new QLabel(QStringLiteral("Support report creates a redacted, shareable system/model summary. "
                                           "Full metadata scans every GGUF header (including drafters/projectors) "
                                           "only after confirmation and never reads tensor payloads."));
    hint->setWordWrap(true);
    layout->addWidget(hint);

    auto *bb = new QDialogButtonBox(QDialogButtonBox::Close);
    auto *supportButton = new QPushButton(QStringLiteral("Save support report"));
    auto *metadataButton = new QPushButton(QString::fromUtf8("Scan all model metadata…"));
    bb->addButton(supportButton, QDialogButtonBox::ActionRole);
    bb->addButton(metadataButton, QDialogButtonBox::ActionRole);
    connect(supportButton, &QPushButton::clicked, this, &MainWindow::saveSupportReport);
    connect(metadataButton, &QPushButton::clicked, &dlg, [this, metadataButton] {
        if (startMetadataDiagnosticExport()) {
            metadataButton->setEnabled(false);
            metadataButton->setText(QString::fromUtf8("Metadata scan running…"));
        }
    });
    connect(bb, &QDialogButtonBox::rejected, &dlg, &QDialog::reject);
    connect(bb, &QDialogButtonBox::accepted, &dlg, &QDialog::accept);
    if (QPushButton *close = bb->button(QDialogButtonBox::Close))
        connect(close, &QPushButton::clicked, &dlg, &QDialog::accept);
    layout->addWidget(bb);

    const QString name = m_currentEntry->name;
    dlg.exec();
    log(QStringLiteral("[Diagnose] Inspected metadata for %1").arg(name));
}

void MainWindow::saveSupportReport()
{
    QString output;
    try {
        diagnostics::SupportReportInputs in;
        in.models = m_allEntries;
        in.system = m_system;
        in.forks = m_forks;
        in.activeFork = m_forkPath;
        in.modelRoots = activeModelPaths();
        in.appLogPath = m_appLogPath;
        in.debugEnabled = m_debugMode;
        output = diagnostics::writeSupportReport(in);
    } catch (const std::exception &exc) {
        const QString message = QString::fromUtf8(exc.what());
        QMessageBox::warning(this, QStringLiteral("Support report failed"),
                             QStringLiteral("Could not create the report:\n%1").arg(message));
        log(QStringLiteral("[Diagnose] Support report failed: %1").arg(message));
        return;
    }
    log(QStringLiteral("[Diagnose] Redacted support report: %1").arg(output));
    const auto answer = QMessageBox::question(
        this, QStringLiteral("Support report saved"),
        QStringLiteral("Saved a redacted report with %1 model(s):\n%2\n\nPrompts, credentials, raw settings, and server "
                       "output are excluded. Open it now?")
            .arg(m_allEntries.size())
            .arg(output),
        QMessageBox::Open | QMessageBox::Close, QMessageBox::Open);
    if (answer == QMessageBox::Open)
        QDesktopServices::openUrl(QUrl::fromLocalFile(output));
}

bool MainWindow::startMetadataDiagnosticExport()
{
    if (m_diagnosticThread != nullptr && m_diagnosticThread->isRunning()) {
        QMessageBox::information(this, QStringLiteral("Metadata scan"), QStringLiteral("A full metadata scan is already running."));
        return false;
    }
    const QStringList roots = activeModelPaths();
    if (roots.isEmpty()) {
        QMessageBox::information(this, QStringLiteral("Metadata scan"), QStringLiteral("No active model folders are configured."));
        return false;
    }
    const auto answer = QMessageBox::question(
        this, QStringLiteral("Scan every GGUF header?"),
        QString::fromUtf8("Scan all GGUF files below %1 active model folder(s) and write a detailed Markdown inventory?"
                          "\n\nThis reads metadata and tensor names only—not model weights or prompts. GGUF metadata may "
                          "contain converter provenance strings, so review the file before sharing it. Unchanged files use "
                          "the local metadata cache, but a large first scan can still take several minutes.")
            .arg(roots.size()),
        QMessageBox::Yes | QMessageBox::No, QMessageBox::No);
    if (answer != QMessageBox::Yes)
        return false;

    const QDateTime now = QDateTime::currentDateTime();
    const QString stamp = now.toString(QStringLiteral("yyyyMMdd-HHmmss-"))
        + QStringLiteral("%1").arg(now.time().msec() * 1000, 6, 10, QLatin1Char('0'));
    const QString output = QDir(QDir(appDataDir()).filePath(QStringLiteral("reports")))
                               .filePath(QStringLiteral("AutoTuner-model-metadata-%1.md").arg(stamp));
    QPointer<MainWindow> self(this);
    QThread *thread = QThread::create([self, roots, output] {
        const auto post = [self](auto fn) {
            QMetaObject::invokeMethod(
                self, [self, fn] {
                    if (self)
                        fn(self.data());
                },
                Qt::QueuedConnection);
        };
        try {
            const auto result = diagnostics::writeMetadataReport(roots, output, [&](int done, int total, const QString &name) {
                post([done, total, name](MainWindow *w) { w->onMetadataDiagnosticProgress(done, total, name); });
            });
            post([result](MainWindow *w) { w->onMetadataDiagnosticFinished(QDir::toNativeSeparators(result.path), result.count); });
        } catch (const std::exception &exc) {
            const QString message = QString::fromUtf8(exc.what());
            post([message](MainWindow *w) { w->onMetadataDiagnosticError(message); });
        }
    });
    connect(thread, &QThread::finished, this, [this, thread] {
        if (m_diagnosticThread == thread)
            m_diagnosticThread = nullptr;
        thread->deleteLater();
    });
    m_diagnosticThread = thread;
    m_status->showMessage(QString::fromUtf8("Scanning all GGUF metadata…"));
    log(QStringLiteral("[Diagnose] Confirmed full metadata scan across %1 root(s).").arg(roots.size()));
    thread->start();
    return true;
}

void MainWindow::onMetadataDiagnosticProgress(int completed, int total, const QString &name)
{
    m_status->showMessage(QStringLiteral("Metadata scan %1/%2: %3").arg(completed).arg(std::max(1, total)).arg(name));
}

void MainWindow::onMetadataDiagnosticFinished(const QString &path, int count)
{
    m_status->showMessage(QString::fromUtf8("Metadata report complete — %1 GGUF file(s)").arg(count));
    log(QStringLiteral("[Diagnose] Full metadata report (%1 files): %2").arg(count).arg(path));
    const auto answer = QMessageBox::question(
        this, QStringLiteral("Metadata report complete"),
        QStringLiteral("Scanned %1 GGUF file(s) and saved:\n%2\n\nOpen it now?").arg(count).arg(path),
        QMessageBox::Open | QMessageBox::Close, QMessageBox::Open);
    if (answer == QMessageBox::Open)
        QDesktopServices::openUrl(QUrl::fromLocalFile(path));
}

void MainWindow::onMetadataDiagnosticError(const QString &message)
{
    m_status->showMessage(QStringLiteral("Metadata scan failed"));
    log(QStringLiteral("[Diagnose] Full metadata scan failed: %1").arg(message));
    QMessageBox::warning(this, QStringLiteral("Metadata scan failed"), message);
}

} // namespace autotuner::gui
