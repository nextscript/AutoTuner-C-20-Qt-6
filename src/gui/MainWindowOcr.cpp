// Port of qt_launcher.MainWindow's OCR workflow (_open_ocr_workflow and its
// helpers): documents are prepared on a worker before llama-server claims the
// model memory, the job-owned server is launched through the normal launch
// path, and the pages are processed on a second worker once /health and the
// served model alias are verified.

#include "gui/MainWindow.h"

#include "gui/GuiCommon.h"
#include "gui/OcrDialogs.h"
#include "llama/LlamaRuntime.h"
#include "ocr/OcrModels.h"
#include "ocr/OcrWorkflow.h"

#include <QCheckBox>
#include <QComboBox>
#include <QLineEdit>
#include <QListWidget>
#include <QMessageBox>
#include <QPushButton>
#include <QSpinBox>
#include <QStatusBar>
#include <QThread>
#include <QTreeWidget>

#include <chrono>

namespace autotuner::gui {

namespace {

qint64 steadyNowMs()
{
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

} // namespace

void MainWindow::setOcrControlsLocked(bool locked)
{
    const QList<QWidget *> controls{
        m_modelList,        m_modelTree,   m_btnListView, m_btnTreeView,         m_btnModelsFolder,
        m_btnRefresh,       m_btnSettings, m_forkCombo,   m_btnForkFolder,       m_perfCombo,
        m_modeCombo,        m_gpuCombo,    m_chkMmprojCpu, m_chkNgram,           m_chkPromptCache,
        m_spPromptCacheMib, m_chkThinking, m_cbMmproj,    m_cbDraft,             m_settingProfileCombo,
        m_btnRenameSettingProfile, m_btnExpert, m_btnLaunch, m_hostEdit,          m_portEdit,
        m_portOffsetCombo,
    };
    if (locked) {
        if (!m_ocrLockedStates.isEmpty())
            return;
        for (QWidget *w : controls)
            if (w != nullptr)
                m_ocrLockedStates.insert(w, w->isEnabled());
        for (QWidget *w : controls)
            if (w != nullptr)
                w->setEnabled(false);
        return;
    }
    const auto states = m_ocrLockedStates;
    m_ocrLockedStates.clear();
    for (auto it = states.cbegin(); it != states.cend(); ++it)
        if (it.key())
            it.key()->setEnabled(it.value());
}

bool MainWindow::ocrActive() const
{
    return m_ocrThread != nullptr || m_ocrServerRecord != nullptr || !m_ocrLockedStates.isEmpty();
}

void MainWindow::updateOcrButton(const gguf::ModelEntry &entry)
{
    if (m_btnOcr == nullptr)
        return;
    const bool ocrSelected = ocr::isOcrModel(entry);
    m_btnOcr->setVisible(ocrSelected);
    m_btnOcr->setEnabled(ocrSelected && visionEnabled() && m_ocrThread == nullptr);
}

// _on_model_activated: double-click / Enter on an OCR model opens the workflow.
void MainWindow::onModelActivated(const std::optional<gguf::ModelEntry> &entry)
{
    if (entry && ocr::isOcrModel(*entry))
        openOcrWorkflow();
}

void MainWindow::openOcrWorkflow()
{
    if (!m_currentEntry || !ocr::isOcrModel(*m_currentEntry)) {
        QMessageBox::information(this, QStringLiteral("OCR"), QStringLiteral("Select an OCR/document model first."));
        return;
    }
    const gguf::ModelEntry entry = *m_currentEntry;
    if (m_ocrThread != nullptr || m_ocrServerRecord) {
        QMessageBox::information(this, QStringLiteral("OCR"), QStringLiteral("An OCR job is already starting or running."));
        return;
    }
    if (!visionEnabled()) {
        QMessageBox::warning(this, QStringLiteral("OCR projector required"),
                             QStringLiteral("OCR requires the matching mmproj and the Vision option. Select the projector "
                                            "and enable Vision first."));
        return;
    }
    const QString projectorWarning = ocr::ocrProjectorWarning(entry);
    if (!projectorWarning.isEmpty()) {
        const auto answer = QMessageBox::warning(this, QStringLiteral("Legacy Unlimited-OCR projector"),
                                                 projectorWarning + QStringLiteral("\n\nContinue with the reduced tile limit?"),
                                                 QMessageBox::Yes | QMessageBox::No, QMessageBox::No);
        if (answer != QMessageBox::Yes)
            return;
    }
    OcrSetupDialog dialog(entry, this);
    if (dialog.exec() != QDialog::Accepted)
        return;
    const ocr::OcrJobOptions options = dialog.options();
    const profiles::ModelProfile profile = profileFor(entry);
    const ocr::OcrModelPreset &preset = ocr::ocrModelPreset(entry);
    const QString binary = resolveBinary(profile, false, entry.name);
    const std::optional<int> build = llama::probeBuildNumber(binary);
    const long long requiredBuild = std::max<long long>(profile.minLlamaBuild, preset.minLlamaBuild);
    if (requiredBuild && build && *build < requiredBuild) {
        QMessageBox::critical(this, QStringLiteral("llama.cpp build too old"),
                              QStringLiteral("%1 requires llama.cpp b%2+ for the validated OCR path. The selected binary "
                                             "reports b%3.\n\nSelect llama.cpp b%2 or newer and try again.")
                                  .arg(preset.label)
                                  .arg(requiredBuild)
                                  .arg(*build));
        return;
    }
    if (requiredBuild && !build) {
        const auto answer = QMessageBox::warning(
            this, QStringLiteral("Could not verify llama.cpp build"),
            QStringLiteral("AutoTuner could not read the selected binary's build number. %1 is validated on b%2+.\n\n"
                           "Continue with this unverified binary?")
                .arg(preset.label)
                .arg(requiredBuild),
            QMessageBox::Yes | QMessageBox::No, QMessageBox::No);
        if (answer != QMessageBox::Yes)
            return;
    }

    auto runner = std::make_shared<ocr::OcrJobRunner>(QString(), cleanModelName(entry.name), options, entry.name, build);
    QPointer<MainWindow> self(this);
    runner->setProgress([self](const QString &stage, int current, int total, const QString &message) {
        QMetaObject::invokeMethod(
            self, [self, stage, current, total, message] {
                if (self)
                    self->onOcrProgress(stage, current, total, message);
            },
            Qt::QueuedConnection);
    });
    m_ocrWorkerRunner = runner;
    m_ocrWorkerIsRun = false;
    m_ocrPreparedRunner.reset();
    m_ocrPrepareError.clear();
    QThread *thread = QThread::create([self, runner] {
        try {
            runner->prepare();
            QMetaObject::invokeMethod(
                self, [self, runner] {
                    if (self)
                        self->onOcrPrepared(runner);
                },
                Qt::QueuedConnection);
        } catch (const std::exception &exc) {
            const QString message = ocr::exceptionText(exc);
            QMetaObject::invokeMethod(
                self, [self, message] {
                    if (self)
                        self->m_ocrPrepareError = message;
                },
                Qt::QueuedConnection);
        }
    });
    connect(thread, &QThread::finished, this, &MainWindow::onOcrPrepareThreadFinished);
    m_ocrThread = thread;
    m_ocrProgressDialog = new OcrProgressDialog(this);
    connect(m_ocrProgressDialog, &OcrProgressDialog::cancelRequested, this, &MainWindow::cancelOcrJob);
    m_ocrProgressDialog->updateProgress(QStringLiteral("prepare"), 0, 0,
                                        QString::fromUtf8("Preparing documents before loading the OCR model…"));
    m_ocrProgressDialog->show();
    m_btnOcr->setEnabled(false);
    setOcrControlsLocked(true);
    log(QStringLiteral("[OCR] Preparing inputs before llama-server claims model memory."));
    thread->start();
}

void MainWindow::onOcrPrepared(const std::shared_ptr<ocr::OcrJobRunner> &runner)
{
    m_ocrPreparedRunner = runner;
    const auto [jobDir, total] = runner->prepare();
    log(QStringLiteral("[OCR] Prepared %1 page(s) in %2.").arg(total).arg(jobDir));
}

void MainWindow::onOcrPrepareThreadFinished()
{
    QThread *thread = m_ocrThread;
    const bool cancelled = m_ocrWorkerRunner && m_ocrWorkerRunner->cancelRequested();
    m_ocrWorkerRunner.reset();
    m_ocrThread = nullptr;
    if (thread)
        thread->deleteLater();
    if (cancelled) {
        if (m_ocrPreparedRunner)
            m_ocrPreparedRunner->finalizePrepared(QStringLiteral("cancelled"), QStringLiteral("OCR cancelled before server launch"));
        m_ocrPreparedRunner.reset();
        finishOcrUi();
        setOcrControlsLocked(false);
        if (m_currentEntry)
            updateCheckboxes(*m_currentEntry);
        m_status->showMessage(QStringLiteral("OCR cancelled."));
        enableLaunchWhenIdle();
        return;
    }
    if (!m_ocrPrepareError.isEmpty() || !m_ocrPreparedRunner) {
        const QString message =
            m_ocrPrepareError.isEmpty() ? QStringLiteral("OCR input preparation failed.") : m_ocrPrepareError;
        m_ocrPreparedRunner.reset();
        finishOcrUi();
        setOcrControlsLocked(false);
        if (m_currentEntry)
            updateCheckboxes(*m_currentEntry);
        log(QStringLiteral("[OCR] Preparation failed: %1").arg(message));
        enableLaunchWhenIdle();
        QMessageBox::critical(this, QStringLiteral("OCR preparation failed"), message);
        return;
    }
    // launchServerImpl reads checkbox enabled states: restore the validated
    // controls for this synchronous call, then lock the launched
    // configuration until the OCR job ends.
    setOcrControlsLocked(false);
    const std::shared_ptr<ServerRecord> record = launchServerImpl(true);
    if (!record) {
        if (m_ocrPreparedRunner)
            m_ocrPreparedRunner->finalizePrepared(QStringLiteral("failed"), QStringLiteral("llama-server could not be launched"));
        m_ocrPreparedRunner.reset();
        finishOcrUi();
        if (m_currentEntry)
            updateCheckboxes(*m_currentEntry);
        enableLaunchWhenIdle();
        return;
    }
    setOcrControlsLocked(true);
    record->ocrPreparedRunner = m_ocrPreparedRunner;
    record->ocrDeadlineMs = steadyNowMs() + 300000;
    record->ocrStarted = false;
    m_ocrPreparedRunner.reset();
    m_ocrServerRecord = record;
    enableLaunchWhenIdle();
    if (m_ocrProgressDialog)
        m_ocrProgressDialog->updateProgress(QStringLiteral("server"), 0, 0,
                                            QString::fromUtf8("Loading the OCR model in llama-server…"));
    log(QStringLiteral("[OCR] Waiting for the OCR server on port %1 before page inference starts.").arg(record->port));
}

void MainWindow::startPendingOcr(const std::shared_ptr<ServerRecord> &record)
{
    if (record != m_ocrServerRecord || record->ocrStarted)
        return;
    const std::shared_ptr<ocr::OcrJobRunner> runner = std::move(record->ocrPreparedRunner);
    record->ocrPreparedRunner.reset();
    if (!runner)
        return;
    record->ocrStarted = true;
    runner->configureServer(record->clientBaseUrl.isEmpty() ? record->baseUrl : record->clientBaseUrl,
                            record->alias.isEmpty() ? (record->model.isEmpty() ? QStringLiteral("ocr-model") : record->model)
                                                    : record->alias,
                            record->model.isEmpty() ? QStringLiteral("OCR model") : record->model, record->llamaBuild,
                            record->command);
    QPointer<MainWindow> self(this);
    m_ocrWorkerRunner = runner;
    m_ocrWorkerIsRun = true;
    QThread *thread = QThread::create([self, runner] {
        try {
            const ocr::OcrJobResult result = runner->run();
            QMetaObject::invokeMethod(
                self, [self, result] {
                    if (self)
                        self->onOcrFinished(result);
                },
                Qt::QueuedConnection);
        } catch (const std::exception &exc) {
            const QString message = ocr::exceptionText(exc);
            QMetaObject::invokeMethod(
                self, [self, message] {
                    if (self)
                        self->onOcrFailed(message);
                },
                Qt::QueuedConnection);
        }
    });
    connect(thread, &QThread::finished, this, &MainWindow::onOcrThreadFinished);
    m_ocrThread = thread;
    if (m_ocrProgressDialog)
        m_ocrProgressDialog->updateProgress(QStringLiteral("ocr"), 0, 0,
                                            QString::fromUtf8("OCR model ready. Processing prepared pages…"));
    log(QStringLiteral("[OCR] Server ready; document pipeline started."));
    thread->start();
}

void MainWindow::onOcrProgress(const QString &stage, int current, int total, const QString &message)
{
    if (m_ocrProgressDialog)
        m_ocrProgressDialog->updateProgress(stage, current, total, message);
    const QString counter = total ? QStringLiteral(" [%1/%2]").arg(current).arg(total) : QString();
    m_status->showMessage(QStringLiteral("OCR %1%2: %3").arg(stage, counter, message));
    log(QStringLiteral("[OCR:%1]%2 %3").arg(stage, counter, message));
}

void MainWindow::cancelOcrJob()
{
    if (m_ocrWorkerRunner) {
        m_ocrWorkerRunner->cancel();
        // If inference already waits on HTTP response headers, closing the
        // job-owned server guarantees the socket unblocks.
        const auto record = m_ocrServerRecord;
        if (record && record->ocrStarted)
            stopSpecificServer(record);
        log(QStringLiteral("[OCR] Cancellation requested."));
        return;
    }
    // Still waiting for the model to load: there is no worker yet.
    const auto record = m_ocrServerRecord;
    m_ocrServerRecord.reset();
    if (record) {
        if (const auto pending = std::move(record->ocrPreparedRunner)) {
            pending->cancel();
            pending->finalizePrepared(QStringLiteral("cancelled"), QStringLiteral("OCR cancelled while loading llama-server"));
        }
        record->ocrPreparedRunner.reset();
        stopSpecificServer(record);
    }
    finishOcrUi();
    setOcrControlsLocked(false);
    if (m_currentEntry)
        updateCheckboxes(*m_currentEntry);
    enableLaunchWhenIdle();
    m_status->showMessage(QStringLiteral("OCR cancelled."));
}

void MainWindow::onOcrFinished(const ocr::OcrJobResult &result)
{
    const auto record = m_ocrServerRecord;
    const bool stopServer = m_ocrWorkerRunner && m_ocrWorkerRunner->options().stopServerWhenDone;
    m_ocrServerRecord.reset();
    if (stopServer && record)
        stopSpecificServer(record);
    finishOcrUi();
    if (result.cancelled) {
        m_status->showMessage(QStringLiteral("OCR cancelled."));
        log(QStringLiteral("[OCR] Cancelled. Manifest: %1").arg(result.manifestPath));
        return;
    }
    m_status->showMessage(QStringLiteral("OCR complete: %1/%2 pages").arg(result.completedPages).arg(result.totalPages));
    log(QStringLiteral("[OCR] Complete: %1/%2 pages, %3 failed. Output: %4")
            .arg(result.completedPages)
            .arg(result.totalPages)
            .arg(result.failedPages)
            .arg(result.jobDir));
    QMessageBox box(this);
    box.setWindowTitle(QStringLiteral("OCR complete"));
    box.setIcon(result.failedPages ? QMessageBox::Warning : QMessageBox::Information);
    box.setText(QStringLiteral("Processed %1 of %2 pages.\nFailed pages: %3\n\nOutput:\n%4")
                    .arg(result.completedPages)
                    .arg(result.totalPages)
                    .arg(result.failedPages)
                    .arg(result.jobDir));
    QPushButton *openButton = box.addButton(QStringLiteral("Open output folder"), QMessageBox::ActionRole);
    box.addButton(QMessageBox::Close);
    box.exec();
    if (box.clickedButton() == openButton)
        openLocalFolder(result.jobDir);
}

void MainWindow::onOcrFailed(const QString &message)
{
    const auto record = m_ocrServerRecord;
    const bool stopServer = !m_ocrWorkerRunner || m_ocrWorkerRunner->options().stopServerWhenDone;
    m_ocrServerRecord.reset();
    if (stopServer && record)
        stopSpecificServer(record);
    finishOcrUi();
    m_status->showMessage(QStringLiteral("OCR failed."));
    log(QStringLiteral("[OCR] Failed: %1").arg(message));
    QMessageBox::critical(this, QStringLiteral("OCR failed"), message);
}

void MainWindow::onOcrThreadFinished()
{
    QThread *thread = m_ocrThread;
    m_ocrWorkerRunner.reset();
    m_ocrThread = nullptr;
    m_ocrServerRecord.reset();
    if (thread)
        thread->deleteLater();
    setOcrControlsLocked(false);
    if (m_currentEntry)
        updateCheckboxes(*m_currentEntry);
    enableLaunchWhenIdle();
}

void MainWindow::finishOcrUi()
{
    QPointer<OcrProgressDialog> dialog = m_ocrProgressDialog;
    m_ocrProgressDialog = nullptr;
    if (dialog) {
        dialog->markFinished();
        dialog->close();
        dialog->deleteLater();
    }
}

void MainWindow::failPendingOcr(const std::shared_ptr<ServerRecord> &record, const QString &message)
{
    if (!record || record != m_ocrServerRecord || record->ocrStarted)
        return;
    if (const auto pending = std::move(record->ocrPreparedRunner)) {
        pending->cancel();
        pending->finalizePrepared(QStringLiteral("failed"), message);
    }
    record->ocrPreparedRunner.reset();
    finishOcrUi();
    m_ocrServerRecord.reset();
    setOcrControlsLocked(false);
    if (m_currentEntry)
        updateCheckboxes(*m_currentEntry);
    enableLaunchWhenIdle();
    log(QStringLiteral("[OCR] %1").arg(message));
    QMessageBox::critical(this, QStringLiteral("OCR could not start"), message);
}

// _stop_all_servers: cancel the OCR job (running) or release the pending one.
void MainWindow::cancelOcrForStopAll()
{
    if (m_ocrWorkerRunner) {
        m_ocrWorkerRunner->cancel();
        return;
    }
    if (m_ocrServerRecord) {
        if (const auto pending = std::move(m_ocrServerRecord->ocrPreparedRunner)) {
            pending->cancel();
            pending->finalizePrepared(QStringLiteral("cancelled"), QStringLiteral("OCR cancelled while stopping all servers"));
        }
        m_ocrServerRecord->ocrPreparedRunner.reset();
        m_ocrServerRecord.reset();
        finishOcrUi();
        setOcrControlsLocked(false);
    }
}

bool MainWindow::stopOcrForQuit()
{
    if (m_ocrThread == nullptr)
        return true;
    if (m_ocrWorkerRunner)
        m_ocrWorkerRunner->cancel();
    // HTTP aborts within one 50 ms slice; LibreOffice is killed on a helper.
    if (!m_ocrThread->wait(20000))
        return false;
    QThread *thread = m_ocrThread;
    m_ocrThread = nullptr;
    m_ocrWorkerRunner.reset();
    thread->deleteLater();
    return true;
}

} // namespace autotuner::gui
