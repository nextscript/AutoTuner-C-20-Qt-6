// Engram / per-layer embedding selector (native-only).
//
// The row sits in "Launch options" under mmproj/draft and works in Auto and
// Manual mode. Files come from gguf::scanEngramFiles (header reads in a
// background task); a generation counter drops results of a model that is no
// longer selected. The choice is stored per model (settings
// "engram_selection") as a main-window option like mmproj/draft, not inside
// Expert snapshots, so Copy/Paste/Reset of Expert settings never changes it.

#include "gui/MainWindow.h"

#include "gui/GuiCommon.h"
#include "gui/LanguageUi.h"
#include "tuning/CommandFlags.h"

#include <QComboBox>
#include <QDir>
#include <QFileInfo>
#include <QFutureWatcher>
#include <QHBoxLayout>
#include <QLabel>
#include <QPushButton>
#include <QStandardItemModel>
#include <QVBoxLayout>
#include <QtConcurrent/QtConcurrentRun>

#include <algorithm>

namespace autotuner::gui {

namespace {

const QString kMissingData = QStringLiteral("<missing>");
const QString kPleExplanation =
    QStringLiteral("Loads an external per-layer embedding file supported by the selected model and llama.cpp runtime.");

struct EngramJobResult {
    gguf::EngramScan scan;
    int runtimeSupport = -1; // 1 supported, 0 not supported, -1 not verified
    QString runtimeNote;
};

// --ple support of the selected binary, from its own --help. The option must
// be listed AND described as extra GGUF shards / per-layer embeddings; any
// other meaning is treated as "not verified" rather than guessed.
std::pair<int, QString> probePleSupport(const QString &binary)
{
    if (binary.isEmpty())
        return {-1, QStringLiteral("Runtime support not verified (no llama-server selected).")};
    const auto flags = tuning::probeSupportedFlags(binary);
    if (!flags)
        return {-1, QStringLiteral("Runtime support not verified (the llama-server --help could not be read).")};
    if (!flags->contains(QStringLiteral("--ple")))
        return {0, QStringLiteral("The selected llama-server does not support --ple.")};
    for (const auto &opt : tuning::probeServerHelpOptions(binary)) {
        if (!opt.flags.contains(QStringLiteral("--ple")))
            continue;
        const QString d = opt.description.toLower();
        if (d.contains(QLatin1String("shard")) || d.contains(QLatin1String("per-layer"))
            || d.contains(QLatin1String("per layer")))
            return {1, QString()};
        return {-1, QStringLiteral("Runtime support not verified: --ple has an unexpected description in this build.")};
    }
    return {-1, QStringLiteral("Runtime support not verified.")};
}

QString statusText(gguf::EngramStatus s)
{
    switch (s) {
    case gguf::EngramStatus::Compatible:
        return QStringLiteral("compatible");
    case gguf::EngramStatus::Unverified:
        return QStringLiteral("compatibility not verified");
    case gguf::EngramStatus::Incompatible:
        return QStringLiteral("incompatible");
    case gguf::EngramStatus::Unreadable:
        return QStringLiteral("unreadable");
    }
    return {};
}

} // namespace

void MainWindow::buildEngramRow(QVBoxLayout *layout)
{
    m_engramRow = new QWidget;
    auto *outer = new QVBoxLayout(m_engramRow);
    outer->setContentsMargins(0, 0, 0, 0);
    outer->setSpacing(2);
    auto *row = new QHBoxLayout;
    row->setContentsMargins(0, 0, 0, 0);
    row->setSpacing(4);
    row->addWidget(new QLabel(QStringLiteral("Engram / Per-Layer Embeddings:")));
    m_cbEngram = new QComboBox;
    const QString tip = settingTooltip(
        kPleExplanation,
        QStringLiteral("Lists the .gguf_file / .gguf files in the engram folder next to the model. The chosen file is "
                       "passed as --ple and replaces the per-layer embedding table of the model; None passes nothing. "
                       "Nothing is chosen automatically. The choice is remembered per model and takes effect at the "
                       "next server start."));
    m_cbEngram->setToolTip(tip);
    m_engramRow->setToolTip(tip);
    connect(m_cbEngram, &QComboBox::currentIndexChanged, this, &MainWindow::onEngramChanged);
    row->addWidget(m_cbEngram, 1);
    m_btnEngramRefresh = new QPushButton(QStringLiteral("Refresh"));
    m_btnEngramRefresh->setToolTip(QStringLiteral("Scan the engram folder again."));
    connect(m_btnEngramRefresh, &QPushButton::clicked, this, &MainWindow::startEngramScan);
    row->addWidget(m_btnEngramRefresh);
    outer->addLayout(row);
    m_engramStatus = new QLabel;
    m_engramStatus->setWordWrap(true);
    outer->addWidget(m_engramStatus);
    m_engramRow->setVisible(false);
    layout->addWidget(m_engramRow);
}

void MainWindow::startEngramScan()
{
    const quint64 generation = ++m_engramGeneration;
    if (!m_currentEntry) {
        m_engramScan.reset();
        if (m_engramRow)
            m_engramRow->setVisible(false);
        return;
    }
    const QString path = m_currentEntry->path;
    const Json metadata = m_currentEntry->metadata;
    QString binary;
    try {
        binary = resolveBinary(profileFor(*m_currentEntry), false, m_currentEntry->name);
    } catch (const std::exception &) {
        binary.clear();
    }
    // Same model again (preview refresh): re-apply the last scan at once so
    // the preview never shows a state without the selected file.
    if (m_engramScan && m_engramScan->modelPath == path && sender() != m_btnEngramRefresh)
        populateEngramCombo(*m_engramScan, m_engramRuntimeSupport, m_engramRuntimeNote);
    m_btnEngramRefresh->setEnabled(false);
    auto *watcher = new QFutureWatcher<EngramJobResult>(this);
    connect(watcher, &QFutureWatcher<EngramJobResult>::finished, this, [this, watcher, generation, path] {
        const EngramJobResult r = watcher->result();
        watcher->deleteLater();
        if (generation != m_engramGeneration || !m_currentEntry || m_currentEntry->path != path)
            return; // a newer selection or scan owns the row
        m_btnEngramRefresh->setEnabled(true);
        populateEngramCombo(r.scan, r.runtimeSupport, r.runtimeNote);
    });
    watcher->setFuture(QtConcurrent::run([path, metadata, binary] {
        EngramJobResult r;
        // Scan against the unmodified model metadata (no earlier PLE override).
        Json md = metadata;
        if (md.is_object() && md.contains("__ple_base_lazy__")) {
            const auto base = py::toInt(md["__ple_base_lazy__"]).value_or(0);
            if (base > 0)
                md["__read_lazy_tensor_bytes__"] = base;
            else
                md.erase("__read_lazy_tensor_bytes__");
        }
        r.scan = gguf::scanEngramFiles(path, md);
        if (!r.scan.candidates.isEmpty()) {
            const auto [support, note] = probePleSupport(binary);
            r.runtimeSupport = support;
            r.runtimeNote = note;
        }
        return r;
    }));
}

void MainWindow::populateEngramCombo(const gguf::EngramScan &scan, int runtimeSupport, const QString &runtimeNote)
{
    if (!m_currentEntry)
        return;
    m_engramScan = scan;
    m_engramRuntimeSupport = runtimeSupport;
    m_engramRuntimeNote = runtimeNote;
    const auto saved = settings::getEngramSelection(m_currentEntry->name);
    const bool savedFile = saved && !saved->none;
    const gguf::EngramChoice choice =
        saved ? gguf::resolveEngramChoice(scan, saved->none, saved->relativePath, saved->absolutePath, saved->sizeBytes)
              : gguf::EngramChoice{};

    for (const QString &note : scan.notes)
        log(QStringLiteral("[Engram] %1").arg(note));

    if (scan.candidates.isEmpty() && !savedFile) {
        gguf::applyEngramSelection(*m_currentEntry, nullptr);
        m_engramRow->setVisible(false);
        return;
    }

    m_cbEngram->blockSignals(true);
    m_cbEngram->clear();
    m_cbEngram->addItem(gui::tr(QStringLiteral("None")), QString());
    m_cbEngram->setItemData(0, gui::tr(QStringLiteral("No external per-layer embedding file (no --ple).")),
                            Qt::ToolTipRole);
    auto *model = qobject_cast<QStandardItemModel *>(m_cbEngram->model());
    const QString warn = QString::fromUtf8("⚠ ");
    for (const auto &c : scan.candidates) {
        QString label = c.displayName;
        if (c.status == gguf::EngramStatus::Unverified)
            label = warn + label;
        else if (!c.selectable())
            label = QString::fromUtf8("⛔ ") + label + QStringLiteral("  [%1]").arg(gui::tr(statusText(c.status)));
        m_cbEngram->addItem(label, c.absolutePath);
        const int idx = m_cbEngram->count() - 1;
        m_cbEngram->setItemData(
            idx,
            QStringLiteral("%1\n%2: %3\n%4: %5 (%6)\n%7\n\n%8")
                .arg(QDir::toNativeSeparators(c.absolutePath), gui::tr(QStringLiteral("Size")), gguf::formatGiB(c.fileSizeBytes),
                     gui::tr(QStringLiteral("Status")), gui::tr(statusText(c.status)),
                     c.quantFromTensor ? gui::tr(QStringLiteral("quant from tensor type"))
                                       : gui::tr(QStringLiteral("quant from file name")),
                     c.statusDetail, gui::tr(kPleExplanation)),
            Qt::ToolTipRole);
        if (!c.selectable() && model)
            if (QStandardItem *item = model->item(idx))
                item->setEnabled(false);
    }
    int chosen = 0;
    if (choice.kind == gguf::EngramChoice::Candidate && scan.candidates[choice.index].selectable()) {
        chosen = choice.index + 1;
    } else if (choice.kind == gguf::EngramChoice::Missing
               || (choice.kind == gguf::EngramChoice::Candidate && !scan.candidates[choice.index].selectable())) {
        const QString name = choice.kind == gguf::EngramChoice::Missing ? choice.missingName
                                                                       : scan.candidates[choice.index].fileName;
        m_cbEngram->addItem(warn + gui::tr(QStringLiteral("Saved file missing or changed: %1")).arg(name), kMissingData);
        chosen = m_cbEngram->count() - 1;
    }
    m_cbEngram->setCurrentIndex(chosen);
    // Without --ple support the row is disabled, unless a file is still
    // selected: then None must stay reachable (the start is blocked until).
    m_cbEngram->setEnabled(runtimeSupport != 0 || chosen != 0);
    m_cbEngram->blockSignals(false);

    QStringList status;
    const int usable = int(std::count_if(scan.candidates.begin(), scan.candidates.end(),
                                         [](const auto &c) { return c.selectable(); }));
    status << gui::tr(QStringLiteral("%1 Engram file(s) detected")).arg(scan.candidates.size());
    if (usable != scan.candidates.size())
        status << gui::tr(QStringLiteral("%1 not usable")).arg(scan.candidates.size() - usable);
    if (!runtimeNote.isEmpty())
        status << gui::tr(runtimeNote);
    if (m_cbEngram->currentData().toString() == kMissingData)
        status << gui::tr(QStringLiteral("The saved file is missing: choose another file or None before starting."));
    m_engramStatus->setText(status.join(QStringLiteral(" · ")));
    m_engramRow->setVisible(true);
    onEngramChanged(m_cbEngram->currentIndex());
}

void MainWindow::onEngramChanged(int index)
{
    if (!m_currentEntry || index < 0 || !m_engramScan)
        return;
    const QString itemPath = m_cbEngram->itemData(index).toString();
    const std::optional<QString> before = m_currentEntry->ple;
    if (itemPath == kMissingData) {
        // Keep the saved path so the launch is refused until the user decides.
        const auto saved = settings::getEngramSelection(m_currentEntry->name);
        gguf::applyEngramSelection(*m_currentEntry, nullptr);
        if (saved && !saved->none)
            m_currentEntry->ple = saved->absolutePath.isEmpty()
                                      ? QDir(gguf::engramModelFolder(m_currentEntry->path)).filePath(saved->relativePath)
                                      : saved->absolutePath;
    } else if (itemPath.isEmpty()) {
        gguf::applyEngramSelection(*m_currentEntry, nullptr);
        if (!m_cbEngram->signalsBlocked() && sender() == m_cbEngram)
            settings::setEngramSelection(m_currentEntry->name, settings::EngramSelection{true, {}, {}, 0});
    } else {
        for (const auto &c : m_engramScan->candidates) {
            if (c.absolutePath != itemPath)
                continue;
            gguf::applyEngramSelection(*m_currentEntry, &c);
            if (sender() == m_cbEngram)
                settings::setEngramSelection(m_currentEntry->name,
                                             settings::EngramSelection{false, c.relativePath, c.absolutePath, c.fileSizeBytes});
            break;
        }
    }
    if (before != m_currentEntry->ple && sender() == m_cbEngram) {
        log(m_currentEntry->ple ? QStringLiteral("[Engram] %1: --ple %2")
                                      .arg(m_currentEntry->name, QDir::toNativeSeparators(*m_currentEntry->ple))
                                : QStringLiteral("[Engram] %1: no external per-layer embeddings").arg(m_currentEntry->name));
        if (!m_servers.isEmpty())
            log(QStringLiteral("[Engram] Running servers keep their file; the change applies at the next start."));
    }
    refreshConfigPreview();
}

void MainWindow::applySavedEngram(gguf::ModelEntry &entry) const
{
    if (m_currentEntry && m_currentEntry->path == entry.path) {
        // The main window already resolved it (including a missing file).
        entry.ple = m_currentEntry->ple;
        entry.sizeBytes = m_currentEntry->sizeBytes;
        entry.metadata = m_currentEntry->metadata;
        return;
    }
    const auto saved = settings::getEngramSelection(entry.name);
    if (!saved || saved->none)
        return;
    const gguf::EngramScan scan = gguf::scanEngramFiles(entry.path, entry.metadata);
    const auto choice =
        gguf::resolveEngramChoice(scan, false, saved->relativePath, saved->absolutePath, saved->sizeBytes);
    if (choice.kind == gguf::EngramChoice::Candidate && scan.candidates[choice.index].selectable())
        gguf::applyEngramSelection(entry, &scan.candidates[choice.index]);
    else
        entry.ple = saved->absolutePath; // missing: the command builder refuses it explicitly
}

} // namespace autotuner::gui
