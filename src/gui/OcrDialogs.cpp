#include "gui/OcrDialogs.h"

#include "core/AppPaths.h"
#include "core/PyCompat.h"
#include "settings/AppSettings.h"

#include <QAbstractItemView>
#include <QCheckBox>
#include <QCloseEvent>
#include <QComboBox>
#include <QDialogButtonBox>
#include <QDir>
#include <QFileDialog>
#include <QFileInfo>
#include <QGridLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QMessageBox>
#include <QProgressBar>
#include <QPushButton>
#include <QSpinBox>
#include <QTextEdit>
#include <QVBoxLayout>

#include <algorithm>

namespace autotuner::gui {

OcrSetupDialog::OcrSetupDialog(const gguf::ModelEntry &model, QWidget *parent)
    : QDialog(parent), m_preset(ocr::ocrModelPreset(model))
{
    setWindowTitle(QStringLiteral("OCR – %1").arg(m_preset.label));
    setModal(true);
    resize(760, 660);

    auto *layout = new QVBoxLayout(this);
    auto *title = new QLabel(QStringLiteral("<b>%1</b><br>Images are normalized directly; PDF pages are rendered locally; "
                                            "Word/Office files are converted through LibreOffice first.")
                                 .arg(py::htmlEscape(model.name)));
    title->setWordWrap(true);
    layout->addWidget(title);
    if (!m_preset.notes.isEmpty()) {
        auto *note = new QLabel(m_preset.notes);
        note->setWordWrap(true);
        note->setObjectName(QStringLiteral("mutedLabel"));
        layout->addWidget(note);
    }

    auto *inputGroup = new QGroupBox(QStringLiteral("Input files and folders"));
    auto *inputLayout = new QVBoxLayout(inputGroup);
    inputList = new QListWidget;
    inputList->setSelectionMode(QAbstractItemView::ExtendedSelection);
    inputList->setAccessibleName(QStringLiteral("OCR input files and folders"));
    inputLayout->addWidget(inputList, 1);
    auto *inputButtons = new QHBoxLayout;
    auto *addFilesButton = new QPushButton(QString::fromUtf8("Add files…"));
    auto *addFolderButton = new QPushButton(QString::fromUtf8("Add folder…"));
    auto *removeButton = new QPushButton(QStringLiteral("Remove selected"));
    auto *clearButton = new QPushButton(QStringLiteral("Clear"));
    connect(addFilesButton, &QPushButton::clicked, this, &OcrSetupDialog::addFiles);
    connect(addFolderButton, &QPushButton::clicked, this, &OcrSetupDialog::addFolder);
    connect(removeButton, &QPushButton::clicked, this, &OcrSetupDialog::removeSelected);
    connect(clearButton, &QPushButton::clicked, inputList, &QListWidget::clear);
    for (QPushButton *b : {addFilesButton, addFolderButton, removeButton, clearButton})
        inputButtons->addWidget(b);
    inputButtons->addStretch(1);
    inputLayout->addLayout(inputButtons);
    layout->addWidget(inputGroup, 1);

    auto *optionsGroup = new QGroupBox(QStringLiteral("Output and OCR options"));
    auto *grid = new QGridLayout(optionsGroup);
    outputEdit = new QLineEdit(defaultOutputDir());
    outputEdit->setAccessibleName(QStringLiteral("OCR output folder"));
    auto *browseButton = new QPushButton(QString::fromUtf8("Browse…"));
    connect(browseButton, &QPushButton::clicked, this, &OcrSetupDialog::browseOutput);
    grid->addWidget(new QLabel(QStringLiteral("Output folder:")), 0, 0);
    grid->addWidget(outputEdit, 0, 1, 1, 3);
    grid->addWidget(browseButton, 0, 4);

    promptEdit = new QTextEdit;
    promptEdit->setPlainText(m_preset.prompt);
    promptEdit->setMaximumHeight(72);
    promptEdit->setAccessibleName(QStringLiteral("OCR prompt"));
    grid->addWidget(new QLabel(QStringLiteral("Prompt:")), 1, 0, Qt::AlignTop);
    grid->addWidget(promptEdit, 1, 1, 1, 4);

    pagesEdit = new QLineEdit;
    pagesEdit->setPlaceholderText(QStringLiteral("all pages, or e.g. 1-3,5"));
    dpiSpin = new QSpinBox;
    dpiSpin->setRange(72, 600);
    dpiSpin->setValue(220);
    dpiSpin->setSuffix(QStringLiteral(" DPI"));
    tokensSpin = new QSpinBox;
    tokensSpin->setRange(1, 32768);
    tokensSpin->setValue(m_preset.maxTokens);
    tokensSpin->setSingleStep(512);
    formatCombo = new QComboBox;
    formatCombo->addItem(QStringLiteral("Markdown (.md)"), QStringLiteral("markdown"));
    formatCombo->addItem(QStringLiteral("Plain text (.txt)"), QStringLiteral("text"));
    grid->addWidget(new QLabel(QStringLiteral("PDF pages:")), 2, 0);
    grid->addWidget(pagesEdit, 2, 1);
    grid->addWidget(new QLabel(QStringLiteral("Render:")), 2, 2);
    grid->addWidget(dpiSpin, 2, 3);
    grid->addWidget(new QLabel(QStringLiteral("Max tokens/page:")), 3, 0);
    grid->addWidget(tokensSpin, 3, 1);
    grid->addWidget(new QLabel(QStringLiteral("Format:")), 3, 2);
    grid->addWidget(formatCombo, 3, 3);

    keepRendered = new QCheckBox(QStringLiteral("Keep rendered/normalized page PNG files"));
    keepGrounding = new QCheckBox(QStringLiteral("Keep model grounding tags and bounding-box coordinates"));
    keepGrounding->setChecked(!m_preset.stripGrounding);
    stopServer = new QCheckBox(QStringLiteral("Stop the OCR server when the job finishes"));
    stopServer->setChecked(true);
    grid->addWidget(keepRendered, 4, 0, 1, 5);
    grid->addWidget(keepGrounding, 5, 0, 1, 5);
    grid->addWidget(stopServer, 6, 0, 1, 5);
    layout->addWidget(optionsGroup);

    buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel);
    buttons->button(QDialogButtonBox::Ok)->setText(QStringLiteral("Start OCR"));
    connect(buttons, &QDialogButtonBox::accepted, this, &OcrSetupDialog::validateAndAccept);
    connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
    layout->addWidget(buttons);
}

QString OcrSetupDialog::defaultOutputDir()
{
    const QString documents = QDir(pyHome()).filePath(QStringLiteral("Documents"));
    const QString root = QFileInfo(documents).isDir() ? documents : pyHome();
    return settings::pathStr(QDir(root).filePath(QStringLiteral("AutoTuner-OCR")));
}

void OcrSetupDialog::addPath(const QString &path)
{
    const QString expanded = settings::pathStr(expandUser(path));
    const QString normalized = settings::normcase(expanded);
    for (int i = 0; i < inputList->count(); ++i)
        if (settings::normcase(inputList->item(i)->text()) == normalized)
            return;
    inputList->addItem(expanded);
}

void OcrSetupDialog::addFiles()
{
    QStringList all = ocr::kImageExtensions + ocr::kPdfExtensions + ocr::kOfficeExtensions;
    std::sort(all.begin(), all.end(), [](const QString &a, const QString &b) { return py::less(a, b); });
    QStringList patterns;
    for (const QString &ext : all)
        patterns << QLatin1Char('*') + ext;
    const QStringList files = QFileDialog::getOpenFileNames(
        this, QStringLiteral("Select OCR documents"), pyHome(),
        QStringLiteral("OCR documents (%1);;All files (*)").arg(patterns.join(QLatin1Char(' '))));
    for (const QString &path : files)
        addPath(path);
}

void OcrSetupDialog::addFolder()
{
    const QString path = QFileDialog::getExistingDirectory(this, QStringLiteral("Select OCR input folder"), pyHome());
    if (!path.isEmpty())
        addPath(path);
}

void OcrSetupDialog::removeSelected()
{
    for (QListWidgetItem *item : inputList->selectedItems())
        delete inputList->takeItem(inputList->row(item));
}

void OcrSetupDialog::browseOutput()
{
    QString current = outputEdit->text().trimmed();
    if (current.isEmpty())
        current = defaultOutputDir();
    const QString path = QFileDialog::getExistingDirectory(this, QStringLiteral("Select OCR output folder"), current);
    if (!path.isEmpty())
        outputEdit->setText(path);
}

void OcrSetupDialog::validateAndAccept()
{
    if (inputList->count() == 0) {
        QMessageBox::warning(this, QStringLiteral("OCR"), QStringLiteral("Add at least one input file or folder."));
        return;
    }
    if (outputEdit->text().trimmed().isEmpty()) {
        QMessageBox::warning(this, QStringLiteral("OCR"), QStringLiteral("Choose an output folder."));
        return;
    }
    if (promptEdit->toPlainText().trimmed().isEmpty() && !m_preset.prompt.isEmpty()) {
        const auto answer = QMessageBox::question(this, QStringLiteral("Empty OCR prompt"),
                                                  QStringLiteral("The prompt is empty. Continue anyway?"),
                                                  QMessageBox::Yes | QMessageBox::No, QMessageBox::No);
        if (answer != QMessageBox::Yes)
            return;
    }
    accept();
}

ocr::OcrJobOptions OcrSetupDialog::options() const
{
    ocr::OcrJobOptions o;
    for (int i = 0; i < inputList->count(); ++i)
        o.inputs << inputList->item(i)->text();
    o.outputDir = outputEdit->text().trimmed();
    o.prompt = promptEdit->toPlainText().trimmed();
    o.maxTokens = tokensSpin->value();
    o.dpi = dpiSpin->value();
    o.pageRange = pagesEdit->text().trimmed();
    o.outputFormat = formatCombo->currentData().toString();
    o.keepRendered = keepRendered->isChecked();
    o.stripGrounding = !keepGrounding->isChecked();
    o.stopServerWhenDone = stopServer->isChecked();
    return o.normalized();
}

OcrProgressDialog::OcrProgressDialog(QWidget *parent) : QDialog(parent)
{
    setWindowTitle(QStringLiteral("AutoTuner OCR"));
    setModal(false);
    setMinimumWidth(560);
    auto *layout = new QVBoxLayout(this);
    statusLabel = new QLabel(QString::fromUtf8("Starting llama-server and loading the OCR model…"));
    statusLabel->setWordWrap(true);
    layout->addWidget(statusLabel);
    progressBar = new QProgressBar;
    progressBar->setRange(0, 0);
    layout->addWidget(progressBar);
    cancelButton = new QPushButton(QStringLiteral("Cancel OCR"));
    connect(cancelButton, &QPushButton::clicked, this, &OcrProgressDialog::requestCancel);
    layout->addWidget(cancelButton, 0, Qt::AlignRight);
}

void OcrProgressDialog::requestCancel()
{
    cancelButton->setEnabled(false);
    statusLabel->setText(QString::fromUtf8("Cancelling OCR and releasing resources…"));
    emit cancelRequested();
}

void OcrProgressDialog::updateProgress(const QString &, int current, int total, const QString &message)
{
    statusLabel->setText(message);
    if (total > 0) {
        progressBar->setRange(0, total);
        progressBar->setValue(current);
    } else {
        progressBar->setRange(0, 0);
    }
}

void OcrProgressDialog::markFinished()
{
    m_finished = true;
    cancelButton->setEnabled(false);
}

void OcrProgressDialog::closeEvent(QCloseEvent *event)
{
    if (!m_finished) {
        requestCancel();
        event->ignore();
        return;
    }
    QDialog::closeEvent(event);
}

} // namespace autotuner::gui
