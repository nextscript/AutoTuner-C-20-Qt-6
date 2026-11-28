#pragma once
// Ports of qt_launcher._OcrSetupDialog (document inputs and the shared OCR
// pipeline options) and _OcrProgressDialog (non-modal progress with cancel).

#include "gguf/ModelEntry.h"
#include "ocr/OcrModels.h"
#include "ocr/OcrWorkflow.h"

#include <QDialog>

class QCheckBox;
class QComboBox;
class QDialogButtonBox;
class QLabel;
class QLineEdit;
class QListWidget;
class QProgressBar;
class QPushButton;
class QSpinBox;
class QTextEdit;

namespace autotuner::gui {

class OcrSetupDialog : public QDialog {
    Q_OBJECT
public:
    explicit OcrSetupDialog(const gguf::ModelEntry &model, QWidget *parent = nullptr);

    static QString defaultOutputDir();
    void addPath(const QString &path);
    ocr::OcrJobOptions options() const;

    QListWidget *inputList = nullptr;
    QLineEdit *outputEdit = nullptr;
    QTextEdit *promptEdit = nullptr;
    QLineEdit *pagesEdit = nullptr;
    QSpinBox *dpiSpin = nullptr;
    QSpinBox *tokensSpin = nullptr;
    QComboBox *formatCombo = nullptr;
    QCheckBox *keepRendered = nullptr;
    QCheckBox *keepGrounding = nullptr;
    QCheckBox *stopServer = nullptr;
    QDialogButtonBox *buttons = nullptr;

private:
    void addFiles();
    void addFolder();
    void removeSelected();
    void browseOutput();
    void validateAndAccept();

    ocr::OcrModelPreset m_preset;
};

class OcrProgressDialog : public QDialog {
    Q_OBJECT
public:
    explicit OcrProgressDialog(QWidget *parent = nullptr);
    void updateProgress(const QString &stage, int current, int total, const QString &message);
    void markFinished();

    QLabel *statusLabel = nullptr;
    QProgressBar *progressBar = nullptr;
    QPushButton *cancelButton = nullptr;

signals:
    void cancelRequested();

protected:
    void closeEvent(QCloseEvent *event) override;

private:
    void requestCancel();
    bool m_finished = false;
};

} // namespace autotuner::gui
