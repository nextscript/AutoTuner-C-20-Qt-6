#pragma once
// Ports of qt_launcher._LoraConfigDialog and _LiveLoraDialog (5.7.9).

#include "gguf/ModelEntry.h"

#include <QDialog>

#include <functional>
#include <optional>

class QDoubleSpinBox;
class QLabel;
class QNetworkAccessManager;
class QPushButton;
class QVBoxLayout;

namespace autotuner::gui {

class ToggleSwitch;

// GET /lora-adapters of a running llama-server; with a non-empty `scales`
// array ([{"id", "scale"}]) these are POSTed first. `done` runs on the caller's
// thread with the normalised adapter list, or nullopt and an error text. It is
// not called once `context` is gone.
void requestLoraAdapters(QNetworkAccessManager *net, QObject *context, const QString &baseUrl, const QString &apiKey,
                         const Json &scales, int timeoutMs,
                         std::function<void(const std::optional<Json> &adapters, const QString &error)> done);

// Chooses the adapters to load, their scales and the preload mode.
class LoraConfigDialog : public QDialog {
    Q_OBJECT
public:
    explicit LoraConfigDialog(const gguf::ModelEntry &entry, QWidget *parent = nullptr);
    void addAdapter(const QString &path, bool loaded, bool enabled, double scale);
    void preloadAllCompatible();
    void clearAll();
    QList<gguf::LoraAdapterSpec> adapters() const;
    bool initWithoutApply() const;

    struct Row {
        QString path;
        bool compatible = false;
        ToggleSwitch *load = nullptr;
        ToggleSwitch *active = nullptr;
        QDoubleSpinBox *scale = nullptr;
    };
    const QList<Row> &rows() const { return m_rows; }

private:
    void browse();
    void syncRows();
    gguf::ModelEntry m_entry;
    QList<Row> m_rows;
    QVBoxLayout *m_list = nullptr;
    QLabel *m_empty = nullptr;
    ToggleSwitch *m_init = nullptr;
};

// Changes the scales of the adapters a running server has loaded.
class LiveLoraDialog : public QDialog {
    Q_OBJECT
public:
    LiveLoraDialog(const QString &title, const QString &baseUrl, const QString &apiKey,
                   std::function<void(const Json &)> onUpdated, QWidget *parent = nullptr);

private:
    struct Row {
        long long id = 0;
        ToggleSwitch *active = nullptr;
        QDoubleSpinBox *scale = nullptr;
    };
    void refresh();
    void send(const Json &scales);
    void populate(const Json &adapters);
    void setActionsEnabled(bool enabled);

    QString m_baseUrl;
    QString m_apiKey;
    std::function<void(const Json &)> m_onUpdated;
    QNetworkAccessManager *m_net = nullptr;
    QList<Row> m_rows;
    QLabel *m_status = nullptr;
    QVBoxLayout *m_list = nullptr;
    QPushButton *m_refresh = nullptr;
    QPushButton *m_disableAll = nullptr;
    QPushButton *m_apply = nullptr;
};

} // namespace autotuner::gui
