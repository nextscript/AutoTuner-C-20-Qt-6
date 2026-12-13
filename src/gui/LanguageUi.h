#pragma once
// Widget layer of localization.LanguageManager: live retranslation of the
// widget tree (window titles, tooltips, accessible names, button/label/group
// texts, placeholders, menus, actions) and an application event filter that
// translates every newly shown dialog.

#include "localization/LanguagePack.h"

#include <QObject>
#include <QPointer>

class QApplication;
class QWidget;

namespace autotuner::gui {

class LanguageManager : public QObject {
    Q_OBJECT
public:
    LanguageManager(const QString &builtinDir, const QString &userDir, QObject *parent = nullptr);
    ~LanguageManager() override;

    l10n::LanguageCatalog &catalog() { return m_catalog; }
    QString select(const QString &qualifiedId) { return m_catalog.select(qualifiedId); }
    QString currentId() const { return m_catalog.currentId(); }
    QString translate(const QString &source) const { return m_catalog.translate(source); }
    QString translateTooltip(const QString &text) const { return m_catalog.translateTooltip(text); }

    void install(QApplication *app);
    void uninstall();
    void applyAll();
    void applyTo(QWidget *root);

protected:
    bool eventFilter(QObject *watched, QEvent *event) override;

private:
    l10n::LanguageCatalog m_catalog;
    QPointer<QApplication> m_app;
};

// localization.translate(): the active manager's translation, else identity.
QString tr(const QString &source);

// Translates messages that were composed elsewhere from a template ("%1 is
// locked at %2"): the template is looked up among the pack's keys, and the
// inserted parts are translated the same way. Unknown text stays as it is.
QString trFormatted(const QString &text);

} // namespace autotuner::gui
