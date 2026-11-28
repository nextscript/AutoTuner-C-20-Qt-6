#include "gui/LanguageUi.h"

#include <QAbstractButton>
#include <QAction>
#include <QApplication>
#include <QEvent>
#include <QGroupBox>
#include <QLabel>
#include <QLineEdit>
#include <QMenu>
#include <QTextEdit>
#include <QTimer>
#include <QVariant>
#include <QWidget>

#include <functional>

namespace autotuner::gui {

namespace {

LanguageManager *g_active = nullptr;

// State lives on the QObject itself (dynamic property), mirroring the Python
// "_autotuner_i18n_state" attribute: (source text, last translation).
void translateProperty(QObject *obj, const char *key, const QString &current, const std::function<void(const QString &)> &setter,
                       const std::function<QString(const QString &)> &translator)
{
    if (current.isEmpty())
        return;
    const QByteArray prop = QByteArray("_autotuner_i18n_") + key;
    QStringList state = obj->property(prop.constData()).toStringList();
    QString source = current;
    if (state.size() == 2) {
        source = state[0];
        if (current != state[1])
            source = current;
    }
    const QString translated = translator(source);
    if (current != translated)
        setter(translated);
    obj->setProperty(prop.constData(), QStringList{source, translated});
}

} // namespace

QString tr(const QString &source)
{
    return g_active ? g_active->translate(source) : source;
}

LanguageManager::LanguageManager(const QString &builtinDir, const QString &userDir, QObject *parent)
    : QObject(parent), m_catalog(builtinDir, userDir)
{
}

LanguageManager::~LanguageManager()
{
    uninstall();
}

void LanguageManager::install(QApplication *app)
{
    g_active = this;
    if (m_app == app)
        return;
    if (m_app)
        m_app->removeEventFilter(this);
    m_app = app;
    app->installEventFilter(this);
}

void LanguageManager::uninstall()
{
    if (g_active == this)
        g_active = nullptr;
    if (m_app)
        m_app->removeEventFilter(this);
    m_app = nullptr;
}

bool LanguageManager::eventFilter(QObject *watched, QEvent *event)
{
    if (event->type() == QEvent::Show && watched->isWidgetType()) {
        auto *widget = static_cast<QWidget *>(watched);
        applyTo(widget);
        QPointer<QWidget> guard(widget);
        QTimer::singleShot(0, this, [this, guard] {
            if (guard)
                applyTo(guard);
        });
    }
    return false;
}

void LanguageManager::applyAll()
{
    if (!m_app)
        return;
    for (QWidget *w : QApplication::topLevelWidgets())
        applyTo(w);
}

void LanguageManager::applyTo(QWidget *root)
{
    if (!root)
        return;
    QList<QObject *> objects{root};
    objects << root->findChildren<QObject *>();
    const auto plain = [this](const QString &s) { return translate(s); };
    const auto tip = [this](const QString &s) { return translateTooltip(s); };
    for (QObject *obj : objects) {
        if (auto *w = qobject_cast<QWidget *>(obj)) {
            translateProperty(w, "windowTitle", w->windowTitle(), [w](const QString &t) { w->setWindowTitle(t); }, plain);
            translateProperty(w, "toolTip", w->toolTip(), [w](const QString &t) { w->setToolTip(t); }, tip);
            translateProperty(w, "accessibleName", w->accessibleName(), [w](const QString &t) { w->setAccessibleName(t); },
                              plain);
        }
        if (auto *b = qobject_cast<QAbstractButton *>(obj)) {
            translateProperty(b, "text", b->text(), [b](const QString &t) { b->setText(t); }, plain);
        } else if (auto *l = qobject_cast<QLabel *>(obj)) {
            translateProperty(l, "text", l->text(), [l](const QString &t) { l->setText(t); }, plain);
        } else if (auto *g = qobject_cast<QGroupBox *>(obj)) {
            translateProperty(g, "title", g->title(), [g](const QString &t) { g->setTitle(t); }, plain);
        } else if (auto *e = qobject_cast<QLineEdit *>(obj)) {
            translateProperty(e, "placeholderText", e->placeholderText(), [e](const QString &t) { e->setPlaceholderText(t); },
                              plain);
        } else if (auto *te = qobject_cast<QTextEdit *>(obj)) {
            translateProperty(te, "placeholderText", te->placeholderText(),
                              [te](const QString &t) { te->setPlaceholderText(t); }, plain);
        } else if (auto *m = qobject_cast<QMenu *>(obj)) {
            translateProperty(m, "title", m->title(), [m](const QString &t) { m->setTitle(t); }, plain);
        }
        if (auto *a = qobject_cast<QAction *>(obj)) {
            translateProperty(a, "text", a->text(), [a](const QString &t) { a->setText(t); }, plain);
            translateProperty(a, "toolTip", a->toolTip(), [a](const QString &t) { a->setToolTip(t); }, tip);
        }
    }
}

} // namespace autotuner::gui
