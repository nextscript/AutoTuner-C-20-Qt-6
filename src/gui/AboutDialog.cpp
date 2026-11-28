#include "gui/AboutDialog.h"

#include "core/AppPaths.h"

#include <QApplication>
#include <QDesktopServices>
#include <QDialogButtonBox>
#include <QDir>
#include <QEvent>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QProgressBar>
#include <QPushButton>
#include <QStyle>
#include <QTextBrowser>
#include <QUrl>
#include <QVBoxLayout>

#ifndef AUTOTUNER_APP_VERSION
#define AUTOTUNER_APP_VERSION "0.0.0"
#endif

namespace autotuner::gui {

namespace {

const QString kVersion = QStringLiteral(AUTOTUNER_APP_VERSION);
const QString kUpstream = QStringLiteral("https://github.com/DaWasteh/Auto-Tuner");

QLabel *roleLabel(const QString &text, const char *role = nullptr)
{
    auto *label = new QLabel(text);
    label->setWordWrap(true);
    if (role != nullptr)
        label->setProperty("themeRole", QString::fromLatin1(role));
    return label;
}

} // namespace

AboutDialog::AboutDialog(QWidget *parent)
    : QDialog(parent), m_checker(new UpdateChecker(kVersion, this)),
      m_installer(new UpdateInstaller(appDataDir(false) + QStringLiteral("/updates"), this))
{
    setWindowTitle(QStringLiteral("About AutoTuner"));
    setModal(true);
    setMinimumWidth(560);

    auto *root = new QVBoxLayout(this);

    // ── Header: icon, name, version, one-line description
    auto *header = new QHBoxLayout;
    m_icon = new QLabel;
    m_icon->setAlignment(Qt::AlignTop);
    header->addWidget(m_icon);
    auto *names = new QVBoxLayout;
    m_title = new QLabel(QStringLiteral("AutoTuner"));
    m_title->setObjectName(QStringLiteral("aboutTitle"));
    m_version = roleLabel(QStringLiteral("Version %1 · native C++20 / Qt %2 edition").arg(kVersion, QString::fromLatin1(qVersion())),
                          "muted");
    m_version->setObjectName(QStringLiteral("aboutVersion"));
    m_description = roleLabel(QStringLiteral("Finds your local GGUF models, sizes context, KV cache, GPU offload, threads "
                                             "and batches for your hardware and launches llama-server."));
    names->addWidget(m_title);
    names->addWidget(m_version);
    names->addWidget(m_description);
    header->addLayout(names, 1);
    root->addLayout(header);

    // ── Updates
    m_updateBox = new QGroupBox(QStringLiteral("Updates"));
    auto *updateLayout = new QVBoxLayout(m_updateBox);
    auto *statusRow = new QHBoxLayout;
    m_statusIcon = new QLabel;
    m_statusIcon->setAlignment(Qt::AlignTop);
    statusRow->addWidget(m_statusIcon);
    auto *statusText = new QVBoxLayout;
    m_statusTitle = new QLabel;
    m_statusTitle->setObjectName(QStringLiteral("aboutStatusTitle"));
    m_statusTitle->setWordWrap(true);
    m_statusDetail = roleLabel(QString(), "muted");
    m_statusDetail->setObjectName(QStringLiteral("aboutStatusDetail"));
    m_statusDetail->setTextInteractionFlags(Qt::TextSelectableByMouse);
    statusText->addWidget(m_statusTitle);
    statusText->addWidget(m_statusDetail);
    statusRow->addLayout(statusText, 1);
    auto *actions = new QVBoxLayout;
    m_checkButton = new QPushButton(QStringLiteral("Check for updates"));
    m_checkButton->setObjectName(QStringLiteral("aboutCheckButton"));
    m_releaseButton = new QPushButton(QStringLiteral("Open release page"));
    m_releaseButton->setObjectName(QStringLiteral("aboutReleaseButton"));
    m_installButton = new QPushButton(QStringLiteral("Install update"));
    m_installButton->setObjectName(QStringLiteral("aboutInstallButton"));
    m_installButton->setAutoDefault(false);
    actions->addWidget(m_installButton);
    actions->addWidget(m_checkButton);
    actions->addWidget(m_releaseButton);
    actions->addStretch(1);
    statusRow->addLayout(actions);
    updateLayout->addLayout(statusRow);
    m_progress = new QProgressBar;
    m_progress->setRange(0, 0); // busy indicator while the check runs
    m_progress->setTextVisible(false);
    m_progress->setMaximumHeight(8);
    updateLayout->addWidget(m_progress);
    m_notesHeading = roleLabel(QStringLiteral("Release notes"), "section");
    m_notes = new QTextBrowser;
    m_notes->setObjectName(QStringLiteral("aboutReleaseNotes"));
    m_notes->setOpenExternalLinks(true);
    m_notes->setMinimumHeight(160);
    updateLayout->addWidget(m_notesHeading);
    updateLayout->addWidget(m_notes, 1);
    root->addWidget(m_updateBox, 1);

    // ── Project and upstream
    auto *projectBox = new QGroupBox(QStringLiteral("Project"));
    auto *projectLayout = new QVBoxLayout(projectBox);
    m_projectText = roleLabel(
        QStringLiteral("<p>This edition: <a href=\"%1\">%2</a> · <a href=\"%3\">Releases</a></p>"
                       "<p>An independent C++20 / Qt 6 port of <a href=\"%4\">Auto-Tuner by DaWasteh</a> (Python, MIT). "
                       "The tuning logic, model profiles, themes and language packs come from the original project.</p>"
                       "<p>MIT License · Qt %5 (LGPL-3.0) · data folder <code>%6</code><br>"
                       "No telemetry: the network is used only when you check for updates.</p>")
            .arg(m_checker->repositoryUrl(), QString::fromLatin1(UpdateChecker::kRepository), m_checker->releasesUrl(),
                 kUpstream, QString::fromLatin1(qVersion()), QDir::toNativeSeparators(appDataDir(false)).toHtmlEscaped()));
    m_projectText->setObjectName(QStringLiteral("aboutProjectText"));
    m_projectText->setTextFormat(Qt::RichText);
    m_projectText->setOpenExternalLinks(true);
    m_projectText->setTextInteractionFlags(Qt::TextBrowserInteraction);
    projectLayout->addWidget(m_projectText);
    root->addWidget(projectBox);

    // ── Buttons
    m_buttons = new QDialogButtonBox(QDialogButtonBox::Close);
    m_repoButton = m_buttons->addButton(QStringLiteral("GitHub repository"), QDialogButtonBox::ActionRole);
    m_releasesButton = m_buttons->addButton(QStringLiteral("Releases"), QDialogButtonBox::ActionRole);
    root->addWidget(m_buttons);

    connect(m_buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
    connect(m_repoButton, &QPushButton::clicked, this,
            [this] { QDesktopServices::openUrl(QUrl(m_checker->repositoryUrl())); });
    connect(m_releasesButton, &QPushButton::clicked, this,
            [this] { QDesktopServices::openUrl(QUrl(m_checker->releasesUrl())); });
    connect(m_releaseButton, &QPushButton::clicked, this, [this] {
        QDesktopServices::openUrl(QUrl(m_last.releaseUrl.isEmpty() ? m_checker->releasesUrl() : m_last.releaseUrl));
    });
    connect(m_checkButton, &QPushButton::clicked, this, &AboutDialog::startCheck);
    connect(m_installButton, &QPushButton::clicked, this, [this] {
        if (m_installer->busy())
            m_installer->cancel();
        else
            startInstall();
    });
    connect(m_installer, &UpdateInstaller::progress, this, [this](qint64 received, qint64 total) {
        if (total > 0) {
            m_progress->setRange(0, 1000);
            m_progress->setValue(int(received * 1000 / total));
            m_statusDetail->setText(QStringLiteral("%1 of %2 MB")
                                        .arg(double(received) / 1048576.0, 0, 'f', 1)
                                        .arg(double(total) / 1048576.0, 0, 'f', 1));
        }
    });
    connect(m_installer, &UpdateInstaller::failed, this, [this](const QString &message) {
        setState(QStringLiteral("error"), QStringLiteral("Update not installed"),
                 message + QStringLiteral(" Version %1 stays installed.").arg(kVersion));
    });
    connect(m_installer, &UpdateInstaller::packageReady, this, [this](const QString &file) {
        m_readyPackage = file;
        setState(QStringLiteral("ready"), QStringLiteral("Installing AutoTuner %1").arg(m_last.latestVersion),
                 QStringLiteral("The package is verified. AutoTuner closes, installs the update and starts again."));
        accept();
    });
    connect(m_checker, &UpdateChecker::finished, this, &AboutDialog::showResult);

    setState(QStringLiteral("idle"), QStringLiteral("Updates are checked only on request"),
             QStringLiteral("Check for updates compares version %1 with the releases of %2 on GitHub.")
                 .arg(kVersion, QString::fromLatin1(UpdateChecker::kRepository)));
    refreshAppearance();
    // No button keeps the focus: Enter/Escape from the menu must not trigger one.
    if (QPushButton *close = m_buttons->button(QDialogButtonBox::Close))
        close->setDefault(false);
    m_checkButton->setAutoDefault(false);
}

void AboutDialog::startCheck()
{
    if (m_checker->busy())
        return;
    setState(QStringLiteral("checking"), QString::fromUtf8("Checking for updates…"),
             QStringLiteral("Reading the releases of %1.").arg(QString::fromLatin1(UpdateChecker::kRepository)));
    m_checker->check();
}

void AboutDialog::showResult(const UpdateCheckResult &result)
{
    m_last = result;
    switch (result.state) {
    case UpdateCheckResult::State::Current:
        setState(QStringLiteral("current"), QStringLiteral("AutoTuner is up to date"),
                 QStringLiteral("Version %1 is the newest release.").arg(result.currentVersion));
        break;
    case UpdateCheckResult::State::Update: {
        QString detail = QStringLiteral("You are using %1. ").arg(result.currentVersion);
        if (result.newerVersions.size() > 1)
            detail += QStringLiteral("%1 newer releases: %2. ").arg(result.newerVersions.size()).arg(result.newerVersions.join(QStringLiteral(", ")));
        detail += result.canInstall()
                      ? QStringLiteral("Install update downloads %1, verifies it and restarts AutoTuner.").arg(result.assetName)
                      : QStringLiteral("This copy was not installed from a release package; download the setup or "
                                       "portable package for your system from the release page.");
        setState(QStringLiteral("update"), QStringLiteral("Update available: AutoTuner %1").arg(result.latestVersion), detail);
        if (result.releaseNotes.isEmpty())
            m_notes->setPlainText(QStringLiteral("The release notes could not be loaded; they are on the release page."));
        else
            m_notes->setMarkdown(result.releaseNotes);
        break;
    }
    case UpdateCheckResult::State::Error:
        setState(QStringLiteral("error"), QStringLiteral("Update check failed"),
                 result.error + QStringLiteral(" — check the connection and try again."));
        break;
    }
}

void AboutDialog::startInstall()
{
    if (!m_last.canInstall() || m_installer->busy())
        return;
    setState(QStringLiteral("downloading"), QString::fromUtf8("Downloading AutoTuner %1…").arg(m_last.latestVersion),
             m_last.assetName);
    m_installer->download(m_last);
}

void AboutDialog::setState(const QString &state, const QString &title, const QString &detail)
{
    m_state = state;
    m_statusTitle->setText(title);
    m_statusDetail->setText(detail);
    const bool checking = state == QLatin1String("checking");
    const bool downloading = state == QLatin1String("downloading");
    if (checking || downloading)
        m_progress->setRange(0, 0); // busy until the size is known
    m_progress->setVisible(checking || downloading);
    m_checkButton->setEnabled(!checking && !downloading);
    m_installButton->setVisible((state == QLatin1String("update") && m_last.canInstall()) || downloading);
    m_installButton->setText(downloading ? QStringLiteral("Cancel download") : QStringLiteral("Install update"));
    m_checkButton->setText(state == QLatin1String("idle") ? QStringLiteral("Check for updates") : QStringLiteral("Check again"));
    const bool update = state == QLatin1String("update") || downloading;
    m_releaseButton->setVisible(update);
    m_notesHeading->setVisible(update);
    m_notes->setVisible(update);
    refreshAppearance();
}

void AboutDialog::refreshAppearance()
{
    // Everything derives from the current application font, palette and style.
    QFont titleFont = QApplication::font(this);
    titleFont.setBold(true);
    titleFont.setPointSizeF(titleFont.pointSizeF() > 0 ? titleFont.pointSizeF() * 1.6 : 16.0);
    m_title->setFont(titleFont);
    QFont statusFont = QApplication::font(this);
    statusFont.setBold(true);
    m_statusTitle->setFont(statusFont);

    const int iconSize = style()->pixelMetric(QStyle::PM_LargeIconSize, nullptr, this);
    QIcon appIcon = QApplication::windowIcon();
    if (appIcon.isNull())
        appIcon = style()->standardIcon(QStyle::SP_ComputerIcon, nullptr, this);
    m_icon->setPixmap(appIcon.pixmap(iconSize * 2, iconSize * 2));

    QStyle::StandardPixmap pix = QStyle::SP_MessageBoxInformation;
    if (m_state == QLatin1String("current"))
        pix = QStyle::SP_DialogApplyButton;
    else if (m_state == QLatin1String("update"))
        pix = QStyle::SP_ArrowUp;
    else if (m_state == QLatin1String("checking") || m_state == QLatin1String("downloading")
             || m_state == QLatin1String("ready"))
        pix = QStyle::SP_BrowserReload;
    else if (m_state == QLatin1String("error"))
        pix = QStyle::SP_MessageBoxWarning;
    m_statusIcon->setPixmap(style()->standardIcon(pix, nullptr, this).pixmap(iconSize, iconSize));
}

void AboutDialog::changeEvent(QEvent *event)
{
    QDialog::changeEvent(event);
    // A theme switch replaces the application stylesheet, palette and font;
    // the labels follow the stylesheet by themselves, fonts and icons here.
    switch (event->type()) {
    case QEvent::StyleChange:
    case QEvent::PaletteChange:
    case QEvent::FontChange:
    case QEvent::ApplicationFontChange:
    case QEvent::ApplicationPaletteChange:
        refreshAppearance();
        break;
    default:
        break;
    }
}

} // namespace autotuner::gui
