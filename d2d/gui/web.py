"""
Showing a page in the window.

Some plots are not a matplotlib figure but a page: the 3D viewer draws with
3Dmol.js, and what the library hands over is HTML. This is what a panel puts
that HTML in - Qt WebEngine when it can be trusted here, and otherwise the
browser, which shows exactly the same page.

"When it can be trusted" is the whole difficulty. Qt WebEngine is a browser
inside the window, and a build that does not get on with the machine's drivers
does not draw a blank panel: it takes the window down with a segmentation
fault, loaded runs and all. It is therefore tried once in a process of its own
(see webprobe.py) and only used when that came back well; the answer is kept,
so it costs a few seconds once per machine.

Qt WebEngine also has to be told to share its OpenGL contexts before the
QApplication exists; `prepare` is that, called on importing this module.
"""
from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
import tempfile
import webbrowser
from pathlib import Path

from PyQt5.QtCore import QCoreApplication, Qt, QUrl, pyqtSignal
from PyQt5.QtWidgets import QFileDialog, QLabel, QStackedLayout, QWidget

try:
    from PyQt5.QtWebEngineWidgets import QWebEngineSettings, QWebEngineView
except ImportError:  # the window works without it, in a browser
    QWebEngineView = None

# Why a page is not shown here, when it is not. Whatever the reason, the plot
# itself was drawn: it opens in the browser instead, which is the same page.
ELSEWHERE = "\n\nThe plot opens in your browser instead; 'Save…' writes it too."
MISSING = (
    "3D views are drawn in a page, which needs PyQtWebEngine to be shown in "
    "this window:\n    pip install PyQtWebEngine" + ELSEWHERE
)
NO_SCREEN = (
    "This window has no screen to draw a page on (QT_QPA_PLATFORM is "
    f"{os.environ.get('QT_QPA_PLATFORM', '')!r}), and 3D drawing needs one."
    + ELSEWHERE
)
UNPREPARED = (
    "This window was made before Qt was told to share its OpenGL contexts, "
    "and a page shown now would bring it down. Start it with "
    "`python -m d2d.gui`, or call d2d.gui.web.prepare() before the "
    "QApplication." + ELSEWHERE
)
CRASHED = (
    "Qt WebEngine cannot draw in 3D on this machine: it was tried in a "
    "process of its own and stopped with a crash. That is its own build, not "
    "the graphics card - the same page draws in a browser.\n\n"
    "A Qt from PyPI is usually the cure, in an environment of its own so that "
    "nothing else is disturbed:\n"
    "    python -m venv ~/.venvs/d2d && ~/.venvs/d2d/bin/pip install "
    "'d2d[gui]'" + ELSEWHERE
)
NO_WEBGL = (
    "Qt WebEngine opened a page here but WebGL drew nothing in it, so a 3D "
    "view would be blank.\n\n"
    "This one can be passing: a screen that has gone to sleep takes the "
    "graphics context with it on some machines. It is looked at again every "
    "time you plot." + ELSEWHERE
)
OFF = "3D views are set to open in your browser (D2D_WEBVIEW=off)." + ELSEWHERE

# A window with no screen at all - the test suite, an ssh session without X -
# has nothing for a page to be drawn on.
HEADLESS = (os.environ.get("QT_QPA_PLATFORM", "") in ("offscreen", "minimal")
            or not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")))

# Where the pages a panel shows are written. One folder for the whole window,
# emptied when it closes; a page has to be a file for a viewer to load it.
_PAGES = tempfile.TemporaryDirectory(prefix="d2d-pages-")

_probed: str | None = None      # what the probe said, once it has been run


def prepare() -> None:
    """
    Get Qt ready for a web view, before the QApplication is made.

    Called on importing this module, which is early enough for anything that
    starts the window the usual way, and again by main_window for a caller
    that had imported Qt before us.
    """
    QCoreApplication.setAttribute(Qt.AA_ShareOpenGLContexts)


prepare()


def available() -> bool:
    """Whether PyQtWebEngine is installed at all."""
    return QWebEngineView is not None


def usable() -> bool:
    """
    Whether a 3D page can be shown in the window here.

    Everything that can be answered without starting a browser is answered
    first; what is left - does this build of Qt WebEngine work on this machine
    - is asked of `webprobe` in a process of its own, once, and kept.
    """
    return not why_not()


def why_not() -> str:
    """What stands in the way of showing a page here, '' when nothing does."""
    global _probed

    if os.environ.get("D2D_WEBVIEW", "").strip().lower() in ("0", "off", "no"):
        return OFF
    if not available():
        return MISSING
    if HEADLESS:
        return NO_SCREEN
    if not QCoreApplication.testAttribute(Qt.AA_ShareOpenGLContexts):
        return UNPREPARED

    answer = _probed or _remembered() or _probe()
    if answer == "webgl":
        return ""
    return NO_WEBGL if answer == "plain" else CRASHED


def write(html: str, name: str) -> Path:
    """Put a page where a viewer or a browser can open it."""
    path = Path(_PAGES.name) / f"{name}.html"
    path.write_text(html, encoding="utf-8")
    return path


def show_in_browser(path: Path) -> None:
    webbrowser.open(Path(path).resolve().as_uri())


# --- is this machine's Qt WebEngine any good? ------------------------------


def _probe() -> str:
    """
    Run the probe: 'webgl', 'plain' or 'crash', and keep what can be kept.

    A build that works keeps working, and one that crashes keeps crashing, so
    both are remembered. 'plain' is not: a page can fail to draw for reasons
    of the moment - a screen asleep takes the graphics context with it on some
    machines - and an answer of that kind must not outlive the moment.

    The probe inherits the environment, so QTWEBENGINE_CHROMIUM_FLAGS set by
    someone who knows what their machine needs is what gets tested and used.
    """
    global _probed

    try:
        done = subprocess.run(
            [sys.executable, "-m", "d2d.gui.webprobe"],
            capture_output=True, text=True, timeout=60,
        )
        answer = (done.stdout or "").strip().splitlines()
        answer = answer[-1] if answer else ""
    except (OSError, subprocess.SubprocessError):
        answer = ""

    result = answer if answer in ("webgl", "plain") else "crash"
    if result != "plain":
        _probed = result
        _remember(result)
    return result


def _cache_file() -> Path:
    home = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(home) / "d2d" / "webengine.json"


def _key() -> str:
    """What the answer depends on: the Qt in use, and how it is being run."""
    from PyQt5.QtCore import PYQT_VERSION_STR, QT_VERSION_STR

    return "|".join([
        QT_VERSION_STR, PYQT_VERSION_STR, sys.executable,
        os.environ.get("QTWEBENGINE_CHROMIUM_FLAGS", ""),
    ])


def _kept() -> dict:
    """What the probe said before, one answer per Qt it was asked about."""
    try:
        kept = json.loads(_cache_file().read_text())
    except (OSError, ValueError):
        return {}
    return kept if isinstance(kept, dict) else {}


def _remembered() -> str | None:
    """What the probe said last time, on a Qt still set up that way."""
    return _kept().get(_key())


def _remember(result: str) -> None:
    """
    Keep the answer, so the next window does not pay for it again.

    One entry per Qt, since an environment that works and one that does not
    are often both in use on the same machine, and a crashing probe is not
    worth running twice.
    """
    try:
        path = _cache_file()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({**_kept(), _key(): result}))
    except OSError:
        pass          # a cache that cannot be written is only slower


class PageView(QWidget):
    """
    A page in the window, or a note saying where else to look at it.

    The viewer behind it is a browser of its own, so it is made the first time
    a page is actually shown rather than with the panel: a window whose plots
    are all curves never starts one.
    """

    message = pyqtSignal(str)          # what to say in the status bar

    def __init__(self, name: str, parent=None):
        super().__init__(parent)
        self.name = name
        self.html: str | None = None
        self.path: Path | None = None
        self.view = None

        self.stack = QStackedLayout(self)
        self.stack.setContentsMargins(0, 0, 0, 0)

        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setAlignment(Qt.AlignCenter)
        self.note.setStyleSheet("color:#555;padding:12px")
        self.stack.addWidget(self.note)

    def show_html(self, html: str) -> bool:
        """
        Show this page, keeping it for the browser and for 'Save…'.

        False when the window cannot draw it, which the panel turns into an
        open browser: the plot is drawn either way.
        """
        self.html = html
        self.path = write(html, self.name)

        trouble = why_not()
        if trouble:
            self.note.setText(trouble)
            self.stack.setCurrentWidget(self.note)
            return False

        view = self._viewer()
        view.load(QUrl.fromLocalFile(str(self.path.resolve())))
        self.stack.setCurrentWidget(view)
        return True

    def open_in_browser(self) -> bool:
        """Open what is shown in a browser; False when there is nothing yet."""
        if self.path is None:
            return False
        show_in_browser(self.path)
        return True

    def save_png(self, path) -> bool:
        """
        Write what the page is showing as a picture.

        The 3D scene lives in a canvas the viewer draws on, and only the page
        itself can read it back, so it is asked for it; that comes back later,
        which is why this says when it is done rather than returning it.
        """
        if self.view is None:
            return False
        self.view.page().runJavaScript(
            "(function(){try{return viewer.pngURI()}catch(e){return ''}})()",
            lambda uri: self._write_png(uri, Path(path)),
        )
        return True

    def capture_frames(self, every: int, done) -> bool:
        """
        Picture every `every`-th frame of the run the page plays, for a movie.

        The page shows each frame and hands its picture back, one at a time,
        so this returns at once and calls `done(pngs, side, markers)` when the
        last one is in: the PNG bytes of each frame, and the side plot and
        where its marker sits for each of them (None when there is no plot).
        False when there is no animated page to picture.
        """
        if self.view is None:
            return False
        page = self.view.page()

        def started(info):
            if not info or not info.get("n"):
                done(None, None, None)
                return
            frames = list(range(0, int(info["n"]), max(1, int(every))))
            pngs: list[bytes] = []

            def take(k):
                if k == len(frames):
                    page.runJavaScript("window.d2dShow(0)")
                    side = _decoded(info.get("side"))
                    markers = info.get("markers")
                    if markers:
                        markers = [markers[min(i, len(markers) - 1)] for i in frames]
                    done(pngs, side, markers)
                    return

                def landed(uri, k=k):
                    picture = _decoded(uri)
                    if picture is not None:
                        pngs.append(picture)
                    take(k + 1)
                page.runJavaScript(f"window.d2dShow({frames[k]})", landed)

            take(0)

        page.runJavaScript(
            "(function(){if(!window.d2dShow) return null;"
            "return {n: window.d2dFrames, side: DATA.side_plot || null,"
            " markers: DATA.side_markers || null};})()", started)
        return True

    def clear(self) -> None:
        self.html = None
        self.path = None
        if self.view is not None:
            self.view.setHtml("")
        self.note.setText("")
        self.stack.setCurrentWidget(self.note)

    # ------------------------------------------------------------- privately

    def _viewer(self):
        """The viewer, made the first time there is something to show."""
        if self.view is None:
            self.view = QWebEngineView()
            # a page loaded from a file still reaches the CDN 3Dmol.js comes
            # from, unless a local copy of it is inlined
            self.view.settings().setAttribute(
                QWebEngineSettings.LocalContentCanAccessRemoteUrls, True
            )
            # the 'png' button of the page itself is a download, which a
            # browser asks about and a view of this kind leaves to whoever
            # embeds it
            self.view.page().profile().downloadRequested.connect(self._download)
            self.stack.addWidget(self.view)
        return self.view

    def _write_png(self, uri: str, path: Path) -> None:
        """The picture the page sent back, out of the data: URI it came in."""
        _, _, encoded = (uri or "").partition("base64,")
        if not encoded:
            self.message.emit(
                "the page could not be turned into a picture; save it as a "
                "page instead"
            )
            return
        path.write_bytes(base64.b64decode(encoded))
        self.message.emit(f"saved → {path}")

    def _download(self, download) -> None:
        """The 'png' button of the page: ask where it goes, as a browser does."""
        path, _ = QFileDialog.getSaveFileName(
            self, "Save the picture", download.path(), "PNG (*.png)"
        )
        if not path:
            download.cancel()
            return
        download.setPath(path)
        download.accept()
        self.message.emit(f"saved → {path}")


def _decoded(uri):
    """The bytes of a 'data:image/png;base64,...' URI, None when it is not one."""
    import base64

    if not uri or "," not in str(uri):
        return None
    try:
        return base64.b64decode(str(uri).split(",", 1)[1])
    except ValueError:
        return None
