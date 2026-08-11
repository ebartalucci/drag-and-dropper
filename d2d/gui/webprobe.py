"""
Asking, in a process of its own, whether this machine can draw a page.

Qt WebEngine is a browser, and on a machine whose build of it does not get on
with the drivers it does not fail politely: it takes the process down with a
segmentation fault, and every run loaded in the window with it. So it is never
tried in the window; it is tried here, and the window is told the answer::

    python -m d2d.gui.webprobe        # prints what came of it

    webgl   a page opened and WebGL drew: a 3D view can be shown in place
    plain   a page opened but WebGL did not draw: a 3D view would be blank
    (no output at all, or a crash, is the answer this module exists for)

'plain' matters as much as the crash: a broken build can hand out a WebGL
context that draws nothing, so the test is not whether the context exists but
whether a colour put in it comes back out.

`web.usable` runs this once per set of Chromium flags and remembers what came
back, so the window itself never runs the risky part.
"""
from __future__ import annotations

import sys

# Clear the canvas to green and read the pixel back: a context that cannot
# draw - which is what a broken build hands out - gives anything but green.
PAGE = """<!DOCTYPE html><html><body><canvas id="c" width="8" height="8">
</canvas><script>
document.title = (function () {
  const gl = document.getElementById("c").getContext("webgl")
          || document.getElementById("c").getContext("experimental-webgl");
  if (!gl) return "plain";
  gl.clearColor(0, 1, 0, 1);
  gl.clear(gl.COLOR_BUFFER_BIT);
  const pixel = new Uint8Array(4);
  gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixel);
  return (pixel[1] > 200 && pixel[0] < 60) ? "webgl" : "plain";
})();
</script></body></html>"""


def main() -> int:
    from PyQt5.QtCore import QCoreApplication, Qt, QTimer

    QCoreApplication.setAttribute(Qt.AA_ShareOpenGLContexts)

    from PyQt5.QtWebEngineWidgets import QWebEngineView
    from PyQt5.QtWidgets import QApplication

    app = QApplication(sys.argv[:1])
    view = QWebEngineView()
    view.resize(200, 150)
    view.show()                  # the crash, where there is one, is here
    view.setHtml(PAGE)

    def answer():
        print(view.title() or "plain", flush=True)
        app.quit()

    QTimer.singleShot(2500, answer)
    QTimer.singleShot(15000, app.quit)   # a hung engine is a broken one
    return app.exec_()


if __name__ == "__main__":
    raise SystemExit(main())
