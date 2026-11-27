"""
wurtzite [--window auto|webview|app|electron|browser|none] [--port N] [--host H]
         [--lattice NXxNYxNZ] [--cell NAME] [--verbose]

(also python -m wurtzite and python -m wurtzite.view)

The editor is shown in its own window by pywebview (an embedded web engine;
pip install "wurtzite[gui]"), and in the default browser when pywebview or a
web engine for it is not there. --window chooses: "webview" (the window, or
fail), "app" (a Chromium/Chrome/Edge window without tabs), "electron" (the Electron wrapper of wurtzite/view/electron), "browser",
or "none" (only start the server; --no-browser is the same).
"""
import argparse
import os
import shutil
import subprocess
import sys

from wurtzite.definitions import CELLS
from wurtzite.view.server import serve, start
from wurtzite.view.session import Session, SessionError


ELECTRON_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "electron")


def find_electron():
    """The Electron executable, or None."""
    name = "electron.cmd" if os.name == "nt" else "electron"
    local = os.path.join(ELECTRON_DIR, "node_modules", ".bin", name)
    if os.path.isfile(local):
        return local
    return shutil.which("electron")


def run_electron(electron, args):
    """Shows the editor in an Electron window; electron/main.js starts the
    server itself (on a free port) with this interpreter and stops it when the
    window is closed. Returns the exit code of Electron."""
    extra = ["--cell", args.cell]
    if args.lattice:
        extra += ["--lattice", args.lattice]
    if args.verbose:
        extra.append("--verbose")
    env = dict(os.environ, WURTZITE_PYTHON=sys.executable,
               WURTZITE_ARGS=" ".join(extra))
    return subprocess.call([electron, ELECTRON_DIR], env=env)


WINDOW_TITLE = "Visual Editor of Crystal Defects"


WINDOW_TIMEOUT = 15     # [s]
# Chromium-based browsers that have the "app" mode (a window without tabs and
# address bar).
APP_BROWSERS = ("chromium", "chromium-browser", "google-chrome",
                "google-chrome-stable", "microsoft-edge", "msedge", "brave-browser")


def open_app_window(url):
    """Opens `url` in a Chromium-based browser in the app mode; False if none
    is installed."""
    for name in APP_BROWSERS:
        path = shutil.which(name)
        if path:
            subprocess.Popen([path, f"--app={url}", "--new-window"],
                             stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL)
            return True
    return False


def run_webview(url, debug=False):
    """Shows `url` in a pywebview window and returns when it is closed.
    Raises ImportError when pywebview is not installed, RuntimeError when
    there is no display, and whatever pywebview raises when it finds no web
    engine to use."""
    if (sys.platform.startswith("linux") and not os.environ.get("DISPLAY")
            and not os.environ.get("WAYLAND_DISPLAY")):
        # Qt aborts the whole process when it finds no display.
        raise RuntimeError("no display (DISPLAY is not set)")
    import faulthandler
    import webview
    window = webview.create_window(WINDOW_TITLE, url, width=1280, height=800,
                                   min_size=(800, 600))
    # If the window has not come up in WINDOW_TIMEOUT seconds, say where the
    # program is (the stacks of all threads), instead of hanging silently.
    print(f"Opening the window (if none shows in {WINDOW_TIMEOUT} s, the "
          "place where it hangs is printed; try --window app or --window "
          "browser then).", flush=True)
    faulthandler.dump_traceback_later(WINDOW_TIMEOUT, exit=False)

    def on_shown():
        # A Python function, not the builtin itself: pywebview inspects the
        # signature of the handler, which builtins do not have.
        faulthandler.cancel_dump_traceback_later()

    window.events.shown += on_shown
    # On Linux pywebview tries GTK first and logs a traceback when it is not
    # there, before going on to Qt: ask for Qt WebEngine straight away when
    # it is installed (it is what "wurtzite[gui]" installs).
    gui = None
    if sys.platform.startswith("linux"):
        try:
            os.environ.setdefault("QT_API", "pyqt5")
            # The sandbox of the Qt WebEngine (Chromium) renderer does not
            # start in many setups (pip/conda PyQtWebEngine: "Zygote could
            # not fork") and the window then stays blank or never shows. The
            # window shows the local editor only, so the sandbox is off by
            # default; QTWEBENGINE_DISABLE_SANDBOX=0 keeps it.
            os.environ.setdefault("QTWEBENGINE_DISABLE_SANDBOX", "1")
            import qtpy.QtWebEngineWidgets  # noqa: F401
            gui = "qt"
        except Exception:
            gui = None      # let pywebview choose (WebKitGTK)
    try:
        webview.start(gui=gui, debug=debug)
    finally:
        faulthandler.cancel_dump_traceback_later()


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="wurtzite",
        description="Visual editor of crystal defects.")
    parser.add_argument("--port", type=int, default=8050,
                        help="port to listen on (0: any free port)")
    parser.add_argument("--host", default="127.0.0.1",
                        help="address to bind to (default: 127.0.0.1, i.e. "
                             "this computer only; the editor has no "
                             "authentication)")
    parser.add_argument("--window", default="auto",
                        choices=("auto", "webview", "app", "electron",
                                 "browser", "none"),
                        help="where the editor is shown: 'auto' (default: "
                             "its own pywebview window, else the browser), "
                             "'webview' (the pywebview window only), 'app' (a "
                             "Chromium/Chrome/Edge window without tabs), "
                             "'electron' (the Electron wrapper), 'browser' "
                             "(the default browser), 'none' (only start the "
                             "server)")
    parser.add_argument("--no-browser", action="store_true",
                        help="the same as --window none")
    parser.add_argument("--lattice", metavar="NXxNYxNZ",
                        help="generate this lattice at start, e.g. 8x6x1")
    parser.add_argument("--cell", default="B4_GaN",
                        choices=[c.name for c in CELLS],
                        help="structure (unit cell)")
    parser.add_argument("--verbose", action="store_true",
                        help="log the requests")
    args = parser.parse_args(argv)

    window = "none" if args.no_browser else args.window

    if window == "electron":
        electron = find_electron()
        if not electron:
            sys.exit("Electron not found: cd wurtzite/view/electron && "
                     "npm install")
        sys.exit(run_electron(electron, args))

    session = Session(cell=args.cell)
    if args.lattice:
        try:
            session.generate(args.lattice.lower().replace("x", " "))
        except SessionError as e:
            parser.error(f"--lattice: {e}")
        job = session.wait()
        if job["status"] != "done":
            sys.exit(f"Could not generate the lattice: {job['error']}")

    if window in ("auto", "webview"):
        server = start(port=args.port, host=args.host, session=session,
                       verbose=args.verbose)
        print(f"WURTZITE_VIEW_URL={server.url}", flush=True)
        try:
            run_webview(server.url, debug=args.verbose)
            return
        except Exception as e:
            reason = ("pywebview is not installed (pip install "
                      "\"wurtzite[gui]\")" if isinstance(e, ImportError)
                      else f"no window: {e}")
            if window == "webview":
                sys.exit(f"{reason[0].upper()}{reason[1:]}.")
            print(f"{reason}: using the browser.", flush=True)
        finally:
            server.shutdown()
            server.server_close()

    opener = None
    if window == "app":
        def opener(url):
            if not open_app_window(url):
                print("No Chromium-based browser found: using the default "
                      "browser.", flush=True)
                import webbrowser
                webbrowser.open(url)
    serve(port=args.port, host=args.host, session=session,
          open_browser=(window not in ("none", "app")), verbose=args.verbose,
          opener=opener)


if __name__ == "__main__":
    main()
