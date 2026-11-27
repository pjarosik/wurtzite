"""
The HTTP side of the editor: static files of the browser application and a
JSON API over one `Session`. Standard library only.

Long operations (generating a lattice, inserting or moving a dislocation) are
started as background jobs of the session; the handlers return at once and
the client polls GET /api/job.
"""
import json
import mimetypes
import os
import posixpath
import threading
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from wurtzite.view import render2d
from wurtzite.view.session import Session, SessionError

STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "static")
MAX_BODY = 64 * 1024 * 1024

_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml",
    ".json": "application/json",
    ".png": "image/png",
    ".ico": "image/x-icon",
}


def _json_default(value):
    try:
        import numpy as np
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
    except ImportError:  # pragma: no cover
        pass
    raise TypeError(f"not JSON serializable: {type(value)}")


class Handler(BaseHTTPRequestHandler):
    server_version = "wurtzite.view"
    protocol_version = "HTTP/1.1"

    @property
    def session(self) -> Session:
        return self.server.session

    def log_message(self, fmt, *args):
        if self.server.verbose:
            super().log_message(fmt, *args)

    # -- responses ----------------------------------------------------------

    def _send(self, status, body, content_type, headers=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, data, status=200):
        body = json.dumps(data, default=_json_default).encode("utf-8")
        self._send(status, body, "application/json")

    def _error(self, status, message):
        self._json(dict(error=message), status)

    def _download(self, body, content_type, filename):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self._send(200, body, content_type, {
            "Content-Disposition": f'attachment; filename="{filename}"'})

    # -- requests -----------------------------------------------------------

    def _allowed(self):
        """
        The server is meant for the local user only. A page of another site
        opened in the same browser must not be able to drive it: requests
        naming a foreign Host (DNS rebinding) or carrying a foreign Origin
        (cross-site requests) are refused.
        """
        host = (self.headers.get("Host") or "").lower()
        allowed = self.server.allowed_hosts
        if allowed is None:
            # Bound to every interface on request (--host 0.0.0.0): the name
            # the server is reached by is not known in advance.
            allowed = {host}
        if not host or host not in allowed:
            return False
        origin = self.headers.get("Origin")
        if origin and origin != "null":
            netloc = urllib.parse.urlsplit(origin).netloc.lower()
            if netloc not in allowed:
                return False
        elif origin == "null" and self.command != "GET":
            return False
        return True

    def _body(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_BODY:
            raise SessionError("The request is too large.", 413)
        raw = self.rfile.read(length) if length else b""
        if not raw:
            return {}
        try:
            data = json.loads(raw.decode("utf-8"))
        except ValueError:
            raise SessionError("The body of the request is not JSON.")
        if not isinstance(data, dict):
            raise SessionError("The body of the request should be an object.")
        return data

    def _dispatch(self, routes):
        url = urllib.parse.urlsplit(self.path)
        path = url.path
        query = {k: v[-1] for k, v in
                 urllib.parse.parse_qs(url.query).items()}
        if not self._allowed():
            # The body, if any, is not read: drop the connection after this.
            self.close_connection = True
            return self._error(403, "Forbidden.")
        try:
            body = self._body() if self.command == "POST" else {}
            handler = routes.get(path)
            if handler is not None:
                return handler(self, query, body)
            if self.command in ("GET", "HEAD") and not path.startswith(
                    "/api/"):
                return self._static(path)
            other = POST if routes is GET else GET
            if path in other:
                return self._error(405, "Method not allowed.")
            return self._error(404, f"No such resource: {path}")
        except SessionError as e:
            return self._error(e.status, str(e))
        except (BrokenPipeError, ConnectionResetError):
            raise
        except Exception as e:
            import traceback
            traceback.print_exc()
            return self._error(500, f"{type(e).__name__}: {e}")

    def do_GET(self):
        self._dispatch(GET)

    def do_HEAD(self):
        self._dispatch(GET)

    def do_POST(self):
        self._dispatch(POST)

    def _static(self, path):
        if path in ("", "/"):
            path = "/index.html"
        relative = posixpath.normpath(urllib.parse.unquote(path)).lstrip("/")
        full = os.path.realpath(os.path.join(STATIC_DIR, relative))
        root = os.path.realpath(STATIC_DIR)
        if not full.startswith(root + os.sep) or not os.path.isfile(full):
            return self._error(404, f"No such resource: {path}")
        extension = os.path.splitext(full)[1].lower()
        content_type = _TYPES.get(extension) or mimetypes.guess_type(
            full)[0] or "application/octet-stream"
        with open(full, "rb") as f:
            self._send(200, f.read(), content_type)

    # -- API: reading -------------------------------------------------------

    def api_state(self, query, body):
        self._json(self.session.state())

    def api_job(self, query, body):
        self._json(self.session.job_state())

    def api_view2d(self, query, body):
        fmt = query.get("format", "svg")
        if fmt not in ("svg", "png"):
            raise SessionError("format should be svg or png")
        self._json(self.session.view2d(fmt))

    def api_scene(self, query, body):
        self._json(self.session.scene())

    def api_export_figure(self, query, body):
        fmt = query.get("format", "svg")
        if fmt not in render2d.MIME:
            raise SessionError(f"unsupported figure format: {fmt!r}")
        self._download(self.session.figure(fmt), render2d.MIME[fmt],
                       f"lattice.{fmt}")

    def api_export_lattice(self, query, body):
        fmt = query.get("format", "xyz")
        self._download(self.session.export_lattice(fmt), "text/plain",
                       f"lattice.{fmt}")

    def api_export_session(self, query, body):
        self._download(self.session.export_session(), "application/json",
                       "lattice.wzt.json")

    # -- API: changing ------------------------------------------------------

    def api_lattice(self, query, body):
        if "dimensions" not in body:
            raise SessionError("dimensions are missing")
        self._json(dict(job=self.session.generate(
            body["dimensions"], cell=body.get("cell"),
            name=body.get("name", ""), bonds=body.get("bonds", True))), 202)

    def api_structure(self, query, body):
        self._json(self.session.set_structure(body.get("cell")))

    def api_open(self, query, body):
        if not isinstance(body.get("content"), str):
            raise SessionError("content (the text of the file) is missing")
        self._json(self.session.load(
            body["content"], fmt=body.get("format", "xyz"),
            name=str(body.get("name", ""))))

    def api_close(self, query, body):
        self._json(self.session.close())

    def api_dislocations(self, query, body):
        for key in ("b", "position"):
            if key not in body:
                raise SessionError(f"{key} is missing")
        solver = body.get("solver") or {}
        if not isinstance(solver, dict):
            raise SessionError("solver should be an object")
        self._json(dict(job=self.session.insert(
            body["b"], body["position"], plane=body.get("plane", (0, 0, 1)),
            label=body.get("label"), color=body.get("color"),
            glide_plane_b=body.get("glide_plane_b"), **solver)), 202)

    def api_move(self, query, body):
        self._json(dict(job=self.session.move(
            position=body.get("position"), cells=body.get("cells"))), 202)

    def api_move_target(self, query, body):
        self._json(dict(position=self.session.move_target(
            body.get("cells"))))

    def api_undo(self, query, body):
        self._json(self.session.undo())

    def api_translate(self, query, body):
        self._json(self.session.translate(body.get("vector")))

    def api_display(self, query, body):
        self._json(self.session.set_display(body))

    def api_solver(self, query, body):
        self._json(self.session.set_solver(body))

    def api_plane(self, query, body):
        self._json(self.session.set_plane(body.get("z")))

    def api_pick(self, query, body):
        self._json(self.session.pick(body.get("x"), body.get("y")))

    def api_miller(self, query, body):
        self._json(self.session.miller(body.get("direction"),
                                       body.get("plane")))


GET = {
    "/api/state": Handler.api_state,
    "/api/job": Handler.api_job,
    "/api/view2d": Handler.api_view2d,
    "/api/scene": Handler.api_scene,
    "/api/export/figure": Handler.api_export_figure,
    "/api/export/lattice": Handler.api_export_lattice,
    "/api/export/session": Handler.api_export_session,
}

POST = {
    "/api/lattice": Handler.api_lattice,
    "/api/structure": Handler.api_structure,
    "/api/open": Handler.api_open,
    "/api/close": Handler.api_close,
    "/api/dislocations": Handler.api_dislocations,
    "/api/move": Handler.api_move,
    "/api/move/target": Handler.api_move_target,
    "/api/undo": Handler.api_undo,
    "/api/translate": Handler.api_translate,
    "/api/display": Handler.api_display,
    "/api/solver": Handler.api_solver,
    "/api/plane": Handler.api_plane,
    "/api/pick": Handler.api_pick,
    "/api/miller": Handler.api_miller,
}


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, session=None, verbose=False):
        super().__init__(address, Handler)
        self.session = session if session is not None else Session()
        self.verbose = verbose
        host, port = self.server_address[:2]
        names = {host, "localhost", "127.0.0.1", "[::1]"}
        if ":" in host:
            names.add(f"[{host}]")
        self.allowed_hosts = {f"{n}:{port}".lower() for n in names}
        if port == 80:
            self.allowed_hosts |= {n.lower() for n in names}
        if host in ("0.0.0.0", "::", ""):
            self.allowed_hosts = None

    @property
    def url(self):
        host, port = self.server_address[:2]
        if host in ("0.0.0.0", "::"):
            host = "127.0.0.1"
        if ":" in host:
            host = f"[{host}]"
        return f"http://{host}:{port}/"


def start(port=0, host="127.0.0.1", session=None, verbose=False):
    """
    Starts the server in a background thread and returns it (`.url`,
    `.session`, `.shutdown()`); `port=0` takes a free port.
    """
    server = Server((host, port), session=session, verbose=verbose)
    thread = threading.Thread(target=server.serve_forever, daemon=True,
                              name="wurtzite-view-server")
    thread.start()
    server.thread = thread
    return server


def serve(port=8050, host="127.0.0.1", session=None, open_browser=True,
          verbose=False, opener=None):
    """Runs the editor until interrupted (what `python -m wurtzite.view`
    does)."""
    server = Server((host, port), session=session, verbose=verbose)
    # Read by the Electron wrapper (electron/main.js) to find the address.
    print(f"WURTZITE_VIEW_URL={server.url}", flush=True)
    print("Visual editor of crystal defects: open the address above in a "
          "browser; Ctrl+C stops it.", flush=True)
    if opener is not None:
        # Something else than the default browser shows the editor.
        threading.Timer(0.3, lambda: opener(server.url)).start()
    elif open_browser:
        threading.Timer(0.3, lambda: webbrowser.open(server.url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
