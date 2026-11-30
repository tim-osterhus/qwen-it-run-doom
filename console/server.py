"""Loopback HTTP front for a console Session.

Routes::

    GET  /api/session   accepted snapshot
    GET  /api/replay    full recorded route, browse-only (same snapshot shape)
    POST /api/turn      {"parent_id": str, "action": str}  or  {"parent_id": str, "scripted": true}
    POST /api/reset     {}

Errors are ``{"error": str}`` with a non-2xx status. Static files come from a
fixed allowlist in console/static; nothing else on disk is reachable.

Local protections (sized for a future privileged live runner): every request
must carry a loopback Host matching the bound port (DNS rebinding); POSTs must
send ``Content-Type: application/json`` (no CORS preflight is ever answered)
and, when an Origin is sent, it must be the same loopback origin.
"""

from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from urllib.parse import parse_qs

from .runner import RunnerError
from .session import ApiError

STATIC = Path(__file__).resolve().parent / "static"
STATIC_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/playpal.bin": ("playpal.bin", "application/octet-stream"),
}
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "[::1]")
MAX_BODY = 4096
PLAYPAL_SHA256 = "fd895921b5d0a394612bb29852ed003d44d69f76dec31c0dc6b5d5fc7d63f7bb"


def _read_palette():
    palette = (STATIC / "playpal.bin").read_bytes()
    if len(palette) != 768 or sha256(palette).hexdigest() != PLAYPAL_SHA256:
        raise RunnerError("The recorded palette does not match its pin")
    return palette


def _parse_turn(body):
    if not isinstance(body, dict) or not isinstance(body.get("parent_id"), str):
        raise ApiError(400, "Expected {parent_id, action} or {parent_id, scripted: true}")
    if set(body) == {"parent_id", "action"} and isinstance(body["action"], str):
        return {"parent_id": body["parent_id"], "action": body["action"]}
    if set(body) == {"parent_id", "scripted"} and body["scripted"] is True:
        return {"parent_id": body["parent_id"], "scripted": True}
    raise ApiError(400, "Expected {parent_id, action} or {parent_id, scripted: true}")


class Handler(BaseHTTPRequestHandler):
    server_version = "doom-console"
    sys_version = ""

    def log_message(self, fmt, *args):
        if getattr(self.server, "quiet", False):
            return
        super().log_message(fmt, *args)

    def _send(self, status, body, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "frame-ancestors 'none'")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, status, payload):
        self._send(status, json.dumps(payload).encode("utf-8"), "application/json")

    def _allowed_authorities(self):
        port = self.server.server_address[1]
        return {f"{host}:{port}" for host in LOOPBACK_HOSTS}

    def _check_host(self):
        if self.headers.get("Host", "").lower() not in self._allowed_authorities():
            raise ApiError(421, "Requests must address the loopback console")

    def _check_mutation(self):
        origin = self.headers.get("Origin")
        if origin is not None and origin.lower() not in {f"http://{a}" for a in self._allowed_authorities()}:
            raise ApiError(403, "Cross-origin requests are not allowed")
        if self.headers.get("Sec-Fetch-Site", "same-origin") not in ("same-origin", "none"):
            raise ApiError(403, "Cross-site requests are not allowed")
        content_type = self.headers.get("Content-Type", "").split(";")[0].strip().lower()
        if content_type != "application/json":
            raise ApiError(415, "Expected application/json")
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            raise ApiError(411, "Content-Length is required") from None
        if not 0 < length <= MAX_BODY:
            raise ApiError(413, "Request body is empty or too large")
        try:
            return json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise ApiError(400, "Request body is not valid JSON") from None

    def _dispatch(self, method):
        try:
            self._check_host()
            path, _, query = self.path.partition("?")
            session = self.server.session
            if method == "GET" and path == "/api/session":
                return self._json(200, session.snapshot())
            if method == "GET" and path == "/api/replay":
                choices = parse_qs(query).get("recording", [])
                if len(choices) > 1:
                    raise ApiError(400, "Select one recording")
                return self._json(200, session.replay(choices[0] if choices else None))
            if method == "POST" and path == "/api/turn":
                return self._json(200, session.turn(**_parse_turn(self._check_mutation())))
            if method == "POST" and path == "/api/reset":
                if self._check_mutation() != {}:
                    raise ApiError(400, "Expected an empty JSON object")
                return self._json(200, session.reset())
            if path.startswith("/api/"):
                if path in ("/api/session", "/api/replay", "/api/turn", "/api/reset"):
                    raise ApiError(405, "Method not allowed")
                raise ApiError(404, "Not found")
            if method in ("GET", "HEAD") and path in STATIC_FILES:
                name, content_type = STATIC_FILES[path]
                try:
                    body = (self.server.static_dir / name).read_bytes()
                except OSError:
                    raise ApiError(404, "Not found") from None
                return self._send(200, body, content_type)
            raise ApiError(404 if method in ("GET", "HEAD") else 405, "Not found")
        except ApiError as error:
            self._json(error.status, {"error": error.message})
        except Exception:
            self._json(500, {"error": "Internal console error"})

    def do_GET(self):
        self._dispatch("GET")

    def do_HEAD(self):
        self._dispatch("HEAD")

    def do_POST(self):
        self._dispatch("POST")

    def do_PUT(self):
        self._dispatch("PUT")

    def do_DELETE(self):
        self._dispatch("DELETE")

    def do_OPTIONS(self):
        self._dispatch("OPTIONS")


class ConsoleServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, session, host="127.0.0.1", port=8000, static_dir=STATIC, quiet=False):
        if host not in ("127.0.0.1", "::1", "localhost"):
            raise ValueError("The console only binds loopback")
        self.session = session
        self.static_dir = Path(static_dir)
        self.quiet = quiet
        super().__init__((host, port), Handler)


def build_server(port=8000, runner=None, palette=None, host="127.0.0.1", quiet=False, *, policy=None):
    """Build the loopback server with an optional game runner and action policy."""
    from .runner import RecordedRunner
    from .session import Session

    try:
        if runner is None:
            runner = RecordedRunner.from_repository()
        if palette is None:
            palette = _read_palette()
    except (OSError, KeyError, ValueError, TypeError) as error:
        raise RunnerError("Could not load the recorded frames or palette") from error
    session = Session(runner, palette, policy=policy)
    return ConsoleServer(session, host=host, port=port, quiet=quiet)
