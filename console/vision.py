"""Bonsai vision policy: one owned llama-server per decision, image of the exact frame.

``BonsaiVisionPolicy(executable, model, projector, workspace, palette)`` is a
``policy(frame, action_ids) -> id`` for ``Session``. Each call:

1. renders the frame's 4000 indexed bytes (80x50) through the 768-byte RGB
   palette, nearest-neighbour scaled, into a stdlib PNG;
2. starts its own ``llama-server`` on a freshly checked 127.0.0.1 ephemeral
   port with a fixed argv (explicit model + mmproj, -ngl 99, -fa on, one slot,
   no webui/slots endpoint, no prompt cache, no speculative draft, offline);
3. POSTs one ``/v1/chat/completions`` request (temperature 0, small token cap,
   thinking disabled, GBNF grammar of exactly the allowed IDs) over a direct
   loopback connection (no proxy);
4. stops the server and waits for it to exit *before* returning, then validates
   the trimmed reply is exactly one allowed ID. There is no fallback, even for a
   single allowed action.

Per-call evidence goes to ``workspace/vision/NNNNNN/`` with fixed, inert names:
``frame.png``, ``argv.json``, ``request.json``, ``response.json``,
``server.stdout.txt``, ``server.stderr.txt``, ``receipt.json`` (written
atomically, also on failure). Failures raise ``RunnerError`` with a path-free
public message; details stay in the receipt.
"""

import base64
from hashlib import sha256
import http.client
import json
import os
from pathlib import Path
import secrets
import socket
import struct
import subprocess
import threading
import time
import zlib

from .runner import INDEXED_BYTES, RunnerError

WIDTH, HEIGHT = 80, 50
CONTEXT = 2048
MAX_TOKENS = 16
GOAL = ("You are playing a first-person shooter. Look at the current game frame and "
        "choose the single best next action to make progress and stay alive.")
TRACE_WORDS = ("image", "mtmd", "clip", "slice", "vision", "mmproj", "prompt", "n_tokens")


def _sha(data):
    return sha256(data).hexdigest()


def _atomic_write(path, data):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _atomic_json(path, value):
    _atomic_write(path, (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8"))


def render_png(indexed, palette, scale=4):
    """Return PNG bytes of an 80x50 indexed frame, palette-expanded, nearest-neighbour scaled."""
    if not isinstance(indexed, (bytes, bytearray)) or len(indexed) != INDEXED_BYTES:
        raise RunnerError("Vision policy received a malformed frame")
    if not isinstance(palette, (bytes, bytearray)) or len(palette) != 768:
        raise RunnerError("Vision policy palette is malformed")
    if not isinstance(scale, int) or not 1 <= scale <= 16:
        raise RunnerError("Vision policy scale is invalid")
    width, height = WIDTH * scale, HEIGHT * scale
    rows = []
    for y in range(HEIGHT):
        line = bytearray()
        for index in indexed[y * WIDTH:(y + 1) * WIDTH]:
            line += palette[index * 3:index * 3 + 3] * scale
        rows.extend([b"\x00" + bytes(line)] * scale)

    def chunk(kind, body):
        return (struct.pack(">I", len(body)) + kind + body
                + struct.pack(">I", zlib.crc32(kind + body) & 0xFFFFFFFF))

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
            + chunk(b"IDAT", zlib.compress(b"".join(rows), 9)) + chunk(b"IEND", b""))


def grammar_for(action_ids):
    """GBNF root of exactly the allowed IDs as JSON-escaped literal alternatives."""
    return "root ::= " + " | ".join(json.dumps(action, ensure_ascii=True) for action in action_ids)


def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    # Bind check: nothing may already answer on it before our server starts.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as check:
        check.settimeout(0.2)
        if check.connect_ex(("127.0.0.1", port)) == 0:
            raise RunnerError("Vision server port was already in use")
    return port


def _clean_env():
    return {key: value for key, value in os.environ.items()
            if not key.upper().startswith(("LLAMA_", "HF_", "HUGGINGFACE", "HTTP_PROXY",
                                           "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY"))}


class BonsaiVisionPolicy:
    """Callable ``(Frame, action_ids) -> one admitted ID`` backed by one server per call."""

    label = "Bonsai vision"

    def __init__(self, executable, model, projector, workspace, palette, *, scale=4, goal=GOAL,
                 startup_timeout=300.0, request_timeout=180.0, stop_timeout=30.0, sampling_seed=None, _spawn=None):
        self.executable = Path(executable).resolve()
        self.model = Path(model).resolve()
        self.projector = Path(projector).resolve()
        for path in (self.executable, self.model, self.projector):
            if not path.is_file():
                raise RunnerError("Vision policy executable or model files are unavailable")
        self.workspace = Path(workspace).resolve()
        self.palette = bytes(palette() if callable(palette) else palette)
        if len(self.palette) != 768:
            raise RunnerError("Vision policy palette is malformed")
        self.scale = scale
        self.goal = goal
        if sampling_seed is not None and (type(sampling_seed) is not int or not 0 <= sampling_seed < 2**32):
            raise RunnerError("Vision sampling seed must be an unsigned 32-bit integer")
        self.sampling_seed = sampling_seed
        self.startup_timeout = startup_timeout
        self.request_timeout = request_timeout
        self.stop_timeout = stop_timeout
        self._spawn = _spawn or subprocess.Popen
        self._lock = threading.Lock()
        self.root = self.workspace / "vision"
        self.root.mkdir(parents=True, exist_ok=True)
        self.last_receipt = None

    def argv(self, port):
        return [str(self.executable),
                "-m", str(self.model), "--mmproj", str(self.projector),
                "--host", "127.0.0.1", "--port", str(port),
                "-ngl", "99", "-fa", "on", "-c", str(CONTEXT), "-np", "1",
                "--no-webui", "--no-slots", "--no-cache-prompt", "-cram", "0",
                "--spec-type", "none", "--reasoning", "off", "--offline", "--no-warmup",
                "--timeout", str(int(self.request_timeout))]

    def request_body(self, png, action_ids):
        listing = ", ".join(action_ids)
        text = (f"{self.goal}\nAllowed actions (reply with exactly one ID and nothing else): "
                f"{listing}")
        url = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
        return {
            "model": self.model.name,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": url}},
                {"type": "text", "text": text},
            ]}],
            "temperature": 0 if self.sampling_seed is None else 1.0,
            "top_k": 1 if self.sampling_seed is None else 0, "top_p": 1.0, "seed": self.sampling_seed or 0,
            "max_tokens": MAX_TOKENS, "stream": False, "cache_prompt": False,
            "grammar": grammar_for(action_ids),
            "chat_template_kwargs": {"enable_thinking": False},
        }

    def _call_dir(self):
        existing = [int(p.name) for p in self.root.iterdir() if p.is_dir() and p.name.isdigit()]
        number = max(existing, default=0) + 1
        path = self.root / f"{number:06d}"
        path.mkdir()
        return path

    def __call__(self, frame, action_ids):
        with self._lock:
            return self._decide(frame, action_ids)

    @staticmethod
    def decode_choice(content, action_ids):
        if not isinstance(content, str) or content.strip() not in action_ids:
            raise RunnerError("Vision model did not choose exactly one admitted action")
        return content.strip()

    def _decide(self, frame, action_ids):
        ids = tuple(action_ids)
        if (not ids or len(set(ids)) != len(ids)
                or not all(isinstance(a, str) and a and a == a.strip() for a in ids)):
            raise RunnerError("Vision policy received malformed action IDs")
        image = getattr(frame, "image", None)
        png = render_png(image, self.palette, self.scale)
        call = self._call_dir()
        receipt = {
            "status": "started", "call": call.name,
            "frame": {"tic": getattr(frame, "tic", None), "state_id": getattr(frame, "state_id", None),
                      "indexed_sha256": _sha(bytes(image))},
            "png": {"file": "frame.png", "sha256": _sha(png), "bytes": len(png),
                    "width": WIDTH * self.scale, "height": HEIGHT * self.scale},
            "allowed": list(ids), "choice": None, "content": None,
            "model": {"path": str(self.model), "bytes": self.model.stat().st_size},
            "projector": {"path": str(self.projector), "bytes": self.projector.stat().st_size},
            "executable": str(self.executable), "timing": {}, "server": {},
        }
        _atomic_write(call / "frame.png", png)
        timing = receipt["timing"]
        process = None
        stdout = stderr = None
        started = time.monotonic()
        try:
            port = _free_port()
            argv = self.argv(port)
            body = self.request_body(png, ids)
            api_key = secrets.token_urlsafe(24)
            env = _clean_env()
            env["LLAMA_API_KEY"] = api_key
            _atomic_json(call / "argv.json", argv)
            _atomic_json(call / "request.json", body)
            stdout = open(call / "server.stdout.txt", "wb")
            stderr = open(call / "server.stderr.txt", "wb")
            try:
                process = self._spawn(argv, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                                      env=env, cwd=str(call), shell=False)
            except OSError:
                raise RunnerError("Vision server could not start") from None
            receipt["server"]["port"] = port
            receipt["server"]["pid"] = process.pid
            self._wait_ready(process, port)
            timing["startup_s"] = round(time.monotonic() - started, 3)
            sent = time.monotonic()
            status, raw = self._post(port, body, api_key)
            timing["request_s"] = round(time.monotonic() - sent, 3)
            _atomic_write(call / "response.json", raw)
            receipt["server"]["http_status"] = status
            if status != 200:
                raise RunnerError("Vision server rejected the request")
            try:
                reply = json.loads(raw)
                choice0 = reply["choices"][0]
                content = choice0["message"]["content"]
            except (ValueError, KeyError, IndexError, TypeError):
                raise RunnerError("Vision server returned a malformed reply") from None
            receipt["content"] = content
            receipt["finish_reason"] = choice0.get("finish_reason")
            receipt["usage"] = reply.get("usage")
            receipt["server_timings"] = reply.get("timings")
            choice = self.decode_choice(content, ids)
        except BaseException as error:
            receipt["status"] = "failed"
            receipt["error"] = (error.public_message if isinstance(error, RunnerError)
                                else type(error).__name__)
            self._finish(process, stdout, stderr, call, receipt, started)
            if isinstance(error, RunnerError) or not isinstance(error, Exception):
                raise
            raise RunnerError("Vision policy failed") from None
        receipt["status"] = "ok"
        receipt["choice"] = choice
        self._finish(process, stdout, stderr, call, receipt, started)
        if receipt["server"].get("exit_code") is None:
            receipt["status"] = "failed"
            receipt["error"] = "Vision server did not exit"
            _atomic_json(call / "receipt.json", receipt)
            raise RunnerError("Vision server did not exit")
        return choice

    def _wait_ready(self, process, port):
        deadline = time.monotonic() + self.startup_timeout
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RunnerError("Vision server exited before it was ready")
            try:
                connection = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
                try:
                    connection.request("GET", "/health")
                    if connection.getresponse().status == 200:
                        if process.poll() is not None:
                            raise RunnerError("Vision server exited before it was ready")
                        return
                finally:
                    connection.close()
            except (OSError, http.client.HTTPException):
                pass
            time.sleep(0.25)
        raise RunnerError("Vision server did not become ready in time")

    def _post(self, port, body, api_key):
        data = json.dumps(body).encode("utf-8")
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=self.request_timeout)
        try:
            connection.request("POST", "/v1/chat/completions", body=data, headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            })
            response = connection.getresponse()
            return response.status, response.read(1 << 20)
        except (OSError, http.client.HTTPException):
            raise RunnerError("Vision server request failed") from None
        finally:
            connection.close()

    def _finish(self, process, stdout, stderr, call, receipt, started):
        stopping = time.monotonic()
        if process is not None:
            try:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=self.stop_timeout)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=self.stop_timeout)
            except Exception:
                pass
            receipt["server"]["exit_code"] = process.poll()
        for handle in (stdout, stderr):
            if handle is not None:
                handle.close()
        receipt["timing"]["shutdown_s"] = round(time.monotonic() - stopping, 3)
        receipt["timing"]["total_s"] = round(time.monotonic() - started, 3)
        receipt["traces"] = self._traces(call)
        self.last_receipt = receipt
        _atomic_json(call / "receipt.json", receipt)

    @staticmethod
    def _traces(call):
        lines = []
        for name in ("server.stderr.txt", "server.stdout.txt"):
            try:
                text = (call / name).read_text("utf-8", errors="replace")
            except OSError:
                continue
            for line in text.splitlines():
                if any(word in line.lower() for word in TRACE_WORDS):
                    lines.append(line[:300])
        return lines[-60:]
