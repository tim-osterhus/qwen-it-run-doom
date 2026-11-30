"""Live stock runner: drives the reviewed ``runtime.navigation_worker`` for the console.

The worker owns PrBoom+ acceptance (native comparison, journal, carry,
publication and runtime checks). This adapter only launches it through a fixed
argv (``sys.executable -B -m runtime.navigation_worker``, cwd = repository,
no shell), keeps every artifact under the configured workspace, and checks the
worker's sealed result against the pins the worker itself publishes before it
hands the console a successor.

Route: 1020 (pinned anchor) -> Forward | Backward -> 1021 -> Turn -> 1022 -> end.
Startup is CPU-only (``--check`` and ``--make-anchor``); the GPU is first used by
a submitted turn. Failures keep the parent accepted and never fall back to
recorded evidence.
"""

import base64
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
import uuid

from .runner import INDEXED_BYTES, ROOT, Action, Frame, RunnerError

WORKER_MODULE = "runtime.navigation_worker"
CHECK_TIMEOUT = 600
TURN_TIMEOUT = 1800
_HEX64 = re.compile("[0-9a-f]{64}")
_HEAD = "accepted-head.json"


def _digest(data):
    return sha256(data).hexdigest()


def _file_sha(path):
    return _digest(Path(path).read_bytes())


def _within(path, root):
    try:
        return Path(path).resolve(strict=True).is_relative_to(root)
    except (OSError, ValueError):
        return False


class StockRunner:
    """Console runner contract (see console.runner) backed by stock Prism runs."""

    def __init__(self, bundle, workspace, *, check_timeout=CHECK_TIMEOUT, turn_timeout=TURN_TIMEOUT):
        from runtime import navigation_worker as worker, stock_launcher as plan

        self._worker, self._plan = worker, plan
        self._check_timeout, self._turn_timeout = check_timeout, turn_timeout
        self._lock = threading.Lock()
        try:
            self._bundle = Path(bundle).resolve(strict=True)
            if not self._bundle.is_file():
                raise OSError("bundle is not a file")
            self._workspace = Path(workspace).resolve()
            for name in ("anchor", "jobs", "logs"):
                (self._workspace / name).mkdir(parents=True, exist_ok=True)
        except OSError as error:
            raise RunnerError("Stock bundle or workspace is unavailable") from error
        self._jobs = self._workspace / "jobs"
        self._logs = self._workspace / "logs"
        self._actions = {
            "forward": Action("forward", "Forward", bytes.fromhex(plan.route_command(1021, "forward"))),
            "backward": Action("backward", "Backward", bytes.fromhex(plan.route_command(1021, "backward"))),
        }
        self._bundle_sha256 = _file_sha(self._bundle)
        self._validate_bundle()
        self._anchor = self._make_anchor()
        self._head = self._initial_head()

    # -- public contract -------------------------------------------------

    @property
    def source(self):
        return f"{self._plan.RUNTIME} live (navigation worker)"

    @property
    def provenance(self):
        return {"runtime": self._plan.RUNTIME, "runtime_revision": self._plan.REVISION,
                "worker": WORKER_MODULE, "schema": self._worker.SCHEMA,
                "bundle_sha256": self._bundle_sha256, "anchor_state_sha256": self._anchor.state_id,
                "target_positions": self._plan.FRAME_TARGET["positions"],
                "target_seconds": self._plan.FRAME_TARGET["seconds"]}

    def initial(self):
        return self._anchor

    def reset(self):
        """Return to the pinned anchor; earlier job directories are kept."""
        with self._lock:
            self._head = self._initial_head()
        return self._anchor

    def allowed(self, frame):
        entry = self._entry(frame.state_id)
        if entry is None or entry["frame"] != frame:
            raise RunnerError("Frame is not an accepted stock head")
        return self._allowed_for(entry)

    def scripted(self, frame):
        allowed = self.allowed(frame)
        for choice in ("forward", "turn"):
            if choice in allowed:
                return choice
        raise RunnerError("The stock route has ended")

    def submit(self, parent_state_id, packet):
        with self._lock:
            entry = self._entry(parent_state_id)
            if entry is None:
                raise RunnerError("Parent is not an accepted stock head")
            choices = [key for key, action in self._allowed_for(entry).items() if action.packet == packet]
            if len(choices) != 1:
                raise RunnerError("Command is not admitted from this stock head")
            choice = choices[0]
            branch = choice if entry["branch"] is None else entry["branch"]
            job_id = uuid.uuid4().hex
            output = self._jobs / job_id
            try:
                if _file_sha(self._bundle) != self._bundle_sha256:
                    raise RunnerError("Stock bundle changed after startup")
            except OSError as error:
                raise RunnerError("Stock bundle is unavailable") from error
            stdout = self._invoke_worker("--bundle", str(self._bundle), "--head", str(entry["head"]),
                                         "--command", choice, "--output", str(output))
            try:
                frame = self._accept(stdout, entry, choice, branch, job_id, output)
            except (KeyError, TypeError, ValueError, OSError, AttributeError) as error:
                self._diagnose(f"job {job_id} evidence rejected: {type(error).__name__}: {error}")
                raise RunnerError("Stock run did not publish verifiable evidence") from None
            self._head = {"frame": frame, "head": output / _HEAD, "branch": branch}
            return frame

    # -- worker seam -----------------------------------------------------

    def _invoke_worker(self, *args):
        """Run the trusted worker CLI once and return its stdout text.

        Diagnostics (argv, exit status, stdout, stderr) stay in workspace/logs.
        Raises RunnerError with a path-free message on launch failure, timeout
        or a nonzero exit.
        """
        argv = [sys.executable, "-B", "-m", WORKER_MODULE, *args]
        timeout = self._check_timeout if ("--check" in args or "--make-anchor" in args) else self._turn_timeout
        env = {key: value for key, value in os.environ.items() if key != "ODYSSEUS_DOOM_NAVIGATION_BUNDLE"}
        log = self._logs / f"{time.strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:12]}.log"
        try:
            result = subprocess.run(argv, cwd=ROOT, env=env, capture_output=True, text=True,
                                    encoding="utf-8", errors="replace", timeout=timeout, shell=False)
        except subprocess.TimeoutExpired as error:
            self._write_log(log, argv, "timeout", error.stdout, error.stderr)
            raise RunnerError("Stock worker timed out") from None
        except OSError as error:
            self._write_log(log, argv, f"launch failed: {error}", "", "")
            raise RunnerError("Stock worker could not start") from None
        self._write_log(log, argv, result.returncode, result.stdout, result.stderr)
        if result.returncode != 0:
            raise RunnerError("Stock worker rejected the run")
        return result.stdout

    # -- internals -------------------------------------------------------

    def _write_log(self, path, argv, status, stdout, stderr):
        def text(value):
            return value.decode("utf-8", "replace") if isinstance(value, bytes) else (value or "")
        try:
            path.write_text(f"argv: {json.dumps(argv)}\nstatus: {status}\n--- stdout ---\n{text(stdout)}"
                            f"\n--- stderr ---\n{text(stderr)}\n", encoding="utf-8")
        except OSError:
            pass

    def _diagnose(self, message):
        try:
            with (self._logs / "runner.log").open("a", encoding="utf-8") as out:
                out.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {message}\n")
        except OSError:
            pass

    def _initial_head(self):
        return {"frame": self._anchor, "head": self._anchor_path, "branch": None}

    def _entry(self, state_id):
        head = self._head
        return head if head["frame"].state_id == state_id else None

    def _allowed_for(self, entry):
        tic = entry["frame"].tic
        if tic == self._worker.ANCHOR:
            return dict(self._actions)
        if tic == self._worker.ANCHOR + 1:
            return {"turn": Action("turn", "Turn", bytes.fromhex(self._plan.route_command(1022, entry["branch"])))}
        return {}

    def _expected_indexed(self, branch, tic):
        return self._worker.NATIVE_INDEXED[branch][tic - 1021]

    def _validate_bundle(self):
        stdout = self._invoke_worker("--check", "--bundle", str(self._bundle))
        try:
            start = stdout.index("{")
            report = json.loads(stdout[start:])
            bundle = json.loads(self._bundle.read_bytes())
            ok = (report["stock_gpu_run"] is False and report["anchor"] == self._worker.ANCHOR
                  and report["runtime"] == self._plan.RUNTIME and report["target"] == self._plan.FRAME_TARGET
                  and set(report["routes"]) == set(self._actions)
                  and bundle.get("schema") == self._worker.SCHEMA and _HEX64.fullmatch(bundle["anchor_sha256"]))
            for branch, rows in report["routes"].items():
                ok = ok and [row["frame"] for row in rows] == [1021, 1022] and all(
                    row["native_exact"] is True and row["indexed_bytes"] == INDEXED_BYTES
                    and row["indexed_sha256"] == self._expected_indexed(branch, row["frame"])
                    and row["command_hex"] == self._plan.route_command(row["frame"], branch) for row in rows)
        except (ValueError, KeyError, TypeError, AttributeError, OSError) as error:
            self._diagnose(f"bundle check unreadable: {type(error).__name__}: {error}")
            ok = False
        if not ok:
            raise RunnerError("Stock bundle did not pass its CPU check")
        self._anchor_state = bundle["anchor_sha256"]

    def _make_anchor(self):
        from runtime.stock_launcher import ANCHOR_PINS, INDEXED

        path = self._workspace / "anchor" / _HEAD
        self._invoke_worker("--make-anchor", str(path))
        try:
            value = json.loads(path.read_bytes())
            image = base64.b64decode(value["indexed_b64"], validate=True)
            ok = (value["frame"] == self._worker.ANCHOR and value["actions"] == self._worker.ACTIONS[self._worker.ANCHOR]
                  and value["state_sha256"] == self._anchor_state and len(image) == INDEXED_BYTES
                  and _digest(image) == ANCHOR_PINS[INDEXED])
        except (ValueError, KeyError, TypeError, OSError) as error:
            self._diagnose(f"anchor unreadable: {type(error).__name__}: {error}")
            ok = False
        if not ok:
            raise RunnerError("Stock anchor does not match its pin")
        self._anchor_path = path
        return Frame(self._worker.ANCHOR, value["state_sha256"], image, {
            "label": "Stock anchor",
            "detail": f"pinned {self._plan.RUNTIME} tic {self._worker.ANCHOR} accepted head",
            "metrics": {"indexed_sha256": ANCHOR_PINS[INDEXED], "bundle_sha256": self._bundle_sha256},
        })

    def _accept(self, stdout, entry, choice, branch, job_id, output):
        """Check the worker's sealed completion against its own pins; return the successor."""
        parent = entry["frame"]
        tic = parent.tic + 1
        lines = [json.loads(line) for line in stdout.splitlines() if line.strip()]
        results = [line for line in lines if line.get("type") == "result"]
        if len(results) != 1 or lines[-1] is not results[0]:
            raise ValueError("expected exactly one final result line")
        result = results[0]
        image = base64.b64decode(result["indexed_b64"], validate=True)
        target = self._plan.FRAME_TARGET
        positions, seconds = result["positions"], result["wall_seconds"]
        checks = {
            "head": result["head"] == _HEAD,
            "job": result["job_id"] == job_id == output.name,
            "choice": result["command"] == choice,
            "parent": result["parent_state_sha256"] == parent.state_id,
            "tic": result["frame"] == tic,
            "state": isinstance(result["state_sha256"], str) and _HEX64.fullmatch(result["state_sha256"]) is not None
                     and result["state_sha256"] != parent.state_id,
            "image": len(image) == INDEXED_BYTES and _digest(image) == self._expected_indexed(branch, tic),
            "positions": type(positions) is int and 0 < positions <= target["positions"],
            "seconds": isinstance(seconds, (int, float)) and not isinstance(seconds, bool)
                       and 0 < seconds <= target["seconds"],
        }
        failed = [name for name, ok in checks.items() if not ok]
        if failed:
            raise ValueError(f"result checks failed: {failed}")
        if not output.is_dir() or output.resolve(strict=True).parent != self._jobs:
            raise ValueError("job directory is outside the workspace")
        head = json.loads((output / _HEAD).read_bytes())
        public = {key: value for key, value in result.items() if key not in ("type", "head")}
        if head != public | {"branch": branch, "actions": self._worker.ACTIONS[tic]}:
            raise ValueError("accepted head differs from the result line")
        publication = json.loads((output / "publication.json").read_bytes())
        if set(publication) != {"proof", "comparison", "carry"}:
            raise ValueError("publication is incomplete")
        if publication["carry"]["sha256"] != result["state_sha256"]:
            raise ValueError("published carry differs from the successor state ID")
        root = output.resolve(strict=True)
        for name, pin in publication.items():
            if not _within(pin["path"], root) or _file_sha(pin["path"]) != pin["sha256"]:
                raise ValueError(f"publication {name} is not sealed in the job")
        proof = json.loads(Path(publication["proof"]["path"]).read_bytes())
        if proof["charged_positions"] != positions or proof["wall_seconds"] != seconds:
            raise ValueError("proof budget differs from the result line")
        if _file_sha(Path(publication["proof"]["path"]).parent / "render/full.indexed") != _digest(image):
            raise ValueError("published indexed render differs")
        return Frame(tic, result["state_sha256"], image, {
            "label": "Stock Prism run",
            "detail": f"{self._plan.RUNTIME} {branch} tic {tic}, native-compared by the navigation worker",
            "metrics": {"indexed_sha256": _digest(image), "command_hex": self._plan.route_command(tic, branch),
                        "branch": branch, "job_id": job_id, "positions": positions,
                        "wall_seconds": round(float(seconds), 2), "within_target": True},
        })
