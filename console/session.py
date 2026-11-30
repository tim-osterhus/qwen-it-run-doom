"""Accepted-state session: one turn at a time, stale parents rejected, reset-safe.

Public state ids are ``<epoch>:<runner state id>``. Each reset draws a fresh
random epoch, so ids issued before a reset (or by an earlier server process)
can never be admitted as parents, even though the runner's own ids repeat.
"""

import base64
import secrets
import threading

from controller import step

from .runner import INDEXED_BYTES, RunnerError

_META_TYPES = (str, int, float, bool)


class ApiError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status
        self.message = message


def _b64(data):
    return base64.b64encode(data).decode("ascii")


def _flat(value):
    return (isinstance(value, dict) and bool(value)
            and all(isinstance(k, str) and isinstance(v, _META_TYPES) for k, v in value.items()))


def _metadata(value):
    """Verification metadata, or None when absent or malformed.

    Accepted shape: scalar string/number/bool fields (conventionally ``label``
    and ``detail``) plus an optional flat ``metrics`` object of scalars.
    """
    if not isinstance(value, dict) or not value:
        return None
    scalars = {k: v for k, v in value.items() if k != "metrics"}
    if scalars and not _flat(scalars):
        return None
    result = dict(scalars)
    if "metrics" in value:
        if not _flat(value["metrics"]):
            return None
        result["metrics"] = dict(value["metrics"])
    return result


def _valid_frame(frame):
    return (isinstance(getattr(frame, "tic", None), int)
            and isinstance(getattr(frame, "state_id", None), str) and frame.state_id
            and isinstance(getattr(frame, "image", None), bytes) and len(frame.image) == INDEXED_BYTES)


def _action_view(action):
    return {"id": action.id, "label": action.label}


class Session:
    """Owns the accepted head and history; delegates choice/submit to controller.step."""

    def __init__(self, runner, palette, *, policy=None):
        """Accept RGB palette bytes (or a loader) and an optional policy(frame, action_ids)."""
        self._runner = runner
        self._palette = palette
        self._policy = policy
        self._lock = threading.Lock()
        self._pending = None
        self._start(self._runner.initial())

    def _start(self, frame):
        if not _valid_frame(frame):
            raise RunnerError("Runner returned a malformed initial frame")
        self._epoch = secrets.token_hex(6)
        self._head = frame
        self._history = [(frame, None)]

    def _palette_b64(self):
        palette = self._palette() if callable(self._palette) else self._palette
        if not isinstance(palette, bytes) or len(palette) != 768:
            raise ApiError(503, "Palette is not installed")
        return _b64(palette)

    def _public_id(self, frame, epoch):
        return f"{epoch}:{frame.state_id}"

    def _frame_view(self, frame, epoch):
        return {"tic": frame.tic, "state_id": self._public_id(frame, epoch),
                "indexed_b64": _b64(frame.image), "verification": _metadata(frame.verification)}

    def _snapshot(self, head, history, allowed, epoch, *, pending=False, source=None):
        rows = []
        for frame, action in history:
            row = self._frame_view(frame, epoch)
            row["action"] = None if action is None else _action_view(action)
            rows.append(row)
        return {"source": source if source is not None else self._runner.source,
                "frame": self._frame_view(head, epoch),
                "palette_b64": self._palette_b64(), "pending": pending,
                "policy": getattr(self._policy, "label", None),
                "allowed": [_action_view(a) for a in allowed.values()], "history": rows}

    def _allowed(self, frame):
        try:
            allowed = self._runner.allowed(frame)
        except Exception:
            return {}
        return allowed if isinstance(allowed, dict) else {}

    def snapshot(self):
        """Accepted state only; available while a turn is pending (allowed is then empty)."""
        with self._lock:
            head, history, epoch, pending = self._head, list(self._history), self._epoch, self._pending
        allowed = {} if pending else self._allowed(head)
        return self._snapshot(head, history, allowed, epoch, pending=pending is not None)

    def replay(self, recording=None):
        """The full recorded route for browsing; never changes accepted state."""
        if recording is not None:
            from .recordings import RECORDINGS, load_recording

            if recording not in RECORDINGS:
                raise ApiError(404, "Unknown recording")
            try:
                source, history = load_recording(recording)
            except (OSError, RunnerError, ValueError, KeyError, TypeError):
                raise ApiError(502, "Recording failed verification") from None
            return self._snapshot(history[0][0], history, {}, f"replay-{recording}", source=source)
        route = getattr(self._runner, "recorded_route", None)
        if route is None:
            raise ApiError(404, "This runner has no recorded route")
        try:
            history = list(route())
        except Exception:
            raise ApiError(502, "Recorded route is unavailable") from None
        if not history or not all(_valid_frame(frame) for frame, _ in history):
            raise ApiError(502, "Recorded route is malformed")
        return self._snapshot(history[0][0], history, {}, "replay")

    def turn(self, parent_id, action=None, scripted=False):
        with self._lock:
            if self._pending is not None:
                raise ApiError(409, "A turn is already pending")
            head, epoch = self._head, self._epoch
            if parent_id != self._public_id(head, epoch):
                raise ApiError(409, "Parent is not the accepted head")
            allowed = self._allowed(head)
            if not allowed:
                raise ApiError(409, "No actions are allowed from this frame")
            if not scripted and action not in allowed:
                raise ApiError(409, "Action is not allowed from this frame")
            token = object()
            self._pending = token
        successor = None
        try:
            if scripted:
                try:
                    choice = (self._policy(head, tuple(allowed)) if self._policy is not None
                              else self._runner.scripted(head))
                except RunnerError as error:
                    raise ApiError(502, error.public_message) from None
                except Exception:
                    raise ApiError(502, "Policy could not choose a turn") from None
                action = choice.strip() if isinstance(choice, str) else None
                if action not in allowed:
                    raise ApiError(502, "Policy must choose exactly one admitted action")
            successor = self._advance(head, allowed, action)
        finally:
            # Clear pending and publish in one critical section, so no second
            # turn can be admitted against the old head in between.
            with self._lock:
                owned = self._pending is token
                if owned:
                    self._pending = None
                if successor is not None:
                    if not owned or self._epoch != epoch or self._head is not head:
                        raise ApiError(409, "Session changed while the turn was pending")
                    self._head = successor
                    self._history.append((successor, allowed[action]))
                    history = list(self._history)
        return self._snapshot(successor, history, self._allowed(successor), epoch)

    def _advance(self, head, allowed, action):
        failure = []

        def submit(parent, packet):
            try:
                return self._runner.submit(parent, packet)
            except Exception as error:
                failure.append(error)
                raise

        packets = {key: getattr(value, "packet", None) for key, value in allowed.items()}
        try:
            successor = step(head, packets, lambda _frame, _labels: action, submit)
        except Exception as error:
            if failure and isinstance(failure[0], RunnerError):
                raise ApiError(502, failure[0].public_message) from None
            if failure:
                raise ApiError(502, "Runner failed to publish a verified successor") from None
            message = str(error) if isinstance(error, ValueError) else "Runner returned an invalid successor"
            raise ApiError(502, message) from None
        if not _valid_frame(successor):
            raise ApiError(502, "Runner returned a malformed frame")
        return successor

    def reset(self):
        with self._lock:
            if self._pending is not None:
                raise ApiError(409, "Reset is not allowed while a turn is pending")
            reset = getattr(self._runner, "reset", None)
            if reset is None:
                raise ApiError(409, "This runner cannot restart its journal")
            try:
                self._start(reset())
            except Exception:
                raise ApiError(502, "Runner could not restore the initial frame") from None
            head, history, epoch = self._head, list(self._history), self._epoch
        return self._snapshot(head, history, self._allowed(head), epoch)
