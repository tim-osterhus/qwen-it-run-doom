"""The replaceable runner seam behind the console, plus the recorded-evidence runner.

Trust boundary
--------------
A runner owns verification. ``submit`` must only return a frame after the runner
has verified its publication (for a live adapter: the stock run finished within
limits and its receipts match). The console never re-derives pixels; it checks
the shape of what it is handed (tic continuity via ``controller.step``, a fresh
state id, 4000 indexed bytes, JSON-safe metadata), keeps the accepted frame, and
shows only accepted frames.

Runner contract (duck-typed; ``RecordedRunner`` is the reference)::

    source: str                         # shown verbatim as the snapshot source
    initial() -> Frame                  # the accepted head when opening a session
    allowed(frame) -> {id: Action}      # admitted choices from this accepted frame
    scripted(frame) -> id               # the recorded/expected policy choice
    submit(parent_state_id, packet) -> Frame
                                        # blocks until a verified successor exists;
                                        # raises (ideally RunnerError) when it cannot
    reset() -> Frame                    # optional; reset journal and return the anchor atomically
    recorded_route() -> [(Frame, Action | None)]   # optional, browse-only replay

``allowed`` is a quick read for the supplied accepted frame. If a live adapter
cannot reset its journal, omit ``reset`` and the session will reject Restart.

Exceptions raised by a runner are reported to API clients only through
``RunnerError.public_message``; any other exception text is withheld.
"""

from dataclasses import dataclass, field
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INDEXED_BYTES = 4000
EVIDENCE = "evidence/two-command.json"
EVIDENCE_SHA256 = "4b6d2c99d531780384fd573e968bea7c6584172ea4b4a3d33c3eb3677959dc16"
FRAME_FILES = {1021: "evidence/1021.indexed", 1022: "evidence/1022.indexed"}


class RunnerError(Exception):
    """A runner failure whose ``public_message`` is safe to show a browser."""

    def __init__(self, public_message, *args):
        super().__init__(public_message, *args)
        self.public_message = public_message


@dataclass(frozen=True)
class Action:
    id: str
    label: str
    packet: bytes


@dataclass(frozen=True)
class Frame:
    """An accepted frame. ``image`` keeps the name used by controller.AcceptedFrame."""

    tic: int
    state_id: str
    image: bytes
    verification: dict = field(default=None, compare=False)


FORWARD = Action("forward", "Forward", bytes.fromhex("32000000"))
TURN = Action("turn", "Turn", bytes.fromhex("00000500"))


def _pinned(root, name, expected):
    data = (root / name).read_bytes()
    if sha256(data).hexdigest() != expected:
        raise RunnerError(f"Recorded artifact {name} does not match its pin")
    return data


def load_recorded_route(root=ROOT):
    """Load 1020 (stock capture) -> forward -> 1021 -> turn -> 1022 (CPU-verified).

    Every byte is checked against the project pins: the 1020 anchor against
    ``runtime.stock_launcher.ANCHOR_PINS`` and 1021/1022 against the per-frame
    ``render.indexed_sha256`` and ``command_hex`` in evidence/two-command.json.
    """
    from runtime.stock_launcher import ANCHOR_PINS, COMMANDS, COMPARISON, INDEXED, PROOF

    root = Path(root)
    comparison = json.loads(_pinned(root, COMPARISON, ANCHOR_PINS[COMPARISON]))
    proof = json.loads(_pinned(root, PROOF, ANCHOR_PINS[PROOF]))
    anchor = _pinned(root, INDEXED, ANCHOR_PINS[INDEXED])
    if comparison["frame"] != 1020 or comparison["render"]["indexed_sha256"] != ANCHOR_PINS[INDEXED]:
        raise RunnerError("Recorded 1020 anchor does not match its comparison record")
    frames = [Frame(1020, comparison["poststate_sha256"], anchor, {
        "label": "Stock capture",
        "detail": "stock Prism b12128 frame compared with PrBoom+",
        "metrics": {
            "indexed_sha256": ANCHOR_PINS[INDEXED],
            "wall_seconds": round(proof["wall_seconds"], 2),
            "charged_positions": proof["charged_positions"],
            "within_limits": proof["within_limits"] is True,
        },
    })]

    report = json.loads(_pinned(root, EVIDENCE, EVIDENCE_SHA256))
    rows = {row["frame"]: row for row in report["frames"]}
    actions = [FORWARD, TURN]
    if [action.packet.hex() for action in actions] != list(COMMANDS):
        raise RunnerError("Recorded commands do not match the launch plan")
    for tic, action in zip((1021, 1022), actions):
        row = rows[tic]
        if row["command_hex"] != action.packet.hex():
            raise RunnerError(f"Recorded command for {tic} does not match")
        image = _pinned(root, FRAME_FILES[tic], row["render"]["indexed_sha256"])
        frames.append(Frame(tic, row["poststate_sha256"], image, {
            "label": "CPU-verified recorded evidence",
            "detail": row["render"]["scope"],
            "metrics": {
                "indexed_sha256": row["render"]["indexed_sha256"],
                "command_hex": row["command_hex"],
                "rng_draws": row["rng_draws"],
                "thinker_dispatches": row["thinker_dispatches"],
            },
        }))
    for frame in frames:
        if len(frame.image) != INDEXED_BYTES:
            raise RunnerError("Recorded frame has the wrong indexed size")
    return frames, actions


class RecordedRunner:
    """Replays recorded evidence; admits exactly one recorded choice per parent."""

    source = "recorded evidence"

    def __init__(self, frames, actions):
        if len(frames) != len(actions) + 1:
            raise ValueError("A route needs one action between consecutive frames")
        self._frames = tuple(frames)
        self._actions = tuple(actions)
        self._index = {frame.state_id: i for i, frame in enumerate(self._frames)}

    @classmethod
    def from_repository(cls, root=ROOT):
        return cls(*load_recorded_route(root))

    def initial(self):
        return self._frames[0]

    def reset(self):
        return self.initial()

    def _position(self, state_id):
        i = self._index.get(state_id)
        if i is None:
            raise RunnerError("Parent state is not on the recorded route")
        return i

    def allowed(self, frame):
        i = self._position(frame.state_id)
        if i >= len(self._actions):
            return {}
        action = self._actions[i]
        return {action.id: action}

    def scripted(self, frame):
        return self._actions[self._position(frame.state_id)].id

    def submit(self, parent_state_id, packet):
        i = self._position(parent_state_id)
        if i >= len(self._actions) or packet != self._actions[i].packet:
            raise RunnerError("Command is not the recorded successor of this parent")
        return self._frames[i + 1]

    def recorded_route(self):
        return [(frame, None if i == 0 else self._actions[i - 1]) for i, frame in enumerate(self._frames)]
