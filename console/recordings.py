"""Browse-only exports of the two independently audited Colab routes."""

from hashlib import sha256
import json
from pathlib import Path

from .runner import Action, Frame, INDEXED_BYTES, RunnerError

ROOT = Path(__file__).resolve().parent / "recordings"
RECORDINGS = {
    "route-a": ("26776eab73ea5050417f2a0ce9416010f112eedffbda08d35a0a3b2586835825", 225, 764),
    "route-b": ("d84c9f3b2db317ea3776bc72a0321fc3cfe8b7b2d0a450488584964954761a2b", 136, 479),
}


def load_recording(name):
    pin, count, last = RECORDINGS[name]
    data = (ROOT / f"{name}.json").read_bytes()
    if sha256(data).hexdigest() != pin:
        raise RunnerError("Recording manifest failed verification")
    guide = json.loads(data)
    pixels = (ROOT / f"{name}.indexed").read_bytes()
    rows = guide["frames"]
    if len(pixels) != count * INDEXED_BYTES or len(rows) != count:
        raise RunnerError("Recording has a missing or incomplete frame")
    history = []
    previous = 0
    for i, row in enumerate(rows):
        image = pixels[i * INDEXED_BYTES:(i + 1) * INDEXED_BYTES]
        tic = row["tic"]
        if tic <= previous or sha256(image).hexdigest() != row["indexed_sha256"]:
            raise RunnerError("Recording frame order or pixels failed verification")
        action = row["action"]
        frame = Frame(tic, row["state_id"], image, {
            "label": "Recorded · PrBoom+ matched",
            "detail": "Accepted stock Prism L4 publication",
            "metrics": {"indexed_sha256": row["indexed_sha256"],
                        "receipt_sha256": row["receipt_sha256"]},
        })
        history.append((frame, Action(action, action.replace("_", " ").capitalize(), b"") if action else None))
        previous = tic
    if rows[0]["tic"] != 1 or previous != last:
        raise RunnerError("Recording endpoints failed verification")
    return guide["label"], history
