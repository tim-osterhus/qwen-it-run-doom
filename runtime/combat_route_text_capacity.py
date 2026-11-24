"""Qualify Bonsai text restore on the reference route's actual frame labels."""

import argparse
from pathlib import Path

from runtime import combat_discharge_sampler_stock as sampler, combat_frame_handoff, combat_route_ancestry
from runtime import stock_launcher
from runtime.stock_session import digest, encode, require, save_exact


def route_labels(trace, last):
    _, anchor = stock_launcher.read_anchor(stock_launcher.ROOT)
    frames = dict(anchor["previous_frames"])
    frames[1020] = anchor["indexed_sha256"]
    for display, rows in combat_route_ancestry.trace_blocks(trace, last):
        if display is None or display < 1020:
            continue
        row, = (row for row in rows if row[:2] == ["RF_END", str(display)])
        image = bytes.fromhex(row[2])
        require(len(image) == 4000, "Native route label has no complete indexed frame")
        image_sha = digest(image)
        if display == 1020:
            require(frames[display] == image_sha, "Reference labels have a different physical anchor")
        frames[display] = image_sha
    require(list(frames) == list(range(1000, last + 1)) and len(frames) <= 192,
            "Reference route labels are incomplete or exceed the extended parser")
    return "".join(f"frame {display} {image_sha}\n" for display, image_sha in frames.items()).encode("ascii")


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    payload = route_labels(args.trace, args.last)
    path = args.output / "route.labels.txt"
    save_exact(path, payload)
    wrapper = combat_frame_handoff.build(args.archive, args.output / "transport", extended=True)
    report = {"schema": "qwen-it-run-doom.route-text-capacity.v1", "frame_count": args.last - 999,
              "labels_sha256": digest(payload), "source_trace_sha256": digest(args.trace.read_bytes()),
              "runtime_revision": stock_launcher.REVISION, "launch_sha256": digest(wrapper.read_bytes()),
              "context_capacity": 12288, "stock_execution_verified": False,
              "scope": "Text history restore with reference labels"}
    if args.run:
        overlay, _, base, _ = sampler.bind(args.study, args.archive)
        pins = overlay.runtime.library_pins() | {str(p): digest(p.read_bytes()) for p in (wrapper, path, base)}
        require(pins[str(base)] == overlay.stock.ORIGINAL_SHA, "Reference route changed untouched Bonsai")
        prefix = args.output / "restore"
        with overlay.runtime.hardware_lock():
            overlay.stock.arm(prefix, (wrapper, "--text-state-check", overlay.stock.RUNTIME, base, path), pins)
        check = overlay.lazy.one(overlay.runtime.read_events(prefix.with_suffix(".json")), "text_state_check")
        require(check["next_exact"] and check["parked_text"]["position"] + 1 <= report["context_capacity"],
                "Extended history restore failed its next-token position or parity check")
        require(b"NVIDIA GeForce GTX 1080" in prefix.with_suffix(".stderr.log").read_bytes(), "Text restore missed the GTX 1080")
        report |= {"stock_execution_verified": True, "restore": check,
                   "physical_receipt_sha256": digest(prefix.with_suffix(".json").read_bytes())}
    save_exact(args.output / "capacity.json", encode(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("study", "archive", "trace", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--last", type=int, required=True)
    parser.add_argument("--run", action="store_true")
    run(parser.parse_args())
