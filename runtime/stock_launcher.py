"""Verify the stock starting cut and freeze the two-command launch plan on CPU."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import struct


ROOT = Path(__file__).resolve().parents[1]
RUNTIME = "stock Prism b12128"
REVISION = "d7b28968306207fd176e7ff10796ccb6be607865"
# Published by the pinned stock Bonsai run as original_checkpoint_sha256.
BASE_CHECKPOINT_SHA256 = "d406b1e912c0d2a4c124ad10bf38a76ae662fdc4d24b176451403dc7b7f30409"
COMMANDS = ("32000000", "00000500")
ROUTE_COMMANDS = {"forward": COMMANDS, "backward": ("ce000000", "00000500")}
FRAME_TARGET = {"positions": 17_000, "seconds": 90}
FRAME_LIMITS = {"positions": 20_000, "seconds": 90}
CPU_PLAYER_GRAPHS = {
    1021: "e3b5494db3cde94150b545c1dd3fa59e1bc7fb4594cfcc50f87f26d1dd029f3f",
    1022: "416cb71a02f9b6d1a7f51063ee340fba33e7d82289e9723fcae50324a5bda9cd",
}
CPU_PLAYER_RECEIPT = "e2e9126e5dea3df6c7fd28dee5d1d03b030bbf3f3b2a3f18a439f07455a29ba9"
CARRY = "evidence/1021-pre.cpu.json"
PROOF = "runtime/anchor/frame-live.json"
COMPARISON = "runtime/anchor/verified-frame-1020.json"
INDEXED = "runtime/anchor/1020.indexed"
ANCHOR_PINS = {
    CARRY: "f7cf6fdd5c5cd21077ecf75c69b7932aff9d0f18a798ff4ee7456809b46bc500",
    PROOF: "f17cfd162373c26427e148d627eff37cf1f3a7abdd0b2de759c81fd272bfd67b",
    COMPARISON: "3af1c1e24392f92572fc5ae6ec83030ad35d19db4dfff6e8f3e2e2d33d3a0905",
    INDEXED: "13e6a9161d595deb96503522a41d133852d356ef680ec97cb06af2085f618507",
}


def route_command(frame, branch="forward"):
    if frame not in (1021, 1022) or branch not in ROUTE_COMMANDS:
        raise ValueError("The tic or branch is outside the admitted navigation route")
    return ROUTE_COMMANDS[branch][frame - 1021]


def command_fields(hexword):
    if not isinstance(hexword, str) or not re.fullmatch(r"[0-9a-f]{8}", hexword):
        raise ValueError("A command must contain four lowercase hexadecimal short-tic bytes")
    packet = bytes.fromhex(hexword)
    if packet[0] == 0x80:
        raise ValueError("The demo terminator is outside the command domain")
    forward, side, turn, buttons = struct.unpack("<bbbB", packet)
    return {"forwardmove": forward, "sidemove": side, "angleturn": turn << 8, "buttons": buttons}


def read_pinned(root, name):
    expected = ANCHOR_PINS[name]
    data = (root / name).read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Pinned starting artifact differs at {name}")
    return data


def read_anchor(root):
    carry = json.loads(read_pinned(root, CARRY))
    proof = json.loads(read_pinned(root, PROOF))
    comparison = json.loads(read_pinned(root, COMPARISON))
    indexed = read_pinned(root, INDEXED)
    demo, provenance = carry["demo"], carry["provenance"]
    pins = provenance["source_sha256"]
    if not (
        carry["state_version"] == "frame-pre-tic-v1"
        and carry["frame"] == carry["epoch"] == 1021
        and carry["boundary"]["leveltime"] == 1020
        and provenance["prior_epoch"] == proof["frame"] == comparison["frame"] == 1020
        and demo["lump"] == "DEMO1"
        and demo["offset"] == provenance["ticker_demo_cursor"] == 4093
        and demo["command"] == command_fields(demo["bytes"])
        and pins["native_baseline_comparison"] == ANCHOR_PINS[COMPARISON]
        and pins["frame_run"] == comparison["stock_frame_sha256"] == ANCHOR_PINS[PROOF]
        and pins["previous_ingress"] == comparison["prestate_sha256"] == proof["prestate_sha256"]
        and pins["ticker_publication"] == comparison["poststate_sha256"]
        and pins["ticker_receipt"] == comparison["render_bound_ticker_sha256"] == proof["ticker_receipt_sha256"]
        and pins["renderer_indexed"] == comparison["render"]["indexed_sha256"]
        and pins["renderer_indexed"] == proof["indexed_sha256"] == ANCHOR_PINS[INDEXED]
        and len(indexed) == comparison["render"]["indexed_bytes"] == 80 * 50
        and proof["stock_plan_sha256"] == comparison["stock_plan_sha256"]
        and proof["within_limits"] is True
        and proof["player_language"]["untouched_language_handoff"] is True
        and comparison["candidate_rng_event_order_compared"] is True
        and [tic for tic, _ in proof["previous_frames"]] == list(range(1000, 1020))
    ):
        raise ValueError("Starting carry, physical frame ledger, and independent comparison disagree")
    return carry, proof


def read_build_manifest(path):
    if path.name != "build.json":
        raise ValueError("Use the CPU geometry builder's build.json manifest")
    with path.open("rb") as file:
        data = file.read(65_537)
    if len(data) > 65_536:
        raise ValueError("CPU geometry build manifest exceeds 64 KiB")
    report = json.loads(data)
    if (
        not isinstance(report, dict)
        or report.get("schema") != "qwen-it-run-doom.cpu-geometry-build.v1"
        or report.get("runtime_target") != RUNTIME
        or report.get("stock_execution_verified") is not False
    ):
        raise ValueError("Expected a CPU geometry build manifest for stock Prism b12128")
    frames = report.get("frames")
    if not isinstance(frames, list) or len(frames) != len(COMMANDS):
        raise ValueError("CPU geometry build must cover both tics")
    for frame, (tic, command) in zip(frames, enumerate(COMMANDS, 1021), strict=True):
        if not isinstance(frame, dict) or (frame.get("frame"), frame.get("command_hex")) != (tic, command):
            raise ValueError(f"CPU geometry build differs from the admitted command at tic {tic}")
    return {"manifest_sha256": sha256(data).hexdigest(), "verification": "manifest reference only",
            "stock_execution_verified": False}


def qualify_build(directory, geometry, root):
    draw_path = directory / "draws/report.json"
    report_bytes = draw_path.read_bytes()
    report = json.loads(report_bytes)
    route = json.loads((root / "evidence/two-command.json").read_bytes())
    topology = (directory / "topology/build.json").read_bytes()
    planes = (directory / "planes/build.json").read_bytes()
    if report["native_trace_sha256"] != route["native_trace_sha256"]:
        raise ValueError("The CPU draw qualification used a different native trace")
    for row, expected, topo, plane in zip(report["frames"], route["frames"], json.loads(topology)["frames"],
                                          json.loads(planes)["frames"], strict=True):
        if (row["frame"], row["command_hex"], row["poststate_sha256"], row["native"]["indexed_sha256"]) != (
            expected["frame"], expected["command_hex"], expected["poststate_sha256"], expected["render"]["indexed_sha256"]
        ) or (row["native"]["indexed_bytes"] != 4000 or row["stages"].get("topology") != topo
              or topo["topology_sha256"] != plane["topology_sha256"]):
            raise ValueError("The CPU draw qualification differs from the admitted two-command route")
    return {"geometry_manifest_sha256": geometry["manifest_sha256"],
            "topology_manifest_sha256": sha256(topology).hexdigest(), "plane_manifest_sha256": sha256(planes).hexdigest(),
            "draw_report_sha256": sha256(report_bytes).hexdigest(), "stock_execution_verified": False}


def freeze(commands=COMMANDS, *, root=ROOT, build=None, qualification=None):
    """Describe the command dependencies without releasing a physical worker."""
    commands = tuple(commands)
    fields = [command_fields(command) for command in commands]
    if commands != COMMANDS:
        raise ValueError("This branch requires forward (32000000) then turn (00000500)")
    carry, proof = read_anchor(root)
    cursor = carry["demo"]["offset"]
    plan = {
        "schema": "doom-forward-turn-stock-preflight-v1",
        "runtime": RUNTIME,
        "runtime_revision": REVISION,
        "base_checkpoint_sha256": BASE_CHECKPOINT_SHA256,
        "launch_ready": False,
        "anchor": {
            "frame": 1020,
            "carry_sha256": ANCHOR_PINS[CARRY],
            "artifacts_sha256": ANCHOR_PINS.copy(),
            "history": proof["previous_frames"] + [[1020, ANCHOR_PINS[INDEXED]]],
        },
        "commands": [
            {
                "frame": 1021, "command_hex": commands[0], "command": fields[0], "command_offset": cursor,
                "parent_frame": 1020, "prestate_sha256": ANCHOR_PINS[CARRY],
                "cpu_player_graph_sha256": CPU_PLAYER_GRAPHS[1021],
            },
            {
                "frame": 1022, "command_hex": commands[1], "command": fields[1], "command_offset": cursor + 4,
                "parent_frame": 1021, "prestate_sha256": None,
                "prestate_source": "Carry derived from independently accepted physical forward frame 1021",
                "cpu_player_graph_sha256": CPU_PLAYER_GRAPHS[1022],
            },
        ],
        "stage_order": [
            "Physical player cut bound to command, parent carry, and graph",
            "Physical ticker publication with ordered world updates and RNG from the player cut",
            "Stock draw workers bound to the ticker publication and immutable WAD assets",
            "Stock sampler publication with ordered stores and prior visible history",
            "Independent PrBoom+ comparison and successor carry from the physical publications",
        ],
        "source_references": {
            "study_player_graph": "step4b/freeplay-cpu/player/live_player.py:compile_player",
            "study_player_cpu_receipt": {
                "path": "step4b/freeplay-cpu/player/player-receipt.json", "sha256": CPU_PLAYER_RECEIPT,
            },
            "study_ticker_graph": "step4b/freeplay-cpu/ticker/closure.py:Candidate",
            "study_stock_renderer": "step4b/renderer/stock_tile.py:hold",
            "study_stock_carry": "step4a/state/continuation.py:carry",
            "study_acceptance": "step4b/freeplay-cpu/session/session.py:read_accepted",
            "cpu_layout_build": "runtime/build_forward_turn.py",
            "cpu_topology_build": "runtime/build_topology.py",
            "cpu_draw_qualification": "stock_draw/qualify.py",
            "command_launcher": "runtime/stock_session.py",
        },
        "frame_target": FRAME_TARGET.copy(),
        "frame_limits": FRAME_LIMITS.copy(),
        "pending": [
            "Player and ticker model bindings for the admitted forward and turn graphs",
            "Stock tile and draw-worker integration for both updated cameras",
            "Prior physical display history transport and stock sampler binding",
            "Physical forward frame acceptance before binding the turn to its successor carry",
        ],
    }
    if build is not None:
        plan["cpu_geometry_build"] = read_build_manifest(build)
    if qualification is not None:
        geometry = read_build_manifest(qualification / "geometry/build.json")
        plan["cpu_draw_qualification"] = qualify_build(qualification, geometry, root)
    canonical = json.dumps(plan, sort_keys=True, separators=(",", ":")).encode("ascii")
    return plan | {"plan_sha256": sha256(canonical).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commands", nargs=2, metavar=("FORWARD", "TURN"), default=COMMANDS)
    parser.add_argument("--build", type=Path, help="Freeze the digest of a CPU geometry build.json manifest")
    args = parser.parse_args()
    try:
        plan = freeze(args.commands, build=args.build)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
