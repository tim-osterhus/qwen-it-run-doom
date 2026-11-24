"""Build the carried CPU BSP and recurrent clip packet for each admitted tic."""

import argparse
import json
from pathlib import Path
import platform
import sys

from runtime.build_forward_turn import ROOT, digest, require, save_json
from stock_draw.qualify import bind_sources, bind_state, checked_geometry, cpu_only, read
from verify_evidence import native_tics, pinned


SCHEMA = "qwen-it-run-doom.cpu-topology-build.v1"
PACKET = "topology.json"


def read_topology(directory, receipt):
    frame = receipt["frame"]
    manifest = read(directory / "build.json")
    require(manifest["schema"] == SCHEMA and manifest["stock_execution_verified"] is False,
            "Expected the stock-layout CPU topology manifest")
    record, = [row for row in manifest["frames"] if row["frame"] == frame]
    require(record["cpu_poststate_sha256"] == receipt["poststate_sha256"]
            and record["command_hex"] == receipt["command_hex"],
            f"Topology packet belongs to a different frame {frame} command or post-tic state")
    raw = pinned(directory / str(frame) / PACKET, record["topology_sha256"])
    return json.loads(raw), record


def build(study, output, projection, geometry, evidence=ROOT / "evidence"):
    bind_sources(study.resolve(strict=True))
    from stock_draw import bsp

    hud = read(ROOT / "runtime/anchor/hud.widget.json")
    projection_rows = read(projection / "build.json")["frames"]
    route = read(evidence / "two-command.json")
    native = native_tics(pinned(evidence / "trace.native.log.gz", route["native_trace_sha256"]))
    output.mkdir()
    report = {"schema": SCHEMA, "runtime_target": "stock Prism b12128", "stock_execution_verified": False,
              "frames": []}
    for receipt in route["frames"]:
        frame = receipt["frame"]
        row, = [member for member in projection_rows if member["frame"] == frame]
        require(row["cpu_poststate_sha256"] == receipt["poststate_sha256"]
                and row["command_hex"] == receipt["command_hex"],
                f"Projection bank belongs to a different frame {frame} command or post-tic state")
        post = pinned(evidence / f"{frame}-post.cpu.json", receipt["poststate_sha256"])
        state, _ = bind_state(json.loads(post), hud)
        banks, bank_receipt = checked_geometry(geometry, receipt, state)
        pins = row["files_sha256"]
        program = pinned(projection / str(frame) / "wad-program.bin", pins["wad-program.bin"])
        screen_raw = pinned(projection / str(frame) / "cpu-screen-bank.json", pins["cpu-screen-bank.json"])
        screen = json.loads(screen_raw)
        require(pins["wad-program.bin"] == screen["wad_program_sha256"]
                == bank_receipt["input_sha256"]["wad-program.bin"], "Topology banks disagree on the WAD program")
        directory = output / str(frame)
        directory.mkdir()
        packet = bsp.build_tic(state, screen, banks, program, directory,
                               stale_control=receipt.get("stale_reply_control"))
        packet["native"] = bsp.verify_native(packet, native[frame], frame)
        path = directory / PACKET
        save_json(path, packet)
        report["frames"].append({"frame": frame, "command_hex": receipt["command_hex"],
                                 "cpu_poststate_sha256": receipt["poststate_sha256"],
                                 "wad_program_sha256": digest(program), "screen_bank_sha256": digest(screen_raw),
                                 "scale_bank_sha256": bank_receipt["input_sha256"]["cpu-scale-bank.bin"],
                                 "topology_sha256": digest(path.read_bytes()),
                                 "leaves": len(packet["leaf_events"]), "clip_tiles": len(packet["tiles"]),
                                 "dispatcher": packet["dispatch_receipt"], "clip": packet["clip_receipt"],
                                 "native": packet["native"], "source": packet["source"],
                                 "stale_reply_control": packet["stale_reply_control"],
                                 "files_sha256": {path.name: digest(path.read_bytes()) for path in sorted(directory.iterdir())}})
        print(f"Tic {frame}: {len(packet['leaf_events'])} leaf events and {len(packet['tiles'])} recurrent clip tiles",
              flush=True)
    save_json(output / "build.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--projection", type=Path, required=True)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, default=ROOT / "evidence")
    args = parser.parse_args()
    platform.uname()
    sys.addaudithook(cpu_only)
    build(args.study, args.output, args.projection, args.geometry, args.evidence)
