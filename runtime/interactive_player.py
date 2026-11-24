"""Export and run the bounded stock player for tics 1021 and 1022."""

import argparse
from importlib import import_module
import json
import os
from pathlib import Path
import platform
import shutil
import struct
import sys
from time import perf_counter_ns
from unittest.mock import patch

from runtime import stock_launcher as route
from runtime import stock_session as session
from verify_evidence import pinned


SHARED_SHA256 = "186a69dfbb33e7844249431405de505bebf6c1d1d6ae75961b355b0921b47700"
ABI_SHA256 = "d0e706d68f4de26c785fd8e669f03e4486957b95335cb989c1d6b98610504b3b"
SCHEMA = "step4b-player-relink-plan-v1"
FRAMES = tuple(route.CPU_PLAYER_GRAPHS)
BACKWARD_GRAPHS = {
    1021: "fb147f8c18bc96765fa6cf146b26e733853df18f04551e241805eabc1b9d4937",
    1022: "51612992f3e55e85d9309f65297411edef22e6e0e7da0a5fbaab4bfb31776f0b",
}
BACKWARD_ANCHORS = {1021: (-250112, -267008), 1022: (-226816, -241920)}
ABI_FIELDS = (
    "draft_count", "packed_rom_rows", "rom_seed_action", "entry_action", "entry_lanes", "actor_start_action",
    "commit_action", "movement_entry_word_order", "movement_entry_lanes", "movement_commit_action",
    "movement_commit_word_order", "movement_commit_physical_group", "movement_commit_physical_tag_channel",
    "movement_commit_physical_tag", "movement_commit_physical_value_channels", "live_frame_state",
)


def block_external(event, args):
    if event == "subprocess.Popen" or event.startswith(("os.exec", "os.spawn")) or event in {
        "os.system", "os.startfile"
    }:
        raise RuntimeError("Player export and qualification cannot launch external processes")


def load_research(study, live_directory, *, compiler=False):
    research = (study / "player").resolve(strict=True)
    live_directory = live_directory.resolve(strict=True)
    sys.path[:0] = [str(research), str(live_directory)]
    legacy = import_module("player_live")
    session.require(Path(legacy.__file__).resolve() == research / "player_live.py", "Wrong stock player worker")
    if not compiler:
        return legacy
    source = (study / "freeplay-cpu/player").resolve(strict=True)
    sys.path.insert(0, str(source))
    cpu = import_module("live_player")
    session.require(Path(cpu.__file__).resolve() == source / "live_player.py"
                    and Path(cpu.uncapped.__file__).resolve() == live_directory / "player1020_uncapped.py",
                    "Wrong CPU player graph compiler")
    return legacy, cpu


def graph_for(frame, branch):
    route.route_command(frame, branch)
    return (BACKWARD_GRAPHS if branch == "backward" else route.CPU_PLAYER_GRAPHS)[frame]


def profile(cpu, frame, branch):
    if branch == "backward":
        return BACKWARD_ANCHORS[frame], frame == 1022
    return (None if frame == 1021 else cpu.TURN_ANCHORS), True


def check_graph(graph, frame, branch="forward"):
    session.require(graph["graph_sha256"] == graph_for(frame, branch),
                    "Compiled player graph differs from the pinned CPU graph")


def export(legacy, cpu, frame, directory, *, branch="forward"):
    directory = directory.resolve()
    shared = cpu.baseline.previous.weapon_origin.STORAGE / "language-shared.gguf"
    session.require(shared.is_file() and directory.drive.lower() == shared.drive.lower(),
                    "Export on the volume of the existing shared stock language shard")
    directory.parent.mkdir(parents=True, exist_ok=True)
    session.require(shutil.disk_usage(directory.parent).free >= 2 * 1024**3,
                    "Player split export needs two GiB of available space")
    anchors, coasting = profile(cpu, frame, branch)
    port = cpu.port
    # The compiler only inspects attention matrices when claiming unused lanes.
    with patch.object(port.stock, "matrix_rows", return_value={}):
        program, wire, _, graph = cpu.compile_player(frame - 1, anchors, coasting=coasting)
    check_graph(graph, frame, branch)
    frozen = json.loads(pinned(legacy.FROZEN_ABI, ABI_SHA256))
    wire_json = json.loads(json.dumps(wire))
    session.require(all(wire_json[key] == frozen[key] for key in ABI_FIELDS),
                    "Player graph changes the pinned stock input or packet ABI")

    weights = cpu.bind.weights(program)
    projection, norm = weights["attn_v"], weights["nextn.shared_head_norm"]
    if anchors is None:
        cpu.relink.bind_projection(program, projection, norm)
    else:
        cpu.uncapped.bind_projection(program, wire, projection, norm)
    norm[program.raw[cpu.SOUTH_LEAF]] = 2.0**38 * port.stock.GAIN
    directory.mkdir(exist_ok=False)
    with patch.object(port.stock_models, "SHARED", shared):
        split = port.stock_models.build_split(directory / "player.gguf", weights,
                                              original=port.ORIGINAL, draft_count=wire["draft_count"])
    session.require(split["verified_base_sha256"] == route.BASE_CHECKPOINT_SHA256
                    and split["shared_sha256"] == SHARED_SHA256
                    and os.path.samefile(shared, split["language"]["path"]),
                    "Player split does not retain the pinned Bonsai language shard")
    with patch.multiple(port, WINDOW=frame - port.CARRIED, LAST_CLOCK=frame - 1):
        plan = port.component_plan(program, wire, graph["move_limit"], split) | graph
    plan |= {"schema": SCHEMA, "first_tic": frame, "last_tic": frame, "bob_clock_range": [frame - 1, frame - 1],
             "immutable_thing_ids": [port.base.COLLIDER], "runtime": route.RUNTIME,
             "runtime_revision": route.REVISION, "base_checkpoint_sha256": route.BASE_CHECKPOINT_SHA256,
             "command_domain": [route.route_command(frame, branch)], "typed_read_decode_sha256": ABI_SHA256}
    if branch == "backward":
        plan["branch"] = branch
    out = directory / "player-plan.json"
    raw = port.encode(plan)
    port.write(out, raw)
    return {"frame": frame, "player_plan": str(out), "player_plan_sha256": session.digest(raw),
            "stock_model_sha256": split["original_monolith_sha256"],
            "graph_sha256": graph["graph_sha256"], "ffn_rows": graph["ffn_rows"],
            "primary_stored_bytes": split["primary"]["stored_bytes"]}


def frame_for(legacy, player):
    frame = player.get("first_tic")
    branch = player.get("branch", "forward")
    session.require(frame in FRAMES and player.get("last_tic") == frame and player.get("schema") == SCHEMA
                    and player["clock"] == frame - 1 and player["graph_sha256"] == graph_for(frame, branch)
                    and player["runtime"] == route.RUNTIME and player["runtime_revision"] == route.REVISION
                    and player["base_checkpoint_sha256"] == legacy.stock.ORIGINAL_SHA == route.BASE_CHECKPOINT_SHA256
                    and legacy.stock.RUNTIME.name == "b12128-runtime"
                    and player["command_domain"] == [route.route_command(frame, branch)]
                    and player["typed_read_decode_sha256"] == ABI_SHA256
                    and player["shards_sha256"]["language"] == SHARED_SHA256,
                    "Player plan does not admit the pinned stock command and graph")
    return frame


def prepare(legacy, player_path, stock_path):
    data = legacy.prepare(player_path, stock_path)
    frame = frame_for(legacy, data["plan"])
    scope = session.read(data["stock_path"])
    session.require(scope.get("schema") == "step4b-interactive-plan-v1" and scope.get("frame") == frame
                    and scope.get("runtime") == route.RUNTIME and scope.get("runtime_revision") == route.REVISION
                    and scope.get("base_checkpoint_sha256") == route.BASE_CHECKPOINT_SHA256
                    and scope.get("branch", "forward") == data["plan"].get("branch", "forward")
                    and scope.get("interactive_command_domain") == data["plan"]["command_domain"]
                    and data["pins"][str(legacy.FROZEN_ABI)] == ABI_SHA256,
                    "Stock plan does not admit the player profile and typed ABI")
    for source in (Path(__file__).resolve(), Path(session.__file__).resolve()):
        data["pins"][str(source)] = session.digest(source.read_bytes())
        data["stamps"][str(source)] = legacy.stock_models.identity(source)
    return data | {"frame": frame}


def bind_task(task, data, *, pre_bytes=None):
    artifact = Path(task["artifact"]).resolve(strict=True)
    branch = session.bind_worker_command(Path(task["pre"]).read_bytes() if pre_bytes is None else pre_bytes,
                                         data["stock_path"].read_bytes(), artifact.read_bytes(),
                                         task["artifact_sha256"])
    session.require(branch["tic"] == task["epoch"] == data["frame"]
                    and branch["stock_plan_sha256"] == data["stock_sha"]
                    and branch["player_plan_sha256"] == data["player_sha"]
                    and branch["interactive_ticket_sha256"] == task["interactive_ticket_sha256"],
                    "Released command does not match this player, stock plan, and interactive ticket")
    return branch


def packed_command(wire, binary):
    tic = import_module("stock_input").chase_fixture.tic
    at = len(tic.MAGIC)
    rom_rows, actor_rows = struct.unpack_from("<HH", binary, at)
    session.require(binary[:at] == tic.MAGIC and rom_rows == wire["packed_rom_rows"] and actor_rows == 0,
                    "Packed player input has the wrong stock row header")
    at += 4
    for _ in range(rom_rows):
        count, = struct.unpack_from("<H", binary, at)
        at += 2 + 6 * count
    count, = struct.unpack_from("<H", binary, at)
    lanes = dict(struct.iter_unpack("<Hf", binary[at + 2:]))
    session.require(len(lanes) == count, "Packed player input has the wrong entry row length")
    values = [lanes.get(i, 0) / tic.movement.thrust.GAIN for i in wire["entry_lanes"][4:8]]
    session.require(all(0 <= value <= 255 and value == int(value) for value in values),
                    "Packed player command lanes are not exact short-tic bytes")
    return bytes(map(int, values))


def run(legacy, task, data):
    pre_bytes = Path(task["pre"]).read_bytes()
    pre = json.loads(pre_bytes)
    branch = bind_task(task, data, pre_bytes=pre_bytes)
    expected_command = route.command_fields(branch["bytes"].hex())
    pack, decode, operand = legacy.pack, legacy.decode_player, legacy.operand

    def checked_artifact(path, expected, *_args, **_kwargs):
        session.require(expected == branch["artifact_sha256"] == session.digest(path.read_bytes()),
                        "Released command artifact changed before stock ingress")
        return branch

    def checked_operand(wire, raw, tables, plan, frozen):
        session.require(raw == pre and frozen == branch, "Player ingress changed after binding the released command")
        return operand(wire, raw, tables, plan, frozen)

    def checked_pack(wire, entry, tables):
        binary = pack(wire, entry, tables)
        session.require(packed_command(wire, binary) == branch["bytes"],
                        "Packed stock player input differs from the released command")
        return binary

    def checked_decode(prefix, rows, wire):
        report, retained = decode(prefix, rows, wire)
        session.require(report["packets"]["commands"] == expected_command,
                        "Physical command publication differs from the released command")
        return report | {"interactive_ticket_sha256": branch["interactive_ticket_sha256"]}, retained

    with (patch.multiple(legacy, WINDOW=data["frame"] - legacy.CARRIED, bind_artifact=checked_artifact,
                         operand=checked_operand, pack=checked_pack, decode_player=checked_decode),
          patch.object(import_module("command_port"), "WINDOW", data["frame"] - legacy.CARRIED)):
        return legacy.run(task, data)


def hold(legacy, data):
    ready = perf_counter_ns()
    print(json.dumps({"ready": "player", "ready_ns": ready, "model_sha256": data["plan"]["stock_model_sha256"],
                      "stock_plan_sha256": data["stock_sha"], "player_plan_sha256": data["player_sha"]}), flush=True)
    line = sys.stdin.readline()
    if line.strip():
        task = json.loads(line)
        session.require(ready <= task["frame_start_ns"] <= perf_counter_ns(),
                        "Command clock must follow immutable player readiness")
        return run(legacy, task, data)


def language(legacy, path, data):
    _, receipt = legacy.bind_receipt(path)
    session.require(receipt["epoch"] == data["frame"] and receipt["player_plan_sha256"] == data["player_sha"]
                    and all(legacy.stock_models.identity(Path(name)) == pin for name, pin in data["stamps"].items()),
                    "Physical receipt or held player changed before matching the language history")
    return legacy.language(path, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--export", metavar="DIR", type=Path)
    modes.add_argument("--hold", action="store_true")
    modes.add_argument("--language-control", metavar="CAMERA", type=Path)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--live", type=Path, required=True)
    parser.add_argument("--frame", type=int, choices=FRAMES)
    parser.add_argument("--branch", choices=("forward", "backward"), default="forward")
    parser.add_argument("--player-plan", type=Path)
    parser.add_argument("--stock-plan", type=Path)
    args = parser.parse_args()
    if args.export:
        if args.frame is None:
            parser.error("--export requires --frame")
        platform.uname()
        sys.addaudithook(block_external)
        legacy, cpu = load_research(args.study, args.live, compiler=True)
        result = export(legacy, cpu, args.frame, args.export, branch=args.branch)
    else:
        if args.player_plan is None or args.stock_plan is None:
            parser.error("Physical player and language control require --player-plan and --stock-plan")
        legacy = load_research(args.study, args.live)
        data = prepare(legacy, args.player_plan, args.stock_plan)
        result = hold(legacy, data) if args.hold else language(legacy, args.language_control.resolve(strict=True), data)
    if result is not None:
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
