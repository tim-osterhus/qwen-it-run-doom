"""Compile and qualify the shared stock player movement cut through discharge."""

import argparse
from contextlib import contextmanager, nullcontext, redirect_stdout
from importlib import import_module
import json
import os
from pathlib import Path
import platform
import shutil
import sys
from unittest.mock import patch

from runtime import interactive_player, stock_launcher
from runtime.stock_session import digest, encode, require, save_exact
from verify_evidence import pinned


FRAMES = (1021, 1022, 1023, 1024)
MOTION_COMMANDS = {
    1021: (bytes(4), bytes.fromhex("0000ed00")),
    1022: (bytes(4),),
    1023: (bytes(4),),
    1024: (bytes(4),),
}
GRAPH_PINS = {
    1021: "b3ef3c4d701c4bb88f500bd877415e3ad0a14ab21eb93c83c6f9d158d0039e55",
    1022: "88ef957c8aa826cafc2151437167b9aaad614305ca17fc3c9adc048e2bdfe0d2",
    1023: "29f0b63403968a7cbc4d916ef865814aab99118513f8660a4797ed30f538223c",
    1024: "947153c5b5f135057062e9e178a73fed08a2427b9fc4cb99b2a8d9099029c552",
}
PSPRITE_FIELDS = ("attackdown", "weapon_state", "weapon_tics", "weapon_x", "weapon_y",
                  "flash_state", "flash_tics", "flash_x", "flash_y")
MF_NOSECTOR = 8


@contextmanager
def movement_scope(cpu, frame):
    """Keep the shared sector and extend the admitted southwest corridor."""
    require(frame in FRAMES, "Movement frame is outside the first shotgun blast")
    box = cpu.BOX
    if frame == 1023:
        box = (-519 * cpu.UNIT, box[1], -454 * cpu.UNIT, box[3])
    if frame == 1024:
        box = (-522 * cpu.UNIT, box[1], -458 * cpu.UNIT, box[3])
    leaf_selection = cpu.leaf_selection

    def select_leaf(program):
        leaf_selection(program)
        if frame == 1024:
            cpu.port.base.replace_step(program, "mv_clearance", {"unit_trial_y": -1, "fraction_y": -1},
                                       454, 459, "mv_bad")

    with patch.multiple(cpu, BOX=box, leaf_selection=select_leaf):
        yield


@contextmanager
def motion_ingress(cpu):
    """Validate the live leaf before supplying the movement graph's leaf base."""
    base = cpu.port.base
    inherited = base.player_ingress

    def ingress(wire, raw, tables):
        record = raw["thinkers"]["1"]
        actor = record["state"]
        leaf = tables.world.locate(actor["x"], actor["y"])
        require(leaf == actor["subsector"] and tables.world.leaf_sectors[leaf] == actor["sector"] == base.SECTOR,
                "Carried player is outside the shared movement sector")
        normalized = record | {"state": actor | {"subsector": base.LEAF}}
        return inherited(wire, raw | {"thinkers": raw["thinkers"] | {"1": normalized}}, tables)

    with patch.object(base, "player_ingress", ingress):
        yield


def motion_state(phase, plan):
    """Use the existing ready-camera subgraph and preserve the live phase separately."""
    ready = plan["effects"]["weapon_ready"]
    return phase | {"player": phase["player"] | {"weapon_state": ready["state"], "weapon_tics": ready["tics"],
                                                "flash_state": -1, "flash_tics": 0}}


def project_motion(cut, phase, command):
    player = cut["player"] | {key: phase["player"][key] for key in PSPRITE_FIELDS}
    demo = cut["demo"] | {"command": stock_launcher.command_fields(command.hex())}
    source = phase["thinkers"]["1"]["state"]
    thinkers = cut["thinkers"]
    require(thinkers["1"]["state"]["sector"] == source["sector"], "Motion crossed the shared movement sector")
    # P_SetThingPosition reinserts the mover at its sector head. A puff may
    # occupy that head after hitscan even though it never enters the blockmap.
    links = {record["id"]: actor["snext"] for record in phase["thinkers"].values() if record["kind"] == "mobj"
             for actor in (record["state"],) if actor["sector"] == source["sector"] and not actor["flags"] & MF_NOSECTOR}
    previous = [identity for identity, following in links.items() if following == 1]
    if previous:
        predecessor, = previous
        head, = links.keys() - links.values()
        thinkers = thinkers.copy()
        for identity, following in ((1, head), (predecessor, source["snext"])):
            key = str(identity)
            record = thinkers[key]
            thinkers[key] = record | {"state": record["state"] | {"snext": following}}
    return cut | {"player": player, "thinkers": thinkers,
                  "demo": {key: demo[key] for key in ("lump", "offset", "command")}}


def accepted_anchor():
    return json.loads(stock_launcher.read_pinned(stock_launcher.ROOT, stock_launcher.CARRY))


def momentum_profile(frame):
    """Freeze upper-byte bounds using source friction on the accepted zero-thrust anchor."""
    actor = accepted_anchor()["thinkers"]["1"]["state"]
    momentum = [actor[key] for key in ("momx", "momy")]
    for _ in range(frame - FRAMES[0]):
        momentum = [word * actor["friction"] >> 16 for word in momentum]
    return tuple(word & ~255 for word in momentum)


def attack_state(plan, frame):
    source, _, _ = import_module("admit_1003").source_inputs()
    state = source.state_ids["S_PLAY_ATK2" if frame == FRAMES[-1] else "S_PLAY_ATK1"]
    sprite, animation, *_ = source.state(state)
    plan["effects"]["running_states"][str(state)] = {"sprite": sprite, "frame": animation}
    return state


def export(legacy, cpu, frame, directory):
    require(frame in FRAMES, "Movement frame is outside the first shotgun blast")
    directory = directory.resolve()
    shared = cpu.baseline.previous.weapon_origin.STORAGE / "language-shared.gguf"
    require(shared.is_file() and directory.drive.lower() == shared.drive.lower(),
            "Export on the volume of the existing shared stock language shard")
    require(shutil.disk_usage(directory.parent).free >= 2 * 1024**3, "Player split export needs two GiB free")
    port = cpu.port
    with movement_scope(cpu, frame), patch.object(port.stock, "matrix_rows", return_value={}):
        program, wire, _, graph = cpu.compile_player(frame - 1, momentum_profile(frame), coasting=True)
    require(graph["graph_sha256"] == GRAPH_PINS[frame], "Out-of-scope shared player graph")
    frozen = json.loads(pinned(legacy.FROZEN_ABI, interactive_player.ABI_SHA256))
    wire_json = json.loads(json.dumps(wire))
    require(all(wire_json[key] == frozen[key] for key in interactive_player.ABI_FIELDS),
            "Player graph changed the pinned stock input or packet ABI")

    weights = cpu.bind.weights(program)
    projection, norm = weights["attn_v"], weights["nextn.shared_head_norm"]
    cpu.uncapped.bind_projection(program, wire, projection, norm)
    norm[program.raw[cpu.SOUTH_LEAF]] = 2.0**38 * port.stock.GAIN
    directory.mkdir(exist_ok=False)
    with patch.object(port.stock_models, "SHARED", shared):
        split = port.stock_models.build_split(directory / "player.gguf", weights,
                                              original=port.ORIGINAL, draft_count=wire["draft_count"])
    require(split["verified_base_sha256"] == stock_launcher.BASE_CHECKPOINT_SHA256
            and split["shared_sha256"] == interactive_player.SHARED_SHA256
            and os.path.samefile(shared, split["language"]["path"]), "Player split changed the pinned language shard")
    with patch.multiple(port, WINDOW=frame - port.CARRIED, LAST_CLOCK=frame - 1):
        plan = port.component_plan(program, wire, graph["move_limit"], split) | graph
    state = attack_state(plan, frame)
    plan |= {"schema": interactive_player.SCHEMA, "first_tic": frame, "last_tic": frame,
             "bob_clock_range": [frame - 1, frame - 1], "immutable_thing_ids": [port.base.COLLIDER],
             "runtime": stock_launcher.RUNTIME, "runtime_revision": stock_launcher.REVISION,
             "base_checkpoint_sha256": stock_launcher.BASE_CHECKPOINT_SHA256,
             "command_domain": [command.hex() for command in MOTION_COMMANDS[frame]], "attack_state": state,
             "typed_read_decode_sha256": interactive_player.ABI_SHA256}
    path = directory / "player-plan.json"
    raw = port.encode(plan)
    port.write(path, raw)
    return {"frame": frame, "player_plan": str(path), "player_plan_sha256": digest(raw),
            "stock_model_sha256": split["original_monolith_sha256"], "graph_sha256": graph["graph_sha256"],
            "ffn_rows": graph["ffn_rows"], "primary_stored_bytes": split["primary"]["stored_bytes"]}


def prepare(legacy, player_path, frame):
    require(frame in FRAMES, "Movement frame is outside the first shotgun blast")
    data = legacy.prepare(player_path, player_path)
    plan = data["plan"]
    require(plan["schema"] == interactive_player.SCHEMA and plan["first_tic"] == plan["last_tic"] == frame
            and plan["clock"] == frame - 1 and plan["graph_sha256"] == GRAPH_PINS[frame]
            and plan["runtime"] == stock_launcher.RUNTIME and plan["runtime_revision"] == stock_launcher.REVISION
            and plan["base_checkpoint_sha256"] == stock_launcher.BASE_CHECKPOINT_SHA256 == legacy.stock.ORIGINAL_SHA
            and plan["shards_sha256"]["language"] == interactive_player.SHARED_SHA256
            and plan["typed_read_decode_sha256"] == data["pins"][str(legacy.FROZEN_ABI)] == interactive_player.ABI_SHA256
            and plan["command_domain"] == [command.hex() for command in MOTION_COMMANDS[frame]],
            "Player plan does not bind the shared movement cut")
    source = Path(__file__).resolve()
    data["pins"][str(source)] = digest(source.read_bytes())
    data["stamps"][str(source)] = legacy.stock_models.identity(source)
    return data


def motion_replay(cpu, phase, command):
    """Replay both CPU orders and check the movement effect against source geometry."""
    frame = phase["epoch"]
    with movement_scope(cpu, frame):
        model = cpu.Player(frame - 1, momentum_profile(frame), coasting=True)
    attack_state(model.plan, frame)
    require(model.plan["graph_sha256"] == GRAPH_PINS[frame], "CPU motion replay changed the shared graph")
    retained_rows = {}
    run_player = cpu.run_player

    def capture(*args, **kwargs):
        reverse = kwargs.get("reverse", False)
        retained_rows[reverse] = kwargs.setdefault("retained", {})
        return run_player(*args, **kwargs)

    motion = motion_state(phase, model.plan)
    with motion_ingress(cpu), patch.object(cpu, "run_player", capture):
        result = model.evaluate(motion, command)
    require(result["emitted"]["terminal"] == "tic_start", "The carried movement left its certified corridor")
    model.verify(motion, command, result)
    forward, reverse = (cpu.uncapped.numerical_row_sha256(retained_rows[order]["bytes"]) for order in (False, True))
    require(forward == reverse, "CPU move commit differs between accumulation orders")
    return result, forward


def qualify(legacy, cpu, pre_path, phase_path, out, data, *, command, compare_cpu=True):
    """Consume the composed weapon phase and publish an independently checked physical player cut."""
    pre_path, phase_path = (path.resolve(strict=True) for path in (pre_path, phase_path))
    pre_bytes, phase_bytes = pre_path.read_bytes(), phase_path.read_bytes()
    plan, wire, tables = (data[key] for key in ("plan", "wire", "tables"))
    frame = plan["first_tic"]
    pre, phase = legacy.require_ingress(json.loads(pre_bytes), frame), json.loads(phase_bytes)
    phase_actor = phase["thinkers"]["1"]["state"]
    motion = bytes((*command[:3], 0))
    require(len(command) == 4 and motion in MOTION_COMMANDS[frame] and command[3] == int(frame == 1021)
            and all(phase[key] == pre[key] for key in ("epoch", "boundary", "demo", "provenance"))
            and all(phase_actor[key] == pre["thinkers"]["1"]["state"][key] for key in
                    ("x", "y", "z", "momx", "momy", "momz", "angle", "subsector", "sector"))
            and phase_actor["state"] == plan["attack_state"], "Stock motion requires a live admitted psprite phase")
    if frame == FRAMES[0]:
        require(pre == accepted_anchor(), "First shot must start from the pinned 1020 carry")
    pins = data["pins"] | {str(pre_path): digest(pre_bytes), str(phase_path): digest(phase_bytes)}
    require(all(legacy.stock_models.identity(Path(path)) == stamp for path, stamp in data["stamps"].items()),
            "Player input changed after stock preparation")
    normalized = motion_state(phase, plan)
    override = {"tic": frame, "offset": pre["demo"]["offset"], "bytes": motion}
    with motion_ingress(cpu), patch.object(cpu.port, "WINDOW", frame - cpu.port.CARRIED):
        entry = legacy.operand(wire, normalized, tables, plan, override)
    packed = legacy.pack(wire, entry, tables)
    require(interactive_player.packed_command(wire, packed) == motion, "Packed stock motion command changed")
    out = out.resolve()
    out.mkdir(exist_ok=False)
    prefix = out / f"player-{frame}"
    input_path = prefix.with_suffix(".input.bin")
    save_exact(input_path, packed)
    pins[str(input_path)] = digest(packed)
    argv = (legacy.EXE, "--run", legacy.stock.RUNTIME, data["primary"], "cuda-fa", prefix,
            wire["draft_count"], 0, "-", input_path)
    with legacy.hardware_lock():
        legacy.stock.arm(prefix, argv, pins)
    events = legacy.events(prefix)
    report, retained = legacy.decode_player(prefix, events, wire)
    config, parked = (legacy.event(events, key) for key in ("config", "text_after_tic"))
    effects = legacy.read_effects(retained, plan)
    row_pin = cpu.uncapped.numerical_row_sha256(retained)
    require(report["charged_positions"] == parked["charged_positions"] and parked["parked_text"] == config["parked_text"],
            "Physical player charge or parked text differs from its device receipt")
    stock_cut = project_motion(legacy.scatter(normalized, report, effects, plan), phase, command)
    if compare_cpu:
        expected, expected_pin = motion_replay(cpu, phase, motion)
        emitted = expected["emitted"]
        require(report["packets"] == emitted["packets"] and report["thrusts"] == emitted["thrusts"]
                and report["charged_positions"] == emitted["charged_prefix_cold"] and effects == expected["effects"]
                and row_pin == expected_pin and stock_cut == project_motion(expected["post"], phase, command),
                "Physical player movement differs from the CPU replay")
    save_exact(out / report["physical_kv_row"], retained)
    cut = encode(stock_cut)
    save_exact(out / "post-player.json", cut)
    result = report | {"schema": "e1m4-discharge-stock-player-v1", "frame": frame, "effects": effects,
                       "effective_command": command.hex(), "movement_graph_sha256": plan["graph_sha256"],
                       "predecessor_authority": pre["provenance"].get("authority", "verified stock frame"),
                       "predecessor_has_stock_render": "renderer_indexed" in pre["provenance"]["source_sha256"],
                       "prestate_sha256": pins[str(pre_path)], "weapon_phase_sha256": pins[str(phase_path)],
                       "player_plan_sha256": data["player_sha"], "cpu_stock_numeric_row_sha256": row_pin,
                       "post_player_sha256": digest(cut), "cpu_both_orders_match": compare_cpu, "parked_text_unchanged": True}
    save_exact(out / "stock-player.json", encode(result))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--export", action="store_true")
    modes.add_argument("--run", action="store_true")
    for name in ("study", "archive", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--frame", type=int, choices=FRAMES, required=True)
    parser.add_argument("--player-plan", type=Path)
    parser.add_argument("--pre", type=Path)
    parser.add_argument("--phase", type=Path)
    parser.add_argument("--command", type=bytes.fromhex)
    parser.add_argument("--candidate-only", action="store_true", help="Publish physical movement for a later native check")
    parser.add_argument("--hold", action="store_true", help="Prepare the player plan before accepting command bytes on stdin")
    args = parser.parse_args()
    if args.run and (None in (args.player_plan, args.pre, args.phase) or not (args.hold or args.command is not None)):
        parser.error("--run requires --player-plan, --pre, --phase, and either --command or --hold")
    if args.hold and (not args.run or args.command is not None):
        parser.error("--hold accepts the command on stdin")
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    platform.uname()
    if args.export:
        sys.addaudithook(interactive_player.block_external)
    legacy, cpu = interactive_player.load_research(args.study, args.archive, compiler=True)
    if args.export:
        result = export(legacy, cpu, args.frame, args.output)
    else:
        with redirect_stdout(sys.stderr) if args.hold else nullcontext():
            data = prepare(legacy, args.player_plan, args.frame)
        command = args.command
        if args.hold:
            print(json.dumps({"event": "ready"}), flush=True)
            line = sys.stdin.buffer.readline()
            if not line:
                return
            request = json.loads(line)
            require(request.get("event") == "move", "Movement did not receive a released command")
            command = bytes.fromhex(request["command_hex"])
        with redirect_stdout(sys.stderr) if args.hold else nullcontext():
            result = qualify(legacy, cpu, args.pre, args.phase, args.output, data, command=command,
                             compare_cpu=not args.candidate_only)
    if args.hold:
        receipt = args.output / "stock-player.json"
        result = {"event": "moved", "receipt_sha256": digest(receipt.read_bytes())}
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
