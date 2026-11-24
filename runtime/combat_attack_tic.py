"""Compose the retained E1M4 first-trigger tic on CPU stock-layout rows."""

import argparse
from copy import deepcopy
import gzip
from hashlib import sha256
from importlib import import_module
import json
import os
from pathlib import Path
import platform
import sys

from runtime import combat_noise, combat_weapon, interactive_player, interactive_ticker, navigation_native, stock_launcher
from runtime.stock_session import encode, require, save_exact
from stock_draw.qualify import cpu_only, sample, verify_render


INITIAL_WEAPON = {"shells": 10, "extralight": 0}
COMMANDS = {"attack": "00000001", "idle": "00000000", "yaw-attack": "0000ed01"}


def player_cut(pre, command, weapon, movement, source):
    require(command.hex() in COMMANDS.values(), "First-trigger composition requires an admitted zero-thrust command")
    inputs = combat_weapon.carried_operands(pre, command, **INITIAL_WEAPON)
    packet = weapon.packet(inputs)
    require(packet.tobytes() == weapon.packet(inputs, reverse=True).tobytes(), "Weapon terminal is order dependent")
    result = weapon.decode(packet)
    require(not result["discharge"], "This experiment stops before discharge")
    state, visits = combat_noise.apply_noise(pre, movement.tables.world.lines) if result["noise_alert"] else (pre, [])
    player = state["player"]
    actor = state["thinkers"]["1"]["state"]
    effect_state = result["actor_state"]
    sprite, frame, _, _, _ = source.state(effect_state)
    transitioned = {"state": effect_state, "tics": result["actor_tics"], "sprite": sprite, "frame": frame}
    record = state["thinkers"]["1"]
    state = state | {"thinkers": state["thinkers"] | {"1": record | {"state": actor | transitioned}}}
    # Route the attack byte to the weapon graph. The native turn precedes
    # that callback, but its inputs and the noise flood do not read angle.
    # With zero thrust this permits the coasting graph to apply the turn.
    motion = bytes((*command[:3], 0))
    movement_result = movement.evaluate(state, motion)
    require(movement_result["emitted"]["terminal"] == "tic_start", f"Movement handoff fault {movement_result}")
    movement.verify(state, motion, movement_result)
    cut = movement_result["post"]
    cut["demo"] = {"lump": cut["demo"]["lump"], "offset": cut["demo"]["offset"],
                   "command": stock_launcher.command_fields(command.hex())}
    cut["player"].update({key: result[key] for key in ("attackdown", "weapon_state", "weapon_tics", "flash_tics")},
                         flash_state=result["flash_state_plus_1"] - 1)
    if not result["ready_bob"]:
        cut["player"].update({key: player[key] for key in ("weapon_x", "weapon_y", "flash_x", "flash_y")})
    events = weapon.events(result)
    if effect_state != actor["state"]:
        # The ready callback enters the actor attack state before the windup psprite.
        events = [*events[:-1], ["TT_ENTER_STATE", 1, effect_state], events[-1]]
    return cut, {"weapon_terminal": result, "weapon_packet_sha256": sha256(packet.tobytes()).hexdigest(),
                 "weapon_phase_events": events, "sound_visits": visits,
                 "weapon_positions": weapon.abi()["positions"], "movement_graph_sha256": movement.plan["graph_sha256"],
                 "movement_row_sha256": movement_result["physical_row_sha256"],
                 "movement_positions": movement_result["emitted"]["charged_prefix_cold"],
                 "movement_validcount": [state["validcount"], cut["validcount"]]}


def ticker_cut(closure, pre, basis, cut, evidence):
    actor = cut["thinkers"]["1"]["state"]
    complete = closure.CompletedPlayerThinker(pre["epoch"], pre["thinkers"]["1"]["state"]["state"],
                                               actor["state"], actor["tics"], evidence["movement_row_sha256"])
    cell = interactive_ticker.player_cell(cut)
    with interactive_ticker.ticker_scope(closure, pre["epoch"], cell) as base:
        program = interactive_ticker.candidate(closure, basis, pre, cell, pre["epoch"], "forward")

        def evaluate(reverse):
            post, order, positions, journal = program.execute(
                pre, deepcopy(cut), complete, lambda name, batch: [program.cpu(name, row, reverse=reverse) for row in batch],
                source_check=True, effective_command=cut["demo"]["command"],
            )
            callbacks, trace = base.trace_packet(program, pre, post, order, journal)
            return post, {"callbacks": callbacks, "trace": trace, "positions": dict(positions),
                          "total_positions": positions.total(), "ffn_rows": len(program.circuit.rows),
                          "row_sha256": program.wire["row_sha256"]}

        post, report = evaluate(False)
        require((post, report) == evaluate(True), "Ticker differs by CPU accumulation order")
    return post, report


def native_window(directory, frame):
    path = directory / "trace.native.log.gz"
    manifest = json.loads((directory / "native-build.json").read_bytes())
    pin = sha256(path.read_bytes()).hexdigest()
    require(pin == manifest["trace_sha256"]
            and manifest["pinned_sha256"]["prboom-plus-source.tgz"] == combat_weapon.SOURCE_SHA256,
            "Native trace or source pin changed")
    frames = {frame - 1: [], frame: []}
    with gzip.open(path, "rt", encoding="latin1") as stream:
        number = None
        for line in stream:
            row = line.split()
            if not row:
                continue
            if row[0] == "N4_TIC":
                number = int(row[1])
                if number > frame:
                    break
            if number in frames:
                frames[number].append(row)
    require(frames[frame], "Trace is missing tic 1021")
    return frames, pin


def compare_native(check, pre, post, ticker, evidence, directory, anchor_rows):
    frame = pre["epoch"]
    frames, pin = native_window(directory, frame)
    rows = frames[frame]
    native, window = check.native, check.window
    tables = native.oracle.TIC["parse_tables"](rows, window.load_rom())
    typed = ("tick-before", "tick-after")
    for state, point in zip((pre, post), typed, strict=True):
        check.validate_links(state)
        native.compare_snapshot(state, rows, point, tables)
    _, _, _, effective = window.one(rows, "FS_DEMO")
    command = post["demo"]["command"]
    native.compare_demo(pre | {"demo": pre["demo"] | {"bytes": effective, "command": command}}, rows, "tick-before", frame)
    native.compare_demo(post, rows, "tick-after", frame)
    native.compare_view(pre, anchor_rows)
    native.compare_view(post, rows)
    check.compare_tail(pre, post, rows, historical=False)
    require(post["scratch"]["line_stamps_sha256_i32le"] == check.stamps_hash(post["line_stamps"]), "Bad line stamp hash")
    display = post["boundary"] | {key: post["publication"][f"{key}_next"] for key in ("gametic", "maketic")}
    require(display == native.oracle.numeric("BOUNDARY", window.one(rows, "FS_BOUNDARY", "display-after")),
            "Display clocks differ")
    native.compare_scratch_and_tail(post | {"validcount": post["validcount"] + 1}, rows, "display-after")
    stop = next(i for i, row in enumerate(rows) if row[:2] == ["FS_RNG", "tick-after"])
    rng = native.compare_rng(pre, post, rows[:stop], tables)
    require(ticker["trace"]["rng_events"] == [list(map(int, (*row[1:4], row[-1]))) for row in rows[:stop]
                                               if row[0] == "FS_RAND"], "Ordered RNG events differ")
    published_ticker = json.loads(encode(ticker))
    order = check.compare_order(published_ticker, [row for row in rows if not row[0].startswith("B4_PSPRITE_")],
                                check.source_action_names(), frame, [])
    first_thinker = next(i for i, row in enumerate(rows) if row[:3] == ["FS_CALL", "before", "1"])
    require(all(i < first_thinker for i, row in enumerate(rows) if row[0].startswith("B4_PSPRITE_")),
            "Psprite events did not precede the player thinker")
    events = [[row[0], *map(int, row[1:])] for row in rows[:first_thinker]
              if row[0].startswith("B4_PSPRITE_") or row[:2] == ["TT_ENTER_STATE", "1"]]
    require(evidence["weapon_phase_events"] == events, "Ordered psprite and actor events differ")
    psprites = dict(zip(combat_weapon.PS_FIELDS, native.integers(rows, "N4_TAIL_PSPRITES", "after"), strict=True))
    expected = {key: psprites[key] for key in combat_weapon.PS_FIELDS if key != "buttons"}
    require(expected == {key: post["player"][key] for key in expected} and psprites["buttons"] == command["buttons"],
            "Psprite terminal differs")
    if command["buttons"]:
        actor = pre["thinkers"]["1"]["state"]
        angle = (actor["angle"] + (command["angleturn"] << 16)) & 0xffffffff
        before = actor | pre["rng"] | {"validcount": pre["validcount"], "angle": angle} | INITIAL_WEAPON
        after = before | {key: evidence["weapon_terminal"][key] for key in ("shells", "extralight")}
        after |= {"validcount": evidence["movement_validcount"][0], "state": evidence["weapon_terminal"]["actor_state"],
                  "tics": evidence["weapon_terminal"]["actor_tics"]}
        for point, predicted in (("before", before), ("after", after)):
            words = native.integers(rows, "FP_PLAYER", point)
            require(words == [predicted[key] for key in combat_weapon.PLAYER_FIELDS], f"{point} psprite phase differs")
    return {"trace_sha256": pin, "command_hex": effective, "typed_world_exact": True, "rng_draws": rng,
            "weapon_phase_events": events,
            "validcount": [pre["validcount"], *evidence["movement_validcount"], post["validcount"]],
            "changed_line_stamps": sum(before != after for before, after in zip(pre["line_stamps"], post["line_stamps"], strict=True)),
            **order, "psprite_entries": sum(row[0] == "B4_PSPRITE_ENTRY" for row in events),
            "psprite_callbacks": sum(row[0] == "B4_PSPRITE_ACTION" for row in events)}


def render_candidate(study, post, widget_path, output):
    path = (study / "freeplay-cpu/renderer/draw_cpu.py").resolve(strict=True)
    if "draw_cpu" not in sys.modules:
        sys.path.insert(0, str(path.parent))
        # The older source trees reuse these names for unrelated modules.
        for name in ("probe", "qualify", "verify"):
            sys.modules.pop(name, None)
    draw = import_module("draw_cpu")
    require(Path(draw.__file__).resolve() == path, "Wrong CPU draw producer")
    sampler = import_module("qualify_overlay_lazy")
    adapter = draw.adapter
    tail = post["tail_entry"]
    widget = adapter.read_json(widget_path) | {"visible": bool(tail["hud"][1])}
    state = post | {"tail": {"status": tail["status"], "hud_counter": tail["hud"][0],
                            "animations": [(kind, index, value) for kind, _, _, _, index, value in tail["animations"]]}}
    render = draw.generate(adapter.SOURCE, adapter.WAD, adapter.SUPPORT, state, widget)
    opaque = [row for row in render.runs if row["path"] not in adapter.PHASES]
    overlays = [row for row in render.runs if row["path"] in adapter.PHASES]
    require(render.runs == opaque + overlays, "CPU draw stream crosses the opaque/overlay boundary")
    catalog, atlas = adapter.bind_ingress()
    output.mkdir()
    report = sample(adapter, sampler, draw, catalog, atlas, opaque, overlays, state, output)
    return render.runs, report


def compare_render(check, output, draws, rows, frame):
    indexed = (output / "full.indexed").read_bytes()
    require(len(indexed) == 4000 and indexed == check.window.frame_bytes(rows, "RF_END", frame),
            "CPU frame differs from native indexed pixels")
    if any(row[0] == "RF_D" for row in rows):
        return verify_render(output, draws, rows, frame) | {"native_scope": "draws, stores, and indexed pixels"}
    return {"indexed_bytes": len(indexed), "indexed_sha256": sha256(indexed).hexdigest(),
            "native_scope": "indexed pixels"}


def run(study, archive, native, output, *, native_yaw=None, render=False):
    interactive_player.load_research(study, archive, compiler=True)
    closure = interactive_ticker.research(study, archive)
    pre_bytes = stock_launcher.read_pinned(stock_launcher.ROOT, stock_launcher.CARRY)
    pre = json.loads(pre_bytes)
    basis, _, _ = interactive_ticker.physical_parent(
        pre, pre_bytes, archive / "frame-1020-integrated-reciprocal", closure)
    graph = combat_weapon.WeaponGraph(study)
    source, _, _ = import_module("admit_1003").source_inputs()
    momentum = tuple(pre["player"][key] & ~255 for key in ("momx", "momy"))
    movement = closure.player.Player(pre["boundary"]["leveltime"], momentum, coasting=True)
    attack_state = graph.states["S_PLAY_ATK1"]["id"]
    sprite, frame, *_ = source.state(attack_state)
    movement.plan["effects"]["running_states"][str(attack_state)] = {"sprite": sprite, "frame": frame}
    controls = {"attack": native, "idle": archive / "oracle-1015-1026"}
    if native_yaw is not None:
        controls["yaw-attack"] = native_yaw
    candidates = {}
    for label in controls:
        command = bytes.fromhex(COMMANDS[label])
        cut, evidence = player_cut(pre, command, graph, movement, source)
        save_exact(output / f"{label}-player.json", encode(cut))
        save_exact(output / f"{label}-player-evidence.json", encode(evidence))
        print(label, cut["thinkers"]["1"]["state"]["state"], cut["thinkers"]["1"]["state"]["tics"],
              evidence["movement_validcount"], flush=True)
        post, ticker = ticker_cut(closure, pre, basis, cut, evidence)
        save_exact(output / f"{label}-post.json", encode(post))
        save_exact(output / f"{label}-ticker.json", encode(ticker))
        print(label, "ticker", ticker["total_positions"], "positions", post["validcount"], flush=True)
        candidates[label] = (post, ticker, evidence)

    check = navigation_native._oracle(study)
    renders = {label: render_candidate(study, candidate[0], archive / "hud.widget.json", output / f"{label}-render")
               for label, candidate in candidates.items()} if render else {}
    anchor_rows = native_window(controls["idle"], pre["epoch"])[0][pre["epoch"] - 1]
    comparisons = {label: compare_native(check, pre, *candidate, controls[label], anchor_rows)
                   for label, candidate in candidates.items()}
    for label, (draws, report) in renders.items():
        rows = native_window(controls[label], pre["epoch"])[0][pre["epoch"]]
        comparisons[label]["render"] = report | compare_render(check, output / f"{label}-render", draws, rows, pre["epoch"])
    for label, (post, ticker, evidence) in candidates.items():
        comparisons[label] |= {"poststate_sha256": sha256(encode(post)).hexdigest(),
                               "ticker_sha256": sha256(encode(ticker)).hexdigest(),
                               "player_effects_sha256": sha256(encode(evidence)).hexdigest(),
                               "stock_layout_positions": {"player": evidence["movement_positions"],
                                                          "weapon": evidence["weapon_positions"],
                                                          "ticker": ticker["total_positions"]}}
    receipt = {"schema": "e1m4-attack-tic-cpu-v1", "frame": pre["epoch"],
               "carry_sha256": sha256(pre_bytes).hexdigest(), "initial_weapon_operands": INITIAL_WEAPON,
               "initial_weapon_provenance": "Pinned PrBoom+ pre-psprite observation, fields absent from accepted carry",
               "stock_execution_verified": False,
               "host_composition": ["button byte routed to weapon graph", "sound portal traversal and reference writeback",
                                    "sprite/frame source ROM binding and terminal scatter", "ordered ticker orchestration"],
               "cases": comparisons}
    save_exact(output / "comparison.json", encode(receipt))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("study", "archive", "native", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--native-yaw", type=Path, help="Optional retained zero-thrust, -19 yaw attack fixture")
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    import_module("numpy")
    platform.uname()
    sys.addaudithook(cpu_only)
    args.output.mkdir(parents=True, exist_ok=False)
    run(args.study, args.archive, args.native, args.output, native_yaw=args.native_yaw, render=args.render)


if __name__ == "__main__":
    main()
