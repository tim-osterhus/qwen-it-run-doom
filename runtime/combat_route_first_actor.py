"""Qualify the 1021 E1M4 route player, ticker, and first imp chase."""

import argparse
from contextlib import ExitStack, contextmanager, nullcontext
from copy import deepcopy
from functools import partial
from importlib import import_module
from itertools import product
from pathlib import Path
import platform
import sys
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

from runtime import combat_discharge_player_stock, combat_discharge_ticker_stock, combat_discharge_world
from runtime import combat_route_ancestry, combat_route_carry, combat_route_projectile, combat_sight_stock
from runtime import combat_route_door_live, combat_route_door_transport, combat_route_east_player, combat_route_wall_slide
from runtime import combat_route_hud, combat_route_lift_live, combat_route_puffs, combat_route_spos_transport
from runtime import combat_route_landing_player, combat_route_late_slide, combat_route_lift_departure, combat_route_lift_player
from runtime import combat_route_late_effects, combat_route_late_shot, combat_route_late_shot_transport, combat_weapon
from runtime import combat_route_projectile_live
from runtime import interactive_player, interactive_ticker, navigation_native, stock_launcher
from runtime.stock_session import digest, encode, feedback_complete, read, require, save_exact
from stock_draw.qualify import cpu_only


DISPLAY = 1021
IMP = 29
COMMAND = bytes.fromhex("00001900")
FOLLOWUP = 1022
FOLLOWUP_COMMAND = bytes.fromhex("32000000")
CAPPED = 1023
CLOCK_WRAP_DISPLAY = 1025
SOUTH_DISPLAY = 1027
SOUTH_CLOCKS = range(1024, 1027)
LOWER_SOUTH_DISPLAY = 1028
LOWER_SOUTH_CLOCKS = range(1027, 1029)
SOUTH_RELINK_DISPLAY = 1030
SOUTH_RELINK_CLOCKS = range(1029, 1032)
SOUTH_RELINK_CELLS = ((14, 12), (14, 13))
AFTER_RELINK_DISPLAY = 1033
AFTER_RELINK_CLOCKS = range(1032, 1034)
EAST_CLOCK_DISPLAY = 1057
EAST_CLOCKS = range(EAST_CLOCK_DISPLAY - 1, 1071)
DOOR_DISPLAY = combat_route_east_player.USE_DISPLAY
WEST_CLOCK_DISPLAY = 1081
WEST_CLOCKS = range(WEST_CLOCK_DISPLAY - 1, 1104)
LIFT_DISPLAY = combat_route_carry.FIRST
LIFT_CLOCKS = range(1096, 1120)
LIFT_NEXT_CLOCKS = range(1120, 1136)
LIFT_NEXT_CLOCK_DISPLAY = LIFT_NEXT_CLOCKS.start + 1
RESPAWN_PREFIX = stock_launcher.ROOT / "evidence/stock-cpu/e1m4-respawn-prefix.json"
RESPAWN_PREFIX_SHA = "94ee28b7e6e5c091c57367b7ab308f3e64e80d3db45d6688b870fe989b83135c"
DEEPER_SOUTH_DISPLAY = 1035
DEEPER_SOUTH_CLOCKS = range(1034, 1037)
ITEM_SCAN_DISPLAY = 1038
ITEM_SCAN_CLOCKS = range(1037, 1039)
ITEM_RELINK_DISPLAY = 1040
ITEM_RELINK_CLOCKS = range(1039, 1044)
ITEM_RELINK_CELLS = ((14, 11), (14, 12))
FAR_ITEM_RELINK_DISPLAY = 1045
FAR_ITEM_RELINK_CLOCKS = range(1044, 1049)
FAR_ITEM_RELINK_CELLS = ((14, 10), (14, 11))
SOUTH_ITEM = 56
ITEM_OVERLAP = "Live item overlaps the certified player movement box"
SOUTH_MOMENTUM_FLOORS = ((-4, -2), (-12, -9))
NORTH_ROUTE = range(combat_route_east_player.NORTH_APPROACH.start, combat_route_lift_departure.FLIGHT_DISPLAYS.stop)
EAST_ROUTE = range(combat_route_east_player.TURN, NORTH_ROUTE.stop)
CAPPED_ROUTE = range(CAPPED, combat_route_landing_player.DISPLAYS.stop)
SLIDE_DISPLAYS = (*combat_route_wall_slide.DISPLAYS, *combat_route_late_slide.DISPLAYS)
SOURCE_TAIL_FIRST = 1149
SOURCE_TAIL_TRACE_SHA = "e5e34af64dd70647f8583fb455a5dfdea1ef7e25540c4582c8c6ec99c0915044"


def flight_display(display):
    return display in combat_route_lift_departure.FLIGHT_DISPLAYS or display == combat_route_late_slide.DISPLAY


def slide_evaluator(display):
    return combat_route_late_slide.evaluate if display in combat_route_late_slide.DISPLAYS else combat_route_wall_slide.evaluate


def lift_player_profile(display):
    if display in combat_route_lift_player.DISPLAYS:
        return combat_route_lift_player
    if display in combat_route_lift_departure.DISPLAYS:
        return combat_route_lift_departure
    return None


def capped_command(display):
    if display in combat_route_landing_player.DISPLAYS:
        return combat_route_landing_player.command_for(display)
    if display == combat_route_late_slide.DISPLAY:
        return combat_route_late_slide.COMMAND
    if flight_display(display):
        return combat_route_lift_departure.flight_command(display)
    if lift_player_profile(display) is not None:
        return combat_route_east_player.FORWARD_COMMAND
    if display in EAST_ROUTE:
        return combat_route_east_player.command_for(display)
    return FOLLOWUP_COMMAND


def south_model_display(display):
    if display >= combat_route_projectile_live.FIRST:
        return max(combat_route_projectile_live.FIRST, ((display - 1) // 16) * 16 + 1)
    if display >= LIFT_NEXT_CLOCK_DISPLAY:
        return LIFT_NEXT_CLOCK_DISPLAY
    if display >= LIFT_DISPLAY:
        return LIFT_DISPLAY
    if display >= WEST_CLOCK_DISPLAY:
        return WEST_CLOCK_DISPLAY
    if display >= DOOR_DISPLAY:
        return DOOR_DISPLAY
    if display in EAST_ROUTE:
        return EAST_CLOCK_DISPLAY if display >= EAST_CLOCK_DISPLAY else combat_route_east_player.TURN
    if display >= FAR_ITEM_RELINK_DISPLAY:
        return FAR_ITEM_RELINK_DISPLAY
    if display >= ITEM_RELINK_DISPLAY:
        return ITEM_RELINK_DISPLAY
    if display >= ITEM_SCAN_DISPLAY:
        return ITEM_SCAN_DISPLAY
    if display >= DEEPER_SOUTH_DISPLAY:
        return DEEPER_SOUTH_DISPLAY
    if display >= AFTER_RELINK_DISPLAY:
        return AFTER_RELINK_DISPLAY
    if display >= SOUTH_RELINK_DISPLAY:
        return SOUTH_RELINK_DISPLAY
    if display >= LOWER_SOUTH_DISPLAY:
        return LOWER_SOUTH_DISPLAY
    return display


def south_relink_cells(display):
    if display >= FAR_ITEM_RELINK_DISPLAY:
        return FAR_ITEM_RELINK_CELLS
    if display >= ITEM_RELINK_DISPLAY:
        return ITEM_RELINK_CELLS
    return SOUTH_RELINK_CELLS


@contextmanager
def route_ticker(closure, basis, cut):
    class Capture(closure.Candidate):
        def chase(self, request, world, invoke):
            if request.actor != IMP:
                return super().chase(request, world, invoke)
            before = deepcopy(world)
            requests = []

            def keep_packet(name, operands):
                terminal = invoke(name, operands)
                requests.append({"port": name, "operands": operands, "terminal": terminal})
                return terminal

            result = super().chase(request, world, keep_packet)
            source_move = self.reference(deepcopy(before), IMP, self.source, self.lumps, entered=True)
            self.first = {"before": before["thinkers"][str(IMP)]["state"], "target": before["thinkers"]["1"]["state"],
                          "after": world["thinkers"][str(IMP)]["state"].copy(), "requests": requests,
                          "rng_before": before["rng"], "rng_after": deepcopy(world["rng"]), "draws": source_move["rng"],
                          "moves": source_move["attempts"], "validcount": [before["validcount"], world["validcount"]],
                          "line_stamps_before": digest(encode(before["line_stamps"])),
                          "block_heads_before": digest(encode(before["block_heads"]))}
            return result

    with interactive_ticker.ticker_scope(closure, DISPLAY, interactive_ticker.player_cell(cut)) as base:
        yield base, Capture(basis, cut, DISPLAY)


def ticker_candidate(closure, ingress, player, basis):
    cut = player["post"] | {"demo": {k: player["post"]["demo"][k] for k in ("lump", "offset", "command")}}
    actor = cut["thinkers"]["1"]["state"]
    completed = closure.CompletedPlayerThinker(DISPLAY, ingress["thinkers"]["1"]["state"]["state"],
                                               actor["state"], actor["tics"], player["physical_row_sha256"])
    with route_ticker(closure, basis, cut) as (base, program):

        def evaluate(reverse):
            program.first = None
            post, trace, charged, effects = program.execute(
                ingress, deepcopy(cut), completed, lambda name, batch: [program.cpu(name, row, reverse=reverse) for row in batch],
                source_check=True, effective_command=cut["demo"]["command"],
            )
            callbacks, journal = base.trace_packet(program, ingress, post, trace, effects)
            camera = player["emitted"]["packets"]["camera"]
            journal["psprite_entries"] = [[1, 0, camera["weapon_state"]]] if player["effects"]["clear_attackdown"] else []
            report = {"callbacks": callbacks, "trace": journal, "positions": dict(charged), "total_positions": charged.total(),
                      "ffn_rows": len(program.circuit.rows)}
            require(program.first is not None, "Ticker did not reach the imp's chase callback")
            return post, report, program.first

        result = evaluate(False)
        require(result == evaluate(True), "Stock CPU ticker or first chase differs by accumulation order")
        return cut, *result


def compare(study, reference, output, ingress, player_cut, first, ticker):
    pin = read(combat_route_carry.FIXTURE)["continuous_capture"]["logs"]["trace"]["sha256"]
    require(digest(reference.read_bytes()) == pin, "Native route trace differs from its pin")
    frames = {display: rows for display, rows in combat_route_ancestry.trace_blocks(reference, DISPLAY) if display is not None}
    native_route = navigation_native.NativeRoute(reference, pin, frames, {})
    rows = frames[DISPLAY]
    check = navigation_native._oracle(study)
    compare_frame = navigation_native.compare_cpu_tic(study, native_route, output, DISPLAY)
    native = check.native
    table = native.oracle.TIC["parse_tables"](rows, check.window.load_rom())
    before, after = (native.oracle.TIC["actor"](rows, f"callback-{point}", table["mobj_info"]) for point in ("before", "after"))
    native.exact_dict(after[1], player_cut["thinkers"]["1"]["state"], "Carried player callback")
    native.exact_dict(after[IMP], first["after"], "First imp chase callback")
    start = ingress["thinkers"][str(IMP)]["state"]
    prior = first["before"] | {key: start[key] for key in ("state", "sprite", "frame", "tics")}
    native.exact_dict(before[IMP], prior, "Actor at its first thinker boundary")
    require(first["target"] == after[1] and first["rng_before"] == ingress["rng"], "The prior dispatches did not deliver the live chase cut")
    validcount, *stamps = combat_route_carry.one(rows, "LF_STAMPS", "actor29-before")
    require(first["validcount"][0] == validcount and first["line_stamps_before"] == digest(encode(stamps)),
            "The prior dispatches did not deliver the native line stamps")
    calls = [(record["actor"], record["action"]) for record in ticker["callbacks"]]
    require(calls[:2] == [(1, "P_XYMovement"), (IMP, "A_Chase")], "Earlier thinker callback changed the causal cut")
    require([call[0] for call in ticker["trace"]["dispatch_order"][:IMP]] == list(range(1, IMP + 1)),
            "Thinker dispatches preceding the first chase differ")
    journal = combat_route_projectile.callback(rows, IMP)
    entry = [str(IMP), str(first["before"]["state"])]
    require(["TT_ENTER_STATE", *entry] in journal and ["B4_STATE_ACTION", *entry] in journal, "First chase state entry differs")
    move, = first["moves"]
    combat_route_projectile.check_move(journal, {"before": (IMP, move["movedir"], move["x"], move["y"], 0),
        "accepted": int(move["reason"] == "accepted"), "heights": tuple(move[k] for k in combat_route_carry.HEIGHTS),
        "things": move["things"], "lines": move["lines"], "floatok": int(move["floatok"])})
    draws = [list(map(int, row[1:4] + row[-1:])) for row in journal if row[0] == "FS_RAND"]
    require(draws == [[*draw[:3], draw[-1]] for draw in first["draws"]] == ticker["trace"]["rng_events"][:len(draws)],
            "First actor stock RNG requests differ")
    return compare_frame


def pinned(path, expected):
    raw = path.read_bytes()
    require(digest(raw) == expected, f"Bound route artifact changed at {path.name}")
    return raw


def cpu_evidence(directory, expected=None):
    receipt_path = directory / "verified.json"
    receipt_sha = digest(receipt_path.read_bytes())
    require(expected is None or receipt_sha == expected, "CPU route verification changed")
    receipt = read(receipt_path)
    require(receipt["schema"] == "e1m4-route-first-actor-cpu-v1" and receipt["command"] == COMMAND.hex()
            and receipt["cpu_both_accumulation_orders_exact"] and receipt["native_comparison"]["command_hex"] == COMMAND.hex()
            and receipt["candidate_sha256"]["pre"] == stock_launcher.ANCHOR_PINS[stock_launcher.CARRY],
            "CPU evidence does not bind the accepted route command")
    for name, sha in receipt["candidate_sha256"].items():
        pinned(directory / f"{DISPLAY}-{name}.cpu.json", sha)
    return receipt, receipt_sha


def south_item_clearance(cpu, raw, plan):
    item = raw["thinkers"][str(SOUTH_ITEM)]
    actor = item["state"]
    radius = raw["thinkers"]["1"]["state"]["radius"]
    require(item["kind"] == "mobj" and actor["type"] == 45 and actor["flags"] & cpu.port.base.probe.MF_SPECIAL
            and (radius, actor["radius"]) == (16 * cpu.UNIT, 20 * cpu.UNIT), "South item scan needs the live pickup and radii")
    x0, x1, y0, y1 = plan["corridor_fx16"]
    separation = max(x0 - actor["x"], actor["x"] - x1, y0 - actor["y"], actor["y"] - y1)
    reach = radius + actor["radius"]
    require(separation >= reach, ITEM_OVERLAP)
    return {"actor": SOUTH_ITEM, "separation": separation, "combined_radius": reach, "live_flags": actor["flags"]}


def south_item_operand(cpu, inherited, wire, raw, tables, plan, frozen=None):
    proof = south_item_clearance(cpu, raw, plan)
    # The inherited packer rejects all special actors before checking their
    # positions. The extent proof admits this item, and its flags stay live
    # in the entry packet. The other inherited flag and link guards still run.
    with patch.object(cpu.port.base.probe, "MF_SPECIAL", 0):
        entry = inherited(wire, raw, tables, plan, frozen)
    offset = 4 * wire["movement_entry_word_order"].index("thing_flags")
    lanes = wire["movement_entry_lanes"][offset:offset + 4]
    require([entry[lane] for lane in lanes] == cpu.port.thrust.word_limbs(proof["live_flags"]), "Live item flags changed when packed")
    return entry


@contextmanager
def route_motion_ingress(cpu, display, legacy=None):
    if display in combat_route_landing_player.DISPLAYS:
        with combat_route_landing_player.ingress_scope(cpu, legacy):
            yield
        return
    if flight_display(display):
        with combat_route_lift_departure.flight_ingress_scope(cpu, legacy):
            yield
        return
    if profile := lift_player_profile(display):
        with profile.ingress_scope(cpu, legacy):
            yield
        return
    base = cpu.port.base
    collider = 21 if display >= LOWER_SOUTH_DISPLAY else base.COLLIDER
    if display >= ITEM_SCAN_DISPLAY:
        collider = SOUTH_ITEM
    with ExitStack() as scope:
        scope.enter_context(patch.object(base, "COLLIDER", collider))
        scope.enter_context(combat_discharge_player_stock.motion_ingress(cpu))
        if display >= ITEM_SCAN_DISPLAY:
            pack = partial(south_item_operand, cpu, cpu.relink.operand)
            scope.enter_context(patch.object(cpu.relink, "operand", pack))
            if legacy is not None:
                scope.enter_context(patch.object(legacy, "operand", pack))
        if display in EAST_ROUTE:
            scope.enter_context(combat_route_east_player.extra_thing_ingress(cpu, display, legacy))
        if display in NORTH_ROUTE:
            scope.enter_context(combat_route_east_player.north_thing_ingress(cpu, legacy))
        if display == DOOR_DISPLAY:
            scope.enter_context(combat_route_east_player.usedown_ingress(cpu, legacy))
        yield


@contextmanager
def player_scope(legacy, cpu, display=DISPLAY):
    width = display - legacy.CARRIED
    with (patch.object(legacy, "WINDOW", width), patch.object(cpu.port, "WINDOW", width),
          route_motion_ingress(cpu, display, legacy)):
        yield


def command_document(legacy, ingress, plan_path, command):
    return encode({"schema": import_module("command_port").COMMAND_SCHEMA,
                   "stock_plan_sha256": digest(plan_path.read_bytes()), "carried_frame": legacy.CARRIED,
                   "tic": ingress["epoch"], "original_hex": ingress["demo"]["bytes"],
                   "replacement_hex": command.hex()})


def player_inputs(legacy, cpu, ingress, plan_path, artifact_path, artifact_sha, *, command=COMMAND, graph=None):
    display = ingress["epoch"]
    graph = graph or combat_discharge_player_stock.GRAPH_PINS[display]
    frames = tuple(combat_discharge_player_stock.FRAMES)
    if display in CAPPED_ROUTE and display not in frames:
        frames = (*frames, display)
    with (patch.object(combat_discharge_player_stock, "FRAMES", frames),
          patch.dict(combat_discharge_player_stock.MOTION_COMMANDS, {display: (command,)}),
          patch.dict(combat_discharge_player_stock.GRAPH_PINS, {display: graph})):
        data = combat_discharge_player_stock.prepare(legacy, plan_path, display)
    wire, tables, plan = (data[k] for k in ("wire", "tables", "plan"))
    if display >= combat_route_east_player.NORTH_FALL.start:
        tables.states.update(cpu.port.source_program()[1])
    require(display in combat_route_landing_player.WEAPON_DISPLAYS
            or combat_discharge_player_stock.motion_state(ingress, plan) == ingress,
            "Route player no longer starts in the ready weapon state")
    with player_scope(legacy, cpu, display):
        if command.hex() == ingress["demo"]["bytes"]:
            require(pinned(artifact_path, artifact_sha) == command_document(legacy, ingress, plan_path, command),
                    "Unmodified route command differs from its pinned plan or DEMO1 ingress")
            binding = None
        else:
            binding = legacy.bind_artifact(artifact_path, artifact_sha, plan_path, plan_path, tables,
                                           component_schema=plan["schema"])
        image = legacy.pack(wire, legacy.operand(wire, ingress, tables, plan, binding), tables)
    require(interactive_player.packed_command(wire, image) == command, "Stock player packed a different command")
    return data, image


def load_ticker(base, program, manifest, pin, basis_files, cpu, *, display=DISPLAY):
    spec = read(manifest)
    model_display = spec.get("shared_model_display", display)
    donor_path = manifest
    donors = ()
    if shared := spec.get("shared_model_manifest"):
        donor_path = Path(shared)
        pinned(donor_path, spec["shared_model_manifest_sha256"])
        donor = read(donor_path)
        require(display >= FAR_ITEM_RELINK_DISPLAY and donor["frame"] == model_display == ITEM_RELINK_DISPLAY
                and donor["model"] == spec["model"] and donor["shards_sha256"] == spec["shards_sha256"],
                "Shared ticker model differs from its source manifest")
        donors = (donor_path,)
    if model_display != display:
        require((donors or model_display == south_model_display(display))
                and spec["circuit_sha256"] == ticker_circuit_sha256(program), "Ticker reuse left the certified circuit")
    logical = donor_path.with_name(f"ticker-{model_display}.gguf")
    shard_path = logical.with_suffix(".shards.json")
    shard = read(shard_path)
    model = spec["model"]
    require(spec["schema"] == interactive_ticker.SCHEMA and spec["frame"] == display
            and spec["runtime"] == stock_launcher.RUNTIME and spec["runtime_revision"] == stock_launcher.REVISION
            and spec["base_checkpoint_sha256"] == stock_launcher.BASE_CHECKPOINT_SHA256
            and spec["cpu_ticker_sha256"] == cpu["candidate_sha256"]["ticker"]
            and spec["cpu_positions"] == cpu["native_comparison"]["ticker_positions"]
            and spec["shards_sha256"] == digest(shard_path.read_bytes())
            and Path(model["logical_checkpoint"]).resolve() == logical.resolve()
            and interactive_ticker.same_wire(program, model)
            and all(spec[key] == value for key, value in base.scope(program, pin).items()),
            "Ticker graph differs from its stock assets or its CPU qualification")
    models = base.STOCK.stock_models
    physical = models.resolve(logical, model["virtual_sha256"])
    assets = (manifest, shard_path, *donors, *basis_files, *(Path(shard[k]["path"]) for k in ("primary", "language")))
    return program, pin, physical, {path: models.identity(path) for path in assets}, model


def prepare_stock(legacy, closure, ingress, basis, pin, basis_files, cpu_dir, assets, output):
    cpu, cpu_sha = cpu_evidence(cpu_dir)
    require(cpu["checkpoint_basis_sha256"] == pin, "CPU evidence belongs to a different ticker predecessor")
    assets.mkdir(parents=True, exist_ok=True)
    player_plan = assets / "player/player-plan.json"
    if not player_plan.exists():
        with patch.dict(combat_discharge_player_stock.MOTION_COMMANDS, {DISPLAY: (COMMAND,)}):
            combat_discharge_player_stock.export(legacy, closure.player, DISPLAY, player_plan.parent)
    output.mkdir(parents=True, exist_ok=False)
    raw = encode({"schema": import_module("command_port").COMMAND_SCHEMA, "stock_plan_sha256": digest(player_plan.read_bytes()),
                  "carried_frame": legacy.CARRIED, "tic": DISPLAY, "original_hex": ingress["demo"]["bytes"],
                  "replacement_hex": COMMAND.hex()})
    artifact = output / "command.json"
    save_exact(artifact, raw)
    _, image = player_inputs(legacy, closure.player, ingress, player_plan, artifact, digest(raw))
    save_exact(output / "player.input.bin", image)
    cut = read(cpu_dir / f"{DISPLAY}-player.cpu.json")
    cell = interactive_ticker.player_cell(cut)
    ticker_manifest = assets / f"ticker/ticker-{DISPLAY}.manifest.json"
    with route_ticker(closure, basis, cut) as (base, program):
        if not ticker_manifest.exists():
            qualified = (program, cell, pin, cpu["candidate_sha256"]["ticker"], cpu["native_comparison"]["ticker_positions"])
            interactive_ticker.export_qualified(closure, DISPLAY, ticker_manifest.parent, qualified)
        load_ticker(base, program, ticker_manifest, pin, basis_files, cpu)
    _, transport_sha, _ = interactive_ticker.compact_transport(closure, cpu["native_comparison"]["ticker_positions"])
    report = {"schema": "e1m4-route-1021-stock-prepared-v1", "command": COMMAND.hex(), "cpu": str(cpu_dir),
              "cpu_receipt_sha256": cpu_sha, "player": str(player_plan), "player_sha256": digest(player_plan.read_bytes()),
              "ticker": str(ticker_manifest), "ticker_sha256": digest(ticker_manifest.read_bytes()),
              "command_sha256": digest(raw), "packed_input_sha256": digest(image), "ticker_transport_sha256": transport_sha,
              "stock_execution_verified": False}
    save_exact(output / "prepared.json", encode(report))


def run_stock(legacy, closure, ingress, basis, pin, basis_files, manifest_path, reference, study, output):
    manifest = read(manifest_path)
    require(manifest["schema"] == "e1m4-route-1021-stock-prepared-v1" and manifest["command"] == COMMAND.hex(),
            "Expected the route 1021 stock preparation")
    cpu_dir = Path(manifest["cpu"])
    cpu, _ = cpu_evidence(cpu_dir, manifest["cpu_receipt_sha256"])
    require(cpu["checkpoint_basis_sha256"] == pin, "CPU evidence belongs to a different ticker predecessor")
    player_plan, ticker_manifest = (Path(manifest[k]) for k in ("player", "ticker"))
    for name, path in (("player", player_plan), ("ticker", ticker_manifest)):
        pinned(path, manifest[f"{name}_sha256"])
    artifact = manifest_path.parent / "command.json"
    data, predicted = player_inputs(legacy, closure.player, ingress, player_plan, artifact, manifest["command_sha256"])
    require(predicted == pinned(manifest_path.parent / "player.input.bin", manifest["packed_input_sha256"]),
            "Player input changed after preflight")
    executable, transport_sha, _ = interactive_ticker.compact_transport(closure, cpu["native_comparison"]["ticker_positions"])
    require(transport_sha == manifest["ticker_transport_sha256"], "Ticker transport changed after preflight")
    output.mkdir(parents=True, exist_ok=False)
    pre_path = output / "pre.json"
    save_exact(pre_path, stock_launcher.read_pinned(stock_launcher.ROOT, stock_launcher.CARRY))
    start = perf_counter_ns()
    player_dir = output / "player"
    pack = legacy.pack

    def checked_pack(*args):
        image = pack(*args)
        require(image == predicted, "Actual player packing differs from the sealed preflight")
        return image

    with player_scope(legacy, closure.player), patch.object(legacy, "pack", checked_pack):
        legacy.run({"pre": str(pre_path), "out": str(player_dir), "epoch": DISPLAY, "frame_start_ns": start,
                    "artifact": str(artifact), "artifact_sha256": manifest["command_sha256"]}, data)
    player_receipt = player_dir / f"player-{DISPLAY}.camera.json"
    ticker_receipt = output / "ticker.stock.json"
    with patch.object(closure.base, "FRAME", DISPLAY):
        _, cut, _, player, command = closure.base.live_inputs(pre_path, player_receipt)
    player_row = player_dir / player["physical_kv_row"]
    numerical_pin = closure.player.uncapped.numerical_row_sha256(player_row.read_bytes())
    require(command == stock_launcher.command_fields(COMMAND.hex()) and player["charged_positions"] == cpu["player_positions"]
            and player["command_artifact_sha256"] == manifest["command_sha256"]
            and numerical_pin == cpu["cpu_player_packet_sha256"], "Physical player command or F16 row differs")
    with route_ticker(closure, basis, cut) as (base, program):
        require(interactive_ticker.player_cell(cut) == read(ticker_manifest)["look_cell"], "Physical player changed the ticker aperture")
        prepared = load_ticker(base, program, ticker_manifest, pin, basis_files, cpu)
        with patch.object(base.STOCK.dispatch, "BUS", executable):
            base.run_stock(pre_path, player_receipt, ticker_receipt, prepared, start)
    first_actor_path = output / "first-actor.stock.json"
    save_exact(first_actor_path, closure.continuation.encode(program.first))
    verify_stock(closure, ingress, manifest_path, reference, study, output)


def verify_stock(closure, ingress, manifest_path, reference, study, output):
    manifest = read(manifest_path)
    require(manifest["schema"] == "e1m4-route-1021-stock-prepared-v1" and manifest["command"] == COMMAND.hex(),
            "Expected the route 1021 stock preparation")
    cpu_dir = Path(manifest["cpu"])
    cpu, _ = cpu_evidence(cpu_dir, manifest["cpu_receipt_sha256"])
    pre_path = output / "pre.json"
    pinned(pre_path, cpu["candidate_sha256"]["pre"])
    player_receipt = output / f"player/player-{DISPLAY}.camera.json"
    ticker_receipt = output / "ticker.stock.json"
    first_actor_path = output / "first-actor.stock.json"
    pinned(first_actor_path, cpu["candidate_sha256"]["first-actor"])
    with patch.object(closure.base, "FRAME", DISPLAY):
        _, cut, _, player, command = closure.base.live_inputs(pre_path, player_receipt)
    player_row = player_receipt.parent / player["physical_kv_row"]
    numerical_pin = closure.player.uncapped.numerical_row_sha256(player_row.read_bytes())
    require(command == stock_launcher.command_fields(COMMAND.hex()) and player["charged_positions"] == cpu["player_positions"]
            and player["command_artifact_sha256"] == manifest["command_sha256"] and player["player_plan_sha256"] == manifest["player_sha256"]
            and numerical_pin == cpu["cpu_player_packet_sha256"], "Physical player command or F16 row differs")
    ticker = read(ticker_receipt)
    require(ticker["player_receipt_sha256"] == digest(player_receipt.read_bytes())
            and ticker["prestate_sha256"] == cpu["candidate_sha256"]["pre"]
            and ticker["model_sha256"] == read(Path(manifest["ticker"]))["model"]["virtual_sha256"]
            and ticker["frame"] == DISPLAY == player["epoch"] and ticker["checkpoint_basis_sha256"] == cpu["checkpoint_basis_sha256"],
            "Physical ticker receipt differs from the bound player, model or carry")
    for name, sha in ticker["publications_sha256"].items():
        path = (output / name).resolve()
        require(path.is_relative_to(output.resolve()), "Ticker artifact escaped its publication")
        pinned(path, sha)
    _, _, capacity = interactive_ticker.compact_transport(closure, cpu["native_comparison"]["ticker_positions"])
    require(ticker["total_positions"] == cpu["native_comparison"]["ticker_positions"] <= capacity
            and ticker["bus"]["complete"]["charged_positions"] == ticker["total_positions"]
            and ticker["bus"]["complete"]["parked_text_unchanged"], "Physical ticker position ledger or parked text differs")
    raw_ticker = {k: ticker[k] for k in ("callbacks", "trace", "positions", "total_positions")}
    raw_ticker["trace"]["psprite_entries"] = [[1, 0, player["packets"]["camera"]["weapon_state"]]] if player["effects"]["clear_attackdown"] else []
    raw_ticker["ffn_rows"] = ticker["rows"]
    # Numerical parity is checked separately. The actual physical KV-row hash
    # in the thinker handoff differs from the CPU row's transport metadata.
    expected = read(cpu_dir / f"{DISPLAY}-ticker.cpu.json")
    actual = ticker["trace"]["completed_player"]["physical_sha256"]
    require(actual == player["physical_kv_row_sha256"], "Ticker did not consume the physical player KV row")
    expected["trace"]["completed_player"]["physical_sha256"] = actual
    require(encode(raw_ticker) == encode(expected), "Physical ticker dispatch, state entries, or RNG differs from CPU")
    post_path = ticker_receipt.with_name("post-" + ticker_receipt.name)
    pinned(post_path, ticker["poststate_sha256"])
    require(digest(closure.continuation.encode(read(post_path))) == cpu["candidate_sha256"]["post"]
            and digest(closure.continuation.encode(cut)) == cpu["candidate_sha256"]["player"],
            "Physical player, chase terminal, or ticker state differs from the CPU publication")
    native = compare(study, reference, cpu_dir, ingress, cut, read(first_actor_path), raw_ticker)
    elapsed = (ticker["publication_ns"] - player["frame_start_ns"]) / 1e9
    report = {"schema": "e1m4-route-1021-stock-v1", "command": COMMAND.hex(), "stock_execution_verified": True,
              "runtime_revision": stock_launcher.REVISION, "player_sha256": digest(player_receipt.read_bytes()),
              "ticker_sha256": digest(ticker_receipt.read_bytes()), "first_actor_sha256": digest(first_actor_path.read_bytes()),
              "player_numeric_row_sha256": numerical_pin, "poststate_sha256": ticker["poststate_sha256"],
              "player_positions": player["charged_positions"], "ticker_positions": ticker["total_positions"], "wall_seconds": elapsed,
              "scope": "Physical player and full thinker ticker. Host marshals geometry and linked records.",
              "native_comparison": native, "prepared_sha256": digest(manifest_path.read_bytes())}
    save_exact(output / "stock.verified.json", encode(report))


def headless_parent(closure, anchor, parent, *, study=None):
    proof = read(parent / "stock.verified.json")
    if proof["schema"] == "e1m4-route-1021-stock-v1":
        frame, command = DISPLAY, COMMAND
        pre_pin = stock_launcher.ANCHOR_PINS[stock_launcher.CARRY]
        require(proof["runtime_revision"] == stock_launcher.REVISION, "Physical ticker used a different stock runtime")
    elif proof["schema"] == "e1m4-route-1022-headless-stock-v1":
        require(proof["renderer_publication"] is False, "Expected the verified headless ticker for 1022")
        frame, command = FOLLOWUP, FOLLOWUP_COMMAND
        pre_pin = proof["headless_pre_sha256"]
    else:
        frame = proof.get("display", CAPPED)
        require(frame in CAPPED_ROUTE and proof["schema"] == f"e1m4-route-{frame}-headless-stock-v1"
                and proof["renderer_publication"] is False, "Expected a verified capped route ticker")
        command = capped_command(frame)
        player = read(parent / "player.stock.json")
        pinned(parent / "player.stock.json", proof["player_sha256"])
        pre_pin = player["source_state_sha256"]
    require(proof["stock_execution_verified"] and proof["command"] == command.hex(), "Headless continuation needs verified stock route state")
    pre, post, receipt = (parent / name for name in ("pre.json", "post-ticker.stock.json", "ticker.stock.json"))
    pinned(pre, pre_pin)
    pinned(post, proof["poststate_sha256"])
    pinned(receipt, proof["ticker_sha256"])
    if frame in CAPPED_ROUTE:
        ticker = read(receipt)
        row = player["physical_kv_row"]
        require(Path(row).name == row and player["epoch"] == frame
                and player["packets"]["commands"] == stock_launcher.command_fields(command.hex())
                and ticker["trace"]["completed_player"]["physical_sha256"] == player["physical_kv_row_sha256"],
                "The capped ticker does not bind its physical player cut")
        pinned(parent / row, player["physical_kv_row_sha256"])
        pinned(parent / "post-player.stock.json", player["post_player_state_sha256"])
        pinned(parent / "ticker.f16.bin", proof["ticker_f16_sha256"])
        ticker_bus = (parent / "ticker-stock.bus.json").read_bytes()
        bus = feedback_complete(ticker_bus)
        bus_pin = proof.get("ticker_bus_sha256")
        companion = (combat_route_spos_transport.audited_charge(parent, frame, proof)
                     + combat_route_late_shot_transport.audited_charge(parent, frame, proof))
        require((bus_pin is None or digest(ticker_bus) == bus_pin)
                and bus["charged_positions"] == proof.get("ticker_base_positions", proof["ticker_positions"])
                and bus["charged_positions"] + companion == proof["ticker_positions"],
                "The capped parent lacks a complete physical ticker ledger")
        face = ticker["status_face"]
    else:
        ticker = closure.continuation.verify_ticker_receipt(pre, post, receipt, frame)
        face = ticker["journals"]["tail"]["face"]
    basis = read(post)
    previous = anchor if frame == DISPLAY else read(pre)
    shape = combat_route_door_live.ticker_shape(previous, read(parent / "post-player.stock.json")) if frame == DOOR_DISPLAY else previous
    if frame in combat_route_spos_transport.DISPLAYS:
        births = combat_discharge_world.spos_births(previous, basis, ticker["spos_attacks"])
        shape = previous | {"thinkers": previous["thinkers"] | births}
    if events := ticker.get("puff_lifecycle"):
        shape = combat_route_puffs.ticker_shape(shape, basis, events)
    if events := ticker.get("late_effects"):
        shape = combat_route_late_effects.ticker_shape(shape, basis, events)
    pickup_sprite = None
    verified_basis = basis
    if lift_effects := ticker.get("lift"):
        require(study is not None, "A live lift parent requires the source map")
        door = combat_route_door_live.DoorLive(study)
        _, pickups, _, _ = combat_route_carry.source_inputs(study)
        lift = combat_route_lift_live.LiftLive(door, pickups)
        cut = read(parent / "post-player.stock.json")
        blood_ids = ()
        if "late_weapon" in ticker:
            late_player = parent / "post-weapon.stock.json"
            pinned(late_player, proof["post_weapon_sha256"])
            cut = read(late_player)
            if discharge := ticker["late_weapon"]["discharge"]:
                blood_ids = tuple(discharge["blood_ids"])
        newborn = combat_route_projectile_live.births(cut, basis, ticker["projectile"]) if "projectile" in ticker else {}
        blood = {str(who): cut["thinkers"][str(who)] for who in blood_ids}
        shape = shape | {"thinkers": shape["thinkers"] | newborn | blood}
        shape, verified_basis = lift.verify_after(previous, cut, basis,
            lift_effects["crossings"], lift_effects["xy_pickups"], lift_effects["movers"], lift_effects["retirements"],
            shape=shape, extra_allocations=len(newborn) + len(blood) + (len(births) if frame in combat_route_spos_transport.DISPLAYS else 0),
            player_allocations=blood_ids, impact=ticker.get("projectile", {}).get("impact"))
        if "damage_face_direction" in ticker:
            verified_basis = verified_basis | {"player": verified_basis["player"] | {"damagecount": 0}}
        pickup_sprite = combat_route_lift_live.pickup_sprite(lift_effects["xy_pickups"], lift_effects["movers"])
    with patch.object(closure.continuation, "FRAMES", (frame,)):
        options = {"effective_command": stock_launcher.command_fields(command.hex()), "physical_face": face}
        if frame >= DOOR_DISPLAY:
            combat_route_hud.verify_ticker(closure.continuation.verify_ticker, shape, verified_basis,
                                           pickup_sprite=pickup_sprite, **options)
        else:
            closure.continuation.verify_ticker(shape, basis, **options)
    if frame in CAPPED_ROUTE:
        combat_discharge_world.verify_seed_journal(previous["rng"], basis["rng"], ticker["trace"]["rng_journal"])
    origin = {"authority": "physical-ticker-headless-display-cut", "source_sha256": {
        "ticker_publication": proof["poststate_sha256"], "ticker_receipt": proof["ticker_sha256"]}}
    return closure.continuation.next_ingress(previous, basis, origin), basis, (pre, post, receipt)


def prepare_headless(legacy, closure, anchor, parent, cpu_dir, assets, output):
    ingress, basis, basis_files = headless_parent(closure, anchor, parent)
    reference = read(cpu_dir / "verified.json")
    require(reference["schema"] == "e1m4-route-1022-player-ticker-cpu-v1" and reference["both_orders_exact"]
            and reference["stock_player_abi_exact"] and reference["command_hex"] == FOLLOWUP_COMMAND.hex()
            and reference["source_1021_emitted_post_sha256"] == digest(closure.continuation.encode(basis)),
            "Follow-up CPU verification does not bind the physical parent")
    native = reference["native"]
    for name, sha in (("pre", native["prestate_sha256"]), ("post", native["poststate_sha256"]), ("ticker", native["ticker_sha256"])):
        pinned(cpu_dir / f"{FOLLOWUP}-{name}.cpu.json", sha)
    cpu = closure.player
    source = cpu.source_move(ingress, FOLLOWUP_COMMAND, cpu.port.base.source_tables())
    anchors = tuple(value & ~255 for value in source["thrusts"][-1])
    require(list(anchors) == reference["operator_anchors"], "Live carry changed the player's admitted momentum")
    with combat_discharge_player_stock.movement_scope(cpu, FOLLOWUP):
        player = cpu.Player(FOLLOWUP - 1, anchors, coasting=False)
    retained = {}
    run_player = cpu.run_player

    def capture(*args, **kwargs):
        retained[kwargs.get("reverse", False)] = kwargs.setdefault("retained", {})
        return run_player(*args, **kwargs)

    with combat_discharge_player_stock.motion_ingress(cpu), patch.object(cpu, "run_player", capture):
        result = player.execute(ingress, player.artifact(ingress, FOLLOWUP_COMMAND))
    player.verify(ingress, FOLLOWUP_COMMAND, result)
    forward, reverse = (cpu.uncapped.numerical_row_sha256(retained[order]["bytes"]) for order in (False, True))
    require(forward == reverse and result["emitted"]["charged_prefix_cold"] == reference["player_cold_positions"],
            "Actual-parent CPU player numeric packet or position ledger differs")
    post, journal = closure.complete(ingress, result, basis)
    expected = read(cpu_dir / f"{FOLLOWUP}-post.cpu.json")
    require(post == expected | {"provenance": ingress["provenance"]}
            and digest(closure.continuation.encode(journal)) == native["ticker_sha256"],
            "Actual-parent CPU ticker differs from the independently qualified route")
    graph = player.plan["graph_sha256"]
    require(graph == reference["player_graph_sha256"], "Headless player graph differs from qualified stock layout")
    cut = result["post"] | {"demo": {k: result["post"]["demo"][k] for k in ("lump", "offset", "command")}}
    assets.mkdir(parents=True, exist_ok=True)
    player_plan = assets / "player/player-plan.json"
    if not player_plan.exists():
        compile_player = cpu.compile_player
        with (patch.object(cpu, "compile_player", lambda clock, *_args, **_kwargs: compile_player(clock, anchors, coasting=False)),
              patch.dict(combat_discharge_player_stock.MOTION_COMMANDS, {FOLLOWUP: (FOLLOWUP_COMMAND,)}),
              patch.dict(combat_discharge_player_stock.GRAPH_PINS, {FOLLOWUP: graph})):
            combat_discharge_player_stock.export(legacy, cpu, FOLLOWUP, player_plan.parent)
    output.mkdir(parents=True, exist_ok=False)
    raw = encode({"schema": import_module("command_port").COMMAND_SCHEMA, "stock_plan_sha256": digest(player_plan.read_bytes()),
                  "carried_frame": legacy.CARRIED, "tic": FOLLOWUP, "original_hex": ingress["demo"]["bytes"],
                  "replacement_hex": FOLLOWUP_COMMAND.hex()})
    artifact = output / "command.json"
    save_exact(artifact, raw)
    _, image = player_inputs(legacy, cpu, ingress, player_plan, artifact, digest(raw), command=FOLLOWUP_COMMAND, graph=graph)
    save_exact(output / "player.input.bin", image)
    cell = interactive_ticker.player_cell(cut)
    spec = {"candidate_sha256": {"ticker": native["ticker_sha256"]}, "native_comparison": native}
    ticker_manifest = assets / f"ticker/ticker-{FOLLOWUP}.manifest.json"
    pin = ingress["provenance"]["source_sha256"]["ticker_publication"]
    with interactive_ticker.ticker_scope(closure, FOLLOWUP, cell) as base:
        program = closure.Candidate(basis, cut, FOLLOWUP)
        if not ticker_manifest.exists():
            qualified = (program, cell, pin, native["ticker_sha256"], native["ticker_positions"])
            interactive_ticker.export_qualified(closure, FOLLOWUP, ticker_manifest.parent, qualified)
        load_ticker(base, program, ticker_manifest, pin, basis_files, spec, display=FOLLOWUP)
    save_exact(output / "pre.json", closure.continuation.encode(ingress))
    save_exact(output / "player.cpu.json", closure.continuation.encode(cut))
    save_exact(output / "prepared.json", encode({"schema": "e1m4-route-1022-headless-prepared-v1", "command": FOLLOWUP_COMMAND.hex(),
        "parent": str(parent), "parent_stock_sha256": digest((parent / "stock.verified.json").read_bytes()),
        "cpu": str(cpu_dir), "cpu_receipt_sha256": digest((cpu_dir / "verified.json").read_bytes()), "graph_sha256": graph,
        "player_numeric_row_sha256": forward, "player_positions": reference["player_cold_positions"],
        "prepared_pre_sha256": digest((output / "pre.json").read_bytes()),
        "prepared_cut_sha256": digest((output / "player.cpu.json").read_bytes()), "command_sha256": digest(raw),
        "packed_input_sha256": digest(image), "player": str(player_plan), "player_sha256": digest(player_plan.read_bytes()),
        "ticker": str(ticker_manifest), "ticker_sha256": digest(ticker_manifest.read_bytes()), "renderer_publication": False}))


def run_headless(legacy, closure, anchor, manifest_path, reference, study, output):
    manifest = read(manifest_path)
    if manifest["schema"] in {f"e1m4-route-{frame}-headless-prepared-v1" for frame in CAPPED_ROUTE}:
        return run_capped(legacy, closure, anchor, manifest_path, reference, study, output)
    require(manifest["schema"] == "e1m4-route-1022-headless-prepared-v1" and manifest["command"] == FOLLOWUP_COMMAND.hex(),
            "Expected the headless route preparation")
    parent = Path(manifest["parent"])
    pinned(parent / "stock.verified.json", manifest["parent_stock_sha256"])
    ingress, basis, basis_files = headless_parent(closure, anchor, parent)
    expected_pre = pinned(manifest_path.parent / "pre.json", manifest["prepared_pre_sha256"])
    require(closure.continuation.encode(ingress) == expected_pre, "Physical parent no longer derives the prepared carry")
    cpu_dir = Path(manifest["cpu"])
    pinned(cpu_dir / "verified.json", manifest["cpu_receipt_sha256"])
    cpu = read(cpu_dir / "verified.json")["native"]
    for name, sha in (("pre", cpu["prestate_sha256"]), ("post", cpu["poststate_sha256"]), ("ticker", cpu["ticker_sha256"])):
        pinned(cpu_dir / f"{FOLLOWUP}-{name}.cpu.json", sha)
    player_plan, ticker_manifest = (Path(manifest[k]) for k in ("player", "ticker"))
    for name, path in (("player", player_plan), ("ticker", ticker_manifest)):
        pinned(path, manifest[f"{name}_sha256"])
    artifact = manifest_path.parent / "command.json"
    data, image = player_inputs(legacy, closure.player, ingress, player_plan, artifact, manifest["command_sha256"],
                                command=FOLLOWUP_COMMAND, graph=manifest["graph_sha256"])
    expected_input = pinned(manifest_path.parent / "player.input.bin", manifest["packed_input_sha256"])
    require(image == expected_input, "Headless player input differs from the physical parent preflight")
    ingress, cut, completed, player, player_receipt, start, saved = launch_headless_player(
        legacy, closure, ingress, expected_pre, data, image, artifact, basis_files, manifest, output)
    command = stock_launcher.command_fields(FOLLOWUP_COMMAND.hex())
    require(cut["demo"]["command"] == player["packets"]["commands"] == command, "Physical follow-up changed its command")
    pre_path = output / "pre.json"
    ticker_receipt = output / "ticker.stock.json"
    pin = ingress["provenance"]["source_sha256"]["ticker_publication"]
    executable, _, capacity = interactive_ticker.compact_transport(closure, cpu["ticker_positions"])
    with interactive_ticker.ticker_scope(closure, FOLLOWUP, interactive_ticker.player_cell(cut)) as base:
        program = closure.Candidate(basis, cut, FOLLOWUP)
        spec = {"candidate_sha256": {"ticker": cpu["ticker_sha256"]}, "native_comparison": cpu}
        prepared = load_ticker(base, program, ticker_manifest, pin, basis_files, spec, display=FOLLOWUP)
        physical = program.physical

        def retain_clock(name, batch, engine):
            first = engine.positions
            packets = physical(name, batch, engine)
            if name == "clock":
                save_exact(output / "clock.stock.json", encode({"operands": batch, "packets": packets,
                    "first_position": first, "terminal_position": engine.positions - 1}))
            return packets

        try:
            with (patch.object(base, "live_inputs", return_value=(ingress, cut, completed, player, command)),
                  patch.object(program, "physical", retain_clock), patch.object(base.STOCK.dispatch, "BUS", executable)):
                base.run_stock(pre_path, player_receipt, ticker_receipt, prepared, start)
        finally:
            print("Stock workers exited.", flush=True)
    ticker = read(ticker_receipt)
    for name, sha in ticker["publications_sha256"].items():
        path = (output / name).resolve()
        require(path.is_relative_to(output.resolve()), "Headless ticker artifact escaped its publication")
        pinned(path, sha)
    require(ticker["total_positions"] == cpu["ticker_positions"] <= capacity
            and ticker["bus"]["complete"]["charged_positions"] == ticker["total_positions"]
            and ticker["bus"]["complete"]["parked_text_unchanged"], "Headless ticker ledger or parked text differs")
    require(digest(saved) == manifest["prepared_cut_sha256"], "Physical follow-up player cut differs from its preflight")
    status = {k: ticker[k] for k in ("callbacks", "trace", "positions", "total_positions")}
    status["trace"]["psprite_entries"] = [[1, 0, player["packets"]["camera"]["weapon_state"]]] if read(player_receipt)["effects"]["clear_attackdown"] else []
    status["ffn_rows"] = ticker["rows"]
    expected = read(cpu_dir / f"{FOLLOWUP}-ticker.cpu.json")
    expected["trace"]["completed_player"]["physical_sha256"] = player["physical_kv_row_sha256"]
    require(encode(status) == encode(expected), "Headless physical thinker sequence differs from CPU")
    post_path = ticker_receipt.with_name("post-" + ticker_receipt.name)
    pinned(post_path, ticker["poststate_sha256"])
    post = read(post_path)
    expected = read(cpu_dir / f"{FOLLOWUP}-post.cpu.json")
    require(post == expected | {"provenance": ingress["provenance"]}, "Headless physical ticker changed typed world state")
    native = compare_headless(study, reference, ingress, post, status)
    save_exact(output / "stock.verified.json", encode({"schema": "e1m4-route-1022-headless-stock-v1", "command": FOLLOWUP_COMMAND.hex(),
        "stock_execution_verified": True, "renderer_publication": False, "prepared_sha256": digest(manifest_path.read_bytes()),
        "source_display_validcount_increment": 1, "headless_pre_sha256": digest(expected_pre), "prior_physical_ticker_sha256": pin,
        "poststate_sha256": ticker["poststate_sha256"], "player_sha256": digest(player_receipt.read_bytes()),
        "ticker_sha256": digest(ticker_receipt.read_bytes()), "native_comparison": native}))


def launch_headless_player(legacy, closure, ingress, expected_pre, data, image, artifact, basis_files, manifest, output, *,
                           slide_inputs=None, use_receipt=None, north=None, landing=None):
    display = ingress["epoch"]
    if use_receipt is None:
        output.mkdir(parents=True, exist_ok=False)
    pre_path = output / "pre.json"
    save_exact(pre_path, expected_pre)
    prefix = output / f"player-{display}"
    input_path = prefix.with_suffix(".input.bin")
    save_exact(input_path, image)
    require(all(legacy.stock_models.identity(Path(name)) == stamp for name, stamp in data["stamps"].items()),
            "Stock player assets changed after preflight")
    pins = data["pins"] | {str(input_path): digest(image), str(pre_path): digest(expected_pre),
                           str(artifact): manifest["command_sha256"], str(basis_files[1]): digest(basis_files[1].read_bytes())}
    if use_receipt is not None:
        use_post = output / "use-post.stock.json"
        pins[str(use_post)] = use_receipt["post_use_state_sha256"]
    argv = (legacy.EXE, "--run", legacy.stock.RUNTIME, data["primary"], "cuda-fa", prefix,
            data["wire"]["draft_count"], 0, "-", input_path)
    start = perf_counter_ns()
    with legacy.hardware_lock():
        legacy.stock.arm(prefix, argv, pins)
    events = legacy.events(prefix)
    with (combat_route_lift_player.signed_view_packets(closure.player) if
          lift_player_profile(display) or flight_display(display) or landing is not None else nullcontext()):
        player, row = legacy.decode_player(prefix, events, data["wire"])
    parked = legacy.event(events, "text_after_tic")
    numeric = closure.player.uncapped.numerical_row_sha256(row)
    prefix_charge = player["charged_positions"]
    require(parked["parked_text"] == legacy.event(events, "config")["parked_text"]
            and prefix_charge == parked["charged_positions"] == manifest.get("player_prefix_positions", manifest["player_positions"])
            and numeric == manifest["player_numeric_row_sha256"], "Headless physical player row or parked text differs")
    if display < CLOCK_WRAP_DISPLAY:
        effects = legacy.read_effects(row, data["plan"])
    else:
        # The numeric row already matched the verified CPU packet, including
        # the southern-only thing-cell mask outside the legacy decoder domain.
        values = np.frombuffer(row[2048:], dtype="<f2").reshape(4, 256)
        effects = closure.player.packet_words(values, data["plan"]["effects"]["packet"])
    with (combat_route_landing_player.ingress_scope(closure.player, legacy) if landing is not None else nullcontext()):
        cut = legacy.scatter(ingress, player, effects, data["plan"])
    save_exact(output / player["physical_kv_row"], row)
    if landing is not None:
        cut, movement = recovery_publication(landing, ingress, cut, effects, data["plan"])
        require(encode(movement) == encode(manifest["landing_movement"]),
                "Physical hard-landing callback differs from the qualified ordered trial")
        player["landing_movement"] = movement
    if slide_inputs is not None:
        study, binding, expected = slide_inputs
        cut, movement, final_row, slide = combat_route_wall_slide.physical(
            closure, study, ingress, cut, player, row, output, binding, expected, evaluate_step=slide_evaluator(display))
        final_name = "player-slide.kv.f16.bin"
        save_exact(output / final_name, final_row)
        player |= {"prefix_charged_positions": prefix_charge, "prefix_row": player["physical_kv_row"],
                   "prefix_row_sha256": digest(row), "prefix_receipt_sha256": digest(prefix.with_suffix(".json").read_bytes()),
                   "prefix_only_fields": ["position", "publication_qpc", "qpc_frequency_hz", "cache_path", "cache_sha256",
                                          "player_numeric_row_sha256", "effects", "thrusts", "actions", "action_seconds"],
                   "charged_positions": prefix_charge + slide["charged_positions"], "slide": slide,
                   "physical_kv_row": final_name, "physical_kv_row_sha256": digest(final_row),
                   "packets": player["packets"] | {"movement": movement, "movement_validcount": {"validcount": cut["validcount"]}}}
        require(player["charged_positions"] == manifest["player_positions"], "Incomplete physical player position ledger")
    if use_receipt is not None:
        use_charge = use_receipt["charged_positions"]
        player |= {"prefix_charged_positions": prefix_charge, "charged_positions": prefix_charge + use_charge,
                   "prefix_receipt_sha256": digest(prefix.with_suffix(".json").read_bytes()),
                   "use_receipt_sha256": digest((output / "use.stock.json").read_bytes()),
                   "movement_ingress_sha256": use_receipt["post_use_state_sha256"]}
        require(player["charged_positions"] == manifest["player_positions"], "Incomplete physical Use position ledger")
    if north is not None:
        study, lift = north
        cut, movement = north_publication(study, lift, ingress, cut, effects, data["plan"])
        require(encode(movement) == encode(manifest["north_movement"]),
                "Physical lift approach differs from its verified CPU trial")
        player["north_movement"] = movement
    saved = closure.continuation.encode(cut)
    save_exact(output / "post-player.stock.json", saved)
    player_receipt = output / "player.stock.json"
    save_exact(player_receipt, encode(player | {"effects": effects, "epoch": display, "frame_start_ns": start,
        "source_state_sha256": digest(expected_pre), "post_player_state_sha256": digest(saved),
        "source_ticker_sha256": ingress["provenance"]["source_sha256"]["ticker_receipt"], "player_numeric_row_sha256": numeric}))
    # Match the ordinary physical handoff. The thinker ticker mutates its
    # world, while validation still needs the original ingress values.
    ingress = read(pre_path)
    cut = read(output / "post-player.stock.json")
    completed = import_module("thinker_program").completed_player_handoff(ingress, cut, player)
    return ingress, cut, completed, player, player_receipt, start, saved


def compare_headless(study, reference, ingress, post, status, *, use=None, north=None, lift=None, landing=None, aliases=None,
                     late_player=None):
    display = ingress["epoch"]
    trace_pin = (read(combat_route_carry.FIXTURE)["continuous_capture"]["logs"]["trace"]["sha256"]
                 if display < SOURCE_TAIL_FIRST else SOURCE_TAIL_TRACE_SHA)
    pinned(reference, trace_pin)
    rows = next(rows for frame, rows in combat_route_ancestry.trace_blocks(reference, display) if frame == display)
    weapon = status.get("late_weapon")
    psprite_comparison = None
    if weapon is not None:
        if weapon.get("source_cooldown"):
            native_pre, actor_pre = combat_weapon.native_observation(rows, "before")
            native_post, actor_post = combat_weapon.native_observation(rows, "after")
            events = [[row[0], *map(int, row[1:])] for row in rows if row[0].startswith("B4_PSPRITE_")]
            before = native_pre | {key: actor_pre[key] for key in ("shells", "extralight")}
            after = native_post | {key: actor_post[key] for key in ("shells", "extralight")}
            require(all(before[key] == value for key, value in weapon["input"].items())
                    and all(after[key] == value for key, value in weapon["terminal"].items()),
                    "Source shotgun cooldown differs from the observed PSprite or inventory")
            psprite_comparison = {"scope": "source shotgun cooldown", "output": weapon["terminal"], "ordered_events": events}
        else:
            psprite_comparison = combat_weapon.compare_native(combat_weapon.WeaponGraph(study), rows, weapon["input"], display)
        require(weapon["terminal"] == psprite_comparison["output"] and weapon["events"] == psprite_comparison["ordered_events"],
                "Physical late weapon PSprite entry or action differs from PrBoom+")
        noise_rows = [[row[0], *map(int, row[1:])] for row in rows if row[0] == "M3_NOISE"]
        require(noise_rows == [["M3_NOISE", display - 1, *visit, weapon["noise_validcount"]] for visit in weapon["noise"]],
                "Physical late weapon noise order differs from PrBoom+")
        rows = [row for row in rows if not row[0].startswith("B4_PSPRITE_")]
        status = status | {"trace": status["trace"] | {"psprite_entries": []}}
    allocated = [] if weapon is None or weapon["discharge"] is None else weapon["discharge"]["blood_ids"]
    if display in combat_route_late_shot_transport.FRAMES:
        allocated = [*allocated, *(who for attack in status.get("spos_attacks", ()) for who in attack["puff_ids"])]
    verified_discharge = None
    if weapon is not None and weapon["discharge"] is not None:
        require(late_player is not None and allocated == weapon["discharge"]["blood_ids"],
                "Late discharge requires its linked pre-ticker actor publication")
        verified_discharge = combat_route_late_shot.compare_discharge(rows, ingress, late_player, weapon["discharge"],
                                                                     prior_aliases=aliases)
        aliases = verified_discharge["aliases"]
    elif allocated:
        aliases = combat_route_late_shot.native_birth_aliases(ingress, rows, allocated, aliases)
    if weapon is not None or aliases:
        ingress, post = (combat_discharge_world.translated_world(world, aliases or {}) for world in (ingress, post))
        status = combat_route_late_shot.native_journal(status, aliases or {})
    check = navigation_native._oracle(study)
    oracle = check.native
    tables = oracle.oracle.TIC["parse_tables"](rows, check.window.load_rom())
    for world, point in ((ingress, "tick-before"), (post, "tick-after")):
        snapshot = (combat_route_late_effects.native_snapshot if display > combat_route_projectile_live.IMPACT
                    else combat_route_puffs.native_snapshot)
        projected, source_rows = snapshot(world, rows, point)
        if lift is not None:
            projected, source_rows = combat_route_lift_live.native_snapshot(projected, source_rows, point)
        combat_route_door_live.compare_snapshot(oracle, projected, source_rows, point, tables)
    oracle.compare_demo(post, rows, "tick-after", display)
    oracle.compare_view(post, rows)
    stop = next(i for i, event in enumerate(rows) if event[:2] == ["FS_RNG", "tick-after"])
    native_rng = oracle.compare_rng(ingress, post, rows[:stop], tables)
    expected_rng = [list(map(int, row[1:4] + row[-1:])) for row in rows[:stop] if row[0] == "FS_RAND"]
    require(status["trace"]["rng_events"] == expected_rng, "Headless stock RNG order differs from native")
    movers = status.get("door_movers", [])
    lift_effects = status.get("lift")
    if lift_effects is not None:
        status = combat_route_lift_live.native_dispatch(status, rows, lift_effects["movers"], lift_effects["retirements"])
    if lifecycle := status.get("puff_lifecycle"):
        status = combat_route_puffs.native_dispatch(status, rows, lifecycle)
    if late_effects := status.get("late_effects"):
        status = combat_route_puffs.native_dispatch(status, rows, late_effects)
    order = (combat_route_door_live.compare_dispatch(check, status, rows, display, movers) if movers else
             check.compare_order(status, rows, check.source_action_names(), display, status["trace"]["psprite_entries"]))
    result = {"trace_sha256": trace_pin, "rng_draws": native_rng, **order}
    if psprite_comparison is not None:
        result["late_weapon"] = psprite_comparison
        result["psprite_entries"] = len(weapon["psprite_entries"])
        result["psprite_callbacks"] = sum(row[0] == "B4_PSPRITE_ACTION" for row in weapon["events"])
    if verified_discharge is not None:
        result["late_discharge"] = {key: value for key, value in verified_discharge.items() if key != "aliases"}
    if aliases:
        result["native_observer_aliases"] = {str(key): value for key, value in aliases.items()}
    if north is not None:
        result["north_crossing"] = lift.compare_crossings(north["crossings"], rows, display)
        result["north_trial"] = compare_north_trial(rows, north)
    if landing is not None and display not in SLIDE_DISPLAYS:
        if landing["xy_movement"]:
            result["landing"] = compare_north_trial(rows, landing)
        else:
            player_start, player_stop = (rows.index(["FS_CALL", phase, "1", "mobj"]) for phase in ("before", "after"))
            require(not any(row[0] == "TT_MOVE" for row in rows[player_start + 1:player_stop]),
                    "Native stationary camera recovery moved the actor")
            stamps = combat_route_carry.one(rows, "LF_STAMPS", "actor1-after")
            expected_stamps = (digest(encode([late_player["validcount"], *late_player["line_stamps"]])) if late_player is not None
                               else landing["move_stamps_sha256"])
            require(digest(encode(stamps)) == expected_stamps,
                    "Native stationary camera recovery altered the movement stamps")
            result["landing"] = {"player_xy_callback": False, "player_z_callback": False}
    if lift_effects is not None:
        observations = read(combat_route_carry.FIXTURE)["observations"]["ordered_event_rows_in_command_window"]
        result["lift"] = combat_route_lift_live.compare_pickups(lift_effects["xy_pickups"], lift_effects["movers"],
                                                               ingress["boundary"]["leveltime"], observations)
        result["lift"]["movers"] = [{key: move[key] for key in ("id", "sector", "terminal")} |
                                   {"ordered_height_rows": len(move["visits"])} for move in lift_effects["movers"]]
        result["lift"]["retirements"] = lift_effects["retirements"]
    if lifecycle:
        result["puff_lifecycle"] = lifecycle
    if late_effects:
        result["late_effects"] = late_effects
    if movers:
        observations = read(combat_route_carry.FIXTURE)["observations"]["use"]["first_and_last_door_tick_rows"]
        result["native_typed_door_rows"] = combat_route_door_live.compare_movers(ingress, post, movers, use, observations)
        result["door_movers"] = [{key: mover[key] for key in ("id", "sector", "terminal")}
                                 | {"ordered_height_rows": len(mover["visits"])} for mover in movers]
    if use is not None:
        specials = [f"FP_SPECIAL {ingress['boundary']['leveltime']} " + " ".join(map(str, event[1:]))
                    for event in use["events"] if event[0] == "SPECIAL"]
        fixture = read(combat_route_carry.FIXTURE)
        native_specials = [row for row in fixture["observations"]["ordered_event_rows_in_command_window"]
                           if row.startswith(f"FP_SPECIAL {ingress['boundary']['leveltime']} ")]
        before_xy = rows[:rows.index(["FS_CALL", "before", "1", "mobj"])]
        native_cells = [list(map(int, row[2:])) for row in before_xy if row[:2] == ["TT_CELL", "line"]]
        intercepts = [event for event in use["events"] if event[0] == "INTERCEPT"]
        require(specials == native_specials and len(specials) == 1 and use["usedown"] == [0, 1]
                and len(movers) == 1 and use["birth"] and use["birth"]["id"] == movers[0]["id"]
                and use["validcount"] == ingress["validcount"] + 1 and use["epoch"] == ingress["epoch"]
                and use["birth"]["state"]["next_dispatch"] == ingress["epoch"] and use["cells"] == native_cells
                and use["lines"] and intercepts and intercepts[-1][1] == use["birth"]["state"]["line"]
                and all(event[1] in use["lines"] for event in intercepts),
                "Native Use activation, door allocation or latch differs")
        result["use"] = {"line": use["birth"]["state"]["line"], "actor": use["birth"]["id"],
                         "usedown": use["usedown"], "validcount": use["validcount"]}
    if attacks := status.get("spos_attacks"):
        result["spos_attacks"] = []
        for attack in attacks:
            observed = combat_route_projectile.callback(rows, attack["actor"])
            paths, cells, draws = [], [], []
            for row in observed:
                if row[:2] == ["TT_CELL", "thing"]:
                    cells.append(list(map(int, row[2:])))
                elif row[0] == "FS_RAND":
                    draws.append(list(map(int, row[1:4] + row[-1:])))
                    if cells:
                        paths.append(cells)
                        cells = []
            if cells:
                paths.append(cells)
            require(encode(paths) == encode(attack["paths"]) and draws == attack["rng_events"]
                    and all(any(call["actor"] == who and call["epoch"] == display and call["action"] == "P_ZMovement"
                                for call in status["callbacks"]) for who in attack["puff_ids"]),
                    "Native shotgun guy paths, RNG or same-tic puff dispatch differs")
            result["spos_attacks"].append({"actor": attack["actor"], "draws": len(draws),
                                           "path_lengths": list(map(len, paths)), "puff_ids": attack["puff_ids"]})
    if "projectile" in status:
        result["projectile"] = combat_route_projectile_live.compare_journal(rows, status["projectile"])
    if display > CAPPED:
        check.validate_links(ingress)
        check.validate_links(post)
        tail_pre, tail_post = map(combat_route_door_live.native_sector_metadata, (ingress, post)) if movers else (ingress, post)
        if lift_effects is not None:
            tail_pre, tail_post = map(combat_route_lift_live.native_sector_metadata, (tail_pre, tail_post))
        result["tail"] = check.compare_tail(tail_pre, tail_post, rows, historical=False)
        require(post["scratch"]["line_stamps_sha256_i32le"] == check.stamps_hash(post["line_stamps"]), "Bad line stamp hash")
        display_cut = post["boundary"] | {key: post["publication"][f"{key}_next"] for key in ("gametic", "maketic")}
        require(display_cut == oracle.oracle.numeric("BOUNDARY", check.window.one(rows, "FS_BOUNDARY", "display-after")),
                "Headless display clocks differ from native")
        oracle.compare_scratch_and_tail(post | {"validcount": post["validcount"] + 1}, rows, "display-after")
        native_pre, native_post = (oracle.oracle.TIC["rng_snapshot"](rows, point) for point in ("tick-before", "tick-after"))
        combat_discharge_world.verify_seed_journal(native_pre, native_post,
                                                   [list(map(int, row[1:])) for row in rows[:stop] if row[0] == "FS_RAND"])
        combat_discharge_world.verify_seed_journal(ingress["rng"], post["rng"], status["trace"]["rng_journal"])
        result |= {"links_exact": True, "display_scratch_and_tail_exact": True, "rng_seed_recurrence_exact": True}
    return result


def compare_north_trial(rows, movement):
    start, stop = (rows.index(["FS_CALL", phase, "1", "mobj"]) for phase in ("before", "after"))
    visits = rows[start + 1:stop]
    trial = movement["trial"]
    moves = [row for row in visits if row[0] == "TT_MOVE"]
    require(moves == [
        ["TT_MOVE", "before", "1", "0", str(trial["x"]), str(trial["y"]), "1"],
        ["TT_MOVE", "after", "1", *(str(trial[field]) for field in combat_route_carry.HEIGHTS),
         "-1", str(int(trial["floatok"]))],
    ], "Native north P_TryMove operands or aperture differ")
    for kind in ("line", "thing"):
        touched = [list(map(int, row[2:])) for row in visits if row[:2] == ["TT_CELL", kind]]
        require(touched == [list(cell) for cell in trial[kind + "_cells"]] * (2 if kind == "line" else 1)
                and [int(row[1]) for row in visits if row[0] == "TT_" + kind.upper()] == trial[kind + "s"],
                "Native north thing or line visit order differs")
    stamps = combat_route_carry.one(rows, "LF_STAMPS", "actor1-after")
    require(digest(encode(stamps)) == movement["move_stamps_sha256"], "Native north movement stamps differ")
    return {"lines": len(trial["lines"]), "things": len(trial["things"]), "player_z_callback": movement["z_movement"]}


def south_certificate(cpu, display, tables):
    world, unit = tables.world, cpu.UNIT
    x0, x1, y0, y1 = cpu.BOX
    corners = tuple(product((x0, x1), (y0, y1)))
    leaves = ((579, (y0, y1)),)
    thing_cells = cpu.THING_CELLS
    line_cells = ((14, 13),)
    if display >= FAR_ITEM_RELINK_DISPLAY:
        leaves = ((562, (y0, y1)),)
        line_cells = thing_cells = FAR_ITEM_RELINK_CELLS
    elif display >= ITEM_RELINK_DISPLAY:
        cut = -672 * unit
        require(world.nodes[559][:4] == (-512 * unit, cut, 64 * unit, 0), "South item route BSP splitter changed")
        leaves = ((563, (cut + 1, y1)), (562, (y0, cut)))
        line_cells = thing_cells = ITEM_RELINK_CELLS
    elif display >= ITEM_SCAN_DISPLAY:
        leaves = ((563, (y0, y1)),)
        line_cells = ((14, 12),)
        thing_cells = ((14, 11), (14, 12))
    elif display >= DEEPER_SOUTH_DISPLAY:
        upper, lower = -592 * unit, -608 * unit
        require(world.nodes[561][:4] == (-400 * unit, upper, -64 * unit, 0)
                and world.nodes[562][:4] == (-512 * unit, lower, 64 * unit, 0), "South route BSP splitters changed")
        leaves = ((567, (upper + 1, y1)), (568, (lower + 1, upper)), (563, (y0, lower)))
        line_cells = SOUTH_RELINK_CELLS
        thing_cells = tuple(product((14, 15), (12, 13)))
    elif display >= SOUTH_RELINK_DISPLAY:
        cut = -528 * unit
        require(world.nodes[600][:4] == (-464 * unit, cut, 64 * unit, 0), "South route BSP splitter changed")
        leaves = ((580, (cut + 1, y1)), (567, (y0, cut)))
        line_cells = SOUTH_RELINK_CELLS
        thing_cells = tuple(product((14, 15), (12, 13)))
    elif display >= LOWER_SOUTH_DISPLAY:
        cut = -512 * unit
        require(world.nodes[573][:4] == (-384 * unit, cut, -64 * unit, 0), "South route BSP splitter changed")
        leaves = ((579, (cut + 1, y1)), (580, (y0, cut)))
        thing_cells = tuple(product((14, 15), (12, 13)))
    for leaf, vertical in leaves:
        require(world.leaf_sectors[leaf] == cpu.port.base.SECTOR, "South route sector changed")
        for index, side in cpu.port.base.leaf_path(world, leaf):
            x, y, dx, dy, *_ = world.nodes[index]
            require(not (dx and dy and (x0 <= x <= x1 or vertical[0] <= y <= vertical[1])) and
                    {cpu.port.base.probe.point_side(a, b, x, y, dx, dy, bsp=True)
                     for a, b in product((x0, x1), vertical)} == {side},
                    "South route rectangle crosses an admitted BSP partition")
    require({world.cell({"x": x, "y": y}) for x, y in corners} == set(line_cells), "South route center cells changed")
    radius = 16 * unit
    require({cell for x, y in corners for cell in world.cells(x, y, radius)} == set(line_cells), "South route line cells changed")
    require({cell for x, y in corners for cell in world.cells(x, y, 48 * unit)} == set(thing_cells),
            "South route thing cells changed")
    for line in {index for cell in line_cells for index in cpu.extended.cell_lines(world, cell)}:
        if display in combat_route_wall_slide.DISPLAYS and line == combat_route_wall_slide.WALL:
            # The prefix publishes thrust/camera. The live player trial
            # checks this wall before any movement is scattered.
            continue
        x, y, end_x, end_y, *_ = world.lines[line]
        require(x0 - radius >= max(x, end_x) or x1 + radius <= min(x, end_x)
                or y0 - radius >= max(y, end_y) or y1 + radius <= min(y, end_y), "South route contacts a map line")
    return thing_cells


def south_relink_scan(cpu, inherited, display, program, tables):
    """Select the two live row heads across the south blockmap boundary."""
    inherited(program, tables)
    base, relink, bind = cpu.port.base, cpu.relink, cpu.bind
    cells = south_relink_cells(display)
    row_edge = tables.world.origin[1] // cpu.UNIT + 128 * cells[1][1]
    _, _, y2, y3 = cpu.port.movement.word("move_in", "y")
    base.replace_step(program, "mv_path", {y2: 1, y3: 256}, 65536 - 424, 65536 + row_edge, relink.OLD_EAST)
    base.replace_step(program, "mv_clearance", {"unit_trial_y": 1}, -424, row_edge, relink.NEW_EAST)
    width = tables.world.width
    low, upper = (14 + row * width for _, row in cells)
    high_pair = (low // 256, upper // 256)
    new_high = high_pair != ((14 + 14 * width) // 256,) * 2
    if new_high:
        lanes = {program.raw[name] for name in (relink.ADDRESSES[1], relink.ADDRESSES[3])}
        require(bind.a.clear_rows(program, lambda phase, row: phase == "mv_decide" and set(row[2]) == lanes) == 1,
                "South row relink address high limb changed")
    addresses = (relink.ADDRESSES[:2], relink.ADDRESSES[2:])
    for (output, high), selector in zip(addresses, (relink.OLD_EAST, relink.NEW_EAST), strict=True):
        lane = program.raw[output]
        require(bind.a.clear_rows(program, lambda phase, row: phase == "mv_decide" and set(row[2]) == {lane}) == 1,
                "South row relink layout changed")
        program.linear("mv_decide", {selector: upper % 256 - low % 256}, {output: 1}, low % 256)
        if new_high:
            program.linear("mv_decide", {selector: high_pair[1] - high_pair[0]}, {high: 1}, high_pair[0])
    scan = cpu.extended.SCAN
    cpu.uncapped.remove_destinations(program, "mv_clearance", (scan,))
    program.linear("mv_clearance", {}, {scan: 1}, 2)
    program.step("mv_clearance", {"unit_trial_y": -1}, -15 - row_edge, {scan: 1})
    if AFTER_RELINK_DISPLAY <= display < FAR_ITEM_RELINK_DISPLAY:
        program.step("mv_clearance", {"unit_trial_y": -1}, 17 - row_edge, {scan: -2})


@contextmanager
def capped_movement(cpu, display):
    with combat_discharge_player_stock.movement_scope(cpu, 1024):
        if display == CAPPED:
            yield
            return
        x_min, y_min = (-526, -476) if display <= CLOCK_WRAP_DISPLAY else (-529, -486)
        if display < CLOCK_WRAP_DISPLAY:
            y_min = -472
        box = (x_min * cpu.UNIT, cpu.BOX[1], y_min * cpu.UNIT, cpu.BOX[3])
        certificate = cpu.certificate
        regional = display >= SOUTH_RELINK_DISPLAY
        if display >= SOUTH_DISPLAY:
            bounds = (-536, -529, -518, -495) if display >= LOWER_SOUTH_DISPLAY else (-531, -521, -496, -465)
            if regional:
                bounds = (-541, -534, -556, -517)
            if display >= AFTER_RELINK_DISPLAY:
                bounds = (-544, -534, -583, -517)
            if display >= DEEPER_SOUTH_DISPLAY:
                bounds = (-547, -534, -625, -542)
            if display >= ITEM_SCAN_DISPLAY:
                bounds = (-549, -545, -655, -623)
            if display >= ITEM_RELINK_DISPLAY:
                bounds = (-552, -547, -731, -653)
            if display in combat_route_wall_slide.DISPLAYS:
                bounds = (-553, -549, -825, -805)
            elif display >= FAR_ITEM_RELINK_DISPLAY:
                bounds = (-553, -549, -809, -729)
            box = tuple(word * cpu.UNIT for word in bounds)
            x_min = box[0] // cpu.UNIT
            y_min = box[2] // cpu.UNIT
            certificate = partial(south_certificate, cpu, display)
        select_leaf = cpu.leaf_selection

        def extend_leaf_guard(program):
            select_leaf(program)
            cpu.port.base.replace_step(program, "mv_clearance", {"unit_trial_y": -1, "fraction_y": -1},
                                       459, 1 - y_min, "mv_bad")
            if display >= CLOCK_WRAP_DISPLAY:
                # The MAXRADIUS-expanded northern edge reaches row 14 at y=-472.
                program.step("mv_clearance", {"unit_trial_y": -1}, 473, {cpu.relink.THING_Y: -2})
            else:
                program.step("mv_clearance", {"unit_trial_y": -1}, 473, {"mv_bad": 1})

        def lower_leaf_guard(program):
            phase = "mv_clearance"
            edge = {"unit_trial_y": -1, "fraction_y": -1}
            base = cpu.port.base
            base.replace_step(program, phase, edge, 448, 1 - y_min, "mv_bad")
            if regional:
                base.replace_step(program, phase, edge, 528, 1 - y_min, "mv_bad")
                if display >= ITEM_SCAN_DISPLAY:
                    base.replace_step(program, phase, {"unit_trial_x": -1, "fraction_x": -1}, 545, 1 - x_min, "mv_bad")
                    program.linear(phase, {}, {cpu.SOUTH_LEAF: 1}, 19 if display >= FAR_ITEM_RELINK_DISPLAY else 18)
                    if ITEM_RELINK_DISPLAY <= display < FAR_ITEM_RELINK_DISPLAY:
                        program.step(phase, edge, 672, {cpu.SOUTH_LEAF: 1})
                elif display >= DEEPER_SOUTH_DISPLAY:
                    base.replace_step(program, phase, {"unit_trial_x": -1, "fraction_x": -1}, 545, 548, "mv_bad")
                    program.linear(phase, {}, {cpu.SOUTH_LEAF: 1}, 14)
                    program.step(phase, edge, 592, {cpu.SOUTH_LEAF: -1})
                    program.step(phase, edge, 608, {cpu.SOUTH_LEAF: 5})
                else:
                    program.linear(phase, {}, {cpu.SOUTH_LEAF: 1}, 1)
                    program.step(phase, edge, 528, {cpu.SOUTH_LEAF: 13})
            else:
                program.step(phase, edge, 448, {cpu.SOUTH_LEAF: 2})
                program.step(phase, edge, 512, {cpu.SOUTH_LEAF: -1})
            program.keep("mv_decide", (cpu.SOUTH_LEAF,))
            low = cpu.port.movement.word("out", "subsector")[0]
            program.linear("mv_finish", {cpu.SOUTH_LEAF: -1}, {low: 1})
            if display >= ITEM_RELINK_DISPLAY:
                cpu.uncapped.remove_destinations(program, phase, (cpu.relink.THING_Y,))
                if display >= FAR_ITEM_RELINK_DISPLAY:
                    program.linear(phase, {}, {cpu.relink.THING_Y: 1}, 8)
                    program.step(phase, {"unit_trial_y": -1}, 761, {cpu.relink.THING_Y: 16})
                else:
                    program.linear(phase, {}, {cpu.relink.THING_Y: 1}, 12)
                    program.step(phase, {"unit_trial_y": -1}, 729, {cpu.relink.THING_Y: -4})
            else:
                # Keep bit 0 for row 13, clear row 14, and add row 12 when
                # the 48-unit thing scan reaches below the row-13 boundary.
                program.step(phase, {"unit_trial_y": -1}, 473, {cpu.relink.THING_Y: -2})
                program.step(phase, {"unit_trial_y": -1}, 505, {cpu.relink.THING_Y: 4})
            radius_guard = {"unit_trial_y": -1, "unit_radius": 1}
            radius_limit = 809 if display >= ITEM_RELINK_DISPLAY else (681 if regional else 553)
            if display >= FAR_ITEM_RELINK_DISPLAY:
                radius_limit = 937
            base.replace_step(program, phase, radius_guard, 521, radius_limit, "mv_bad")
            base.replace_step(program, phase, {"unit_thing_y": -1}, 553, 809 if display >= ITEM_SCAN_DISPLAY else 681, "mv_bad")
            if regional:
                base.replace_step(program, phase, radius_guard, 553, radius_limit, "mv_bad")
                program.step(phase, {"unit_trial_x": -1}, 537, {cpu.relink.THING_X: -2})
            if DEEPER_SOUTH_DISPLAY <= display < ITEM_RELINK_DISPLAY:
                program.step(phase, {"unit_trial_y": -1}, 601, {cpu.relink.THING_Y: -1})
            if display >= ITEM_SCAN_DISPLAY:
                if display < ITEM_RELINK_DISPLAY:
                    program.step(phase, {"unit_trial_y": -1}, 633, {cpu.relink.THING_Y: 8})
                base.replace_step(program, phase, {"unit_thing_x": -1}, 489, 617, "mv_bad")

        # The existing certificate checks the enlarged box against the source
        # BSP paths, blockmap cells, and line bounds before the graph compiles.
        select = lower_leaf_guard if display >= LOWER_SOUTH_DISPLAY else extend_leaf_guard
        cells = south_relink_cells(display)
        layout = {"scan": partial(south_relink_scan, cpu, cpu.scan, display), "CELLS": cells} if regional else {}
        with (route_motion_ingress(cpu, display),
              patch.multiple(cpu, BOX=box, leaf_selection=select, certificate=certificate, **layout)):
            yield


@contextmanager
def capped_camera(cpu, ingress, tables, clocks):
    clock = ingress["boundary"]["leveltime"]
    if ingress["epoch"] < CLOCK_WRAP_DISPLAY:
        yield
        return
    extended = cpu.extended
    compiler = cpu.baseline.previous
    _, _, top, _ = extended.source_weapon()
    origins = [extended.coordinates(tables, tic, top) for tic in clocks]
    signed_x = ingress["epoch"] >= ITEM_RELINK_DISPLAY
    origin_lower = -(1 << 24) if signed_x else 0
    require(clock in clocks and clocks.start >> 8 == (clocks.stop - 1) >> 8
            and all(origin_lower <= x < 1 << 24 for x in (ingress["player"]["weapon_x"], *(origin[0] for origin in origins))),
            "Post-wrap camera left its admitted clock or ready weapon X range")
    ready = extended.ready_weapon
    camera_rows = cpu.bind.camera_rows

    def fixed_camera_rows(program):
        with patch.multiple(cpu.bind, CLOCK_FIRST=clocks.start, CLOCK_LAST=clocks.stop - 1):
            return camera_rows(program)

    def fixed_ready(program, tables, departing, incoming, top, coords):
        # Start at the first source orbit row in the admitted clock interval.
        with patch.multiple(extended, LAST_CLOCK=cpu.port.CARRIED, coordinates=lambda *_: origins[0]):
            ready(program, tables, departing, incoming, top, coords)
        if len(origins) > 1:
            low, = cpu.bind.lanes("in", "leveltime", 1)
            limbs = [tuple(byte for value in origin for byte in cpu.port.thrust.word_limbs(value)) for origin in origins]
            for tic, (before, after) in enumerate(zip(limbs, limbs[1:]), clocks.start + 1):
                changes = {name: hi - lo for name, lo, hi in zip(coords, before, after, strict=True) if hi != lo}
                program.step("mv_guard", {low: 1}, tic & 255, changes)
        if signed_x:
            select_weapon_origin_byte(cpu, program, cpu.bind.lanes("in", "weapon_x", 4)[3], coords[3])
        if ingress["epoch"] in combat_route_east_player.WEST_SATURATED:
            select_weapon_origin_byte(cpu, program, cpu.bind.lanes("in", "weapon_y", 4)[0], coords[4])

    with (patch.object(cpu.bind, "camera_rows", fixed_camera_rows),
          patch.object(cpu.port, "camera_clock", lambda *_: None),
          patch.object(extended, "ready_weapon", fixed_ready),
          patch.object(compiler.weapon_origin, "compile_program", compiler.precision_signed.compile_program)):
        yield


def select_weapon_origin_byte(cpu, program, old, ready_origin):
    """Select one source without subtracting the previous byte to reach zero."""
    phase = "mv_move0"
    update = {program.raw[old]: 1 / 128}
    index, = (i for i, phases in program.shared.items() if phase in phases and program.rows[i][2] == update
              and program.rows[i][1] == {program.work[old]: 1})
    gate, up, down = program.rows[index]
    flag = cpu.port.stock.ACT + cpu.bind.stages[phase]
    require(gate[flag] == 256, "Weapon origin copy changed")
    program.rows[index] = {lane: value for lane, value in gate.items() if lane != flag}, up, down
    program.shared[index] = tuple(item for item in program.shared[index] if item != phase)
    subtract = {program.work[old]: -1, program.work[ready_origin]: 1}
    require(cpu.bind.a.clear_rows(program, lambda label, row: label == phase and row[1:] == (subtract, update)) == 1,
            "Weapon origin transition changed")
    cpu.bind.tail.emit_if(program, phase, cpu.extended.READY, False, {old: 1}, {old: 1})
    cpu.bind.tail.emit_if(program, phase, cpu.extended.READY, True, {ready_origin: 1}, {old: 1})


@contextmanager
def capped_profile(cpu, ingress):
    display = ingress["epoch"]
    require(display in CAPPED_ROUTE, "Display is outside the capped route profile")
    tables = cpu.port.base.source_tables()
    tables.states.update(cpu.port.source_program()[1])
    source = cpu.source_move(ingress, FOLLOWUP_COMMAND, tables)
    anchors = tuple(word & ~255 for word in source["thrusts"][-1])
    min_bob = sum((word + 255) ** 2 >> 16 for word in anchors) >> 2
    if display == combat_route_wall_slide.SHORT_DISPLAY:
        with capped_movement(cpu, display), capped_camera(cpu, ingress, tables, range(display - 1, display)):
            yield {"momentum_cell_anchors": anchors, "minimum_unclamped_bob": min_bob, "source_trial": source["trial"],
                   "compiler_anchors": anchors}
        return
    require(all(word < 0 for word in anchors) and min_bob >= 16 * cpu.UNIT,
            "Live momentum cell is outside the saturated camera-bob branch")
    compile_player = cpu.compile_player
    clocks = SOUTH_CLOCKS if display >= SOUTH_DISPLAY else range(display - 1, display)
    momentum_floors = SOUTH_MOMENTUM_FLOORS
    if display >= LOWER_SOUTH_DISPLAY:
        clocks = LOWER_SOUTH_CLOCKS
    if display >= SOUTH_RELINK_DISPLAY:
        clocks = SOUTH_RELINK_CLOCKS
        momentum_floors = ((-4, -1), (-14, -9))
    if display >= AFTER_RELINK_DISPLAY:
        clocks = AFTER_RELINK_CLOCKS
    if display >= DEEPER_SOUTH_DISPLAY:
        clocks = DEEPER_SOUTH_CLOCKS
        momentum_floors = ((-4, -1), (-15, -9))
    if display >= ITEM_SCAN_DISPLAY:
        clocks = ITEM_SCAN_CLOCKS
    if display >= ITEM_RELINK_DISPLAY:
        clocks = ITEM_RELINK_CLOCKS
        momentum_floors = ((-4, -1), (-16, -9))
    if display >= FAR_ITEM_RELINK_DISPLAY:
        clocks = FAR_ITEM_RELINK_CLOCKS
    if display == combat_route_wall_slide.DISPLAY:
        clocks = range(display - 1, display)
        momentum_floors = ((-4, -1), (-17, -9))

    def capped(clock, *_args, **_kwargs):
        with patch.object(cpu, "restrict_clock", lambda *_: None):
            program, wire, tables, plan = compile_player(clocks.start)
        if display >= SOUTH_DISPLAY:
            # Remove the inherited narrow cap guards. The regional bounds
            # guard whole signed units. A Y magnitude of at least eight
            # units alone saturates camera bob, regardless of X fraction.
            with patch.object(cpu.bind, "guard_outside", lambda *_: None):
                cpu.uncapped.admit(program)
            for axis, (lower, upper) in zip("xy", momentum_floors, strict=True):
                cpu.bind.guard_outside(program, "mv_guard", {f"m{axis}2": 1, f"m{axis}3": 256},
                                       lower + 65536, upper + 65536, "mv_bad")
        else:
            with patch.multiple(cpu.uncapped, CLOCK=clock, ANCHORS=anchors):
                cpu.uncapped.admit(program)
        cpu.bind.ticker_chase.relocate(program)
        return program, wire, tables, plan | {"clock": clock, "graph_sha256": cpu.port.graph_hash(program),
                                             "ffn_rows": len(program.labels) - program.labels.count("vacant")}

    with capped_movement(cpu, display), capped_camera(cpu, ingress, tables, clocks), patch.object(cpu, "compile_player", capped):
        proof = {"momentum_cell_anchors": anchors, "minimum_unclamped_bob": min_bob, "source_trial": source["trial"]}
        if display >= SOUTH_DISPLAY:
            proof |= {"clock_window": [clocks.start, clocks.stop - 1], "momentum_floor_bounds": momentum_floors}
        yield proof


def capped_control(cpu, player, ingress, proof, *, command=FOLLOWUP_COMMAND):
    """Keep the command and momentum but move the trial outside the certified box."""
    display = ingress["epoch"]
    saturated = display in EAST_ROUTE and display >= combat_route_east_player.SATURATED_DISPLAYS.start
    axis = 0 if display >= SOUTH_RELINK_DISPLAY and not saturated else 1
    if display == combat_route_east_player.NORTH_DROP:
        axis = 0
    bounds = player.plan["corridor_fx16"]
    upper = display in EAST_ROUTE and display != combat_route_east_player.TURN
    if display >= combat_route_east_player.WEST_TURN:
        upper = proof["source_trial"][axis] > ingress["player"]["xy"[axis]]
    edge = bounds[2 * axis + upper]
    key = "xy"[axis]
    displacement = cpu.UNIT // 2 if ingress["epoch"] >= DEEPER_SOUTH_DISPLAY else cpu.UNIT
    if ingress["epoch"] >= ITEM_RELINK_DISPLAY:
        displacement = 1
    position = {key: edge + (-displacement if upper else displacement)}
    record = ingress["thinkers"]["1"]
    actor = record["state"] | position
    actor["subsector"] = player.tables.world.locate(actor["x"], actor["y"])
    control = ingress | {"player": ingress["player"] | position, "thinkers": ingress["thinkers"] | {
        "1": record | {"state": actor}}}
    source_move = combat_route_east_player.fall_reference if display in combat_route_east_player.NORTH_FALL else None
    trial = (source_move(cpu, control, command, player.tables) if source_move else
             cpu.source_move(control, command, player.tables))["trial"]
    require((trial[axis] > edge if upper else trial[axis] < edge),
            "Spatial control no longer reaches beyond the movement certificate")
    with route_motion_ingress(cpu, ingress["epoch"]):
        emitted = player.evaluate(control, command)["emitted"]
    guards = emitted["guards"]
    require(emitted["terminal"] == "fault" and emitted["packets"] is None and guards["mv_move0"]["mv_bad"] == 0
            and guards["mv_decide"]["mv_bad"] > 0, "Out-of-domain trial did not fault at movement clearance")
    if ingress["epoch"] >= ITEM_SCAN_DISPLAY:
        proof["item_clearance"] = south_item_clearance(cpu, ingress, player.plan)
        key_item = str(SOUTH_ITEM)
        item = ingress["thinkers"][key_item]
        moved = item | {"state": item["state"] | dict(zip("xy", proof["source_trial"], strict=True))}
        overlap = ingress | {"thinkers": ingress["thinkers"] | {key_item: moved}}
        unchanged = encode(overlap)
        try:
            with route_motion_ingress(cpu, ingress["epoch"]):
                player.evaluate(overlap, command)
        except ValueError as error:
            require(str(error) == ITEM_OVERLAP and encode(overlap) == unchanged,
                    "Moved item control did not reject before updating the carry")
        else:
            raise ValueError("Moved item overlapped the route and was admitted")
        proof["item_overlap_control"] = "rejected-before-packing"
    return proof | {"corridor_fx16": player.plan["corridor_fx16"], "thing_cells": player.plan["thing_cells"],
                    "line_cells": player.plan["effects"]["line_cells"], "player_ffn_rows": player.plan["ffn_rows"],
                    "control": {f"ingress_{key}": position[key], "source_trial": trial, "terminal": emitted["terminal"], "guards": guards}}


def verify_capped_player(cpu, player, ingress, movement, *, command=FOLLOWUP_COMMAND):
    if ingress["epoch"] in (*combat_route_lift_player.DISPLAYS, *combat_route_landing_player.DISPLAYS):
        return
    if ingress["epoch"] in combat_route_east_player.NORTH_FALL:
        return combat_route_east_player.verify_fall(cpu, player, ingress, movement, command)
    if flight_display(ingress["epoch"]):
        return combat_route_lift_departure.verify_flight(cpu, player, ingress, movement, command)
    if ingress["epoch"] in (*combat_route_east_player.NORTH_APPROACH, *combat_route_lift_departure.DISPLAYS):
        return cpu.exact(movement["emitted"], cpu.source_move(ingress, command, player.tables))
    if ingress["epoch"] < LOWER_SOUTH_DISPLAY:
        return player.verify(ingress, command, movement)
    effects = movement["effects"]
    require(effects["thing_y_mask"] in (1, 4, 5, 8, 12, 24), "Lower south movement emitted an unknown thing-cell mask")
    engine = cpu.engine

    def check_lower_cells(tables, state, reference):
        trial = engine(tables, state, reference)
        scan_x = [x for index, x in enumerate((14, 15, 16)) if effects["thing_x_mask"] & (1 << index)]
        scan_y = sorted(y for index, y in enumerate((13, 14, 12, 11, 10)) if effects["thing_y_mask"] & (1 << index))
        cells = trial["trial"]["thing_cells"]
        require(list(product(scan_x, scan_y)) == cells, "Decoded south thing cells differ from the source scan")
        # The full ordered scan is checked above. The shared verifier has
        # two northward mask bits and still checks the rest of the packet.
        return trial | {"trial": trial["trial"] | {"thing_cells": [cell for cell in cells if cell[1] >= 13]}}

    narrowed = movement | {"effects": effects | {"thing_y_mask": effects["thing_y_mask"] & 3}}
    cells = tuple(map(tuple, player.plan["effects"]["line_cells"]))
    with patch.multiple(cpu, engine=check_lower_cells, CELLS=cells):
        return player.verify(ingress, command, narrowed)


@contextmanager
def capped_ticker_scope(closure, ingress):
    with combat_sight_stock.eight_apertures():
        if ingress["epoch"] < CLOCK_WRAP_DISPLAY:
            yield
            return
        clock = closure.base.clock
        current = ingress["boundary"]["leveltime"]
        window = SOUTH_CLOCKS if ingress["epoch"] >= SOUTH_DISPLAY else range(current, current + 1)
        if ingress["epoch"] >= LOWER_SOUTH_DISPLAY:
            window = range(1024, 1030)
        if ingress["epoch"] >= SOUTH_RELINK_DISPLAY:
            window = range(1024, 1032)
        if ingress["epoch"] >= AFTER_RELINK_DISPLAY:
            window = range(1032, 1040)
        if ingress["epoch"] >= ITEM_RELINK_DISPLAY:
            window = range(1032, 1056)
        if ingress["epoch"] >= EAST_CLOCK_DISPLAY:
            window = EAST_CLOCKS
        if ingress["epoch"] >= DOOR_DISPLAY:
            window = range(1064, 1080)
        if ingress["epoch"] >= WEST_CLOCK_DISPLAY:
            window = WEST_CLOCKS
        if ingress["epoch"] >= LIFT_DISPLAY:
            window = LIFT_CLOCKS
        if ingress["epoch"] >= LIFT_NEXT_CLOCK_DISPLAY:
            window = LIFT_NEXT_CLOCKS
        if ingress["epoch"] > combat_route_projectile_live.FIRST:
            start = current // 16 * 16
            window = range(start, start + 16)

        def selected_clock(handler):
            def call(*args, **kwargs):
                with patch.multiple(clock, ANIM_START=window.start, ANIM_END=window.stop):
                    return handler(*args, **kwargs)
            return call

        with patch.multiple(clock, build=selected_clock(clock.build), encode=selected_clock(clock.encode)):
            yield


def capped_ticker(closure, ingress, cut, row_pin, kernels, backend, *, door=None, lift=None, crossings=(),
                  xy_pickups=(), spos=None, z_movement=False, xy_movement=True, projectile=None, late_weapon=None):
    require(ingress["epoch"] in CAPPED_ROUTE
            and cut["demo"]["command"] == stock_launcher.command_fields(capped_command(ingress["epoch"]).hex()),
            "Capped route ticker requires the admitted command")
    actor_unchanged = ingress["thinkers"]["1"]["state"]["state"] == cut["thinkers"]["1"]["state"]["state"]
    evidence = {"events": [], "puff_ids": [], "hit_ids": [], "death_entries": []}
    if late_weapon is not None and (discharge := late_weapon["discharge"]) is not None:
        evidence |= {"events": [["FS_RAND", *row] for row in discharge["rng_requests"]],
                     "blood_ids": discharge["blood_ids"], "death_entries": discharge["ordered_state_entries"]}
    guard = combat_discharge_world.require

    def check(condition, message):
        if actor_unchanged and message == "Discharge lost the player actor state entry":
            return
        return guard(condition, message)

    with patch.object(combat_discharge_world, "require", check):
        shape = combat_route_door_live.ticker_shape(ingress, cut) if ingress["epoch"] == DOOR_DISPLAY else ingress
        post, journal = combat_discharge_world.ticker_cut(closure, shape, cut, {"movement_row_sha256": row_pin}, evidence,
            kernels=kernels, backend=backend, door_binding=door, lift=lift, crossings=crossings, xy_pickups=xy_pickups,
            spos=spos, projectile=projectile)
    if z_movement or not xy_movement:
        first = journal["callbacks"][0]
        require(first["actor"] == 1 and first["action"] == "P_XYMovement" and first["epoch"] == ingress["epoch"],
                "Physical player handoff needs the matching precompleted slot")
        journal["callbacks"][:1] = ([first] if xy_movement else []) + ([first | {"action": "P_ZMovement"}] if z_movement else [])
    if late_weapon is not None:
        journal["late_weapon"] = late_weapon
        journal["trace"]["psprite_entries"] = late_weapon["psprite_entries"]
        if ingress["epoch"] == combat_route_landing_player.PAIN:
            require(journal["trace"]["state_entries"][0] == [1, 157], "Impact recovery lost the player's pain state entry")
            journal["callbacks"].insert(0, {"actor": 1, "epoch": ingress["epoch"], "action": "A_Pain",
                                            "source_state": 157, "prior_state": 156})
        if ingress["epoch"] == combat_route_landing_player.STAND:
            require(journal["trace"]["state_entries"][0] == [1, 149], "Impact recovery lost the standing state entry")
    return post, journal


def door_ingress(ingress):
    require(ingress["epoch"] == DOOR_DISPLAY and "next_thinker_id" not in ingress,
            "Initial door command needs the accepted allocation-free route prefix")
    return ingress | {"next_thinker_id": max(map(int, ingress["thinkers"])) + 1}


def lift_ingress(study, door, ingress):
    display = ingress["epoch"]
    if display < combat_route_east_player.NORTH_APPROACH.start:
        return None, ingress
    if display == LIFT_DISPLAY:
        pinned(RESPAWN_PREFIX, RESPAWN_PREFIX_SHA)
        player = ingress["player"]
        require(player["armorpoints"] == player["bonuscount"] == 0
                and "armortype" not in player and "itemcount" not in player,
                "Lift route needs its uncollected inventory prefix")
        ingress = ingress | {"tail_entry": ingress["tail_entry"].copy(),
                             "player": player | {"armortype": 0, "itemcount": 0}}
        combat_route_lift_live.queue_from_prefix(ingress, read(RESPAWN_PREFIX))
    if display >= LIFT_DISPLAY:
        require("item_respawn" in ingress["tail_entry"], "The lift requires the carried item-respawn queue")
    _, pickups, _, _ = combat_route_carry.source_inputs(study)
    return combat_route_lift_live.LiftLive(door, pickups), ingress


def grounded_north(study, lift, ingress, cut, effects, plan):
    output, trial = combat_route_east_player.north_handoff(study, ingress, cut, effects, plan)
    events = lift.cross(output, ingress["thinkers"]["1"]["state"], trial)
    return output, trial, events


def north_publication(study, lift, ingress, cut, effects, plan):
    display = ingress["epoch"]
    if display in combat_route_lift_departure.FLIGHT_DISPLAYS:
        output, trial, pickups, z_movement = combat_route_lift_departure.flight_handoff(lift, ingress, cut, effects, plan)
        crossings = []
    elif profile := lift_player_profile(display):
        output, trial, pickups, z_movement = profile.handoff(lift, ingress, cut, effects, plan)
        crossings = []
    else:
        output, trial, crossings = grounded_north(study, lift, ingress, cut, effects, plan)
        pickups = []
        actor = ingress["thinkers"]["1"]["state"]
        z_movement = actor["z"] != trial["floorz"] or actor["momz"] != 0
    stamps = digest(encode([output["validcount"], *output["line_stamps"]]))
    return output, {"trial": trial, "crossings": crossings, "xy_pickups": pickups, "z_movement": z_movement,
                    "move_stamps_sha256": stamps}


def recovery_publication(lift, ingress, cut, effects, plan):
    output, trial, z_movement = combat_route_landing_player.handoff(lift, ingress, cut, effects, plan)
    stamps = digest(encode([output["validcount"], *output["line_stamps"]]))
    return output, {"trial": trial, "xy_movement": trial is not None, "z_movement": z_movement,
                    "move_stamps_sha256": stamps}


def bind_weapon_inventory(parent, ingress):
    display = ingress["epoch"]
    if display not in combat_route_landing_player.WEAPON_DISPLAYS:
        return ingress
    if display == combat_route_late_shot_transport.FRAMES.start:
        from runtime.combat_attack_tic import INITIAL_WEAPON

        return combat_route_late_shot.carry_inventory(ingress, INITIAL_WEAPON)
    previous = read(parent / "ticker.stock.json")["late_weapon"]["terminal"]
    carried = combat_route_late_shot.weapon_inventory(ingress)
    require(all(carried[key] == previous[key] for key in carried), "Live shell or light carry differs from the stock weapon terminal")
    return ingress


def observer_aliases(parent, display):
    if display <= combat_route_late_shot_transport.DISCHARGE:
        return {}
    comparison = read(parent / "stock.verified.json")["native_comparison"]
    return {int(key): value for key, value in comparison.get("native_observer_aliases", {}).items()}


def late_weapon_publication(ingress, stationary, command, linked, invoke):
    pre = stationary["player"]
    require(all(pre[key] == ingress["player"][key] for key in combat_discharge_player_stock.PSPRITE_FIELDS),
            "Stationary motion altered the separate live weapon state")
    shot = linked.roles["hit"]
    lines = shot.combat["ShotWorld"](stationary).world.lines
    carried = combat_route_late_shot.weapon_inventory(ingress)
    require(combat_route_late_shot.weapon_inventory(stationary) == carried,
            "Stock motion altered live shell or extra light carry")
    cut, terminal, noise = combat_route_late_shot.weapon_cut(stationary, command, shot.source, lines, invoke, **carried)
    discharge = None
    if terminal["discharge"]:
        cut, discharge = combat_route_late_shot.discharge(cut, shot, invoke)
    cut = combat_route_landing_player.complete_weapon_player(cut)
    events = linked.roles["weapon"].events(terminal)
    return cut, {"terminal": terminal, "noise": noise, "discharge": discharge, "events": events,
                 "input": combat_weapon.carried_operands(ingress, command, **carried),
                 "noise_validcount": cut["validcount"] if noise else None,
                 "psprite_entries": [row[1:] for row in events if row[0] == "B4_PSPRITE_ENTRY"]}


def cooldown_publication(closure, stationary, command):
    require(command == bytes(4), "Shotgun cooldown needs an unmodified neutral input")
    source, _, _ = closure.source_inputs()
    cut = stationary | {"player": stationary["player"].copy()}
    inventory = combat_route_late_shot.weapon_inventory(cut)
    fields = (*combat_discharge_player_stock.PSPRITE_FIELDS, "shells", "extralight")
    pre = {name: cut["player"][name] for name in fields}
    events = combat_route_late_shot.neutral_cooldown(cut["player"], source, inventory)
    terminal = {name: cut["player"][name] for name in fields}
    cut = combat_route_landing_player.complete_weapon_player(cut)
    return cut, {"source_cooldown": True, "input": pre, "terminal": terminal, "events": events, "noise": [],
                 "discharge": None, "psprite_entries": [row[1:] for row in events if row[0] == "B4_PSPRITE_ENTRY"]}


def door_pose(ingress, command):
    fields = stock_launcher.command_fields(command.hex())
    require(fields == {"forwardmove": 0, "sidemove": 0, "angleturn": 0, "buttons": 2},
            "The door pre-XY binding needs the stationary-angle Use command")
    return ingress["thinkers"]["1"]["state"], fields["buttons"]


def route_ticker_parts(door, lift=None, projectile=None):
    if door is None:
        return ()
    parts = [part for part in door.ports.parts() if part[0] == combat_route_door_live.DOOR_PORT]
    if lift is not None:
        parts.append(lift.graph.part())
    if projectile is not None:
        parts.extend(projectile.parts())
    return parts


def ticker_circuit_sha256(program):
    return digest(encode({"rows": program.circuit.rows, "wire": program.wire}))


def reuse_south_ticker(closure, program, previous, manifest, display, cell, pin, trace, charge, *, shared=None,
                       door=None, lift=None, projectile=None):
    donor_display = south_model_display(display)
    donor_path = shared if shared is not None else manifest.with_name(f"ticker-{donor_display}.manifest.json")
    previous_graph, _ = combat_discharge_ticker_stock.compile_ticker(closure, previous, stock_sight=True,
        stock_collision=True, stock_chase=True, stock_replan=True, extra_parts=route_ticker_parts(door, lift, projectile))
    circuit = ticker_circuit_sha256(program)
    donor = read(donor_path)
    require(previous["epoch"] == display - 1 and circuit == ticker_circuit_sha256(previous_graph)
            and interactive_ticker.same_wire(previous_graph, donor["model"]), "Lower south ticker circuit changed across displays")
    if shared is not None:
        require(display in (FAR_ITEM_RELINK_DISPLAY, *combat_route_wall_slide.DISPLAYS, combat_route_east_player.TURN)
                and donor["frame"] == ITEM_RELINK_DISPLAY
                and "shared_model_manifest" not in donor, "Expected the original row-11 ticker model publication")
        donor |= {"shared_model_manifest": str(donor_path.resolve()),
                  "shared_model_manifest_sha256": digest(donor_path.read_bytes())}
    else:
        require(south_model_display(previous["epoch"]) == donor["frame"] == donor_display, "Ticker donor belongs to a different region")
    model_display = donor.get("shared_model_display", donor["frame"])
    spec = donor | closure.base.scope(program, pin) | {"frame": display, "shared_model_display": model_display,
        "look_cell": cell, "cpu_ticker_sha256": trace, "cpu_positions": charge, "circuit_sha256": circuit}
    manifest.parent.mkdir(parents=True, exist_ok=True)
    save_exact(manifest, encode(spec))


def prepare_capped(legacy, closure, anchor, parent, assets, reference, study, output, *, shared_language=None, shared_ticker=None):
    ingress, _, basis_files = headless_parent(closure, anchor, parent, study=study)
    ingress = bind_weapon_inventory(parent, ingress)
    display = ingress["epoch"]
    require(display in CAPPED_ROUTE, "Physical parent left the capped route")
    command = capped_command(display)
    source_demo = read(combat_route_carry.FIXTURE)["demo1"]
    source_command = (source_demo["command_packets_hex"][display - DISPLAY] if display < SOURCE_TAIL_FIRST else "00000000")
    require(source_command == command.hex(),
            "Physical parent does not lead to an admitted capped route command")
    output.mkdir(parents=True, exist_ok=False)
    assets.mkdir(parents=True, exist_ok=True)
    door = combat_route_door_live.DoorLive(study) if display >= DOOR_DISPLAY else None
    lift_binding, ingress = lift_ingress(study, door, ingress)
    lift = lift_binding if display >= LIFT_DISPLAY else None
    projectile = (combat_route_projectile_live.Projectile(study, closure)
                  if display >= combat_route_projectile_live.FIRST else None)
    use_binding = None
    player_ingress = ingress
    if display == DOOR_DISPLAY:
        ingress = door_ingress(ingress)
        pose, buttons = door_pose(ingress, command)
        player_ingress, use_binding = combat_route_door_transport.prepare(
            closure, door, ingress, pose, buttons, output, assets / "use.gguf", shared_language)
    elif display == combat_route_east_player.WEST_TURN:
        player_ingress = combat_route_east_player.release_use_latch(ingress, command)
    cpu = closure.player
    is_landing = display in combat_route_landing_player.DISPLAYS
    is_late_shot = display in combat_route_late_shot_transport.FRAMES
    is_cooldown = display in combat_route_landing_player.WEAPON_DISPLAYS and not is_late_shot
    east = display in EAST_ROUTE or display == combat_route_late_slide.DISPLAY or is_landing
    lift_profile = lift_player_profile(display)
    flight = flight_display(display)
    if is_landing:
        profile = combat_route_landing_player.profile
    elif flight:
        profile = combat_route_lift_departure.flight_profile
    elif lift_profile is not None:
        profile = lift_profile.profile
    else:
        profile = combat_route_east_player.profile if east else capped_profile
    with profile(cpu, player_ingress) as proof:
        compiler_anchors = proof.get("compiler_anchors")
        player = cpu.Player(display - 1, compiler_anchors, coasting=compiler_anchors is None)
    retained = {}
    run = cpu.run_player

    def capture(*args, **kwargs):
        retained[kwargs.get("reverse", False)] = kwargs.setdefault("retained", {})
        return run(*args, **kwargs)

    with route_motion_ingress(cpu, display), patch.object(cpu, "run_player", capture):
        movement = player.execute(player_ingress, player.artifact(player_ingress, command))
    require(movement["emitted"]["terminal"] == "tic_start", "Capped command left its admitted movement branch")
    is_slide = display in SLIDE_DISPLAYS
    if not is_slide or display == combat_route_late_slide.DISPLAY:
        verify_capped_player(cpu, player, player_ingress, movement, command=command)
    numeric = cpu.uncapped.numerical_row_sha256(retained[False]["bytes"])
    require(numeric == cpu.uncapped.numerical_row_sha256(retained[True]["bytes"]), "Capped CPU player F16 row differs by accumulation order")
    cut = movement["post"] | {"demo": {k: movement["post"]["demo"][k] for k in ("lump", "offset", "command")}}
    north = landing = None
    if display in NORTH_ROUTE:
        cut, north = north_publication(study, lift_binding, player_ingress, cut, movement["effects"], player.plan)
    if is_landing:
        cut, landing = recovery_publication(lift_binding, player_ingress, cut, movement["effects"], player.plan)
    player_charge = movement["emitted"]["charged_prefix_cold"]
    row_pin = movement["physical_row_sha256"]
    slide_artifacts = {}
    if is_slide:
        program, fraction = combat_route_wall_slide.build(study, closure)
        prefix = cut
        args = (study, ingress, prefix, movement["emitted"], program, fraction)
        evaluate_step = slide_evaluator(display)
        cut, slide_journal, slide_calls = combat_route_wall_slide.calls_for(*args, program.cpu, evaluate_step=evaluate_step)
        require((cut, slide_journal, slide_calls) == combat_route_wall_slide.calls_for(
            *args, partial(program.cpu, reverse=True), evaluate_step=evaluate_step), "Player slide differs by CPU accumulation order")
        controls = (combat_route_late_slide.controls(*args, cut, slide_journal) if display in combat_route_late_slide.DISPLAYS
                    else combat_route_wall_slide.controls(*args, cut, slide_journal))
        slide_charge = sum(call["positions"] for call in slide_calls)
        row_pin = digest(encode(slide_calls[-1]["terminal"]))
        slide_artifacts = {"slide-journal.cpu.json": encode(slide_journal), "slide-ports.cpu.json": encode(slide_calls),
                           "slide-controls.cpu.json": encode(controls)}
    else:
        slide_charge = 0
    if lift_profile is not None or flight or is_landing:
        with route_motion_ingress(cpu, display):
            rejected = player.evaluate(player_ingress, bytes((49, 0, 0, 0)))["emitted"]
        require(rejected["terminal"] == "fault" and rejected["packets"] is None,
                "Post-armor stock player admitted an unsupported command")
        proof |= {"player_ffn_rows": player.plan["ffn_rows"], "changed_command_control": "fault"}
    elif display > CAPPED:
        proof = capped_control(cpu, player, player_ingress, proof, command=command)
    if is_slide:
        slide_model = assets / "slide.gguf"
        slide_shards = slide_model.with_suffix(".shards.json")
        slide_shard_sha = (digest(slide_shards.read_bytes()) if slide_shards.exists()
                           else combat_route_wall_slide.export_model(program, slide_model, shared_language))
        slide_binding = {"model": str(slide_model), "shards_sha256": slide_shard_sha,
                         "wire_sha256": digest(encode(program.wire)), "charged_positions": slide_charge}
    player_donor, player_dir = south_model_display(display), "player"
    if east:
        player_donor = display
        if display in combat_route_east_player.SATURATED_DISPLAYS:
            player_donor = combat_route_east_player.SATURATED_DISPLAYS.start
        elif display in combat_route_east_player.LATE_DISPLAYS:
            player_donor = combat_route_east_player.LATE_DISPLAYS.start
        elif display in combat_route_east_player.WEST_SATURATED:
            player_donor = combat_route_east_player.WEST_SATURATED.start
        elif display in combat_route_east_player.WEST_EXIT:
            player_donor = combat_route_east_player.WEST_EXIT.start
        elif display in combat_route_east_player.NORTH_APPROACH:
            player_donor = combat_route_east_player.NORTH_APPROACH.start
        elif display in combat_route_east_player.NORTH_FALL and display > combat_route_east_player.NORTH_DROP:
            player_donor = combat_route_east_player.NORTH_DROP + 1
        elif display in combat_route_lift_player.FALL:
            player_donor = combat_route_lift_player.FALL.start
        elif display in combat_route_lift_player.GROUND:
            player_donor = combat_route_lift_player.GROUND.start
        elif display in combat_route_lift_departure.DISPLAYS:
            player_donor = combat_route_lift_departure.DISPLAYS.start
        elif flight:
            player_donor = combat_route_lift_departure.flight_layout(display).displays.start
        elif is_landing:
            player_donor = combat_route_landing_player.donor_for(display)
        player_dir = f"player-{player_donor}"
        if player_donor == combat_route_east_player.WEST_SATURATED.start:
            player_dir += "-origin-byte"
    elif display == combat_route_wall_slide.SHORT_DISPLAY:
        player_dir = f"player-{display}"
    player_plan = assets / player_dir / "player-plan.json"
    graph = player.plan["graph_sha256"]

    def check_graph(layout, frame, _branch):
        require(frame == display and layout["graph_sha256"] == graph, "Export changed the capped player layout")

    if shared_language is not None:
        require(shared_language.name == "language-shared.gguf" and assets.is_relative_to(shared_language.parent)
                and shared_language.is_file(), "Capped assets need the shared stock language file under the same model storage")
    if not player_plan.exists():
        with ExitStack() as scopes:
            scopes.enter_context(profile(cpu, player_ingress))
            scopes.enter_context(patch.multiple(interactive_player,
                               profile=lambda *_: (compiler_anchors, compiler_anchors is None), check_graph=check_graph))
            scopes.enter_context(patch.object(stock_launcher, "route_command", return_value=command.hex()))
            if shared_language is not None:
                scopes.enter_context(patch.object(cpu.baseline.previous.weapon_origin, "STORAGE", shared_language.parent))
            interactive_player.export(legacy, cpu, display, player_plan.parent)
    else:
        donor = read(player_plan)
        if donor["first_tic"] != display:
            require(donor["first_tic"] == player_donor
                    and donor["graph_sha256"] == graph, "Player reuse left the certified lower south graph")
            shared_plan = donor | {"first_tic": display, "last_tic": display, "clock": display - 1,
                                  "bob_clock_range": [display - 1, display - 1]}
            player_plan = player_plan.with_name(f"player-plan-{display}.json")
            data = encode(shared_plan)
            if player_plan.exists():
                pinned(player_plan, digest(data))
            else:
                save_exact(player_plan, data)
    artifact = output / "command.json"
    raw = command_document(legacy, ingress, player_plan, command)
    save_exact(artifact, raw)
    _, image = player_inputs(legacy, cpu, player_ingress, player_plan, artifact, digest(raw), command=command, graph=graph)
    save_exact(output / "player.input.bin", image)
    late_binding = late_weapon = None
    ticker_cut = cut
    if is_late_shot:
        linked = combat_route_late_shot_transport.build(study)
        invoke, late_calls = combat_route_late_shot_transport.cpu_backend(linked)
        ticker_cut, late_weapon = late_weapon_publication(ingress, cut, command, linked, invoke)
        shared_model = combat_route_late_shot_transport.export_model(
            linked, assets / "late-shot", shared_language=shared_language)
        late_binding = combat_route_late_shot_transport.export(
            closure, linked, ingress, late_calls, output, shared_language=shared_language, shared_model=shared_model)
    elif is_cooldown:
        ticker_cut, late_weapon = cooldown_publication(closure, cut, command)
    cell = interactive_ticker.player_cell(ticker_cut)
    ticker_manifest = assets / f"ticker/ticker-{display}.manifest.json"
    pin = ingress["provenance"]["source_sha256"]["ticker_publication"]
    spos = None
    if display in combat_route_spos_transport.DISPLAYS:
        attack, attack_program = combat_route_spos_transport.build(study, closure)
        attack_invoke, attack_calls = combat_route_spos_transport.cpu_backend(attack_program)
        spos = attack, attack_invoke
    with capped_ticker_scope(closure, ingress):
        program, kernels = combat_discharge_ticker_stock.compile_ticker(
            closure, ingress, stock_sight=True, stock_collision=True, stock_chase=True, stock_replan=True,
            extra_parts=route_ticker_parts(door, lift, projectile))
        calls = []

        def backend(name, words):
            decoded = program.cpu(name, words)
            require(decoded == program.cpu(name, words, reverse=True), f"Capped ticker CPU packet order differs for {name}")
            calls.append([name, words, decoded])
            return combat_discharge_ticker_stock.packet(closure.base.STOCK.dispatch.stock.HEAD, program.ports[name].output, decoded)

        movement_inputs = {key: north[key] for key in ("crossings", "xy_pickups", "z_movement")} if north else {}
        if display in combat_route_late_slide.DISPLAYS:
            movement_inputs.update(xy_movement=True, z_movement=slide_journal["z_movement"])
        elif landing is not None:
            movement_inputs.update({key: landing[key] for key in ("xy_movement", "z_movement")})
        post, journal = capped_ticker(closure, ingress, ticker_cut, row_pin, kernels, backend, door=door, lift=lift,
                                      spos=spos, projectile=projectile, late_weapon=late_weapon, **movement_inputs)
        charge = sum(len(program.ports[name].stages) for name, _, _ in calls)
        if late_weapon is None:
            journal["trace"]["psprite_entries"] = [[1, 0, cut["player"]["weapon_state"]]] if movement["effects"]["clear_attackdown"] else []
        journal_raw = encode(journal)
        if not ticker_manifest.exists():
            donor_display = south_model_display(display)
            if shared_ticker is not None or (donor_display < display and
                    ticker_manifest.with_name(f"ticker-{donor_display}.manifest.json").is_file()):
                reuse_south_ticker(closure, program, read(basis_files[0]), ticker_manifest, display, cell, pin,
                                   digest(journal_raw), charge, shared=shared_ticker, door=door, lift=lift, projectile=projectile)
            else:
                with ExitStack() as scopes:
                    if shared_language is not None:
                        scopes.enter_context(patch.object(import_module("ticker_late"), "MODEL_STORAGE", shared_language.parent))
                    interactive_ticker.export_qualified(closure, display, ticker_manifest.parent, (program, cell, pin, digest(journal_raw), charge))
        spec = {"candidate_sha256": {"ticker": digest(journal_raw)}, "native_comparison": {"ticker_positions": charge}}
        load_ticker(closure.base, program, ticker_manifest, pin, basis_files, spec, display=display)
    expected = {"pre.json": closure.continuation.encode(ingress), "player.cpu.json": closure.continuation.encode(cut),
                "ticker-post.cpu.json": closure.continuation.encode(post), "ticker.cpu.json": journal_raw, "ticker-ports.cpu.json": encode(calls),
                **slide_artifacts}
    if late_weapon is not None:
        expected["late-player.cpu.json"] = closure.continuation.encode(ticker_cut)
    for name, data in expected.items():
        save_exact(output / name, data)
    native = compare_headless(study, reference, ingress, post, journal,
                              use=read(output / "use-journal.cpu.json") if use_binding is not None else None,
                              north=north, lift=lift_binding, landing=landing, aliases=observer_aliases(parent, display),
                              late_player=ticker_cut if late_weapon is not None else None)
    if is_slide:
        compare_slide = combat_route_late_slide.compare if display in combat_route_late_slide.DISPLAYS else combat_route_wall_slide.compare
        native["player_slide"] = compare_slide(reference, ingress, cut, slide_journal)
    use_charge = use_binding["charged_positions"] if use_binding is not None else 0
    manifest = {"schema": f"e1m4-route-{display}-headless-prepared-v1", "command": command.hex(),
        "parent": str(parent), "parent_stock_sha256": digest((parent / "stock.verified.json").read_bytes()),
        "graph_sha256": graph, "player_numeric_row_sha256": numeric, "player_positions": player_charge + slide_charge + use_charge,
        "ticker_positions": charge, "artifacts_sha256": {name: digest(data) for name, data in expected.items()},
        "command_sha256": digest(raw), "packed_input_sha256": digest(image), "player": str(player_plan),
        "player_sha256": digest(player_plan.read_bytes()), "ticker": str(ticker_manifest), "ticker_sha256": digest(ticker_manifest.read_bytes()),
        "renderer_publication": False, "native_comparison": native}
    if display > CAPPED:
        manifest |= {"display": display, "movement_certificate": proof}
    if is_slide:
        manifest |= {"player_prefix_positions": player_charge, "player_slide": slide_binding}
    if use_binding is not None:
        manifest |= {"player_prefix_positions": player_charge, "player_use": use_binding}
    if display == combat_route_east_player.WEST_TURN:
        manifest["player_ingress_sha256"] = digest(closure.continuation.encode(player_ingress))
    if north is not None:
        manifest["north_movement"] = north
    if landing is not None:
        manifest["landing_movement"] = landing
    if late_binding is not None:
        manifest["late_shot"] = late_binding
    if spos is not None:
        manifest["spos"] = combat_route_spos_transport.export(
            closure, attack_program, ingress, attack_calls, output / "spos", shared_language=shared_language)
    save_exact(output / "prepared.json", encode(manifest))


def run_capped(legacy, closure, anchor, manifest_path, reference, study, output, *, after_ticker=None):
    manifest = read(manifest_path)
    display = manifest.get("display", CAPPED)
    command = capped_command(display)
    require(display in CAPPED_ROUTE and manifest["schema"] == f"e1m4-route-{display}-headless-prepared-v1"
            and manifest["command"] == command.hex(), "Prepared capped route display or command differs")
    parent = Path(manifest["parent"])
    pinned(parent / "stock.verified.json", manifest["parent_stock_sha256"])
    ingress, _, basis_files = headless_parent(closure, anchor, parent, study=study)
    ingress = bind_weapon_inventory(parent, ingress)
    door = combat_route_door_live.DoorLive(study) if display >= DOOR_DISPLAY else None
    lift_binding, ingress = lift_ingress(study, door, ingress)
    lift = lift_binding if display >= LIFT_DISPLAY else None
    projectile = (combat_route_projectile_live.Projectile(study, closure)
                  if display >= combat_route_projectile_live.FIRST else None)
    if display == DOOR_DISPLAY:
        ingress = door_ingress(ingress)
    bundle = manifest_path.parent
    artifacts = {name: pinned(bundle / name, sha) for name, sha in manifest["artifacts_sha256"].items()}
    expected_pre = artifacts["pre.json"]
    require(ingress["epoch"] == display and closure.continuation.encode(ingress) == expected_pre,
            "Capped input does not descend from the same physical ticker")
    player_plan, ticker_manifest = (Path(manifest[k]) for k in ("player", "ticker"))
    for name, path in (("player", player_plan), ("ticker", ticker_manifest)):
        pinned(path, manifest[f"{name}_sha256"])
    artifact = bundle / "command.json"
    use_receipt = None
    player_ingress = ingress
    use_binding = manifest.get("player_use")
    require((display == DOOR_DISPLAY) == (use_binding is not None), "Prepared door command lost its live Use binding")
    if use_binding is not None:
        output.mkdir(parents=True, exist_ok=False)
        pose, buttons = door_pose(ingress, command)
        expected_use = {name: pinned(bundle / name, pin) for name, pin in use_binding["artifacts_sha256"].items()}
        player_ingress, use_receipt = combat_route_door_transport.physical(
            closure, door, ingress, pose, buttons, output, use_binding, expected_use)
    elif display == combat_route_east_player.WEST_TURN:
        player_ingress = combat_route_east_player.release_use_latch(ingress, command)
        require(digest(closure.continuation.encode(player_ingress)) == manifest["player_ingress_sha256"],
                "West turn lost the prepared Use latch transition")
    data, image = player_inputs(legacy, closure.player, player_ingress, player_plan, artifact, manifest["command_sha256"],
                                command=command, graph=manifest["graph_sha256"])
    require(image == pinned(bundle / "player.input.bin", manifest["packed_input_sha256"]), "Prepared capped stock input differs")
    slide_inputs = ((study, manifest["player_slide"], artifacts) if display in SLIDE_DISPLAYS else None)
    north = (study, lift_binding) if display in NORTH_ROUTE else None
    landing = lift_binding if display in combat_route_landing_player.DISPLAYS else None
    ingress, cut, _, player, player_receipt, start, saved = launch_headless_player(
        legacy, closure, player_ingress, expected_pre, data, image, artifact, basis_files, manifest, output,
        slide_inputs=slide_inputs, use_receipt=use_receipt, north=north, landing=landing)
    require(cut["demo"]["command"] == player["packets"]["commands"] == stock_launcher.command_fields(command.hex()),
            "Capped player command differs from the physical publication")
    charge = manifest["ticker_positions"]
    executable, _, capacity = interactive_ticker.compact_transport(closure, charge)
    base, pin = closure.base, ingress["provenance"]["source_sha256"]["ticker_publication"]
    prefix = output / "ticker-stock"
    calls = []
    attack_binding = manifest.get("spos")
    require((display in combat_route_spos_transport.DISPLAYS) == (attack_binding is not None),
            "Prepared hitscan display lost its live companion")
    if attack_binding is not None:
        attack, attack_program = combat_route_spos_transport.build(study, closure)
    late_binding = manifest.get("late_shot")
    require((display in combat_route_late_shot_transport.FRAMES) == (late_binding is not None),
            "Prepared late player lost his weapon companion")
    attack_receipt, late_receipt = {}, {}
    late_weapon = late_cut = None
    with capped_ticker_scope(closure, ingress):
        program, kernels = combat_discharge_ticker_stock.compile_ticker(
            closure, ingress, stock_sight=True, stock_collision=True, stock_chase=True, stock_replan=True,
            extra_parts=route_ticker_parts(door, lift, projectile))
        spec = {"candidate_sha256": {"ticker": digest(artifacts["ticker.cpu.json"])}, "native_comparison": {"ticker_positions": charge}}
        _, _, model, stamps, _ = load_ticker(base, program, ticker_manifest, pin, basis_files, spec, display=display)
        dispatch = base.STOCK.dispatch
        require(all(base.STOCK.stock_models.identity(path) == stamp for path, stamp in stamps.items()), "Capped ticker assets changed")

        def backend(name, words):
            packet, = program.physical(name, [words], engine)
            calls.append([name, words, packet])
            return combat_discharge_ticker_stock.packet(dispatch.stock.HEAD, program.ports[name].output, packet)

        try:
            with (dispatch.range_run.hardware_lock(), patch.object(dispatch, "BUS", executable), ExitStack() as services):
                ticker_cut = cut
                if late_binding is not None:
                    linked = combat_route_late_shot_transport.build(study)
                    with combat_route_late_shot_transport.physical_bus(closure, linked, ingress, late_binding, output) as (invoke, late_receipt):
                        ticker_cut, late_weapon = late_weapon_publication(ingress, cut, command, linked, invoke)
                elif display in combat_route_landing_player.WEAPON_DISPLAYS:
                    ticker_cut, late_weapon = cooldown_publication(closure, cut, command)
                if late_weapon is not None:
                    late_cut = closure.continuation.encode(ticker_cut)
                    require(late_cut == artifacts["late-player.cpu.json"], "Physical late weapon changed the qualified live player cut")
                    save_exact(output / "post-weapon.stock.json", late_cut)
                engine = services.enter_context(dispatch.bus(model, program.circuit, prefix, wave_size=8))
                spos = None
                if attack_binding is not None:
                    invoke, attack_receipt = services.enter_context(
                        combat_route_spos_transport.physical_bus(closure, attack_program, ingress, attack_binding, output))
                    spos = attack, invoke
                movement_inputs = ({key: player["north_movement"][key] for key in ("crossings", "xy_pickups", "z_movement")}
                                   if north else {})
                if display in combat_route_late_slide.DISPLAYS:
                    movement_inputs.update(xy_movement=True, z_movement=read(output / "slide-journal.stock.json")["z_movement"])
                elif landing is not None:
                    movement_inputs.update({key: player["landing_movement"][key] for key in ("xy_movement", "z_movement")})
                post, journal = capped_ticker(closure, ingress, ticker_cut, player["physical_kv_row_sha256"], kernels, backend,
                                              door=door, lift=lift, spos=spos, projectile=projectile,
                                              late_weapon=late_weapon, **movement_inputs)
                snapshot = engine.snapshot()
                positions = engine.positions
        finally:
            print("Stock workers exited.", flush=True)
    elapsed = (perf_counter_ns() - start) / 1e9
    save_exact(output / "ticker.f16.bin", snapshot)
    save_exact(output / "ticker-ports.stock.json", encode(calls))
    bus_bytes = prefix.with_suffix(".bus.json").read_bytes()
    bus = feedback_complete(bus_bytes)
    require(positions == charge == bus["charged_positions"] <= capacity,
            "Capped ticker position ledger or parked text differs")
    require(saved == artifacts["player.cpu.json"] and encode(calls) == artifacts["ticker-ports.cpu.json"]
            and closure.continuation.encode(post) == artifacts["ticker-post.cpu.json"], "Capped physical player or ticker differs from CPU")
    if late_weapon is None:
        journal["trace"]["psprite_entries"] = [[1, 0, cut["player"]["weapon_state"]]] if read(player_receipt)["effects"]["clear_attackdown"] else []
    save_exact(output / "post-ticker.stock.json", closure.continuation.encode(post))
    save_exact(output / "ticker.stock.json", encode(journal))
    total_ticker = positions + attack_receipt.get("charged_positions", 0) + late_receipt.get("charged_positions", 0)
    if after_ticker is not None:
        after_ticker(post, player["charged_positions"], total_ticker)
    native = compare_headless(study, reference, ingress, post, journal,
                              use=read(output / "use-journal.stock.json") if use_receipt is not None else None,
                              north=player.get("north_movement"), lift=lift_binding, landing=player.get("landing_movement"),
                              aliases=observer_aliases(parent, display), late_player=ticker_cut if late_weapon is not None else None)
    if slide_inputs is not None:
        compare_slide = combat_route_late_slide.compare if display in combat_route_late_slide.DISPLAYS else combat_route_wall_slide.compare
        native["player_slide"] = compare_slide(reference, ingress, cut, read(output / "slide-journal.stock.json"))
    require(native == manifest["native_comparison"], "Capped physical native comparison differs from its preflight")
    receipt = {"schema": f"e1m4-route-{display}-headless-stock-v1", "stock_execution_verified": True,
        "renderer_publication": False, "command": command.hex(), "prior_physical_ticker_sha256": pin,
        "prepared_sha256": digest(manifest_path.read_bytes()), "poststate_sha256": digest((output / "post-ticker.stock.json").read_bytes()),
        "player_sha256": digest(player_receipt.read_bytes()), "ticker_sha256": digest((output / "ticker.stock.json").read_bytes()),
        "ticker_f16_sha256": digest(snapshot), "ticker_bus_sha256": digest(bus_bytes), "ticker_positions": total_ticker, "wall_seconds": elapsed,
        "native_comparison": native}
    if display > CAPPED:
        receipt["display"] = display
    if attack_receipt or late_receipt:
        receipt["ticker_base_positions"] = positions
    if attack_receipt:
        receipt["spos_receipt_sha256"] = digest((output / "spos.stock.json").read_bytes())
    if late_receipt:
        receipt["late_shot_receipt_sha256"] = digest((output / combat_route_late_shot_transport.RECEIPT).read_bytes())
    if late_cut is not None:
        receipt["post_weapon_sha256"] = digest(late_cut)
    save_exact(output / "stock.verified.json", encode(receipt))
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "archive", "reference", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-stock", action="store_true")
    mode.add_argument("--run-stock", type=Path, help="Execute player and ticker on the GPU with the prepared manifest")
    mode.add_argument("--verify-stock", type=Path, help="Verify a retained physical launch with the prepared manifest")
    mode.add_argument("--prepare-headless", type=Path, help="Prepare display 1022 from a verified physical 1021 output directory")
    mode.add_argument("--prepare-capped", type=Path, help="Prepare the next capped display from its verified physical output directory")
    mode.add_argument("--run-headless", type=Path, help="Execute the prepared headless player and ticker on the GPU")
    parser.add_argument("--cpu", type=Path)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--shared-language", type=Path, help="Reuse a pinned language shard on the capped model storage volume")
    parser.add_argument("--shared-ticker", type=Path, help="Reuse the original ticker manifest across the next player region")
    args = parser.parse_args()
    prepares_from_cpu = args.prepare_stock or args.prepare_headless is not None
    prepares = prepares_from_cpu or args.prepare_capped is not None
    if prepares_from_cpu != (args.cpu is not None) or prepares != (args.models is not None):
        parser.error("Preparation requires --models and, for the first two displays, --cpu")
    if (args.shared_language is not None or args.shared_ticker is not None) and args.prepare_capped is None:
        parser.error("Shared assets apply to capped preparation")
    platform.uname()
    if args.run_stock is None and args.run_headless is None:
        sys.addaudithook(interactive_ticker.forbid_processes if prepares else cpu_only)
    legacy, _ = interactive_player.load_research(args.study, args.archive, compiler=True)
    closure = interactive_ticker.research(args.study, args.archive)
    ingress, _ = stock_launcher.read_anchor(stock_launcher.ROOT)
    source_demo = read(combat_route_carry.FIXTURE)["demo1"]
    require(source_demo["first_display"] == DISPLAY and source_demo["command_packets_hex"][0] == COMMAND.hex(),
            "Canonical first command differs")
    if args.prepare_headless:
        require(source_demo["command_packets_hex"][1] == FOLLOWUP_COMMAND.hex(), "Canonical follow-up command differs")
        prepare_headless(legacy, closure, ingress, args.prepare_headless.resolve(), args.cpu.resolve(), args.models.resolve(),
                         args.output.resolve())
        return
    if args.prepare_capped:
        prepare_capped(legacy, closure, ingress, args.prepare_capped.resolve(), args.models.resolve(), args.reference, args.study,
                       args.output.resolve(), shared_language=args.shared_language.resolve() if args.shared_language else None,
                       shared_ticker=args.shared_ticker.resolve() if args.shared_ticker else None)
        return
    if args.run_headless:
        run_headless(legacy, closure, ingress, args.run_headless.resolve(), args.reference, args.study, args.output.resolve())
        return
    basis, pin, files = interactive_ticker.physical_parent(ingress, closure.continuation.encode(ingress),
                                                           args.archive / "frame-1020-integrated-reciprocal", closure)
    if args.prepare_stock:
        prepare_stock(legacy, closure, ingress, basis, pin, files, args.cpu.resolve(), args.models.resolve(), args.output.resolve())
        return
    if args.run_stock:
        run_stock(legacy, closure, ingress, basis, pin, files, args.run_stock.resolve(), args.reference, args.study, args.output.resolve())
        return
    if args.verify_stock:
        verify_stock(closure, ingress, args.verify_stock.resolve(), args.reference, args.study, args.output.resolve())
        return
    player, numeric_pin = combat_discharge_player_stock.motion_replay(closure.player, ingress, COMMAND)
    cut, post, ticker, first = ticker_candidate(closure, ingress, player, basis)
    args.output.mkdir(parents=True, exist_ok=False)
    candidates = {"pre": ingress, "player": cut, "post": post, "ticker": ticker, "first-actor": first}
    pins = {}
    for name, candidate in candidates.items():
        data = closure.continuation.encode(candidate)
        save_exact(args.output / f"{DISPLAY}-{name}.cpu.json", data)
        pins[name] = digest(data)
    native = compare(args.study, args.reference, args.output, ingress, cut, first, ticker)
    report = {"schema": "e1m4-route-first-actor-cpu-v1", "display": DISPLAY, "command": COMMAND.hex(),
              "checkpoint_basis_sha256": pin, "cpu_player_packet_sha256": numeric_pin, "candidate_sha256": pins,
              "player_graph_sha256": combat_discharge_player_stock.GRAPH_PINS[DISPLAY],
              "player_positions": player["emitted"]["charged_prefix_cold"], "first_chase_ports": [r["port"] for r in first["requests"]],
              "cpu_both_accumulation_orders_exact": True, "native_comparison": native, "stock_execution_verified": False,
              "scope": "Stock-layout CPU player and full ticker. Host marshals geometry, thinker dispatch, and linked records. "
                       "The imp's ordered collision walk is independently computed from the causal candidate cut."}
    save_exact(args.output / "verified.json", encode(report))


if __name__ == "__main__":
    main()
