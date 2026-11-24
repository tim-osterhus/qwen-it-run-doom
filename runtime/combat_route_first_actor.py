"""Qualify the 1021 E1M4 route player, ticker, and first imp chase."""

import argparse
from contextlib import contextmanager
from copy import deepcopy
from importlib import import_module
from pathlib import Path
import platform
import sys
from time import perf_counter_ns
from unittest.mock import patch

from runtime import combat_discharge_player_stock, combat_discharge_ticker_stock, combat_discharge_world
from runtime import combat_route_ancestry, combat_route_carry, combat_route_projectile, combat_sight_stock
from runtime import interactive_player, interactive_ticker, navigation_native, stock_launcher
from runtime.stock_session import digest, encode, read, require, save_exact
from stock_draw.qualify import cpu_only


DISPLAY = 1021
IMP = 29
COMMAND = bytes.fromhex("00001900")
FOLLOWUP = 1022
FOLLOWUP_COMMAND = bytes.fromhex("32000000")
CAPPED = 1023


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


@contextmanager
def player_scope(legacy, cpu, display=DISPLAY):
    width = display - legacy.CARRIED
    with (patch.object(legacy, "WINDOW", width), patch.object(cpu.port, "WINDOW", width),
          combat_discharge_player_stock.motion_ingress(cpu)):
        yield


def player_inputs(legacy, cpu, ingress, plan_path, artifact_path, artifact_sha, *, command=COMMAND, graph=None):
    display = ingress["epoch"]
    graph = graph or combat_discharge_player_stock.GRAPH_PINS[display]
    with (patch.dict(combat_discharge_player_stock.MOTION_COMMANDS, {display: (command,)}),
          patch.dict(combat_discharge_player_stock.GRAPH_PINS, {display: graph})):
        data = combat_discharge_player_stock.prepare(legacy, plan_path, display)
    wire, tables, plan = (data[k] for k in ("wire", "tables", "plan"))
    require(combat_discharge_player_stock.motion_state(ingress, plan) == ingress,
            "Route player no longer starts in the ready weapon state")
    with player_scope(legacy, cpu, display):
        binding = legacy.bind_artifact(artifact_path, artifact_sha, plan_path, plan_path, tables,
                                       component_schema=plan["schema"])
        image = legacy.pack(wire, legacy.operand(wire, ingress, tables, plan, binding), tables)
    require(interactive_player.packed_command(wire, image) == command, "Stock player packed a different command")
    return data, image


def load_ticker(base, program, manifest, pin, basis_files, cpu, *, display=DISPLAY):
    spec = read(manifest)
    logical = manifest.with_name(f"ticker-{display}.gguf")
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
    assets = (manifest, shard_path, *basis_files, *(Path(shard[k]["path"]) for k in ("primary", "language")))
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


def headless_parent(closure, anchor, parent):
    proof = read(parent / "stock.verified.json")
    if proof["schema"] == "e1m4-route-1021-stock-v1":
        frame, command = DISPLAY, COMMAND
        pre_pin = stock_launcher.ANCHOR_PINS[stock_launcher.CARRY]
        require(proof["runtime_revision"] == stock_launcher.REVISION, "Physical ticker used a different stock runtime")
    else:
        require(proof["schema"] == "e1m4-route-1022-headless-stock-v1" and proof["renderer_publication"] is False,
                "Expected the verified headless ticker for 1022")
        frame, command = FOLLOWUP, FOLLOWUP_COMMAND
        pre_pin = proof["headless_pre_sha256"]
    require(proof["stock_execution_verified"] and proof["command"] == command.hex(), "Headless continuation needs verified stock route state")
    pre, post, receipt = (parent / name for name in ("pre.json", "post-ticker.stock.json", "ticker.stock.json"))
    pinned(pre, pre_pin)
    pinned(post, proof["poststate_sha256"])
    pinned(receipt, proof["ticker_sha256"])
    ticker = closure.continuation.verify_ticker_receipt(pre, post, receipt, frame)
    basis = read(post)
    previous = anchor if frame == DISPLAY else read(pre)
    with patch.object(closure.continuation, "FRAMES", (frame,)):
        closure.continuation.verify_ticker(previous, basis, effective_command=stock_launcher.command_fields(command.hex()),
                                          physical_face=ticker["journals"]["tail"]["face"])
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
    if manifest["schema"] == "e1m4-route-1023-headless-prepared-v1":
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


def launch_headless_player(legacy, closure, ingress, expected_pre, data, image, artifact, basis_files, manifest, output):
    display = ingress["epoch"]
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
    argv = (legacy.EXE, "--run", legacy.stock.RUNTIME, data["primary"], "cuda-fa", prefix,
            data["wire"]["draft_count"], 0, "-", input_path)
    start = perf_counter_ns()
    with legacy.hardware_lock():
        legacy.stock.arm(prefix, argv, pins)
    events = legacy.events(prefix)
    player, row = legacy.decode_player(prefix, events, data["wire"])
    parked = legacy.event(events, "text_after_tic")
    numeric = closure.player.uncapped.numerical_row_sha256(row)
    require(parked["parked_text"] == legacy.event(events, "config")["parked_text"]
            and player["charged_positions"] == parked["charged_positions"] == manifest["player_positions"]
            and numeric == manifest["player_numeric_row_sha256"], "Headless physical player row or parked text differs")
    effects = legacy.read_effects(row, data["plan"])
    cut = legacy.scatter(ingress, player, effects, data["plan"])
    save_exact(output / player["physical_kv_row"], row)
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


def compare_headless(study, reference, ingress, post, status):
    display = ingress["epoch"]
    trace_pin = read(combat_route_carry.FIXTURE)["continuous_capture"]["logs"]["trace"]["sha256"]
    pinned(reference, trace_pin)
    rows = next(rows for frame, rows in combat_route_ancestry.trace_blocks(reference, display) if frame == display)
    check = navigation_native._oracle(study)
    oracle = check.native
    tables = oracle.oracle.TIC["parse_tables"](rows, check.window.load_rom())
    oracle.compare_snapshot(ingress, rows, "tick-before", tables)
    oracle.compare_snapshot(post, rows, "tick-after", tables)
    oracle.compare_demo(post, rows, "tick-after", display)
    oracle.compare_view(post, rows)
    stop = next(i for i, event in enumerate(rows) if event[:2] == ["FS_RNG", "tick-after"])
    native_rng = oracle.compare_rng(ingress, post, rows[:stop], tables)
    expected_rng = [list(map(int, row[1:4] + row[-1:])) for row in rows[:stop] if row[0] == "FS_RAND"]
    require(status["trace"]["rng_events"] == expected_rng, "Headless stock RNG order differs from native")
    return {"trace_sha256": trace_pin, "rng_draws": native_rng, **check.compare_order(
        status, rows, check.source_action_names(), display, status["trace"]["psprite_entries"])}


@contextmanager
def capped_profile(cpu, ingress):
    require(ingress["epoch"] == CAPPED, "Capped route profile expects display 1023")
    source = cpu.source_move(ingress, FOLLOWUP_COMMAND, cpu.port.base.source_tables())
    anchors = tuple(word & ~255 for word in source["thrusts"][-1])
    require(all(word < 0 for word in anchors) and (sum((word + 255) ** 2 >> 16 for word in anchors) >> 2) >= 16 * cpu.UNIT,
            "Live momentum cell is outside the saturated camera-bob branch")
    compile_player = cpu.compile_player

    def capped(clock, *_args, **_kwargs):
        with patch.object(cpu, "restrict_clock", lambda *_: None):
            program, wire, tables, plan = compile_player(clock)
        with patch.multiple(cpu.uncapped, CLOCK=clock, ANCHORS=anchors):
            cpu.uncapped.admit(program)
        cpu.bind.ticker_chase.relocate(program)
        return program, wire, tables, plan | {"graph_sha256": cpu.port.graph_hash(program),
                                             "ffn_rows": len(program.labels) - program.labels.count("vacant")}

    with combat_discharge_player_stock.movement_scope(cpu, 1024), patch.object(cpu, "compile_player", capped):
        yield


def capped_ticker(closure, ingress, cut, row_pin, kernels, backend):
    require(ingress["epoch"] == CAPPED and cut["demo"]["command"] == stock_launcher.command_fields(FOLLOWUP_COMMAND.hex())
            and ingress["thinkers"]["1"]["state"]["state"] == cut["thinkers"]["1"]["state"]["state"],
            "Capped route ticker requires the tested no-discharge movement")
    unchanged = {"events": [], "puff_ids": [], "hit_ids": [], "death_entries": []}
    guard = combat_discharge_world.require

    def check(condition, message):
        if message == "Discharge lost the player actor state entry":
            return
        return guard(condition, message)

    with patch.object(combat_discharge_world, "require", check):
        return combat_discharge_world.ticker_cut(closure, ingress, cut, {"movement_row_sha256": row_pin}, unchanged,
                                                kernels=kernels, backend=backend)


def prepare_capped(legacy, closure, anchor, parent, assets, reference, study, output):
    ingress, _, basis_files = headless_parent(closure, anchor, parent)
    cpu = closure.player
    with capped_profile(cpu, ingress):
        player = cpu.Player(CAPPED - 1)
    retained = {}
    run = cpu.run_player

    def capture(*args, **kwargs):
        retained[kwargs.get("reverse", False)] = kwargs.setdefault("retained", {})
        return run(*args, **kwargs)

    with combat_discharge_player_stock.motion_ingress(cpu), patch.object(cpu, "run_player", capture):
        movement = player.execute(ingress, player.artifact(ingress, FOLLOWUP_COMMAND))
    player.verify(ingress, FOLLOWUP_COMMAND, movement)
    numeric = cpu.uncapped.numerical_row_sha256(retained[False]["bytes"])
    require(numeric == cpu.uncapped.numerical_row_sha256(retained[True]["bytes"]), "Capped CPU player F16 row differs by accumulation order")
    cut = movement["post"] | {"demo": {k: movement["post"]["demo"][k] for k in ("lump", "offset", "command")}}
    output.mkdir(parents=True, exist_ok=False)
    assets.mkdir(parents=True, exist_ok=True)
    player_plan = assets / "player/player-plan.json"
    graph = player.plan["graph_sha256"]

    def check_graph(layout, frame, _branch):
        require(frame == CAPPED and layout["graph_sha256"] == graph, "Export changed the capped player layout")

    if not player_plan.exists():
        with (capped_profile(cpu, ingress), patch.object(interactive_player, "profile", return_value=(None, True)),
              patch.object(interactive_player, "check_graph", check_graph),
              patch.object(stock_launcher, "route_command", return_value=FOLLOWUP_COMMAND.hex())):
            interactive_player.export(legacy, cpu, CAPPED, player_plan.parent)
    artifact = output / "command.json"
    raw = encode({"schema": import_module("command_port").COMMAND_SCHEMA, "stock_plan_sha256": digest(player_plan.read_bytes()),
                  "carried_frame": legacy.CARRIED, "tic": CAPPED, "original_hex": ingress["demo"]["bytes"],
                  "replacement_hex": FOLLOWUP_COMMAND.hex()})
    save_exact(artifact, raw)
    _, image = player_inputs(legacy, cpu, ingress, player_plan, artifact, digest(raw), command=FOLLOWUP_COMMAND, graph=graph)
    save_exact(output / "player.input.bin", image)
    cell = interactive_ticker.player_cell(cut)
    ticker_manifest = assets / f"ticker/ticker-{CAPPED}.manifest.json"
    pin = ingress["provenance"]["source_sha256"]["ticker_publication"]
    with combat_sight_stock.eight_apertures():
        program, kernels = combat_discharge_ticker_stock.compile_ticker(closure, ingress, stock_sight=True, stock_collision=True,
                                                                       stock_chase=True, stock_replan=True)
        calls = []

        def backend(name, words):
            decoded = program.cpu(name, words)
            require(decoded == program.cpu(name, words, reverse=True), f"Capped ticker CPU packet order differs for {name}")
            calls.append([name, words, decoded])
            return combat_discharge_ticker_stock.packet(closure.base.STOCK.dispatch.stock.HEAD, program.ports[name].output, decoded)

        post, journal = capped_ticker(closure, ingress, cut, movement["physical_row_sha256"], kernels, backend)
        charge = sum(len(program.ports[name].stages) for name, _, _ in calls)
        journal["trace"]["psprite_entries"] = [[1, 0, cut["player"]["weapon_state"]]] if movement["effects"]["clear_attackdown"] else []
        native = compare_headless(study, reference, ingress, post, journal)
        journal_raw = encode(journal)
        if not ticker_manifest.exists():
            interactive_ticker.export_qualified(closure, CAPPED, ticker_manifest.parent, (program, cell, pin, digest(journal_raw), charge))
        spec = {"candidate_sha256": {"ticker": digest(journal_raw)}, "native_comparison": {"ticker_positions": charge}}
        load_ticker(closure.base, program, ticker_manifest, pin, basis_files, spec, display=CAPPED)
    expected = {"pre.json": closure.continuation.encode(ingress), "player.cpu.json": closure.continuation.encode(cut),
                "ticker-post.cpu.json": closure.continuation.encode(post), "ticker.cpu.json": journal_raw, "ticker-ports.cpu.json": encode(calls)}
    for name, data in expected.items():
        save_exact(output / name, data)
    save_exact(output / "prepared.json", encode({"schema": "e1m4-route-1023-headless-prepared-v1", "command": FOLLOWUP_COMMAND.hex(),
        "parent": str(parent), "parent_stock_sha256": digest((parent / "stock.verified.json").read_bytes()),
        "graph_sha256": graph, "player_numeric_row_sha256": numeric, "player_positions": movement["emitted"]["charged_prefix_cold"],
        "ticker_positions": charge, "artifacts_sha256": {name: digest(data) for name, data in expected.items()},
        "command_sha256": digest(raw), "packed_input_sha256": digest(image), "player": str(player_plan),
        "player_sha256": digest(player_plan.read_bytes()), "ticker": str(ticker_manifest), "ticker_sha256": digest(ticker_manifest.read_bytes()),
        "renderer_publication": False, "native_comparison": native}))


def run_capped(legacy, closure, anchor, manifest_path, reference, study, output):
    manifest = read(manifest_path)
    require(manifest["command"] == FOLLOWUP_COMMAND.hex(), "Prepared capped command differs")
    parent = Path(manifest["parent"])
    pinned(parent / "stock.verified.json", manifest["parent_stock_sha256"])
    ingress, _, basis_files = headless_parent(closure, anchor, parent)
    bundle = manifest_path.parent
    artifacts = {name: pinned(bundle / name, sha) for name, sha in manifest["artifacts_sha256"].items()}
    expected_pre = artifacts["pre.json"]
    require(ingress["epoch"] == CAPPED and closure.continuation.encode(ingress) == expected_pre,
            "Capped input does not descend from the same physical ticker")
    player_plan, ticker_manifest = (Path(manifest[k]) for k in ("player", "ticker"))
    for name, path in (("player", player_plan), ("ticker", ticker_manifest)):
        pinned(path, manifest[f"{name}_sha256"])
    artifact = bundle / "command.json"
    data, image = player_inputs(legacy, closure.player, ingress, player_plan, artifact, manifest["command_sha256"],
                                command=FOLLOWUP_COMMAND, graph=manifest["graph_sha256"])
    require(image == pinned(bundle / "player.input.bin", manifest["packed_input_sha256"]), "Prepared capped stock input differs")
    ingress, cut, _, player, player_receipt, start, saved = launch_headless_player(
        legacy, closure, ingress, expected_pre, data, image, artifact, basis_files, manifest, output)
    require(cut["demo"]["command"] == player["packets"]["commands"] == stock_launcher.command_fields(FOLLOWUP_COMMAND.hex()),
            "Capped player command differs from the physical publication")
    charge = manifest["ticker_positions"]
    executable, _, capacity = interactive_ticker.compact_transport(closure, charge)
    base, pin = closure.base, ingress["provenance"]["source_sha256"]["ticker_publication"]
    prefix = output / "ticker-stock"
    calls = []
    with combat_sight_stock.eight_apertures():
        program, kernels = combat_discharge_ticker_stock.compile_ticker(closure, ingress, stock_sight=True, stock_collision=True,
                                                                       stock_chase=True, stock_replan=True)
        spec = {"candidate_sha256": {"ticker": digest(artifacts["ticker.cpu.json"])}, "native_comparison": {"ticker_positions": charge}}
        _, _, model, stamps, _ = load_ticker(base, program, ticker_manifest, pin, basis_files, spec, display=CAPPED)
        dispatch = base.STOCK.dispatch
        require(all(base.STOCK.stock_models.identity(path) == stamp for path, stamp in stamps.items()), "Capped ticker assets changed")

        def backend(name, words):
            packet, = program.physical(name, [words], engine)
            calls.append([name, words, packet])
            return combat_discharge_ticker_stock.packet(dispatch.stock.HEAD, program.ports[name].output, packet)

        try:
            with (dispatch.range_run.hardware_lock(), patch.object(dispatch, "BUS", executable),
                  dispatch.bus(model, program.circuit, prefix, wave_size=8) as engine):
                post, journal = capped_ticker(closure, ingress, cut, player["physical_kv_row_sha256"], kernels, backend)
                snapshot = engine.snapshot()
                positions = engine.positions
        finally:
            print("Stock workers exited.", flush=True)
    elapsed = (perf_counter_ns() - start) / 1e9
    save_exact(output / "ticker.f16.bin", snapshot)
    save_exact(output / "ticker-ports.stock.json", encode(calls))
    bus = dispatch.receipt(prefix.with_suffix(".bus.json"))
    require(positions == charge == bus["complete"]["charged_positions"] <= capacity and bus["complete"]["parked_text_unchanged"],
            "Capped ticker position ledger or parked text differs")
    require(saved == artifacts["player.cpu.json"] and encode(calls) == artifacts["ticker-ports.cpu.json"]
            and closure.continuation.encode(post) == artifacts["ticker-post.cpu.json"], "Capped physical player or ticker differs from CPU")
    journal["trace"]["psprite_entries"] = [[1, 0, cut["player"]["weapon_state"]]] if read(player_receipt)["effects"]["clear_attackdown"] else []
    native = compare_headless(study, reference, ingress, post, journal)
    require(native == manifest["native_comparison"], "Capped physical native comparison differs from its preflight")
    save_exact(output / "post-ticker.stock.json", closure.continuation.encode(post))
    save_exact(output / "ticker.stock.json", encode(journal))
    save_exact(output / "stock.verified.json", encode({"schema": "e1m4-route-1023-headless-stock-v1", "stock_execution_verified": True,
        "renderer_publication": False, "command": FOLLOWUP_COMMAND.hex(), "prior_physical_ticker_sha256": pin,
        "prepared_sha256": digest(manifest_path.read_bytes()), "poststate_sha256": digest((output / "post-ticker.stock.json").read_bytes()),
        "player_sha256": digest(player_receipt.read_bytes()), "ticker_sha256": digest((output / "ticker.stock.json").read_bytes()),
        "ticker_f16_sha256": digest(snapshot), "ticker_positions": positions, "wall_seconds": elapsed,
        "native_comparison": native}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "archive", "reference", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-stock", action="store_true")
    mode.add_argument("--run-stock", type=Path, help="Execute player and ticker on the GPU with the prepared manifest")
    mode.add_argument("--verify-stock", type=Path, help="Verify a retained physical launch with the prepared manifest")
    mode.add_argument("--prepare-headless", type=Path, help="Prepare display 1022 from a verified physical 1021 output directory")
    mode.add_argument("--prepare-capped", type=Path, help="Prepare display 1023 from a verified physical 1022 output directory")
    mode.add_argument("--run-headless", type=Path, help="Execute the prepared display 1022 headless player and ticker on the GPU")
    parser.add_argument("--cpu", type=Path)
    parser.add_argument("--models", type=Path)
    args = parser.parse_args()
    prepares_from_cpu = args.prepare_stock or args.prepare_headless is not None
    prepares = prepares_from_cpu or args.prepare_capped is not None
    if prepares_from_cpu != (args.cpu is not None) or prepares != (args.models is not None):
        parser.error("Preparation requires --models and, for the first two displays, --cpu")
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
        require(source_demo["command_packets_hex"][2] == FOLLOWUP_COMMAND.hex(), "Canonical capped command differs")
        prepare_capped(legacy, closure, ingress, args.prepare_capped.resolve(), args.models.resolve(), args.reference, args.study,
                       args.output.resolve())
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
