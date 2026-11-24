"""Carry the first E1M4 shotgun trigger to its first discharge on CPU."""

import argparse
from contextlib import contextmanager
from dataclasses import replace
from importlib import import_module
import json
import os
from pathlib import Path
import platform
import sys
from unittest.mock import patch

from runtime import combat_attack_tic as trigger, combat_discharge_player_stock as movement_stock
from runtime import combat_weapon, interactive_player, interactive_ticker
from runtime import navigation_native, stock_launcher
from runtime.stock_session import digest, encode, read, require, save_exact
from stock_draw.qualify import cpu_only


ROUTES = {"attack": "00000001", "yaw-attack": "0000ed01"}
COAST = bytes(4)
CARRY_FRAMES = (1021, 1022, 1023)
DISCHARGE_FRAME = 1024
NATIVE_DIRECTORIES = {"attack": "shoot", "yaw-attack": "shoot-yaw"}


def publish(path, data):
    raw = encode(data)
    save_exact(path, raw)
    return digest(raw)


def world_projection(state):
    # The existing native world snapshot compares its original player schema.
    return state | {"player": {key: value for key, value in state["player"].items()
                               if key not in ("shells", "extralight")}}


def movement_graph(closure, source, pre, actor_state):
    anchors = tuple(pre["player"][axis] & ~255 for axis in ("momx", "momy"))
    cpu = closure.player
    with movement_stock.movement_scope(cpu, pre["epoch"]):
        movement = cpu.Player(pre["boundary"]["leveltime"], anchors, coasting=True)
    require(movement.plan["graph_sha256"] == movement_stock.GRAPH_PINS[pre["epoch"]],
            "The carried momentum does not select the shared movement graph")
    sprite, frame, *_ = source.state(actor_state)
    movement.plan["effects"]["running_states"][str(actor_state)] = {"sprite": sprite, "frame": frame}
    return movement


def weapon_phase(pre, command, graph):
    player = pre["player"]
    operands = combat_weapon.carried_operands(pre, command, shells=player["shells"], extralight=player["extralight"])
    packet = graph.packet(operands)
    require(packet.tobytes() == graph.packet(operands, reverse=True).tobytes(), "Weapon terminal is order dependent")
    return operands, graph.decode(packet), digest(packet.tobytes())


def coast_player(closure, pre, graph, movement):
    operands, terminal, pin = weapon_phase(pre, COAST, graph)
    require(not any(terminal[key] for key in ("noise_alert", "discharge", "ready_bob"))
            and all(operands[key] == terminal[key] for key in ("actor_state", "actor_tics")),
            "Windup continuation changed actor state or requested work")
    player = pre["player"]
    fields = ("attackdown", "weapon_state", "weapon_tics", "flash_tics", "shells", "extralight")
    updated = {key: terminal[key] for key in fields} | {"flash_state": terminal["flash_state_plus_1"] - 1}
    updated |= {key: player[key] for key in ("weapon_x", "weapon_y", "flash_x", "flash_y")}

    # The navigation graph's camera packet includes a coupled ready-bob path.
    # Supply its ready input, and retain psprite origins and time from the weapon graph.
    motion_state = movement_stock.motion_state(pre, movement.plan)
    with movement_stock.motion_ingress(closure.player):
        movement_result = movement.evaluate(motion_state, COAST)
    require(movement_result["emitted"]["terminal"] == "tic_start", "Coasting movement left its admitted domain")
    movement.verify(motion_state, COAST, movement_result)
    cut = movement_result["post"]
    cut["demo"] = {key: cut["demo"][key] for key in ("lump", "offset", "command")}
    cut["player"].update(updated)
    return cut, {"weapon_terminal": terminal, "weapon_packet_sha256": pin, "weapon_phase_events": graph.events(terminal),
                 "weapon_positions": graph.abi()["positions"], "sound_visits": [],
                 "movement_graph_sha256": movement.plan["graph_sha256"],
                 "movement_row_sha256": movement_result["physical_row_sha256"],
                 "movement_positions": movement_result["emitted"]["charged_prefix_cold"],
                 "movement_validcount": [pre["validcount"], cut["validcount"]]}


@contextmanager
def windup_ticker_scope(closure, cut):
    frame = cut["epoch"]
    require(frame in CARRY_FRAMES, "The carry ends before the first discharge")
    if frame != 1023:
        yield
        return
    sight = closure.sight
    x, y = interactive_ticker.player_cell(cut)
    cell = (x, x, y, y)
    cases = ((34, 328, cell, "clipped slope"), (35, 417, cell, "clipped slope"))

    class WindupTicker(closure.Candidate):
        def look_circuit(self, basis):
            with patch.object(sight, "CASES", cases):
                self.apertures = sight.certify(self.look_basis, self.source, self.lumps)
            frozen = closure.base.frozen
            for actor, proof in self.apertures.items():
                self.atlas.tiles.setdefault(actor, []).insert(0, proof.tile)

            def emit(circuit, marker):
                frozen.witness_rows(circuit, marker)
                sight.emit_clipped(circuit)

            with patch.multiple(frozen.look, INPUT=frozen.INPUT + sight.CLIPPED_INPUT, witness_rows=emit):
                return frozen.look.build(replace(self.atlas.plan, witnesses={0: None}))

        def extra_kernels(self, basis):
            aperture = ("aperture", sight.build(self.apertures), sight.STAGES, sight.OUTPUT)
            return (*super().extra_kernels(basis), aperture)

        def lookup(self, live, request, state, kernel, observe, issued, invoke):
            if proof := self.apertures.get(request.actor):
                with patch.multiple(self, actor=request.actor, look_proof=proof, create=True):
                    return closure.LateTicker.lookup(self, live, request, state, kernel, observe, issued, invoke)
            return super().lookup(live, request, state, lambda data: kernel(data | {"late_clipped": 0}),
                                  observe, issued, invoke)

    with (patch.object(closure, "Candidate", WindupTicker),
          patch.dict(closure.GROUNDED, {1023: ()}), patch.dict(closure.LATE, {1023: (101, 159)})):
        yield


@contextmanager
def ticker_program(closure, pre, basis, cut):
    """Compile the same scoped stock ticker used by the emitted CPU carry."""
    cell = interactive_ticker.player_cell(cut)
    frame = pre["epoch"]
    with windup_ticker_scope(closure, cut), interactive_ticker.ticker_scope(closure, frame, cell) as base:
        yield interactive_ticker.candidate(closure, basis, pre, cell, frame, "forward"), base


def ticker_cut(closure, pre, basis, cut, evidence):
    with windup_ticker_scope(closure, cut):
        return trigger.ticker_cut(closure, pre, basis, cut, evidence)


def generate(study, archive, output):
    """Emit both branch carries before opening either native trace."""
    interactive_player.load_research(study, archive, compiler=True)
    closure = interactive_ticker.research(study, archive)
    anchor_bytes = stock_launcher.read_pinned(stock_launcher.ROOT, stock_launcher.CARRY)
    anchor = json.loads(anchor_bytes)
    physical, _, _ = interactive_ticker.physical_parent(
        anchor, anchor_bytes, archive / "frame-1020-integrated-reciprocal", closure)
    graph = combat_weapon.WeaponGraph(study)
    source, _, _ = import_module("admit_1003").source_inputs()
    attack_state = graph.states["S_PLAY_ATK1"]["id"]
    for label, attack in ROUTES.items():
        directory = output / label
        directory.mkdir()
        pre, basis = anchor, physical
        for frame in CARRY_FRAMES:
            publish(directory / f"{frame}-pre.cpu.json", pre)
            movement = movement_graph(closure, source, pre, attack_state)
            if frame == 1021:
                cut, evidence = trigger.player_cut(pre, bytes.fromhex(attack), graph, movement, source)
            else:
                cut, evidence = coast_player(closure, pre, graph, movement)
            publish(directory / f"{frame}-player.cpu.json", cut)
            publish(directory / f"{frame}-player-evidence.json", evidence)
            post, ticker = ticker_cut(closure, pre, basis, cut, evidence)
            for field in ("shells", "extralight"):
                post["player"][field] = evidence["weapon_terminal"][field]
            post_pin = publish(directory / f"{frame}-post.cpu.json", post)
            publish(directory / f"{frame}-ticker.cpu.json", ticker)
            print(label, frame, "ticker", ticker["total_positions"], "positions", post_pin, flush=True)
            pre, basis = closure.next_state(pre, post), post
        require(pre["epoch"] == DISCHARGE_FRAME, "Unexpected discharge carry epoch")
        publish(directory / f"{DISCHARGE_FRAME}-pre.cpu.json", pre)
        operands, terminal, pin = weapon_phase(pre, COAST, graph)
        require(terminal["discharge"] == 1 and terminal["noise_alert"] == 0,
                "The carried coast did not request the first discharge")
        publish(directory / f"{DISCHARGE_FRAME}-weapon-input.json", operands)
        publish(directory / f"{DISCHARGE_FRAME}-weapon-terminal.json", terminal)
        save_exact(directory / f"{DISCHARGE_FRAME}-weapon-packet.sha256", f"{pin}\n".encode("ascii"))
    return graph


def compare(study, archive, output, native_root, graph):
    """Compare already emitted state, weapon terminals, and ordered journals."""
    check = navigation_native._oracle(study)
    native, window = check.native, check.window
    continuation = import_module("step4a.state.continuation")
    rom = window.load_rom()
    anchor_bytes = stock_launcher.read_pinned(stock_launcher.ROOT, stock_launcher.CARRY)
    first = CARRY_FRAMES[0]
    anchor_rows = trigger.native_window(archive / "oracle-1015-1026", first)[0][first - 1]
    cases = {}
    for label, command in ROUTES.items():
        directory, oracle = output / label, native_root / NATIVE_DIRECTORIES[label]
        expected_pre = json.loads(anchor_bytes)
        comparisons = []
        native_rng = None
        for frame in CARRY_FRAMES:
            pre_path, post_path, ticker_path, evidence_path = (
                directory / f"{frame}-{suffix}.json" for suffix in
                ("pre.cpu", "post.cpu", "ticker.cpu", "player-evidence"))
            pre, post, ticker, evidence = map(read, (pre_path, post_path, ticker_path, evidence_path))
            require(pre == expected_pre and pre_path.read_bytes() == encode(expected_pre),
                    f"Tic {frame} did not continue the emitted {label} route")
            rows, _ = trigger.native_window(oracle, frame)
            native_rng, native_rng_proof = window.rng(rows[frame], rom, frame, native_rng)
            reference = trigger.compare_native(check, world_projection(pre), world_projection(post), ticker, evidence,
                                               oracle, anchor_rows if frame == first else rows[frame - 1])
            effective = bytes.fromhex(command) if frame == first else COAST
            require(reference["command_hex"] == effective.hex(), f"Native command differs at {frame}")
            supplied = trigger.INITIAL_WEAPON if frame == first else {
                key: pre["player"][key] for key in ("shells", "extralight")}
            operands = combat_weapon.carried_operands(pre, effective, **supplied)
            weapon = combat_weapon.compare_native(graph, rows[frame], operands, frame)
            require(weapon["output"] == evidence["weapon_terminal"]
                    and weapon["packet_sha256"] == evidence["weapon_packet_sha256"]
                    and all(post["player"][key] == weapon["output"][key] for key in ("shells", "extralight")),
                    f"Weapon terminal did not flow into the carried world at {frame}")
            post_pin = digest(post_path.read_bytes())
            expected_pre = continuation.next_ingress(pre, post, {
                "authority": "cpu-circuit-render-boundary-diagnostic", "source_sha256": {"cpu_poststate": post_pin}})
            comparisons.append(reference | {"frame": frame, "prestate_sha256": digest(pre_path.read_bytes()),
                                            "poststate_sha256": post_pin, "ticker_sha256": digest(ticker_path.read_bytes()),
                                            "weapon": weapon, "native_rng_replay": native_rng_proof,
                                            "ticker_rows": ticker["ffn_rows"], "ticker_row_sha256": ticker["row_sha256"],
                                            "ticker_positions": ticker["total_positions"],
                                            "movement_positions": evidence["movement_positions"]})

        frame = DISCHARGE_FRAME
        pre_path = directory / f"{frame}-pre.cpu.json"
        pre = read(pre_path)
        require(pre == expected_pre and pre_path.read_bytes() == encode(expected_pre),
                "The first discharge ingress differs from the carried windup")
        rows, trace_pin = trigger.native_window(oracle, frame)
        point = "tick-before"
        current = rows[frame]
        _, native_rng_proof = window.rng(current, rom, frame, native_rng)
        tables = native.oracle.TIC["parse_tables"](current, rom)
        check.validate_links(pre)
        native.compare_snapshot(world_projection(pre), current, point, tables)
        native.compare_view(pre, rows[frame - 1])
        native.compare_demo(pre | {"demo": pre["demo"] | {"bytes": COAST.hex(),
                            "command": stock_launcher.command_fields(COAST.hex())}}, current, point, frame)
        timers = native.integers(current, "N4_TAIL_SPECIAL", "before")[1:]
        native.compare_source_carry(pre, [["TT_SPECIAL", *map(str, timers)] if row[0] == "TT_SPECIAL" else row
                                          for row in current])
        native.compare_animation(pre, current, point)
        priority, last_attackdown, *_ = native.integers(current, "N4_TAIL_FACE", "before")
        tail = pre["tail_entry"]
        require(tail["face"] == {"priority": priority, "last_attackdown": last_attackdown}
                and tail["deathmatch"] == native.integers(current, "N4_TAIL_RESPAWN", point)[0],
                "Face or deathmatch carry differs at the discharge ingress")
        actor = pre["thinkers"]["1"]["state"]
        spatial = actor | pre["rng"] | {"validcount": pre["validcount"], **pre["player"]}
        # The zero command preserves pre-thinker pose and compatibility RNG.
        require(native.integers(current, "FP_PLAYER", "before") == [spatial[key] for key in combat_weapon.PLAYER_FIELDS],
                "Pose or RNG differs at the weapon callback boundary")
        operands_path = directory / f"{frame}-weapon-input.json"
        operands, terminal, pin = weapon_phase(pre, COAST, graph)
        weapon = combat_weapon.compare_native(graph, current, operands, frame)
        require(read(operands_path) == operands and read(directory / f"{frame}-weapon-terminal.json") == terminal
                == weapon["output"] and (directory / f"{frame}-weapon-packet.sha256").read_text().strip() == pin
                == weapon["packet_sha256"], "The carried discharge request differs from its native weapon phase")
        cases[label] = {"frames": comparisons, "discharge": {"frame": frame, "trace_sha256": trace_pin,
                        "prestate_sha256": digest(pre_path.read_bytes()), "weapon_input_sha256": digest(operands_path.read_bytes()),
                        "typed_ingress_exact": True, "weapon_phase_pose_exact": True, "weapon": weapon,
                        "native_rng_replay": native_rng_proof}}

    return {"schema": "doom-first-shot-carry-cpu-v1", "anchor_sha256": digest(anchor_bytes),
            "initial_weapon_operands": trigger.INITIAL_WEAPON,
            "rng_scope": {"candidate": "Exact LCG continuation from the accepted carry seed words",
                          "native": "Exact recurrence from each process's time-seeded initial shadow state",
                          "cross_check": "Compatibility indices, call order, and returned Doom table bytes"},
            "cases": cases}


def export_shared_ticker(study, archive, carry, output, *, frame=CARRY_FRAMES[-1]):
    """Export a common windup ticker to a CPU-verified split GGUF."""
    interactive_player.load_research(study, archive, compiler=True)
    closure = interactive_ticker.research(study, archive)
    require(frame in CARRY_FRAMES, "The ticker export requires a windup frame")
    selected = None
    inputs = {}
    for label in ROUTES:
        directory = carry / label
        pre_path = directory / f"{frame}-pre.cpu.json"
        cut_path = directory / f"{frame}-player.cpu.json"
        receipt_path = directory / f"{frame}-ticker.cpu.json"
        paths = (pre_path, cut_path, receipt_path)
        pre, cut, receipt = map(read, paths)
        if frame == CARRY_FRAMES[0]:
            basis, _, _ = interactive_ticker.physical_parent(
                pre, pre_path.read_bytes(), archive / "frame-1020-integrated-reciprocal", closure)
        else:
            prior_path = directory / f"{frame - 1}-post.cpu.json"
            basis = read(prior_path)
            require(pre == closure.next_state(read(directory / f"{frame - 1}-pre.cpu.json"), basis),
                    f"Tic {frame} does not carry the previous {label} basis")
            paths = (prior_path, *paths)
        with ticker_program(closure, pre, basis, cut) as (program, base):
            require(program.wire["row_sha256"] == receipt["row_sha256"]
                    and len(program.circuit.rows) == receipt["ffn_rows"] <= base.STOCK.dispatch.stock.FFN,
                    f"Tic {frame} compilation differs from the {label} CPU receipt")
            if selected is None:
                selected = program
            else:
                require(program.wire == selected.wire, "The ticker layouts differ by attack angle")
        inputs[label] = {path.name: digest(path.read_bytes()) for path in paths}

    late = import_module("ticker_late")
    storage = late.MODEL_STORAGE.resolve(strict=True)
    output = output.resolve()
    require(output.is_relative_to(storage), "Use a new directory on the stock model storage volume")
    shared = storage / "language-shared.gguf"
    models = base.STOCK.stock_models
    identity = models.identity(shared)
    output.mkdir(parents=False, exist_ok=False)
    model = output / f"ticker-{frame}.gguf"
    with patch.object(models, "SHARED", shared):
        binding = base.previous.Ticker1003.export(selected, base.prefix.ORIGINAL, model)
    shards = model.with_suffix(".shards.json")
    split = read(shards)
    resolved = models.resolve(model, binding["virtual_sha256"])
    require(split["verified_base_sha256"] == stock_launcher.BASE_CHECKPOINT_SHA256
            and split["shared_sha256"] == late.SHARED_LANGUAGE_SHA
            and resolved == Path(split["primary"]["path"]).resolve(strict=True)
            and os.path.samefile(shared, split["language"]["path"])
            and models.identity(shared) == identity and not model.exists(), "Stock split checkpoint changed")
    return {"schema": "doom-first-shot-ticker-split-export-v1", "frame": frame, "inputs": inputs,
            "runtime": stock_launcher.RUNTIME, "row_sha256": selected.wire["row_sha256"],
            "ffn_rows": len(selected.circuit.rows), "ffn_capacity": base.STOCK.dispatch.stock.FFN,
            "virtual_sha256": binding["virtual_sha256"], "shards_sha256": digest(shards.read_bytes()),
            "stored_primary_bytes": split["primary"]["stored_bytes"], "shared_language_sha256": late.SHARED_LANGUAGE_SHA}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "archive", "output"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--native-root", type=Path, help="Compare both branches after emission")
    args = cli.parse_args()
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    import_module("numpy")
    platform.uname()
    sys.addaudithook(cpu_only)
    args.output.mkdir(parents=True, exist_ok=False)
    graph = generate(args.study, args.archive, args.output)
    if args.native_root is not None:
        publish(args.output / "comparison.json", compare(args.study, args.archive, args.output, args.native_root, graph))


if __name__ == "__main__":
    main()
