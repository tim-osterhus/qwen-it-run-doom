"""Qualify the isolated E1M4 shotgun Requests graph on stock Prism b12128."""

import argparse
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np

from runtime import combat_weapon as weapon, stock_launcher as launcher
from runtime.build_forward_turn import require, save_json
from runtime.interactive_renderer import STORAGE
from stock_draw.qualify import cpu_only


FIRST_TIC = 1021
SHARED_SHA = "186a69dfbb33e7844249431405de505bebf6c1d1d6ae75961b355b0921b47700"
BUS_SHA = "03163b0084b50b75d0b982b98463b1ae60bde69a542fe89533923c83ceb71d3a"
REFERENCE = "forward-turn-stock-b12128/1021/player/player.shards.json"
BASELINE_F16_SHA = "b36124c9b65193894a5a74d74db5c81cd3c751fc70298daabe6fd5cb95b09836"


def read(path):
    return json.loads(path.read_bytes())


def observations(rows, tag, cut, fields):
    row, = (row[2:] for row in rows if row[:2] == [tag, cut])
    return dict(zip(fields, map(int, row), strict=True))


def command_at(rows):
    values, = (list(map(int, row[1:])) for row in rows if row[0] == "FS_CMD")
    move, side, yaw, buttons = values
    require(yaw % 256 == 0, "Native turn is not a short-tic byte")
    return bytes((move & 255, side & 255, (yaw >> 8) & 255, buttons))


def psprite_events(rows):
    return [[row[0], *map(int, row[1:])] for row in rows if row[0].startswith("B4_PSPRITE_")]


def prepare(graph, archive, native, diagnostic=None):
    carry, _ = launcher.read_anchor(launcher.ROOT)
    carry_path = archive / "pre-tic-1021.json"
    carry_sha = weapon.digest(carry_path)
    require(carry_sha == launcher.ANCHOR_PINS[launcher.CARRY], "Archived carry differs from the accepted cut")
    native = native.resolve(strict=True)
    original = archive / "oracle-1015-1026"
    fired_rows, fired_sha = weapon.native_rows(native)
    idle_rows, idle_sha = weapon.native_rows(original)
    fired_manifest, idle_manifest = (read(path / "native-build.json") for path in (native, original))
    fired_cmd, idle_cmd = (command_at(rows[FIRST_TIC]) for rows in (fired_rows, idle_rows))
    branch, pristine = fired_manifest["command"], idle_manifest["command"]
    require(carry["epoch"] == branch["branch_tic"] == FIRST_TIC and branch["carried_frame"] == FIRST_TIC - 1
            and carry["demo"]["offset"] == branch["offset"]
            and carry["demo"]["bytes"] == branch["original_hex"] == idle_cmd.hex() == "00000000"
            and branch["replacement_hex"] == fired_cmd.hex() == "00000001"
            and pristine["mode"] == "builtin-demo1"
            and branch["pinned_demo_sha256"] == pristine["played_demo_sha256"],
            "Attack command and unchanged DEMO1 comparison must differ only in the attack bit")

    native_cut = observations(fired_rows[FIRST_TIC], "FP_PLAYER", "before", weapon.PLAYER_FIELDS)
    actor = carry["thinkers"]["1"]["state"]
    carry_cut = actor | carry["rng"] | {"validcount": carry["validcount"]}
    captured = {key: native_cut[key] for key in ("shells", "extralight")}
    require(all(carry_cut[key] == value for key, value in native_cut.items() if key not in captured),
            "Native pre-psprite observation does not match the carried player and RNG")
    native_reference = weapon.qualify(graph, carry, native)

    entry = {name: weapon.carried_operands(carry, command, **captured)
             for name, command in (("attack", fired_cmd), ("no-attack", idle_cmd))}
    require(entry["attack"] == entry["no-attack"] | {"buttons": 1}, "Control operands differ outside the attack bit")
    idle_pre, idle_post = (observations(idle_rows[FIRST_TIC], "N4_TAIL_PSPRITES", cut, weapon.PS_FIELDS)
                           for cut in ("before", "after"))
    require(idle_pre == {key: 0 if key == "buttons" else carry["player"][key] for key in weapon.PS_FIELDS},
            "Native no-attack pre-psprite observation differs from the accepted carry")
    idle_expected = {key: idle_post[key] for key in ("attackdown", "weapon_state", "weapon_tics", "flash_tics")}
    idle_expected |= captured | {"fault": 0, "flash_state_plus_1": idle_post["flash_state"] + 1,
                                 "actor_state": actor["state"], "actor_tics": actor["tics"], "noise_alert": 0,
                                 "discharge": 0, "ready_bob": 1}
    require(idle_post["weapon_x"] != idle_pre["weapon_x"], "Native no-attack ready callback did not bob")

    wire = graph.abi()
    require(wire["ffn_rows"] <= wire["ffn_capacity"] and wire["draft_count"] == wire["positions"] == 4,
            "Unexpected shotgun graph size")
    cases = [("attack", "carry", FIRST_TIC, entry["attack"], None, native_reference["frames"][0]),
             ("no-attack", None, FIRST_TIC, entry["no-attack"], None, {"output": idle_expected,
                                                          "ordered_events": psprite_events(idle_rows[FIRST_TIC])})]
    previous = native_reference["frames"][0]["output"]
    for frame in native_reference["frames"][1:]:
        tic = frame["tic"]
        raw = next_operand(entry["attack"], previous)
        native_pre = observations(fired_rows[tic], "N4_TAIL_PSPRITES", "before", weapon.PS_FIELDS)
        native_actor = observations(fired_rows[tic], "FP_PLAYER", "before", weapon.PLAYER_FIELDS)
        require(raw == weapon.operands(native_pre | {"health": native_actor["health"]}, native_actor,
                                       command_at(fired_rows[tic])[3],
                                       shells=native_actor["shells"], extralight=native_actor["extralight"]),
                f"Carried CPU weapon input differs at tic {tic}")
        cases.append((f"attack-{tic}", "carry", tic, raw, None, frame))
        previous = frame["output"]

    diagnostic_evidence = None
    baseline_count = len(cases)
    if diagnostic is not None:
        fixture = read(diagnostic)
        trace = Path(fixture["native_trace"]).resolve(strict=True)
        late, idle = weapon.compare_diagnostic(graph, trace, fixture["native_trace_sha256"],
                                                fixture["entry"], fixture["external_ticker"])
        cases.extend((f"imp-{frame['tic']}", "imp", frame["tic"], frame["operands"], frame["external"], frame)
                     for frame in late)
        cases.append(("imp-no-attack", None, idle["tic"], idle["operands"], None, idle))
        diagnostic_evidence = {"scope": "typed weapon cut with supplied ticker actor states and health",
                               "typed_anchor": str(diagnostic), "typed_anchor_sha256": weapon.digest(diagnostic),
                               "native_trace": str(trace), "native_trace_sha256": fixture["native_trace_sha256"]}

    packets, ledger = [], []
    for i, (name, chain, tic, raw, external, reference) in enumerate(cases):
        forward, reverse = (graph.packet(raw, reverse=reverse).tobytes() for reverse in (False, True))
        sparse = graph.packet(raw, full=False).tobytes()
        out = graph.decode(np.frombuffer(forward, dtype="<f2"))
        require(forward == reverse == sparse and out == reference["output"]
                and graph.events(out) == reference["ordered_events"], f"CPU or native packet differs for {name}")
        packet = np.zeros((graph.port.stock.GROUPS, graph.port.stock.HEAD), dtype="<f2")
        packet[wire["request"]["group"]] = np.frombuffer(forward, dtype="<f2")
        packets.append(packet)
        ledger.append({"case": name, "chain": chain, "tic": tic, "operands": raw, "external_ticker": external,
                       "output": out, "expected_f16_sha256":
                       sha256(forward).hexdigest(), "first_position": i * wire["positions"],
                       "terminal_position": (i + 1) * wire["positions"] - 1,
                       "ordered_events": reference["ordered_events"]})
    require(not np.array_equal(packets[0], packets[1]), "Attack/no-attack packets must differ")
    packets = np.stack(packets)
    require(sha256(packets[:baseline_count].tobytes()).hexdigest() == BASELINE_F16_SHA,
            "The accepted original five packet bytes changed")
    return packets, {"abi": wire, "cases": ledger, "carry": str(carry_path), "carry_sha256": carry_sha,
                               "native_attack": {"directory": str(native), "trace_sha256": fired_sha,
                                                 "manifest_sha256": weapon.digest(native / "native-build.json"),
                                                 "command": branch, "initial_fp_player": native_cut,
                                                 "initial_operands": captured},
                               "native_no_attack": {"directory": str(original), "trace_sha256": idle_sha,
                                                    "manifest_sha256": weapon.digest(original / "native-build.json"),
                                                    "command_hex": idle_cmd.hex(), "psprite_after": idle_post},
                               "verified_baseline_f16_sha256": BASELINE_F16_SHA, "imp_diagnostic": diagnostic_evidence,
                               "cpu_evaluations": ["dense forward", "dense reverse", "sparse"]}


def prepare_attack_fork(graph, carry, prefix_path=None):
    """Bind device weapon decisions to the two already-carried windup worlds."""
    from runtime import combat_attack_tic, combat_carry, combat_weapon_carry

    wire = graph.abi()
    cases, packets, state_pins = [], [], {}
    frames = (*combat_carry.CARRY_FRAMES, combat_carry.DISCHARGE_FRAME)
    anchor = launcher.read_pinned(launcher.ROOT, launcher.CARRY)
    seal = read(carry / "comparison.json")
    require(seal["schema"] == "doom-first-shot-carry-cpu-v1" and seal["anchor_sha256"] == sha256(anchor).hexdigest(),
            "Weapon fork requires a sealed carry from the accepted anchor")
    ammo_seed = combat_attack_tic.INITIAL_WEAPON
    provenance = {}
    if prefix_path is not None:
        raw_prefix = prefix_path.read_bytes()
        prefix = json.loads(raw_prefix)
        require(prefix["schema"] == combat_weapon_carry.SCHEMA and prefix["ingress_display"] == frames[0]
                and prefix["source_sha256"]["stock_carry"] == seal["anchor_sha256"]
                and prefix["weapon"] == seal["initial_weapon_operands"],
                "Derived prefix weapon does not bind the carried fork")
        ammo_seed = prefix["weapon"]
        provenance = {"weapon_prefix_sha256": sha256(raw_prefix).hexdigest(), "weapon_prefix_authority": prefix["authority"]}
    for label, trigger in combat_carry.ROUTES.items():
        previous = initial = None
        state_pins[label] = {}
        branch = seal["cases"][label]
        for frame, sealed in zip(frames, (*branch["frames"], branch["discharge"]), strict=True):
            path = carry / label / f"{frame}-pre.cpu.json"
            raw = path.read_bytes()
            state = json.loads(raw)
            pin = sha256(raw).hexdigest()
            first = frame == frames[0]
            require(state["epoch"] == frame == sealed["frame"] and pin == sealed["prestate_sha256"]
                    and (not first or raw == anchor),
                    f"Wrong {label} weapon ingress at tic {frame}")
            command = bytes.fromhex(trigger) if first else combat_carry.COAST
            ammo = (ammo_seed if first else
                    {key: state["player"][key] for key in ("shells", "extralight")})
            operands = weapon.carried_operands(state, command, **ammo)
            actor = {key: operands[key] for key in ("actor_state", "actor_tics")}
            if first:
                initial = operands
            else:
                require(next_operand(initial, previous, actor) == operands,
                        f"Weapon fields did not carry into {label} tic {frame}")
            forward, reverse = (graph.packet(operands, reverse=order).tobytes() for order in (False, True))
            require(forward == reverse == graph.packet(operands, full=False).tobytes(),
                    f"Weapon CPU packet depends on evaluation order at {frame}")
            previous = graph.decode(np.frombuffer(forward, dtype="<f2"))
            require(previous["noise_alert"] == first and previous["discharge"] == (frame == frames[-1]),
                    f"Unexpected device weapon request in {label} tic {frame}")
            packet = np.zeros((graph.port.stock.GROUPS, graph.port.stock.HEAD), dtype="<f2")
            packet[wire["request"]["group"]] = np.frombuffer(forward, dtype="<f2")
            start = len(cases) * wire["positions"]
            cases.append({"case": f"{label}-{frame}", "chain": label, "tic": frame, "command_hex": command.hex(),
                          "operands": operands, "external_ticker": None if first else actor, "output": previous,
                          "expected_f16_sha256": sha256(forward).hexdigest(), "first_position": start,
                          "terminal_position": start + wire["positions"] - 1, "ordered_events": graph.events(previous)})
            packets.append(packet)
            state_pins[label][str(frame)] = pin
    return np.stack(packets), {"abi": wire, "cases": cases, "cpu_prestate_sha256": state_pins,
                               "scope": "Live weapon packet carry with actor inputs from the CPU-qualified ticker"} | provenance


def compare_attack_fork(graph, proof, native_root):
    """Open the native weapon observations only after a candidate is recorded."""
    from runtime import combat_carry

    references = {}
    for label, folder in combat_carry.NATIVE_DIRECTORIES.items():
        rows, trace_sha = weapon.native_rows(native_root / folder)
        references[label] = trace_sha
        for case in (row for row in proof["cases"] if row["chain"] == label):
            tic = case["tic"]
            observed = weapon.compare_native(graph, rows[tic], case["operands"], tic)
            require(command_at(rows[tic]).hex() == case["command_hex"] and observed["output"] == case["output"]
                    and observed["ordered_events"] == case["ordered_events"]
                    and observed["packet_sha256"] == case["expected_f16_sha256"]
                    == case.get("physical_f16_sha256", case["expected_f16_sha256"]),
                    f"Native weapon or command differs for {label} tic {tic}")
    return {"native_trace_sha256": references, "weapon_state_and_order_exact": True}


def next_operand(base, previous, external=None):
    # During this captured windup the actor thinker contributes one tic between
    # psprite passes. The stock weapon packet owns the other carried fields.
    actor = {"actor_state": previous["actor_state"], "actor_tics": previous["actor_tics"] - 1} if external is None else external
    return base | {key: previous[key] for key in weapon.WEAPON_CARRY} | actor | {"buttons": 0}


def retained(api, engine):
    snapshot = engine.snapshot()
    meta, _, values = api.range_run.read_snapshot(snapshot)
    return snapshot, meta, values


def physical(graph, packets, qualification, output):
    api, models = (import_module(name) for name in ("stock_dispatch", "stock_models"))
    library_pins = api.range_run.library_pins()
    require(weapon.digest(api.BUS) == BUS_SHA and api.NATIVE.RUNTIME.name == "b12128-runtime",
            "Stock feedback bus or runtime differs from the pinned b12128 build")
    inherited = read(STORAGE / REFERENCE)
    base = Path(inherited["verified_base"]).resolve(strict=True)
    shared = (STORAGE / "language-shared.gguf").resolve(strict=True)
    require(inherited["verified_base_sha256"] == api.NATIVE.ORIGINAL_SHA == launcher.BASE_CHECKPOINT_SHA256
            and inherited["shared_sha256"] == SHARED_SHA and Path(inherited["language"]["shared"]).samefile(shared),
            "The accepted forward model uses a different base or language shard")
    wire, cases = qualification["abi"], qualification["cases"]
    start = perf_counter()
    with TemporaryDirectory(prefix="milestone3-weapon-stock-", dir=STORAGE) as stage:
        logical = Path(stage) / "shotgun.gguf"
        with patch.object(models, "SHARED", shared):
            shard = models.build_split(logical, graph.weights(), original=base, draft_count=wire["draft_count"])
        export_seconds = perf_counter() - start
        primary = models.resolve(logical, shard["original_monolith_sha256"])
        require(shard["verified_base_sha256"] == launcher.BASE_CHECKPOINT_SHA256 and shard["shared_sha256"] == SHARED_SHA
                and Path(shard["language"]["path"]).samefile(shared), "The split export changed the pinned language")
        save_json(output / "split-model.json", shard)

        prefix = output / "weapon"
        stock_env = api.environment()
        stock_env.pop("QWENPU_RENDER_DEFER_LANGUAGE", None)
        raws, starts, previous = [], {}, {}
        started = perf_counter()
        with api.range_run.hardware_lock(), patch.object(api, "environment", return_value=stock_env):
            with api.bus(primary, graph.circuit, prefix) as engine:
                for i, case in enumerate(cases):
                    chain, raw = case["chain"], case["operands"]
                    if chain in previous:
                        raw = next_operand(starts[chain], previous[chain], case["external_ticker"])
                    elif chain is not None:
                        starts[chain] = raw
                    require(raw == case["operands"] and engine.positions == case["first_position"],
                            "Physical carry differs from the independently qualified ingress")
                    entry = graph.encode_feedback(raw)
                    raws.append(entry.tobytes())
                    phase = weapon.STAGES[0]
                    route = [*weapon.STAGES[1:], weapon.STAGES[-1]]
                    for action, winner in zip(weapon.STAGES, route, strict=True):
                        require(phase == action, f"Wrong physical action for {case['case']}")
                        phase = engine.step(phase, raw=entry if action == "entry" else None, keep=action == "terminal")
                        require(phase == winner and np.isfinite(engine.raw).all(),
                                f"Wrong physical winner or nonfinite feedback for {case['case']}")
                    snapshot, meta, values = retained(api, engine)
                    prefix.with_suffix(".final.bin").write_bytes(snapshot)
                    prefix.with_suffix(".f16.bin").write_bytes(values.tobytes())
                    require(meta[:, 0].tolist() == [item["terminal_position"] for item in cases[:i + 1]]
                            and np.all(meta[:, 4] == wire["terminal_action"])
                            and values.tobytes() == packets[:i + 1].tobytes(),
                            f"Physical terminal differs by position, action, or F16 bytes for {case['case']}")
                    terminal = values[-1, wire["request"]["group"]]
                    state = graph.decode(terminal)
                    if chain is not None:
                        previous[chain] = state
                    case.update({"physical_f16_sha256": sha256(terminal.tobytes()).hexdigest(), "ingress_sha256":
                                 sha256(raws[-1]).hexdigest(), "actions": list(wire["phase_ids"].values())})
                positions, calls = engine.positions, engine.decode_calls
            bus_seconds = perf_counter() - started
            control = output / "untouched.bus.json"
            with (output / "untouched.stderr.log").open("wb") as log:
                subprocess.run((api.BUS, "--reference", api.NATIVE.RUNTIME, base, control), check=True,
                               timeout=45, env=stock_env, stdout=subprocess.DEVNULL, stderr=log,
                               creationflags=subprocess.CREATE_NO_WINDOW)

        observed, original = (api.receipt(path) for path in (prefix.with_suffix(".bus.json"), control))
        done = observed["complete"]
        require(positions == calls == len(cases) * wire["positions"] == done["charged_positions"]
                and done["parked_text_unchanged"] and not done["deferred_language_handoff"]
                and observed["parked"]["text"] == original["parked"]["text"]
                and observed["handoff"] == original["handoff"], "Physical position ledger or Bonsai text control differs")
        (output / "weapon.entries.bin").write_bytes(b"".join(raws))
        report = qualification | {"schema": "doom-shotgun-physical-stock-v2", "stock_runtime": launcher.RUNTIME,
                                  "runtime_revision": launcher.REVISION, "prism_libraries": library_pins,
                                  "stock_bus_sha256": BUS_SHA, "stock_bus_seconds": done["seconds"],
                                  "bus_wall_seconds": bus_seconds, "export_seconds": export_seconds,
                                  "base_checkpoint_sha256": launcher.BASE_CHECKPOINT_SHA256,
                                  "model_sha256": shard["original_monolith_sha256"],
                                  "primary_shard_sha256": shard["primary"]["sha256"],
                                  "primary_stored_bytes": shard["primary"]["stored_bytes"],
                                  "shared_language_sha256": SHARED_SHA, "positions": positions, "decode_calls": calls,
                                  "parked_text_unchanged": True, "untouched_bonsai_same_history": True,
                                  "snapshot_sha256": sha256(snapshot).hexdigest(),
                                  "stock_f16_sha256": sha256(values.tobytes()).hexdigest(),
                                  "stock_bus_receipt_sha256": weapon.digest(prefix.with_suffix(".bus.json")),
                                  "untouched_bus_receipt_sha256": weapon.digest(control)}
        save_json(output / "weapon.verified.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    native = parser.add_mutually_exclusive_group(required=True)
    native.add_argument("--native", type=Path, help="Native replay of 00000001 at tic 1021")
    native.add_argument("--native-fork", type=Path, help="Parent of the native attack and turn-attack captures")
    parser.add_argument("--carry", type=Path, help="Generated two-branch carry for --native-fork")
    parser.add_argument("--prefix-weapon", type=Path, help="Derived weapon ingress for --native-fork")
    parser.add_argument("--diagnostic", type=Path, help="Typed imp-route anchor and external actor inputs")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--physical", action="store_true")
    args = parser.parse_args()
    if bool(args.native_fork) != bool(args.carry) or (args.native_fork and args.diagnostic):
        parser.error("--native-fork and --carry are used together without --diagnostic")
    if args.prefix_weapon and not args.native_fork:
        parser.error("--prefix-weapon requires --native-fork")
    if not args.physical:
        sys.addaudithook(cpu_only)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    graph = weapon.WeaponGraph(args.study)
    diagnostic = args.diagnostic.resolve(strict=True) if args.diagnostic is not None else None
    if args.native_fork:
        packets, proof = prepare_attack_fork(graph, args.carry.resolve(strict=True), args.prefix_weapon)
    else:
        packets, proof = prepare(graph, args.archive.resolve(strict=True), args.native, diagnostic)
    (out / "weapon.expected.f16.bin").write_bytes(packets.tobytes())
    save_json(out / "weapon.cpu.json", proof)
    print(f"CPU qualified {len(packets)} packets at {out}", flush=True)
    if args.physical:
        report = physical(graph, packets, proof, out)
        print(f"Stock verified {len(packets)} packets at {report['positions']} positions, including matched Bonsai text")
    if args.native_fork:
        comparison = compare_attack_fork(graph, report if args.physical else proof, args.native_fork)
        save_json(out / "weapon.fork-native.json", comparison)


if __name__ == "__main__":
    main()
