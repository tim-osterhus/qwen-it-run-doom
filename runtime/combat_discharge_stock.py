"""Qualify live E1M4 discharge service packets with one stock Prism checkpoint."""

import argparse
from contextlib import contextmanager, nullcontext
from importlib import import_module
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np

from runtime import combat_weapon_stock as transport, stock_launcher as launcher
from runtime.build_forward_turn import digest, require, save_json


GPU = "NVIDIA GeForce GTX 1080"


def pinned_model(api):
    require(digest(api.BUS.read_bytes()) == transport.BUS_SHA and api.NATIVE.RUNTIME.name == "b12128-runtime",
            "Stock discharge feedback bus or runtime changed")
    inherited = transport.read(transport.STORAGE / transport.REFERENCE)
    base = Path(inherited["verified_base"]).resolve(strict=True)
    shared = (transport.STORAGE / "language-shared.gguf").resolve(strict=True)
    require(inherited["verified_base_sha256"] == api.NATIVE.ORIGINAL_SHA == launcher.BASE_CHECKPOINT_SHA256
            and inherited["shared_sha256"] == transport.SHARED_SHA
            and Path(inherited["language"]["shared"]).samefile(shared), "Stock discharge language reference changed")
    return base, shared


def compare_packets(graph, abi, calls, values, output):
    expected = np.zeros_like(values, dtype="<f2")
    group = abi["request"]["group"]
    for i, call in enumerate(calls):
        operands = call["operands"]
        forward = graph.packet(operands)
        reverse = graph.packet(operands, reverse=True)
        sparse = graph.packet(operands, full=False)
        require(forward.tobytes() == reverse.tobytes() == sparse.tobytes(),
                f"CPU discharge packet depends on evaluation order at {call['terminal_position']}")
        expected[i, group] = forward
    (output / "discharge.expected.f16.bin").write_bytes(expected.tobytes())
    for packet, actual, call in zip(expected, values, calls, strict=True):
        require(packet.tobytes() == actual.tobytes(),
                f"Stock F16 differs from CPU for {call['case']} at position {call['terminal_position']}")
    return digest(expected.tobytes())


@contextmanager
def stock_checkpoint(graph):
    """Export immutable stock rows before any live inputs are supplied."""
    api, models = (import_module(name) for name in ("stock_dispatch", "stock_models"))
    base, shared = pinned_model(api)
    abi = graph.abi()
    started = perf_counter()
    with TemporaryDirectory(prefix="milestone3-discharge-stock-", dir=transport.STORAGE) as stage:
        logical = Path(stage) / "discharge.gguf"
        with patch.object(models, "SHARED", shared):
            shard = models.build_split(logical, graph.weights(), original=base, draft_count=abi["draft_count"])
        primary = models.resolve(logical, shard["original_monolith_sha256"])
        require(shard["verified_base_sha256"] == launcher.BASE_CHECKPOINT_SHA256
                and shard["shared_sha256"] == transport.SHARED_SHA
                and Path(shard["language"]["path"]).samefile(shared), "Stock discharge split changed pinned language")
        yield (graph, primary, shard, perf_counter() - started)


@contextmanager
def stock_runs(graph, output, *, position_cap, checkpoint=None, reference=None, libraries=None):
    """Yield run_case(label, candidate), with candidate receiving a live stock invoker."""
    api = import_module("stock_dispatch")
    abi, stages = graph.abi(), tuple(graph.stages)
    require(stages[0] == "entry" and stages[-1] == "terminal" and abi["positions"] == len(stages)
            and len(stages) <= position_cap <= api.CAP
            and 2 <= abi["draft_count"] == len(graph.circuit.actions) < 128
            and abi["terminal_action"] == graph.circuit.actions[stages[-1]]
            and abi["ffn_rows"] <= abi["ffn_capacity"], "Discharge ABI exceeds stock bus capacity")
    library_pins = api.range_run.library_pins() if libraries is None else libraries
    if reference is None:
        base, _ = pinned_model(api)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    prefix, control = output / "discharge", output / "untouched.bus.json"
    stock_env = api.environment()
    stock_env.pop("QWENPU_RENDER_DEFER_LANGUAGE", None)
    route = (*stages[1:], stages[-1])
    calls, entries, retained_values, cases = [], [], [], {}

    with (stock_checkpoint(graph) if checkpoint is None else nullcontext(checkpoint)) as prepared:
        owner, primary, shard, export_seconds = prepared
        require(owner is graph and primary.is_file(), "Prepared stock checkpoint differs from the live graph")
        save_json(output / "split-model.json", shard)

        with api.range_run.hardware_lock(), patch.object(api, "environment", return_value=stock_env):
            bus_started = perf_counter()
            with api.bus(primary, graph.circuit, prefix) as engine:
                ready_seconds = perf_counter() - bus_started

                def run_case(label, candidate):
                    require(label not in cases, f"Duplicate discharge case {label}")
                    first, first_call = engine.positions, len(calls)
                    started = perf_counter()

                    def invoke(operands):
                        started = perf_counter()
                        opening = engine.positions
                        require(opening + len(stages) <= position_cap, "Discharge service exceeded position cap")
                        entry = graph.encode_feedback(operands)
                        for action, expected in zip(stages, route, strict=True):
                            winner = engine.step(action, raw=entry if action == stages[0] else None,
                                                 keep=action == stages[-1])
                            if winner != expected or not np.isfinite(engine.raw).all():
                                engine.raw.tofile(output / "discharge.fault.bin")
                                raise ValueError(f"Stock action at {engine.positions - 1} selected {winner}, expected {expected}")
                        terminal = engine.positions - 1
                        snapshot, meta, values = transport.retained(api, engine)
                        require(len(meta) == len(calls) + 1 and meta[-1, 0] == terminal
                                and meta[-1, 4] == abi["terminal_action"], "Stale stock discharge terminal")
                        packet = values[-1, abi["request"]["group"]]
                        try:
                            decoded = graph.decode(packet)
                        except (ValueError, AssertionError):
                            (output / "discharge.fault.bin").write_bytes(snapshot)
                            raise
                        entries.append(entry.tobytes())
                        retained_values.append(values[-1].tobytes())
                        calls.append({"case": label, "operands": dict(operands), "output": decoded.copy(),
                                      "first_position": opening, "terminal_position": terminal,
                                      "ingress_sha256": digest(entries[-1]), "f16_sha256": digest(retained_values[-1]),
                                      "stock_roundtrip_seconds": perf_counter() - started})
                        return decoded

                    result = candidate(invoke)
                    invocations = len(calls) - first_call
                    require(invocations > 0 and engine.positions - first == invocations * len(stages),
                            f"Discharge case {label} has no complete stock invocations")
                    cases[label] = {"first_position": first, "end_position_exclusive": engine.positions,
                                    "invocations": invocations, "positions": engine.positions - first,
                                    "candidate_wall_seconds": perf_counter() - started,
                                    "stock_roundtrip_seconds": sum(row["stock_roundtrip_seconds"] for row in calls[first_call:])}
                    return result

                yield run_case
                require(cases, "No discharge cases submitted")
                snapshot, meta, values = transport.retained(api, engine)
                positions, decode_calls = engine.positions, engine.decode_calls
            bus_wall_seconds = perf_counter() - bus_started

            reference_seconds = 0.0
            if reference is None:
                control_started = perf_counter()
                with (output / "untouched.stderr.log").open("wb") as log:
                    subprocess.run((api.BUS, "--reference", api.NATIVE.RUNTIME, base, control), check=True,
                                   env=stock_env, timeout=45, stdout=subprocess.DEVNULL, stderr=log,
                                   creationflags=subprocess.CREATE_NO_WINDOW)
                reference_seconds = perf_counter() - control_started
            else:
                control, expected_control = reference
                require(digest(control.read_bytes()) == expected_control, "Prepared reference changed")

        require(meta[:, 0].tolist() == [call["terminal_position"] for call in calls]
                and np.all(meta[:, 4] == abi["terminal_action"]) and values.tobytes() == b"".join(retained_values),
                "Final discharge journal differs from the stock packets consumed live")
        (output / "discharge.final.bin").write_bytes(snapshot)
        (output / "discharge.f16.bin").write_bytes(values.tobytes())
        (output / "discharge.entries.bin").write_bytes(b"".join(entries))
        save_json(output / "discharge.calls.json", calls)

        observed_path = prefix.with_suffix(".bus.json")
        observed, untouched = map(api.receipt, (observed_path, control))
        done = observed["complete"]
        require(positions == decode_calls == done["charged_positions"] == sum(case["positions"] for case in cases.values())
                == len(calls) * len(stages), "Stock discharge position ledger changed")
        require(done["parked_text_unchanged"] and not done["deferred_language_handoff"]
                and observed["parked"]["text"] == untouched["parked"]["text"]
                and observed["handoff"] == untouched["handoff"], "Same-base Bonsai language control changed")
        for log in (prefix.with_suffix(".stderr.log"), control.with_suffix("").with_suffix(".stderr.log")):
            require(f"using device CUDA0 ({GPU})".encode() in log.read_bytes(), "Stock Bonsai did not load on the GTX 1080")

        compare_started = perf_counter()
        expected_sha = compare_packets(graph, abi, calls, values, output)
        compare_seconds = perf_counter() - compare_started

    save_json(output / "discharge.verified.json", {
        "schema": "e1m4-discharge-service-physical-stock-v1", "stock_execution_verified": True,
        "scope": "Live discharge service invocations on one stock split checkpoint",
        "stock_runtime": launcher.RUNTIME, "runtime_revision": launcher.REVISION, "gpu": GPU,
        "prism_libraries": library_pins, "stock_bus_sha256": transport.BUS_SHA,
        "base_checkpoint_sha256": launcher.BASE_CHECKPOINT_SHA256, "shared_language_sha256": transport.SHARED_SHA,
        "model_sha256": shard["original_monolith_sha256"], "primary_shard_sha256": shard["primary"]["sha256"],
        "primary_stored_bytes": shard["primary"]["stored_bytes"], "abi": abi,
        "cases": cases, "positions": positions, "decode_calls": decode_calls, "position_cap": position_cap,
        "invocations": len(calls), "snapshot_sha256": digest(snapshot), "stock_f16_sha256": digest(values.tobytes()),
        "expected_all_groups_f16_sha256": expected_sha, "entries_sha256": digest(b"".join(entries)),
        "calls_sha256": digest((output / "discharge.calls.json").read_bytes()),
        "stock_bus_receipt_sha256": digest(observed_path.read_bytes()),
        "untouched_bus_receipt_sha256": digest(control.read_bytes()), "parked_text_unchanged": True,
        "untouched_bonsai_same_history": True, "export_and_resolve_seconds": export_seconds,
        "bus_wall_seconds": bus_wall_seconds, "bus_ready_seconds": ready_seconds,
        "stock_bus_seconds": done["seconds"], "untouched_reference_wall_seconds": reference_seconds,
        "cpu_packet_comparison_wall_seconds": compare_seconds,
    })


def load_carry(directory, command):
    from runtime.combat_carry import CARRY_FRAMES, DISCHARGE_FRAME

    anchor = launcher.ANCHOR_PINS[launcher.CARRY]
    previous = previous_sha = None
    for frame in (*CARRY_FRAMES, DISCHARGE_FRAME):
        raw = (directory / f"{frame}-pre.cpu.json").read_bytes()
        pre = json.loads(raw)
        require(pre["epoch"] == frame, f"Wrong carry epoch at {frame}")
        if previous is None:
            require(digest(raw) == anchor, "Discharge carry has a different initial cut")
        else:
            carried = ("player", "thinkers", "rng", "sectors", "sentinel", "block_heads", "line_stamps")
            require(pre["provenance"]["source_sha256"]["cpu_poststate"] == previous_sha
                    and pre["validcount"] == previous["validcount"] + 1
                    and all(pre[key] == previous[key] for key in carried), f"Discharge carry lost its parent at {frame}")
        if frame == DISCHARGE_FRAME:
            return pre, digest(raw)
        post_raw = (directory / f"{frame}-post.cpu.json").read_bytes()
        post = json.loads(post_raw)
        expected = command if frame == CARRY_FRAMES[0] else "00000000"
        require(post["frame"] == frame and post["demo"]["command"] == launcher.command_fields(expected),
                f"Wrong carried command at {frame}")
        previous, previous_sha = post, digest(post_raw)


def compare_native(pre, post, evidence, native):
    from runtime.combat_attack_tic import native_window
    from runtime.combat_weapon import PLAYER_FIELDS

    frame = pre["epoch"]
    frames, pin = native_window(native, frame)
    rows = frames[frame]
    first_thinker = next(i for i, row in enumerate(rows) if row[:3] == ["FS_CALL", "before", "1"])
    events = [[tag, *map(int, words)] for tag, *words in rows[:first_thinker]
              if tag == "FS_RAND" or (tag.startswith("FP_") and tag != "FP_PLAYER")]
    require(gameplay_events(evidence["events"]) == gameplay_events(events),
            f"Ordered stock discharge and native events differ at {native}")
    native_words, = (list(map(int, row[2:])) for row in rows[:first_thinker] if row[:2] == ["FS_RNG", "tick-before"])
    native_entry = {"rndindex": native_words[0], "prndindex": native_words[1], "seeds": native_words[2:]}
    native_end = rng_carry(native_entry, events)
    require(rng_carry(pre["rng"], evidence["events"]) == post["rng"], "Stock discharge RNG carry differs")
    for point, state in (("before", pre), ("after", post)):
        words, = (row[2:] for row in rows[:first_thinker] if row[:2] == ["FP_PLAYER", point])
        observed = dict(zip(PLAYER_FIELDS, map(int, words), strict=True))
        verified = native_entry if point == "before" else native_end
        require(all(observed[key] == state["rng"][key] == verified[key] for key in ("rndindex", "prndindex"))
                and observed["validcount"] == state["validcount"], f"Stock discharge RNG or validcount differs at {point}")
    return {"trace_sha256": pin, "ordered_events": len(events),
            "weapon_rng_draws": sum(tag == "FS_RAND" for tag, *_ in events),
            "hit_events": [event for event in events if event[0] in ("FP_THING", "FP_HEALTH", "FP_WALL")],
            "rng_table_bytes_and_classes_match": True, "lcg_recurrence_checked_from_each_initial_seed": True,
            "initial_seed_genesis_matches": native_entry["seeds"] == pre["rng"]["seeds"],
            "validcount": [pre["validcount"], post["validcount"]]}


def gameplay_events(events):
    return [[*row[:4], row[-1]] if row[0] == "FS_RAND" else row for row in events]


def rng_carry(initial, events):
    # Doom compatibility returns the table byte and advances the LCG from
    # each process's own seed genesis. Preserve every bank from live carry.
    state = initial | {"seeds": initial["seeds"].copy()}
    for tag, *words in events:
        if tag == "FS_RAND":
            requested, bank, index, old, new, _ = words
            expected_bank = 48 if requested == 48 else 49
            field = "prndindex" if expected_bank == 48 else "rndindex"
            require(bank == expected_bank and index == (state[field] + 1) % 256
                    and old == state["seeds"][bank] and new == (old * 1664525 + 221297 + 2 * bank) % (1 << 32),
                    "Discharge RNG journal broke its compatibility recurrence")
            state[field], state["seeds"][bank] = index, new
    return state


def isolated(study, carry, output, *, position_cap, native_root=None, ray_receipts=None):
    from runtime import combat_discharge_world as world, combat_weapon
    from runtime.combat_carry import COAST, NATIVE_DIRECTORIES, ROUTES, weapon_phase
    from runtime.combat_hitscan import HitscanGraph

    graph = HitscanGraph(study)
    weapon = combat_weapon.WeaponGraph(study)
    combat = graph.combat | {"source": graph.source}
    retained = None
    if ray_receipts is not None:
        from runtime.combat_ray_fraction_stock import retained_intersector
        from runtime.combat_ray_stock import trace_world

        retained = retained_intersector(study, *ray_receipts)
    cases = {command: load_carry(carry / label, command) for label, command in ROUTES.items()}
    require(len({pin for _, pin in cases.values()}) == len(cases), "Expected distinct live discharge carries")
    weapon_packets = {}
    for command, (pre, _) in cases.items():
        _, terminal, packet_sha = weapon_phase(pre, COAST, weapon)
        require(terminal["discharge"] == 1, f"Carried weapon did not request discharge for {command}")
        weapon_packets[command] = packet_sha
    candidates = {}
    with stock_runs(graph, output, position_cap=position_cap) as run_case:
        for label, command in ROUTES.items():
            pre, pin = cases[command]

            def candidate(invoke):
                if retained is None:
                    return world.apply_discharge(pre, combat, evaluate=lambda live, factory: graph.discharge(
                        live, invoke, world_factory=factory))
                intersect, finish = retained(label, pin)
                result = world.apply_discharge(pre, combat, evaluate=lambda live, factory: graph.discharge(
                    live, invoke, world_factory=trace_world(factory, intersect)))
                finish()
                return result

            post, evidence = run_case(command, candidate)
            directory = output / label
            directory.mkdir()
            save_json(directory / "combat-cut.json", post)
            save_json(directory / "combat-evidence.json", evidence)
            candidates[command] = (post, evidence)

    comparisons = {}
    for label, command in ROUTES.items():
        pre, pin = cases[command]
        post, evidence = candidates[command]
        require((post, evidence) == world.apply_discharge(pre, combat), f"Source discharge differs for {command}")
        native = (compare_native(pre, post, evidence, native_root / NATIVE_DIRECTORIES[label])
                  if native_root is not None else None)
        directory = output / label
        comparisons[command] = {"pre_sha256": pin, "cpu_weapon_packet_sha256": weapon_packets[command],
                                "source_comparison_exact": True,
                                "stock_world_sha256": digest((directory / "combat-cut.json").read_bytes()),
                                "stock_events_sha256": digest((directory / "combat-evidence.json").read_bytes()),
                                "native": native}
    report = {"schema": "e1m4-discharge-stock-isolation-v1", "scope": "Hitscan and world scatter before thinker dispatch",
              "carry_origin": "Stock-layout CPU carry from the accepted tic 1020",
              "anchor_sha256": launcher.ANCHOR_PINS[launcher.CARRY], "cases": comparisons,
              "physical_receipt_sha256": digest((output / "discharge.verified.json").read_bytes())}
    if ray_receipts is not None:
        report["stock_ray_receipts_sha256"] = {
            key: digest((path / filename).read_bytes()) for key, path, filename in zip(
                ("geometry_preflight", "geometry_stock", "fraction_stock"), ray_receipts,
                ("ray.preflight.json", "ray.verified.json", "fraction.verified.json"), strict=True)
        }
    save_json(output / "isolation.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "carry", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--position-cap", type=int, default=launcher.FRAME_TARGET["positions"])
    parser.add_argument("--native-root", type=Path, help="Compare pinned PrBoom+ discharge events after stock publication")
    parser.add_argument("--ray-receipts", type=Path, nargs=3, metavar=("GEOMETRY_CPU", "GEOMETRY_STOCK", "FRACTION_STOCK"),
                        help="Use stock determinants and fractions for the live ordered intercept walk")
    args = parser.parse_args()
    report = isolated(args.study, args.carry, args.output.resolve(), position_cap=args.position_cap,
                      native_root=args.native_root, ray_receipts=args.ray_receipts)
    print(f"Verified {len(report['cases'])} isolated stock discharge cases at {args.output}")


if __name__ == "__main__":
    main()
