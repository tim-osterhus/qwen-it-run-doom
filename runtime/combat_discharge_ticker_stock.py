"""Run tic 1024 thinker and tail kernels from both physical discharge cuts."""

import argparse
from collections import Counter
from importlib import import_module
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np

from runtime import combat_attack_tic, combat_carry as carry, combat_discharge_callbacks as callbacks
from runtime import combat_collision_stock as collision, combat_sight_stock as sight
from runtime import combat_discharge_chain as chain
from runtime import combat_discharge_world as world
from runtime import combat_discharge_stock as hits, combat_windup_ticker_stock as windup
from runtime import interactive_player, interactive_ticker as ticker, stock_launcher as stock
from runtime.stock_session import digest, encode, read, require, save_exact


FRAME = carry.DISCHARGE_FRAME
SCHEMA = "e1m4-discharge-ticker-stock-v2"
SOURCE_CALLBACKS = ("A_Look", "A_Chase", "P_XYMovement")
ADDED_PORTS = (*callbacks.PORTS, *sight.PORTS, *collision.PORTS)


def compile_ticker(closure, pre, *, stock_sight=False, stock_collision=False, stock_chase=False, stock_replan=False,
                   extra_parts=()):
    kernels = world.ticker_kernels(closure, pre, stock_callbacks=True, stock_sight=stock_sight,
                                   stock_collision=stock_collision, stock_chase=stock_chase, stock_replan=stock_replan)
    kernels[2].extend(extra_parts)
    bundle, packing = (import_module(name) for name in ("chase_bundle", "ticker_bundle"))

    class TerminalTicker(bundle.ChaseBundle):
        def __init__(self):
            self.circuit, self.ports, self.outputs = packing.combine(kernels[2])
            terminal = self.ports["clock"].stages[-1]
            actions = tuple(name for name in self.circuit.actions if name != terminal) + (terminal,)
            self.wire = closure.base.STOCK.wire(self.circuit, actions, self.outputs)

    return TerminalTicker(), kernels


def load_cases(closure, carry_root, inputs, proof, linked_shots=None):
    pins = proof["receipt_sha256"]
    composed, shot, motion = (inputs / folder for folder in ("composed-stock-checked", "stock-isolated-1024", "stock-motion"))
    sealed = chain.pinned(composed / "comparison.json", pins["composed_comparison"])
    hits_receipt = chain.pinned(shot / "discharge.verified.json", pins["same_checkpoint_discharge"])
    require(digest((shot / "discharge.f16.bin").read_bytes()) == hits_receipt["stock_f16_sha256"]
            == hits_receipt["expected_all_groups_f16_sha256"], "The retained physical discharge packets changed")
    load_hits = chain.read_stock_hits(shot, carry_root)
    if linked_shots is not None:
        linked_raw = (linked_shots / "linked.verified.json").read_bytes()
        linked = read(linked_shots / "linked.verified.json")
        require(linked["schema"] == "stock-linked-shotgun-v1" and linked["stock_execution_verified"]
                and linked["runtime_revision"] == stock.REVISION, "Linked discharge needs a physical stock receipt")
        device = chain.pinned(linked_shots / "transport.verified.json", linked["transport_receipt_sha256"])
        require(device["stock_execution_verified"] and device["untouched_bonsai_same_history"]
                and device["base_checkpoint_sha256"] == stock.BASE_CHECKPOINT_SHA256,
                "Linked discharge changed pinned stock language")
    source, _, _ = closure.source_inputs()
    cases = {}
    for label, title in zip(carry.ROUTES, ("straight", "turned"), strict=True):
        directory, inlet = composed / label, motion / label
        candidate = read(directory / "candidate.json")
        pre_path = carry_root / label / f"{FRAME}-pre.cpu.json"
        pre = chain.pinned(pre_path, candidate["pre_sha256"])
        prior, parent = (read(pre_path.with_name(f"{FRAME - 1}-{suffix}.cpu.json")) for suffix in ("pre", "post"))
        require(pre == closure.next_state(prior, parent), f"The {label} prestate does not continue its carried branch")
        sealed_cut, sealed_events, evidence, post, trace = (
            chain.pinned(directory / f"{key}.json", candidate["outputs_sha256"][key])
            for key in ("player-cut", "events", "movement", "post", "ticker")
        )
        hits_cut, events = load_hits(label, pre, None)
        if linked_shots is not None:
            linked_case = linked["cases"][label]
            require(linked_case["pre_sha256"] == candidate["pre_sha256"], "Linked shot belongs to a sibling carry")
            fresh_cut = chain.pinned(linked_shots / f"{label}.cut.json", linked_case["cut_sha256"])
            fresh_events = chain.pinned(linked_shots / f"{label}.events.json", linked_case["events_sha256"])
            require((fresh_cut, fresh_events) == (hits_cut, events)
                    and linked_case["weapon_terminal"] == evidence["weapon_terminal"],
                    "Linked discharge changed the sealed gameplay cut or weapon terminal")
            hits_cut, events = fresh_cut, fresh_events
        motion_pin = pins[f"{title}_move"]
        receipt = chain.pinned(inlet / "stock-player.json", motion_pin)
        phase = chain.pinned(directory / "weapon-cut.json", receipt["weapon_phase_sha256"])
        row = (inlet / receipt["physical_kv_row"]).read_bytes()
        cut = chain.pinned(inlet / "post-player.json", receipt["post_player_sha256"])
        require(candidate["stock_hits"] and candidate["stock_motion"] and events == sealed_events
                and phase == chain.weapon_cut(hits_cut, evidence["weapon_terminal"], source)
                and cut == sealed_cut
                and receipt["frame"] == FRAME and receipt["effective_command"] == carry.COAST.hex()
                and receipt["schema"] == "e1m4-discharge-stock-player-v1"
                and receipt["parked_text_unchanged"] and receipt["cpu_both_orders_match"]
                and receipt["prestate_sha256"] == candidate["pre_sha256"]
                and receipt["movement_graph_sha256"] == evidence["movement_graph_sha256"]
                and receipt["cpu_stock_numeric_row_sha256"] == evidence["movement_row_sha256"]
                and receipt["physical_kv_row_sha256"] == digest(row)
                and receipt["post_player_sha256"] == candidate["outputs_sha256"]["player-cut"]
                and candidate["outputs_sha256"]["post"] == sealed[label]["render"]["poststate_sha256"],
                f"The {label} ticker inputs do not match the pinned physical shot and movement")
        cases[label] = {"inputs": (pre, cut, evidence, events), "expected": (post, trace),
                        "pins": {"prestate_sha256": candidate["pre_sha256"],
                                 "post_player_sha256": receipt["post_player_sha256"],
                                 "physical_player_row_sha256": receipt["physical_kv_row_sha256"],
                                 "player_receipt_sha256": motion_pin, "weapon_phase_sha256": receipt["weapon_phase_sha256"],
                                 "hits_receipt_sha256": pins["same_checkpoint_discharge"] if linked_shots is None
                                 else digest(linked_raw),
                                 "events_sha256": candidate["outputs_sha256"]["events"]}}
    return cases, sealed


def packet(width, fields, decoded):
    row = np.zeros(width, dtype="<f2")
    row[:len(fields)] = np.asarray([decoded[field] for field in fields], dtype=np.float32) / 256
    row[len(fields)] = 1
    return row


def evaluate(closure, kernels, case, backend, *, collision_journal=None):
    post, trace = world.ticker_cut(closure, *case["inputs"], kernels=kernels, backend=backend,
                                   collision_journal=collision_journal)
    expected_post, expected_trace = case["expected"]
    telemetry = {"positions", "total_positions", "ffn_rows"}
    semantics, reference = ({key: value for key, value in report.items() if key not in telemetry}
                            for report in (trace, expected_trace))
    unchanged_positions = {name: charged for name, charged in trace["positions"].items() if name not in ADDED_PORTS}
    require(encode(post) == encode(expected_post) and encode(semantics) == encode(reference)
            and unchanged_positions == expected_trace["positions"],
            "Terminal ticker differs from the sealed CPU world or event order")
    return post, trace


def qualify(closure, program, kernels, cases):
    source_ports = {name: (circuit, stages, fields) for _, circuit, ports in kernels[2] for name, stages, fields in ports}
    cpu_packet = import_module("thinker_program").cpu_packet
    width = closure.base.STOCK.dispatch.stock.HEAD
    for label, case in cases.items():
        calls = []

        def backend(name, words):
            circuit, stages, fields = source_ports[name]
            expected = cpu_packet(circuit, stages, fields, words)
            decoded = program.cpu(name, words)
            row = packet(width, fields, decoded)
            require(row.tobytes() == expected.tobytes() == cpu_packet(circuit, stages, fields, words, True).tobytes()
                    and decoded == program.cpu(name, words, reverse=True),
                    f"Relocated {label} terminal {name} differs from the source F16 packet")
            calls.append((name, words.copy(), decoded))
            return row

        case["cpu"] = evaluate(closure, kernels, case, backend)
        case["calls"] = calls
        case["positions"] = sum(len(program.ports[name].stages) for name, _, _ in calls)
        require(case["positions"] == case["cpu"][1]["total_positions"] + len(calls),
                f"The {label} ticker ledger omits a source or marshal position")


def native_checks(study, native_root, cases, publications, sealed):
    results = {}
    for label, (post, trace) in publications.items():
        pre, cut, evidence, events = cases[label]["inputs"]
        directory = native_root / carry.NATIVE_DIRECTORIES[label]
        native = world.compare_native(study, pre, cut, post, trace, events, directory, weapon_evidence=evidence)
        require(encode(native) == encode({key: value for key, value in sealed[label].items() if key != "render"}),
                f"The {label} terminal ticker differs from its pinned native window")
        results[label] = native
    return results


def verify_windup_link(closure, carry_root, windup_chain, output):
    """Bind retained tic 1023 ticker worlds to the physical terminal ticker's ingress."""
    proof = read(stock.ROOT / "evidence/stock-hardware/e1m4-first-discharge.json")
    chain_path, terminal_path = windup_chain / "chain.verified.json", output / "ticker.verified.json"
    windup_receipt, discharge = read(chain_path), read(terminal_path)
    last = windup_receipt["frames"][str(FRAME - 1)]
    parent = windup_chain / str(FRAME - 1)
    prior = chain.pinned(parent / "ticker.verified.json", last["receipt_sha256"])
    require(windup_receipt["schema"] == "e1m4-windup-ticker-stock-chain-v1"
            and windup_receipt["anchor_sha256"] == proof["anchor_sha256"]
            and windup_receipt["cpu_carry_comparison_sha256"] == prior["cpu_carry_comparison_sha256"]
            == proof["receipt_sha256"]["carry_comparison"]
            and prior["schema"] == "e1m4-windup-ticker-stock-v1"
            and discharge["schema"] == SCHEMA and prior["frame"] == FRAME - 1 and discharge["frame"] == FRAME
            and prior["stock_execution_verified"] and discharge["stock_execution_verified"]
            and prior["runtime_revision"] == discharge["runtime_revision"] == stock.REVISION,
            "Windup and discharge ticker receipts declare different stock chains")
    linked = {}
    for label in carry.ROUTES:
        previous = prior["cases"][label]
        terminal = discharge["cases"][label]
        before = chain.pinned(carry_root / label / f"{FRAME - 1}-pre.cpu.json",
                              previous["inputs_sha256"][f"{FRAME - 1}-pre.cpu.json"])
        after = chain.pinned(parent / label / "post-ticker.stock.json", previous["poststate_sha256"])
        successor_sha = digest(encode(closure.next_state(before, after)))
        require(successor_sha == windup_receipt["first_discharge_ingress_sha256"][label]
                == terminal["inputs_sha256"]["prestate_sha256"]
                == digest((carry_root / label / f"{FRAME}-pre.cpu.json").read_bytes())
                and previous["poststate_sha256"] == last["cases"][label]["poststate_sha256"],
                f"Physical windup {label} does not produce the terminal ticker ingress")
        linked[label] = {"prior_stock_poststate_sha256": previous["poststate_sha256"],
                         "discharge_prestate_sha256": successor_sha,
                         "discharge_poststate_sha256": terminal["poststate_sha256"]}
    result = {"schema": "e1m4-discharge-ticker-windup-link-v1", "frame": FRAME, "cases": linked,
              "windup_chain_sha256": digest(chain_path.read_bytes()), "windup_ticker_sha256": last["receipt_sha256"],
              "discharge_ticker_sha256": digest(terminal_path.read_bytes()), "stock_carry_ingress_exact": True}
    return carry.publish(output / "windup-link.verified.json", result)


def run_case(closure, program, kernels, case, engine):
    opening = engine.positions
    calls, terminals = iter(case["calls"]), []
    width = closure.base.STOCK.dispatch.stock.HEAD

    def backend(name, words):
        expected_name, expected_words, expected = next(calls, (None, None, None))
        port = program.ports[name]
        closing = engine.positions + len(port.stages)
        require(name == expected_name and words == expected_words and closing <= opening + case["positions"],
                f"Stock {name} ingress differs from the ordered CPU thinker trace")
        decoded, = program.physical(name, [words], engine)
        require(decoded == expected and engine.positions == closing,
                f"Stock {name} output differs from CPU at position {closing - 1}")
        terminals.append((closing - 1, program.circuit.actions[port.stages[-1]], name, expected))
        return packet(width, port.output, decoded)

    publication = evaluate(closure, kernels, case, backend)
    require(next(calls, None) is None and engine.positions == opening + case["positions"],
            "Stock ticker omitted a terminal or exceeded its sealed charge")
    require(publication == case["cpu"], "Stock ticker publication differs from the relocated CPU program")
    return publication, terminals


def physical_run(closure, program, kernels, cases, output):
    api, models = closure.base.STOCK.dispatch, closure.base.STOCK.stock_models
    base, shared = hits.pinned_model(api)
    library_pins = api.range_run.library_pins()
    positions = sum(case["positions"] for case in cases.values())
    executable, executable_pin, capacity = ticker.compact_transport(closure, positions)
    env = api.environment()
    env.pop("QWENPU_RENDER_DEFER_LANGUAGE", None)
    output.mkdir(parents=True, exist_ok=False)
    prefix, control = output / "ticker", output / "untouched.bus.json"
    terminals, publications, branch_reports = [], {}, {}
    started = perf_counter()
    with TemporaryDirectory(prefix="discharge-ticker-", dir=shared.parent) as directory:
        logical = Path(directory) / "ticker.gguf"
        with patch.object(models, "SHARED", shared):
            binding = program.export(base, logical)
        shard = read(logical.with_suffix(".shards.json"))
        primary = models.resolve(logical, binding["virtual_sha256"])
        require(shard["verified_base_sha256"] == stock.BASE_CHECKPOINT_SHA256
                and shard["shared_sha256"] == hits.transport.SHARED_SHA
                and Path(shard["language"]["path"]).samefile(shared), "Stock ticker changed the pinned Bonsai language")
        exported = perf_counter()
        carry.publish(output / "split-model.json", shard)
        with api.range_run.hardware_lock(), patch.multiple(api, BUS=executable, environment=lambda: env):
            opened = perf_counter()
            with api.bus(primary, program.circuit, prefix, wave_size=windup.WAVE) as engine:
                ready = perf_counter()
                for label, case in cases.items():
                    first, before = engine.positions, perf_counter()
                    publication, retained = run_case(closure, program, kernels, case, engine)
                    terminals.extend(retained)
                    publications[label] = publication
                    post, trace = publication
                    destination = output / label
                    destination.mkdir()
                    counts = Counter(name for _, _, name, _ in retained)
                    host = Counter(request["action"] for request in trace["callbacks"]
                                   if request["actor"] != 1 and request["action"] in SOURCE_CALLBACKS)
                    branch_reports[label] = {"inputs_sha256": case["pins"], "first_position": first,
                                             "positions": engine.positions - first,
                                             "positions_by_port": {name: count * len(program.ports[name].stages)
                                                                   for name, count in counts.items()},
                                             "retained_packets": len(retained), "host_callback_counts": dict(host),
                                             "wall_seconds": perf_counter() - before,
                                             "poststate_sha256": carry.publish(destination / "post-ticker.stock.json", post),
                                             "ticker_sha256": carry.publish(destination / "ticker.stock.json", trace)}
                snapshot = engine.snapshot()
            finished = perf_counter()
            with (output / "untouched.stderr.log").open("xb") as log:
                subprocess.run((executable, "--reference", api.NATIVE.RUNTIME, base, control), check=True,
                               timeout=45, env=env, stdout=subprocess.DEVNULL, stderr=log,
                               creationflags=subprocess.CREATE_NO_WINDOW)
    observed_path = prefix.with_suffix(".bus.json")
    observed, untouched = map(api.receipt, (observed_path, control))
    done = observed["complete"]
    require(engine.positions == engine.decode_calls == done["charged_positions"] == positions
            and observed["context"]["n_ctx"] == capacity
            and done["parked_text_unchanged"] and not done["deferred_language_handoff"]
            and observed["parked"]["text"] == untouched["parked"]["text"] and observed["handoff"] == untouched["handoff"],
            "Stock terminal ticker charge or Bonsai language control differs")
    for log in (prefix.with_suffix(".stderr.log"), output / "untouched.stderr.log"):
        require(f"using device CUDA0 ({hits.GPU})".encode() in log.read_bytes(), "Ticker did not use the pinned GTX 1080")
    save_exact(output / "ticker.snapshot.bin", snapshot)
    exact_f16 = windup.compare_packets(api, program, snapshot, terminals, prefix)
    callback_work = {"puff_z": "fixed-point Z integration",
                     "idle_look": "actor reset, sound target and sight request policy",
                     "chase_rng": "ordered RNG draws and carried seed updates"}
    look_host = "bearing, approximate distance, BSP sight and reference links"
    chase_host = "sight, movement decisions, collision and reference links"
    barrel_host = "barrel trial, friction and link updates"
    if "sight_gate" in program.ports:
        callback_work.update(sight_gate="REJECT, line occlusion and aperture tightening",
                             sight_slope="FixedDiv and slope clipping")
        look_host = "bearing, approximate distance, sight candidate traversal, stamps and reference links"
        chase_host = "missile sight scheduling, movement decisions, collision and reference links"
    if "collision_box" in program.ports:
        callback_work.update(collision_box="strict actor and linedef bounds and move clearance",
                             collision_diagonal="contact for the admitted diagonal slope",
                             barrel_motion="trial XY and friction-scaled momentum")
        sight_host = "missile sight scheduling" if "sight_gate" in program.ports else "sight"
        chase_host = f"{sight_host}, direction policy, collision candidate walks, sector heights and reference links"
        barrel_host = "collision candidate walks, sector heights, stamps and link updates"
    if "chase_entry" in program.ports:
        callback_work["chase_entry"] = "reaction and threshold timers, angle turn, missile sight and first move scheduling"
        sight_host = "BSP sight" if "sight_gate" not in program.ports else "sight candidate traversal"
        chase_host = f"melee distance gate, {sight_host}, direction selection, collision candidates, stamping and relink"
    if "chase_replan" in program.ports:
        callback_work.update(chase_replan="eligible diagonal and cardinal candidates, turnaround and axis preference",
                             chase_axis="RNG-dependent axis order and turnaround exclusion")
        chase_host = f"melee distance gate, {sight_host}, trial sequencing and XY operands, collision candidates, stamps and links"
    report = {"schema": SCHEMA, "frame": FRAME, "stock_execution_verified": True,
              "runtime": stock.RUNTIME, "runtime_revision": stock.REVISION, "gpu": hits.GPU,
              "prism_libraries": library_pins, "transport_sha256": executable_pin, "context": capacity,
              "base_checkpoint_sha256": stock.BASE_CHECKPOINT_SHA256, "shared_language_sha256": shard["shared_sha256"],
              "model_sha256": binding["virtual_sha256"], "primary_shard_sha256": shard["primary"]["sha256"],
              "ffn_rows": len(program.circuit.rows), "row_sha256": program.wire["row_sha256"],
              "positions": positions, "retained_packets": len(terminals), "decode_calls": engine.decode_calls,
              "snapshot_sha256": digest(snapshot), "exact_f16_sha256": exact_f16,
              "stock_bus_sha256": digest(observed_path.read_bytes()), "untouched_bus_sha256": digest(control.read_bytes()),
              "parked_text_unchanged": True, "untouched_bonsai_same_history": True,
              "stock_ports": list(program.ports), "host_source_callbacks": SOURCE_CALLBACKS,
              "stock_callback_work": callback_work,
              "host_callback_work": {"A_Look": look_host, "A_Chase": chase_host, "P_XYMovement": barrel_host},
              "whole_frame_stock_verified": False, "model_export_seconds": exported - started,
              "bus_ready_seconds": ready - opened, "bus_wall_seconds": finished - opened, "cases": branch_reports}
    return report, publications


def replay_collision(closure, program, kernels, cases, study, output, native_root):
    """Consume retained physical terminals in thinker order and compare detailed native trials."""
    receipt_path = output / "ticker.verified.json"
    receipt = read(receipt_path)
    snapshot = (output / "ticker.snapshot.bin").read_bytes()
    require(receipt["schema"] == SCHEMA and receipt["frame"] == FRAME and receipt["stock_execution_verified"]
            and receipt["runtime_revision"] == stock.REVISION and receipt["base_checkpoint_sha256"] == stock.BASE_CHECKPOINT_SHA256
            and receipt["stock_ports"] == list(program.ports) and receipt["row_sha256"] == program.wire["row_sha256"]
            and digest(snapshot) == receipt["snapshot_sha256"], "Collision replay uses a different stock ticker")
    meta, _, values = closure.base.STOCK.dispatch.physical.read_snapshot(snapshot)
    wire = program.wire["request"]
    require(len(meta) == receipt["retained_packets"] and digest(values.tobytes()) == receipt["exact_f16_sha256"],
            "Retained ticker F16 packets changed")
    ordered = iter(zip(meta, values[:, wire["group"]], strict=True))
    charge = 0

    def backend(name, _words):
        nonlocal charge
        retained = next(ordered, None)
        require(retained is not None, f"Collision replay exhausted the physical {name} packets")
        header, row = retained
        port = program.ports[name]
        charge += len(port.stages)
        require(header[[0, 4]].tolist() == [charge - 1, program.circuit.actions[port.stages[-1]]]
                and row[wire["tag_channel"]] == 1, f"Collision replay found a different physical {name} packet")
        tag = len(port.output)
        result = np.zeros_like(row)
        result[:tag], result[tag] = row[:tag], 1
        return result

    results = {}
    for label, case in cases.items():
        pins, trials = receipt["cases"][label], []
        require(case["pins"] == pins["inputs_sha256"] and charge == pins["first_position"],
                f"Collision replay ingress changed for {label}")
        post, trace = evaluate(closure, kernels, case, backend, collision_journal=trials)
        require(digest(encode(post)) == pins["poststate_sha256"] and digest(encode(trace)) == pins["ticker_sha256"],
                f"Collision replay published a different world for {label}")
        pre, cut, evidence, events = case["inputs"]
        directory = native_root / label
        native = world.compare_native(study, pre, cut, post, trace, events, directory, weapon_evidence=evidence)
        window, native_pin = combat_attack_tic.native_window(directory, FRAME)
        native_trials = collision.compare_trials(trials, window[FRAME], native["puff_native_ids"])
        barrel = post["thinkers"][str(events["hit_ids"][0])]["state"] if events["hit_ids"] else None
        results[label] = {"native_trace_sha256": native_pin, "poststate_sha256": pins["poststate_sha256"],
                          "ordered_trials": len(trials), "actor_candidates": sum(len(row["things"]) for row in trials),
                          "line_candidates": sum(len(row["lines"]) for row in trials),
                          "trial_reasons": dict(Counter(row["reason"] for row in trials)),
                          "trial_journal_sha256": carry.publish(output / label / "collision.trials.json", trials),
                          "native_move_journal_sha256": digest(encode(native_trials)),
                          "positions_by_port": {name: count for name, count in pins["positions_by_port"].items()
                                                if name in collision.PORTS},
                          "barrel": {key: barrel[key] for key in ("x", "y", "momx", "momy", "friction")}
                          if barrel else None}
    require(next(ordered, None) is None and charge == receipt["positions"], "Collision replay did not consume the full ticker")
    report = {"schema": "e1m4-discharge-stock-collision-native-v1",
              "physical_ticker_receipt_sha256": digest(receipt_path.read_bytes()),
              "terminal_f16_sha256": receipt["exact_f16_sha256"], "native_trials_match_exactly": True, "cases": results}
    carry.publish(output / "collision-native.verified.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "run", "replay-collision"))
    for name in ("study", "archive", "carry", "inputs"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--native-root", type=Path)
    parser.add_argument("--detailed-native-root", type=Path, help="Use the attack and yaw-attack observer directories")
    parser.add_argument("--prior-ticker-chain", type=Path, help="Bind the verified physical windup carry after the run")
    parser.add_argument("--stock-sight", action="store_true", help="Run admitted sight decisions on stock")
    parser.add_argument("--stock-collision", action="store_true", help="Run admitted collision and barrel decisions on stock")
    parser.add_argument("--stock-chase", action="store_true", help="Run admitted chase entry decisions on stock")
    parser.add_argument("--stock-replan", action="store_true", help="Also run admitted chase direction selection on stock")
    parser.add_argument("--linked-shots", type=Path, help="Bind the fresh physical weapon and discharge cuts")
    args = parser.parse_args()
    if args.mode != "check" and args.output is None:
        parser.error("--output is required for stock run or replay")
    if args.mode == "replay-collision" and args.detailed_native_root is None:
        parser.error("--detailed-native-root is required for collision replay")
    if args.mode != "replay-collision" and args.native_root is None:
        parser.error("--native-root is required for ticker check or run")
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    platform.uname()
    if args.mode != "run":
        sys.addaudithook(ticker.forbid_processes)
    interactive_player.load_research(args.study, args.archive, compiler=True)
    closure = ticker.research(args.study, args.archive)
    proof = read(stock.ROOT / "evidence/stock-hardware/e1m4-first-discharge.json")
    cases, sealed = load_cases(closure, args.carry, args.inputs, proof, linked_shots=args.linked_shots)
    if args.mode == "replay-collision":
        ports = read(args.output / "ticker.verified.json")["stock_ports"]
        require("collision_box" in ports, "Retained ticker did not invoke the stock collision ports")
        program, kernels = compile_ticker(closure, next(iter(cases.values()))["inputs"][0],
                                          stock_sight="sight_gate" in ports, stock_collision=True,
                                          stock_chase="chase_entry" in ports, stock_replan="chase_replan" in ports)
        report = replay_collision(closure, program, kernels, cases, args.study, args.output, args.detailed_native_root)
        print(f"Verified {sum(case['ordered_trials'] for case in report['cases'].values())} ordered physical collision trials")
        return
    program, kernels = compile_ticker(closure, next(iter(cases.values()))["inputs"][0], stock_sight=args.stock_sight,
                                      stock_collision=args.stock_collision, stock_chase=args.stock_chase,
                                      stock_replan=args.stock_replan)
    qualify(closure, program, kernels, cases)
    if args.mode == "run":
        report, publications = physical_run(closure, program, kernels, cases, args.output.resolve())
        native = native_checks(args.study, args.native_root, cases, publications, sealed)
        for label, result in native.items():
            report["cases"][label]["native"] = result
        carry.publish(args.output / "ticker.verified.json", report)
        if args.prior_ticker_chain is not None:
            verify_windup_link(closure, args.carry, args.prior_ticker_chain, args.output)
        print(f"Verified {report['retained_packets']} stock ticker packets in {report['positions']} positions", flush=True)
    else:
        native_checks(args.study, args.native_root, cases, {label: case["cpu"] for label, case in cases.items()}, sealed)
        print(f"CPU verified {len(cases)} ticker branches, {len(program.circuit.rows)} FFN rows, "
              f"and {sum(case['positions'] for case in cases.values())} stock positions", flush=True)


if __name__ == "__main__":
    main()
