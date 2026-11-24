"""Verify the carried E1M4 windup ticker on stock Prism b12128."""

import argparse
from copy import deepcopy
from importlib import import_module
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

from runtime import combat_carry as carry, interactive_player, interactive_ticker as ticker, stock_launcher as stock
from runtime.stock_session import digest, encode, read, require, save_exact


WAVE = 8
GPU = "NVIDIA GeForce GTX 1080"
EXPORT_SCHEMA = "doom-first-shot-ticker-split-export-v1"


def load_case(root, label, frame, seal, physical, prior_ticker):
    directory = root / label
    names = [f"{frame}-{suffix}.json" for suffix in ("pre.cpu", "player.cpu", "player-evidence", "ticker.cpu", "post.cpu")]
    if frame != carry.CARRY_FRAMES[0]:
        names += [f"{frame - 1}-pre.cpu.json", f"{frame - 1}-post.cpu.json"]
    raws = {name: (directory / name).read_bytes() for name in names}
    pins = {name: digest(raw) for name, raw in raws.items()}
    current, = (row for row in seal["frames"] if row["frame"] == frame)
    require(all(current[key] == pins[f"{frame}-{suffix}.cpu.json"] for key, suffix in (
        ("prestate_sha256", "pre"), ("ticker_sha256", "ticker"), ("poststate_sha256", "post"))),
            f"Windup carry differs from the sealed CPU comparison for {label}")
    if frame != carry.CARRY_FRAMES[0]:
        prior, = (row for row in seal["frames"] if row["frame"] == frame - 1)
        require(prior["prestate_sha256"] == pins[f"{frame - 1}-pre.cpu.json"]
                and prior["poststate_sha256"] == pins[f"{frame - 1}-post.cpu.json"],
                f"The previous {label} state differs from the sealed CPU comparison")
    prior_pin = None
    if prior_ticker is not None:
        config = prior_ticker / "ticker.verified.json"
        verified = read(config)
        prior_post = (prior_ticker / label / "post-ticker.stock.json").read_bytes()
        prior_sha = digest(prior_post)
        require(verified["schema"] == "e1m4-windup-ticker-stock-v1" and verified["stock_execution_verified"] is True
                and verified["frame"] == frame - 1 and verified["runtime_revision"] == stock.REVISION
                and verified["cases"][label]["poststate_sha256"] == prior_sha == pins[f"{frame - 1}-post.cpu.json"]
                and prior_post == raws[f"{frame - 1}-post.cpu.json"], f"Prior stock ticker differs for {label}")
        raws[f"{frame - 1}-post.cpu.json"] = prior_post
        prior_pin = digest(config.read_bytes())
    physical_pins = None
    cut_raw = raws[f"{frame}-player.cpu.json"]
    if physical is not None:
        inlet = physical / label / str(frame)
        receipt_path = inlet / "stock-player.json"
        stock_cut = (inlet / "post-player.json").read_bytes()
        receipt = read(receipt_path)
        verified_path = inlet / "verification.json"
        verified = read(verified_path)
        receipt_sha = digest(receipt_path.read_bytes())
        require(stock_cut == cut_raw and receipt["post_player_sha256"] == digest(stock_cut)
                and receipt["prestate_sha256"] == pins[f"{frame}-pre.cpu.json"]
                and receipt["frame"] == verified["frame"] == frame and verified["branch"] == label
                and receipt["effective_command"] == current["command_hex"]
                and receipt["schema"] == "e1m4-discharge-stock-player-v1" and receipt["cpu_both_orders_match"] is True
                and receipt["parked_text_unchanged"] is True
                and verified["schema"] == "doom-windup-stock-player-verification-v1"
                and verified["stock_player_sha256"] == receipt_sha and verified["independent_cpu_cut_exact"] is True
                and verified["cpu_comparison"]["cpu_evidence_sha256"] == pins[f"{frame}-player-evidence.json"],
                f"Stock player cut or receipt differs from the sealed carry for {label}")
        cut_raw = stock_cut
        physical_pins = {"post_player_sha256": digest(stock_cut), "receipt_sha256": receipt_sha,
                         "verification_sha256": digest(verified_path.read_bytes()),
                         "physical_kv_row_sha256": receipt["physical_kv_row_sha256"]}
    return raws, pins, cut_raw, physical_pins, prior_pin


def evaluate(closure, program, base, pre, cut, move, invoke, *, source_check):
    actor = cut["thinkers"]["1"]["state"]
    completed = closure.CompletedPlayerThinker(pre["epoch"], pre["thinkers"]["1"]["state"]["state"], actor["state"],
                                               actor["tics"], move["movement_row_sha256"])
    post, order, positions, journal = program.execute(
        pre, deepcopy(cut), completed, invoke, source_check=source_check, effective_command=cut["demo"]["command"])
    callbacks, trace = base.trace_packet(program, pre, post, order, journal)
    for field in ("shells", "extralight"):
        value = move["weapon_terminal"][field]
        require(post["player"].get(field, value) == value, f"Ticker changed the carried weapon {field}")
        post["player"][field] = value
    report = {"callbacks": callbacks, "trace": trace, "positions": dict(positions),
              "total_positions": positions.total(), "ffn_rows": len(program.circuit.rows),
              "row_sha256": program.wire["row_sha256"]}
    return encode(post), encode(report)


def qualify(closure, archive, root, model, frame, physical, prior_ticker):
    seal_path = root / "comparison.json"
    seal_raw = seal_path.read_bytes()
    seal_pin = read(stock.ROOT / "evidence/stock-hardware/e1m4-first-discharge.json")["receipt_sha256"]["carry_comparison"]
    require(digest(seal_raw) == seal_pin, "CPU carry comparison differs from the repository seal")
    seal = json.loads(seal_raw)
    manifest = read(model / "export.json")
    require(manifest["schema"] == EXPORT_SCHEMA and manifest["frame"] == frame and manifest["runtime"] == stock.RUNTIME,
            "Ticker export does not bind the pinned frame and runtime")
    cases = {}
    for label, command in carry.ROUTES.items():
        comparison = seal["cases"][label]
        require(comparison["frames"][0]["command_hex"] == command, f"Wrong windup branch for {label}")
        raw, pins, cut_raw, physical_pins, prior_pin = load_case(root, label, frame, comparison, physical, prior_ticker)
        require(all(pins[name] == pin for name, pin in manifest["inputs"][label].items()),
                f"{label} carry differs from the exported ticker inputs")
        pre_raw = raw[f"{frame}-pre.cpu.json"]
        pre, move = json.loads(pre_raw), json.loads(raw[f"{frame}-player-evidence.json"])
        cut = json.loads(cut_raw)
        expected = (raw[f"{frame}-post.cpu.json"], raw[f"{frame}-ticker.cpu.json"])
        if frame == carry.CARRY_FRAMES[0]:
            basis, basis_pin, _ = ticker.physical_parent(pre, pre_raw, archive / "frame-1020-integrated-reciprocal", closure)
        else:
            previous, basis = (json.loads(raw[f"{frame - 1}-{suffix}.cpu.json"]) for suffix in ("pre", "post"))
            basis_pin = pins[f"{frame - 1}-post.cpu.json"]
            require(encode(closure.next_state(previous, basis)) == pre_raw,
                    f"Tic {frame} does not continue the prior {label} poststate")
        calls = []
        with carry.ticker_program(closure, pre, basis, cut) as (program, base):
            require(program.wire["row_sha256"] == manifest["row_sha256"]
                    and len(program.circuit.rows) == manifest["ffn_rows"] <= base.STOCK.dispatch.stock.FFN
                    and (not cases or program.wire == next(iter(cases.values()))["program"].wire),
                    f"The carried {label} ticker does not match the exported layout")

            def invoke(name, batch):
                packets = [program.cpu(name, words) for words in batch]
                calls.append((name, deepcopy(batch), packets))
                return packets

            require(evaluate(closure, program, base, pre, cut, move, invoke, source_check=True) == expected,
                    f"CPU ticker poststate, events, or RNG differ for {label}")
        positions = sum(len(batch) * len(program.ports[name].stages) for name, batch, _ in calls)
        require(positions == comparison["frames"][frame - carry.CARRY_FRAMES[0]]["ticker_positions"],
                f"Wrong {label} position ledger")
        cases[label] = {"program": program, "pre": pre, "cut": cut, "move": move, "expected": expected,
                        "calls": calls, "positions": positions, "pins": pins, "physical_input": physical_pins,
                        "basis_sha256": basis_pin, "prior_stock_receipt_sha256": prior_pin}
    return cases, manifest, seal_pin


def run_case(closure, case, engine):
    program = case["program"]
    opening = engine.positions
    calls, terminals = iter(case["calls"]), []

    def invoke(name, batch):
        row = next(calls, None)
        require(row is not None, f"Stock ticker issued an unexpected {name} call")
        expected_name, expected_batch, expected_output = row
        entry = engine.positions
        require(name == expected_name and batch == expected_batch and entry + len(batch) * len(program.ports[name].stages)
                <= opening + case["positions"], f"Physical {name} ingress or position budget differs from the CPU carry")
        result = program.physical(name, batch, engine)
        require(result == expected_output, f"Stock {name} returned different ticker words at {entry}")
        port = program.ports[name]
        action = program.circuit.actions[port.stages[-1]]
        for index in range(0, len(batch), WAVE):
            chunk = expected_output[index:index + WAVE]
            closing = entry + len(chunk) * (len(port.stages) - 1)
            terminals.extend((closing + i, action, name, expected) for i, expected in enumerate(chunk))
            entry = closing + len(chunk)
        require(entry == engine.positions, f"Stock {name} charged more positions than the sealed CPU execution")
        return result

    with ticker.ticker_scope(closure, case["pre"]["epoch"], ticker.player_cell(case["cut"])) as base:
        post, report = evaluate(closure, program, base, case["pre"], case["cut"], case["move"], invoke, source_check=False)
    require(next(calls, None) is None and engine.positions == opening + case["positions"]
            and (post, report) == case["expected"], "Stock ticker poststate, callbacks, or ordered RNG differ from CPU")
    return post, report, terminals


def compare_packets(api, program, snapshot, terminals, prefix):
    import numpy as np

    meta, _, values = api.physical.read_snapshot(snapshot)
    expected_meta = [(position, action) for position, action, _, _ in terminals]
    require(meta[:, (0, 4)].tolist() == [list(row) for row in expected_meta], "Stock retained position or action differs")
    wire = program.wire["request"]
    expected = np.zeros_like(values, dtype="<f2")
    expected[:, wire["group"], wire["tag_channel"]] = 1
    for packet, (_, _, name, fields) in zip(expected, terminals, strict=True):
        words = [fields[key] for key in program.ports[name].output]
        packet[wire["group"], :len(words)] = np.asarray(words, dtype=np.float32) / wire["gain"]
    actual_raw, expected_raw = values.tobytes(), expected.tobytes()
    save_exact(prefix.with_suffix(".stock.f16.bin"), actual_raw)
    save_exact(prefix.with_suffix(".expected.f16.bin"), expected_raw)
    if actual_raw != expected_raw:
        for actual, want, (position, _, name, _) in zip(values, expected, terminals, strict=True):
            require(actual.tobytes() == want.tobytes(), f"Stock {name} F16 differs from CPU at {position}")
    return digest(actual_raw)


def stock_session(closure, api, primary, prefix, cases):
    program = next(iter(cases.values()))["program"]
    terminals, report_cases = [], {}
    started = perf_counter()
    with api.bus(primary, program.circuit, prefix, wave_size=WAVE) as engine:
        ready = perf_counter()
        for label, case in cases.items():
            started_case, beginning = perf_counter(), engine.positions
            post, report, branch = run_case(closure, case, engine)
            terminals.extend(branch)
            directory = prefix.parent / label
            directory.mkdir()
            save_exact(directory / "post-ticker.stock.json", post)
            save_exact(directory / "ticker.stock.json", report)
            report_cases[label] = {"inputs_sha256": case["pins"], "physical_player_cut": case["physical_input"],
                                   "basis_sha256": case["basis_sha256"], "session": prefix.name,
                                   "prior_stock_receipt_sha256": case["prior_stock_receipt_sha256"],
                                   "poststate_sha256": digest(post), "ticker_sha256": digest(report),
                                   "first_position": beginning, "positions": engine.positions - beginning,
                                   "retained_packets": len(branch), "wall_seconds": perf_counter() - started_case}
        snapshot = engine.snapshot()
    stock_seconds = perf_counter() - started
    save_exact(prefix.with_suffix(".snapshot.bin"), snapshot)
    return report_cases, (program, snapshot, terminals), {
        "positions": engine.positions, "decode_calls": engine.decode_calls, "retained_packets": len(terminals),
        "snapshot_sha256": digest(snapshot), "stock_wall_seconds": stock_seconds, "bus_ready_seconds": ready - started}


def physical_run(closure, model, output, cases, manifest, seal_pin, cpu_seconds):
    started = perf_counter()
    base = closure.base
    models, api = base.STOCK.stock_models, base.STOCK.dispatch
    frame = manifest["frame"]
    logical = model / f"ticker-{frame}.gguf"
    shard_path = logical.with_suffix(".shards.json")
    shard_raw = shard_path.read_bytes()
    split = read(shard_path)
    late = import_module("ticker_late")
    original = Path(split["verified_base"]).resolve(strict=True)
    shared = late.MODEL_STORAGE / "language-shared.gguf"
    primary = models.resolve(logical, manifest["virtual_sha256"])
    require(digest(shard_raw) == manifest["shards_sha256"] and not logical.exists()
            and split["verified_base_sha256"] == api.NATIVE.ORIGINAL_SHA == stock.BASE_CHECKPOINT_SHA256
            and split["shared_sha256"] == manifest["shared_language_sha256"] == late.SHARED_LANGUAGE_SHA
            and primary.samefile(split["primary"]["path"]) and shared.samefile(split["language"]["path"]),
            "Ticker split checkpoint or shared language changed")
    api.range_run.pinned(original, stock.BASE_CHECKPOINT_SHA256)
    library_pins = api.range_run.library_pins()
    positions = sum(case["positions"] for case in cases.values())
    executable, executable_pin, capacity = ticker.compact_transport(closure, max(case["positions"] for case in cases.values()))
    sessions = ({"ticker": cases} if positions <= capacity else
                {f"ticker-{label}": {label: case} for label, case in cases.items()})
    stock_env = api.environment()
    stock_env.pop("QWENPU_RENDER_DEFER_LANGUAGE", None)
    output.mkdir(parents=True, exist_ok=False)
    control = output / "untouched.bus.json"
    captures, report_cases = {}, {}
    binding_seconds = perf_counter() - started
    with api.range_run.hardware_lock(), patch.multiple(api, BUS=executable, environment=lambda: stock_env):
        for name, subset in sessions.items():
            branches, packets, ledger = stock_session(closure, api, primary, output / name, subset)
            report_cases.update(branches)
            captures[name] = packets, ledger
        reference_started = perf_counter()
        with (output / "untouched.stderr.log").open("xb") as log:
            subprocess.run((executable, "--reference", api.NATIVE.RUNTIME, original, control), check=True,
                           timeout=45, env=stock_env, stdout=subprocess.DEVNULL, stderr=log,
                           creationflags=subprocess.CREATE_NO_WINDOW)
        reference_seconds = perf_counter() - reference_started
    reference = api.receipt(control)
    device = f"using device CUDA0 ({GPU})".encode()
    require(device in (output / "untouched.stderr.log").read_bytes(), "Untouched Bonsai did not load on the GTX 1080")
    report_sessions = {}
    for name, (packets, ledger) in captures.items():
        prefix = output / name
        candidate_path = prefix.with_suffix(".bus.json")
        candidate = api.receipt(candidate_path)
        done = candidate["complete"]
        require(ledger["positions"] == done["charged_positions"] and candidate["context"]["n_ctx"] == capacity
                and done["parked_text_unchanged"] and not done["deferred_language_handoff"]
                and candidate["parked"]["text"] == reference["parked"]["text"] and candidate["handoff"] == reference["handoff"],
                "Stock ticker position ledger or Bonsai text parity differs")
        require(device in prefix.with_suffix(".stderr.log").read_bytes(), "Stock Bonsai did not load on the GTX 1080")
        report_sessions[name] = ledger | {"exact_f16_sha256": compare_packets(api, *packets, prefix),
                                         "stock_bus_sha256": digest(candidate_path.read_bytes())}
    require(sum(ledger["positions"] for ledger in report_sessions.values()) == positions,
            "Stock ticker sessions did not charge all carried positions")
    verified = {"schema": "e1m4-windup-ticker-stock-v1", "scope": "Isolated ticker from carried player cuts",
                "frame": frame, "stock_execution_verified": True, "stock_runtime": stock.RUNTIME,
                "ingress_provenance": {label: case["pre"]["provenance"].get("authority", "verified stock frame")
                                       for label, case in cases.items()},
                "runtime_revision": stock.REVISION, "gpu": GPU, "prism_libraries": library_pins,
                "transport_sha256": executable_pin, "context": capacity, "wave_size": WAVE,
                "base_checkpoint_sha256": stock.BASE_CHECKPOINT_SHA256, "model_sha256": manifest["virtual_sha256"],
                "primary_shard_sha256": split["primary"]["sha256"], "shared_language_sha256": split["shared_sha256"],
                "cases": report_cases, "cpu_carry_comparison_sha256": seal_pin, "positions": positions,
                "decode_calls": sum(ledger["decode_calls"] for ledger in report_sessions.values()),
                "retained_packets": sum(ledger["retained_packets"] for ledger in report_sessions.values()),
                "ffn_rows": manifest["ffn_rows"], "row_sha256": manifest["row_sha256"], "sessions": report_sessions,
                "cpu_qualification_seconds": cpu_seconds, "binding_seconds": binding_seconds,
                "untouched_reference_seconds": reference_seconds,
                "untouched_bus_sha256": digest(control.read_bytes()), "parked_text_unchanged": True,
                "untouched_bonsai_same_history": True}
    carry.publish(output / "ticker.verified.json", verified)
    return verified


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "archive", "carry", "model"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--frame", type=int, choices=carry.CARRY_FRAMES, default=carry.CARRY_FRAMES[-1])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--player-cuts", type=Path, help="Root of the verified stock player stages")
    parser.add_argument("--prior-ticker", type=Path, help="Verified stock ticker stage from the previous frame")
    parser.add_argument("mode", choices=("export", "check", "run"))
    args = parser.parse_args()
    if args.mode == "run" and args.output is None:
        parser.error("--output is required for run")
    if args.frame == carry.CARRY_FRAMES[0] and args.prior_ticker is not None:
        parser.error("The first windup ticker requires the pinned tic 1020 archive")
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    if args.mode != "run":
        import_module("numpy")
        platform.uname()
        sys.addaudithook(ticker.forbid_processes)
    model = args.model.resolve()
    if args.mode == "export":
        report = carry.export_shared_ticker(args.study, args.archive, args.carry, model, frame=args.frame)
        print(carry.publish(model / "export.json", report), flush=True)
        return
    started = perf_counter()
    interactive_player.load_research(args.study, args.archive, compiler=True)
    closure = ticker.research(args.study, args.archive)
    cases, manifest, seal_pin = qualify(closure, args.archive, args.carry, model, args.frame, args.player_cuts,
                                       args.prior_ticker)
    cpu_seconds = perf_counter() - started
    if args.mode == "run":
        report = physical_run(closure, model, args.output.resolve(), cases, manifest, seal_pin, cpu_seconds)
        print(f"Verified {report['retained_packets']} stock ticker packets in {report['positions']} positions", flush=True)
    else:
        print(f"CPU verified {len(cases)} ticker input cuts and {sum(case['positions'] for case in cases.values())} positions",
              flush=True)


if __name__ == "__main__":
    main()
