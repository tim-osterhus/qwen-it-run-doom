"""Prepare native E1M4 door edge cases for the stock Prism b12128 feedback bus."""

import argparse
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np

from runtime import combat_door as door, stock_launcher as launcher
from runtime.build_forward_turn import require, save_json
from stock_draw.qualify import cpu_only


SECTOR, LINE = 263, 1832
CUTS = (
    ("opening", 1071), ("inactive-without-use", 1071),
    ("touch-top", 1136), ("overshoot-top", 1137),
    ("countdown", 1286), ("expire-wait", 1287), ("first-close", 1288),
    ("touch-floor", 1353), ("retire", 1354),
)


def prepare(graph, study, route, control, output):
    native_proof = door.qualify(graph, study, route, control)
    rows, _ = door.trace(route / "native.log.gz", native_proof["route_sha256"])
    selected = {(tic, phase): row for tic, phase, row in rows[SECTOR, LINE]}
    carry = json.loads(launcher.read_pinned(launcher.ROOT, launcher.CARRY))
    sector = carry["sectors"][str(SECTOR)]
    abi = graph.abi()
    previous = last_tic = None
    cases, entries, packets = [], [], []

    for i, (label, tic) in enumerate(CUTS):
        before, after = (selected[tic, phase] for phase in ("before", "after"))
        operands = door.native_inputs(before, sector["floorheight"])
        expected = {name: after[name] for name in door.OUTPUTS}
        inactive = label == "inactive-without-use"
        carried = not inactive and last_tic == tic - 1
        if inactive:
            operands["active"] = 0
            expected = native_proof["without_use_control"]["result"]
        if carried:
            require(operands | previous == operands, f"Native cuts do not carry into {label}")

        fields = graph.inputs(operands)
        forward, reverse = (graph.packet(operands, reverse=reverse) for reverse in (False, True))
        sparse = graph.port.evaluate_packet(graph.circuit, door.STAGES, door.OUTPUT_LANES, fields)
        require(forward.tobytes() == reverse.tobytes() == sparse.tobytes() and graph.decode(forward) == expected,
                f"Door fixture differs from native cut {label}")
        entry = graph.port.encode_feedback(abi, fields)
        packet = np.zeros((graph.port.stock.GROUPS, graph.port.stock.HEAD), dtype="<f2")
        packet[abi["request"]["group"]] = forward
        entries.append(entry)
        packets.append(packet)
        cases.append({"case": label, "leveltime": tic, "operands": operands, "output": expected,
                      "carried_from_previous": carried, "first_position": i * abi["positions"],
                      "terminal_position": (i + 1) * abi["positions"] - 1,
                      "expected_f16_sha256": sha256(forward.tobytes()).hexdigest()})
        previous, last_tic = expected, tic

    packets = np.stack(packets)
    proof = {"schema": "e1m4-door-stock-cpu-preflight-v1", "abi": abi, "cases": cases,
             "carry_sha256": launcher.ANCHOR_PINS[launcher.CARRY], "native_qualification": native_proof,
             "position_cap": len(cases) * abi["positions"], "stock_execution_verified": False,
             "expected_all_groups_f16_sha256": sha256(packets.tobytes()).hexdigest()}
    (output / "door.entries.bin").write_bytes(np.stack(entries).tobytes())
    (output / "door.expected.f16.bin").write_bytes(packets.tobytes())
    save_json(output / "door.cpu.json", proof)
    return packets, proof


def physical(graph, packets, proof, output):
    from runtime import combat_weapon_stock as transport

    api, models = (import_module(name) for name in ("stock_dispatch", "stock_models"))
    library_pins = api.range_run.library_pins()
    require(sha256(api.BUS.read_bytes()).hexdigest() == transport.BUS_SHA
            and api.NATIVE.RUNTIME.name == "b12128-runtime", "Stock door transport changed")
    inherited = transport.read(transport.STORAGE / transport.REFERENCE)
    base = Path(inherited["verified_base"]).resolve(strict=True)
    shared = (transport.STORAGE / "language-shared.gguf").resolve(strict=True)
    require(inherited["verified_base_sha256"] == api.NATIVE.ORIGINAL_SHA == launcher.BASE_CHECKPOINT_SHA256
            and inherited["shared_sha256"] == transport.SHARED_SHA
            and Path(inherited["language"]["shared"]).samefile(shared), "Stock door language reference changed")

    abi, cases = proof["abi"], proof["cases"]
    prefix = output / "door"
    stock_env = api.environment()
    stock_env.pop("QWENPU_RENDER_DEFER_LANGUAGE", None)
    with TemporaryDirectory(prefix="milestone3-door-stock-", dir=transport.STORAGE) as stage:
        logical = Path(stage) / "door.gguf"
        with patch.object(models, "SHARED", shared):
            shard = models.build_split(logical, graph.weights(), original=base, draft_count=abi["draft_count"])
        require(shard["verified_base_sha256"] == launcher.BASE_CHECKPOINT_SHA256
                and shard["shared_sha256"] == transport.SHARED_SHA
                and Path(shard["language"]["path"]).samefile(shared), "Stock door split changed pinned language")
        primary = models.resolve(logical, shard["original_monolith_sha256"])
        save_json(output / "split-model.json", shard)

        previous = None
        started = perf_counter()
        with api.range_run.hardware_lock(), patch.object(api, "environment", return_value=stock_env):
            with api.bus(primary, graph.circuit, prefix) as engine:
                route = [*door.STAGES[1:], door.STAGES[-1]]
                for index, case in enumerate(cases):
                    operands = case["operands"]
                    raw = operands | previous if case["carried_from_previous"] else operands
                    require(raw == operands and engine.positions == case["first_position"], "Stock door ingress differs")
                    entry = graph.port.encode_feedback(abi, graph.inputs(raw))
                    for action, expected in zip(door.STAGES, route, strict=True):
                        winner = engine.step(action, raw=entry if action == "entry" else None, keep=action == "terminal")
                        require(winner == expected and np.isfinite(engine.raw).all(), f"Wrong stock door action for {case['case']}")
                    snapshot, meta, values = transport.retained(api, engine)
                    (output / "door.final.bin").write_bytes(snapshot)
                    (output / "door.f16.bin").write_bytes(values.tobytes())
                    require(meta[:, 0].tolist() == [item["terminal_position"] for item in cases[:index + 1]]
                            and np.all(meta[:, 4] == abi["terminal_action"]) and values.tobytes() == packets[:index + 1].tobytes(),
                            f"Stock door terminal differs for {case['case']}")
                    previous = graph.decode(values[-1, abi["request"]["group"]])
                positions, decode_calls = engine.positions, engine.decode_calls
        bus_seconds = perf_counter() - started

        receipt = api.receipt(prefix.with_suffix(".bus.json"))["complete"]
        require(positions == decode_calls == proof["position_cap"] == receipt["charged_positions"]
                and receipt["parked_text_unchanged"] and not receipt["deferred_language_handoff"],
                "Stock door position ledger or parked language changed")
        report = proof | {"schema": "e1m4-door-physical-stock-v1", "stock_execution_verified": True,
                          "runtime_revision": launcher.REVISION, "prism_libraries": library_pins,
                          "stock_bus_sha256": transport.BUS_SHA, "stock_bus_seconds": receipt["seconds"],
                          "bus_wall_seconds": bus_seconds, "positions": positions, "decode_calls": decode_calls,
                          "model_sha256": shard["original_monolith_sha256"], "primary_shard_sha256": shard["primary"]["sha256"],
                          "shared_language_sha256": transport.SHARED_SHA, "base_checkpoint_sha256": launcher.BASE_CHECKPOINT_SHA256,
                          "stock_f16_sha256": sha256(values.tobytes()).hexdigest(), "snapshot_sha256": sha256(snapshot).hexdigest(),
                          "parked_text_unchanged": True}
        save_json(output / "door.verified.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "route", "control", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--physical", action="store_true")
    args = parser.parse_args()
    if not args.physical:
        sys.addaudithook(cpu_only)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    graph = door.DoorGraph(args.study)
    packets, proof = prepare(graph, args.study, args.route, args.control, output)
    print(f"CPU qualified {len(packets)} door packets for {proof['position_cap']} stock positions at {output}", flush=True)
    if args.physical:
        report = physical(graph, packets, proof, output)
        print(f"Stock verified {len(packets)} door packets at {report['positions']} positions")


if __name__ == "__main__":
    main()
