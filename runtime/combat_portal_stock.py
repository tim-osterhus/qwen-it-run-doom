"""Verify live-height sound portal packets and traversal on stock Prism b12128."""

import argparse
from hashlib import sha256
from importlib import import_module
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np

from runtime import combat_portal as portal, stock_launcher as launcher
from runtime.build_forward_turn import require, save_json
from stock_draw.qualify import cpu_only


DOOR = "263"
DOOR_LINES = (1832, 1836, 1837, 1838)
SIGNED_OPEN_LINE = 90
TRAVERSAL_POSITION_CAP = 900


def prepare(graph, study, output):
    state, lines = portal.read_inputs(study)
    sectors = state["sectors"]

    def changed(floor, ceiling):
        return sectors | {DOOR: sectors[DOOR] | {"floorheight": floor * portal.FRACUNIT,
                                                  "ceilingheight": ceiling * portal.FRACUNIT}}

    require(sectors[DOOR] == changed(8, 8)[DOOR], "Anchor door heights changed")
    fixtures = (
        ("closed", sectors, (0, 0)),
        ("open", changed(8, 140), (1, 0)),
        ("crossed", changed(145, 160), (0, 0)),
    )
    abi = graph.abi()
    cases, expected_packets = [], []
    for index, (name, snapshot, sound_results) in enumerate(fixtures):
        rows = []

        def add(line, records, results, control):
            _, _, _, _, flags, _, front, back = lines[line]
            for blocks, result in enumerate(results):
                operands = portal.edge_operands(flags, front, back, records, blocks)
                rows.append({"line": line, "sectors": [front, back], "fixture": control, "operands": operands,
                             "expected": (result, blocks + operands[-2] if result else 0)})

        for line in DOOR_LINES:
            add(line, snapshot, sound_results if line in (1832, 1837) else (0, 0), name)
        add(SIGNED_OPEN_LINE, sectors, (1, 1), "unblocked-signed-floor")
        if name == "crossed":
            for line in (1832, 1837):
                add(line, changed(144, 160), (0, 0), "exact-touch")

        edges = [row["operands"] for row in rows]
        forward, reverse = (graph.packet(edges, reverse=reverse) for reverse in (False, True))
        sparse = graph.port.evaluate_packet(graph.circuit, portal.STAGES, portal.OUTPUTS, graph.inputs(edges))
        decoded = graph.decode(forward, len(edges))
        require(forward.tobytes() == reverse.tobytes() == sparse.tobytes()
                and decoded == [row["expected"] for row in rows], f"CPU portal fixture differs for {name}")
        portal.check_edges(zip(edges, decoded, strict=True))
        packet = np.zeros((graph.port.stock.GROUPS, graph.port.stock.HEAD), dtype="<f2")
        packet[abi["request"]["group"]] = forward
        expected_packets.append(packet)
        cases.append({"case": name, "first_position": index * abi["positions"],
                      "terminal_position": (index + 1) * abi["positions"] - 1,
                      "expected_f16_sha256": sha256(forward.tobytes()).hexdigest(), "rows": rows})

    packets = np.stack(expected_packets)
    proof = {"schema": "doom-sound-portal-stock-cpu-preflight-v1", "abi": abi, "cases": cases,
             "carry_sha256": launcher.ANCHOR_PINS[launcher.CARRY], "iwad_sha256": state["provenance"]["source_sha256"]["iwad"],
             "position_cap": len(cases) * abi["positions"], "stock_execution_verified": False,
             "expected_all_groups_f16_sha256": sha256(packets.tobytes()).hexdigest()}
    (output / "portal.expected.f16.bin").write_bytes(packets.tobytes())
    save_json(output / "portal.cpu.json", proof)
    return packets, proof


def traverse(state, lines, submit):
    sectors = state["sectors"]
    door = sectors[DOOR]
    require(door["floorheight"] == door["ceilingheight"], "Expected the carry door to be closed")
    opened = state | {"sectors": sectors | {DOOR: door | {"ceilingheight": 140 * portal.FRACUNIT}}}
    results = {}
    for name, current in (("closed", state), ("open", opened)):
        edges, batches = 0, 0

        def evaluate(batch):
            nonlocal edges, batches
            edges += len(batch)
            batches += 1
            return submit(batch)

        start = perf_counter()
        visits = portal.schedule(current, lines, evaluate)
        results[name] = {"ordered_visits": visits, "visits": len(visits), "edges": edges,
                         "invocations": batches, "positions": batches * len(portal.STAGES),
                         "wall_seconds": perf_counter() - start}
    require(int(DOOR) not in dict(results["closed"]["ordered_visits"])
            and dict(results["open"]["ordered_visits"]).get(int(DOOR)) == 1,
            "Physical alert did not respond to the live door ceiling")
    return results


def physical(graph, packets, proof, output, *, traversal=None):
    from runtime import combat_weapon_stock as transport

    api, models = (import_module(name) for name in ("stock_dispatch", "stock_models"))
    library_pins = api.range_run.library_pins()
    require(sha256(api.BUS.read_bytes()).hexdigest() == transport.BUS_SHA
            and api.NATIVE.RUNTIME.name == "b12128-runtime", "Stock feedback bus or runtime changed")
    inherited = transport.read(transport.STORAGE / transport.REFERENCE)
    base = Path(inherited["verified_base"]).resolve(strict=True)
    shared = (transport.STORAGE / "language-shared.gguf").resolve(strict=True)
    require(inherited["verified_base_sha256"] == api.NATIVE.ORIGINAL_SHA == launcher.BASE_CHECKPOINT_SHA256
            and inherited["shared_sha256"] == transport.SHARED_SHA
            and Path(inherited["language"]["shared"]).samefile(shared), "Stock language reference changed")
    abi = proof["abi"]
    export_started = perf_counter()
    with TemporaryDirectory(prefix="milestone3-portals-stock-", dir=transport.STORAGE) as stage:
        logical = Path(stage) / "portal.gguf"
        with patch.object(models, "SHARED", shared):
            shard = models.build_split(logical, graph.weights(), original=base, draft_count=abi["draft_count"])
        export_seconds = perf_counter() - export_started
        primary = models.resolve(logical, shard["original_monolith_sha256"])
        require(shard["verified_base_sha256"] == launcher.BASE_CHECKPOINT_SHA256
                and shard["shared_sha256"] == transport.SHARED_SHA
                and Path(shard["language"]["path"]).samefile(shared), "Stock split export changed pinned language")
        save_json(output / "split-model.json", shard)

        prefix = output / "portal"
        stock_env = api.environment()
        stock_env.pop("QWENPU_RENDER_DEFER_LANGUAGE", None)
        entries, terminal_positions, inputs, consumed = [], [], [], []
        traces = None
        started = perf_counter()
        with api.range_run.hardware_lock(), patch.object(api, "environment", return_value=stock_env):
            with api.bus(primary, graph.circuit, prefix) as engine:
                route = [*portal.STAGES[1:], portal.STAGES[-1]]

                def submit(edges):
                    require(engine.positions + len(route) <= proof["position_cap"], "Portal exceeded its position cap")
                    entry = graph.port.encode_feedback(abi, graph.inputs(edges))
                    entries.append(entry.tobytes())
                    for action, winner in zip(portal.STAGES, route, strict=True):
                        actual = engine.step(action, raw=entry if action == "entry" else None,
                                             keep=action == "terminal")
                        require(actual == winner and np.isfinite(engine.raw).all(),
                                f"Wrong action or nonfinite feedback after {action} at {engine.positions}")
                    terminal = engine.positions - 1
                    _, meta, fresh = transport.retained(api, engine)
                    require(len(fresh) == len(consumed) + 1 and meta[-1, 0] == terminal
                            and meta[-1, 4] == abi["terminal_action"], "Stale physical portal packet")
                    terminal_positions.append(terminal)
                    inputs.append(edges)
                    consumed.append(fresh[-1].tobytes())
                    return graph.decode(fresh[-1, abi["request"]["group"]], len(edges))

                if traversal is None:
                    for case in proof["cases"]:
                        require(engine.positions == case["first_position"], "Wrong portal entry position")
                        submit([row["operands"] for row in case["rows"]])
                else:
                    state, lines, _ = traversal
                    traces = traverse(state, lines, submit)
                snapshot, meta, values = transport.retained(api, engine)
                positions, calls = engine.positions, engine.decode_calls
            bus_seconds = perf_counter() - started

        (output / "portal.final.bin").write_bytes(snapshot)
        (output / "portal.f16.bin").write_bytes(values.tobytes())
        (output / "portal.entries.bin").write_bytes(b"".join(entries))
        require(meta[:, 0].tolist() == terminal_positions and np.all(meta[:, 4] == abi["terminal_action"])
                and values.tobytes() == b"".join(consumed), "Final F16 journal differs from packets consumed live")
        if traces is not None:
            packets = np.zeros_like(values)
            for i, edges in enumerate(inputs):
                oracle = graph.packet(edges)
                packets[i, abi["request"]["group"]] = oracle
                portal.check_edges(zip(edges, graph.decode(oracle, len(edges)), strict=True))
            (output / "portal.expected.f16.bin").write_bytes(packets.tobytes())
            closed_visits = traces["closed"]["ordered_visits"]
            native = portal.match_native(state, closed_visits, traversal[2])
            require([visit for visit in traces["open"]["ordered_visits"] if visit[0] != int(DOOR)] == closed_visits,
                    "Changed door ceiling unexpectedly altered other visits")
            proof |= {"traversals": traces, "native": native,
                      "schedule": "Host follows WAD line order depth first, suppressing sector revisits with no lower "
                                  "sound-block count. Fresh retained stock F16 packets provide edge admission and count.",
                      "native_observation_loaded_after_traversal": True,
                      "expected_all_groups_f16_sha256": sha256(packets.tobytes()).hexdigest()}
        else:
            require(terminal_positions == [case["terminal_position"] for case in proof["cases"]],
                    "Isolated terminal positions changed")
        require(values.tobytes() == packets.tobytes(), "Physical portal publication differs from CPU F16 bytes")
        observed = api.receipt(prefix.with_suffix(".bus.json"))
        done = observed["complete"]
        require(positions == calls == done["charged_positions"] == len(consumed) * len(portal.STAGES)
                and positions <= proof["position_cap"]
                and done["parked_text_unchanged"] and not done["deferred_language_handoff"],
                "Physical portal ledger or parked text changed")
        if traces is not None:
            require(sum(run["positions"] for run in traces.values()) == positions, "Traversal ledger changed")
        report = proof | {
            "schema": "doom-sound-portal-physical-stock-v1", "stock_execution_verified": True,
            "runtime_revision": launcher.REVISION, "prism_libraries": library_pins,
            "positions": positions, "decode_calls": calls, "stock_bus_seconds": done["seconds"],
            "bus_wall_seconds": bus_seconds, "export_seconds": export_seconds,
            "stock_bus_sha256": transport.BUS_SHA, "shared_language_sha256": transport.SHARED_SHA,
            "base_checkpoint_sha256": launcher.BASE_CHECKPOINT_SHA256,
            "model_sha256": shard["original_monolith_sha256"], "primary_shard_sha256": shard["primary"]["sha256"],
            "stock_f16_sha256": sha256(values.tobytes()).hexdigest(),
            "snapshot_sha256": sha256(snapshot).hexdigest(), "consumed_f16_packets": len(consumed),
            "parked_text_unchanged": True,
        }
        save_json(output / "portal.verified.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--physical", action="store_true")
    parser.add_argument("--footprint", type=Path, help="Run full stock traversals and compare the closed native visits")
    args = parser.parse_args()
    if args.footprint is not None and not args.physical:
        parser.error("--footprint requires --physical")
    if not args.physical:
        sys.addaudithook(cpu_only)
    graph = portal.PortalGraph(args.study)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    if args.footprint is not None:
        state, lines = portal.read_inputs(args.study)
        proof = {"abi": graph.abi(), "carry_sha256": launcher.ANCHOR_PINS[launcher.CARRY],
                 "iwad_sha256": state["provenance"]["source_sha256"]["iwad"],
                 "position_cap": TRAVERSAL_POSITION_CAP}
        report = physical(graph, None, proof, output, traversal=(state, lines, args.footprint))
        print(f"Stock verified {report['native']['native_rows_matched']} native visits "
              f"and the open ceiling control at {report['positions']} positions", flush=True)
        return
    packets, proof = prepare(graph, args.study, output)
    print(f"CPU qualified {len(packets)} portal packets at {output}", flush=True)
    if args.physical:
        report = physical(graph, packets, proof, output)
        print(f"Stock verified {len(packets)} portal packets at {report['positions']} positions", flush=True)


if __name__ == "__main__":
    main()
