"""Publish ordered shotgun block cells from carried DDA operands on stock Prism."""

import argparse
from importlib import import_module
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from runtime import combat_carry, combat_discharge_stock as transport, combat_discharge_world as world
from runtime import combat_ray_fraction_stock as division, combat_ray_stock as geometry, stock_launcher
from runtime.stock_session import digest, encode, read, require
from stock_draw.qualify import bind_sources


UNIT = 1 << 16
AXES = ("x", "y")
AXIS_STEPS, PATH_STEPS = 16, 24
STAGES = ("entry", "floor", "rank", "prefix", "terminal")
INPUTS = tuple(f"{axis}_{name}" for axis in AXES for name in ("start", "end", "first_cross", "cross_step"))
OUTPUTS = ("count", *(f"{axis}_cell_{i}" for i in range(PATH_STEPS + 1) for axis in AXES))
HOST_OPERATIONS = ("ray endpoints and initial fixed-point DDA operands", "WAD and actor link reads",
                   "line admission and stamp writes", "intercept fractions' stable order", "slope operands")


def ingress(combat, ray, endx, endy, origin):
    x, y, dx, dy = ray
    require((x + dx, y + dy) == (endx, endy) and dx < 0 and dy < 0,
            "Blockmap packet needs an admitted southwest trace")
    starts = [(value - base) >> 7 for value, base in zip((x, y), origin, strict=True)]
    ends = [(value - base) >> 23 for value, base in zip((endx, endy), origin, strict=True)]
    cells = [value >> 16 for value in starts]
    steps = [start - end for start, end in zip(cells, ends, strict=True)]
    require(all(0 < step <= AXIS_STEPS for step in steps) and sum(steps) <= PATH_STEPS
            and all(-128 <= cell < 128 for cell in (*cells, *ends)), "Blockmap packet exceeds its traversal domain")
    data = {}
    for axis, start, end, along, across, other in zip(AXES, cells, ends, (dx, dy), (dy, dx), (1, 0), strict=True):
        cross_step = combat["fixed_div"](across, -along)
        first_cross = starts[other] + combat["fixed_mul"](starts[1 - other] & (UNIT - 1), cross_step)
        data.update({f"{axis}_start": start, f"{axis}_end": end,
                     f"{axis}_first_cross": first_cross, f"{axis}_cross_step": cross_step})
    return data


class BlockmapGraph:
    stages = STAGES

    def __init__(self, study, *, share_prefix_rows=False):
        study = study.resolve(strict=True)
        bind_sources(study)
        port = self.port = import_module("plane_requests")
        require(Path(port.__file__).resolve() == study.parent / "opaque3a/final/planes/plane_requests.py",
                "Wrong stock Requests compiler")
        self.combat = world.load_combat(study)
        c = self.circuit = port.Requests()
        for start, following in zip(STAGES, (*STAGES[1:], STAGES[-1]), strict=True):
            c.route(start, following)
        c.linear("prefix", {"x_start": 1, "y_start": 1, "x_end": -1, "y_end": -1}, {"count": 1}, 1)
        for axis, other in zip(AXES, reversed(AXES), strict=True):
            self.axis(c, axis, other, share_prefix_rows)
        c.seal(STAGES, INPUTS, OUTPUTS)
        self.row_sha = port.row_fingerprint(c)

    def axis(self, c, axis, other, share_prefix_rows):
        for i in range(AXIS_STEPS):
            cross, floor, rank, active = (f"{axis}_{name}_{i}" for name in ("cross", "floor", "rank", "active"))
            c.linear("entry", {f"{axis}_first_cross": 1, f"{axis}_cross_step": i}, {cross: 1})
            self.port.floor_power_two(c, "floor", {cross: 1}, UNIT, floor)
            # At this X step, i X moves and y_start - floor(y_intercept) Y
            # moves have already occurred. The same relation holds for Y.
            c.linear("rank", {f"{other}_start": 1, floor: -1}, {rank: 1}, self.port.BIAS + i)
            c.step("rank", {f"{axis}_start": 1, f"{axis}_end": -1}, i + 1, {active: 1})
            # Include prefix zero so a negative rank changes the initial
            # cell and fails the path validation, even if later ranks fill in.
            if share_prefix_rows:
                # Adjacent prefix counts share one hinge. Its value contributes
                # with opposite signs to the two surrounding output cells.
                terms = c.data("prefix", {rank: -512})
                selector = c.data("prefix", {active: 1})
                for offset in range(-1, PATH_STEPS + 1):
                    gate = terms | {0: 512 * offset / self.port.stock.ANCHOR}
                    outputs = {f"{axis}_cell_{cell}": sign / 512
                               for cell, sign in ((offset, -1), (offset + 1, 1))
                               if 0 <= cell <= PATH_STEPS}
                    c.row("prefix", gate, selector, c.output("prefix", outputs))
            else:
                for offset in range(PATH_STEPS + 1):
                    c.step("prefix", {rank: -1}, 1 - offset, {f"{axis}_cell_{offset}": -1}, selected=active)
        for offset in range(PATH_STEPS + 1):
            c.linear("prefix", {f"{axis}_start": 1}, {f"{axis}_cell_{offset}": 1}, 128)

    def abi(self):
        c, p = self.circuit, self.port
        terminal = c.actions["terminal"]
        return {"schema": "stock-southwest-blockmap-v1", "runtime": stock_launcher.RUNTIME,
                "width": p.stock.WIDTH, "ffn_capacity": p.stock.FFN, "ffn_rows": len(c.rows),
                "row_sha256": self.row_sha, "phase_ids": c.actions, "routes": c.next,
                "draft_count": len(c.actions), "entry_action": c.actions["entry"], "terminal_action": terminal,
                "entry_fields": INPUTS, "entry_lanes": [c.lane(name)[0] for name in INPUTS],
                "anchor_lanes": [0, 1], "anchor_values": [p.stock.FEEDBACK, 3 * p.stock.FEEDBACK],
                "raw_gain": p.STATE_GAIN, "positions": len(STAGES),
                "score_lanes": list(range(p.stock.SCORE, p.stock.SCORE + 7)),
                "request": {"group": 3, "gain": 256, "action": terminal,
                            "channels": list(range(len(OUTPUTS))), "tag_channel": len(OUTPUTS), "tag": 1,
                            "fields": [(name, 1) for name in OUTPUTS]}}

    def weights(self):
        return self.port.packet_weights(self.circuit, self.abi(), OUTPUTS)

    @staticmethod
    def inputs(values):
        require(set(values) == set(INPUTS) and all(type(value) is int for value in values.values()),
                "Invalid stock blockmap ingress")
        for axis in AXES:
            first, step = (values[f"{axis}_{key}"] for key in ("first_cross", "cross_step"))
            require(-4 * UNIT <= step < 0 and all(abs(value) < 1 << 22 for value in
                    (first, first + (AXIS_STEPS - 1) * step)), "Blockmap intercept exceeds exact stock feedback")
        return values

    def encode_feedback(self, values):
        return self.port.encode_feedback(self.abi(), self.inputs(values))

    def packet(self, values, *, reverse=False, full=True):
        return self.port.evaluate_packet(self.circuit, STAGES, OUTPUTS, self.inputs(values), reverse, full=full)

    def decode(self, packet):
        tag = len(OUTPUTS)
        require(packet.shape == (self.port.stock.HEAD,) and packet.dtype == np.dtype("<f2")
                and packet[tag] == 1 and not packet[tag + 1:].any(), "Malformed stock blockmap terminal")
        fields = packet[:tag].astype(np.float32) * 256
        require(np.all((0 <= fields) & (fields <= 255) & (fields == np.floor(fields))), "Invalid stock block cell")
        return dict(zip(OUTPUTS, map(int, fields), strict=True))


def cells(row, operands):
    count = row["count"]
    require(1 <= count <= PATH_STEPS + 1, "Stock blockmap yielded an invalid path length")
    path = [tuple(row[f"{axis}_cell_{i}"] - 128 for axis in AXES) for i in range(PATH_STEPS + 1)]
    start = tuple(operands[f"{axis}_start"] for axis in AXES)
    end = tuple(operands[f"{axis}_end"] for axis in AXES)
    require(path[0] == start and path[count - 1:] == [end] * (len(path) - count + 1)
            and all((x - xx, y - yy) in ((1, 0), (0, 1))
                    for (x, y), (xx, yy) in zip(path[:count - 1], path[1:count], strict=True)),
            "Stock blockmap ranks did not yield one legal advance per position")
    return path[:count]


def trace_world(factory, combat, walk, *, intersect=None, order=None):
    """Supply packet cells to the existing map and actor operand marshalling."""
    require(order is None or intersect is not None, "Blockmap interception ordering requires fraction packets")
    base = factory if intersect is None else geometry.trace_world(factory, intersect, order=order)
    source_globals = combat["ShotWorld"].trace.__globals__

    class BlockmapWorld(base):
        def trace(self, source, angle, distance):
            cached = None
            requests = 0

            def supply(ray, endx, endy, origin):
                nonlocal cached, requests
                key = ray, endx, endy, origin
                if cached is None:
                    cached = key, tuple(walk(*key))
                require(cached[0] == key, "Ray replay requested a different stock blockmap path")
                requests += 1
                return iter(cached[1])

            with patch.dict(source_globals, {"block_cells": supply}):
                result = super().trace(source, angle, distance)
            require(requests == (1 if intersect is None else 2), "Shot trace did not consume the stock blockmap path")
            return result

    return BlockmapWorld


def discharge(pre, combat, walk, intersect):
    source_discharge = combat["discharge"]

    def evaluate(state, factory):
        guest = trace_world(factory, combat, walk, intersect=intersect)
        with patch.dict(source_discharge.__globals__, {"ShotWorld": guest}):
            return source_discharge(state, combat["source"])

    return world.apply_discharge(pre, combat, evaluate=evaluate)


def branch(graph, pre, pin, bind, label, invoke):
    intersect, finish = bind(label, pin)
    journal = []

    def walk(ray, endx, endy, origin):
        data = ingress(graph.combat, ray, endx, endy, origin)
        path = cells(invoke(data), data)
        journal.append({"ray": ray, "end": (endx, endy), "origin": origin, "operands": data, "cells": path})
        return path

    result = discharge(pre, graph.combat, walk, intersect)
    fraction_ledger = finish()
    for call in journal:
        reference_path = list(graph.combat["block_cells"](call["ray"], *call["end"], call["origin"]))
        require(call["cells"] == reference_path, "Stock block cells differ from the pinned source traversal")
    require(journal and [list(cell) for call in journal for cell in call["cells"]] == result[1]["path_cells"],
            "Discharge journal omitted stock block cells")
    return result, journal, fraction_ledger


def controls(graph, journal, invoke):
    call = journal[0]
    x, y, dx, dy = call["ray"]
    # Advance the same ray origin toward the source's next X endpoint cell.
    ray = x, y, dx - 160 * UNIT, dy
    end = ray[0] + ray[2], ray[1] + ray[3]
    ingress_data = ingress(graph.combat, ray, *end, call["origin"])
    variant = cells(invoke(ingress_data), ingress_data)
    require(variant != call["cells"] and variant == list(graph.combat["block_cells"](ray, *end, call["origin"])),
            "Perturbed live ray did not change the stock block cell schedule")

    # X would have to move before the first cell, while Y is ranked second.
    # A prefix that aliases negative ranks with zero could accept this stall.
    stopped = {"x_start": 1, "x_end": 0, "x_first_cross": 2 * UNIT, "x_cross_step": -UNIT,
               "y_start": 1, "y_end": 0, "y_first_cross": 0, "y_cross_step": -UNIT}
    denied = invoke(stopped)
    try:
        cells(denied, stopped)
    except ValueError:
        pass
    else:
        raise ValueError("Stock blockmap accepted a stalled DDA as a legal prefix")
    return {"changed_ray": ray, "changed_cells": variant, "stalled_ranks_rejected": True, "positions": 2 * len(STAGES)}


def retained_walker(study, physical, fraction_stock):
    """Return bind(label, pre_sha256), which yields a walk callback and a finish check.

    Pass walk to trace_world alongside the intersect and order callbacks. Call
    finish after discharge to verify every retained physical ray was consumed.
    """
    graph = BlockmapGraph(study)
    qualification = read(physical / "blockmap.verified.json")
    require(qualification["schema"] == "stock-discharge-blockmap-qualification-v1"
            and qualification["stock_execution_verified"] and qualification["both_full_ffn_orders_exact"],
            "Blockmap replay requires a physical cell qualification")
    raw_receipt = (physical / "discharge.verified.json").read_bytes()
    receipt = json.loads(raw_receipt)
    fraction_sha = digest((fraction_stock / "fraction.verified.json").read_bytes())
    abi = graph.abi()
    require(qualification["stock_fraction_receipt_sha256"] == fraction_sha
            and qualification["physical_receipt_sha256"] == digest(raw_receipt)
            and receipt["stock_execution_verified"] and receipt["untouched_bonsai_same_history"]
            and receipt["runtime_revision"] == stock_launcher.REVISION
            and receipt["base_checkpoint_sha256"] == stock_launcher.BASE_CHECKPOINT_SHA256
            and encode(abi) == encode(receipt["abi"]) == encode(qualification["abi"]),
            "Blockmap replay requires matching physical cell and fraction proofs")
    raw_calls = (physical / "discharge.calls.json").read_bytes()
    raw_packets = (physical / "discharge.f16.bin").read_bytes()
    require(digest(raw_calls) == receipt["calls_sha256"]
            and digest(raw_packets) == receipt["stock_f16_sha256"] == receipt["expected_all_groups_f16_sha256"],
            "Retained blockmap calls or packets changed")
    stock, group = graph.port.stock, abi["request"]["group"]
    packets = np.frombuffer(raw_packets, dtype="<f2").reshape(-1, stock.GROUPS, stock.HEAD)
    calls = list(zip(json.loads(raw_calls), packets, strict=True))

    def bind(label, pre_sha256):
        pins = qualification["cases"][label]
        require(pre_sha256 == pins["pre_sha256"] and pins["positions"] == receipt["cases"][label]["positions"],
                "Blockmap replay belongs to a different carried branch")
        raw_paths = (physical / label / "blockmap.paths.json").read_bytes()
        require(digest(raw_paths) == pins["paths_sha256"], "Retained blockmap paths changed")
        journal = json.loads(raw_paths)
        case_calls = [(call, packet) for call, packet in calls if call["case"] == label]
        require(len(case_calls) == len(journal) == pins["rays"], "Retained blockmap omitted a ray")
        replay = iter(zip(case_calls, journal, strict=True))

        def walk(ray, endx, endy, origin):
            retained = next(replay, None)
            require(retained is not None, "Blockmap replay issued an unexpected path request")
            (call, packet), record = retained
            operands = ingress(graph.combat, ray, endx, endy, origin)
            require(list(ray) == record["ray"] and [endx, endy] == record["end"] and list(origin) == record["origin"]
                    and operands == call["operands"] == record["operands"]
                    and digest(packet.tobytes()) == call["f16_sha256"],
                    "Blockmap replay differs from its retained ray ingress")
            path = cells(graph.decode(packet[group]), operands)
            require([list(cell) for cell in path] == record["cells"], "Retained blockmap terminal changed")
            return path

        def finish():
            require(next(replay, None) is None, "Blockmap replay did not consume all retained terminals")
            return pins

        return walk, finish

    return bind


def run(args):
    graph = BlockmapGraph(args.study)
    bind = division.retained_intersector(args.study, args.geometry_preflight, args.geometry_stock, args.fraction_stock)
    fraction_path = args.fraction_stock / "fraction.verified.json"
    fraction_receipt = read(fraction_path)
    fraction_sha = digest(fraction_path.read_bytes())
    started = perf_counter()
    case_inputs = {label: transport.load_carry(args.carry / label, command)
                   for label, command in combat_carry.ROUTES.items()}

    def produce(run_case):
        results = {}
        for label, (pre, pin) in case_inputs.items():
            results[label] = run_case(label, lambda invoke: branch(graph, pre, pin, bind, label, invoke))
        checks = run_case("perturbed-operands", lambda invoke: controls(graph, results["attack"][1], invoke))
        return results, checks

    if args.physical_from is None:
        def cpu(label, candidate):
            def invoke(data):
                forward, reverse = graph.packet(data), graph.packet(data, reverse=True)
                require(forward.tobytes() == reverse.tobytes(), f"Stock blockmap FFN order changed for {label}")
                return graph.decode(forward)
            return candidate(invoke)

        args.output.mkdir(parents=True, exist_ok=False)
        results, checks = produce(cpu)
        preflight_sha = physical_sha = None
    else:
        seal_path = args.physical_from / "blockmap.verified.json"
        seal = read(seal_path)
        require(seal["schema"] == "stock-discharge-blockmap-qualification-v1"
                and seal["stock_execution_verified"] is False and seal["both_full_ffn_orders_exact"]
                and seal["stock_fraction_receipt_sha256"] == fraction_sha
                and encode(seal["abi"]) == encode(graph.abi()), "Stock blockmap seal used a different program")
        budget = sum(row["positions"] for row in seal["cases"].values()) + seal["controls"]["positions"]
        with transport.stock_runs(graph, args.output, position_cap=budget) as stock_run:
            results, checks = produce(stock_run)
        preflight_sha = digest(seal_path.read_bytes())
        physical_sha = digest((args.output / "discharge.verified.json").read_bytes())

    cases = {}
    for label, (result, journal, fraction_ledger) in results.items():
        pre, pin = case_inputs[label]
        cut, evidence = result
        native = transport.compare_native(pre, cut, evidence, args.native_root / combat_carry.NATIVE_DIRECTORIES[label])
        branch_out = args.output / label
        pins = geometry.publish_case(branch_out, result)
        require(all(pins[key] == fraction_receipt["cases"][label][key] for key in ("combat_cut_sha256", "events_sha256")),
                "Blockmap dispatch changed the retained combat cut or events")
        journal_bytes = encode(journal)
        (branch_out / "blockmap.paths.json").write_bytes(journal_bytes)
        cases[label] = pins | {"pre_sha256": pin, "rays": len(journal), "cells": len(evidence["path_cells"]),
                               "positions": len(journal) * len(STAGES), "paths_sha256": digest(journal_bytes),
                               "fraction_order_sha256": fraction_ledger["fraction_order_sha256"], "native": native}
    if physical_sha is not None:
        require(encode(cases) == encode(seal["cases"]) and encode(checks) == encode(seal["controls"]),
                "Physical blockmap schedule differs from checked stock-layout publication")
    report = {"schema": "stock-discharge-blockmap-qualification-v1", "abi": graph.abi(), "cases": cases,
              "controls": checks, "both_full_ffn_orders_exact": True, "host_operations": HOST_OPERATIONS,
              "stock_fraction_receipt_sha256": fraction_sha,
              "stock_execution_verified": physical_sha is not None, "preflight_sha256": preflight_sha,
              "physical_receipt_sha256": physical_sha, "wall_seconds": perf_counter() - started}
    (args.output / "blockmap.verified.json").write_bytes(encode(report))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "carry", "native-root", "geometry-preflight", "geometry-stock", "fraction-stock", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--physical-from", type=Path, help="Use the existing preflight on stock Prism")
    report = run(parser.parse_args())
    print({label: {key: case[key] for key in ("rays", "cells", "positions")} for label, case in report["cases"].items()})


if __name__ == "__main__":
    main()
