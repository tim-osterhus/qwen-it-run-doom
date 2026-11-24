"""Exercise shared E1M4 BSP controls from eight carried combat camera poses."""

import argparse
from collections import Counter
from importlib import import_module
from itertools import product
import json
import os
from pathlib import Path
import platform
import sys
from types import SimpleNamespace

from runtime import combat_carry, stock_launcher
from runtime.bsp_branch import ROW, UNIT, BranchGraph, option_rows
from runtime.build_forward_turn import require, save_json
from stock_draw import bsp
from stock_draw.qualify import bind_sources, cpu_only, digest, encode, read


SWITCH_NODES = {558, 568, 574}


def load_states(carry, discharge):
    carry_seal = read(carry / "comparison.json")
    require(carry_seal["schema"] == "doom-first-shot-carry-cpu-v1"
            and carry_seal["anchor_sha256"] == stock_launcher.ANCHOR_PINS[stock_launcher.CARRY],
            "Unexpected carried windup comparison")
    for branch, command in combat_carry.ROUTES.items():
        receipts = carry_seal["cases"][branch]["frames"]
        require([row["frame"] for row in receipts] == list(combat_carry.CARRY_FRAMES)
                and receipts[0]["command_hex"] == command, "Unexpected carried windup sequence")
        entries = [(carry / branch / f"{row['frame']}-post.cpu.json", row["poststate_sha256"]) for row in receipts]
        candidate = read(discharge / branch / "candidate.json")
        pre = carry / branch / f"{combat_carry.DISCHARGE_FRAME}-pre.cpu.json"
        require(candidate["pre_sha256"] == digest(pre.read_bytes()), "Discharge state has a different carried input")
        entries.append((discharge / branch / "post.json", candidate["outputs_sha256"]["post"]))
        for frame, (path, pin) in zip((*combat_carry.CARRY_FRAMES, combat_carry.DISCHARGE_FRAME), entries, strict=True):
            raw = path.read_bytes()
            require(digest(raw) == pin, f"Poststate SHA-256 differs for {branch} tic {frame}")
            state = json.loads(raw)
            require(state["frame"] == state["epoch"] == frame, f"Poststate epoch differs for {branch} tic {frame}")
            state["tail"] = {"animations": [(kind, index, value) for kind, _, _, _, index, value
                                            in state["tail_entry"]["animations"]]}
            yield branch, state, pin


def setup(study, states):
    bind_sources(study.resolve(strict=True))
    admit = import_module("branch_admission").admit
    frontend = import_module("frontend")
    angles = frontend.Angles(admit.cert.SOURCE, Counter())
    world = frontend.Map(admit.cert.WAD, states[0][1], angles)
    cameras = [camera_from(state) for _, state, _ in states]
    domain = {}
    for axis in "xy":
        words = [camera[axis] for camera in cameras]
        domain[axis] = [min(words) // UNIT * UNIT, -(-max(words) // UNIT) * UNIT]
    yaws = [camera["angle"] for camera in cameras]
    domain["angle"] = [min(yaws), max(yaws) + 64 * admit.FINE]
    with admit.work_domain(domain):
        topology = admit.traversal.compile_topology(world, angles)
        root, program = admit.compile_program(world, topology)
        points, options = admit.project_options(world, program)
    image = admit.code_bytes(program)
    code = tuple(ROW.iter_unpack(image))
    graph = BranchGraph(domain, code, world.nodes)
    require(len(code) <= 1 << admit.live_dispatch.DIGITS, "Shared program exceeds the stock dispatcher PC width")
    return admit, frontend, angles, domain, root, code, image, points, options, graph


def camera_from(state):
    return bsp.camera_from(state) | {"extralight": state["player"]["extralight"]}


def check_boundaries(admit, frontend, code, nodes, graph):
    boundaries = {}
    for axis, (lo, hi) in graph.domain.items():
        boundaries[axis] = sorted({lo, hi, *(
            whole + step for whole in range(lo, hi + 1, UNIT) for step in (-1, 0, 1, UNIT // 2)
            if lo <= whole + step <= hi)})
    samples = 0
    for x, y in product(boundaries["x"], boundaries["y"]):
        source = SimpleNamespace(x=x, y=y, work=Counter())
        data = graph.inputs({"x": x, "y": y})
        values = graph.decode(graph.packet(data))
        require(values == graph.decode(graph.packet(data, reverse=True)), "BSP boundary controls depend on row order")
        for kind, pc in graph.variables:
            _, flag, record, _, _ = code[pc]
            node = nodes[record]
            if kind == "side":
                expected = int(frontend.Renderer.side(source, node))
            else:
                expected = admit.station.source_station(tuple(v * UNIT for v in node[4 + flag * 4:8 + flag * 4]), x, y)
            require(values[f"{kind}:{pc}"] == expected, f"BSP boundary packet differs at PC {pc} for {(x, y)}")
        samples += 1
    return samples


def replay_case(admit, frontend, angles, domain, root, code, points, options, circuit, state, controls, *,
                reverse=False, sink=None, windows=None):
    camera = camera_from(state)
    world = frontend.Map(admit.cert.WAD, state, angles)
    selected = option_rows(options, controls)
    if windows is None:
        bams = [angles.point(px - camera["x"], py - camera["y"]) for px, py in points]
        pairs = admit.screen_pairs(selected, bams)
        windows = dict(zip(selected, admit.normalize_windows(admit.source_windows(angles, camera, pairs)), strict=True))
    require(windows.keys() == selected.keys(), "Projection terminals have different WAD program PCs")

    class Reference(admit.PackedPlanes):
        def __init__(self):
            super().__init__(world, angles, camera, state["tail"]["animations"])
            self.history = []

        def open_leaf(self, leaf):
            admit.ThreadedTraversal.open_leaf(self, leaf)

        def subsector(self, leaf):
            self.open_leaf(leaf)
            count, first = self.map.subsectors[leaf]
            for seg in range(first, first + count):
                self.add_seg(seg)

        def wall_range(self, seg, line, side, back, closed, first, end):
            super().wall_range(seg, line, side, back, closed, first, end)
            self.history.append((seg, first, end, self.solid | (((1 << end) - (1 << first)) if closed else 0)))

    class Live(admit.ThreadedTraversal):
        def __init__(self):
            super().__init__(world, angles, camera, state["tail"]["animations"], None, None, model=False)
            self.wall_ranges, self.clip_columns = [], []

        def draw_fragment(self, packet, side, back):
            super().draw_fragment(packet, side, back)
            first, end = packet.first, packet.end
            self.wall_ranges.append((packet.leaf, packet.seg, packet.linedef, first, end))
            row = self.ranges[-1]
            scale, step = row["scale"], row["scale_step"]
            self.clip_columns.extend((packet.seg, x, scale + (x - first) * step, step,
                                      self.top_clip[x], self.bottom_clip[x]) for x in range(first, end))

    with admit.work_domain(domain):
        live = Live()
        visits, fragments, actions, branches = bsp.replay_live(
            admit.live_dispatch, circuit, live, code, root, windows, controls, reverse, sink=sink, full=False)
    return Reference, live, visits, fragments, actions, branches, selected


def check_case(result, opcodes, code, root):
    Reference, live, visits, fragments, actions, branches, selected = result
    full = Reference()
    full.walk(len(full.map.nodes) - 1)
    require(full.history == fragments, "Live BSP wall ranges or occupancy differ from the unpruned source walk")
    fields = ("subsector_ids", "ranges", "runs", "solid", "top_clip", "bottom_clip")
    require(all(getattr(full, field) == getattr(live, field) for field in fields),
            "Live BSP leaves, wall runs or final clip differ from the unpruned source walk")

    threaded = Reference()
    reference_pcs, reference_control = bsp.source_control_trace(threaded, opcodes, code, root, UNIT)
    require(visits == reference_pcs and branches == reference_control and threaded.history == fragments,
            "Live BSP PC or branch successor differs from direct source evaluation")
    return {"visits": visits, "decisions": branches, "leaves": live.subsector_ids, "fragments": fragments,
            "wall_ranges": live.wall_ranges, "clip_columns_sha256": digest(encode(live.clip_columns)),
            "work_sha256": digest(encode(selected)), "positions": sum(actions.values()), "actions": dict(actions)}


def check_native(directory, frame, camera, scene):
    from runtime.combat_attack_tic import native_window
    from verify_evidence import one

    frames, pin = native_window(directory, frame)
    rows = frames[frame]
    require(list(map(int, one(rows, "OR_CAMERA")))[:6] ==
            [*(camera[key] for key in ("x", "y", "viewz", "angle")), 80, 50], "Native BSP camera differs")
    ranges = [tuple(map(int, row[1:6])) for row in rows if row[0] == "OR_RANGE"]
    columns = [tuple(map(int, row[3:7] + row[-2:])) for row in rows if row[0] == "OR_CLIP"]
    require(ranges and ranges == scene.wall_ranges, f"Ordered native wall ranges differ at tic {frame}")
    require(columns and columns == scene.clip_columns, f"Ordered native clip columns differ at tic {frame}")
    return {"trace_sha256": pin, "wall_ranges": len(ranges), "clip_columns": len(columns),
            "wall_ranges_sha256": digest(encode(ranges)), "clip_columns_sha256": digest(encode(columns))}


def evaluate(prepared, states, physical_controls=None, native_root=None):
    admit, frontend, angles, domain, root, code, image, points, options, graph = prepared
    dispatch = admit.live_dispatch.build(code, model_facts=True)
    nodes = frontend.Map(admit.cert.WAD, states[0][1], angles).nodes
    boundary_points = check_boundaries(admit, frontend, code, nodes, graph)
    frames, variation = {}, {node: set() for node in SWITCH_NODES}
    box_variation, station_variation = {}, {}
    prior = {}
    controls_receipts = {}
    for branch, state, pin in states:
        label = f"{branch}-{state['frame']}"
        operands = graph.inputs(camera_from(state))
        packets = (graph.packet(operands), graph.packet(operands, reverse=True), graph.packet(operands, full=False))
        require(all(packet.tobytes() == packets[0].tobytes() for packet in packets[1:]),
                f"BSP terminal depends on accumulation order at {label}")
        candidate = graph.decode(packets[0]) if physical_controls is None else physical_controls[label]
        controls = graph.controls(candidate)
        for pc, station in controls["box"].items():
            station_variation.setdefault(pc, set()).add(station)
        replay = (admit, frontend, angles, domain, root, code, points, options, dispatch, state)
        passes = [replay_case(*replay, controls, reverse=reverse) for reverse in (False, True)]
        results = [check_case(result, admit.live_dispatch.bsp, code, root) for result in passes]
        require(results[0] == results[1], f"BSP traversal depends on accumulation order at {label}")
        result = results[0]
        if native_root is not None:
            result["native"] = check_native(native_root / branch, state["frame"], camera_from(state), passes[0][1])
        for pc, kind, record, _, value, taken, _ in result["decisions"]:
            if kind == "side" and record in variation:
                variation[record].add(value)
            if kind == "box":
                box_variation.setdefault(pc, set()).add((value, taken))
        if branch in prior:
            stale = prior[branch]
            for kind in ("side", "box"):
                if kind in controls_receipts:
                    continue
                for pc, role, record, _, value, _, _ in result["decisions"]:
                    if role != kind or value == stale[kind][pc]:
                        continue
                    changed = controls | {kind: controls[kind] | {pc: stale[kind][pc]}}
                    _, _, visits, fragments, _, _, selected = replay_case(*replay, changed)
                    if kind == "box" or visits != result["visits"]:
                        controls_receipts[kind] = {"frame": label, "pc": pc, "record": record,
                                                  "live": value, "stale": stale[kind][pc],
                                                  "changed_visits": visits != result["visits"],
                                                  "changed_fragments": fragments != result["fragments"],
                                                  "changed_work": digest(encode(selected)) != result["work_sha256"]}
                        break
        prior[branch] = controls
        frames[label] = {"camera": camera_from(state), "poststate_sha256": pin,
                         "control_f16_sha256": digest(packets[0].tobytes()), "trace_sha256": digest(encode(result)), **result}
        print(f"{label}: {len(result['decisions'])} ordered branches, {len(result['fragments'])} wall fragments", flush=True)
    require(all(values == {0, 1} for values in variation.values())
            and any(len(stations) > 1 for stations in station_variation.values())
            and controls_receipts.get("side", {}).get("changed_visits")
            and controls_receipts.get("box", {}).get("changed_work"),
            f"Live branch work controls did not vary: {variation}, {controls_receipts}")
    return image, {
        "schema": "qwen-it-run-doom.combat-bsp-branch.v1", "runtime_target": stock_launcher.RUNTIME,
        "stock_execution_verified": physical_controls is not None, "domain": domain, "root_pc": root,
        "instructions": len(code),
        "projected_points": len(points), "program_sha256": digest(image), "abi": graph.abi(),
        "dispatcher_ffn_rows": len(dispatch.rows), "dispatcher_rows_sha256": digest(encode(dispatch.rows)),
        "scope": {"control": "stock physical F16" if physical_controls is not None else "CPU stock-layout FFN",
                  "dispatch": "CPU stock-layout FFN", "projection_and_recurrent_clip": "scalar source callback"},
        "source_sha256": digest(admit.cert.SOURCE.read_bytes()), "wad_sha256": digest(admit.cert.WAD.read_bytes()),
        "cpu_boundary_camera_count": boundary_points,
        "observed_node_sides": {node: sorted(values) for node, values in sorted(variation.items())},
        "observed_box_control": {pc: sorted(values) for pc, values in box_variation.items() if len(values) > 1},
        "box_station_publications": {pc: sorted(values) for pc, values in station_variation.items() if len(values) > 1},
        "stale_controls": controls_receipts, "cases": frames,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "carry", "discharge", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", action="store_true", help="Run the control packet on stock Prism b12128")
    parser.add_argument("--native-root", type=Path, help="Compare detailed PrBoom+ wall and clip traces")
    args = parser.parse_args()
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    platform.uname()
    if not args.device:
        sys.addaudithook(cpu_only)
    states = list(load_states(args.carry, args.discharge))
    prepared = setup(args.study, states)
    if args.device:
        from runtime.combat_discharge_stock import stock_runs

        graph = prepared[-1]
        controls = {}
        with stock_runs(graph, args.output, position_cap=len(states) * len(graph.stages)) as run_case:
            for branch, state, _ in states:
                label = f"{branch}-{state['frame']}"
                operands = graph.inputs(camera_from(state))
                controls[label] = run_case(label, lambda submit: submit(operands))
        image, report = evaluate(prepared, states, controls, args.native_root)
        report["physical_receipt_sha256"] = digest((args.output / "discharge.verified.json").read_bytes())
    else:
        image, report = evaluate(prepared, states, native_root=args.native_root)
        args.output.mkdir(parents=True)
    (args.output / "wad-program.bin").write_bytes(image)
    save_json(args.output / "bsp-branch.json", report)
    print(json.dumps({key: report[key] for key in ("domain", "instructions", "observed_node_sides", "stale_controls")}))


if __name__ == "__main__":
    main()
