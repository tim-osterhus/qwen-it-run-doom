"""Qualify stock projection on the eight observed E1M4 combat camera poses."""

import argparse
from collections import Counter
from contextlib import contextmanager, nullcontext
import json
from pathlib import Path
import struct
from unittest.mock import patch

import numpy as np

from runtime.build_forward_turn import digest, require, save_json
from runtime.build_projection import (MAX_EXACT_SLOPE_DENOMINATOR, batches, build_tic, linked_packets,
                                      require_slope_domain, slope_denominator, slope_inputs)
from runtime.clip_feedback_transport import STUDY
from runtime.interactive_projection import bind, check_pin, compile_linked, export, renderer


BRANCHES = {"straight": "00000001", "yaw-minus-19": "0000ed01"}
FRAMES = tuple(range(1021, 1025))
CAMERA_FIELDS = ("x", "y", "angle", "pitch", "fixedcolormap", "viewz", "extralight")


def observed_cases(fixtures):
    seal_raw = (fixtures / "comparison.json").read_bytes()
    seal = json.loads(seal_raw)
    require(seal["schema"] == "e1m4-discharge-render-fixture-v1", "Expected the independently observed render fixtures")
    cases = {}
    for branch, attack in BRANCHES.items():
        records = seal["branches"][branch]
        require(tuple(row["frame"] for row in records) == FRAMES, f"Unexpected camera sequence for {branch}")
        for row in records:
            frame = row["frame"]
            name = f"{branch}-{frame}"
            raw = (fixtures / name / "observed-poststate.json").read_bytes()
            require(digest(raw) == row["poststate_sha256"], f"Observed camera fixture changed for {name}")
            state = json.loads(raw)
            camera = {key: state["player"][key] for key in CAMERA_FIELDS}
            require(state["epoch"] == frame and camera["pitch"] == 0, f"Wrong post-ticker camera for {name}")
            receipt = {"frame": frame, "poststate_sha256": digest(raw),
                       "command_hex": attack if frame == FRAMES[0] else "00000000"}
            cases[name] = (camera, receipt)
    return cases, digest(seal_raw)


def camera_hull(cameras, fine, unit):
    return {key: [min(camera[key] for camera in cameras) // step * step,
                  min(limit, (max(camera[key] for camera in cameras) // step + width) * step)]
            for key, step, width, limit in (("x", unit, 1, 0x7fffffff), ("y", unit, 1, 0x7fffffff),
                                            ("angle", fine, 64, 0xffffffff))}


def exact_pose(camera):
    return {key: [camera[key], camera[key]] for key in ("x", "y", "angle")}


def combat_domain(plan, camera):
    tiles = [tile for tile in plan["domains"] if all(lo <= camera[key] <= hi for key, (lo, hi) in tile.items())]
    require(len(tiles) == 1 and camera["pitch"] == 0, "Camera is outside its combat projection tile")
    return tiles[0]


@contextmanager
def stock_windows(study, manifest, angles, *, two_load=None, prime=None):
    serial = renderer(study)
    worker = serial.projection
    stage = worker.stage
    with bind(study, manifest, two_load=two_load) as plan:
        prepared = worker.prepare(manifest.parent, angles)
        if prime is not None:
            require(two_load is not None, "Screen projection priming requires the two-load checkpoint")
            _, _, graph, model, _ = prepared
            executable, prefix = prime
            api = stage.dispatch
            environment = api.environment() | {"QWENPU_RENDER_DEFER_LANGUAGE": "1"}
            with (api.range_run.hardware_lock(), patch.object(api, "BUS", executable),
                  patch.object(api, "environment", return_value=environment),
                  api.bus(model, graph.circuit, prefix, wave_size=32) as engine):
                require(engine.positions == engine.decode_calls == 0, "Primed projection performed guest work")
            receipt = api.receipt(prefix.with_suffix(".bus.json"))
            require(receipt["complete"]["charged_positions"] == 0, "Primed projection charged positions")

        def project(camera, prefix, points, selected):
            domain = combat_domain(plan, camera)
            # The enclosing dispatcher owns the hardware lock.
            with patch.object(stage.dispatch.range_run, "hardware_lock", nullcontext):
                result = worker.produce(camera, domain, manifest.parent, prefix, points, selected, angles,
                                        prepared=prepared)
            return result | {"manifest_sha256": digest(manifest.read_bytes())}

        yield project


def cpu_windows(study, manifest, angles):
    serial = renderer(study)
    stage, admit = serial.projection.stage, serial.admit
    from feedback import evaluate

    plan = json.loads(manifest.read_bytes())
    linked = compile_linked(stage, plan["domains"])
    require(linked.fit["row_sha256"] == plan["slope_screen"]["row_sha256"], "Combat projection circuit pin changed")
    atan = stage.atan_snap.build()
    seeds = stage.atan.seeds(atan, stage.atan.pages(angles.arctangent))
    cache = stage.atan.Cache(atan, stage.atan_snap.weights(atan), seeds)

    def project(camera, points, selected, *, reverse):
        domain = combat_domain(plan, camera)
        require_slope_domain(domain, points)
        rows = [slope_inputs(stage.slope, camera, group, domain) for group in batches(points, stage.slope.LANES)]
        slope_positions = len(rows) * len(linked.stages("slope"))
        packed, slope = linked_packets(stage, evaluate, linked, "slope", rows, reverse=reverse)
        slopes = [(row[i], row[i + 1]) for row in packed for i in range(0, len(row), 2)][:len(points)]
        atan_rows = [stage.atan_snap.run(atan, cache, stage.atan.inputs(group), reverse=reverse)
                     for group in batches(slopes, stage.atan.LANES)]
        require(all(row is not None for row in atan_rows), "Combat atan rejected a live slope terminal")
        bams = [word for row in atan_rows for word in row][:len(points)]
        pairs = admit.screen_pairs(selected, bams)
        rows = [stage.screen.inputs(camera["angle"], group) for group in batches(pairs, stage.screen.LANES)]
        packed, screen = linked_packets(stage, evaluate, linked, "screen", rows, reverse=reverse)
        windows = [row[i:i + 3] for row in packed for i in range(0, len(row), 3)][:len(pairs)]
        source_bams = [angles.point(x - camera["x"], y - camera["y"]) for x, y in points]
        require(slopes == [admit.slope_probe.source_slope(camera, point) for point in points]
                and bams == source_bams and admit.normalize_windows(windows) == admit.normalize_windows(
                    admit.source_windows(angles, camera, admit.screen_pairs(selected, source_bams))),
                "Combat stock-layout projection differs from the exact source")
        positions = {"slope": slope_positions,
                     "atan": len(seeds) + len(atan_rows) * len(stage.atan_snap.STAGES),
                     "screen": len(rows) * len(linked.stages("screen"))}
        return {"screen_by_pc": dict(zip(selected, windows, strict=True)), "positions": positions,
                "charged_positions": sum(positions.values()),
                "terminals": {"slope": digest(slope), "screen": digest(screen),
                              "atan": digest(b"".join(stage.atan.packet(row).tobytes() for row in atan_rows))}}

    return project


def arithmetic_edges(stage, admit, evaluate, linked, camera):
    domain = exact_pose(camera)
    high = (MAX_EXACT_SLOPE_DENOMINATOR << 8) + 255
    offsets = ((0, 0), (1, 511), (255, 512), (513, 511), (513, 513),
               (high - 256, high), (high, 1 - high), (high - 1, high), (-high, -high))
    points = [(camera["x"] + x, camera["y"] + y) for x, y in offsets]
    require(require_slope_domain(domain, points) == MAX_EXACT_SLOPE_DENOMINATOR, "Missing slope boundary control")
    expected = [admit.slope_probe.source_slope(camera, point) for point in points]
    entry = slope_inputs(stage.slope, camera, points, domain)
    packets = []
    for reverse in (False, True):
        (row,), f16 = linked_packets(stage, evaluate, linked, "slope", [entry], reverse=reverse)
        actual = list(zip(row[::2], row[1::2]))[:len(points)]
        require(actual == expected, "Stock slope differs from the source at an arithmetic boundary")
        packets.append(f16)
    require(packets[0] == packets[1], "Slope boundary packets depend on accumulation order")
    outside = [(camera["x"] + high + 1, camera["y"])]
    for check in (lambda: require_slope_domain(domain, outside), lambda: slope_inputs(stage.slope, camera, outside, domain)):
        try:
            check()
        except ValueError as error:
            require("exact stock slope range" in str(error), "Wrong slope boundary rejection")
        else:
            raise ValueError("Stock slope accepted a denominator above the precision guard")
    return {"point_count": len(points), "f16_sha256": digest(packets[0]), "one_past_bound_rejected": True}


def export_slope(study, stock_tile, output):
    serial = renderer(study)
    stage, admit = serial.projection.stage, serial.admit
    cpu_raw = (output / "projection.json").read_bytes()
    cpu = json.loads(cpu_raw)
    tile_raw = stock_tile.read_bytes()
    storage = json.loads(tile_raw)["model_storage"]
    domains = [hull["domain"] for hull in cpu["hulls"].values()]
    linked = compile_linked(stage, domains)
    require(linked.fit["row_sha256"] == cpu["slope_screen"]["row_sha256"], "Exported slope rows differ from CPU qualification")
    probes = {}
    for name, row in cpu["frames"].items():
        camera, point = row["camera"], tuple(row["wide_point"])
        key = (camera["x"], camera["y"], point)
        probe = probes.setdefault(key, {"camera": camera, "point": point, "frames": []})
        probe["frames"].append(name)
    require(len(probes) == len(FRAMES), "Expected four distinct combat slope operands")
    rows, expected = [], []
    for probe in probes.values():
        camera, point = probe["camera"], probe["point"]
        rows.append(linked.encode("slope", slope_inputs(stage.slope, camera, [point], exact_pose(camera))))
        expected.append(stage.slope.packet(admit.slope_probe.expected_wave(camera, [point])))
    ingress = np.stack(rows).tobytes()
    f16 = np.ascontiguousarray(np.stack(expected)[:, :stage.slope.TAG + 1]).tobytes()

    manifest = export(output / "checkpoint", study, storage, domains)
    manifest_raw = manifest.read_bytes()
    model = json.loads(manifest_raw)["slope_screen"]
    require(model["row_sha256"] == linked.fit["row_sha256"], "Exported checkpoint has different slope rows")
    for name, raw in (("wide-slope.inputs.f32", ingress), ("wide-slope.expected.f16", f16)):
        with (output / name).open("xb") as file:
            file.write(raw)
    receipt = {"cpu_report_sha256": digest(cpu_raw), "model_manifest_sha256": digest(manifest_raw),
               "stock_tile_sha256": digest(tile_raw), "allocated_primary_bytes": model["allocated_primary_bytes"],
               "ingress_sha256": digest(ingress), "expected_f16_sha256": digest(f16), "cases": list(probes.values())}
    save_json(output / "stock-export.json", receipt)
    return receipt


def prepare_carry_packets(study, output):
    serial = renderer(study)
    stage, admit = serial.projection.stage, serial.admit
    cpu_raw = (output / "projection.json").read_bytes()
    manifest_raw = (output / "checkpoint/projection.json").read_bytes()
    export_receipt = json.loads((output / "stock-export.json").read_bytes())
    require(digest(cpu_raw) == export_receipt["cpu_report_sha256"]
            and digest(manifest_raw) == export_receipt["model_manifest_sha256"], "Carried slope export changed")
    cpu, plan = json.loads(cpu_raw), json.loads(manifest_raw)
    linked = compile_linked(stage, plan["domains"])
    require(linked.fit["row_sha256"] == cpu["slope_screen"]["row_sha256"] == plan["slope_screen"]["row_sha256"],
            "Carried slope rows differ from CPU qualification")
    cases = {}
    for name, row in cpu["frames"].items():
        camera = row["camera"]
        points_raw = (output / name / "wad-points.bin").read_bytes()
        require(digest(points_raw) == row["files_sha256"]["wad-points.bin"], f"WAD point bank changed for {name}")
        case = cases.setdefault((camera["x"], camera["y"]), (camera, set(), {}))
        case[1].update(struct.iter_unpack("<ii", points_raw))
        case[2][name] = {"points": row["wall_points_and_box_corners"], "point_bank_sha256": digest(points_raw),
                         "point_above_legacy_max": row["wide_point"]}
    require(len(cases) == len(FRAMES), "Expected one shared camera position per combat tic")
    rows, expected, packets = [], [], []
    for camera, points, frames in cases.values():
        packet_start = len(rows)
        for wave in batches(sorted(points), stage.slope.LANES):
            rows.append(linked.encode("slope", slope_inputs(stage.slope, camera, wave, exact_pose(camera))))
            expected.append(stage.slope.packet(admit.slope_probe.expected_wave(camera, wave)))
        packets.append({"camera_xy": [camera["x"], camera["y"]], "point_count": len(points), "frames": frames,
                        "packet_start": packet_start, "packet_count": len(rows) - packet_start})
    ingress = np.stack(rows).tobytes()
    f16 = np.ascontiguousarray(np.stack(expected)[:, :stage.slope.TAG + 1]).tobytes()
    for name, raw in (("carry-slope.inputs.f32", ingress), ("carry-slope.expected.f16", f16)):
        with (output / name).open("xb") as file:
            file.write(raw)
    receipt = export_receipt | {"ingress_sha256": digest(ingress), "expected_f16_sha256": digest(f16), "cases": packets,
                                "packet_count": len(rows), "positions": len(rows) * len(stage.slope.STAGES)}
    save_json(output / "carry-slope-export.json", receipt)
    return receipt


def physical_slope(study, output, *, all_points=False):
    serial = renderer(study)
    stage = serial.projection.stage
    from projection_transport import checked_bus

    export_name, stem = ("carry-slope-export.json", "carry-slope") if all_points else ("stock-export.json", "wide-slope")
    export_receipt = json.loads((output / export_name).read_bytes())
    manifest_raw = (output / "checkpoint/projection.json").read_bytes()
    cpu_raw = (output / "projection.json").read_bytes()
    require(digest(manifest_raw) == export_receipt["model_manifest_sha256"]
            and digest(cpu_raw) == export_receipt["cpu_report_sha256"], "Physical slope input changed after export")
    cpu, plan = json.loads(cpu_raw), json.loads(manifest_raw)
    model_pin = plan["slope_screen"]
    linked = compile_linked(stage, plan["domains"])
    require(model_pin["row_sha256"] == linked.fit["row_sha256"] == cpu["slope_screen"]["row_sha256"],
            "Physical slope rows differ from CPU qualification")
    model = check_pin(stage.stock_models, model_pin)
    dispatch = stage.dispatch
    bus = checked_bus(study / "renderer/projection-ctx2048/projection_feedback_ctx2048.exe")
    prefix = output / stem
    ingress = prefix.with_suffix(".inputs.f32").read_bytes()
    f16 = prefix.with_suffix(".expected.f16").read_bytes()
    require(digest(ingress) == export_receipt["ingress_sha256"] and digest(f16) == export_receipt["expected_f16_sha256"],
            "Physical slope packets changed after export")
    count = export_receipt.get("packet_count", len(export_receipt["cases"]))
    rows = np.frombuffer(ingress, dtype="<f4").reshape(count, stage.stock.WIDTH)
    expected = np.frombuffer(f16, dtype="<u2").reshape(count, stage.slope.TAG + 1)
    with patch.object(dispatch, "BUS", bus), dispatch.range_run.hardware_lock():
        with dispatch.bus(model, linked.circuit, prefix, wave_size=32) as engine:
            terminals = stage.batch(engine, linked, "slope", rows)
            _, snapshot_sha = stage.packets(engine, linked.wires["slope"], "slope", prefix, terminals)
            positions = engine.positions
    snapshot = prefix.with_suffix(".slope.bin").read_bytes()
    meta, _, values = dispatch.physical.read_snapshot(snapshot)
    retained = {row[0]: i for i, row in enumerate(meta)}
    actual = values[[retained[p] for p in terminals], stage.slope.GROUP, :stage.slope.TAG + 1]
    np.testing.assert_array_equal(actual.view("<u2"), expected)
    bus_path = prefix.with_suffix(".bus.json")
    receipt = dispatch.receipt(bus_path)["complete"]
    require(receipt["charged_positions"] == positions == len(rows) * len(stage.slope.STAGES)
            and receipt["parked_text_unchanged"], "Wide slope physical position or parked-text receipt differs")
    result = export_receipt | {"stock_execution_verified": True, "positions": positions,
                               "physical_f16_sha256": digest(actual.tobytes()),
                               "snapshot_sha256": snapshot_sha, "bus_sha256": digest(bus_path.read_bytes())}
    if all_points:
        for case in result["cases"]:
            start = case["packet_start"]
            case["physical_f16_sha256"] = digest(actual[start:start + case["packet_count"]].tobytes())
    save_json(output / f"{stem}-verification.json", result)
    return result


def qualify(study, fixtures, output):
    serial = renderer(study)
    stage, admit = serial.projection.stage, serial.admit
    from feedback import evaluate

    cases, seal = observed_cases(fixtures)
    domains = {branch: camera_hull([cases[f"{branch}-{frame}"][0] for frame in FRAMES], admit.FINE, admit.F)
               for branch in BRANCHES}
    linked = compile_linked(stage, domains.values())
    angles = admit.cert.opaque.Angles(admit.cert.SOURCE, Counter())
    world = admit.cert.wad_map(angles)
    atan = stage.atan_snap.build()
    seeds = stage.atan.seeds(atan, stage.atan.pages(angles.arctangent))
    cache = stage.atan.Cache(atan, stage.atan_snap.weights(atan), seeds)
    output.mkdir()
    report = {"schema": "e1m4-combat-projection-v1", "stock_execution_verified": False, "fixture_seal_sha256": seal,
              "source_sha256": admit.cert.opaque.SOURCE_SHA, "wad_sha256": admit.cert.opaque.WAD_SHA,
              "legacy_wad_denominator_max": stage.slope.MAX_DENOMINATOR,
              "max_exact_slope_denominator": MAX_EXACT_SLOPE_DENOMINATOR,
              "slope_screen": {key: linked.fit[key] for key in ("ffn_rows", "ffn_capacity", "row_sha256")},
              "arithmetic_edges": arithmetic_edges(stage, admit, evaluate, linked, next(iter(cases.values()))[0]),
              "frames": {}, "hulls": {}}
    for name, (camera, receipt) in cases.items():
        trial = output / name
        pose = exact_pose(camera)
        row = build_tic(admit, stage, evaluate, linked, atan, cache, world, angles, camera, pose, receipt, trial)
        points = struct.iter_unpack("<ii", (trial / "wad-points.bin").read_bytes())
        wide = [point for point in points if slope_denominator(camera, point) > stage.slope.MAX_DENOMINATOR]
        require(len(wide) == 1, f"Wrong number of WAD points above the legacy maximum at {name}")
        point, = wide
        report["frames"][name] = row | {"wide_point": point, "wide_slope": admit.slope_probe.source_slope(camera, point)}
        print(name, row["pose_denominator_max"], row["wall_points_and_box_corners"], row["screen_windows"], flush=True)
    for branch, domain in domains.items():
        with admit.work_domain(domain):
            _, code = admit.compile_program(world, admit.traversal.compile_topology(world, angles))
            points, options = admit.project_options(world, code)
        report["hulls"][branch] = {"domain": domain, "denominator_max": require_slope_domain(domain, points),
                                   "point_count": len(points),
                                   "dynamic_station_pcs": [pc for pc, row in options.items() if len(row["options"]) > 1],
                                   "dynamic_side_pcs": [pc for pc, ins in enumerate(code) if ins.operation == admit.SIDE]}
    save_json(output / "projection.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=STUDY)
    parser.add_argument("action", choices=("qualify", "export", "prepare-carry", "stock"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--fixtures", type=Path)
    parser.add_argument("--stock-tile", type=Path, help="Existing tile with stock model storage pins for export")
    parser.add_argument("--all-points", action="store_true", help="Validate every carried point from the prepared banks")
    args = parser.parse_args()
    study, output = args.study.resolve(strict=True), args.output.resolve()
    if args.action == "qualify":
        require(args.fixtures is not None, "CPU qualification needs --fixtures")
        qualify(study, args.fixtures.resolve(strict=True), output)
    elif args.action == "export":
        require(args.stock_tile is not None, "CPU checkpoint export needs --stock-tile")
        print(json.dumps(export_slope(study, args.stock_tile.resolve(strict=True), output)))
    elif args.action == "prepare-carry":
        print(json.dumps(prepare_carry_packets(study, output)))
    else:
        print(json.dumps(physical_slope(study, output, all_points=args.all_points)))


if __name__ == "__main__":
    main()
