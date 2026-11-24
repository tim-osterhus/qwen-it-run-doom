"""Build and CPU-check the b12128 slope, atan and screen projection for tics 1021–1022."""

import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
import struct
import sys
from unittest.mock import patch

import numpy as np

from runtime.build_forward_turn import ROOT, camera_domain, digest, require, save_json, sparse_rows


AXES = ("x", "y")
TOP_BYTES = tuple(f"camera_{axis}3" for axis in AXES)
CAMERA_FAULT = "camera_range_fault"
# A radix-four comparison or update sums terms bounded by 7*d + 2048,
# including the capped path's unconsumed numerator bits. With d < 2**21
# that sum is below the 24-bit exact integer limit in either FP32 order.
MAX_EXACT_SLOPE_DENOMINATOR = (1 << 21) - 1


def build_slope(kernel, domains):
    circuit = kernel.build()
    for axis, top_byte in zip(AXES, TOP_BYTES, strict=True):
        top_term = circuit.data("entry", {top_byte: -(1 << 16)})
        mid = circuit.lane(f"camera_{axis}1")[1]
        high = circuit.lane(f"camera_{axis}2")[1]
        for point in range(kernel.LANES):
            name, = kernel.fields(point, (f"{axis}_hi",))
            dst, src = circuit.lane(name)
            implicit = {src: 1, mid: -1, high: -256, 0: (2 << 16) / kernel.stock.ANCHOR}
            match = [up for _, up, down in circuit.phases["entry"]
                     if up == implicit and down == {dst: 1 / 128}]
            require(len(match) == 1, f"Original slope subtraction row changed for {name}")
            del match[0][0]
            match[0].update(top_term)

        # Compare the signed upper word before entering the quotient stages.
        lower = min(domain[axis][0] for domain in domains) >> 16
        upper = max(domain[axis][1] for domain in domains) >> 16
        circuit.invariant("entry", {f"camera_{axis}2": 1, top_byte: 256}, lower, upper, CAMERA_FAULT)

    old_route = circuit.phases["sign"].pop()
    require(circuit.next["sign"] == ("absolute",) and min(old_route[2]) >= kernel.stock.SCORE,
            "Original slope sign route changed")
    circuit.rows.remove(old_route)
    circuit.route("sign", "absolute", "fault", CAMERA_FAULT)
    return circuit


def slope_abi(kernel, circuit):
    wire = kernel.abi(circuit)
    del wire["camera_implicit_most_significant_byte"]
    fields = tuple(f"camera_{axis}{i}" for axis in AXES for i in range(4))
    fields += wire["entry_fields"][len(kernel.CAMERA):]
    return wire | {"entry_fields": fields, "entry_lanes": [circuit.lane(name)[0] for name in fields],
                   "camera_signed_byte_fields": TOP_BYTES}


def camera_in_domain(camera, domain):
    require(all(lo <= camera[key] <= hi for key, (lo, hi) in domain.items()),
            "Camera escaped its admitted projection tile")


def slope_denominator(camera, point):
    x, y = point
    return max(abs(x - camera["x"]), abs(y - camera["y"])) >> 8


def require_slope_domain(domain, points):
    denominator = max(slope_denominator({"x": x, "y": y}, point)
                      for point, x, y in product(points, domain["x"], domain["y"]))
    require(denominator <= MAX_EXACT_SLOPE_DENOMINATOR,
            f"Projection denominator {denominator} exceeds the exact stock slope range")
    return denominator


def slope_inputs(kernel, camera, points, domain):
    camera_in_domain(camera, domain)
    require(0 < len(points) <= kernel.LANES, "Point batch outside FFN lane capacity")
    require(all(slope_denominator(camera, point) <= MAX_EXACT_SLOPE_DENOMINATOR for point in points),
            "Point batch exceeds the exact stock slope range")
    data = {}
    for axis in AXES:
        value = camera[axis]
        data.update({f"camera_{axis}{i}": (value >> (8 * i)) & 255 for i in range(3)})
        data[f"camera_{axis}3"] = value >> 24
    padded = (*points, *((points[-1],) * (kernel.LANES - len(points))))
    for i, (x, y) in enumerate(padded):
        data.update(zip(kernel.fields(i, kernel.POINT), (*divmod(x, 256), *divmod(y, 256)), strict=True))
    return data


def batches(values, size):
    return [values[i:i + size] for i in range(0, len(values), size)]


def linked_packets(stage, evaluate, linked, role, entries, *, reverse):
    register = linked.registers[role]
    fields = linked.wires[role]["entry_fields"]
    ingress = [{register[name]: row.get(name, 0) for name in fields} for row in entries]
    outputs = [register[name] for name in linked.outputs[role]]
    decoded = evaluate(linked.circuit, linked.stages(role), ingress, outputs, reverse=reverse, full=True)
    kernel = getattr(stage, role)
    packets = [kernel.packet(row) for row in decoded]
    wire = linked.wires[role]["request"]
    for packet, row in zip(packets, decoded, strict=True):
        np.testing.assert_array_equal(packet[wire["channels"]].astype(np.float32) * wire["gain"], row)
        require(packet[wire["tag_channel"]] == wire["tag"], f"Wrong {role} F16 terminal tag")
    return decoded.tolist(), b"".join(packet.tobytes() for packet in packets)


def verify_guards(linked, stage, ingress, camera, domain):
    circuit = linked.circuit
    for limb in TOP_BYTES:
        # Swap the sign byte while leaving the lower three camera bytes intact.
        bad = ingress | {limb: -5 - ingress[limb]}
        for reverse in (False, True):
            sign, feedback = circuit.ffn(stage.phase("slope", "entry"), linked.fields("slope", bad), reverse, True)
            fault, _ = circuit.ffn(sign, feedback, reverse, True)
            require(fault == stage.phase("slope", "fault"), f"Slope accepted a corrupt signed byte at {limb}")
    for field, (lo, hi) in domain.items():
        for off in (lo - 1, hi + 1):
            try:
                camera_in_domain(camera | {field: off}, domain)
            except ValueError:
                continue
            raise ValueError(f"Projection admission accepted {field} outside the tile")


def build_tic(admit, stage, evaluate, linked, atan, cache, world, angles, camera, domain, receipt, output):
    tic = receipt["frame"]
    with admit.work_domain(domain):
        topology = admit.traversal.compile_topology(world, angles)
        root_pc, program = admit.compile_program(world, topology)
        points, options = admit.project_options(world, program)
    tile_denominator = require_slope_domain(domain, points)
    require(all(len(row["options"]) == 1 for row in options.values()), "Box station is not constant in the tile")
    for row in options.values():
        if row["operation"] == admit.BOX:
            start = 4 + 4 * row["flags"]
            bounds = tuple(v * admit.F for v in world.nodes[row["record"]][start:start + 4])
            station, = row["options"]
            require(admit.station.source_station(bounds, camera["x"], camera["y"]) == int(station),
                    f"Tic {tic} box station differs from source")

    source_slope = [admit.slope_probe.source_slope(camera, point) for point in points]
    source_bams = [angles.point(x - camera["x"], y - camera["y"]) for x, y in points]
    slope_entries = [slope_inputs(stage.slope, camera, wave, domain) for wave in batches(points, stage.slope.LANES)]
    verify_guards(linked, stage, slope_entries[0], camera, domain)
    audits = []
    for reverse in (False, True):
        packed, slope_f16 = linked_packets(stage, evaluate, linked, "slope", slope_entries, reverse=reverse)
        slopes = [tuple(row[i:i + 2]) for row in packed for i in range(0, len(row), 2)][:len(points)]
        require(slopes == source_slope, f"Tic {tic} stock slope differs from exact fixed-point arithmetic")

        waves = batches(slopes, stage.atan.LANES)
        atan_entries = [stage.atan.inputs(wave) for wave in waves]
        words = [stage.atan_snap.run(atan, cache, data, reverse=reverse) for data in atan_entries]
        require(all(wave is not None for wave in words), f"Tic {tic} atan faulted")
        bams = [bam for wave in words for bam in wave][:len(points)]
        require(bams == source_bams, f"Tic {tic} stock atan differs from source BAMs")
        atan_f16 = b"".join(stage.atan.packet(wave).tobytes() for wave in words)

        pairs = admit.screen_pairs(options, bams)
        screen_entries = [stage.screen.inputs(camera["angle"], wave) for wave in batches(pairs, stage.screen.LANES)]
        packed, screen_f16 = linked_packets(stage, evaluate, linked, "screen", screen_entries, reverse=reverse)
        windows = [tuple(row[i:i + 3]) for row in packed for i in range(0, len(row), 3)][:len(options)]
        require(admit.normalize_windows(windows) == admit.normalize_windows(admit.source_windows(angles, camera, pairs)),
                f"Tic {tic} stock screen windows differ from source")
        audits.append((atan_entries, screen_entries, slope_f16, atan_f16, screen_f16, windows))
    require(audits[0] == audits[1], f"Tic {tic} projection packets depend on accumulation order")
    atan_entries, screen_entries, slope_f16, atan_f16, screen_f16, windows = audits[0]

    output.mkdir()
    image = admit.code_bytes(program)
    (output / "wad-program.bin").write_bytes(image)
    (output / "wad-points.bin").write_bytes(b"".join(struct.pack("<ii", *point) for point in points))
    save_json(output / "screen-options.json", options)
    save_json(output / "cpu-screen-bank.json", {"camera": camera, "root_pc": root_pc,
              "wad_program_sha256": digest(image), "screen_by_pc": dict(zip(options, windows, strict=True))})
    positions = {}
    for role, entries, packets in (("slope", slope_entries, slope_f16), ("atan", atan_entries, atan_f16),
                                   ("screen", screen_entries, screen_f16)):
        if role == "atan":
            ingress = [stage.atan.encode(atan, row).tobytes() for row in entries]
            positions[role] = stage.atan.PAGE_COUNT + len(entries) * len(stage.atan_snap.STAGES)
        else:
            ingress = [linked.encode(role, row).tobytes() for row in entries]
            positions[role] = len(entries) * len(linked.stages(role))
        (output / f"{role}.inputs.f32").write_bytes(b"".join(ingress))
        (output / f"{role}.cpu-outputs.f16").write_bytes(packets)

    return {"frame": tic, "command_hex": receipt["command_hex"], "cpu_poststate_sha256": receipt["poststate_sha256"],
            "camera": camera, "domain": domain, "camera_signed_top_bytes": [camera[axis] >> 24 for axis in AXES],
            "wall_points_and_box_corners": len(points), "screen_windows": len(windows),
            "legacy_denominator_max": stage.slope.MAX_DENOMINATOR,
            "tile_denominator_max": tile_denominator,
            "pose_denominator_max": max(slope_denominator(camera, point) for point in points),
            "cpu_rounding_orders": 2, "corrupt_signed_byte_rejected_by_ffn": True, "outside_tile_rejected": True,
            "positions": positions, "files_sha256": {path.name: digest(path.read_bytes()) for path in sorted(output.iterdir())}}


def build(study, output, evidence=ROOT / "evidence"):
    renderer = study.resolve(strict=True) / "freeplay-cpu" / "renderer"
    sys.path.insert(0, str(renderer))
    import branch_admission as probe
    import stock_projection as projection
    from feedback import evaluate

    require(Path(probe.__file__).resolve().parent == renderer, "Wrong CPU renderer compiler")
    admit, stage = probe.admit, projection.stage
    receipts = json.loads((evidence / "two-command.json").read_bytes())["frames"]
    cameras = []
    for receipt in receipts:
        tic = receipt["frame"]
        raw = (evidence / f"{tic}-post.cpu.json").read_bytes()
        require(digest(raw) == receipt["poststate_sha256"], f"Unrecognized CPU poststate for tic {tic}")
        state = json.loads(raw)
        require(state["epoch"] == tic and state["player"]["pitch"] == 0, f"Wrong projection camera for tic {tic}")
        cameras.append({key: state["player"][key] for key in ("x", "y", "angle", "pitch", "fixedcolormap", "viewz")}
                       | {"extralight": 0})
    domains = [camera_domain(probe, camera, receipt) for camera, receipt in zip(cameras, receipts, strict=True)]
    kernel = stage.slope
    slope = build_slope(kernel, domains)
    wire = slope_abi(kernel, slope)
    with patch.multiple(kernel, build=lambda: slope, abi=lambda _: wire):
        linked = stage.link()
    linked.wires["slope"]["camera_signed_byte_fields"] = TOP_BYTES
    linked.fit.update(width=kernel.stock.WIDTH, raw_gain=kernel.STATE_GAIN,
                      anchor_lanes=wire["anchor_lanes"], anchor_values=wire["anchor_values"],
                      slope_guard={"fault_action": slope.actions["fault"], "tiles": domains})
    atan = stage.atan_snap.build()
    atan_wire = stage.atan_snap.abi(atan)
    angles = admit.cert.opaque.Angles(admit.cert.SOURCE, Counter())
    world = admit.cert.wad_map(angles)
    seeds = stage.atan.seeds(atan, stage.atan.pages(angles.arctangent))
    cache = stage.atan.Cache(atan, stage.atan_snap.weights(atan), seeds)

    output.mkdir()
    save_json(output / "slope-screen.abi.json", linked.fit)
    sparse_rows(output / "slope-screen.rows.json", linked.circuit, linked.fit)
    save_json(output / "atan.abi.json", atan_wire)
    sparse_rows(output / "atan.rows.json", atan, atan_wire)
    (output / "atan.seeds.f32").write_bytes(seeds.tobytes())
    result = {"schema": "qwen-it-run-doom.cpu-projection-build.v1", "runtime_target": "stock Prism b12128",
              "scope": "two pinned post-tic cameras and all WAD projection operands for their tiles",
              "stock_execution_verified": False, "frames": [],
              "stages": {"slope-screen": {key: linked.fit[key] for key in ("ffn_rows", "ffn_capacity", "row_sha256", "register_pairs")},
                         "atan": {key: atan_wire[key] for key in ("ffn_rows", "ffn_capacity", "row_sha256", "raw_work_lane_pairs")}},
              "files_sha256": {path.name: digest(path.read_bytes()) for path in sorted(output.iterdir())}}
    for camera, domain, receipt in zip(cameras, domains, receipts, strict=True):
        tic = receipt["frame"]
        report = build_tic(admit, stage, evaluate, linked, atan, cache, world, angles, camera, domain, receipt, output / str(tic))
        result["frames"].append(report)
        print(f"Tic {tic} matched {report['wall_points_and_box_corners']} slope and atan results and "
              f"{report['screen_windows']} screen windows", flush=True)
    result["atan_min_f16_selection_margin"] = cache.margin
    save_json(output / "build.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True, help="Path to the CPU-qualified Step 4B research tree")
    parser.add_argument("--output", type=Path, required=True, help="Fresh directory for staged circuit artifacts")
    parser.add_argument("--evidence", type=Path, default=ROOT / "evidence")
    args = parser.parse_args()
    build(args.study, args.output, args.evidence)
