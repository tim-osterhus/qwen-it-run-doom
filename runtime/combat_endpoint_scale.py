"""Qualify the stock distance and endpoint scale workers from retained combat projection."""

import argparse
from collections import defaultdict
from functools import partial
from importlib import import_module
import os
from pathlib import Path
import platform
import struct
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np

from runtime import combat_bsp_branch as branch, stock_launcher
from runtime.build_forward_turn import require, save_json
from runtime.combat_bsp_dispatch_stock import stock_states, verify_bus
from runtime.combat_discharge_stock import GPU, pinned_model
from runtime.combat_projection_probe import FRAMES
from stock_draw.qualify import cpu_only, digest, read


SCALE_ROW = struct.Struct("<HBI")
BASIS_ROW = struct.Struct("<Hii")


def divided_cells(admit, extension, world, angles, camera, keys):
    cert = admit.cert
    q = cert.opaque
    positive, wide, expected = [], [], {}
    for seg, col in sorted(keys):
        record = world.seg_basis[seg]
        ray = angles.rays[col]
        dist = cert.source_distance(record, camera["x"], camera["y"])
        den = q.fixed_mul(dist, angles.sine[(q.A90 + ray) >> q.FINE_SHIFT])
        num = q.fixed_mul(angles.focal_y, angles.sine[((camera["angle"] + ray - record[5]) & q.U32) >> q.FINE_SHIFT])
        require(den > 0 and num < 8 * den, f"Unadmitted positive scale fraction for segment {seg} column {col}")
        coefficient, = struct.unpack("<H", struct.pack("<e", (1 << 24) / den))
        cell = cert.Cell(seg, col, den, den, num, num, coefficient)
        expected[seg, col] = max(256, q.fixed_div(num, den))
        try:
            fast = (num < den and expected[seg, col] <= cert.QMAX and cert.error_bound(cell) < 0.499)
        except AssertionError:
            fast = False
        require(fast or den <= extension.wide_scale.DENOMINATOR_MAX,
                f"No exact stock scale route for segment {seg} column {col}")
        (positive if fast else wide).append(cell)
    return positive, wide, expected


def grouped(rows):
    groups = defaultdict(list)
    for data, route, keys in rows:
        groups[route].append((data, keys))
    return groups


def calculate(admit, extension, atlas, joined, angles, camera, sectors, content, wide, *, reverse):
    from feedback import evaluate

    _, _, records, _, _, along, _ = content
    distance, scale, cells = admit.distance, extension.scale, extension.cells
    half, basis = {}, {}
    positions = {"distance": 0, "sine_seeds": len(cells.sine_payload(angles)), "scale": 0}
    for route, work in grouped(scale.atlas_rows(camera, records, along)).items():
        data, keys = zip(*work, strict=True)
        values = distance.run(atlas, data, route == distance.OBLIQUE_ALONG_PHASES, reverse=reverse, along=True)
        carry, wall_basis = scale.basis_values(keys, values, along)
        half.update(carry)
        basis.update(wall_basis)
        positions["distance"] += len(work) * len(route)

    sine = partial(cells.SineROM(angles).read, query_gain=extension.fused.QUERY_GAIN, compact_key=True)
    observed = {}
    for route, work in grouped(extension.rows(camera, sectors, content, half, wide)).items():
        data, keys = zip(*work, strict=True)
        octets = evaluate(joined, route, data, extension.fused.fast.OUTPUT, reverse=reverse, read=sine)
        require(np.all((octets >= 0) & (octets <= 255)), "Stock scale output contains a non-byte limb")
        values = octets.astype(np.uint8).reshape(-1, cells.LANES, 4).view("<u4")[:, :, 0]
        for group, wave in zip(keys, values, strict=True):
            observed.update((key, int(word)) for key, word in zip(group, wave[:len(group)], strict=True))
        positions["scale"] += len(work) * len(route)
    return observed, basis, positions


def prepare_case(admit, extension, frontend, angles, code, state, windows, endpoints, *, compiled=None):
    camera = branch.camera_from(state)
    world = frontend.Map(admit.cert.WAD, state, angles)
    keys = {(code[pc][2], col) for pc, (first, end, status) in windows.items()
            if code[pc][0] == admit.WALL and status == admit.screen_kernel.SHOW for col in range(first, end)}
    require(keys and endpoints.keys() <= keys, "Physical clip used a column outside the physical screen worklist")
    yaw_start = camera["angle"] // admit.FINE * admit.FINE
    tile = {axis: [camera[axis] // 2 * 2, (camera[axis] + 1) // 2 * 2] for axis in ("x", "y")}
    tile["angle"] = [yaw_start, yaw_start + 64 * admit.FINE]
    positive, wide, expected = divided_cells(admit, extension, world, angles, camera, keys)
    with admit.work_domain(tile):
        distance = admit.distance
        records = distance.records(world, [*positive, *wide])
        along = distance.along_records(world, records)
        bindings = [extension.cells.binding(angles, cell, world.seg_basis[cell.seg][5]) for cell in (*positive, *wide)]
        if compiled is None:
            atlas = distance.build(True, combined=True, along=True)
            joined = extension.join(angles)
        else:
            domain, atlas, joined = compiled
            require(tile == domain, "The emitted camera needs a different stock scale domain")
    content = (positive, [], records, bindings, world, along, {})
    return camera, world, tile, wide, expected, atlas, joined, content


def qualify_case(admit, extension, frontend, angles, domain, code, state, windows, endpoints):
    camera, world, tile, wide, expected, atlas, joined, content = prepare_case(
        admit, extension, frontend, angles, code, state, windows, endpoints)
    positive = content[0]
    distance = admit.distance
    result, reverse = [calculate(admit, extension, atlas, joined, angles, camera, state["sectors"], content,
                                 wide, reverse=backward) for backward in (False, True)]
    require(result == reverse, "Distance or endpoint scale depends on FFN accumulation order")
    scales, basis, positions = result
    require(scales == expected and all(scales[key] == value for key, value in endpoints.items()),
            "Stock-layout scale differs from the source or from exact published clip endpoints")
    reference = extension.cells.basis
    require(all(words == reference.operands(camera, reference.read_basis(world, seg)) for seg, words in basis.items()),
            "Stock-layout wall basis differs from source")
    # The old eight-camera hull allows the camera on both sides of some
    # segments. Those records must be rejected before they enter the divider.
    excluded = []
    with admit.work_domain(domain):
        first_cells = {cell.seg: cell for cell in (*positive, *wide)}
        for seg in sorted({segment for segment, _ in endpoints}):
            try:
                distance.records(world, [first_cells[seg]])
            except AssertionError:
                excluded.append(seg)
    require(excluded, "The shared hull did not exercise the signed-distance admission control")
    return scales, basis, {
        "domain": tile, "shared_hull_rejected_segments": excluded, "scale_cells": len(scales),
        "wide_cells": len(wide), "wall_basis_records": len(basis), "verified_recurrent_endpoints": len(endpoints),
        "positions": positions, "charged_positions": sum(positions.values()),
        "row_sha256": {"distance": distance.abi(atlas, True, True, True)["row_sha256"],
                       "scale": extension.abi(joined)["row_sha256"]},
    }


def carried_inputs(states, dispatch, image):
    receipt_path = dispatch / "dispatch.verified.json"
    receipt = read(receipt_path)
    require(receipt["schema"] == "e1m4-recurrent-dispatch-stock-v1"
            and receipt["runtime_revision"] == stock_launcher.REVISION and receipt["untouched_bonsai_same_history"]
            and digest(image) == receipt["program_sha256"], "Expected the verified physical combat dispatch")
    for name, state, pin in states:
        frame = state["frame"]
        label = f"{name}-{frame}"
        if frame != FRAMES[-1]:
            continue
        entry = receipt["cases"][label]
        screen = dispatch / f"{label}-projection.screen.json"
        clip = dispatch / f"{label}-clip.handoff.json"
        tape = dispatch / f"{label}-clip.scales.bin"
        window_bank, clips, endpoint_image = read(screen), read(clip), tape.read_bytes()
        camera = branch.camera_from(state)
        require(digest(screen.read_bytes()) == entry["projection"]["screen_sha256"] == clips["projection"]
                and digest(clip.read_bytes()) == entry["stock_clip"]["handoff_sha256"]
                and digest(endpoint_image) == clips["scale_bank_sha256"]
                and window_bank["poststate_sha256"] == clips["poststate_sha256"] == pin
                and window_bank["camera"] == clips["camera"] == camera
                and window_bank["program_sha256"] == clips["program_sha256"] == receipt["program_sha256"],
                f"Physical projection, clip and poststate inputs disagree for {label}")
        windows = {int(pc): row for pc, row in window_bank["screen_by_pc"].items()}
        endpoints = {(seg, col): scale for seg, col, scale in SCALE_ROW.iter_unpack(endpoint_image)}
        yield label, state, pin, windows, endpoints, entry["handoff_positions"]


def publish_banks(output, label, scales, basis):
    scale_bytes = b"".join(SCALE_ROW.pack(*key, val) for key, val in sorted(scales.items()))
    basis_bytes = b"".join(BASIS_ROW.pack(seg, *words) for seg, words in sorted(basis.items()))
    (output / f"{label}.scales.bin").write_bytes(scale_bytes)
    (output / f"{label}.basis.bin").write_bytes(basis_bytes)
    return {"scale_bank_sha256": digest(scale_bytes), "basis_sha256": digest(basis_bytes)}


def check_native(native, frame, camera, angles, fragments, scales):
    from runtime.combat_attack_tic import native_window

    frames, trace_sha = native_window(native, frame)
    observed = [tuple(map(int, (row[1], row[2], row[-1]))) for row in frames[frame] if row[0] == "OR_SCALE"]
    expected = [(seg, (camera["angle"] + angles.rays[col]) & 0xffffffff, scales[seg, col])
                for seg, first, end, _ in fragments
                for col in ((first, end - 1) if first + 1 < end else (first,))]
    require(observed and observed == expected, f"Physical endpoint scales differ from the ordered native trace at frame {frame}")
    return {"trace_sha256": trace_sha, "endpoint_scales": len(observed)}


def run(study, states, dispatch, output):
    admit, frontend, angles, domain, _, code, image, *_ = branch.setup(study, states)
    import extended_tile as extension

    output.mkdir(parents=True)
    report = {}
    for label, state, pin, windows, endpoints, charged in carried_inputs(states, dispatch, image):
        scales, basis, comparison = qualify_case(admit, extension, frontend, angles, domain, code, state, windows, endpoints)
        report[label] = comparison | publish_banks(output, label, scales, basis) | {
            "poststate_sha256": pin, "projected_and_clip_positions": charged,
            "joined_layout_positions": charged + comparison["charged_positions"],
        }
        require(report[label]["joined_layout_positions"] <= stock_launcher.FRAME_TARGET["positions"],
                f"Projection, basis, scale and clip exceed the frame position target at {label}")
        print(label, comparison, flush=True)
    save_json(output / "endpoint-scale.cpu.json", {"schema": "e1m4-endpoint-scale-cpu-v1", "cases": report,
              "stock_execution_verified": False,
              "input_dispatch_sha256": digest((dispatch / "dispatch.verified.json").read_bytes())})
    return report


def device_cases(study, states, dispatch, cpu):
    admit, frontend, angles, _, _, code, image, *_ = branch.setup(study, states)
    extension = import_module("extended_tile")
    proof = read(cpu)
    require(proof["schema"] == "e1m4-endpoint-scale-cpu-v1"
            and proof["input_dispatch_sha256"] == digest((dispatch / "dispatch.verified.json").read_bytes()),
            "Scale CPU qualification has different physical ingress")
    for label, state, pin, windows, endpoints, _ in carried_inputs(states, dispatch, image):
        case = prepare_case(admit, extension, frontend, angles, code, state, windows, endpoints)
        _, _, tile, wide, _, atlas, joined, _ = case
        wires = {"distance": admit.distance.abi(atlas, True, True, True), "scale": extension.abi(joined)}
        expected = proof["cases"][label]
        require(expected["poststate_sha256"] == pin and expected["domain"] == tile and expected["wide_cells"] == len(wide)
                and expected["row_sha256"] == {role: wire["row_sha256"] for role, wire in wires.items()},
                f"Stock scale circuit differs from the CPU qualification for {label}")
        yield label, state, endpoints, case, wires, expected, angles, admit, extension


def export_models(study, states, dispatch, cpu, output):
    cases = list(device_cases(study, states, dispatch, cpu))
    api, models = map(import_module, ("stock_dispatch", "stock_models"))
    base, shared = pinned_model(api)
    output.mkdir(parents=True)
    splits = {}
    for label, _, _, case, wires, _, _, admit, extension in cases:
        _, _, _, _, _, atlas, joined, _ = case
        circuits = {"distance": (atlas, lambda graph: admit.distance.weights(graph, True, True, True)),
                    "scale": (joined, extension.weights)}
        for role, (graph, weights) in circuits.items():
            wire = wires[role]
            name = "distance" if role == "distance" else f"{label}-scale"
            if name in splits:
                require(splits[name]["row_sha256"] == wire["row_sha256"], "Combat branches need different distance models")
                continue
            with patch.object(models, "SHARED", shared):
                split = models.build_split(output / f"{name}.gguf", weights(graph),
                                           original=base, draft_count=wire["draft_count"])
            require(split["verified_base_sha256"] == stock_launcher.BASE_CHECKPOINT_SHA256
                    and Path(split["language"]["path"]).samefile(shared), "Scale checkpoint changed the base language")
            splits[name] = {"row_sha256": wire["row_sha256"], "model_sha256": split["original_monolith_sha256"],
                            "primary": split["primary"], "language": split["language"]}
            print("Exported", name, splits[name]["model_sha256"], flush=True)
    save_json(output / "scale-models.json", {"schema": "e1m4-endpoint-scale-models-v1",
              "cpu_receipt_sha256": digest(cpu.read_bytes()), "models": splits})


def physical_packets(api, rom, model, circuit, wire, rows, prefix, untouched, seeds=()):
    expected_positions = len(seeds) + sum(len(route) for _, route, _ in rows)
    ordered = {}
    started = perf_counter()
    with api.bus(model, circuit, prefix, wave_size=32) as engine:
        for wave in range(0, len(seeds), engine.wave_size):
            engine.wave([("seed_page", raw, True) for raw in seeds[wave:wave + engine.wave_size]], seed=True)
        for route, work in grouped(rows).items():
            operands = (rom.raw(circuit, data) for data, _ in work)
            terminals = engine.independent(operands, route[0], route[-1], len(route))
            ordered.update(zip(terminals, (keys for _, keys in work), strict=True))
        require(engine.positions == expected_positions, "Physical scale position ledger differs from the qualified routes")
        snapshot = engine.snapshot()
    meta, _, values = api.range_run.read_snapshot(snapshot)
    retained = {int(row[0]): i for i, row in enumerate(meta)}
    index = [retained[position] for position in ordered]
    request = wire["request"]
    require(np.all(meta[index, 4] == wire["terminal_action"])
            and np.all(values[index, request["group"], request["tag_channel"]] == request["tag"]),
            "Physical scale terminal action or tag changed")
    packet = np.ascontiguousarray(values[index, request["group"], :request["tag_channel"]], dtype="<f2")
    words = packet.astype(np.float32) * request["gain"]
    require(np.all((words >= 0) & (words <= 255) & (words == np.rint(words))),
            "Physical geometry terminal contains a non-byte limb")
    prefix.with_suffix(".snapshot.bin").write_bytes(snapshot)
    bus_sha = verify_bus(api, prefix, expected_positions, untouched)
    return list(ordered.values()), words.astype(np.uint8).view("<u4"), {
        "positions": expected_positions, "bus_sha256": bus_sha, "snapshot_sha256": digest(snapshot),
        "terminal_f16_sha256": digest(packet.tobytes()), "seconds": perf_counter() - started,
    }


def stock(study, states, dispatch, cpu, checkpoints, output, native=None):
    from runtime.interactive_renderer import compact_feedback

    cases = list(device_cases(study, states, dispatch, cpu))
    api, models = map(import_module, ("stock_dispatch", "stock_models"))
    from projection_transport import CAP, checked_bus

    base, shared = pinned_model(api)
    api.range_run.library_pins()
    bus = checked_bus(study / "renderer/projection-ctx2048/projection_feedback_ctx2048.exe")
    manifest_path = checkpoints / "scale-models.json"
    manifest = read(manifest_path)
    require(manifest["schema"] == "e1m4-endpoint-scale-models-v1"
            and manifest["cpu_receipt_sha256"] == digest(cpu.read_bytes()), "Physical scale checkpoints have stale CPU proof")
    output.mkdir(parents=True)
    environment = api.environment()
    environment.pop("QWENPU_RENDER_DEFER_LANGUAGE", None)
    reports = {}
    with api.range_run.hardware_lock(), compact_feedback(api, bus, CAP), patch.object(api, "environment", return_value=environment):
        reference = output / "untouched.bus.json"
        with (output / "untouched.stderr.log").open("wb") as stderr:
            subprocess.run((api.BUS, "--reference", api.NATIVE.RUNTIME, base, reference), check=True, timeout=45,
                           env=environment, stdout=subprocess.DEVNULL, stderr=stderr, creationflags=subprocess.CREATE_NO_WINDOW)
        untouched = api.receipt(reference)
        for label, state, endpoints, case, wires, expected, angles, _, extension in cases:
            started = perf_counter()
            camera, _, _, wide, source_scales, atlas, joined, content = case

            def model(name, role):
                pin = manifest["models"][name]
                require(wires[role]["row_sha256"] == pin["row_sha256"]
                        and Path(pin["language"]["path"]).samefile(shared), f"Unexpected geometry model for {name}")
                return models.resolve(checkpoints / f"{name}.gguf", pin["model_sha256"])

            _, _, records, _, _, along, _ = content
            rom = extension.cells.rom
            distance_rows = extension.scale.atlas_rows(camera, records, along)
            keys, words, distance = physical_packets(api, rom, model("distance", "distance"), atlas, wires["distance"],
                distance_rows, output / f"{label}-distance", untouched)
            half, basis = extension.scale.basis_values(keys, words, along)
            scale_rows = extension.rows(camera, state["sectors"], content, half, wide)
            seeds = extension.cells.seed_rows(joined, angles, compact_key=True)
            groups, results, scale = physical_packets(api, rom, model(f"{label}-scale", "scale"), joined, wires["scale"],
                scale_rows, output / f"{label}-scale", untouched, seeds)
            scales = {key: int(value) for group, row in zip(groups, results, strict=True)
                      for key, value in zip(group, row[:len(group)], strict=True)}
            require(scales == source_scales and all(scales[key] == word for key, word in endpoints.items()),
                    f"Physical scale differs from source or consumed clip endpoints at {label}")
            banks = publish_banks(output, label, scales, basis)
            charged = scale["positions"] + distance["positions"]
            require(all(expected[key] == sha for key, sha in banks.items()) and charged == expected["charged_positions"],
                    f"Physical signed basis or scale banks differ from CPU proof at {label}")
            reports[label] = expected | {"stock_distance": distance, "stock_scale": scale,
                                         "stock_wall_seconds": perf_counter() - started,
                                         "stock_model_sha256": {
                                             role: manifest["models"][name]["model_sha256"]
                                             for role, name in (("distance", "distance"), ("scale", f"{label}-scale"))
                                         }}
            if native:
                name, _ = label.rsplit("-", 1)
                fragments = read(dispatch / f"{label}-clip.handoff.json")["fragments"]
                reports[label]["native"] = check_native(native / name, state["frame"], camera, angles, fragments, scales)
            print(label, charged, reports[label]["stock_wall_seconds"], flush=True)
    save_json(output / "endpoint-scale.verified.json", {"schema": "e1m4-endpoint-scale-stock-v1",
              "runtime_revision": stock_launcher.REVISION, "gpu": GPU, "stock_execution_verified": True,
              "cpu_receipt_sha256": digest(cpu.read_bytes()), "cases": reports,
              "model_manifest_sha256": digest(manifest_path.read_bytes()),
              "feedback_transport_sha256": digest(bus.read_bytes()), "context": CAP,
              "input_dispatch_sha256": digest((dispatch / "dispatch.verified.json").read_bytes()),
              "clip_handoff": "Equality to each endpoint operand consumed by the earlier physical clip run",
              "untouched_bonsai_same_history": True, "whole_frame_stock_verified": False})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("study", "carry", "discharge", "ticker-continuation", "dispatch", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--export-models", action="store_true")
    mode.add_argument("--stock-models", type=Path)
    parser.add_argument("--cpu-receipt", type=Path)
    parser.add_argument("--native", type=Path)
    args = parser.parse_args()
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    platform.uname()
    if not args.export_models and not args.stock_models:
        sys.addaudithook(cpu_only)
    states = list(stock_states(branch.load_states(args.carry, args.discharge), args.ticker_continuation))
    common = (args.study, states, args.dispatch)
    if args.export_models or args.stock_models:
        require(args.cpu_receipt is not None, "Physical endpoint scale needs its CPU qualification receipt")
    if args.export_models:
        export_models(*common, args.cpu_receipt, args.output)
    elif args.stock_models:
        stock(*common, args.cpu_receipt, args.stock_models, args.output, native=args.native)
    else:
        run(*common, args.output)
