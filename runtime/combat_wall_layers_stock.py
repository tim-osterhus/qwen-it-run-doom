"""Qualify t1024 opaque wall texture and emitter packets on the two carried posts."""

import argparse
from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
from importlib import import_module
import json
import os
from pathlib import Path
import platform
import struct
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from runtime import combat_bsp_branch, combat_carry, combat_discharge_render, stock_launcher
from runtime import combat_weapon_stock
from runtime.build_forward_turn import distance_packets, require, save_json
from runtime.clip_feedback_transport import STUDY
from runtime.combat_attack_tic import native_window
from runtime.combat_discharge_stock import GPU, pinned_model
from runtime.interactive_renderer import check_archive, compact_feedback
from stock_draw import world
from stock_draw.qualify import bind_sources, cpu_only, digest, encode, read
from verify_evidence import canonical_draw, native_draws, one


FRAME = combat_carry.DISCHARGE_FRAME
SCALE_MAX = 122623
PRODUCT1_LIMIT = 153088


@contextmanager
def renderer(study, archive):
    bind_sources(study)
    sys.path.insert(0, str(archive))
    worker = import_module("stock_wall")
    texture_fix = import_module("texture_inactive1019")
    reciprocal = import_module("wall_reciprocal1020")
    with (patch.multiple(reciprocal, maximum=SCALE_MAX, product1_limit=PRODUCT1_LIMIT),
          patch.multiple(texture_fix.wide_wall, SCALE_MAX=SCALE_MAX,
                         wide_reciprocal=reciprocal.reciprocal, decode_texture=texture_fix.decode_texture)):
        yield worker, texture_fix.wide_wall


def load_post(continuation, branch):
    folder = continuation / "ticker" / str(FRAME)
    report = read(folder / "ticker.verified.json")
    path = folder / branch / "post-ticker.stock.json"
    raw = path.read_bytes()
    pin = digest(raw)
    post = json.loads(raw)
    require(report["schema"] == "e1m4-discharge-ticker-stock-v1" and report["frame"] == FRAME
            and report["stock_execution_verified"] and report["untouched_bonsai_same_history"]
            and report["runtime_revision"] == stock_launcher.REVISION and report["gpu"] == GPU
            and report["base_checkpoint_sha256"] == stock_launcher.BASE_CHECKPOINT_SHA256
            and report["cases"][branch]["poststate_sha256"] == pin and post["frame"] == post["epoch"] == FRAME,
            f"Invalid physical ticker input for {branch}")
    animations = [(kind, index, value) for kind, _, _, _, index, value in post["tail_entry"]["animations"]]
    return post | {"tail": {"animations": animations}}, path, pin


def source_ingress(worker, state):
    admit = worker.admit
    frontend = admit.cert.opaque
    angles = frontend.Angles(admit.cert.SOURCE, Counter())
    mounted = frontend.Map(admit.cert.WAD, state, angles)
    camera = combat_bsp_branch.camera_from(state)
    ingress = import_module("world_ingress")
    scene, operands = world.clip_ingress(frontend, ingress, angles, mounted, camera, state, None)
    scale = worker.variants.scale
    domain = {key: [camera[key] & ~1, camera[key]] for key in ("x", "y")}
    domain["angle"] = [camera["angle"], camera["angle"]]
    with admit.work_domain(domain):
        records = admit.distance.records(mounted, [SimpleNamespace(seg=row["seg"]) for row in operands["walls"]])
        along = admit.distance.along_records(mounted, records)
        circuit = admit.distance.build(True, combined=True, along=True)
        groups = scale.atlas_rows(camera, records, along)
        _, basis = distance_packets(worker.variants, circuit, groups, along)
    endpoints = {}
    for row in operands["walls"]:
        seg = row["seg"]
        require(tuple(basis[seg]) == tuple(row["basis"]), f"Stock wall basis differs for segment {seg}")
        for x, word in ((row["first"], row["scale1"]), (row["end"] - 1, row["scale2"])):
            require(endpoints.setdefault((seg, x), word) == word, f"Conflicting endpoint scale for {(seg, x)}")
    return scene, operands, camera, basis, endpoints


def typed_bank(output, name, layout, words, camera):
    raw = b"".join(struct.pack(layout, *row) for row in words)
    path = output / f"{name}.bin"
    with path.open("xb") as file:
        file.write(raw)
    save_json(path.with_suffix(".json"), {"profile": "baseline", "format": layout, "camera": camera,
                                          name.replace("-", "_") + "_sha256": digest(raw)})
    return path, digest(raw)


def bind_clip(clips, branch, pin, camera, ticker_path, output, endpoints):
    final = read(clips / "dispatch.verified.json")
    label = f"{branch}-{FRAME}"
    case = final["cases"][label]
    prefix = clips / (label + "-clip")
    proof_path = prefix.with_suffix(".handoff.json")
    raw = proof_path.read_bytes()
    proof = json.loads(raw)
    require(final["schema"] == "e1m4-recurrent-dispatch-stock-v1" and final["untouched_bonsai_same_history"]
            and final["runtime_revision"] == stock_launcher.REVISION and final["gpu"] == GPU
            and proof["schema"] == "e1m4-recurrent-clip-handoff-v1" and proof["frame"] == FRAME
            and proof["camera"] == camera and proof["poststate_sha256"] == case["poststate_sha256"] == pin
            and proof["program_sha256"] == final["program_sha256"]
            and proof["projection"] == case["projection"]["screen_sha256"]
            and digest(raw) == case["stock_clip"]["handoff_sha256"], f"Clip handoff is unsealed or stale for {label}")
    snapshot = prefix.with_suffix(".clips.bin").read_bytes()
    scales = prefix.with_suffix(".scales.bin").read_bytes()
    bus = prefix.with_suffix(".bus.json").read_bytes()
    scale_image = b"".join(struct.pack("<HBI", *key, word) for key, word in sorted(endpoints.items()))
    require(digest(snapshot) == proof["clip_cache_sha256"] == case["stock_clip"]["snapshot_sha256"]
            and digest(bus) == proof["clip_bus_sha256"] == case["stock_clip"]["bus_sha256"]
            and scales == scale_image and digest(scales) == proof["scale_bank_sha256"],
            f"Clip snapshot, bus or endpoint bank differs for {label}")

    # Bind the current discharge receipt to the historical worker's stock clip ABI.
    core = output / "core"
    with core.with_suffix(".clips.bin").open("xb") as file:
        file.write(snapshot)
    ticker = output / "ticker"
    with ticker.with_suffix(".poststate.json").open("xb") as file:
        file.write(ticker_path.read_bytes())
    save_json(core.with_suffix(".verified.json"), proof | {
        "profile": "baseline", "suppressed": False, "model_endpoint_scale_and_step": True,
        "ticker_prefix": str(ticker.resolve()), "model_fragments": proof["fragments"],
    })
    return core, ticker, digest(raw)


def descriptors(scene, rows):
    return [canonical_draw({"path": "wall", "kind": "column", "address": row["address"], "stride": row["stride"],
                            "length": row["length"], "flags": 1, "step_x": row["step_x"], "step_y": 0,
                            "texheight": row["texheight"], "asset_kind": "T", "asset_id": row["texture_id"],
                            "source_base": row["source_column"] * scene.map.texture_dims[row["texture_id"]][1],
                            "colormap": row["colormap"], "map_index": 0, "fraction": [row["frac"], 0]})
            for row in rows]


def reciprocal_rows(physical, wide):
    emitter = physical.wall
    scales = np.arange(emitter.SCALE_MIN, SCALE_MAX + 1, dtype=np.uint64)
    quotient = emitter.rom.U32 // scales
    d0, d1 = scales % 256, scales // 256
    q0, q1, q2 = quotient % 256, quotient // 256 % 256, quotient // 65536
    p0 = d0 * q0
    p1 = d0 * q1 + d1 * q0 + p0 // 256
    p2 = d0 * q2 + d1 * q1 + p1 // 256
    require(p0.max() <= 66048 and p1.max() <= PRODUCT1_LIMIT and p2.max() <= 132096
            and np.all(p2 // 256 + d1 * q2 == 255), "Reciprocal product exceeds the stock limb certificate")
    def multiply(circuit, phase, left, right, output):
        # The extended scale high limb can reach 478. Keep inactive SiLU gates
        # below -100 while preserving exact cancellation in the product phase.
        gate = {circuit.phase(phase): 1280, 0: -640 / emitter.g.ANCHOR}
        rhs = circuit.data(phase, {right: 1})
        target = circuit.output(phase, {output: 1})
        circuit.row(phase, gate | circuit.data(phase, {left: 1}), rhs, target)
        circuit.row(phase, gate, rhs, {lane: -weight for lane, weight in target.items()})

    with patch.object(emitter.g.Circuit, "multiply_bytes", multiply):
        circuit = physical.post_clip_rounded.latched.BASE_BUILD()
    seeds = emitter.seeds()
    require(len(circuit.rows) <= physical.P.FFN
            and len(seeds) * emitter.rom.PAGE_BYTES == len(scales), "Expanded reciprocal circuit exceeds its stock ABI")
    memory = emitter.rom.PhysicalROM(seeds)
    memory.audit_keys()
    controls = [101887, 101888, 105303, 111044, 116785, 122526, SCALE_MAX]
    packets = [wide.packet(scale, x) for x, scale in enumerate(controls)]
    for reverse in (False, True):
        draws, route = emitter.run(circuit, memory, packets, full=True, reverse=reverse)
        require(draws and len(route) == 38 and [draw["step_x"] for draw in draws] == [emitter.rom.U32 // d for d in controls],
                "Extended reciprocal boundary control differs from exact division")
    rejected, _ = emitter.run(circuit, memory, [wide.packet(SCALE_MAX + 1, 0)], full=True)
    require(rejected is None, "Wall emitter accepted a scale above its reciprocal domain")
    return circuit, seeds, [int(p.max()) for p in (p0, p1, p2)]


def texture_packets(physical, circuit, entries, angles, reverse):
    texture, stock = physical.texture, physical.P
    evaluator = physical.replay.__globals__
    raw = {name: circuit.lane(name)[0] for name in circuit.lanes}
    work = {name: circuit.lane(name)[1] for name in circuit.lanes}
    phases = {name: stock.ACT + code for name, code in circuit.actions.items()}
    wire = evaluator["Compilation"](circuit.rows, {}, raw, work, phases, {})
    rows = np.asarray([texture.encode_feedback(circuit, data) for data in entries])
    keys, values = evaluator["memory"](angles)
    reads = None
    for phase, following in zip(texture.STAGES, texture.STAGES[1:]):
        projected = evaluator["project"](rows, phase, wire)
        if phase == "read":
            reads, _ = evaluator["lookup"](projected, wire, keys, values, reverse)
        rows = evaluator["evaluate"](circuit.rows, projected, wire, reverse=reverse)
        action = circuit.actions[following]
        scores = [stock.sign(action, bit) for bit in range(7)]
        np.testing.assert_array_equal(rows[:, stock.SCORE:stock.SCORE + 7], np.broadcast_to(scores, (len(rows), 7)))
    fields = rows[:, [raw[key] for key in texture.OUTPUT]] / texture.GAIN
    narrow = fields[:, [i for i, field in enumerate(texture.OUTPUT) if not field.endswith(":scale1")]]
    require(np.all(np.isfinite(fields)) and np.all(fields == np.floor(fields))
            and np.all((0 <= narrow) & (narrow <= 255)), "Unexpected non-byte wall texture output")
    packets = np.zeros((len(fields), stock.HEAD), dtype="<f2")
    packets[:, :len(texture.OUTPUT)] = fields / 256
    packets[:, len(texture.OUTPUT)] = 1
    np.testing.assert_array_equal(packets[:, :len(texture.OUTPUT)].astype(np.float32) * 256, fields)
    return reads, packets


def cpu_walls(physical, wide, scene, entries, tiles):
    texture = physical.circuit(scene.angles)
    keys, packets = texture_packets(physical, texture, entries, scene.angles, False)
    other_keys, other_packets = texture_packets(physical, texture, entries, scene.angles, True)
    np.testing.assert_array_equal(keys, other_keys)
    np.testing.assert_array_equal(packets.view("<u2"), other_packets.view("<u2"))
    with patch.object(physical.texture, "decode_terminal", wide.decode_texture):
        rows = physical.compact_clip(packets, tiles)
    scales = [row["scale0"] + 256 * row["scale1"] for row in rows]
    emitter = physical.wall
    require(scales and emitter.SCALE_MIN <= min(scales) <= max(scales) <= wide.SCALE_MAX,
            f"Wall scales lie outside the pinned reciprocal coverage: {min(scales, default=0)}–{max(scales, default=0)}")
    with wide.wide_reciprocal():
        circuit, seeds, product_maxima = reciprocal_rows(physical, wide)
        wire = emitter.abi(circuit)
        memory = emitter.rom.PhysicalROM(seeds)
        batches, raw = physical.wall_batches(circuit, rows)
        draws = []
        positions = len(seeds)
        for batch in batches:
            forward, route = emitter.run(circuit, memory, batch, full=True)
            reverse, other_route = emitter.run(circuit, memory, batch, reverse=True, full=True)
            require(forward is not None and forward == reverse and route == other_route and len(route) == 38,
                    "Wall emitter terminal differs between accumulation orders")
            draws.extend(forward)
            positions += len(route)
        page = (scales[0] - emitter.SCALE_MIN) // emitter.rom.PAGE_BYTES
        rejected, _ = emitter.run(circuit, memory, [batches[0][0]], wrong_page=(page + 1) % len(seeds), full=True)
        require(rejected is None, "Wall emitter accepted a mismatched reciprocal page")
    seed_count = sum(1 for _ in physical.texture.seed_values(scene.angles.tangent))
    return descriptors(scene, draws), {
        "texture_row_sha256": physical.texture.abi(texture)["row_sha256"],
        "emitter_row_sha256": wire["row_sha256"], "texture_terminal_f16_sha256": digest(packets.tobytes()),
        "emitter_entries_sha256": digest(raw), "texture_tiles": len(tiles), "emitter_batches": len(batches),
        "texture_positions": seed_count + len(entries) * len(physical.texture.STAGES), "emitter_positions": positions,
        "reciprocal_seed_positions": len(seeds), "active_scale_range": [min(scales), max(scales)],
        "certified_scale_range": [emitter.SCALE_MIN, SCALE_MAX], "emitter_ffn_rows": len(circuit.rows),
        "reciprocal_product_maxima": product_maxima, "wrong_reciprocal_page_rejected": True,
    }


def compare_native(study, state, candidate, native, output):
    frames, trace_pin = native_window(native, FRAME)
    rows = frames[FRAME]
    expected = [canonical_draw(row) for row in native_draws(rows) if row["path"] == "wall"]
    require(expected and candidate == expected, "Ordered wall descriptors differ from the native trace")
    expected_hash = digest(encode(expected))
    original = combat_discharge_render.source_draws

    def supplied(draw_library, carried, widget):
        rendered = original(draw_library, carried, widget)
        stock = iter(candidate)
        rendered.runs = [row | next(stock) if row["path"] == "wall" else row for row in rendered.runs]
        require(next(stock, None) is None, "Opaque source slot count differs from the wall producer")
        return rendered

    with patch.object(combat_discharge_render, "source_draws", supplied):
        report = combat_discharge_render.render_candidate(study, state, output)
    native_frame, native_indexed = one(rows, "RF_END")
    indexed = (output / "full.indexed").read_bytes()
    require(int(native_frame) == FRAME and len(indexed) == 4000 and indexed == bytes.fromhex(native_indexed),
            "CPU sampler with substituted wall descriptors differs from the native indexed frame")
    return {"native_trace_sha256": trace_pin, "wall_descriptors": len(candidate), "draws_sha256": expected_hash,
            "exact_indexed_bytes": len(indexed), "indexed_sha256": report["indexed_sha256"]}


def qualify(args, worker, wide):
    physical = worker.wall
    reports = {}
    for branch in combat_carry.ROUTES:
        output = args.output / branch
        output.mkdir(parents=True)
        state, post_path, pin = load_post(args.continuation, branch)
        scene, _, camera, basis, endpoints = source_ingress(worker, state)
        core, ticker, handoff_pin = bind_clip(args.clips, branch, pin, camera, post_path, output, endpoints)
        basis_path, basis_pin = typed_bank(output, "wall-basis", "<Hii",
                                          ((seg, *basis[seg]) for seg in sorted(basis)), camera)
        scale_path, scale_pin = typed_bank(output, "scale-bank", "<HBI",
                                          ((*key, endpoints[key]) for key in sorted(endpoints)), camera)

        def carried_scene(profile, prefix, **_):
            require(profile == worker.CASE and prefix == ticker.resolve(), "Wall inputs use another carried scene")
            return scene, camera

        with worker.bind_scene(carried_scene):
            physical.prepare_live(worker.CASE, core, output / "wall-inputs", None, basis_path, scale_path)
            _, tiles, entries, _, dependencies = physical.prepared(worker.CASE, core, None, production=True,
                                                                 basis_bank=basis_path, endpoint_bank=scale_path)
        require(dependencies["provided_tile_basis"] == len(entries) and not dependencies["reference_tile_basis"],
                "Wall input used a reference fallback")
        candidate, proof = cpu_walls(physical, wide, scene, entries, tiles)
        save_json(output / "wall.draws.json", candidate)
        parity = compare_native(args.study, state, candidate, args.native / branch, output / "render")
        input_path = output / "wall-inputs/texture.receipt.json"
        reports[branch] = proof | parity | {
            "poststate_sha256": pin, "clip_handoff_sha256": handoff_pin, "wall_basis_sha256": basis_pin,
            "scale_bank_sha256": scale_pin, "texture_input_sha256": digest(input_path.read_bytes()),
            "basis_provenance": "CPU stock-layout distance and offset",
            "scale_provenance": "source endpoint arithmetic and stock clip interpolation",
            "stock_execution_verified": False,
        }
        print(json.dumps({"branch": branch} | reports[branch]), flush=True)
    save_json(args.output / "wall.cpu.json", {"schema": "e1m4-combat-opaque-wall-cpu-v1", "cases": reports})


def emitter_layout(worker, wide):
    physical = worker.wall
    emitter = physical.wall
    with wide.wide_reciprocal():
        circuit, seeds, _ = reciprocal_rows(physical, wide)
        wire = emitter.abi(circuit)
        image = b"".join(emitter.rom.seed_row(circuit, page, data, kind, version).tobytes()
                         for (page, kind, version), data in seeds)
    return circuit, wire, image


def export_model(worker, wide, output):
    base, shared = pinned_model(worker.dispatch)
    require(output.resolve().is_relative_to(combat_weapon_stock.STORAGE), "Stage the stock split next to its language shard")
    circuit, wire, image = emitter_layout(worker, wide)
    output.mkdir(exist_ok=False)
    logical = output / "wall-reciprocal.gguf"
    with patch.object(worker.stock_models, "SHARED", shared):
        split = worker.stock_models.build_split(logical, worker.wall.wall.weights(circuit), original=base,
                                                draft_count=wire["draft_count"])
    require(split["verified_base_sha256"] == stock_launcher.BASE_CHECKPOINT_SHA256
            and Path(split["language"]["path"]).samefile(shared), "Extended reciprocal changed Bonsai language tensors")
    layout = {"virtual_sha256": split["original_monolith_sha256"], "wire": wire,
              "scale_max": SCALE_MAX, "seed_sha256": digest(image)}
    save_json(logical.with_suffix(".layout.json"), layout)
    print(json.dumps({"model": str(logical), "row_sha256": wire["row_sha256"], "scale_max": SCALE_MAX}), flush=True)


def requested_pages(physical, wire, payload):
    emitter = physical.wall
    rows = np.frombuffer(payload, dtype="<f4").reshape(-1, physical.P.WIDTH)
    fields = [wire["raw_lanes"][f"col{lane}_{field}"] for lane in range(emitter.LANES)
              for field in ("active", "scale0", "scale1")]
    data = rows[:, fields].reshape(-1, 3) / wire["raw_gain"]
    require(np.all(np.isfinite(data)) and np.all(data == np.floor(data)) and np.isin(data[:, 0], (0, 1)).all(),
            "Wall emitter demand has an invalid scale limb or activity byte")
    _, lo, hi = data[data[:, 0] == 1].astype(np.int64).T
    scales = lo + 256 * hi
    require(np.all((0 <= lo) & (lo <= 255)) and np.all((emitter.SCALE_MIN <= scales) & (scales <= SCALE_MAX)),
            "Wall emitter demand escaped its certified reciprocal ROM")
    # Padded mux readers address the minimum scale at page zero.
    return sorted({0, *((scales - emitter.SCALE_MIN) // emitter.rom.PAGE_BYTES).tolist()})


def physical_geometry(args, worker, scene, camera, branch, expected, original):
    source = args.geometry / "endpoint-scale.verified.json"
    raw = source.read_bytes()
    verify = json.loads(raw)
    label = f"{branch}-{FRAME}"
    case = verify["cases"][label]
    require(verify["schema"] == "e1m4-endpoint-scale-stock-v1" and verify["stock_execution_verified"]
            and verify["runtime_revision"] == stock_launcher.REVISION and verify["gpu"] == GPU
            and verify["untouched_bonsai_same_history"] and case["poststate_sha256"] == expected["poststate_sha256"]
            and verify["input_dispatch_sha256"] == digest((args.clips / "dispatch.verified.json").read_bytes()),
            f"Unverified stock wall basis or scales for {label}")
    output = args.output / f"{branch}-geometry"
    output.mkdir()
    ports = []
    for stem, name, pin, layout, size in (
        ("basis", "wall-basis", "basis_sha256", "<Hii", 1),
        ("scales", "scale-bank", "scale_bank_sha256", "<HBI", 2),
    ):
        tape = (args.geometry / f"{label}.{stem}.bin").read_bytes()
        require(digest(tape) == case[pin], f"Stock {stem} tape changed for {label}")
        rows = list(struct.iter_unpack(layout, tape))
        bank = {row[:size]: row for row in rows}
        require(len(bank) == len(rows), f"Repeated stock {stem} key for {label}")
        required = list(struct.iter_unpack(layout, (args.cpu / branch / f"{name}.bin").read_bytes()))
        selected = [bank[row[:size]] for row in required]
        require(selected == required, f"Stock {stem} differs from qualified wall inputs for {label}")
        path, _ = typed_bank(output, name, layout, selected, camera)
        ports.append(path)
    core = args.cpu / branch / "core"

    def carried_scene(profile, prefix, **_):
        require(profile == worker.CASE and str(prefix) == original.pins["ticker_prefix"], "Stock geometry used another ticker")
        return scene, camera

    inlet = output / "wall-inputs"
    with worker.bind_scene(carried_scene):
        worker.wall.prepare_live(worker.CASE, core, inlet, None, *ports)
    bound = worker.wall.preflight_wall_inputs(inlet, original.models)
    require(bound.entries == original.entries and bound.texture_seeds == original.texture_seeds
            and bound.tiles == original.tiles, f"Fresh measured wall geometry changed qualified inputs for {label}")
    return bound, digest(raw)


def run_stock(args, worker, wide):
    from projection_transport import CAP, checked_bus

    physical = worker.wall
    dispatch = worker.dispatch
    base, _ = pinned_model(dispatch)
    fixtures = physical.FINAL / "range/live_texture/split-stock"
    models = physical.preflight_wall_models(fixtures / "texture.shards.json", fixtures / "wall.shards.json", base)
    circuit, wire, image = emitter_layout(worker, wide)
    layout = read(args.model.with_suffix(".layout.json"))
    require(layout["wire"] == json.loads(json.dumps(wire)) and layout["seed_sha256"] == digest(image)
            and layout["scale_max"] == SCALE_MAX, "Extended reciprocal stock model uses different rows or seeds")
    models = replace(models, emitter=worker.stock_models.resolve(args.model, layout["virtual_sha256"]),
                     emitter_circuit=circuit, emitter_wire=wire)
    transport = checked_bus(args.study / "renderer/projection-ctx2048/projection_feedback_ctx2048.exe")
    environment = dispatch.environment()
    environment.pop("QWENPU_RENDER_DEFER_LANGUAGE", None)
    untouched = dispatch.receipt(args.clips / "untouched.bus.json")
    clip_report = read(args.clips / "dispatch.verified.json")
    cpu_path = args.cpu / "wall.cpu.json"
    cpu = read(cpu_path)
    require(cpu["schema"] == "e1m4-combat-opaque-wall-cpu-v1", "Missing CPU wall qualification")
    prior = read(args.compact_from / "wall.verified.json") if args.compact_from else None
    if prior:
        require(prior["schema"] == "e1m4-combat-opaque-wall-stock-v1" and prior["stock_execution_verified"]
                and prior["emitter_model_sha256"] == layout["virtual_sha256"]
                and prior["cpu_receipt_sha256"] == digest(cpu_path.read_bytes()), "Invalid full-ROM demand control")
    args.output.mkdir(parents=True, exist_ok=False)
    reports = {}
    for branch in combat_carry.ROUTES:
        state, _, pin = load_post(args.continuation, branch)
        cert = worker.admit.cert
        angles = cert.opaque.Angles(cert.SOURCE, Counter())
        camera = combat_bsp_branch.camera_from(state)
        domain = {key: [camera[key], camera[key]] for key in ("x", "y", "angle")}
        scene = worker.make_scene(cert.opaque.Map(cert.WAD, state, angles), angles, camera, state, domain)
        expected = cpu["cases"][branch]
        clip = clip_report["cases"][f"{branch}-{FRAME}"]
        require(pin == expected["poststate_sha256"] == clip["poststate_sha256"]
                and expected["clip_handoff_sha256"] == clip["stock_clip"]["handoff_sha256"],
                "Stock wall execution differs from CPU-qualified clip or ticker ingress")
        inlet = args.cpu / branch / "wall-inputs"
        require(digest((inlet / "texture.receipt.json").read_bytes()) == expected["texture_input_sha256"],
                "CPU-qualified wall tape changed")
        initial = physical.preflight_wall_inputs(inlet, models)
        geometry_pin = None
        if args.geometry:
            initial, geometry_pin = physical_geometry(args, worker, scene, camera, branch, expected, initial)
        seed_width = physical.P.WIDTH * 4
        page_count = len(image) // seed_width
        pages = list(range(page_count))
        if prior:
            raw_entries = (args.compact_from / branch / "emitter-input/baseline.entries.bin").read_bytes()
            require(digest(raw_entries) == expected["emitter_entries_sha256"], "Full-ROM emitter tape differs from CPU proof")
            pages = requested_pages(physical, wire, raw_entries)
        seed_bank = b"".join(image[page * seed_width:(page + 1) * seed_width] for page in pages)
        emitter_positions = expected["emitter_positions"] - page_count + len(pages)
        positions = expected["texture_positions"] + emitter_positions
        require(models.texture_wire["row_sha256"] == expected["texture_row_sha256"]
                and wire["row_sha256"] == expected["emitter_row_sha256"]
                and emitter_positions <= CAP and expected["texture_positions"] <= CAP,
                "Physical wall circuits differ from CPU qualification or exceed the context")
        bound = replace(initial, reciprocal_seeds=seed_bank, positions=positions)
        target = args.output / branch
        execute = physical.execute_waves

        def execute_checked(model, circuit, abi, seeds, entries, prefix, wave_size, *, limit):
            if model == models.emitter:
                require(digest(entries) == expected["emitter_entries_sha256"], "Fresh stock texture changed emitter input")
                if prior:
                    actual_pages = requested_pages(physical, wire, entries)
                    require(actual_pages == pages, "Fresh physical texture requested different reciprocal pages")
                    seeds = b"".join(image[page * seed_width:(page + 1) * seed_width] for page in actual_pages)
            return execute(model, circuit, abi, seeds, entries, prefix, wave_size, limit=limit)

        with (dispatch.range_run.hardware_lock(), compact_feedback(dispatch, transport, CAP),
              patch.object(dispatch, "environment", lambda: environment),
              patch.object(physical, "execute_waves", execute_checked),
              patch.object(physical.texture, "decode_terminal", wide.decode_texture)):
            raw_draws, publication = physical.produce_wall(bound, target, clip["handoff_positions"])
        candidate = descriptors(scene, raw_draws)
        require(digest(encode(candidate)) == expected["draws_sha256"]
                and candidate == read(args.cpu / branch / "wall.draws.json"), "Physical wall descriptors differ from CPU proof")
        parity = compare_native(args.study, state, candidate, args.native / branch, target / "render")
        require(all(expected[key] == value for key, value in parity.items()), "Physical wall indexed replay differs")
        stage_pins = {}
        for stage, stem, abi, count in (("texture", "texture", models.texture_wire, expected["texture_positions"]),
                                       ("emitter", "wall", wire, emitter_positions)):
            prefix = target / stem
            stats = publication[stage]
            snapshot = prefix.with_suffix(".final.bin").read_bytes()
            bus_path = prefix.with_suffix(".bus.json")
            observed = dispatch.receipt(bus_path)
            require(stats["positions"] == observed["complete"]["charged_positions"] == count
                    and observed["complete"]["parked_text_unchanged"]
                    and observed["parked"]["text"] == untouched["parked"]["text"]
                    and observed["handoff"] == untouched["handoff"]
                    and f"using device CUDA0 ({GPU})".encode() in prefix.with_suffix(".stderr.log").read_bytes()
                    and digest(snapshot) == stats["snapshot_sha256"], f"Stock wall {stage} receipt differs")
            packets = physical.wave_publication(snapshot, stats["terminal_positions"], stats["seeds"], abi)
            packet_pin = digest(packets.tobytes())
            if stage == "texture":
                require(packet_pin == expected["texture_terminal_f16_sha256"], "Stock texture terminal differs from CPU F16")
            if prior:
                require(packet_pin == prior["cases"][branch]["stages"][stage]["terminal_f16_sha256"],
                        f"Demand seeding changed physical {stage} terminal bytes")
            stage_pins[stage] = stats | {"bus_sha256": digest(bus_path.read_bytes()), "terminal_f16_sha256": packet_pin}
        save_json(target / "wall.canonical.json", candidate)
        reports[branch] = expected | {"stock_execution_verified": True, "stock_positions": positions,
                                      "opening_positions": publication["opening"], "closing_positions": publication["closing"],
                                      "stages": stage_pins, "stock_geometry_receipt_sha256": geometry_pin,
                                      "reciprocal_seed_positions": len(pages), "reciprocal_seed_mode": "demand" if prior else "full",
                                      "reciprocal_seed_positions_saved": page_count - len(pages),
                                      "emitter_positions": emitter_positions}
        if prior:
            reports[branch]["reciprocal_page_ids"] = pages
        if geometry_pin:
            reports[branch]["basis_provenance"] = "selected measured stock distance and offset terminal words"
            reports[branch]["scale_provenance"] = "selected measured stock endpoint words and byte-matched physical clip interpolation"
        print(json.dumps({"branch": branch, "positions": positions, "wall_descriptors": len(candidate)}), flush=True)
    save_json(args.output / "wall.verified.json", {"schema": "e1m4-combat-opaque-wall-stock-v1",
              "runtime_revision": stock_launcher.REVISION, "stock_execution_verified": True, "gpu": GPU,
              "whole_frame_stock_verified": False, "untouched_bonsai_same_history": True,
              "base_checkpoint_sha256": stock_launcher.BASE_CHECKPOINT_SHA256,
              "emitter_model_sha256": layout["virtual_sha256"], "cpu_receipt_sha256": digest(cpu_path.read_bytes()),
              "dispatch_receipt_sha256": digest((args.clips / "dispatch.verified.json").read_bytes()), "cases": reports})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=STUDY)
    for name in ("archive", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("continuation", "clips", "native", "cpu", "model", "compact-from", "geometry"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--export-model", action="store_true")
    args = parser.parse_args()
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    platform.uname()
    if not args.export_model:
        if not (args.continuation and args.clips and args.native) or bool(args.cpu) != bool(args.model):
            parser.error("Qualification needs --continuation, --clips and --native; stock also needs --cpu and --model")
        if args.cpu is None and (args.compact_from or args.geometry):
            parser.error("--compact-from and --geometry bind stock execution")
        if args.cpu is None:
            sys.addaudithook(cpu_only)
    check_archive(args.archive)
    with renderer(args.study, args.archive) as (worker, wide):
        if args.export_model:
            export_model(worker, wide, args.output)
        elif args.cpu:
            run_stock(args, worker, wide)
        else:
            qualify(args, worker, wide)


if __name__ == "__main__":
    main()
