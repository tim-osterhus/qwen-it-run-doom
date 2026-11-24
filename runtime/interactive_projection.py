"""Export and bind the carried E1M4 stock slope, atan, and screen stages."""

import argparse
from collections.abc import Mapping
from collections import Counter
from contextlib import contextmanager, nullcontext
from functools import partial
import json
import os
from pathlib import Path
from shutil import disk_usage
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, perf_counter_ns
from unittest.mock import patch

import numpy as np

from runtime.build_forward_turn import digest, require, save_json
from runtime.build_projection import TOP_BYTES, build_slope, camera_in_domain, require_slope_domain, slope_abi, slope_inputs


MANIFEST = "projection.json"
SCHEMA = "qwen-it-run-doom.stock-projection.v1"
TWO_LOAD_SCHEMA = "qwen-it-run-doom.stock-projection-two-load.v1"
EARLY_MANIFEST = "early-projection.json"
EARLY_SCHEMA = "qwen-it-run-doom.early-stock-projection.v1"
ROLES = ("slope", "atan", "screen")


def renderer(study):
    sources = study.resolve(strict=True) / "renderer"
    sys.path.insert(0, str(sources))
    import serial_projection

    require(Path(serial_projection.__file__).resolve().parent == sources,
            "Projection runner is outside the selected stock study")
    return serial_projection


def compile_linked(stage, domains):
    slope = build_slope(stage.slope, domains)
    wire = slope_abi(stage.slope, slope)
    with patch.multiple(stage.slope, build=lambda: slope, abi=lambda _: wire):
        linked = stage.link()
    linked.wires["slope"]["camera_signed_byte_fields"] = TOP_BYTES
    return linked


def model_pin(models, receipt):
    files = {receipt[role]["path"]: {"sha256": receipt[role]["sha256"],
                                    "identity": models.identity(Path(receipt[role]["path"]))}
             for role in ("primary", "language")}
    return {"path": receipt["primary"]["path"], "files": files,
            "shared_language": receipt["language"]["shared"],
            "virtual_sha256": receipt["original_monolith_sha256"],
            "allocated_primary_bytes": receipt["primary"]["stored_bytes"]}


def check_pin(models, pin):
    primary, language = (Path(path) for path in pin["files"])
    require(primary == Path(pin["path"]) and os.path.samefile(language, pin["shared_language"]),
            "Projection split checkpoint or language hard link changed")
    for path, info in pin["files"].items():
        require(models.identity(Path(path)) == info["identity"], f"Projection checkpoint changed: {path}")
    return primary


def normalize_domains(domains):
    if isinstance(domains, Mapping):
        domains = domains.values()
    return [{key: list(interval) for key, interval in domain.items()} for domain in domains]


def export(output, study, model_storage, domains):
    """Write one primary split checkpoint and reuse the pinned atan checkpoint."""
    serial = renderer(study)
    projection = serial.projection
    stage = projection.stage
    models = stage.stock_models
    shards = models.shard_models
    domains = normalize_domains(domains)
    require(len(domains) == 2, "The projection export needs both carried camera domains")
    linked = compile_linked(stage, domains)
    atan = stage.atan_snap.build()

    original, shared = (Path(model_storage[key]).resolve(strict=True) for key in ("original", "language"))
    require(model_storage["original_sha256"] == shards.BASE_SHA, "Projection source model pin differs")
    output = output.resolve()
    require(output.drive.lower() == shared.drive.lower(), "Use the shared language shard's volume")
    require(disk_usage(shared.parent).free >= 1024**3, "Projection volume needs 1 GiB for the split export")
    output.mkdir(parents=True)
    logical = output / stage.MODEL
    with patch.object(models, "SHARED", shared):
        combined = models.build_split(logical, linked.weights(), original=original,
                                      draft_count=len(linked.circuit.actions))
    require(combined["shared_sha256"] == model_storage["language_sha256"], "Projection language shard pin differs")

    # The snapped atan circuit and the archived stock checkpoint are unchanged.
    atan_logical = original.with_name("live-atan.temporary.gguf")
    atan_receipt = json.loads(atan_logical.with_suffix(".shards.json").read_bytes())
    atan_primary = stage.split.model(original.parent, "atan", atan)
    require(atan_primary == Path(atan_receipt["primary"]["path"]) and
            atan_receipt["shared_sha256"] == combined["shared_sha256"], "Projection atan checkpoint pin differs")

    manifest = output / MANIFEST
    save_json(manifest, {"schema": SCHEMA, "runtime": "stock Prism b12128", "domains": domains,
                         "slope_screen": model_pin(models, combined) | linked.fit,
                         "atan": model_pin(models, atan_receipt) | stage.atan_snap.abi(atan)})
    return manifest


def compile_slope_atan(stage, domains):
    slope = build_slope(stage.slope, domains)
    atan = stage.atan_snap.build()
    circuit = stage.Sweep()
    originals = {"slope": slope, "atan": atan}
    specs = {"slope": slope_abi(stage.slope, slope), "atan": stage.atan_snap.abi(atan)}
    outputs = {"slope": stage.slope.result_fields(stage.slope.LANES), "atan": stage.atan.RESULT}
    registers, mappings, wires = {}, {}, {}
    for role, source in originals.items():
        offset = 16 if role == "atan" else 0
        while len(circuit.actions) < offset:
            circuit.phase(f"reserved:{len(circuit.actions)}")
        mapping = {stage.stock.ACT + i: circuit.phase(stage.phase(role, name)) for name, i in source.actions.items()}
        registers[role] = {name: stage.phase(role, name) for name in source.lanes}
        for old, new in registers[role].items():
            mapping.update(zip(source.lane(old), circuit.lane(new), strict=True))
        mappings[role] = mapping
        translated = {}
        for row in source.rows:
            gate, up, down = row
            # The aligned atan action range sets one additional score bit.
            translated[id(row)] = expanded = (
                {mapping.get(lane, lane): value for lane, value in gate.items()},
                {mapping.get(lane, lane): value for lane, value in up.items()},
                {mapping.get(lane, lane): -value if offset and lane == stage.stock.SCORE + 4 else value
                 for lane, value in down.items()})
            circuit.rows.append(expanded)
        for name, rows in source.phases.items():
            circuit.phases[stage.phase(role, name)].extend(translated[id(row)] for row in rows)
        for name, following in source.next.items():
            circuit.next[stage.phase(role, name)] = tuple(stage.phase(role, nxt) for nxt in following)
        spec = specs[role]
        entries = spec["entry_fields" if role == "slope" else "input_fields"]
        wires[role] = {"entry_fields": entries,
                       "entry_lanes": [circuit.lane(registers[role][name])[0] for name in entries],
                       "route": [action + offset for action in spec["route"]],
                       "request": spec["request"] | {"action": spec["request"]["action"] + offset}}
    layout = [[sorted(part.items()) for part in row] for row in circuit.rows]
    require(len(layout) <= stage.stock.FFN, "Combined slope and atan exceed the stock FFN")
    fit = {"ffn_rows": len(layout), "register_pairs": len(circuit.lanes), "draft_count": len(circuit.actions),
           "phase_ids": circuit.actions, "role_wires": wires, "row_sha256": digest(json.dumps(layout).encode())}
    return stage.Linked(circuit, originals, registers, wires, outputs, fit), mappings["atan"]


def slope_atan_weights(stage, linked, mapping):
    weights = linked.weights()
    atan = linked.original["atan"]
    attention = stage.atan_snap.weights(atan)
    remap = np.arange(stage.stock.WIDTH)
    remap[list(mapping)] = list(mapping.values())
    for name in ("attn_q", "attn_k", "attn_v", "attn_output"):
        rows, cols = np.nonzero(attention[name])
        dst_rows = remap[rows] if name == "attn_output" else rows
        dst_cols = cols if name == "attn_output" else remap[cols]
        weights[name][dst_rows, dst_cols] = attention[name][rows, cols]
    for name in ("attn_q_norm", "attn_k_norm"):
        weights[name] = attention[name]
    for field in stage.atan.ATTENTION_ONLY:
        old_raw, old_work = atan.lane(field)
        raw, work = mapping[old_raw], mapping[old_work]
        for name in ("nextn.hnorm", "nextn.shared_head_norm"):
            weights[name][raw] = attention[name][old_raw]
        matrix = "nextn.eh_proj"
        weights[matrix][work, stage.stock.WIDTH + raw] = attention[matrix][old_work, stage.stock.WIDTH + old_raw]
    return weights


def export_two_load(output, study, model_storage, baseline_manifest):
    """Export the optional fused slope/atan checkpoint with the archived screen checkpoint."""
    projection = renderer(study).projection
    stage = projection.stage
    models = stage.stock_models
    base_raw = Path(baseline_manifest).read_bytes()
    base = json.loads(base_raw)
    require(base["schema"] == SCHEMA, "Expected the standard carried projection manifest")
    linked, mapping = compile_slope_atan(stage, base["domains"])
    screen = stage.link()
    screen_directory = projection.JOINED / "shards"
    screen_logical = screen_directory / stage.MODEL
    screen_receipt = json.loads(screen_logical.with_suffix(".shards.json").read_bytes())
    path = stage.model(screen_directory, screen)
    require(path == Path(screen_receipt["primary"]["path"]), "Archived screen model pin differs")

    original, shared = (Path(model_storage[key]).resolve(strict=True) for key in ("original", "language"))
    require(model_storage["original_sha256"] == models.shard_models.BASE_SHA, "Projection source model pin differs")
    output = output.resolve()
    require(output.drive.lower() == shared.drive.lower(), "Use the shared language shard's volume")
    require(disk_usage(shared.parent).free >= 1024**3, "Projection volume needs 1 GiB for the split export")
    output.mkdir(parents=True)
    with patch.object(models, "SHARED", shared):
        combined = models.build_split(output / "live-slope-atan.temporary.gguf",
                                      slope_atan_weights(stage, linked, mapping), original=original,
                                      draft_count=len(linked.circuit.actions))
    require(combined["shared_sha256"] == model_storage["language_sha256"] == screen_receipt["shared_sha256"],
            "Projection language shard pin differs")
    manifest = output / MANIFEST
    save_json(manifest, {"schema": TWO_LOAD_SCHEMA, "runtime": "stock Prism b12128", "domains": base["domains"],
                         "baseline_manifest_sha256": digest(base_raw),
                         "slope_atan": model_pin(models, combined) | linked.fit,
                         "screen": model_pin(models, screen_receipt) | screen.fit})
    return manifest


def same_layout(pin, layout):
    return json.dumps({key: pin[key] for key in layout}, sort_keys=True) == json.dumps(layout, sort_keys=True)


def prepare_two_load(stage, domain_plan, manifest, base_raw):
    raw = Path(manifest).read_bytes()
    variant = json.loads(raw)
    require(variant["schema"] == TWO_LOAD_SCHEMA and variant["runtime"] == "stock Prism b12128"
            and variant["domains"] == domain_plan and variant["baseline_manifest_sha256"] == digest(base_raw),
            "Two-load projection does not match the standard carried projection")
    linked, mapping = compile_slope_atan(stage, domain_plan)
    screen = stage.link()
    require(same_layout(variant["slope_atan"], linked.fit) and same_layout(variant["screen"], screen.fit),
            "Two-load projection circuits differ from their exported checkpoints")
    combined, screen_model = (check_pin(stage.stock_models, variant[role]) for role in ("slope_atan", "screen"))
    atan = linked.original["atan"]
    raw_lanes = [atan.lane(name)[0] for name in atan.lanes]
    target_lanes = [mapping[lane] for lane in raw_lanes]

    def prepare(_directory, angles):
        original = stage.atan.seeds(atan, stage.atan.pages(angles.arctangent))
        seeds = np.zeros_like(original)
        seeds[:, :2] = original[:, :2]
        seeds[:, target_lanes] = original[:, raw_lanes]
        return linked, combined, screen, screen_model, seeds

    return prepare, variant | {"manifest_sha256": digest(raw)}


def produce_two_load(serial, camera, domain, prefix, points, options, angles, prepared):
    stage, admit = serial.projection.stage, serial.admit
    linked, combined, screen, screen_model, seeds = prepared
    dispatch = stage.dispatch
    profiles = {role: prefix.with_name(f"{prefix.name}-{role}") for role in ("slope-atan", "screen")}
    charges, snapshots = {}, {}
    start = perf_counter()
    with dispatch.range_run.hardware_lock():
        with dispatch.bus(combined, linked.circuit, profiles["slope-atan"], wave_size=32) as engine:
            rows = (linked.encode("slope", slope_inputs(stage.slope, camera, wave, domain))
                    for wave in stage.split.waves(points))
            terminals = stage.batch(engine, linked, "slope", rows)
            result, snapshots["slope"] = stage.packets(engine, linked.wires["slope"], "slope", prefix, terminals)
            slopes = result.reshape(-1, 2)[:len(points)].tolist()
            charges["slope"] = engine.positions

            seed_phase = stage.phase("atan", "seed_page")
            for wave in range(0, len(seeds), engine.wave_size):
                engine.wave([(seed_phase, row, True) for row in seeds[wave:wave + engine.wave_size]], seed=True)
            rows = (linked.encode("atan", stage.atan.inputs(wave)) for wave in stage.atan_probe.waves(slopes))
            route = tuple(stage.phase("atan", phase) for phase in stage.atan_snap.STAGES)
            terminals = engine.independent(rows, route[0], route[-1], len(route), faults=(stage.phase("atan", "reject"),))
            result, snapshots["atan"] = stage.packets(engine, linked.wires["atan"], "atan", prefix, terminals)
            require(np.all((result >= 0) & (result <= 255)), "Two-load atan terminal has invalid byte limbs")
            bams = np.ascontiguousarray(result, dtype=np.uint8).view("<u4").reshape(-1)[:len(points)].tolist()
            charges["atan"] = engine.positions - charges["slope"]

        pairs = admit.screen_pairs(options, bams)
        with dispatch.bus(screen_model, screen.circuit, profiles["screen"], wave_size=32) as engine:
            groups = (pairs[i:i + stage.screen.LANES] for i in range(0, len(pairs), stage.screen.LANES))
            rows = (screen.encode("screen", stage.screen.inputs(camera["angle"], wave)) for wave in groups)
            terminals = stage.batch(engine, screen, "screen", rows)
            result, snapshots["screen"] = stage.packets(engine, screen.wires["screen"], "screen", prefix, terminals)
            charges["screen"] = engine.positions

    distribution = {"slope-atan": charges["slope"] + charges["atan"], "screen": charges["screen"]}
    receipts = {role: dispatch.receipt(path.with_suffix(".bus.json")) for role, path in profiles.items()}
    require(all(receipt["complete"]["charged_positions"] == distribution[role]
                and receipt["complete"]["parked_text_unchanged"] for role, receipt in receipts.items())
            and receipts["slope-atan"]["parked"]["text"] == receipts["screen"]["parked"]["text"],
            "Two-load projection receipts differ from charged positions or parked language")
    windows = result.reshape(-1, 3)[:len(pairs)].tolist()
    expected = [angles.point(x - camera["x"], y - camera["y"]) for x, y in points]
    require([tuple(pair) for pair in slopes] == [admit.slope_probe.source_slope(camera, point) for point in points]
            and bams == expected and admit.normalize_windows(windows) == admit.normalize_windows(
                admit.source_windows(angles, camera, admit.screen_pairs(options, expected))),
            "Two-load physical slope, atan, or screen differs from the source")
    return {"camera": camera, "positions": charges, "charged_positions": sum(charges.values()),
            "seconds": perf_counter() - start, "snapshots": snapshots, "stock_text_unchanged": True,
            "projection_contexts": "serial-two-load", "producer_bus_positions": distribution,
            "source_verification": {"slope_points": len(slopes), "atan_points": len(bams), "screen_pcs": len(pairs)},
            "screen_by_pc": dict(zip(options, windows, strict=True))}


@contextmanager
def bind(study, manifest, *, bus=None, two_load=None):
    """Install the widened slope input and serial stock worker before preflight."""
    serial = renderer(study)
    projection = serial.projection
    stage = projection.stage
    raw = Path(manifest).read_bytes()
    plan = json.loads(raw)
    require(plan["schema"] == SCHEMA and plan["runtime"] == "stock Prism b12128",
            "Expected the stock carried projection manifest")
    transport = nullcontext()
    if bus is not None:
        from projection_transport import CAP, checked_bus, profile

        transport = patch.object(stage.dispatch, "BUS", checked_bus(Path(bus)))

    if two_load is not None:
        prepare, variant = prepare_two_load(stage, plan["domains"], two_load, raw)
        plan["two_load"] = variant
    else:
        linked = compile_linked(stage, plan["domains"])
        atan = stage.atan_snap.build()
        require(same_layout(plan["slope_screen"], linked.fit) and same_layout(plan["atan"], stage.atan_snap.abi(atan)),
                "Projection circuit differs from the exported checkpoint")
        combined, atan_model = (check_pin(stage.stock_models, plan[role]) for role in ("slope_screen", "atan"))

        def prepare(_directory, angles):
            seeds = stage.atan.seeds(atan, stage.atan.pages(angles.arctangent))
            return linked, combined, atan, atan_model, seeds

    def produce(camera, domain, directory, prefix, points, options, angles, *, prepared=None):
        require(normalize_domains((domain,))[0] in plan["domains"], "Projection camera tile is absent from the export")
        camera_in_domain(camera, domain)
        require_slope_domain(domain, points)
        require(camera["pitch"] == 0, "Projection requires the zero-pitch viewport")
        prepared = prepared if prepared is not None else prepare(directory, angles)
        if two_load is not None:
            result = produce_two_load(serial, camera, domain, prefix, points, options, angles, prepared)
            result["projection_variant_sha256"] = variant["manifest_sha256"]
        else:
            widened_inputs = partial(slope_inputs, stage.slope, domain=domain)
            with patch.object(stage.slope, "inputs", widened_inputs):
                result = serial.produce(camera, domain, directory, prefix, points, options, angles, prepared=prepared)
        if bus is not None:
            positions = result["producer_bus_positions"] if two_load is not None else result["positions"]
            result |= {"projection_transport_context": CAP, "context_buses": profile(prefix, CAP, positions)}
        return result

    with transport, patch.multiple(projection, prepare=prepare, produce=produce):
        yield plan


def output_paths(prefix, bus_roles=ROLES):
    for role in ROLES:
        yield prefix.with_suffix(f".{role}.bin")
    for role in bus_roles:
        role_prefix = prefix.with_name(f"{prefix.name}-{role}")
        yield role_prefix.with_suffix(".bus.json")
        yield role_prefix.with_suffix(".stderr.log")


def publish_files(directory, files):
    """Publish verified files in order. The manifest or bank is the final file."""
    for path, data in files.items():
        require(not path.exists() or path.read_bytes() == data, f"Projection output differs at {path.name}")
    with TemporaryDirectory(prefix="projection-publish-", dir=directory) as temporary:
        for index, (path, data) in enumerate(files.items()):
            staged = Path(temporary) / str(index)
            staged.write_bytes(data)
            try:
                os.link(staged, path)
            except FileExistsError:
                require(path.read_bytes() == data, f"Projection output differs at {path.name}")


def json_bytes(data):
    return (json.dumps(data, indent=2) + "\n").encode()


def consume_early(source, prefix, camera, domain, frame, camera_source, upstream_positions, wad_program_sha256, *,
                  expected_positions, player_receipt_sha256, artifact_sha256, ticket_sha256, frame_start_ns,
                  two_load_sha256=None):
    """Join an early physical projection to its now-complete ticker publication."""
    source = Path(source).resolve(strict=True)
    source_raw = source.read_bytes()
    early = json.loads(source_raw)
    report = early["report"]
    require(early["schema"] == EARLY_SCHEMA and early["frame"] == frame
            and early["domain"] == normalize_domains((domain,))[0] and early["frame_start_ns"] == frame_start_ns
            and frame_start_ns <= early["projection_start_ns"] <= early["projection_complete_ns"] <= perf_counter_ns()
            and early["player_receipt_sha256"] == player_receipt_sha256 and early["artifact_sha256"] == artifact_sha256
            and early["interactive_ticket_sha256"] == ticket_sha256 and report["camera"] == camera
            and report["immutable_program_sha256"] == wad_program_sha256 and report["tic"] == frame,
            "Early physical projection differs from the completed ticker camera, program, or release")
    require(report["positions"] == expected_positions and sum(expected_positions.values()) == report["charged_positions"]
            and report["stock_text_unchanged"] and report.get("projection_variant_sha256") == two_load_sha256
            and report["projection_contexts"] == ("serial-two-load" if two_load_sha256 is not None else "serial")
            and report["projection_transport_context"] == 2048,
            "Early physical projection differs from the admitted serial position ledger")

    bus_positions = expected_positions
    if two_load_sha256 is not None:
        bus_positions = {"slope-atan": expected_positions["slope"] + expected_positions["atan"],
                         "screen": expected_positions["screen"]}
    source_prefix = source.with_name("angles")
    paths = tuple(output_paths(source_prefix, bus_positions))
    require(early["files_sha256"].keys() == {path.name for path in paths}, "Early physical projection file inventory differs")
    data = {path.name: path.read_bytes() for path in paths}
    require({name: digest(raw) for name, raw in data.items()} == early["files_sha256"],
            "Early physical projection artifact changed after publication")
    require(all(report["snapshots"][role] == digest(data[f"angles.{role}.bin"]) for role in ROLES),
            "Early physical projection snapshots differ from the transport receipt")
    parked = []
    for role, positions in bus_positions.items():
        events = {record["event"]: record for record in map(json.loads, data[f"angles-{role}.bus.json"].splitlines())}
        complete = events["complete"]
        require(positions == complete["charged_positions"] and complete["parked_text_unchanged"]
                and events["context"]["n_ctx"] == 2048 and report["context_buses"][role]["charged_positions"] == positions,
                f"Early physical projection {role} receipt differs from its ledger")
        parked.append(events["parked"]["text"])
    require(all(value == parked[0] for value in parked), "Early physical projection buses disagree on parked language")

    report |= {"camera_source": camera_source, "upstream_positions": upstream_positions,
               "early_projection_sha256": digest(source_raw)}
    files = dict(zip(output_paths(prefix, bus_positions), data.values(), strict=True))
    files[prefix.with_suffix(".screen-bank.json")] = json_bytes(report)
    publish_files(prefix.parent, files)
    return report


def player_camera(serial, path, pre, branch, frame_start):
    from runtime import stock_launcher

    receipt = json.loads(path.read_bytes())
    prefix = path.parent / f"player-{branch['tic']}"
    require(path == prefix.with_suffix(".camera.json") and receipt["schema"] == "step4a-stock-player-camera-v1"
            and receipt["terminal"] == "player_boundary" and receipt["epoch"] == branch["tic"]
            and receipt["frame_start_ns"] == frame_start
            and receipt["source_state_sha256"] == digest(pre) and receipt["parked_text_unchanged"]
            and receipt["stock_plan_sha256"] == branch["stock_plan_sha256"]
            and receipt["player_plan_sha256"] == branch["player_plan_sha256"]
            and receipt["command_artifact_sha256"] == branch["artifact_sha256"]
            and receipt["interactive_ticket_sha256"] == branch["interactive_ticket_sha256"]
            and receipt["packets"]["commands"] == stock_launcher.command_fields(branch["bytes"].hex()),
            "Early projection was released with another player, command, carry, or frame clock")
    paths = ((".launch.json", "stock_launch_sha256"), (".json", "stock_trace_sha256"),
             (".handoff.bin", "history_sha256"), (".run-0.final.bin", "cache_sha256"),
             (".mv_commit.kv.f16.bin", "physical_kv_row_sha256"))
    artifacts = {suffix: prefix.with_suffix(suffix).read_bytes() for suffix, _ in paths}
    require(all(digest(artifacts[suffix]) == receipt[key] for suffix, key in paths)
            and receipt["cache_path"] == prefix.with_suffix(".run-0.final.bin").name
            and receipt["physical_kv_row"] == prefix.with_suffix(".mv_commit.kv.f16.bin").name,
            "Early projection physical player evidence changed")
    wire_raw = serial.admit.PLAYER_WIRE.read_bytes()
    require(digest(wire_raw) == receipt["typed_read_decode_sha256"], "Early projection player ABI differs")
    wire = json.loads(wire_raw)
    meta, keys, values = serial.projection.stage.dispatch.physical.read_snapshot(artifacts[".run-0.final.bin"])
    index, = (i for i, row in enumerate(meta) if row[0] == receipt["position"])
    retained = keys[index].astype("<f2").tobytes() + values[index].astype("<f2").tobytes()
    require(meta[index, 4] == wire["movement_commit_action"] and retained == artifacts[".mv_commit.kv.f16.bin"],
            "Early projection requires the retained physical player terminal")
    command = wire["live_frame_state"]["commands"]
    words = values[index, command["group"], command["channels"]].astype("<f4") * command["gain"]
    frozen = branch["bytes"]
    require(words.tolist() == list(frozen[:2] + b"\x00" + frozen[2:]), "Physical player terminal command differs")
    camera = serial.admit.decode_player_row(retained, receipt["physical_kv_row_sha256"])
    return camera, receipt


def hold_early(study, output, tile, *, two_load=None):
    from runtime.stock_session import bind_worker_command

    tile_path = tile / "stock-tile.json"
    tile_raw = tile_path.read_bytes()
    tile_spec = json.loads(tile_raw)
    live = tile_spec["live"]
    frame, domain = live["frame"], tile_spec["domain"]
    manifest = Path(live["projection"])
    admission_raw = (tile / "admission.json").read_bytes()
    admission = json.loads(admission_raw)
    require(frame in (1021, 1022) and domain == admission["domain"] and
            digest(admission_raw) == tile_spec["pins"]["admission"] and
            digest(manifest.read_bytes()) == live["projection_sha256"], "Early projection tile or manifest changed")

    serial = renderer(study)
    projection, admit = serial.projection, serial.admit
    angles = admit.cert.opaque.Angles(admit.cert.SOURCE, Counter())
    world = admit.cert.wad_map(angles)
    with admit.work_domain(domain):
        root, code = admit.compile_program(world, admit.traversal.compile_topology(world, angles))
        points, options = admit.project_options(world, code)
    require_slope_domain(domain, points)
    program_sha = digest(admit.code_bytes(code))
    expected = admission["static_position_ledger"]["projection"]
    require(root == admission["program"]["root_pc"] and program_sha == tile_spec["program_sha256"]
            == admission["program"]["sha256"] and len(points) == admission["projection"]["points"]
            and len(options) == admission["projection"]["options"] and all(len(row["options"]) == 1 for row in options.values()),
            "Early stock projection rebuilt a different WAD program or projection bank")

    bus = study / "renderer/projection-ctx2048/projection_feedback_ctx2048.exe"
    with bind(study, manifest, bus=bus, two_load=two_load) as plan:
        prepared = projection.prepare(None, angles)
        ready = perf_counter_ns()
        ready_record = {"ready": "projection", "ready_ns": ready, "frame": frame,
                        "tile_sha256": digest(tile_raw), "projection_sha256": live["projection_sha256"],
                        "model_sha256": plan["slope_screen"]["virtual_sha256"], "program_sha256": program_sha}
        if two_load is not None:
            ready_record |= {"projection_two_load_sha256": plan["two_load"]["manifest_sha256"],
                             "model_sha256": plan["two_load"]["slope_atan"]["virtual_sha256"]}
        print(json.dumps(ready_record), flush=True)
        if not (line := sys.stdin.readline().strip()):
            return
        release = json.loads(line)
        frame_start = release["frame_start_ns"]
        pre_path, player, artifact = (Path(release[key]).resolve(strict=True) for key in ("pre", "player", "artifact"))
        outer_plan = pre_path.with_name("stock-plan.json").read_bytes()
        pre = pre_path.read_bytes()
        branch = bind_worker_command(pre, outer_plan, artifact.read_bytes(), release["artifact_sha256"])
        require(ready <= frame_start <= perf_counter_ns() and branch["tic"] == frame
                and branch["interactive_ticket_sha256"] == release["interactive_ticket_sha256"]
                and any(Path(name).resolve() == tile_path and sha == digest(tile_raw)
                        for name, sha in json.loads(outer_plan)["components"].items()),
                "Early projection release differs from its frame, command ticket, or tile")
        player_raw = player.read_bytes()
        camera, receipt = player_camera(serial, player, pre, branch, frame_start)
        require(player.read_bytes() == player_raw and frame_start <= receipt["physical_publication_ns"] <= perf_counter_ns(),
                "Physical player changed before early projection")
        camera_in_domain(camera, domain)
        owner = release["render_lock_owner"]
        require(owner is None or str(owner) == str(os.getppid()), "Early projection has a different render lock owner")
        output.mkdir()
        prefix = output / "angles"
        start = perf_counter_ns()
        env = {"QWENPU_RENDER_LOCK_OWNER": str(owner) if owner is not None else "", "QWENPU_RENDER_DEFER_LANGUAGE": "1"}
        with patch.dict(os.environ, env):
            report = projection.produce(camera, domain, None, prefix, points, options, angles, prepared=prepared)
        require(report["positions"] == expected, "Early physical projection charged a different position ledger")
        report |= {"immutable_program_sha256": program_sha, "tic": frame}
        path = output / EARLY_MANIFEST
        early = {"schema": EARLY_SCHEMA, "frame": frame, "domain": domain, "frame_start_ns": frame_start,
                 "projection_start_ns": start, "projection_complete_ns": perf_counter_ns(),
                 "artifact_sha256": branch["artifact_sha256"], "interactive_ticket_sha256": branch["interactive_ticket_sha256"],
                 "player_receipt_sha256": digest(player_raw), "report": report,
                 "files_sha256": {file.name: digest(file.read_bytes()) for file in output_paths(prefix, report["context_buses"])}}
        raw = json_bytes(early)
        publish_files(output, {path: raw})
        print(json.dumps({"complete": "projection", "frame": frame, "early_projection": str(path),
                          "early_projection_sha256": digest(raw), "charged_positions": report["charged_positions"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("action", choices=("hold-early", "export-two-load"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--tile", required=True, type=Path)
    parser.add_argument("--projection-two-load", type=Path)
    args = parser.parse_args()
    require(args.archive.is_dir(), "Stock archive directory is absent")
    study, output, tile = args.study.resolve(strict=True), args.output.resolve(), args.tile.resolve(strict=True)
    if args.action == "export-two-load":
        spec = json.loads((tile / "stock-tile.json").read_bytes())
        path = export_two_load(output, study, spec["model_storage"], Path(spec["live"]["projection"]))
        print(json.dumps({"projection_two_load": str(path), "sha256": digest(path.read_bytes())}), flush=True)
    else:
        hold_early(study, output, tile, two_load=args.projection_two_load)


if __name__ == "__main__":
    main()
