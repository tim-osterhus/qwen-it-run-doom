"""Produce the E1M4 discharge draw stream from a newly published ticker world."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import replace
from functools import partial
from importlib import import_module
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter, perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

from runtime import combat_actor_projection as actors, combat_bsp_branch as bsp, stock_launcher
from runtime import combat_bsp_dispatch_stock as dispatch, combat_discharge_render as render
from runtime import combat_endpoint_scale as scale, combat_plane_layers_stock as layers
from runtime import combat_wall_layers_stock as walls, combat_world_layers_stock as world
from runtime import interactive_planes as planes, interactive_projection as projection
from runtime.bsp_branch import option_rows
from runtime.combat_attack_tic import native_window
from runtime.combat_discharge_stock import GPU, pinned_model
from runtime.interactive_renderer import check_archive, compact_feedback
from runtime.stock_session import digest, encode, read, require, save_exact
from stock_draw.bsp import bind_inputs
from stock_draw.qualify import bind_state
from verify_evidence import canonical_draw, native_draws


FRAME = 1024
LABELS = ("attack", "yaw-attack")
MODELS = Path.home() / ".codex/qwenpu-step4b-evidence/model-storage"


def publish(path, value):
    save_exact(path, encode(value))


def admitted_layout(resources):
    """Compile immutable rows from camera bounds and the anchor's mounted map."""
    anchor, _ = stock_launcher.read_anchor(stock_launcher.ROOT)
    bounds = read(resources / "endpoint-scale-cpu-frontier-v2/endpoint-scale.cpu.json")["cases"]
    tiles = {label: bounds[f"{label}-{FRAME}"]["domain"] for label in LABELS}
    layout = []
    for label, domain in tiles.items():
        camera = {axis: sum(domain[axis]) // 2 for axis in "xy"} | {"angle": domain["angle"][0]}
        layout.append((label, anchor | {"player": anchor["player"] | camera | {"extralight": 1}}, None))
    return tiles, layout


def reference(api, base, prefix, environment):
    receipt = prefix.with_suffix(".bus.json")
    with prefix.with_suffix(".stderr.log").open("xb") as log:
        subprocess.run((api.BUS, "--reference", api.NATIVE.RUNTIME, base, receipt), check=True, timeout=45,
                       env=environment, stdout=subprocess.DEVNULL, stderr=log, creationflags=subprocess.CREATE_NO_WINDOW)
    require(GPU in prefix.with_suffix(".stderr.log").read_text(), "Untouched Bonsai control did not use the GTX 1080")
    return api.receipt(receipt)


def verify_bus(api, prefix, positions, control):
    if not control.get("defer_language"):
        return dispatch.verify_bus(api, prefix, positions, control)
    path = prefix.with_suffix(".bus.json")
    observed = api.receipt(path)
    complete = observed["complete"]
    require(0 < positions == complete["charged_positions"] <= stock_launcher.FRAME_TARGET["positions"]
            and complete["parked_text_unchanged"] and complete["deferred_language_handoff"]
            and observed["parked"]["text"] == control["parked"]["text"]
            and f"using device CUDA0 ({GPU})".encode() in prefix.with_suffix(".stderr.log").read_bytes(),
            f"Deferred stock renderer control differs at {prefix.name}")
    return digest(path.read_bytes())


def measured_bus(api, prefix, positions, control):
    pin = verify_bus(api, prefix, positions, control)
    receipt = api.receipt(prefix.with_suffix(".bus.json"))
    return {"bus_sha256": pin, "stock_bus_seconds": receipt["complete"]["seconds"], "positions": positions}


def checkpoint(models, logical, wire, weights, base, shared):
    manifest = logical.with_suffix(".shards.json")
    layout = logical.with_suffix(".rows.json")
    count = wire["draft_count"]
    if manifest.is_file():
        split = read(manifest)
        if not layout.is_file():
            expected, _, _ = models.shard_models.plan_direct(weights, base=base, draft_count=count,
                                                             scratch=logical.parent)
            require(expected["original_monolith_sha256"] == split["original_monolith_sha256"],
                    f"Reused {logical.name} has different stock tensors")
    else:
        with patch.object(models, "SHARED", shared):
            split = models.build_split(logical, weights, original=base, draft_count=count)
    require(split["verified_base_sha256"] == stock_launcher.BASE_CHECKPOINT_SHA256
            and Path(split["language"]["path"]).samefile(shared), "Draw checkpoint changed the base language")
    model = models.resolve(logical, split["original_monolith_sha256"])
    publish(layout, {"row_sha256": wire["row_sha256"], "draft_count": count,
                     "shard_manifest_sha256": digest(manifest.read_bytes())})
    return model


def prepare_geometry(study, resources, work, worker, layout, tiles, binding):
    admit, frontend, angles, domain, root, code, image, points, options, graph = bsp.setup(study, layout)
    save_exact(work / "wad-program.bin", image)
    api, models, extension = worker.dispatch, worker.stock_models, import_module("extended_tile")
    base, shared = pinned_model(api)
    circuit = admit.live_dispatch.build(code, model_facts=True)
    fields = (*admit.live_dispatch.IDENTITY, "selected_first", "selected_end")
    bus = admit.live_dispatch.stock
    requests = import_module("plane_requests")
    wire = {"draft_count": len(circuit.actions), "row_sha256": requests.row_fingerprint(circuit),
            "score_lanes": list(range(bus.SCORE, bus.SCORE + 7)),
            "terminal_action": circuit.actions["wall_reply"],
            "request": {"group": 3, "gain": 256, "tag_channel": len(fields)}}
    pc_model = checkpoint(models, work / "pc.gguf", wire, requests.packet_weights(circuit, wire, fields), base, shared)
    control_model = checkpoint(models, work / "selector.gguf", graph.abi(), graph.weights(), base, shared)
    projection_plan = resources / "projection-combat-reexport/projection.json"
    projected = read(projection_plan)
    manifest = work / "projection/projection.json"
    if not manifest.is_file():
        if all(Path(path).is_file() for path in projected["slope_screen"]["files"]):
            manifest = projection_plan
        else:
            manifest = projection.export(work / "projection", study, binding, projected["domains"])
    require(read(manifest)["domains"] == projected["domains"], "Stock projection changed its admitted camera domains")
    scale_models = {}
    distance_model, distance_pin = None, None
    for label, tile in tiles.items():
        with admit.work_domain(tile):
            distance = admit.distance.build(True, combined=True, along=True)
            joined = extension.join(angles)
        distance_wire = admit.distance.abi(distance, True, True, True)
        scale_wire = extension.abi(joined)
        if distance_model is None:
            distance_model = checkpoint(models, work / "distance.gguf", distance_wire,
                                        admit.distance.weights(distance, True, True, True), base, shared)
            distance_pin = distance_wire["row_sha256"]
        require(distance_pin == distance_wire["row_sha256"], "Discharge poses need different stock distance rows")
        model = checkpoint(models, work / f"{label}-scale.gguf", scale_wire, extension.weights(joined), base, shared)
        scale_models[label] = SimpleNamespace(domain=tile, distance=(distance_model, distance_wire, distance),
                                                joined=(model, scale_wire, joined),
                                                seeds=extension.cells.seed_rows(joined, angles, compact_key=True))
    clip = study.parent / "models/resume-3a-staging/clip-step.temporary.gguf"
    models.resolve(clip, read(clip.with_suffix(".manifest.json"))["sha256"])
    return SimpleNamespace(admit=admit, frontend=frontend, angles=angles, domain=domain, root=root, code=code,
                           points=points, options=options, graph=graph, api=api, models=models,
                           base=base, shared=shared, circuit=circuit, pc_model=pc_model, control_model=control_model,
                           scale_models=scale_models, extension=extension, clip=clip, manifest=manifest)


def prepare_walls(worker, wide, work, base):
    wall = worker.wall
    fixtures = wall.FINAL / "range/live_texture/split-stock"
    models = wall.preflight_wall_models(fixtures / "texture.shards.json", fixtures / "wall.shards.json", base)
    circuit, wire, seeds = walls.emitter_layout(worker, wide)
    logical = MODELS / "wall-t1024-122623-v1/wall-reciprocal.gguf"
    archive = read(logical.with_suffix(".layout.json"))
    require(archive["wire"] == json.loads(json.dumps(wire)) and archive["seed_sha256"] == digest(seeds),
            "Reciprocal stock model layout differs from the compiled circuit")
    shard = read(logical.with_suffix(".shards.json"))
    if Path(shard["primary"]["path"]).is_file() and Path(shard["language"]["path"]).is_file():
        model = worker.stock_models.resolve(logical, archive["virtual_sha256"])
    else:
        base, shared = pinned_model(worker.dispatch)
        model = checkpoint(worker.stock_models, work / logical.name, wire, wall.wall.weights(circuit), base, shared)
    return replace(models, emitter=model, emitter_circuit=circuit, emitter_wire=wire), seeds


def prepare_actors(study, geometry, layout, work, stack):
    import actor_rotation as rotation
    import actor_transform as transform
    import actor_variant

    pairs, _, _ = actors.compile_linked(geometry.angles, [state["player"] for _, state, _ in layout])
    legacy = study.parent / "step3b"
    worker = world.load_module("combat_live_actor_worker", legacy / "world_projection/stock_projection.py")
    if not (work / "actor-linked.json").is_file():
        with patch.object(actor_variant, "SHARDS", geometry.shared.parent):
            actor_variant.export(pairs, work, geometry.base)
    with patch.object(worker, "Linked", side_effect=lambda _angles, group: pairs[group]):
        models = worker.LinkedBuses(geometry.angles, work)
    source = rotation.inputs

    def shifted(camera, group, assets):
        packet = source(camera, group, assets)
        for axis in "xy":
            high = camera[axis] // transform.F
            delta = max(-512, min(511, high)) - high
            packet[f"c{axis}h"] += delta
            for lane in range(rotation.LANES):
                packet[rotation.name(lane, f"{axis}h")] += delta
        return packet

    stack.enter_context(patch.object(rotation, "inputs", shifted))
    return worker, models


def prepare_world(worker, legacy, output):
    spec = SimpleNamespace(profile="baseline", output=output / "world", models=legacy / ".models")
    return worker.geometry_input(spec), worker.order_world(spec), worker.geometry_output(spec)


@contextmanager
def prepare(study, archive, resources, work, *, physical=True, defer_language=False, parallel_layers=False,
            draw_outputs=(), two_load_projection=False, prime_projection=None):
    """Mount the renderer and prepare its immutable checkpoints before release."""
    started = perf_counter()
    study, archive, resources, work = (Path(path).resolve() for path in (study, archive, resources, work))
    if not physical:
        producer = SimpleNamespace(study=study, draw=render.load_draw(study), physical=False,
                                   prepare_seconds=perf_counter() - started)
        yield producer
        return

    tile = check_archive(archive)
    work.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        worker, wide = stack.enter_context(walls.renderer(study, archive))
        tiles, layout = admitted_layout(resources)
        binding = read(tile / "stock-tile.json")["model_storage"]
        geometry = prepare_geometry(study, resources, work, worker, layout, tiles, binding)
        stock_wall = prepare_walls(worker, wide, work, geometry.base)
        actor_worker, actor_models = prepare_actors(study, geometry, layout, work / "actors", stack)
        legacy = study.parent / "step3b"
        io = SimpleNamespace(load=read, save=publish)
        with patch.dict("sys.modules", {"frame_trial": io}):
            world_worker = world.load_module("combat_live_world_worker", legacy / "frame_worker.py")
        world_workers = {Path(path).resolve(): prepare_world(world_worker, legacy, Path(path).resolve())
                         for path in draw_outputs}
        actor_assets = geometry.admit.fixed_atlas
        actor_assets = actor_assets.Assets(actor_assets.SOURCE, actor_assets.WAD, actor_assets.SUPPORT)
        import stock_screen
        screen = legacy / "screen_layers/screen-v2.temporary.gguf"
        screen = stock_screen.prepare_production(screen, geometry.base, widget_path=screen.with_suffix(".layout.json"))
        delivery = planes.load_delivery(study)
        plane_models = {}
        for label, tile in tiles.items():
            config = read(resources / "layers-planes-stock-t1024-v2" / label / "planes-models.json")
            with planes.ray_domain(delivery, tile, FRAME, layers.RAY_GAP_MAX):
                plane_models[label] = delivery.prepare_production(*(config[key] for key in planes.MODEL_KEYS),
                                                                  prechecked=config["preflight"])
        api = geometry.api
        from projection_transport import CAP, checked_bus

        executable = checked_bus(study / "renderer/projection-ctx2048/projection_feedback_ctx2048.exe")
        environment = api.environment()
        environment.pop("QWENPU_RENDER_DEFER_LANGUAGE", None)
        variant = None
        if two_load_projection:
            directory = work / "projection-two-load"
            variant = directory / projection.MANIFEST
            if not variant.is_file():
                variant = projection.export_two_load(directory, study, binding, geometry.manifest)
        project = stack.enter_context(import_module("runtime.combat_projection_probe").stock_windows(
            study, geometry.manifest, geometry.angles, two_load=variant,
            prime=(executable, prime_projection) if prime_projection is not None else None))
        yield SimpleNamespace(study=study, physical=True, work=work, geometry=geometry, worker=worker, wide=wide,
                              tiles=tiles, control=None, environment=environment, project=project, wall=stock_wall,
                              actor_worker=actor_worker, actor_models=actor_models, actor_assets=actor_assets,
                              screen=screen, world_worker=world_worker, world_workers=world_workers,
                              legacy=legacy, delivery=delivery, planes=plane_models,
                              feedback=executable, capacity=CAP, defer_language=defer_language,
                              parallel_layers=parallel_layers,
                              prepare_seconds=perf_counter() - started)


@contextmanager
def activate(producer, *, control=False):
    api = producer.geometry.api
    environment = producer.environment
    if producer.defer_language and not control:
        environment = environment | {"QWENPU_RENDER_DEFER_LANGUAGE": "1"}
    with (patch.object(api, "environment", return_value=environment),
          compact_feedback(api, producer.feedback, producer.capacity), patch.object(scale, "verify_bus", verify_bus)):
        yield


def arm(producer):
    """Read the independent Bonsai language control once before the live release."""
    if producer.physical and producer.control is None:
        started = perf_counter()
        api = producer.geometry.api
        prefix = producer.work / f"untouched-{os.getpid()}-{perf_counter_ns()}"
        with activate(producer, control=True), api.range_run.hardware_lock():
            producer.control = reference(api, producer.geometry.base, prefix, producer.environment)
        producer.control["defer_language"] = producer.defer_language
        producer.control_sha256 = digest(prefix.with_suffix(".bus.json").read_bytes())
        producer.control_seconds = perf_counter() - started


def select(geometry, camera, prefix):
    graph = geometry.graph
    operands = graph.inputs(camera)
    with geometry.api.bus(geometry.control_model, graph.circuit, prefix) as engine:
        for phase, following in zip(graph.stages, (*graph.stages[1:], graph.stages[-1]), strict=True):
            winner = engine.step(phase, raw=graph.encode_feedback(operands) if phase == graph.stages[0] else None,
                                 keep=phase == graph.stages[-1])
            require(winner == following, "Stock camera selector left its admitted action route")
        raw = engine.snapshot()
    meta, _, values = geometry.api.range_run.read_snapshot(raw)
    wire = graph.abi()
    require(meta[:, 0].tolist() == [engine.positions - 1] and meta[0, 4] == wire["terminal_action"],
            "Stock camera selector returned a stale terminal")
    controls = graph.controls(graph.decode(values[0, wire["request"]["group"]]))
    save_exact(prefix.with_suffix(".snapshot.bin"), raw)
    return controls, engine.positions


def scales_for(geometry, state, label, windows, output, control):
    g = geometry
    prepared = g.scale_models[label]
    distance_model, distance_wire, distance = prepared.distance
    joined_model, joined_wire, joined = prepared.joined
    started = perf_counter()
    camera, _, _, wide, expected, _, _, content = scale.prepare_case(
        g.admit, g.extension, g.frontend, g.angles, g.code, state, windows, {},
        compiled=(prepared.domain, distance, joined))
    schedule_seconds = perf_counter() - started
    _, _, records, _, _, along, _ = content
    ext = g.extension
    rom = ext.cells.rom
    keys, raw, distance_report = scale.physical_packets(g.api, rom, distance_model, distance, distance_wire,
        ext.scale.atlas_rows(camera, records, along), output / "distance", control)
    half, basis = ext.scale.basis_values(keys, raw, along)
    groups, raw, scale_report = scale.physical_packets(g.api, rom, joined_model, joined, joined_wire,
        ext.rows(camera, state["sectors"], content, half, wide), output / "scale", control, prepared.seeds)
    scales = {key: int(value) for keys, row in zip(groups, raw, strict=True)
              for key, value in zip(keys, row[:len(keys)], strict=True)}
    require(scales == expected, "The physical scale terminals differ from exact source arithmetic")
    return scales, basis, distance_report, scale_report | {"schedule_seconds": schedule_seconds}


def draw_geometry(producer, state, label, output, positions, reports):
    g = producer.geometry
    camera = bsp.camera_from(state)
    control = producer.control
    api = g.api
    with api.range_run.hardware_lock():
        started = perf_counter()
        prefix = output / "selector"
        controls, count = select(g, camera, prefix)
        positions["bsp_selector"] = count
        reports["bsp_selector"] = {"seconds": perf_counter() - started} | measured_bus(api, prefix, count, control)
        selected = option_rows(g.options, controls)
        bank = producer.project(camera, output / "projection", g.points, selected)
        windows = dispatch.consume_windows(g.admit, bank)
        positions.update({f"projection_{role}": count for role, count in bank["positions"].items()})
        require(bank["charged_positions"] == sum(bank["positions"].values()) == sum(
            bank["producer_bus_positions"].values()), "Projection position ledgers differ")
        reports["projection"] = bank | {"buses": {
            role: measured_bus(api, output / f"projection-{role}", count, control)
            for role, count in bank["producer_bus_positions"].items()}}
        scales, basis, distance, joined = scales_for(g, state, label, windows, output, control)
        positions.update(wall_distance=distance["positions"], endpoint_scale=joined["positions"])
        reports.update(wall_distance=distance, endpoint_scale=joined)
        reports["geometry_banks"] = scale.publish_banks(output, "geometry", scales, basis)
        started = perf_counter()
        ports = api.PORTS | {"camera_base_side", "camera_equal", "camera_on_byte"}
        clip_prefix = output / "core"
        with (patch.object(api, "PORTS", ports), api.bus(g.pc_model, g.circuit, output / "dispatch") as engine,
              dispatch.stock_clips(api, g.models, g.clip, clip_prefix, scales=scales) as (sink, clip)):
            result = bsp.replay_case(g.admit, g.frontend, g.angles, g.domain, g.root, g.code, g.points, g.options,
                                     engine, state, controls, sink=sink, windows=windows)
        scene, fragments = result[1], result[3]
        require(clip.pop("columns") == scene.clip_columns, "Fresh clip publication differs from its ordered columns")
        require(engine.positions == sum(result[4].values()), "BSP bus charge differs from its action ledger")
        positions.update(bsp_dispatch=engine.positions, clip=clip["positions"])
        reports["dispatch_and_clip"] = {
            "seconds": perf_counter() - started,
            "dispatch": measured_bus(api, output / "dispatch", engine.positions, control),
            "clip": clip | measured_bus(api, clip_prefix, clip["positions"], control),
        }
    endpoint_tape = {key: scales[key] for key in sink.scale_bank}
    ticker = output / "ticker"
    endpoint_path, endpoint_pin = walls.typed_bank(output, "scale-bank", "<HBI",
        ((*key, word) for key, word in sorted(endpoint_tape.items())), camera)
    basis_path, _ = walls.typed_bank(output, "wall-basis", "<Hii",
        ((seg, *words) for seg, words in sorted(basis.items())), camera)
    core = {"profile": "baseline", "suppressed": False, "frame": state["frame"], "camera": camera,
            "ticker_prefix": str(ticker), "model_endpoint_scale_and_step": True, "scale_bank_sha256": endpoint_pin,
            "clip_cache_sha256": clip["snapshot_sha256"], "tiles": sink.tiles, "tile_count": len(sink.tiles),
            "fragments": fragments, "model_fragments": fragments, "range_count": len(fragments),
            "leaf_events": sink.leaves,
            "screen_state": {"top_clip": scene.top_clip, "bottom_clip": scene.bottom_clip, "solid": scene.solid}}
    publish(clip_prefix.with_suffix(".verified.json"), core)
    return scene, core, clip_prefix, ticker, endpoint_path, basis_path, scales, basis, sink.wire["tile_width"]


def wall_draws(producer, scene, core, ticker, endpoint, basis, output, positions, reports):
    wall = producer.worker.wall
    models, seeds = producer.wall
    started = perf_counter()
    camera = core["camera"]
    inlet = output / "wall-inputs"

    def bound_scene(profile, prefix, **_):
        require(profile == producer.worker.CASE and Path(prefix) == ticker, "Wall worker rebound a stale ticker")
        return scene, camera

    with producer.worker.bind_scene(bound_scene):
        wall.prepare_live(producer.worker.CASE, output / "core", inlet, None, basis, endpoint)
    bound = wall.preflight_wall_inputs(inlet, models)
    execute = wall.execute_waves
    meters = {}

    def demand(model, circuit, wire, bank, entries, prefix, wave_size, *, limit):
        role_started = perf_counter()
        pages = None
        if model == models.emitter:
            pages = walls.requested_pages(wall, wire, entries)
            # The stage's position count is checked again against its physical bus below.
            width = wall.P.WIDTH * 4
            bank = b"".join(seeds[page * width:(page + 1) * width] for page in pages)
        packet = execute(model, circuit, wire, bank, entries, prefix, wave_size, limit=limit)
        meters[prefix.name] = {"seconds": perf_counter() - role_started, "positions": packet[2]["positions"]}
        if pages is not None:
            meters[prefix.name]["reciprocal_page_ids"] = pages
        return packet

    # The dynamic reciprocal page selection is charged from actual terminal requests.
    # Use the physical texture terminal to derive the emitter inputs before planning its seeds.
    target = output / "wall"
    target.mkdir()
    with (producer.geometry.api.range_run.hardware_lock(),
          patch.object(wall.texture, "decode_terminal", producer.wide.decode_texture)):
        packets, raw, texture = demand(models.texture, models.texture_circuit, models.texture_wire,
            bound.texture_seeds, bound.entries, target / "texture", 32, limit=models.texture_wire["position_cap"])
        save_exact(target / "texture.final.bin", raw)
        columns = wall.compact_clip(packets, bound.tiles)
        _, entries = wall.wall_batches(models.emitter_circuit, columns)
        packets, raw, emitter = demand(models.emitter, models.emitter_circuit, models.emitter_wire,
            b"", entries, target / "wall", 32, limit=38)
        save_exact(target / "wall.final.bin", raw)
    candidate = walls.descriptors(scene, wall.decode_walls(packets, len(columns)))
    for role, stem, record in (("wall_texture", "texture", texture), ("wall_emitter", "wall", emitter)):
        positions[role] = record["positions"]
        reports[role] = (meters[stem] | {"seeds": record["seeds"], "snapshot_sha256": record["snapshot_sha256"]}
                         | measured_bus(producer.geometry.api, target / stem, record["positions"], producer.control))
    reports["walls_seconds"] = perf_counter() - started
    publish(target / "draws.json", candidate)
    return candidate


def plane_draws(producer, state, label, core, prefix, output, positions, reports):
    delivery = producer.delivery
    angles = delivery.p.opaque.Angles(delivery.p.SOURCE, Counter())
    scene = planes.scene_for(delivery, state, angles)
    scene.extralight = state["player"]["extralight"]
    fragments = list(delivery.j.fragments(core, prefix.with_suffix(".clips.bin"), production=True))
    prepared = producer.planes[label]
    target = output / "planes"
    target.mkdir()
    started = perf_counter()
    with (planes.ray_domain(delivery, producer.tiles[label], FRAME, layers.RAY_GAP_MAX),
          delivery.stock_api().range_run.hardware_lock()):
        draws, captures, _, _, records = layers.plane_stages(
            delivery, prepared.serial, prepared.combined, scene, core, fragments, prepared.models, target)
    for name, capture in captures.items():
        positions[f"plane_{name}"] = capture.positions
        reports[f"plane_{name}"] = capture.archive(target / name)
    charges = {"directory": captures["directory"].positions, "sweep": captures["sweep"].positions,
               "ray-writer": captures["rays"].positions + captures["writer"].positions}
    reports["plane_buses"] = {name: measured_bus(producer.geometry.api, target / name, count, producer.control)
                             for name, count in charges.items()}
    for name, record in records.items():
        publish(target / name, record)
    reports["planes_seconds"] = perf_counter() - started
    publish(target / "draws.json", draws)
    return draws


def world_draws(producer, state, scene, core, scales, basis, lanes, output, positions, reports):
    import world_ingress

    started = perf_counter()
    source = bind_inputs(scene, state, (scales, basis), core["fragments"], core["leaf_events"], core["tiles"], lanes)
    source |= {"camera": core["camera"], "profile": "baseline", "player_actor": state["player"]["id"],
               "animations": state["tail"]["animations"], "camera_cache": {"poststate_sha256": reports["poststate_sha256"]}}
    target = output / "world"
    target.mkdir()
    prepared = producer.world_workers.get(output)
    if prepared is None:
        prepared = prepare_world(producer.world_worker, producer.legacy, output)
    geometry_input, order_world, geometry_output = prepared
    with (patch.object(world_ingress, "prepare", return_value=source),
          patch.object(world_ingress.stock_dispatch, "source", return_value=(scene, source["camera_cache"]))):
        inputs = geometry_input(0, 0)
    witnessed = read(target / "world-input.json")
    projected = producer.actor_worker.run(witnessed, producer.actor_assets, producer.actor_models, target / "actor")
    publish(target / "sprites.json", {"sprites": projected["sprites"]})
    for role, record in projected["physical"].items():
        positions[f"actor_{role}"] = record["positions"]
    actor_buses = {}
    for group, names in producer.actor_worker.GROUPS.items():
        charge = sum(projected["physical"][name]["positions"] for name in names if name in projected["physical"])
        if charge:
            actor_buses[group] = measured_bus(producer.geometry.api, target / "actor" / group, charge, producer.control)
    order = order_world(sum(inputs.values()), 0)
    with world.retain_translucency(state):
        posts = geometry_output(sum(inputs.values()) + sum(order.values()), 0)
    positions.update(inputs | order | posts)
    world_buses = {"silhouette": inputs["silhouette"], "masked": inputs["masked_columns"],
                   "order": order["world_order"], "linked-post": sum(posts.values())}
    reports.update(actors=projected["physical"], actor_buses=actor_buses, world_seconds=perf_counter() - started,
                   world_buses={name: measured_bus(producer.geometry.api, target / name, charge, producer.control)
                                for name, charge in world_buses.items()})
    return read(target / "world-draws.json")


def screen_draws(producer, state, widget, output, positions, reports):
    import stock_screen

    started = perf_counter()
    widget_path, state_path = output / "hud.widget.json", output / "screen.poststate.json"
    publish(widget_path, widget)
    publish(state_path, state)
    prepared = replace(producer.screen, widget_path=widget_path, widget=widget,
                       widget_sha256=digest(widget_path.read_bytes()))
    prefix = output / "screen-layer"
    weapon = partial(stock_screen.s.weapon.draw, extra_light=state["player"]["extralight"])
    with patch.object(stock_screen.s.weapon, "draw", weapon):
        report, draws, _, _, _ = stock_screen.publish(prepared, state_path, prefix, 0)
    positions["screen_layers"] = report["stock_positions"]
    reports["screen_layers"] = report | {"seconds": perf_counter() - started,
        "bus_sha256": verify_bus(producer.geometry.api, prefix, positions["screen_layers"], producer.control)}
    return draws[3] + draws[0] + draws[2]


def draw_layers(producer, state, widget, label, output, geometry, positions, reports):
    scene, core, prefix, ticker, endpoint, basis_path, scales, basis, lanes = geometry

    def world_lane():
        walls = wall_draws(producer, scene, core, ticker, endpoint, basis_path, output, positions, reports)
        worlds = world_draws(producer, state, scene, core, scales, basis, lanes, output, positions, reports)
        return walls, worlds

    def screen_lane(counts, results):
        flats = plane_draws(producer, state, label, core, prefix, output, counts, results)
        screen = screen_draws(producer, state, widget, output, counts, results)
        return flats, screen

    started = perf_counter()
    if producer.parallel_layers:
        api = producer.geometry.api
        require(producer.delivery.stock_api() is api, "Parallel render layers bind different stock APIs")
        screen_positions, screen_reports = {}, {}
        # One outer machine lease covers both serial lanes. The physical
        # renderer calls inside each lane may open at most one context at once.
        with (api.range_run.hardware_lock(),
              patch.object(api.range_run, "hardware_lock", nullcontext),
              patch.object(producer.worker.wall, "hardware_lock", nullcontext),
              ThreadPoolExecutor(max_workers=1) as pool):
            pending = pool.submit(screen_lane, screen_positions, screen_reports)
            walls, worlds = world_lane()
            flats, screen = pending.result()
        positions.update(screen_positions)
        reports.update(screen_reports)
    else:
        walls = wall_draws(producer, scene, core, ticker, endpoint, basis_path, output, positions, reports)
        flats = plane_draws(producer, state, label, core, prefix, output, positions, reports)
        worlds = world_draws(producer, state, scene, core, scales, basis, lanes, output, positions, reports)
        screen = screen_draws(producer, state, widget, output, positions, reports)
    reports["layer_seconds"] = perf_counter() - started
    return walls + flats, worlds + screen


def generate(producer, post, label, output):
    """Consume only a caller's emitted ticker poststate and return fresh descriptor streams."""
    require(label in LABELS and post["frame"] == post["epoch"] == FRAME, "Wrong live render branch or tic")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    state, widget = bind_state(post, read(render.WIDGET))
    widget["ready_ammo"] = {"shells": post["player"]["shells"], "readyweapon": post["player"]["readyweapon"],
                           "visible": False}
    pin = digest(encode(post))
    positions, reports = {}, {"poststate_sha256": pin}
    if producer.physical:
        require(producer.control is not None, "Arm the independent stock control before releasing the renderer")
        reports["stock_control_sha256"] = producer.control_sha256
        reports["stock_control_prepare_seconds"] = producer.control_seconds
        reports["wad_program_sha256"] = producer.geometry.graph.program_pin
        publish(output / "ticker.poststate.json", post)
        with activate(producer):
            fields = draw_geometry(producer, state, label, output, positions, reports)
            opaque, overlays = draw_layers(producer, state, widget, label, output, fields, positions, reports)
    else:
        result = render.source_draws(producer.draw, state, widget)
        opaque = [row for row in result.runs if row["path"] not in producer.draw.adapter.PHASES]
        overlays = [row for row in result.runs if row["path"] in producer.draw.adapter.PHASES]
        require(result.runs == opaque + overlays, "The CPU reference crossed its opaque and overlay boundary")
    descriptors = [canonical_draw(row) | ({"translucent": True} if row.get("translucent") else {})
                   for row in opaque + overlays]
    publish(output / "draws.json", descriptors)
    reports.update(frame=FRAME, runtime_revision=stock_launcher.REVISION, hardware_producers=producer.physical,
                   deferred_renderer_language_handoffs=producer.physical and producer.defer_language,
                   renderer_layer_lanes=2 if producer.physical and producer.parallel_layers else 1,
                   positions=positions, charged_positions=sum(positions.values()),
                   descriptor_counts=dict(Counter(row["path"] for row in descriptors)),
                   draws_sha256=digest((output / "draws.json").read_bytes()),
                   prepare_seconds=producer.prepare_seconds, seconds=perf_counter() - started)
    publish(output / "live-draw.json", reports)
    return opaque, overlays, positions, reports


def compare_native(native, descriptors):
    """Compare the emitted order and destination-dependent blend flags to the native trace."""
    frames, pin = native_window(native, FRAME)
    rows = frames[FRAME]
    expected = list(native_draws(rows))
    native_blend = {int(row[1]) for row in rows if row[0] == "RF_W" and int(row[5]) >= 0}
    actual_blend = {i for i, row in enumerate(descriptors, 1) if row.get("translucent")}
    require(native_blend == actual_blend and len(expected) == len(descriptors),
            "Draw count or ordered translucency markers differ from the native trace")
    incomplete = []
    for number, (got, want) in enumerate(zip(descriptors, expected, strict=True), 1):
        got = canonical_draw(got)
        if number in native_blend and "asset_kind" not in want:
            incomplete.append(number)
            got = {key: got[key] for key in want}
            # The transparent source sampler uses flag 1, then applies the
            # destination-dependent blend signalled by the native flag 2.
            require(got["flags"] == 1 and want["flags"] == 2, f"Invalid alpha mode for draw {number}")
            got["flags"] = 2
        else:
            want = canonical_draw(want)
        require(got == want, f"Draw {number} differs from the native trace")
    return {"trace_sha256": pin, "descriptors": len(descriptors),
            "native_exact_descriptors": len(descriptors) - len(incomplete),
            "native_shape_only_draw_ids": incomplete, "translucent_draws": len(actual_blend)}


def compare_cpu_sampler(study, native, post, opaque, overlays, output):
    """Evaluate the new ingress on the CPU stock layout and compare all stores."""
    from runtime.combat_publish_stock import compare_native as compare_frame
    from stock_draw.qualify import sample

    draw = render.load_draw(study)
    adapter = draw.adapter
    sampler = import_module("qualify_overlay_lazy")
    catalog, atlas = adapter.bind_ingress()
    output.mkdir()
    report = sample(adapter, sampler, draw, catalog, atlas, opaque, overlays, post, output)
    stores = (output / "full.stores.bin").read_bytes()
    indexed = (output / "full.indexed").read_bytes()
    translucent = {i for i, row in enumerate(opaque + overlays, 1) if row.get("translucent")}
    if translucent:
        indexed, stores, _ = render.blend_stores(adapter.STORE, stores, translucent, render.tranmap(catalog))
    return report | compare_frame(native, FRAME, indexed, stores, adapter.STORE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "archive", "resources", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--ticker", type=Path)
    parser.add_argument("--native", type=Path)
    parser.add_argument("--label", choices=LABELS, action="append")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--models", type=Path)
    parser.add_argument("--defer-language", action="store_true")
    parser.add_argument("--parallel-layers", action="store_true")
    parser.add_argument("--two-load-projection", action="store_true")
    args = parser.parse_args()
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    if not args.prepare_only:
        if args.ticker is None:
            parser.error("Rendering requires --ticker")
        ticker = read(args.ticker / "ticker.verified.json")
        require(ticker["frame"] == FRAME and ticker["stock_execution_verified"]
                and ticker["runtime_revision"] == stock_launcher.REVISION
                and ticker["base_checkpoint_sha256"] == stock_launcher.BASE_CHECKPOINT_SHA256,
                "Draw producer needs a sealed physical ticker publication")
    args.output.mkdir(parents=True, exist_ok=False)
    draw_outputs = [args.output / label for label in args.label or LABELS]
    with prepare(args.study, args.archive, args.resources, args.models or args.output / "models",
                 physical=not args.cpu, defer_language=args.defer_language, parallel_layers=args.parallel_layers,
                 draw_outputs=draw_outputs, two_load_projection=args.two_load_projection) as producer:
        if args.prepare_only:
            print(json.dumps({"prepare_seconds": producer.prepare_seconds}), flush=True)
            return
        arm(producer)
        for label in args.label or LABELS:
            path = args.ticker / label / "post-ticker.stock.json"
            require(digest(path.read_bytes()) == ticker["cases"][label]["poststate_sha256"],
                    f"Ticker publication changed for {label}")
            target = args.output / label
            post = read(path)
            opaque, overlays, positions, report = generate(producer, post, label, target)
            if args.native:
                parity = compare_native(args.native / label, opaque + overlays)
                if args.cpu:
                    parity["cpu_sampler"] = compare_cpu_sampler(args.study, args.native / label, post, opaque, overlays,
                                                                 target / "cpu-sampler")
                publish(target / "native.json", parity)
                report["native"] = parity
            print(json.dumps({"label": label, "positions": positions, "seconds": report["seconds"],
                              "prepare_seconds": report["prepare_seconds"], "native": report.get("native")}), flush=True)


if __name__ == "__main__":
    main()
