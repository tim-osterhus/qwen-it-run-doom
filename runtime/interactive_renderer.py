"""Export and hold the physical b12128 renderer for the forward and turn."""

import argparse
from concurrent.futures import wait
from contextlib import ExitStack, contextmanager
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import platform
from shutil import disk_usage
import struct
import subprocess
import sys
from threading import Lock
from time import perf_counter, perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

from runtime.build_forward_turn import ROOT, camera_domain, require, save_json


FRAMES = (1021, 1022)
LEAN_READY = ("projection", "scale", "clip")
LEAN_MAX_HOLDERS = 4
REFERENCE_TILE = "tile-1020-odysseus-qualified-reciprocal101887"
REFERENCE_TILE_SHA256 = "ec5b84bd23c58cd4e1919d3fdf808e8fe9486f0de759e8b6013c8f01e5171a30"
STORAGE = Path.home() / ".codex/qwenpu-step4b-evidence/model-storage"
ARCHIVE_INPUTS = {
    "history_extension1017.py": "e1d4015ad61756aa9d9c39c65fd24d3307cc8f399989cadb9b238b716b98d6ea",
    "long-history-probe/probe.exe": "2abd6ae1c711014790fa32fa60111d96883c2610a6f3e4aaee0c3cf27dfd15d8",
    "texture_inactive1019.py": "4e4a4437f953288730b448c2ffd01ace6e42cda6eda4cbb4e01666830f8e1bac",
    "wall_reciprocal1020.py": "9843f95136c9a2efef02d712d57e4da27d05742f1486a229f9d7b9745053a267",
}


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def check_archive(archive):
    for name, expected in ARCHIVE_INPUTS.items():
        require(digest(archive / name) == expected, f"Archived renderer input changed: {name}")
    return reference_tile()


def reference_tile():
    tile = STORAGE / REFERENCE_TILE
    require(digest(tile / "stock-tile.json") == REFERENCE_TILE_SHA256,
            "Archived 1020 material and model binding changed")
    return tile


def bind_sources(study, archive):
    sys.path[:0] = [str(path) for path in (study / "renderer", study / "freeplay-cpu/renderer", archive)]
    import branch_admission

    require(Path(branch_admission.__file__).resolve().parent == study / "freeplay-cpu/renderer",
            "Wrong stock renderer admission source")
    return branch_admission


@contextmanager
def admission_patches(probe):
    with (patch.object(probe.fixed, "mounted_atlas", probe.with_brown144),
          patch.object(probe.cert, "certificate_report", probe.certificate),
          patch.object(probe.admit, "scale_worklist", probe.route_uncertified_cells)):
        yield


@contextmanager
def model_storage(extension, staging, binding):
    original, shared = (Path(binding[key]).resolve(strict=True) for key in ("original", "language"))
    scale = extension.scale
    require(original.name == scale.ORIGINAL and binding["original_sha256"] == scale.probe.stock.ORIGINAL_SHA
            and shared.parent == STORAGE and binding["language_sha256"] == extension.LANGUAGE_SHA256
            and staging.is_relative_to(shared.parent), "Wrong renderer split checkpoint storage")
    pinned = scale.pinned_original

    def pinned_external(path):
        return pinned(original.parent if path == staging else path)

    with (patch.object(scale, "SHARDS", shared.parent), patch.object(scale, "pinned_original", pinned_external),
          patch.object(extension.wall.stock_models, "SHARED", shared)):
        yield


def frame_row(path, frame):
    row, = (row for row in read(path)["frames"] if row["frame"] == frame)
    return row


def geometry_plan(study, archive, cpu, frame, evidence=ROOT / "evidence"):
    probe = bind_sources(study, archive)
    inputs = {
        "geometry": frame_row(cpu / "geometry/build.json", frame),
        "projection": frame_row(cpu / "projection/build.json", frame),
        "planes": frame_row(cpu / "planes/build.json", frame),
        "topology": frame_row(cpu / "topology/build.json", frame),
        "draws": frame_row(cpu / "draws/report.json", frame),
    }
    route = frame_row(evidence / "two-command.json", frame)
    for name, row in inputs.items():
        key = "poststate_sha256" if name == "draws" else "cpu_poststate_sha256"
        require(row[key] == route["poststate_sha256"] and row.get("command_hex", route["command_hex"]) == route["command_hex"],
                f"Wrong {name} qualification for tic {frame}")
    domain = inputs["projection"]["domain"]
    require(domain == camera_domain(probe, inputs["geometry"]["camera"], route),
            "CPU tile does not bind its geometry camera")
    actor = inputs["draws"]["stages"]["world"]["actor_projection"]
    return probe, inputs, domain, actor


def prepare_geometry(probe, tile, inputs, domain):
    extension = probe.stock
    admission = tile / "admission.json"
    with admission_patches(probe):
        summary, *_ = probe.admit.prepare(domain)
        save_json(admission, summary)
        summary, _, angles, distance, joined, _, image = extension.geometry(admission)
    geometry, topology, projection = (inputs[name] for name in ("geometry", "topology", "projection"))
    require(digest(admission) == geometry["files_sha256"]["admission.json"], "Admission differs from CPU proof")
    require(summary["program"]["sha256"] == topology["wad_program_sha256"]
            == projection["files_sha256"]["wad-program.bin"] == geometry["files_sha256"]["wad-program.bin"],
            "Stock dispatcher changed its WAD program")
    require(not summary["program"]["dynamic_sides"] and not summary["projection"]["dynamic_station_pcs"],
            "Tile requires a dynamic BSP side or box station")
    wire = probe.admit.distance.abi(distance, True, True, True)
    for name, actual in (("distance", wire), ("scale", extension.abi(joined))):
        require(actual["row_sha256"] == geometry["stages"][name]["row_sha256"],
                f"Stock {name} circuit differs from its CPU proof")
    return admission, summary, angles, distance, joined, tuple(struct.iter_unpack("<BBHHH", image))


def actor_domain(domain, actor, fine):
    return domain | {"angle": [word * fine for word in actor["yaw_band_fine"]]}


def export_geometry(extension, tile, reference, binding, prepared, domain, actor):
    from actor_variant import GROUPS, Linked
    import actor_variant
    from yaw_variants import yaw_band

    admission, summary, angles, distance, joined, code = prepared
    original, shared = (Path(binding[key]) for key in ("original", "language"))
    models, actors = tile / ".models", tile / ".actor-models"
    with model_storage(extension, models, binding):
        extension.export_geometry(admission, models, original.parent, summary, distance, code)
        scale = extension.scale
        joined_layout = reference / ".models" / f"{extension.WIDE_STAGE}.layout.json"
        saved = extension.pinned_reuse(reference, "joined_scale", joined_layout)
        previous, current = json.loads(saved), extension.abi(joined)
        if all(previous[key] == current[key] for key in ("row_sha256", "draft_count")):
            _, source = scale.model_paths(joined_layout.parent, extension.WIDE_STAGE)
            prefix, target = scale.model_paths(models, extension.WIDE_STAGE)
            extension.borrow_shards(source, target, prefix)
            (models / joined_layout.name).write_bytes(saved)
        else:
            with patch.object(scale.fused, "abi", extension.abi):
                scale.export(models, {extension.WIDE_STAGE: (joined, extension.weights)})
        reciprocal = reference / ".models/wall-reciprocal.temporary"
        local = models / reciprocal.name
        layout = reciprocal.with_suffix(".temporary.layout.json")
        local.with_suffix(".temporary.layout.json").write_bytes(extension.pinned_reuse(reference, "reciprocal", layout))
        extension.borrow_shards(reciprocal.with_suffix(".temporary.shards.json"),
                                local.with_suffix(".temporary.shards.json"), local)
        with yaw_band(actor_domain(domain, actor, extension.admit.FINE)):
            pairs = {key: Linked(angles, key) for key in GROUPS}
        require({key: pair.fingerprint for key, pair in pairs.items()} == actor["row_sha256"],
                "Linked actor models differ from their CPU proof")
        with patch.object(actor_variant, "SHARDS", shared.parent):
            actor_variant.export(pairs, actors, original)
    return models, actors


def stage_geometry(args, inputs, domain, actor, probe, reference, binding):
    start = perf_counter()
    require(args.tile.is_relative_to(STORAGE), f"Stage renderer models under {STORAGE}")
    require(args.tile.parent.is_dir(), "Create the renderer tile parent before exporting")
    require(disk_usage(args.tile.parent).free >= 1024**3, "Renderer split export needs at least 1 GiB of free space")
    args.tile.mkdir()
    prepared = prepare_geometry(probe, args.tile, inputs, domain)
    models, actors = export_geometry(probe.stock, args.tile, reference, binding, prepared, domain, actor)
    files = (prepared[0], models / "variants.json", models / "scale-joined-bounded.layout.json",
             models / "wall-reciprocal.temporary.layout.json", actors / "actor-linked.json")
    staged = {"frame": args.frame, "files_sha256": {str(path.relative_to(args.tile)): digest(path) for path in files},
              "seconds": perf_counter() - start}
    save_json(args.tile / "renderer-geometry-export.json", staged)
    print(json.dumps(staged), flush=True)


def export_tile(args):
    start = perf_counter()
    probe, inputs, domain, actor = geometry_plan(args.study, args.archive, args.cpu, args.frame, args.evidence)
    import stock_tile

    reference = check_archive(args.archive)
    binding = read(reference / "stock-tile.json")["model_storage"]
    if not args.tile.exists():
        stage_geometry(args, inputs, domain, actor, probe, reference, binding)
    staged = read(args.tile / "renderer-geometry-export.json")
    require(staged["frame"] == args.frame and all(digest(args.tile / path) == sha
            for path, sha in staged["files_sha256"].items()), "Staged physical geometry binding changed")
    if args.geometry_only:
        return

    from runtime import interactive_planes

    require(args.projection is not None, "The tile export requires a shared projection manifest")
    projection = args.projection.resolve(strict=True)
    planes = interactive_planes.export(args.tile, args.study, domain, args.frame, binding,
                                       reference_config=reference / "planes-models.json", expected=inputs["planes"])
    models, actors = args.tile / ".models", args.tile / ".actor-models"
    admission = args.tile / "admission.json"
    summary = read(admission)
    require(digest(admission) == inputs["geometry"]["files_sha256"]["admission.json"],
            "Staged physical geometry differs from current admission")
    stock_tile.write_tile(args.tile, admission, summary, models, actors, extended=True, planes=planes, storage=binding)
    manifest = args.tile / "stock-tile.json"
    record = read(manifest)
    if branch := read(args.evidence / "two-command.json").get("branch"):
        record["branch"] = branch
    record["live"] = {"frame": args.frame, "projection": str(projection), "projection_sha256": digest(projection),
                      "actor_domain": actor_domain(domain, actor, probe.admit.FINE),
                      "actor_origin_shift_units": actor["rotation_origin_shift_units"]}
    manifest.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"tile": str(manifest), "tile_sha256": digest(manifest), "seconds": perf_counter() - start}),
          flush=True)


def load_tile(tile):
    manifest = tile / "stock-tile.json"
    data = read(manifest)
    live = data["live"]
    require(live["frame"] in FRAMES and digest(Path(live["projection"])) == live["projection_sha256"],
            "The renderer projection manifest changed")
    return data


def no_processes(event, _):
    if event in {"subprocess.Popen", "os.system", "os.exec", "os.spawn", "os.startfile"}:
        raise RuntimeError("Renderer export and CPU preflight cannot launch a stock runtime process")


@contextmanager
def sampler_patches(study, probe):
    sys.modules.pop("qualify", None)
    sys.path.insert(0, str(study.parent / "step3b/lazy_overlay"))
    import adapter
    import history_extension1017 as history

    base_bind = adapter.bind_ingress

    def bind_live_atlas(*args, **kwargs):
        catalog, old = base_bind(*args, **kwargs)
        _, expanded = probe.with_brown144()
        require(set(expanded.assets) == set(old.assets) | {("T", 15)} and expanded.data.startswith(old.data),
                "The stock atlas changed outside BROWN144")
        return catalog, expanded

    with (patch.object(adapter, "bind_ingress", bind_live_atlas),
          patch.multiple(history.overlay, PROBE=history.probe, bind_history=history.bind_history,
                         bind_launch=history.bind_launch)):
        yield


def prepare_actor(args, live):
    from actor_variant import PROJECTION
    import actor_rotation as rotation
    from yaw_variants import yaw_band

    path = PROJECTION / "stock_projection.py"
    spec = importlib.util.spec_from_file_location("interactive_actor_stock_projection", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    domain = live["actor_domain"]
    unshifted = rotation.inputs

    def rotation_inputs(camera, actors, assets):
        data = unshifted(camera, actors, assets)
        for axis, shift in live["actor_origin_shift_units"].items():
            data[f"c{axis}h"] += shift
            for lane in range(rotation.LANES):
                data[rotation.name(lane, f"{axis}h")] += shift
        return data

    with yaw_band(domain):
        publish = module.prepare_stage(args.output, args.actor_models, "baseline")

    def run(opening, start, inputs, _task):
        require(domain["angle"][0] <= inputs.camera["angle"] <= domain["angle"][1],
                "Live camera escaped the admitted actor yaw band")
        with patch.object(rotation, "inputs", rotation_inputs):
            return publish(opening, start)
    return run


def prepare_warm_screen(base_prepare, legacy, args, stack):
    sys.path.insert(0, str(legacy / "screen_layers"))
    import stock_screen

    prepare = stock_screen.prepare_production
    prepared = None

    def capture(*args, **kwargs):
        nonlocal prepared
        prepared = prepare(*args, **kwargs)
        return prepared

    with patch.object(stock_screen, "prepare_production", capture):
        run = base_prepare("screen", args)
    require(prepared is not None, "The stock screen did not prepare its immutable model")
    dispatch = stock_screen.dispatch
    warm = args.output / "screen-warm"
    scope = stack.enter_context(ExitStack())
    with dispatch.range_run.hardware_lock():
        engine = scope.enter_context(dispatch.bus(prepared.primary, prepared.circuit, warm))
    require(engine.positions == 0, "The screen prewarm charged positions before live ingress")

    @contextmanager
    def handoff(model, circuit, prefix, *, wave_size=1):
        require(model == prepared.primary and circuit is prepared.circuit and prefix.name == "screen-layer"
                and wave_size == 1 and engine.positions == 0, "Warmed screen bus differs from the live model")
        engine.prefix = prefix
        yield engine
        scope.close()
        for extension in (".bus.json", ".stderr.log"):
            warm.with_suffix(extension).rename(prefix.with_suffix(extension))

    def publish(*release_args):
        with patch.object(dispatch, "bus", handoff):
            return run(*release_args)

    return publish


def prepare_early_projection(worker_args, consume, two_load_sha):
    admission = read(worker_args.admission)
    domain = admission["domain"]
    program = admission["program"]["sha256"]
    positions = admission["static_position_ledger"]["projection"]
    prefix = worker_args.output / "opaque-stage/angles"

    def publish(_opening, _start, inputs, task):
        early = task["early_projection"]
        source = Path(early["path"])
        require(digest(source) == early["sha256"], "Early physical projection manifest changed")
        report = consume(source, prefix, inputs.camera, domain, inputs.frame, inputs.camera_source,
                         inputs.charged_positions, program, expected_positions=positions,
                         player_receipt_sha256=early["player_receipt_sha256"],
                         artifact_sha256=early["artifact_sha256"], ticket_sha256=early["ticket_sha256"],
                         frame_start_ns=task["frame_start_ns"], two_load_sha256=two_load_sha)
        return {"projection": report["charged_positions"]}

    return publish


@contextmanager
def compact_feedback(dispatch, executable, capacity):
    base_bus = dispatch.bus

    @contextmanager
    def open_bus(model, circuit, prefix, *, wave_size=1):
        # The compact launcher requires at least two output slots. A recurrent
        # caller still sends its original one-position feedback commands.
        with base_bus(model, circuit, prefix, wave_size=max(2, wave_size)) as engine:
            engine.wave_size = wave_size
            yield engine
        events = dispatch.receipt(prefix.with_suffix(".bus.json"))
        done = events["complete"]
        require(events["context"]["n_ctx"] == capacity
                and done["charged_positions"] == engine.positions <= capacity
                and done["parked_text_unchanged"], f"Invalid compact stock feedback receipt at {prefix.name}")

    with patch.multiple(dispatch, BUS=executable, CAP=capacity, bus=open_bus):
        yield


def lean_prefetch(role, parallel, serial, *, fused_clip=False):
    # A fused clip owns one guest context. Only the CPU wall preparation can overlap it.
    if role == "clip":
        return ("wall",) if fused_clip else ()
    if serial:
        return {
            "wall": ("planes", "screen"),
            "planes": ("actor",),
            "world": ("order",),
            "actor": ("posts",),
            "order": ("sampler",),
        }.get(role, ())
    return {
        "wall": ("world", "screen") if parallel else ("world", "actor"),
        "world": ("actor", "order"),
        "actor": ("order", "posts"),
        "order": ("sampler",),
    }.get(role, ())


def run_late_worker(worker, args, prepare):
    raw = args.spec.read_bytes()
    require(sha256(raw).hexdigest() == args.late_spec_sha256, "Late worker's immutable spec changed")
    tile_sha = digest(args.tile / "stock-tile.json")
    require(tile_sha == args.late_tile_sha256, "Late worker's immutable tile changed")
    config = SimpleNamespace(**{key: Path(value).resolve() for key, value in json.loads(raw).items()})
    receipt = config.output / f"{args.role}.late-preflight.json"
    before_release = True

    def guard(event, detail):
        if not before_release:
            return
        no_processes(event, detail)
        if event in ("open", "os.listdir", "os.scandir") and isinstance(detail[0], (str, bytes)):
            path = Path(os.fsdecode(detail[0])).resolve()
            if path.is_relative_to(config.output.parent) and path != receipt:
                raise ValueError(f"Late {args.role} preparation attempted to open live input: {path}")

    sys.addaudithook(guard)
    started = perf_counter_ns()
    try:
        bound = prepare(args.role, config)
        ready = perf_counter_ns()
        save_json(receipt, {"role": args.role, "pid": os.getpid(), "prepare_start_ns": started, "ready_ns": ready,
                            "spec_sha256": args.late_spec_sha256, "tile_sha256": tile_sha,
                            "live_input_reads_blocked_until_release": True})
        print(json.dumps({"ready": args.role}), flush=True)
        if not (line := sys.stdin.readline()):
            return
        opening, start, owner, binding = json.loads(line)
        require(binding["frame_start_ns"] <= started <= ready <= perf_counter_ns(),
                "Late worker preparation falls outside the live frame")
    finally:
        before_release = False
    if owner is not None:
        os.environ["QWENPU_RENDER_LOCK_OWNER"] = str(owner)
    inputs = worker.load_live(config, binding)
    ledger = bound(opening, start, inputs, binding)
    save_json(config.output / f"{args.role}.positions.json", ledger)


def run_worker(args):
    probe = bind_sources(args.study, args.archive)
    import continuation_worker
    import extended_worker

    tile = load_tile(args.tile)
    live = tile["live"]

    def prepare(role, worker_args):
        if role == "projection" and args.early_projection:
            two_load_sha = digest(args.projection_two_load) if args.projection_two_load is not None else None
            return prepare_early_projection(worker_args, interactive_projection.consume_early, two_load_sha)
        if role == "actor":
            return prepare_actor(worker_args, live)
        if role == "planes":
            from runtime import interactive_planes
            return interactive_planes.prepare(worker_args)
        if role == "screen" and args.prewarm_screen:
            return prepare_warm_screen(extended_worker.BASE_PREPARE, continuation_worker.LEGACY, worker_args, stack)
        return extended_worker.prepare(role, worker_args)

    with ExitStack() as stack:
        stack.enter_context(admission_patches(probe))
        stack.enter_context(model_storage(probe.stock, args.tile / ".models", tile["model_storage"]))
        if args.fused_clip is not None:
            from runtime import interactive_clip

            require(args.role == "clip", "Fused stock feedback belongs to the clip worker")
            stack.enter_context(interactive_clip.mount(probe.stock.wall, args.fused_clip, args.clip_feedback_transport,
                                                       args.study))
        if args.compact_producers:
            from projection_transport import CAP, checked_bus

            require(args.role == "clip", "Compact stock feedback is admitted for core and clip")
            bus = checked_bus(args.projection_bus)
            stack.enter_context(compact_feedback(probe.stock.wall.dispatch, bus, CAP))
        if args.role in ("wall", "world"):
            import texture_inactive1019 as texture
            import wall_reciprocal1020 as reciprocal
            stack.enter_context(patch.multiple(texture.wide_wall, SCALE_MAX=reciprocal.maximum,
                                               wide_reciprocal=reciprocal.reciprocal, decode_texture=texture.decode_texture))
        if args.role == "sampler":
            stack.enter_context(sampler_patches(args.study, probe))
        if args.role == "projection":
            from runtime import interactive_projection
            if not args.early_projection:
                stack.enter_context(interactive_projection.bind(args.study, Path(live["projection"]),
                                                                bus=args.projection_bus, two_load=args.projection_two_load))
        stack.enter_context(patch.object(continuation_worker, "prepare", prepare))
        sys.argv = [str(Path(continuation_worker.__file__)), args.role, str(args.spec)]
        if args.late_spec_sha256 is not None:
            run_late_worker(continuation_worker, args, prepare)
        else:
            continuation_worker.main()


def render_parallel(stock, args, workers, pool, immutable, *, serial=False):
    """Overlap independent producers on the archive's two-context lock."""
    inputs, binding, prep = stock.bind(args, immutable)
    print(json.dumps({"preflight": prep}), flush=True)
    start = perf_counter_ns()
    positions, spans = {}, {}

    def charge():
        return inputs.charged_positions + sum(positions.values())

    def account(role, elapsed):
        ledger = read(args.output / f"{role}.positions.json")
        require(not positions.keys() & ledger.keys() and all(value > 0 for value in ledger.values()),
                f"Invalid renderer position ledger for {role}")
        positions.update(ledger)
        spans[role] = elapsed
        require(charge() <= 20_000, "Renderer exceeded the shared frame position ceiling")

    def run(role, shared=False):
        account(role, workers[role].run(charge(), start, binding, shared=shared))

    def pair(first, second, after_first=None):
        with stock.frame_trial.hardware_lock():
            opening = charge()
            left, right = (pool.submit(workers[role].run, opening, start, binding, shared=True)
                           for role in (first, second))
            try:
                account(first, left.result())
                if after_first is not None:
                    run(after_first, shared=True)
                account(second, right.result())
            finally:
                wait((left, right))

    if serial:
        for role in ("projection", "scale", "clip", "wall", "planes", "world", "screen", "actor"):
            run(role)
    else:
        pair("projection", "scale")
        run("clip")
        pair("wall", "planes", after_first="world")
        pair("screen", "actor")
    for role in ("order", "posts", "sampler"):
        run(role)
    stock.publish(args.output, inputs.frame, inputs.charged_positions, start, prep, positions, spans)


def hold(args):
    bind_sources(args.study, args.archive)
    from projection_transport import checked_bus
    import stock_tile as stock

    check_archive(args.archive)
    tile = load_tile(args.tile)
    live = tile["live"]
    defaults = stock.frame_trial.static_arguments(argparse.ArgumentParser()).parse_args([str(args.output)])
    defaults.tile = args.tile
    defaults.models = Path(tile["model_storage"]["original"]).parent
    defaults.preflight_only = False
    defaults.bounded_reciprocal = False
    defaults.serial_projection = True
    defaults.projection_bus = checked_bus(args.study / "renderer/projection-ctx2048/projection_feedback_ctx2048.exe")
    manifest = args.tile / "stock-tile.json"
    manifest_sha = digest(manifest)
    two_load_sha = digest(args.projection_two_load) if args.projection_two_load is not None else None
    fused_clip = None
    if args.fused_clip is not None:
        from runtime.clip_feedback_transport import CAP, checked_bus as checked_clip_bus

        executable = checked_clip_bus(args.clip_feedback_transport, study=args.study)
        fused = read(args.fused_clip)
        require(fused["program_sha256"] == tile["program_sha256"], "Fused clip belongs to a different WAD program")
        fused_clip = {"manifest_sha256": digest(args.fused_clip), "transport_sha256": digest(executable),
                      "model_sha256": fused["sha256"], "context": CAP}
    # Finish the sampler's immutable checkpoint verification before the timed command.
    ready_roles = (*LEAN_READY, "sampler") if fused_clip is not None else LEAN_READY
    holders = {}
    holder_lock = Lock()

    class Worker(stock.frame_trial.Worker):
        def __init__(self, role, spec, output, stack, **_):
            self.role = role
            self.process = None
            self.prepared = False
            self.late = args.lean_workers and role not in ready_roles
            self.error = output / f"{role}.worker.stderr.log"
            self.log = stack.enter_context((output / f"{role}.worker.log").open("x", encoding="utf-8"))
            self.errors = stack.enter_context(self.error.open("xb"))
            command = (sys.executable, "-B", "-m", "runtime.interactive_renderer", "--study", str(args.study),
                       "--archive", str(args.archive), "_worker", role, str(spec), "--tile", str(args.tile),
                       "--projection-bus", str(defaults.projection_bus))
            if args.cpu_preflight:
                command += ("--cpu-preflight",)
            if args.prewarm_screen and role == "screen":
                command += ("--prewarm-screen",)
            if args.early_projection and role == "projection":
                command += ("--early-projection",)
            if args.projection_two_load is not None and role == "projection":
                command += ("--projection-two-load", str(args.projection_two_load))
            if args.compact_producers and role == "clip":
                command += ("--compact-producers",)
            if args.fused_clip is not None and role == "clip":
                command += ("--fused-clip", str(args.fused_clip), "--clip-feedback-transport", str(args.clip_feedback_transport))
            if self.late:
                command += ("--late-spec-sha256", digest(spec), "--late-tile-sha256", manifest_sha)
            self.command = command
            holders[role] = self
            if not self.late:
                self.prime()
            stack.callback(self.close)

        def prime(self, *, optional=False):
            with holder_lock:
                if self.process is not None:
                    return
                active = sum(worker.process is not None and worker.process.poll() is None for worker in holders.values())
                if args.lean_workers and active >= LEAN_MAX_HOLDERS:
                    require(optional, f"Lean renderer reached its {LEAN_MAX_HOLDERS}-holder limit before {self.role}")
                    return
                self.process = subprocess.Popen(self.command, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                                stderr=self.errors, encoding="utf-8", text=True,
                                                creationflags=subprocess.CREATE_NO_WINDOW,
                                                env=os.environ | {"QWENPU_RENDER_DEFER_LANGUAGE": "1",
                                                                  "OPENBLAS_NUM_THREADS": "1"})

        def ready(self):
            if self.process is not None and not self.prepared:
                super().ready()
                self.prepared = True

        def run(self, opening, start, binding, shared=False):
            began = perf_counter()
            self.prime()
            self.ready()
            if args.lean_workers:
                for role in lean_prefetch(self.role, args.parallel_render, args.serial_render,
                                          fused_clip=fused_clip is not None):
                    holders[role].prime(optional=True)
            elapsed = super().run(opening, start, binding, shared=shared)
            return perf_counter() - began if args.lean_workers else elapsed

        def close(self):
            if self.process is not None:
                super().close()

    base_bind = stock.bind

    def bind_live(renderer_args, immutable):
        inputs, binding, prep = base_bind(renderer_args, immutable)
        if args.early_projection:
            binding["early_projection"] = renderer_args.early_projection
        if args.lean_workers:
            prep |= {key: immutable[key] for key in ("ready_workers", "deferred_workers", "lean_worker_limit")}
            (renderer_args.output / "renderer-preflight.json").write_bytes(
                (json.dumps(prep, indent=2) + "\n").encode("utf-8"))
        return inputs, binding, prep

    with (patch.object(stock, "WINDOW", range(1003, 1023)),
          patch.object(stock, "ExtendedWorker", Worker),
          patch.object(stock, "bind", bind_live),
          patch.dict(os.environ, {"QWENPU_SERIAL_SCALE_SCREEN": str(int(not args.overlap_screen_scale))}),
          stock.hold(defaults) as (workers, pool, immutable)):
        require(digest(manifest) == manifest_sha, "Renderer tile changed during preflight")
        if args.projection_two_load is not None:
            require(digest(args.projection_two_load) == two_load_sha, "Projection variant changed during preflight")
        if fused_clip is not None:
            require(digest(args.fused_clip) == fused_clip["manifest_sha256"], "Fused clip manifest changed during preflight")
        immutable |= {"tile_sha256": manifest_sha, "program_sha256": tile["program_sha256"], "frame": live["frame"],
                      "cpu_preflight_only": args.cpu_preflight, "overlap_screen_scale": args.overlap_screen_scale,
                      "prewarmed_screen_bus": args.prewarm_screen, "early_projection": args.early_projection,
                      "parallel_render": args.parallel_render, "serial_render": args.serial_render,
                      "projection_two_load_sha256": two_load_sha,
                      "compact_producers": ["core", "core-clip"] if args.compact_producers else [],
                      "compact_feedback_sha256": digest(defaults.projection_bus) if args.compact_producers else None}
        if fused_clip is not None:
            immutable["fused_clip"] = fused_clip
        if args.lean_workers:
            immutable |= {"ready_workers": ready_roles, "deferred_workers": [role for role in workers if role not in ready_roles],
                          "lean_worker_limit": LEAN_MAX_HOLDERS}
        (defaults.output / "renderer-immutable-preflight.json").write_bytes(
            (json.dumps(immutable, indent=2) + "\n").encode("utf-8"))
        print(json.dumps(immutable), flush=True)
        if args.cpu_preflight or not (raw := sys.stdin.readline()):
            return
        task = json.loads(raw)
        for name in ("pre", "post", "receipt", "hud"):
            setattr(defaults, name, Path(task[name]).resolve(strict=True))
        require(read(defaults.post)["frame"] == live["frame"], "Ticker publication is for another renderer tile")
        defaults.previous_frame = task["previous_frames"]
        defaults.frame_start_ns = task["frame_start_ns"]
        defaults.prior_text_anchor = task.get("prior_text_anchor")
        require(bool(task.get("early_projection")) == args.early_projection,
                "Released projection differs from the renderer's immutable mode")
        if args.early_projection:
            source = Path(task["early_projection"]).resolve(strict=True)
            require(source.name == "early-projection.json" and not source.is_relative_to(defaults.output),
                    "Early projection needs its retained physical manifest outside the render directory")
            ticker = read(defaults.receipt)
            require(ticker["player_receipt_sha256"] == task["player_receipt_sha256"]
                    and ticker["command_override"]["artifact_sha256"] == task["artifact_sha256"],
                    "Early projection release differs from the accepted physical player cut")
            defaults.early_projection = {"path": str(source), "sha256": digest(source),
                                         "player_receipt_sha256": task["player_receipt_sha256"],
                                         "artifact_sha256": task["artifact_sha256"],
                                         "ticket_sha256": task["interactive_ticket_sha256"]}
        if args.parallel_render or args.serial_render:
            render_parallel(stock, defaults, workers, pool, immutable, serial=args.serial_render)
        else:
            stock.render(defaults, workers, pool, immutable)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export")
    export.add_argument("--frame", type=int, choices=FRAMES, required=True)
    export.add_argument("--cpu", type=Path, required=True, help="Pinned CPU qualification directory")
    export.add_argument("--evidence", type=Path, default=ROOT / "evidence")
    export.add_argument("--projection", type=Path, help="Shared physical projection manifest")
    export.add_argument("--geometry-only", action="store_true", help="Stage dispatch, wall scale, and actor models")
    export.add_argument("--tile", type=Path, required=True)
    held = commands.add_parser("hold")
    held.add_argument("output", type=Path)
    held.add_argument("--tile", type=Path, required=True)
    held.add_argument("--cpu-preflight", action="store_true")
    held.add_argument("--overlap-screen-scale", action="store_true", help="Run the independent screen and scale ports together")
    held.add_argument("--prewarm-screen", action="store_true", help="Load the stock screen bus before READY")
    held.add_argument("--early-projection", action="store_true", help="Join independently published physical projection")
    held.add_argument("--parallel-render", action="store_true", help="Pair independent stock renderer producers")
    held.add_argument("--serial-render", action="store_true", help="Run stock producer roles one at a time")
    held.add_argument("--projection-two-load", type=Path)
    held.add_argument("--fused-clip", type=Path)
    held.add_argument("--clip-feedback-transport", type=Path)
    held.add_argument("--compact-producers", action="store_true", help="Use the pinned compact stock dispatch and clip bus")
    held.add_argument("--lean-workers", action="store_true", help="Prepare late producers with a bounded number of holders")
    worker = commands.add_parser("_worker")
    worker.add_argument("role")
    worker.add_argument("spec", type=Path)
    worker.add_argument("--tile", type=Path, required=True)
    worker.add_argument("--projection-bus", type=Path, required=True)
    worker.add_argument("--cpu-preflight", action="store_true")
    worker.add_argument("--prewarm-screen", action="store_true")
    worker.add_argument("--early-projection", action="store_true")
    worker.add_argument("--projection-two-load", type=Path)
    worker.add_argument("--fused-clip", type=Path)
    worker.add_argument("--clip-feedback-transport", type=Path)
    worker.add_argument("--compact-producers", action="store_true")
    worker.add_argument("--late-spec-sha256")
    worker.add_argument("--late-tile-sha256")
    args = parser.parse_args()
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.resolve())
    if args.command in ("hold", "_worker") and args.cpu_preflight and args.prewarm_screen:
        parser.error("Screen bus prewarm requires physical stock runtime access")
    if args.command in ("hold", "_worker"):
        if (args.fused_clip is None) != (args.clip_feedback_transport is None):
            parser.error("Fused clip requires its checkpoint manifest and feedback launcher")
        if args.fused_clip is not None and args.compact_producers:
            parser.error("Use one stock feedback transport for clip")
    if args.command == "hold" and args.prewarm_screen and args.early_projection:
        parser.error("Use one prewarm strategy per renderer")
    if args.command == "hold" and args.prewarm_screen and args.lean_workers:
        parser.error("Screen bus prewarm needs its holder before the lean renderer starts")
    if args.command == "hold" and args.parallel_render and (
        args.serial_render or args.prewarm_screen or args.early_projection or args.overlap_screen_scale
    ):
        parser.error("Parallel rendering has its own two-context schedule")
    if args.command == "hold" and args.serial_render and (args.overlap_screen_scale or args.prewarm_screen):
        parser.error("Serial rendering requires one ready producer at a time")
    if args.command == "export" or (args.command == "_worker" and args.cpu_preflight):
        platform.uname()
        sys.addaudithook(no_processes)
    {"export": export_tile, "hold": hold, "_worker": run_worker}[args.command](args)


if __name__ == "__main__":
    main()
