"""Export and hold the stock ticker for the admitted navigation routes."""

import argparse
from contextlib import ExitStack, contextmanager
from copy import copy, deepcopy
from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter_ns
from unittest.mock import patch

from runtime import stock_launcher as plan
from runtime.stock_session import bind_worker_command, digest, read, require


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "step4b-interactive-ticker-v1"
COMPACT_BUS_SHA256 = "342f696f6edc78da8396e08e82da3b640bcc1d5d36fdf70b7bc3926927ee9af5"


def research(study, baseline):
    study, baseline = (path.resolve(strict=True) for path in (study, baseline))
    sys.path[:0] = [str(study / "thinkers"), str(baseline)]
    source = study / "freeplay-cpu/ticker/closure.py"
    loader = spec_from_file_location("stock_interactive_ticker_closure", source)
    closure = module_from_spec(loader)
    loader.loader.exec_module(closure)
    return closure


@contextmanager
def ticker_scope(closure, frame, cell):
    base = closure.base
    x, y = cell

    def catalogue(anchor, source, lumps, table, receipt):
        return base.frozen.catalogue(anchor, source, lumps, atlas=(x, x, y, y))

    with (patch.object(base, "FRAME", frame),
          patch.multiple(base.clock, ANIM_START=1008, ANIM_END=1024),
          patch.object(base.sector46, "BOUNDS", closure.NORTH_POCKET),
          patch.object(base.frozen, "load_catalogue", catalogue)):
        yield base


def player_cell(state):
    actor = state["thinkers"]["1"]["state"]
    return [actor[axis] >> 16 for axis in "xy"]


def look_witness(pre, cell):
    """Set the static sight certificate's coordinate cell in the carried world."""
    record = pre["thinkers"]["1"]
    target = record["state"] | dict(zip("xy", (word << 16 for word in cell), strict=True))
    return pre | {"thinkers": pre["thinkers"] | {"1": record | {"state": target}}}


def candidate(closure, basis, pre, cell, frame, branch):
    witness = look_witness(pre, cell)
    if (branch, frame) != ("backward", 1022):
        return closure.Candidate(basis, witness, frame)

    sight = closure.sight
    look = sight.look
    geometry = import_module(look.Sight.__module__)
    target_box = look.fixed_bounds((cell[0], cell[0], cell[1], cell[1]))
    compat_sides = look.compat_sides
    divline_side = geometry.divline_side
    plane = tuple(word * closure.UNIT for word in (-1312, 352, -32, 32))
    actor = pre["thinkers"]["36"]["state"]
    require(divline_side(actor["x"], actor["y"], plane) & 1 == 0,
            "The backward Look actor must start on side zero of node 749")

    class Partition(tuple):
        def __getitem__(self, index):
            part = super().__getitem__(index)
            return Partition(part) if index == slice(None, 4) else part

    class BackwardSight(look.Sight):
        def __init__(self, lumps, world):
            world = copy(world)
            world.nodes = list(world.nodes)
            require(world.nodes[749][:4] == plane, "The WAD BSP partition changed at node 749")
            world.nodes[749] = Partition(world.nodes[749])
            super().__init__(lumps, world)

    def side(x, y, node):
        result = divline_side(x, y, node)
        if isinstance(node, Partition) and [x >> 16, y >> 16] == cell and result == 2:
            # PrBoom tests the raw target side 2 against the masked actor side 0.
            # The shared Python walk masks both sides, so use 1 to visit both children.
            return 1
        return result

    def bsp_sides(node, bounds):
        sides = compat_sides(node, bounds)
        if isinstance(node, Partition) and bounds == target_box and sides == {2}:
            return {1}
        return sides

    certify = sight.certify

    def certify_backward(*args):
        with (patch.multiple(look, Sight=BackwardSight, compat_sides=bsp_sides),
              patch.object(geometry, "divline_side", side)):
            return certify(*args)

    with patch.object(sight, "certify", certify_backward):
        return closure.Candidate(basis, witness, frame)


def same_wire(program, binding):
    labels = {"virtual_sha256", "logical_checkpoint"}
    return json.dumps(program.wire, sort_keys=True) == json.dumps(
        {name: value for name, value in binding.items() if name not in labels}, sort_keys=True)


def physical_parent(pre, pre_bytes, previous, closure):
    """Match the graph compilation basis to the accepted physical predecessor."""
    frame = pre["epoch"]
    pins = pre["provenance"]["source_sha256"]
    require({"ticker_publication", "ticker_receipt", "frame_run", "renderer_indexed"} <= pins.keys(),
            "The ticker carry requires a completed physical predecessor")
    post_path = previous / "post-ticker.stock.json"
    receipt_path = previous / "ticker.with-hud.json"
    frame_path = previous / "frame-live.json"
    indexed_path = previous / "render/full.indexed"
    post_bytes, receipt_bytes, frame_bytes = (path.read_bytes() for path in (post_path, receipt_path, frame_path))
    prior, receipt, proof = (json.loads(data) for data in (post_bytes, receipt_bytes, frame_bytes))
    require(pre["provenance"]["prior_epoch"] == prior["epoch"] == receipt["frame"] == proof["frame"] == frame - 1
            and prior["state_version"] == closure.continuation.POST_VERSION
            and proof["within_limits"] is True and pins["ticker_publication"] == digest(post_bytes)
            == receipt["poststate_sha256"] and pins["ticker_receipt"] == digest(receipt_bytes)
            == proof["ticker_receipt_sha256"] and pins["frame_run"] == digest(frame_bytes)
            and pins["renderer_indexed"] == proof["indexed_sha256"] == digest(indexed_path.read_bytes()),
            "The ticker predecessor does not match the accepted physical carry")
    if frame == 1021:
        require(pre_bytes == plan.read_pinned(ROOT, plan.CARRY), "The first ticker requires the pinned tic 1020 carry")
    else:
        continuation = closure.continuation
        with patch.object(continuation, "FRAMES", (frame - 1,)):
            derived = continuation.carry(previous / "pre-tic.json", post_path, receipt_path,
                                         previous / "render", frame=frame - 1)
        derived["provenance"]["source_sha256"]["frame_run"] = digest(frame_bytes)
        require(continuation.encode(derived) == pre_bytes, "The turn carry differs from its physical forward publication")
    return prior, pins["ticker_publication"], (post_path, receipt_path, frame_path, indexed_path)


def qualify(closure, frame, baseline):
    evidence = ROOT / "evidence"
    route = read(evidence / "two-command.json")["frames"][frame - 1021]
    pre_path = evidence / f"{frame}-pre.cpu.json"
    expected_path = evidence / f"{frame}-post.cpu.json"
    pre_bytes, expected_bytes = (path.read_bytes() for path in (pre_path, expected_path))
    pre = json.loads(pre_bytes)
    require(digest(pre_bytes) == route["prestate_sha256"] and digest(expected_bytes) == route["poststate_sha256"],
            "The CPU ticker evidence differs from the admitted route")
    if frame == 1021:
        basis, pin, _ = physical_parent(pre, pre_bytes, baseline / "frame-1020-integrated-reciprocal", closure)
    else:
        prior_cpu = (evidence / "1021-post.cpu.json").read_bytes()
        pin = digest(prior_cpu)
        require(pin == pre["provenance"]["source_sha256"]["cpu_poststate"],
                "Turn compilation requires the qualified forward CPU basis")
        basis = json.loads(prior_cpu)

    cpu = closure.player
    command = bytes.fromhex(plan.COMMANDS[frame - 1021])
    player = cpu.Player(frame - 1, None if frame == 1021 else cpu.TURN_ANCHORS)
    result = player.execute(pre, player.artifact(pre, command))
    player.verify(pre, command, result)
    cut = deepcopy(result["post"])
    cut["demo"] = {key: cut["demo"][key] for key in ("lump", "offset", "command")}
    actor = cut["thinkers"]["1"]["state"]
    completed = closure.CompletedPlayerThinker(frame, pre["thinkers"]["1"]["state"]["state"],
                                                 actor["state"], actor["tics"], result["physical_row_sha256"])
    cell = player_cell(cut)
    cpu_ticker_path = evidence / f"{frame}-ticker.cpu.json"
    cpu_ticker_bytes = cpu_ticker_path.read_bytes()
    with ticker_scope(closure, frame, cell) as base:
        program = closure.Candidate(basis, look_witness(pre, cell), frame)
        post, ordered, used, journal = program.execute(
            pre, cut, completed, lambda name, batch: [program.cpu(name, row) for row in batch],
            source_check=True, effective_command=plan.command_fields(command.hex()),
        )
        callbacks, trace = base.trace_packet(program, pre, post, ordered, journal)
        trace["psprite_entries"] = ([[pre["player"]["id"], 0, result["emitted"]["packets"]["camera"]["weapon_state"]]]
                                     if result["effects"]["clear_attackdown"] else [])
        produced = closure.continuation.encode({"callbacks": callbacks, "trace": trace, "positions": dict(used),
                                                "total_positions": used.total(), "ffn_rows": len(program.circuit.rows)})
        require(closure.continuation.encode(post) == expected_bytes and produced == cpu_ticker_bytes,
                "Ticker CPU state, callbacks, or ordered RNG differ from the admitted evidence")
    return program, cell, pin, digest(cpu_ticker_bytes), used.total()


def export(closure, frame, baseline, output):
    export_qualified(closure, frame, output, qualify(closure, frame, baseline))


def export_qualified(closure, frame, output, qualified, *, branch="forward"):
    stock = closure.base.STOCK
    import ticker_late

    output = output.resolve()
    models = ticker_late.MODEL_STORAGE.resolve(strict=True)
    require(output.is_relative_to(models), "Write ticker assets inside the stock model storage")
    logical = output / f"ticker-{frame}.gguf"
    manifest = output / f"ticker-{frame}.manifest.json"
    shards = logical.with_suffix(".shards.json")
    require(not manifest.exists() and not shards.exists(), "Use a fresh ticker export path")
    program, cell, pin, cpu_trace, positions = qualified
    output.mkdir(parents=True, exist_ok=True)

    # The stock split writer streams the pinned Bonsai base and hardlinks its
    # existing language shard. The logical monolith is never written.
    shared = models / "language-shared.gguf"
    shared_identity = stock.stock_models.identity(shared)
    with patch.object(stock.stock_models, "SHARED", shared):
        binding = closure.base.previous.Ticker1003.export(program, closure.base.prefix.ORIGINAL, logical)
    split = read(shards)
    require(split["verified_base_sha256"] == plan.BASE_CHECKPOINT_SHA256
            and split["shared_sha256"] == ticker_late.SHARED_LANGUAGE_SHA
            and os.path.samefile(shared, split["language"]["path"])
            and stock.stock_models.identity(shared) == shared_identity,
            "Stock ticker shards differ from the pinned Bonsai language")
    report = closure.base.scope(program, pin) | {
        "schema": SCHEMA, "frame": frame, "runtime": plan.RUNTIME, "runtime_revision": plan.REVISION,
        "base_checkpoint_sha256": plan.BASE_CHECKPOINT_SHA256,
        "basis": "physical tic 1020" if frame == 1021 else "CPU circuit qualification for tic 1021",
        "look_cell": cell, "cpu_ticker_sha256": cpu_trace, "cpu_positions": positions,
        "shards_sha256": digest(shards.read_bytes()),
        "model": binding | {"logical_checkpoint": str(logical)},
    }
    if branch == "backward":
        report["branch"] = branch
    closure.base.save(manifest, report)
    print(json.dumps({"manifest": str(manifest), "manifest_sha256": digest(manifest.read_bytes()),
                      "stored_circuit_bytes": split["primary"]["stored_bytes"],
                      "model_sha256": binding["virtual_sha256"], "rows": report["rows"], "cpu_positions": positions}),
          flush=True)


def compact_transport(closure, positions):
    capacity = 2048
    transport = closure.HERE.parents[1] / "renderer/projection-ctx2048"
    executable = (transport / "projection_feedback_ctx2048.exe").resolve(strict=True)
    pin = digest(executable.read_bytes())
    require(0 < positions <= capacity and pin == COMPACT_BUS_SHA256,
            "Ticker prewarm requires the approved compact stock feedback transport")
    return executable, pin, capacity


@contextmanager
def warm_ticker(dispatch, model, circuit, prefix, transport, *, wave_size=8):
    executable, transport_sha, capacity = transport
    expected_wave_size = wave_size
    require(not any(prefix.with_suffix(suffix).exists() for suffix in (".bus.json", ".stderr.log")),
            "Ticker prewarm requires a fresh feedback output")
    with ExitStack() as lifetime:
        with dispatch.range_run.hardware_lock(), patch.object(dispatch, "BUS", executable):
            opened_ns = perf_counter_ns()
            engine = lifetime.enter_context(dispatch.bus(model, circuit, prefix, wave_size=expected_wave_size))

        def idle():
            return (engine.c is circuit and engine.prefix == prefix and engine.wave_size == expected_wave_size
                    and engine.positions == engine.decode_calls == 0 and engine.proc.poll() is None)

        require(idle(), "Ticker prewarm did not open an unused stock feedback engine")
        proof = {"open_ns": opened_ns, "parked_ns": perf_counter_ns(), "transport_sha256": transport_sha,
                 "context": capacity, "wave_size": expected_wave_size, "positions_at_ready": engine.positions}
        used = False

        @contextmanager
        def reuse(released_model, released_circuit, released_prefix, *, wave_size=1):
            nonlocal used
            require(not used and released_model == model and released_circuit is circuit
                    and released_prefix == prefix and wave_size == expected_wave_size and idle(),
                    "Ticker release does not match its unused prewarmed stock feedback engine")
            used = True
            # Transfer ownership so the bus flushes its receipt before the
            # legacy ticker reads it, while its release device lock is held.
            with lifetime.pop_all():
                yield engine

        yield proof, reuse


def hold(closure, manifest, pre_path, previous, plan_path, *, prewarm_ticker=False):
    manifest = manifest.resolve(strict=True)
    binding_bytes = manifest.read_bytes()
    spec = json.loads(binding_bytes)
    frame, model = (spec[key] for key in ("frame", "model"))
    require(frame in (1021, 1022) and manifest.name == f"ticker-{frame}.manifest.json"
            and spec["schema"] == SCHEMA and spec["runtime"] == plan.RUNTIME
            and spec["runtime_revision"] == plan.REVISION and spec["base_checkpoint_sha256"] == plan.BASE_CHECKPOINT_SHA256,
            "Ticker manifest does not target the admitted stock runtime")
    pre_path, previous, plan_path = (path.resolve(strict=True) for path in (pre_path, previous, plan_path))
    pre_bytes, plan_bytes = pre_path.read_bytes(), plan_path.read_bytes()
    pre, stock_plan = json.loads(pre_bytes), json.loads(plan_bytes)
    branch = stock_plan.get("branch", "forward")
    command = plan.route_command(frame, branch)
    manifest_sha = digest(binding_bytes)
    from step4b.freeze_window import local

    component, = (name for name in stock_plan["components"] if Path(name).name == manifest.name)
    require(local(component, model_storage=True) == manifest and stock_plan["components"][component] == manifest_sha
            and stock_plan["schema"] == "step4b-interactive-plan-v1"
            and stock_plan["frame"] == pre["epoch"] == frame and stock_plan["prestate_sha256"] == digest(pre_bytes)
            and stock_plan["runtime"] == plan.RUNTIME and stock_plan["runtime_revision"] == plan.REVISION
            and spec.get("branch", "forward") == branch and stock_plan["interactive_command_domain"] == [command]
            and stock_plan["base_checkpoint_sha256"] == plan.BASE_CHECKPOINT_SHA256,
            "Ticker plan does not bind the held stage or its accepted carry")
    basis, pin, predecessor_files = physical_parent(pre, pre_bytes, previous, closure)
    if frame == 1022:
        require(basis["demo"]["command"] == plan.command_fields(plan.route_command(frame - 1, branch)),
                "The ticker predecessor belongs to a different navigation branch")
    cell = spec["look_cell"]
    logical = manifest.with_suffix("").with_suffix(".gguf")
    shard_path = logical.with_suffix(".shards.json")
    require(Path(model["logical_checkpoint"]).resolve() == logical and digest(shard_path.read_bytes()) == spec["shards_sha256"],
            "Ticker split manifest differs from the bound stock model")
    shards = read(shard_path)
    with ticker_scope(closure, frame, cell) as base:
        program = candidate(closure, basis, pre, cell, frame, branch)
        require(same_wire(program, model)
                and all(spec[key] == value for key, value in base.scope(program, pin).items()
                        if key != "previous_physical_sha256")
                and (frame != 1021 or spec["previous_physical_sha256"] == pin),
                "The physical carry compiles a different ticker graph")
        stock_models = base.STOCK.stock_models
        assets = (manifest, shard_path, plan_path, pre_path, *predecessor_files,
                  *(Path(shards[part]["path"]) for part in ("primary", "language")))
        stamps = {path: stock_models.identity(path) for path in assets}
        physical = stock_models.resolve(logical, model["virtual_sha256"])
        with ExitStack() as warm:
            prewarm = {}
            if prewarm_ticker:
                dispatch = base.STOCK.dispatch
                transport = compact_transport(closure, spec["cpu_positions"])
                prewarm["stock_bus_prewarm"], reuse = warm.enter_context(
                    warm_ticker(dispatch, physical, program.circuit, pre_path.with_name("ticker-stock"), transport))
                warm.enter_context(patch.object(dispatch, "bus", reuse))
            ready = perf_counter_ns()
            print(json.dumps({"ready": "ticker", "ready_ns": ready, "model_sha256": model["virtual_sha256"],
                              "ticker_manifest_sha256": manifest_sha, "row_sha256": model["row_sha256"],
                              "live_predecessor_sha256": pin, "stock_plan_sha256": digest(plan_bytes)} | prewarm),
                  flush=True)
            line = sys.stdin.readline()
            if line.strip():
                release = json.loads(line)
                publish(base, program, pin, physical, stamps, model, pre_bytes, plan_bytes, ready, release, cell, prewarm)


def publish(base, program, pin, physical, stamps, model, pre_bytes, plan_bytes, ready, release, cell, prewarm=None):
    pre_path, player_path, output, artifact = (Path(release[key]).resolve() for key in ("pre", "player", "out", "artifact"))
    frame_start = release["frame_start_ns"]
    binding = bind_worker_command(pre_bytes, plan_bytes, artifact.read_bytes(), release["artifact_sha256"])
    require(ready <= frame_start <= perf_counter_ns() and pre_path.read_bytes() == pre_bytes
            and binding["interactive_ticket_sha256"] == release["interactive_ticket_sha256"]
            and player_path.is_relative_to(output.parent) and output.name == "ticker.stock.json",
            "Ticker release differs from the held carry, command ticket, or frame clock")
    raw, cut, completed, player, command = inputs = base.live_inputs(pre_path, player_path)
    require(player["frame_start_ns"] == frame_start
            and player["stock_plan_sha256"] == binding["stock_plan_sha256"]
            and player["player_plan_sha256"] == binding["player_plan_sha256"]
            and player["command_artifact_sha256"] == binding["artifact_sha256"]
            and player["interactive_ticket_sha256"] == binding["interactive_ticket_sha256"]
            and command == plan.command_fields(binding["bytes"].hex()) and player_cell(cut) == cell,
            "Physical player cut differs from the issued command or ticker aperture")
    player_name = player_path.relative_to(output.parent).as_posix()
    bus_path = output.with_name("ticker-stock.bus.json")
    save = base.save

    def save_bound(path, report):
        if path == output:
            if prewarm:
                require(report["bus"]["context"]["n_ctx"] == prewarm["stock_bus_prewarm"]["context"]
                        and report["bus"]["complete"]["charged_positions"] == report["total_positions"]
                        and report["bus"]["complete"]["parked_text_unchanged"] is True,
                        "Ticker publication differs from the prewarmed physical bus")
                report.update(prewarm)
            report["scope"] = f"Stock b12128 ticker after the physical tic {binding['tic']} player cut"
            report["interactive_ticket_sha256"] = binding["interactive_ticket_sha256"]
            report["command_override"] = {"artifact_sha256": binding["artifact_sha256"], "player_receipt": player_name}
            report["publications_sha256"][player_name] = report["player_receipt_sha256"]
            report["publications_sha256"][bus_path.name] = digest(bus_path.read_bytes())
            report["physical_ledger"] = {"clock": report["physical_clock"]}
            report["terminal_ports"] = {name: {"action": program.circuit.actions[port.stages[-1]],
                                               "fields": port.output} for name, port in program.ports.items()}
            report["trace"]["psprite_entries"] = (
                [[raw["player"]["id"], 0, player["packets"]["camera"]["weapon_state"]]]
                if player["effects"]["clear_attackdown"] else [])
        save(path, report)

    owner = release.get("render_lock_owner")
    require(owner is None or owner == os.getppid(), "Ticker device lock must be held by its supervisor")
    lease = {"QWENPU_RENDER_LOCK_OWNER": str(owner)} if owner is not None else {}
    with (patch.multiple(base, save=save_bound, live_inputs=lambda *_: inputs), patch.dict(os.environ, lease)):
        base.run_stock(pre_path, player_path, output, (program, pin, physical, stamps, model), ready)


def forbid_processes(event, _args):
    if event in {"subprocess.Popen", "os.system", "os.exec", "os.spawn", "os.startfile"}:
        raise RuntimeError("CPU ticker export cannot launch external processes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    verbs = parser.add_subparsers(dest="verb", required=True)
    exporter = verbs.add_parser("export")
    exporter.add_argument("frame", type=int, choices=(1021, 1022))
    exporter.add_argument("output", type=Path)
    holder = verbs.add_parser("hold")
    holder.add_argument("manifest", type=Path)
    holder.add_argument("--pre", type=Path, required=True)
    holder.add_argument("--previous", type=Path, required=True)
    holder.add_argument("--stock-plan", type=Path, required=True)
    holder.add_argument("--prewarm-ticker", action="store_true", help="Open the compact stock bus before READY")
    args = parser.parse_args()
    if args.verb == "export":
        platform.uname()
        sys.addaudithook(forbid_processes)
    closure = research(args.study, args.baseline)
    if args.verb == "export":
        export(closure, args.frame, args.baseline, args.output)
    else:
        hold(closure, args.manifest, args.pre, args.previous, args.stock_plan, prewarm_ticker=args.prewarm_ticker)


if __name__ == "__main__":
    main()
