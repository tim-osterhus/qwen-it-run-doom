"""Bind and supervise the two stock worker launches for the admitted DOOM route."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
import json
import os
from pathlib import Path
import platform
from queue import Empty, Queue
import subprocess
import sys
from threading import Thread
from time import perf_counter_ns
from uuid import uuid4

from runtime import stock_launcher as plan, stock_session as stock
from stock_draw.qualify import cpu_only


def component_paths(exports, tic):
    directory = exports / str(tic)
    return {"player": directory / "player/player-plan.json",
            "ticker": directory / f"ticker/ticker-{tic}.manifest.json",
            "renderer": directory / "renderer/stock-tile.json"}


def pinned_manifests(paths, tic, resolve, branch="forward"):
    pins = {path.resolve(strict=True).as_posix(): stock.digest(path.read_bytes()) for path in paths.values()}
    player = pins[paths["player"].resolve().as_posix()]
    components = stock.verified_components({"components": pins, "player_plan_sha256": player, "branch": branch}, tic, resolve)
    return pins, player, components


def worker_plan(paths, head, resolve, branch="forward"):
    tic, command, _ = stock.next_input(head, branch)
    pins, player, components = pinned_manifests(paths, tic, resolve, branch)
    spec = {"schema": "step4b-interactive-plan-v1", "runtime": plan.RUNTIME, "runtime_revision": plan.REVISION,
            "base_checkpoint_sha256": plan.BASE_CHECKPOINT_SHA256, "frame": tic,
            "prestate_sha256": head["carry_sha256"], "interactive_command_domain": [command],
            "player_plan_sha256": player, "components": pins}
    if branch != "forward":
        spec["branch"] = branch
    return spec, components


def fused_clip_inputs(study, exports, tic, resolve):
    from runtime.clip_feedback_transport import CAP, EXE, MANIFEST as TRANSPORT_MANIFEST, checked_bus

    manifest = resolve((exports / str(tic) / "clip-fused/core-fused.temporary.manifest.json").as_posix(),
                       model_storage=True)
    executable = checked_bus(exports / "clip-context-4096" / EXE, study=study)
    transport = resolve((executable.parent / TRANSPORT_MANIFEST).as_posix(), model_storage=True)
    raw = manifest.read_bytes()
    binding = {"manifest_sha256": stock.digest(raw), "transport_sha256": stock.digest(executable.read_bytes()),
               "model_sha256": json.loads(raw)["sha256"], "context": CAP}
    pins = {manifest.as_posix(): binding["manifest_sha256"], transport.as_posix(): stock.digest(transport.read_bytes())}
    return binding, pins, ("--fused-clip", manifest, "--clip-feedback-transport", executable)


def history_sources(study, archive, head, prior_run=None):
    images = Path.home() / ".codex/qwenpu-step4b-evidence"
    root = study.parent
    sources = {
        1000: root / "step3b/evidence/full-baseline-v3/full",
        1001: root / "step4a/runtime/live-frame-1001-v2/render/full",
        1002: root / "step4a/runtime/live-frame-1002-v2/render/full",
        **{tic: images / f"frozen-window-v2/frame-{tic}-v{2 if tic == 1011 else 1}/render/full"
           for tic in range(1003, 1013)},
        1013: images / "live-frame-1013-v3/render/full",
        1014: images / "live-frame-1014-v1/render/full",
        **{tic: archive / f"frame-{tic}-{folder}/render/full" for tic, folder in (
            (1015, "integrated"), (1016, "integrated"), (1017, "integrated-history"),
            (1018, "integrated-history"), (1019, "integrated-wide-v2"), (1020, "integrated-reciprocal"))},
    }
    if head["frame"] == 1021:
        stock.require(prior_run is not None
                      and stock.digest((prior_run / "frame-live.json").read_bytes()) == head["stock_frame_sha256"],
                      "The turn requires its journaled physical predecessor")
        sources[1021] = prior_run / "render/full"
    ledger = []
    for tic, expected in head["history"]:
        path = sources[tic]
        indexed = path.with_suffix(".indexed").read_bytes()
        raw = path.with_suffix(".json").read_bytes()
        label = f"frame {tic} {expected}".encode("ascii")
        stock.require(len(indexed) == 4000 and stock.digest(indexed) == expected
                      and stock.event(raw, "complete")["frame_sha256"] == expected
                      and bytes(stock.event(raw, "handoff")["visible_utf8"]) == label,
                      f"Archived physical history differs at tic {tic}")
        ledger.append([tic, str(path.resolve())])
    return ledger


def archived_driver(study):
    source = study.parent / "step4a/runtime"
    sys.path.insert(0, str(source))
    import frame_live

    stock.require(Path(frame_live.__file__).resolve().parent == source, "Incorrect stock driver import")
    return frame_live


def command(module, study, archive, *args):
    archive_option = {"ticker": "--baseline", "player": "--live", "renderer": "--archive", "projection": "--archive"}[module]
    return (sys.executable, "-B", "-m", f"runtime.interactive_{module}", "--study", str(study),
            archive_option, str(archive), *map(str, args))


@contextmanager
def held(role, argv, folder):
    with (folder / f"{role}.log").open("x", encoding="utf-8", newline="\n") as log, (folder / f"{role}.stderr.log").open("xb") as error:
        proc = subprocess.Popen(argv, cwd=plan.ROOT, creationflags=subprocess.CREATE_NO_WINDOW,
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=error,
                                encoding="utf-8", text=True,
                                env=os.environ | {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"})
        queue = Queue(maxsize=1)

        def ready():
            try:
                for line in proc.stdout:
                    log.write(line)
                    log.flush()
                    try:
                        record = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(record, dict) and record.get("ready") == role:
                        queue.put(record)
                        return
                queue.put(RuntimeError(f"{role} exited before READY. See {error.name}"))
            except Exception as exc:
                queue.put(exc)

        thread = Thread(target=ready, daemon=True)
        thread.start()
        try:
            try:
                record = queue.get(timeout=240)
            except Empty as exc:
                raise RuntimeError(f"{role} did not reach READY. See {error.name}") from exc
            if isinstance(record, Exception):
                raise record
            thread.join()
            yield proc, log, record
        finally:
            if proc.poll() is None:
                subprocess.run(("taskkill.exe", "/PID", str(proc.pid), "/T", "/F"),
                               check=False, capture_output=True, timeout=15)
                proc.wait(timeout=10)
            thread.join(timeout=10)


def performance_target(proof):
    target = plan.FRAME_TARGET
    return (0 < proof["charged_positions"] <= target["positions"]
            and 0 < proof["wall_seconds"] <= target["seconds"])


def parallel_projection(study, invoke, ticker_fields, player):
    runtime = study.parent / "opaque3a/runtime"
    sys.path.insert(0, str(runtime))
    import run_probe

    stock.require(Path(run_probe.__file__).resolve().parent == runtime, "Incorrect stock device lock import")
    owner = {"render_lock_owner": os.getpid()}
    with run_probe.hardware_lock(), ThreadPoolExecutor(max_workers=2) as pool:
        ticker = pool.submit(invoke, "ticker", ticker_fields | owner)
        projection = pool.submit(invoke, "projection", {"player": str(player)} | owner)
        ticker.result()
        projection.result()


def run_frame(route, study, archive, exports, workspace, prior_run, renderer_flags, options):
    history_head = route.session.head()
    tic, _, _ = stock.next_input(history_head, route.branch)
    paths = component_paths(exports, tic)
    spec, components = worker_plan(paths, history_head, route.journal.compare.pinned_path, route.branch)
    two_load = options.projection_two_load
    if two_load is not None:
        resolved = route.journal.compare.pinned_path(two_load.as_posix(), model_storage=True)
        spec["components"][two_load.as_posix()] = stock.digest(resolved.read_bytes())
    if options.fused_clip:
        spec["fused_clip"], pins, flags = fused_clip_inputs(study, exports, tic, route.journal.compare.pinned_path)
        spec["components"].update(pins)
        renderer_flags = (*renderer_flags, *flags)
    history = history_sources(study, archive, history_head, prior_run)
    driver = archived_driver(study)
    plan_path = workspace / f"stock-plan-{tic}.json"
    stock.save_exact(plan_path, stock.encode(spec))
    output = workspace / f"frame-{tic}-{uuid4().hex[:12]}"
    output.mkdir()
    issued = None

    def issue():
        nonlocal issued
        ticket = route.issue(plan_path)
        stock.require(ticket["released"], "An active attempt already owns this command")
        issued = ticket
        return ticket

    try:
        proof = run_stock_frame(driver, study, archive, output, paths, prior_run, history_head, history, issue, spec,
                                components, renderer_flags, options.early_projection, options.prewarm_ticker, two_load)
        if not options.measure_through_ceiling:
            stock.require(proof["meets_performance_target"],
                          "The publication exceeded the requested 17,000-position or 90-second target")
        result = route.accept(output, workspace / "accepted")
    except BaseException:
        if issued is not None:
            pending = route.session.status()["pending"]
            if pending is not None and pending["ticket_sha256"] == issued["ticket_sha256"]:
                route.session.fail(issued["id"], issued["attempt"])
        raise
    return output, result, proof["meets_performance_target"]


def run_stock_frame(driver, study, archive, output, paths, prior_run, head, history, issue, spec, components,
                    renderer_flags, early, prewarm_ticker, two_load):
    tic = spec["frame"]
    pre, spec_path, artifact = (output / filename for filename in ("pre-tic.json", "stock-plan.json", "command.json"))
    pre.write_bytes(Path(head["carry_path"]).read_bytes())
    spec_path.write_bytes(stock.encode(spec))
    ticker, post, bound = (output / filename for filename in ("ticker.stock.json", "post-ticker.stock.json", "ticker.with-hud.json"))
    player = output / f"player/player-{tic}.camera.json"
    rendering = output / "render"
    previous = prior_run or archive / "frame-1020-integrated-reciprocal"
    tile = paths["renderer"].parent
    early_path = output / "early-projection"
    if early:
        renderer_flags = (*renderer_flags, "--early-projection")
    projection_flags = ("--projection-two-load", two_load) if two_load is not None else ()
    renderer_flags = (*renderer_flags, *projection_flags)
    ticker_flags = ("--prewarm-ticker",) if prewarm_ticker else ()
    commands = {
        "renderer": command("renderer", study, archive, "hold", rendering, "--tile", tile, *renderer_flags),
        "player": command("player", study, archive, "--player-plan", paths["player"], "--stock-plan", spec_path, "--hold"),
        "ticker": command("ticker", study, archive, "hold", paths["ticker"], "--pre", pre,
                          "--previous", previous, "--stock-plan", spec_path, *ticker_flags),
    }
    if early:
        commands["projection"] = command("projection", study, archive, "hold-early", early_path, "--tile", tile,
                                         *projection_flags)
    with ExitStack() as stack:
        workers = {role: stack.enter_context(held(role, argv, output)) for role, argv in commands.items()}
        identities = {role: ready for role, (_, _, ready) in workers.items()}
        stock.verify_ready({"immutable_ready": identities}, components,
                           {"runtime_plan_sha256": stock.digest(spec_path.read_bytes())})
        stock.require(identities["renderer"].get("fused_clip") == spec.get("fused_clip"),
                      "Held renderer does not use the issued fused clip checkpoint")
        if two_load is not None:
            expected = spec["components"][two_load.as_posix()]
            roles = ("renderer", "projection") if early else ("renderer",)
            stock.require(all(identities[role]["projection_two_load_sha256"] == expected for role in roles),
                          "Held worker does not use the issued projection variant")
        if early:
            projection_ready = identities["projection"]
            stock.require(projection_ready["frame"] == tic and projection_ready["tile_sha256"] == components["renderer"][0],
                          "Early projection opened a different stock tile")
        start = perf_counter_ns()
        ticket = issue()
        artifact.write_bytes(stock.encode(ticket["command_artifact"]))
        branch = stock.bind_worker_command(pre.read_bytes(), spec_path.read_bytes(), artifact.read_bytes(),
                                           ticket["command_artifact_sha256"])
        release = {"pre": str(pre), "artifact": str(artifact), "artifact_sha256": branch["artifact_sha256"],
                   "interactive_ticket_sha256": branch["interactive_ticket_sha256"], "frame_start_ns": start}
        driver.save(output / "start.json", {"frame": tic, "command_start_ns": start, "command": ticket["command"],
                    "prestate_sha256": head["carry_sha256"], "stock_plan_sha256": branch["stock_plan_sha256"],
                    "artifact_sha256": branch["artifact_sha256"], "interactive_ticket_sha256": branch["interactive_ticket_sha256"],
                    "immutable_ready": identities})
        print(f"Released tic {tic} at DEMO1 offset {branch['offset']}", flush=True)

        def invoke(role, fields):
            process, log, _ = workers[role]
            driver.release_worker(role, process, log, release | fields)

        invoke("player", {"out": str(player.parent), "epoch": tic})
        player_result = stock.read(player)
        stock.require(player_result["packets"]["commands"] == ticket["command"]["command"]
                      and player_result["command_artifact_sha256"] == branch["artifact_sha256"],
                      "The physical player did not publish the issued command")
        ticker_fields = {"out": str(ticker), "player": str(player)}
        if early:
            parallel_projection(study, invoke, ticker_fields, player)
        else:
            invoke("ticker", ticker_fields)
        rendered_ticker = driver.bind_hud(post, ticker, frames=(tic,))
        relative_player = player.relative_to(output).as_posix()
        override = {"artifact_sha256": branch["artifact_sha256"], "player_receipt": relative_player}
        stock.require(rendered_ticker.get("command_override", override) == override,
                      "The physical ticker linked a different command artifact")
        rendered_ticker["command_override"] = override
        rendered_ticker["publications_sha256"][relative_player] = driver.digest(player)
        driver.save(bound, rendered_ticker)
        render_fields = {"post": str(post), "receipt": str(bound), "hud": str(output / "hud.widget.json"),
                         "previous_frames": history, "prior_text_anchor": None}
        if early:
            render_fields["early_projection"] = str(early_path / "early-projection.json")
            render_fields["player_receipt_sha256"] = driver.digest(player)
        invoke("renderer", render_fields)
    proof = driver.tally(tic, pre, start, player, ticker, rendering, perf_counter_ns(), head["history"])
    proof |= {"ticker_receipt_sha256": driver.digest(bound), "sampler_timing_sha256": driver.digest(rendering / "full.timing.json"),
              "stock_plan_sha256": branch["stock_plan_sha256"], "interactive_ticket_sha256": branch["interactive_ticket_sha256"],
              "meets_performance_target": performance_target(proof)}
    subprocess.run(command("player", study, archive, "--language-control", player, "--player-plan", paths["player"],
                           "--stock-plan", spec_path), cwd=plan.ROOT, check=True, timeout=240, stdout=sys.stderr)
    proof["player_language"] = stock.read(player.with_name(f"player-{tic}.language.json"))
    driver.save(output / "frame-live.json", proof)
    print(f"Tic {tic} published in {proof['wall_seconds']:.3f}s at {proof['charged_positions']} positions", flush=True)
    return proof


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--study", required=True, type=Path)
    cli.add_argument("--archive", required=True, type=Path)
    cli.add_argument("--exports", required=True, type=Path)
    cli.add_argument("--workspace", required=True, type=Path)
    cli.add_argument("--prior-run", type=Path, help="Accepted physical forward run when resuming directly at the turn")
    cli.add_argument("--overlap-screen-scale", action="store_true")
    cli.add_argument("--prewarm-screen", action="store_true")
    cli.add_argument("--prewarm-ticker", action="store_true")
    cli.add_argument("--early-projection", action="store_true")
    cli.add_argument("--parallel-render", action="store_true")
    cli.add_argument("--serial-render", action="store_true")
    cli.add_argument("--compact-producers", action="store_true")
    cli.add_argument("--fused-clip", action="store_true", help="Use one stock context for live BSP dispatch and clip")
    cli.add_argument("--lean-workers", action="store_true")
    cli.add_argument("--projection-two-load", type=Path)
    cli.add_argument("--measure-through-ceiling", action="store_true",
                     help="Record both exact frames within 20,000 positions and 90 seconds even if either misses the target")
    cli.add_argument("action", choices=("check", "run"))
    args = cli.parse_args()
    if args.early_projection and args.prewarm_screen:
        cli.error("Early projection and screen prewarm would allow three resident stock contexts")
    if args.prewarm_ticker and args.prewarm_screen:
        cli.error("Ticker and screen prewarm would allow three resident stock contexts")
    if args.parallel_render and (args.serial_render or args.early_projection or args.prewarm_screen or args.overlap_screen_scale):
        cli.error("Parallel rendering uses its own two-context schedule")
    if args.serial_render and (args.overlap_screen_scale or args.prewarm_screen):
        cli.error("Serial rendering requires one ready producer at a time")
    if args.lean_workers and args.prewarm_screen:
        cli.error("Lean rendering does not keep the screen worker resident before its stage")
    if args.fused_clip and args.compact_producers:
        cli.error("Use one stock feedback transport for clip")
    study, archive = (path.resolve(strict=True) for path in (args.study, args.archive))
    exports, workspace = args.exports.resolve(), args.workspace.resolve()
    if args.projection_two_load is not None:
        args.projection_two_load = args.projection_two_load.resolve(strict=True)
    if args.action == "check":
        platform.uname()
        sys.addaudithook(cpu_only)
    journal = stock.research_journal(study)
    if args.action == "check":
        head = stock.starting_head(plan.ROOT)
        history = history_sources(study, archive, head)
        manifests = {}
        fused = {}
        for tic in (1021, 1022):
            paths = component_paths(exports, tic)
            if all(path.is_file() for path in paths.values()):
                _, _, manifests[tic] = pinned_manifests(paths, tic, journal.compare.pinned_path)
            if args.fused_clip:
                fused[tic], _, _ = fused_clip_inputs(study, exports, tic, journal.compare.pinned_path)
        report = {"anchor": head["frame"], "verified_history": len(history), "missing_tics": sorted({1021, 1022} - manifests.keys()),
                  "bound_components": {tic: {role: info[0] for role, info in roles.items()} for tic, roles in manifests.items()}}
        if args.fused_clip:
            report["fused_clip"] = fused
        print(json.dumps(report, indent=2))
        return
    workspace.mkdir(parents=True, exist_ok=True)
    database = workspace / "session.sqlite"
    route = stock.Route(journal, database)
    if not database.is_file():
        route.open()
    prior = args.prior_run.resolve(strict=True) if args.prior_run is not None else None
    head = route.session.head()
    stock.require(head["frame"] < 1022, "This workspace already accepted both physical frames")
    stock.require(prior is None or head["frame"] == 1021, "A prior run is only valid when resuming the turn")
    if prior is None and head["frame"] == 1021:
        matches = [path.parent for path in workspace.glob("frame-1021-*/frame-live.json")
                   if stock.digest(path.read_bytes()) == head["stock_frame_sha256"]]
        stock.require(len(matches) == 1, "Cannot locate a unique accepted forward run; provide --prior-run")
        prior, = matches
    renderer_options = ("overlap_screen_scale", "prewarm_screen", "parallel_render", "serial_render", "compact_producers",
                        "lean_workers")
    flags = tuple(f"--{name.replace('_', '-')}" for name in renderer_options if getattr(args, name))
    met_target = prior is None or performance_target(stock.read(prior / "frame-live.json"))
    stock.require(met_target or args.measure_through_ceiling,
                  "Start a fresh workspace to test both tics against the performance target")
    while route.session.head()["frame"] < 1022:
        prior, accepted, passed = run_frame(route, study, archive, exports, workspace, prior, flags, args)
        met_target &= passed
        print(json.dumps(accepted), flush=True)
    if not met_target:
        raise SystemExit("Both frames passed correctness, with at least one above the requested performance target")


if __name__ == "__main__":
    main()
