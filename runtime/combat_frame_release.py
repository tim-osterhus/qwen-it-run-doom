"""Measure one carried attack from a command file to fresh indexed publication."""

import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager
from importlib import import_module
import json
from pathlib import Path
import os
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from unittest.mock import patch

from runtime import combat_carry, combat_discharge_chain as chain
from runtime import combat_discharge_render as render, combat_discharge_sampler_stock as sampler
from runtime import combat_discharge_stock as transport, combat_discharge_ticker_stock as ticker_stock
from runtime import combat_discharge_world as world, combat_frame_handoff, combat_linked_shot_stock as shot
from runtime import combat_publish_stock as publication, combat_weapon, interactive_ticker, navigation_native
from runtime import stock_launcher
from runtime.combat_palette_stock import PageLookup
from runtime.stock_session import digest, encode, read, require, save_exact


FRAME = combat_carry.DISCHARGE_FRAME


def parent_carry(closure, carry, windup, label):
    manifest = read(windup / "chain.verified.json")
    preceding = windup / str(FRAME - 1)
    device = chain.pinned(preceding / "ticker.verified.json", manifest["frames"][str(FRAME - 1)]["receipt_sha256"])
    require(device["stock_execution_verified"] and device["runtime_revision"] == stock_launcher.REVISION,
            "The parent ticker did not run on stock Prism")
    prior, prior_pin = transport.load_carry(carry / label, combat_carry.ROUTES[label])
    prior_input = read(carry / label / f"{FRAME - 1}-pre.cpu.json")
    parent = chain.pinned(preceding / label / "post-ticker.stock.json", device["cases"][label]["poststate_sha256"])
    pre = closure.next_state(prior_input, parent)
    require(prior == pre and digest(encode(pre)) == prior_pin == manifest["first_discharge_ingress_sha256"][label],
            "Release did not derive its prestate from the preceding physical ticker")
    return pre


@contextmanager
def prepare_ticker(closure, pre, directory, *, stock_chase, stock_replan):
    options = {"stock_sight": True, "stock_collision": True}
    if stock_chase:
        options["stock_chase"] = True
    if stock_replan:
        options["stock_replan"] = True
    program, kernels = ticker_stock.compile_ticker(closure, pre, **options)
    api, models = closure.base.STOCK.dispatch, closure.base.STOCK.stock_models
    base, language = transport.pinned_model(api)
    logical = directory / "ticker.gguf"
    with patch.object(models, "SHARED", language):
        binding = program.export(base, logical)
    model = models.resolve(logical, binding["virtual_sha256"])
    shard = read(logical.with_suffix(".shards.json"))
    require(shard["verified_base_sha256"] == stock_launcher.BASE_CHECKPOINT_SHA256
            and Path(shard["language"]["path"]).samefile(language), "Live ticker changed pinned stock tensors")
    executable, _, capacity = interactive_ticker.compact_transport(closure, 2048)
    yield program, kernels, api, model, executable, capacity, shard


def run_ticker(closure, prepared, pre, moved, motion, discharge, output, *, defer_language=False, bus=None):
    program, kernels, api, model, executable, capacity, shard = prepared
    output.mkdir(exist_ok=bus is not None)
    prefix = output / "ticker"
    env = api.environment()
    env.pop("QWENPU_RENDER_DEFER_LANGUAGE", None)
    if defer_language:
        env["QWENPU_RENDER_DEFER_LANGUAGE"] = "1"
    ports = Counter()
    width = api.stock.HEAD
    with api.range_run.hardware_lock(), patch.multiple(api, BUS=executable, environment=lambda: env):
        with (api.bus if bus is None else bus)(model, program.circuit, prefix, wave_size=8) as engine:
            def backend(name, words):
                port = program.ports[name]
                start = engine.positions
                values, = program.physical(name, [words], engine)
                expected = len(port.stages)
                require(engine.positions == start + expected <= capacity, "Live ticker exceeded its port charge")
                ports[name] += expected
                return ticker_stock.packet(width, port.output, values)

            evidence = {"movement_row_sha256": motion["cpu_stock_numeric_row_sha256"]}
            post, trace = world.ticker_cut(closure, pre, moved, evidence, discharge, kernels=kernels, backend=backend)
            charge = engine.positions
            snapshot = engine.snapshot()
    done = api.receipt(prefix.with_suffix(".bus.json"))["complete"]
    require(charge == sum(ports.values()) == done["charged_positions"] and done["parked_text_unchanged"]
            and done["deferred_language_handoff"] == defer_language
            and f"using device CUDA0 ({transport.GPU})".encode() in prefix.with_suffix(".stderr.log").read_bytes(),
            "Live ticker position, language or device receipt differs")
    save_exact(output / "ticker.snapshot.bin", snapshot)
    save_exact(output / "split-model.json", encode(shard))
    chain.publish(output / "world.json", post)
    chain.publish(output / "trace.json", trace)
    return post, trace, dict(ports)


def released_command(path):
    command = path.read_bytes()
    require(command == combat_carry.COAST, "Discharge frame accepts only the live coast command")
    return command


def warm_start(stack, linked, checkpoint, ticker, output, *, defer_language):
    program, _, ticker_api, ticker_model, ticker_exe, ticker_capacity, _ = ticker
    shot_api = import_module("stock_dispatch")
    shot_exe = Path(shot_api.BUS)
    jobs = (
        ("discharge", "linked", shot_api, checkpoint[1], linked.circuit, shot_exe, 65536, shot.WAVE_WIDTH),
        ("ticker", "ticker", ticker_api, ticker_model, program.circuit, ticker_exe, ticker_capacity, 8),
    )
    ready, buses = {}, {}
    for name, leaf, api, model, circuit, executable, capacity, wave in jobs:
        directory = output / name
        directory.mkdir()
        env = api.environment()
        env.pop("QWENPU_RENDER_DEFER_LANGUAGE", None)
        if defer_language:
            env["QWENPU_RENDER_DEFER_LANGUAGE"] = "1"
        pin = digest(executable.read_bytes())
        with patch.object(api, "environment", return_value=env):
            ready[name], buses[name] = stack.enter_context(interactive_ticker.warm_ticker(
                api, model, circuit, directory / leaf, (executable, pin, capacity), wave_size=wave))
    return ready, buses


def bind_parent_frames(overlay, first, root, branch):
    proof = read(stock_launcher.ROOT / "evidence/stock-hardware/e1m4-first-discharge.json")
    receipt_pin = proof["receipt_sha256"]["same_checkpoint_sampler"]
    receipt = chain.pinned(root / "sampler.verified.json", receipt_pin)
    require(receipt["stock_execution_verified"] and receipt["runtime_revision"] == stock_launcher.REVISION,
            "Preceding renderer did not run on stock Prism")
    parents, bindings = list(first), []
    for row in receipt["branches"][branch]:
        tic = row["tic"]
        if tic >= FRAME:
            break
        prefix = root / f"{branch}-{tic}/full"
        indexed = prefix.with_suffix(".indexed")
        path = prefix.with_suffix(".json")
        events = overlay.runtime.read_events(path)
        _, snapshot = overlay.text_carry(prefix, events)
        require(digest(indexed.read_bytes()) == row["indexed_sha256"] and row["frame_epoch"] == tic
                and digest(path.read_bytes()) == row["physical_publication_sha256"]
                and snapshot == row["text_state_sha256"], "Text carry belongs to another branch or attempt")
        parents.append([tic, str(prefix)])
        bindings.append({"frame": tic, "image_sha256": row["indexed_sha256"], "snapshot_sha256": snapshot})
    require([row["frame"] for row in bindings] == list(range(sampler.FIRST_TIC, FRAME)), "Missing text parent frames")
    return parents, {"stock_sampler_receipt_sha256": receipt_pin, "branch_frames": bindings}


def player_worker(args, mode, output, log, *options):
    # The archived player and draw programs import different top-level probe modules.
    with log.open("xb") as stream:
        subprocess.run((sys.executable, "-B", "-m", "runtime.combat_discharge_player_stock", mode,
                        "--study", args.study, "--archive", args.archive, "--frame", str(FRAME),
                        "--output", output, *options), cwd=stock_launcher.ROOT, stdout=stream,
                       stderr=subprocess.STDOUT, check=True, timeout=120,
                       creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)


@contextmanager
def held_worker(argv, log_path):
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    with log_path.open("xb") as log, subprocess.Popen(
        argv, cwd=stock_launcher.ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, creationflags=flags,
    ) as proc:
        def message(event):
            for line in proc.stdout:
                try:
                    response = json.loads(line)
                except ValueError:
                    response = None
                if isinstance(response, dict) and response.get("event") == event:
                    return response
                log.write(line)
                log.flush()
            raise RuntimeError(f"Stock worker stopped before {event}. See {log_path}")

        try:
            message("ready")

            def release(request, event):
                proc.stdin.write(encode(request))
                proc.stdin.flush()
                response = message(event)
                require(proc.wait(timeout=45) == 0, f"Stock worker failed to finish. See {log_path}")
                return response

            yield release
        finally:
            if proc.poll() is None:
                proc.stdin.close()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()


@contextmanager
def draw_worker(args, models, output):
    """Ready immutable draw models in a separate interpreter before command intake."""
    options = ("--defer-language",) if args.defer_language else ()
    if args.parallel_layers:
        options += ("--parallel-layers",)
    if args.two_load_projection:
        options += ("--two-load-projection",)
    if args.prime_projection:
        options += ("--prime-projection",)
    argv = (sys.executable, "-B", "-m", "runtime.combat_live_draw_worker", "--study", args.study,
            "--archive", args.archive, "--resources", args.resources, "--models", models, "--output", output,
            "--branch", args.branch, *options)
    with held_worker(argv, output.parent / "draw-worker.log") as release:
        def draw(post):
            response = release({"event": "draw", "poststate_sha256": digest(encode(post))}, "drawn")
            manifest = chain.pinned(output / "result.json", response["result_sha256"])
            return manifest["opaque"], manifest["overlays"], manifest["positions"], manifest["report"]

        yield draw


def frame(args):
    runner_pin = digest(Path(__file__).read_bytes())
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    closure = interactive_ticker.research(args.study, args.archive)
    pre = parent_carry(closure, args.carry, args.windup, args.branch)
    source, _, _ = closure.source_inputs()
    pre_path = output / "pre.json"
    chain.publish(pre_path, pre)
    linked = shot.LinkedShot(args.study, short_hit=True) if args.short_hit else shot.LinkedShot(args.study)
    # Load the comparison library before the renderer imports its unrelated
    # top-level verify module. The reference files are opened after publication.
    navigation_native._oracle(args.study)
    draw = render.load_draw(args.study)
    overlay, history, original, prior = sampler.bind(args.study, args.archive)
    adapter = draw.adapter
    atlas = adapter.bind_ingress()
    lookup = PageLookup(args.study)
    libraries = import_module("stock_dispatch").range_run.library_pins()
    table = render.tranmap(atlas[0])
    program = combat_frame_handoff.build(args.archive, output / "text-transport")
    branch = {"attack": "straight", "yaw-attack": "yaw-minus-19"}[args.branch]
    parents, history_pins = bind_parent_frames(overlay, prior, args.prior_sampler, branch)
    with patch.multiple(overlay, PROBE=history.probe, bind_launch=history.bind_launch):
        bound = overlay.bind_launch(overlay.CHECKPOINT, original)

    with ExitStack() as static:
        store = transport.transport.STORAGE
        scratch = Path(static.enter_context(TemporaryDirectory(prefix="discharge-release-", dir=store)))
        player_worker(args, "--export", scratch / "motion", output / "movement-export.log")
        motion_plan = scratch / "motion/player-plan.json"
        phase_path, moved_dir = output / "weapon-phase.json", output / "movement"
        motion_argv = (sys.executable, "-B", "-m", "runtime.combat_discharge_player_stock", "--run",
                       "--study", args.study, "--archive", args.archive, "--frame", str(FRAME), "--output",
                       moved_dir, "--player-plan", motion_plan, "--pre", pre_path, "--phase", phase_path,
                       "--candidate-only", "--hold")
        move = static.enter_context(held_worker(motion_argv, output / "movement.log"))
        shot_checkpoint = static.enter_context(transport.stock_checkpoint(linked))
        shot_control = shot.prepare_language_control(output / "shot-control.bus.json")
        palette_checkpoint = static.enter_context(transport.stock_checkpoint(lookup))
        ticker = static.enter_context(prepare_ticker(closure, pre, scratch, stock_chase=args.stock_chase,
                                                    stock_replan=args.stock_replan))
        if args.renderer == "stock":
            renderer = static.enter_context(draw_worker(args, args.draw_models or scratch / "draw-assets",
                                                       output / "draw"))
        warm = {}
        buses = {}
        if args.prewarm_start:
            warm, buses = warm_start(static, linked, shot_checkpoint, ticker, output,
                                     defer_language=args.defer_language)

        milestones = {}
        released = perf_counter_ns()
        command = released_command(args.command)
        save_exact(output / "release.input.json", encode({
            "release_ns": released, "branch": args.branch, "command_hex": command.hex(),
            "prestate_sha256": digest(encode(pre)), "runner_sha256": runner_pin,
        }))
        player = pre["player"]
        operands = combat_weapon.carried_operands(pre, command, shells=player["shells"], extralight=player["extralight"])
        device = output / "discharge"
        device.mkdir(exist_ok=args.prewarm_start)
        result = []
        shot.hardware(linked, device, lambda invoke: result.append(shot.discharge(linked, pre, operands, invoke)),
                      checkpoint=shot_checkpoint, control=shot_control, defer_language=args.defer_language,
                      bus=buses.get("discharge"))
        hits, damage, terminal, shot_positions, reused = result.pop()
        require(sum(shot_positions.values()) == read(device / "transport.verified.json")["position_total_both_branches"],
                "Live discharge omitted charged positions")
        milestones["discharge"] = perf_counter_ns()

        chain.publish(phase_path, chain.weapon_cut(hits, terminal, source))
        chain.publish(output / "discharge-events.json", damage)
        moved = move({"event": "move", "command_hex": command.hex()}, "moved")
        motion = chain.pinned(moved_dir / "stock-player.json", moved["receipt_sha256"])
        cut = chain.pinned(moved_dir / "post-player.json", motion["post_player_sha256"])
        milestones["movement"] = perf_counter_ns()
        post, trace, ticker_positions = run_ticker(closure, ticker, pre, cut, motion, damage, output / "ticker",
                                                   defer_language=args.defer_language, bus=buses.get("ticker"))
        milestones["ticker"] = perf_counter_ns()

        if args.renderer == "stock":
            opaque, overlays, draw_positions, draw_proof = renderer(post)
            require(draw_proof["hardware_producers"] and draw_proof["poststate_sha256"] == digest(encode(post))
                    and draw_proof["charged_positions"] == sum(draw_positions.values()) > 0,
                    "Draw worker output does not bind the live stock ticker or its charges")
        else:
            _, opaque, overlays, _, _ = render.draw_requests(draw, post, args.archive / "hud.widget.json")
            draw_positions, draw_proof = {}, {"scope": "Live source-based geometry and draw generation on the host"}
        staged = output / "sampler-input"
        prepared_draws = adapter.prepare(opaque, overlays, post, staged, bound_ingress=atlas)
        draws = read(staged / "draws.json")
        marked = {i for i, item in enumerate(draws, 1) if item.get("translucent")}
        milestones["draw_operands"] = perf_counter_ns()
        frame_receipt, handoff, parked = publication.publish_sample(
            overlay, history, bound, parents, staged, output, marked, draws,
            lookup=(lookup, palette_checkpoint) if marked else None, table=table, program=program,
            reference=shot_control, libraries=libraries, single_text_handoff=args.single_text_handoff)

    save_exact(output / "release.clock.json", encode({
        "release_ns": released, "milestones_ns": milestones,
        "indexed_ns": frame_receipt["indexed_publication_ns"], "text_ns": frame_receipt["text_publication_ns"],
    }))
    indexed = (output / "frame.indexed").read_bytes()
    stores = (output / "frame.stores.bin").read_bytes()
    native = args.resources / "native-detailed" / args.branch
    frame_check = publication.compare_native(native, FRAME, indexed, stores, overlay.STORE)
    draw_check = import_module("runtime.combat_live_draw_stock").compare_native(native, opaque + overlays)
    combat_check = transport.compare_native(pre, hits, damage, native)
    movement_evidence = {"weapon_terminal": terminal, "weapon_phase_events": combat_weapon.WeaponGraph(args.study).events(terminal)}
    world_check = world.compare_native(args.study, pre, cut, post, trace, damage, native, weapon_evidence=movement_evidence)
    text_control = publication.check_text_control(overlay, history, bound, output / "full", output / "untouched", handoff, parked)
    totals = {"discharge": sum(shot_positions.values()), "movement": motion["charged_positions"],
              "ticker": sum(ticker_positions.values()), "draw": sum(draw_positions.values()),
              **frame_receipt["positions"]}
    seconds = (frame_receipt["indexed_publication_ns"] - released) * 1e-9
    target = stock_launcher.FRAME_TARGET
    result = {
        "schema": "qwen-it-run-doom.discharge-command-release.v1", "runtime": stock_launcher.RUNTIME,
        "runtime_revision": stock_launcher.REVISION, "gpu": transport.GPU, "frame": FRAME, "branch": args.branch,
        "runner_sha256": runner_pin,
        "options": {"renderer": args.renderer, "stock_chase": args.stock_chase,
                    "stock_replan": args.stock_replan, "short_hit": args.short_hit, "defer_language": args.defer_language,
                    "parallel_layers": args.parallel_layers, "two_load_projection": args.two_load_projection,
                    "prewarm_start": args.prewarm_start, "single_text_handoff": args.single_text_handoff,
                    "prime_projection": args.prime_projection},
        "prewarmed_workers": warm,
        "command_hex": command.hex(), "command_sha256": digest(command), "prestate_sha256": digest(encode(pre)),
        "predecessor_text": history_pins,
        "poststate_sha256": digest(encode(post)), "release_ns": released, "milestones_ns": milestones,
        "release_to_indexed_seconds": seconds,
        "release_to_final_text_seconds": (frame_receipt["text_publication_ns"] - released) * 1e-9,
        "indexed_and_text": frame_receipt, "positions": totals, "charged_total": sum(totals.values()),
        "live_draw_ingress_sha256": prepared_draws.receipt["ingress_sha256"],
        "live_draws_sha256": digest((staged / "draws.json").read_bytes()),
        "ticker_positions_by_port": ticker_positions, "discharge_memo_hits": reused,
        "within_measured_envelope": sum(totals.values()) <= target["positions"] and seconds <= target["seconds"],
        "target": target, "whole_frame_stock_verified": False,
        "position_scope": "Guest operations and visible-history text. Diagnostic fork calls remain in elapsed time.",
        "stock_draw_workers": args.renderer == "stock", "draw_positions": draw_positions, "draw_evidence": draw_proof,
        "host_work": ["Live world operand marshalling, links, stamps, and remaining source callback decisions",
                      ("Live wall-scale reciprocal preparation, route admission and render orchestration"
                       if args.renderer == "stock" else "Live geometry and draw generation")],
        "native_draws": draw_check, "native_frame": frame_check, "native_combat": combat_check, "native_world": world_check,
        "untouched_text_control_history_sha256": text_control,
    }
    save_exact(output / "release.verified.json", encode(result))
    print(f"{args.branch}: {seconds:.3f} s, {result['charged_total']} positions, {args.renderer} draw source", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "archive", "carry", "windup", "prior-sampler", "resources", "command", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--branch", required=True, choices=tuple(combat_carry.ROUTES))
    parser.add_argument("--renderer", required=True, choices=("host", "stock"))
    parser.add_argument("--stock-chase", action="store_true")
    parser.add_argument("--stock-replan", action="store_true")
    parser.add_argument("--short-hit", action="store_true")
    parser.add_argument("--defer-language", action="store_true", help="Skip diagnostic text continuation in intermediate workers")
    parser.add_argument("--parallel-layers", action="store_true", help="Run the two independent stock draw chains together")
    parser.add_argument("--two-load-projection", action="store_true", help="Co-pack the exact slope and atan projection circuits")
    parser.add_argument("--prewarm-start", action="store_true", help="Park idle discharge and ticker GPU workers before intake")
    parser.add_argument("--single-text-handoff", action="store_true", help="Publish only the resolved turned image to text")
    parser.add_argument("--prime-projection", action="store_true", help="Load and close the static screen projection before intake")
    parser.add_argument("--draw-models", type=Path, help="Reuse the immutable renderer shards from an earlier build")
    args = parser.parse_args()
    if args.prime_projection and (args.renderer != "stock" or not args.two_load_projection):
        parser.error("--prime-projection requires --renderer stock and --two-load-projection")
    frame(args)


if __name__ == "__main__":
    main()
