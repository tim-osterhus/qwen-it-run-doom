"""Qualify the stock plane and screen producers on the two carried discharge posts."""

import argparse
from collections import Counter
from dataclasses import replace
from functools import partial
import json
import os
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from runtime import interactive_planes as planes, stock_launcher as stock
from runtime.build_forward_turn import require, save_json
from runtime.combat_discharge_stock import GPU
from runtime.interactive_renderer import reference_tile
from stock_draw.qualify import bind_sources, bind_state, digest, encode, read, require_same, screen_draws
from verify_evidence import canonical_draw, pinned


FRAME = 1024
BRANCHES = ("attack", "yaw-attack")
ANCHOR_WIDGET_SHA256 = "51af7349791a7d28883abf956eee6edb1aba0f346701468df4121acc9d104198"
SCREEN_PATHS = {"weapon", "hud", "demo-progress"}
RAY_GAP_MAX = 0xA00000


def carried_posts(continuation):
    ticker = continuation / "ticker/1024"
    receipt_path = ticker / "ticker.verified.json"
    receipt = read(receipt_path)
    require(receipt["frame"] == FRAME and receipt["stock_execution_verified"]
            and receipt["runtime_revision"] == stock.REVISION and receipt["gpu"] == GPU
            and receipt["base_checkpoint_sha256"] == stock.BASE_CHECKPOINT_SHA256
            and receipt["untouched_bonsai_same_history"], "Expected the verified stock discharge ticker")
    disk_control = ticker / "untouched.bus.json"
    pinned(disk_control, receipt["untouched_bus_sha256"])
    widget_path = stock.ROOT / "runtime/anchor/hud.widget.json"
    anchor = json.loads(pinned(widget_path, ANCHOR_WIDGET_SHA256))
    for branch in BRANCHES:
        entry = receipt["cases"][branch]
        path = ticker / branch / "post-ticker.stock.json"
        post = json.loads(pinned(path, entry["poststate_sha256"]))
        require(post["frame"] == post["epoch"] == FRAME, f"Wrong carried tic for {branch}")
        state, widget = bind_state(post, anchor)
        yield branch, state, widget, entry["poststate_sha256"], disk_control


def compare_draws(continuation, branch, post_pin, paths, candidate):
    reference = continuation / "terminal-ticker-render-link"
    link = read(reference / "render-link.json")[branch]
    require(link["poststate_sha256"] == post_pin, f"Wrong comparison poststate for {branch}")
    path = reference / branch / "sampler-input/draws.json"
    raw = pinned(path, link["same_carried_draw_and_pixels"]["sampler-input/draws.json"])
    expected = [draw for draw in json.loads(raw) if draw["path"] in paths]
    require_same(candidate, expected, canonical_draw, f"{branch} tic {FRAME}")
    return {"draws_by_path": dict(Counter(draw["path"] for draw in candidate)),
            "compared_sampler_draws_sha256": digest(raw),
            "canonical_draws_sha256": digest(encode([canonical_draw(draw) for draw in candidate]))}


def compare_bus(api, prefix, control, positions):
    path = prefix.with_suffix(".bus.json")
    observed, reference = (api.receipt(item) for item in (path, control))
    done = observed["complete"]
    require(done["charged_positions"] == positions and done["parked_text_unchanged"]
            and not done.get("deferred_language_handoff")
            and observed["parked"]["text"] == reference["parked"]["text"]
            and observed["handoff"] == reference["handoff"]
            and f"using device CUDA0 ({GPU})".encode() in prefix.with_suffix(".stderr.log").read_bytes(),
            f"Stock {prefix.name} feedback or Bonsai handoff differs")
    return digest(path.read_bytes())


def screen_case(stock_screen, prepared, state, widget, control, output, physical):
    screen = stock_screen.s
    assets, circuit = prepared
    weapon = partial(screen.weapon.draw, extra_light=state["player"]["extralight"])
    with patch.object(screen.weapon, "draw", weapon):
        cpu_draws, cpu = screen_draws(screen, circuit, assets, state, widget)
        if physical is None:
            save_json(output / "screen.cpu.draws.json", cpu_draws)
            return cpu_draws, cpu
        state_path, widget_path = output / "ticker.poststate.json", output / "hud.widget.json"
        save_json(state_path, state)
        save_json(widget_path, widget)
        physical = replace(physical, widget_path=widget_path, widget=widget,
                           widget_sha256=digest(widget_path.read_bytes()))
        prefix = output / "screen-layer"
        device, generated, _, packets, _ = stock_screen.publish(physical, state_path, prefix, 0)
    draws = generated[3] + generated[0] + generated[2]
    require(draws == cpu_draws and device["stock_positions"] == cpu["total_positions"]
            and digest(b"".join(row.tobytes() for _, _, _, _, row in packets)) == cpu["terminal_f16_sha256"],
            "Stock screen terminal packets differ from the two-order CPU proof")
    return draws, cpu | {"stock": device, "draws_sha256": digest(prefix.with_suffix(".draws.json").read_bytes()),
                         "bus_sha256": compare_bus(stock_screen.dispatch, prefix, control, device["stock_positions"])}


def plane_ingress(delivery, handoffs, branch, state, post_pin):
    label = f"{branch}-{FRAME}"
    receipt_path = handoffs / "dispatch.verified.json"
    receipt = read(receipt_path)
    row = receipt["cases"][label]
    require(receipt["schema"] == "e1m4-recurrent-dispatch-stock-v1"
            and receipt["runtime_revision"] == stock.REVISION and receipt["gpu"] == GPU
            and receipt["untouched_bonsai_same_history"] and row["poststate_sha256"] == post_pin,
            f"Wrong verified clip receipt for {label}")
    prefix = handoffs / f"{label}-clip"
    handoff_path = prefix.with_suffix(".handoff.json")
    handoff_raw = handoff_path.read_bytes()
    handoff = json.loads(handoff_raw)
    require(handoff["schema"] == "e1m4-recurrent-clip-handoff-v1" and handoff["frame"] == FRAME
            and digest(handoff_raw) == row["stock_clip"]["handoff_sha256"]
            and handoff["poststate_sha256"] == post_pin and handoff["program_sha256"] == receipt["program_sha256"]
            and handoff["clip_cache_sha256"] == row["stock_clip"]["snapshot_sha256"]
            and handoff["clip_bus_sha256"] == digest(prefix.with_suffix(".bus.json").read_bytes())
            and handoff["clip_positions"] == row["stock_clip"]["positions"]
            and handoff["dispatch_positions"] == row["positions"]
            and handoff["fragments"] == row["fragments"]
            and [event["record"] for event in handoff["leaf_events"]] == row["leaves"]
            and len(handoff["tiles"]) == row["stock_clip"]["tiles"],
            f"Clip, traversal, and ticker provenance disagree for {label}")
    player = state["player"]
    require(all(handoff["camera"][key] == player[key]
                for key in ("x", "y", "viewz", "angle", "pitch", "fixedcolormap", "extralight")),
            f"Wrong clip camera for {label}")
    core = handoff | {"suppressed": False, "tile_count": len(handoff["tiles"]),
                      "model_fragments": handoff["fragments"], "range_count": len(handoff["fragments"])}
    fragments = list(delivery.j.fragments(core, prefix.with_suffix(".clips.bin"), production=True))
    return core, fragments, digest(handoff_raw)


def plane_stages(delivery, serial, combined, scene, core, fragments, models, output):
    records = {}
    allocated, directory, directory_info = delivery.directory_stage(serial["directory"], scene, core, fragments,
                                                                    models, output, records, production=True)
    scene.commands, sweep = delivery.sweep_stage(serial["sweep"], scene, allocated, models, output, 16)
    model = None if models is None else models["ray-writer"]
    draws, rays, ray_info, writer, _, _ = delivery.combined_stage(combined, scene, model, output, records)
    captures = dict(zip(delivery.NAMES, (directory, sweep, rays, writer), strict=True))
    return draws, captures, directory_info, ray_info, records


def plane_case(study, delivery, state, post_pin, control, branch, handoffs, output, model_storage):
    core, fragments, handoff_pin = plane_ingress(delivery, handoffs, branch, state, post_pin)
    angles = delivery.p.opaque.Angles(delivery.p.SOURCE, delivery.Counter())
    scene = planes.scene_for(delivery, state, angles)
    scene.extralight = state["player"]["extralight"]
    fine = 1 << delivery.p.FINE_SHIFT
    low = scene.angle // fine
    domain = {"angle": [low * fine, (low + 64) * fine]}
    with planes.ray_domain(delivery, domain, FRAME, RAY_GAP_MAX) as yaw_band:
        serial, _ = delivery.preflight(None, verify_assets=True)
        split, combined = delivery.share_ray_writer(serial)
        draws, captures, directory_info, ray_info, records = plane_stages(
            delivery, serial, combined, scene, core, fragments, None, output)
        factors, _ = delivery.ray_results(scene, list(delivery.ray_input(scene)), captures["rays"].values, {})
        require(factors == delivery.p.projection_tensor(scene), "Stock plane rays differ from source fixed point")
        cpu_stages = {name: {"row_sha256": program.wire["row_sha256"], "ffn_rows": program.wire["ffn_rows"],
                             "positions": captures[name].positions, "publications": len(captures[name].values),
                             "terminal_f16_sha256": digest(captures[name].values.tobytes())}
                      for name, program in (serial | combined).items()}
        expected = {"frame": FRAME, "yaw_band": yaw_band, "ray_gap_max": RAY_GAP_MAX, "stages": cpu_stages}
        result = expected | {"clip_handoff_sha256": handoff_pin, "clip_cache_sha256": core["clip_cache_sha256"],
                             "linked_row_sha256": split.stats["row_sha256"],
                             "directory": directory_info, "rays": ray_info,
                             "ray_gap_max_observed": max(gap for gap, _ in factors)}
        save_json(output / "planes.cpu.draws.json", draws)
        if model_storage is None:
            return draws, result
        export_expected = expected | {"stages": {name: program.wire for name, program in serial.items()}}
        with patch.dict(planes.GAP_CAP, {FRAME: RAY_GAP_MAX}):
            config_path = planes.export(output, study, domain, FRAME, model_storage, expected=export_expected)
        config = read(config_path)
        prepared = delivery.prepare_production(*(config[key] for key in planes.MODEL_KEYS),
                                               prechecked=config["preflight"])
        physical = output / "planes"
        physical.mkdir()
        journal = output / "core.verified.json"
        save_json(journal, core)
        api = delivery.stock_api()
        started = perf_counter()
        with api.range_run.hardware_lock():
            stock_draws, device, directory_info, ray_info, records = plane_stages(
                delivery, prepared.serial, prepared.combined, scene, core, fragments, prepared.models, physical)
        elapsed = perf_counter() - started
    require(stock_draws == draws, "Stock plane draw descriptors differ from the CPU proof")
    for name, capture in device.items():
        require(capture.positions == captures[name].positions and np.array_equal(capture.values, captures[name].values),
                f"Stock plane {name} packets differ from the CPU proof")
    draw_file = physical / "planes.draws.json"
    save_json(draw_file, stock_draws)
    save_json(physical / "sweep.commands.json", scene.commands)
    for name, record in records.items():
        save_json(physical / name, record)
    stages = {name: capture.archive(physical / name) for name, capture in device.items()}
    stages["directory"].update(directory_info)
    stages["rays"].update(ray_info)
    report = {"clip_journal_sha256": digest(journal.read_bytes()), "clip_cache_sha256": core["clip_cache_sha256"],
              "draws_sha256": digest(draw_file.read_bytes()), "stages": stages, "wall_seconds": elapsed,
              "model_config_sha256": digest(config_path.read_bytes()),
              "plane_stage_positions": sum(stage["positions"] for stage in stages.values())}
    _, positions = planes.audit_publications(delivery, prepared.serial, prepared.combined, journal, physical, report)
    report["bus_sha256"] = {name: compare_bus(api, physical / name, control, charge)
                            for name, charge in positions.items()}
    save_json(physical / "planes.production.json", report)
    return stock_draws, result | {"stock": report}


def run(args):
    study = args.study.resolve(strict=True)
    bind_sources(study)
    import stock_screen

    wanted = set(args.role)
    if "planes" in wanted and args.handoffs is None:
        raise ValueError("The plane producer requires a verified clip handoff directory")
    model_storage = read(reference_tile() / "stock-tile.json")["model_storage"] if args.stock else None
    model = study.parent / "step3b/screen_layers/screen-v2.temporary.gguf"
    physical_screen = None
    prepared_screen = None
    if "screen" in wanted:
        if args.stock:
            physical_screen = stock_screen.prepare_production(model, Path(model_storage["original"]),
                                                              widget_path=model.with_suffix(".layout.json"))
            prepared_screen = physical_screen.assets, physical_screen.circuit
        else:
            assets = stock_screen.Assets(*stock_screen.s.ASSETS)
            prepared_screen = assets, stock_screen.s.build(assets)
    delivery = planes.load_delivery(study) if "planes" in wanted else None
    args.output.mkdir(parents=True, exist_ok=False)
    cases = {}
    for branch, state, widget, pin, control in carried_posts(args.continuation):
        output = args.output / branch
        output.mkdir()
        result = cases[branch] = {"poststate_sha256": pin, "extralight": state["player"]["extralight"]}
        if "screen" in wanted:
            draws, report = screen_case(stock_screen, prepared_screen, state, widget, control, output, physical_screen)
            result["screen"] = report | compare_draws(args.continuation, branch, pin, SCREEN_PATHS, draws)
        if "planes" in wanted:
            draws, report = plane_case(study, delivery, state, pin, control, branch, args.handoffs, output, model_storage)
            result["planes"] = report | compare_draws(args.continuation, branch, pin, planes.PLANE_PATHS, draws)
        save_json(output / "layers.verified.json", result)
        counts = {role: result[role]["draws_by_path"] for role in wanted}
        print(branch, counts, flush=True)
    save_json(args.output / "layers.verified.json", {
        "frame": FRAME, "runtime_revision": stock.REVISION, "gpu": GPU if args.stock else None,
        "stock_execution_verified": args.stock, "whole_frame_stock_verified": False, "cases": cases,
    })


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("study", "continuation", "output"):
        cli.add_argument(f"--{field}", type=Path, required=True)
    cli.add_argument("--handoffs", type=Path)
    cli.add_argument("--role", action="append", choices=("screen", "planes"), required=True)
    cli.add_argument("--stock", action="store_true")
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    run(cli.parse_args())
