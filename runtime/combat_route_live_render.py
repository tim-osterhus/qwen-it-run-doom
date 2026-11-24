"""Render the opening E1M4 route from published stock ticker state."""

import argparse
from collections import Counter
from contextlib import nullcontext
from importlib import import_module
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter, perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

from runtime import combat_discharge_sampler_stock as sampler, combat_frame_handoff, combat_publish_stock
from runtime import combat_discharge_render as renderer, combat_route_ancestry as ancestry
from runtime import combat_route_hud
from runtime import combat_route_translucency as translucency
from runtime import combat_route_carry as route, combat_route_south_geometry, combat_route_south_planes, stock_launcher
from runtime.combat_discharge_stock import GPU
from runtime.combat_palette_stock import PageLookup
from runtime.stock_session import digest, encode, read, require, save_exact
from stock_draw.qualify import cpu_only, sample
from verify_evidence import store_order


FIRST = 1021
LAST = route.CANONICAL_TAIL.stop - 1
SCHEMA = "e1m4-route-render-cpu-v1"


def published_ticker(directory, frame, prior):
    """Bind the typed ticker output to its stock verification and route parent."""
    proof_path = directory / "stock.verified.json"
    proof = read(proof_path)
    command = route.canonical_command(frame)
    post_path = directory / "post-ticker.stock.json"
    post_pin = digest(post_path.read_bytes())
    require(proof["stock_execution_verified"] is True and proof["command"] == command
            and proof["poststate_sha256"] == post_pin
            and proof["ticker_sha256"] == digest((directory / "ticker.stock.json").read_bytes()),
            f"Missing verified physical ticker publication at display {frame}")
    if frame == FIRST:
        require(proof["runtime_revision"] == stock_launcher.REVISION
                and digest((directory / "pre.json").read_bytes()) == stock_launcher.ANCHOR_PINS[stock_launcher.CARRY],
                "The first physical route ticker has a different runtime or anchor")
    else:
        require(proof["prior_physical_ticker_sha256"] == prior, f"Wrong physical ticker parent at display {frame}")
    post = read(post_path)
    require(post["frame"] == post["epoch"] == frame and post["demo"]["command"] == stock_launcher.command_fields(command),
            f"Wrong display or command at the physical ticker output for {frame}")
    return post, proof, post_pin


def draw_inputs(draw, post, *, include_planes=True, hud_messages=None):
    """Build the current live descriptors with the route's screenblocks 11 widget."""
    require(FIRST <= post["frame"] == post["epoch"] <= LAST, f"Route renderer needs display {FIRST}–{LAST}")
    if hud_messages is None and post["tail_entry"].get("hud_message") is not None:
        hud_messages = combat_route_hud.pickup_messages(draw.adapter.bind_ingress()[0])
    state, widget = combat_route_hud.bind_state(post, read(renderer.WIDGET), hud_messages or {})
    frontend = import_module(draw.generate.__module__)
    plane_scope = nullcontext() if include_planes else patch.object(frontend.LayerRenderer, "draw_planes", lambda _: None)
    with plane_scope, combat_route_hud.draw_scope(frontend):
        result = renderer.source_draws(draw, state, widget)
    phases = draw.adapter.PHASES
    opaque = [row for row in result.runs if row["path"] not in phases]
    overlays = [row for row in result.runs if row["path"] in phases]
    require(result.runs == opaque + overlays, "Route draw phase order changed")
    translucency.marked_draws(result.runs)
    return state, opaque, overlays


def cpu_candidates(study, tickers, output):
    output.mkdir(parents=True)
    prior = stock_launcher.ANCHOR_PINS[stock_launcher.CARRY]
    reports = []
    draw = renderer.load_draw(study)
    catalog, atlas = draw.adapter.bind_ingress()
    hud_messages = combat_route_hud.pickup_messages(catalog)
    source_sampler = import_module("qualify_overlay_lazy")
    palette = None
    for frame, directory in enumerate(tickers, FIRST):
        post, proof, pin = published_ticker(directory, frame, prior)
        started = perf_counter()
        candidate = output / str(frame)
        candidate.mkdir()
        state, opaque, overlays = draw_inputs(draw, post, hud_messages=hud_messages)
        report = sample(draw.adapter, source_sampler, draw, catalog, atlas, opaque, overlays, state, candidate)
        draws = read(candidate / "sampler-input/draws.json")
        if translucency.marked_draws(draws):
            if palette is None:
                palette = PageLookup(study), translucency.palette_table(catalog)
            graph, table = palette

            def lookup(words):
                forward, reverse = (graph.packet(words, reverse=flag) for flag in (False, True))
                require(forward.tobytes() == reverse.tobytes(), "Route palette packet differs by accumulation order")
                return graph.decode(forward)

            indexed_path, stores_path = candidate / "full.indexed", candidate / "full.stores.bin"
            raw = stores_path.rename(candidate / "raw.stores.bin").read_bytes()
            indexed_path.rename(candidate / "raw.indexed")
            indexed, stores, blend = translucency.compose(lookup, table, raw, draws)
            save_exact(indexed_path, indexed)
            save_exact(stores_path, stores)
            report["sampler_positions"] = report["positions"]
            report["positions"] += blend["positions"]
            report["translucency"] = blend
        report |= {"frame": frame, "poststate_sha256": pin, "ticker_directory": str(directory),
                   "ticker_sha256": proof["ticker_sha256"],
                   "indexed_sha256": digest((candidate / "full.indexed").read_bytes()),
                   "stores_sha256": digest((candidate / "full.stores.bin").read_bytes()),
                   "descriptor_counts": dict(Counter(row["path"] for row in opaque + overlays)),
                   "parent_poststate_sha256": prior, "candidate_seconds": perf_counter() - started}
        save_exact(candidate / "candidate.json", encode(report))
        reports.append(report)
        prior = pin
        print(f"Display {frame}: emitted {report['indexed_sha256']} in {report['candidate_seconds']:.3f} s", flush=True)
    result = {"schema": SCHEMA, "frames": reports, "stock_renderer_execution_verified": False,
              "scope": "Live host draw generation and CPU stock-layout sampler from physical ticker publications"}
    save_exact(output / "candidate.json", encode(result))
    return result


def compare_frame(frame, indexed, raw_stores, store, native_rows):
    """Check all indexed bytes and every destination's ordered stores."""
    expected, = (bytes.fromhex(row[2]) for row in native_rows if row[:2] == ["RF_END", str(frame)])
    differences = sum(a != b for a, b in zip(indexed, expected, strict=True))
    require(len(indexed) == renderer.PIXELS and differences == 0,
            f"Display {frame} differs from PrBoom+ in {differences} pixels")
    expected_stores = [(int(row[1]), int(row[3]), int(row[4])) for row in native_rows if row[0] == "RF_W"]
    if not expected_stores:
        return {"exact_indexed_bytes": len(indexed), "native_store_oracle_available": False}
    actual_stores = list(store.iter_unpack(raw_stores))
    actual_order, expected_order = store_order(actual_stores), store_order(expected_stores)
    changed = [address for address in actual_order.keys() | expected_order.keys()
               if actual_order.get(address) != expected_order.get(address)]
    require(not changed, f"Display {frame} differs from PrBoom+ in store order or shades at {len(changed)} addresses")
    return {"exact_indexed_bytes": len(indexed), "exact_ordered_stores": len(actual_stores),
            "exact_store_addresses": len(actual_order), "native_store_oracle_available": True}


def comparison(output, trace, detailed, detail_pin, store):
    """Read source output only after the whole candidate sequence has been emitted."""
    candidate = read(output / "candidate.json")
    require(candidate["schema"] == SCHEMA, "Expected route rendering candidates")
    trace_pin = read(route.FIXTURE)["continuous_capture"]["logs"]["trace"]["sha256"]
    require(digest(trace.read_bytes()) == trace_pin, "Continuous PrBoom+ reference changed")
    require(digest(detailed.read_bytes()) == detail_pin, "Detailed PrBoom+ reference changed")
    last = candidate["frames"][-1]["frame"]
    plain = dict(ancestry.trace_blocks(trace, last))
    detail = dict(ancestry.trace_blocks(detailed, last))
    reports = []
    for report in candidate["frames"]:
        frame = report["frame"]
        stem = output / str(frame)
        indexed = (stem / "full.indexed").read_bytes()
        raw = (stem / "full.stores.bin").read_bytes()
        require(digest(indexed) == report["indexed_sha256"] and digest(raw) == report["stores_sha256"],
                f"Published render artifacts changed at display {frame}")
        rows = detail[frame]
        expected, = (bytes.fromhex(row[2]) for row in plain[frame] if row[:2] == ["RF_END", str(frame)])
        logged, = (bytes.fromhex(row[2]) for row in rows if row[:2] == ["RF_END", str(frame)])
        require(logged == expected, f"Detailed draw logging changed the PrBoom+ indexed image at display {frame}")
        verified = report | compare_frame(frame, indexed, raw, store, rows)
        require(verified["native_store_oracle_available"], f"Detailed PrBoom+ trace has no stores at display {frame}")
        reports.append(verified)
        save_exact(stem / "comparison.json", encode(verified))
        print(f"Display {frame}: verified {len(indexed)} indexed bytes and {verified['exact_ordered_stores']} stores", flush=True)
    result = candidate | {"continuous_trace_sha256": trace_pin, "detailed_trace_sha256": detail_pin, "frames": reports}
    save_exact(output / "comparison.json", encode(result))
    return result


def prepare(study, archive, work, *, south_planes_manifest=None, south_geometry=None, extended_text=False,
            palette_lookup=None):
    """Pin the stock sampler and build its indexed-only wrapper before command release."""
    draw = renderer.load_draw(study)
    overlay, history, _, prior = sampler.bind(study, archive)
    program = combat_frame_handoff.build(archive, work, extended=extended_text)
    text_probe = program if extended_text else history.probe
    text_limit = 192 if extended_text else history.history_limit
    with patch.multiple(overlay, PROBE=text_probe, bind_launch=history.bind_launch):
        binding = overlay.bind_launch(overlay.CHECKPOINT)
    south_planes = None if south_planes_manifest is None else combat_route_south_planes.prepare(study, south_planes_manifest)
    assets = draw.adapter.bind_ingress()
    hud_messages = combat_route_hud.pickup_messages(assets[0])
    table = None if palette_lookup is None else translucency.palette_table(assets[0])
    return SimpleNamespace(draw=draw, adapter=draw.adapter, assets=assets, hud_messages=hud_messages, overlay=overlay,
                           history=history, prior=prior, binding=binding, program=program,
                           program_sha256=digest(program.read_bytes()), south_planes=south_planes,
                           south_geometry=south_geometry, text_probe=text_probe, text_limit=text_limit,
                           palette_lookup=palette_lookup, palette_table=table)


def indexed_sample(prepared, staged, prefix, frame, opening_charge):
    overlay, program = prepared.overlay, prepared.program
    model, immutable, stamps, _ = prepared.binding
    require(all(overlay.identity(Path(path)) == stamp for path, stamp in stamps.items())
            and overlay.stock.digest(program) == prepared.program_sha256, "Prepared sampler inputs changed")
    ingress = staged / "ingress.bin"
    paths = (ingress, staged / "ingress.json", staged / "draws.json")
    pins = immutable | {str(program): prepared.program_sha256} | {
        str(path): overlay.stock.digest(path) for path in paths}
    with overlay.runtime.hardware_lock():
        started = perf_counter_ns()
        overlay.stock.arm(prefix, (program, "--run-indexed", overlay.stock.RUNTIME, model, ingress,
                                   prefix, opening_charge, 2, frame), pins)
        exited = perf_counter_ns()
    events = overlay.runtime.read_events(prefix.with_suffix(".json"))
    complete = overlay.lazy.one(events, "complete")
    parked = overlay.lazy.one(events, "config")["parked_text"]
    require(not any(row["event"] == "handoff" for row in events)
            and complete["charged_positions"] == opening_charge + complete["sampler_positions"]
            and f"using device CUDA0 ({GPU})".encode() in prefix.with_suffix(".stderr.log").read_bytes(),
            "Indexed sampler execution or position charge changed")
    published = complete["publication_qpc"] * 1_000_000_000 // complete["qpc_frequency_hz"]
    require(started <= published <= exited, "Indexed sampler published outside the physical launch")
    audit = overlay.audit(staged, prefix, events)
    return audit | {"publication_ns": published, "sampler_positions": complete["sampler_positions"],
                    "parked_text": parked}, parked["position"]


def geometry_draw_inputs(prepared, post, pin, output):
    """Produce and consume the geometry terminal banks for this sampler's draws."""
    frame = post["frame"]
    require(FIRST <= frame == post["epoch"] <= LAST, f"Route renderer needs display {FIRST}–{LAST}")
    state, widget = combat_route_hud.bind_state(post, read(renderer.WIDGET), prepared.hud_messages)
    target = output / "south-geometry"
    target.mkdir()
    positions, stages = {}, {"poststate_sha256": pin}
    south = combat_route_south_geometry
    geometry = south.produce(prepared.south_geometry, state, target, positions, stages)
    plane_scene = (None if prepared.south_planes is None else
                   combat_route_south_planes.input_scene(prepared.south_planes, state))
    frontend = import_module(prepared.draw.generate.__module__)
    with combat_route_hud.draw_scope(frontend):
        opaque, overlays = south.terminal_draws(prepared.draw, state, widget, geometry, plane_scene=plane_scene)
    scene, core, prefix, _, _, _, scales, *_ = geometry
    core_path = prefix.with_suffix(".verified.json")
    effects_path = target / "effects.json"
    effects = encode(south.geometry_effects(scene, core, scales))
    save_exact(effects_path, effects)
    buses = south.bus_evidence(target, stages)
    require(sum(row["positions"] for row in buses.values()) == sum(positions.values()),
            "Stock geometry charge differs from the contributing buses")
    report = {"frame": frame, "poststate_sha256": pin, "positions": positions, "buses": buses, "stages": stages,
              "core_path": str(core_path), "core_sha256": digest(core_path.read_bytes()),
              "effects_path": str(effects_path), "effects_sha256": digest(effects),
              "clip_snapshot_sha256": core["clip_cache_sha256"],
              "scope": "Stock BSP, projection, wall basis, endpoint depth and recurrent clip precede host draw scheduling"}
    return state, opaque, overlays, plane_scene, report


def publish_composite(prepared, staged, prefix, frame, opening_charge, previous_frames):
    """Resolve the indexed-only sampler before appending one frame label to carried text."""
    require(prepared.palette_lookup is not None and prepared.palette_table is not None,
            "Prepare a route translucency palette before releasing a marked frame")
    require(previous_frames, "A translucent route frame needs accepted preceding text")
    overlay = prepared.overlay
    previous = Path(previous_frames[-1][1]).resolve()
    require(previous.with_suffix(".text-state.bin").is_file(), "A translucent route frame needs its predecessor snapshot")
    history, _ = combat_publish_stock.bind_route_history(overlay, prepared.text_limit, previous_frames, frame, prefix)
    raw_prefix = prefix.with_name("raw")
    raw, parked_positions = indexed_sample(prepared, staged, raw_prefix, frame, opening_charge)
    remaining = stock_launcher.FRAME_TARGET["positions"] - opening_charge - raw["sampler_positions"] - parked_positions
    blend = translucency.publish(prepared.palette_lookup, prepared.palette_table, staged, raw_prefix, prefix, raw,
                                 position_cap=remaining)
    events, parked = combat_publish_stock.append_composite(
        overlay, prepared.binding, prepared.program, prefix, previous, prefix.with_suffix(".indexed"),
        frame=frame, history=history)
    _, snapshot = overlay.text_carry(prefix, events)
    require(snapshot, "The resolved route frame has no carried text snapshot")
    handoff = overlay.lazy.one(events, "handoff")
    positions = {"sampling": raw["sampler_positions"], "sampler_text": parked_positions,
                 "translucency": blend["positions"], "composite_text": combat_publish_stock.text_positions(handoff, parked)}
    require(opening_charge + sum(positions.values()) <= stock_launcher.FRAME_TARGET["positions"],
            "The resolved route frame exceeds its position target")
    return raw, blend, positions


def sampler_overlay_run(draw, lanes, frac):
    """Use linear addressing for tall patches entirely inside one wrap interval."""
    if draw["kind"] != "column" or draw["asset_kind"] != "P":
        return draw
    height = draw["texheight"]
    if not 128 < height <= 224:
        return draw
    start, y = draw["fraction"]
    if y or draw["step_y"]:
        return draw
    padded_length = (draw["length"] + lanes - 1) // lanes * lanes
    end = start + (padded_length - 1) * draw["step_x"]
    if 0 <= min(start, end) <= max(start, end) < height * frac:
        return draw | {"texheight": 0}
    return draw


def stage_sampler(adapter, opaque, overlays, state, staged, assets):
    pack = adapter.overlay_feeds

    def feed(atlas, translations, fill_source, draws):
        transport = [sampler_overlay_run(draw, adapter.q.LANES, adapter.q.FRAC) for draw in draws]
        return pack(atlas, translations, fill_source, transport)

    # Preserve the native descriptors and draw IDs in the journal and audit.
    with patch.object(adapter, "overlay_feeds", feed):
        return adapter.prepare(opaque, overlays, state, staged, bound_ingress=assets)


def publish(prepared, post, output, previous_frames=None, *, opening_charge=0, poststate_path=None):
    """Publish the current typed ticker state through the live stock sampler."""
    output = Path(output).resolve()
    output.mkdir(parents=True)
    started = perf_counter_ns()
    frame = post["frame"]
    if poststate_path is None:
        pin = digest(encode(post))
    else:
        raw = Path(poststate_path).read_bytes()
        require(json.loads(raw) == post, "Renderer world differs from the published ticker")
        pin = digest(raw)
    geometry_report = plane_report = plane_scene = None
    positions = {}
    if prepared.south_geometry is None:
        state, opaque, overlays = draw_inputs(prepared.draw, post, include_planes=prepared.south_planes is None,
                                             hud_messages=prepared.hud_messages)
    else:
        state, opaque, overlays, plane_scene, geometry_report = geometry_draw_inputs(prepared, post, pin, output)
        positions.update(geometry_report["positions"])
    if prepared.south_planes is not None:
        planes, plane_report = combat_route_south_planes.produce(
            prepared.south_planes, state, output / "south-planes", scene=plane_scene)
        opaque += planes
        positions.update(plane_report["positions"])
    opening_charge += sum(positions.values())
    catalog, atlas = prepared.assets
    atlas = prepared.draw.mount(catalog, atlas, opaque)
    staged, prefix = output / "sampler-input", output / "full"
    ingress = stage_sampler(prepared.adapter, opaque, overlays, state, staged, (catalog, atlas))
    overlay = prepared.overlay
    composite = None
    if translucency.marked_draws(ingress.draws):
        result, composite, charge = publish_composite(prepared, staged, prefix, frame, opening_charge, previous_frames)
        positions.update(charge)
    elif previous_frames is None:
        result, text = indexed_sample(prepared, staged, prefix, frame, opening_charge)
    else:
        def bind_history(*args):
            return combat_publish_stock.bind_route_history(overlay, prepared.text_limit, *args)

        with patch.multiple(overlay, PROBE=prepared.text_probe, bind_history=bind_history):
            result = overlay.run(staged, prefix, opening_charge, bound_launch=prepared.binding,
                                 frame_epoch=frame, previous_frames=previous_frames, persist_text=True)
        events = overlay.runtime.read_events(prefix.with_suffix(".json"))
        text = combat_publish_stock.text_positions(overlay.lazy.one(events, "handoff"),
                                                   overlay.lazy.one(events, "config")["parked_text"])
        require(result["prior_text_restored"], "Route publication did not restore the preceding text state")
    if composite is None:
        positions.update(sampling=result["sampler_positions"], sampler_text=text)
    indexed_ns = result["publication_ns"] if composite is None else composite["indexed_ns"]
    stock_planes_used = plane_report and not plane_report.get("no_plane_spans")
    indexed_path, stores_path = (prefix.with_suffix(ext) for ext in (".indexed", ".stores.bin"))
    report = {"frame": frame, "poststate_sha256": pin, "indexed_ns": indexed_ns,
              "positions": positions, "prefix": str(prefix), "indexed_path": str(indexed_path),
              "stores_path": str(stores_path),
              "indexed_sha256": result["frame_sha256"] if composite is None else composite["indexed_sha256"],
              "stores_sha256": result["ordered_stores_sha256"] if composite is None else composite["stores_sha256"],
              "ingress_sha256": ingress.receipt["ingress_sha256"], "render_seconds": (indexed_ns - started) * 1e-9,
              "physical_sampler_audit": result, "preceding_text_restored": previous_frames is not None,
              "scope": ("Live host geometry and draw generation with physical stock planes and indexed sampling"
                        if stock_planes_used else "Live host geometry and draw generation followed by physical stock indexed sampling")}
    if geometry_report is not None:
        report["stock_geometry"] = geometry_report
        scope = "Physical stock geometry with host wall materials, span closure, actor projection and overlay scheduling"
        report["scope"] = scope + (" followed by stock plane drawing and indexed sampling" if stock_planes_used else
                                  " followed by stock indexed sampling")
    if plane_report is not None:
        report["stock_planes"] = plane_report
    if composite is not None:
        report["translucency"] = composite
        report["scope"] += " followed by stock palette resolution"
    save_exact(output / "render.stock.json", encode(report))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    commands = parser.add_subparsers(dest="action", required=True)
    cpu = commands.add_parser("cpu")
    cpu.add_argument("tickers", type=Path, nargs="+", help="Consecutive physical ticker directories starting at 1021")
    compare = commands.add_parser("compare")
    compare.add_argument("--continuous", required=True, type=Path)
    compare.add_argument("--detailed", required=True, type=Path)
    compare.add_argument("--detailed-sha256", required=True)
    args = parser.parse_args()
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    platform.uname()
    sys.addaudithook(cpu_only)
    if args.action == "cpu":
        if len(args.tickers) > LAST - FIRST + 1:
            parser.error(f"Supply at most {LAST - FIRST + 1} consecutive physical ticker publications")
        cpu_candidates(args.study, [path.resolve(strict=True) for path in args.tickers], args.output)
    else:
        draw = renderer.load_draw(args.study)
        comparison(args.output, args.continuous, args.detailed, args.detailed_sha256, draw.adapter.STORE)


if __name__ == "__main__":
    main()
