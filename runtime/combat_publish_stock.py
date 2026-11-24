"""Publish indexed discharge frames from independently retained stock draw stages."""

import argparse
from collections import defaultdict
from contextlib import nullcontext
from importlib import import_module
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

from runtime import combat_discharge_sampler_stock as sampler, combat_frame_handoff, stock_launcher
from runtime.combat_attack_tic import native_window
from runtime.combat_discharge_stock import stock_checkpoint, stock_runs
from runtime.combat_palette_stock import PageLookup, composition
from runtime.stock_session import digest, encode, read, require, save_exact


def pinned(path, pin):
    raw = path.read_bytes()
    require(digest(raw) == pin, f"Draw boundary changed at {path.name}")
    return read(path)


def draw_inputs(continuation, wall, label, ticker_source):
    name = f"{label}-1024"
    post_path = ticker_source / label / "post-ticker.stock.json"
    state = read(post_path)
    pin = digest(post_path.read_bytes())
    ticker = read(ticker_source / "ticker.verified.json")
    require(ticker["runtime_revision"] == stock_launcher.REVISION and ticker["stock_execution_verified"]
            and ticker["cases"][label]["poststate_sha256"] == pin, "Stock draw source lost its ticker publication")
    core = read(continuation / "projection-dispatch-clip-1024-v3/dispatch.verified.json")["cases"][name]
    worlds = continuation / "world-layer-1024"
    world = read(worlds / "world-layers.verified.json")["cases"][name]
    planes = continuation / "layers-planes-stock-t1024-v2"
    plane = read(planes / "layers.verified.json")["cases"][label]
    screens = continuation / "layers-screen-stock-t1024"
    screen = read(screens / "screen-draw-pins.verified.json")["cases"][label]
    wall_report = read(wall / "wall.verified.json")["cases"][label]
    require(all(row["poststate_sha256"] == pin for row in (world, plane, screen, wall_report, core)),
            "Draw producers do not share the same physical ticker")
    require(world["physical_clip_handoff_sha256"] == wall_report["clip_handoff_sha256"]
            == plane["planes"]["clip_handoff_sha256"] == core["stock_clip"]["handoff_sha256"],
            "Draw clip dependency changed")
    walls = read(wall / label / "wall.canonical.json")
    require(digest(encode(walls)) == wall_report["draws_sha256"], "Retained stock wall draws changed")
    flat_draws = pinned(planes / label / "planes/planes.draws.json", plane["planes"]["stock"]["draws_sha256"])
    overlays = pinned(worlds / name / "world-draws.json", world["draw_sha256"])
    layers = pinned(screens / label / "screen-layer.draws.json", screen["draws_sha256"])
    return state, walls + flat_draws, overlays + layers["weapon"] + layers["hud"] + layers["progress"], pin


def compare_native(native, frame, indexed, stores, store):
    frames, pin = native_window(native, frame)
    rows = frames[frame]
    published, = (row for row in rows if row[:2] == ["RF_END", str(frame)])
    require(indexed == bytes.fromhex(published[2]) and len(indexed) == 4000, "Stock indexed bytes differ from native")
    native_order, stock_order = defaultdict(list), defaultdict(list)
    reads = 0
    for row in rows:
        if row[0] == "RF_W":
            address, value, dependency = map(int, row[3:6])
            native_order[address].append((int(row[1]), value))
            reads += dependency >= 0
    for draw, address, value in store.iter_unpack(stores):
        stock_order[address].append((draw, value))
    require(native_order and native_order == stock_order, "Stock store order or shade differs from native")
    return {"trace_sha256": pin, "indexed_bytes": len(indexed), "writes": len(stores) // store.size,
            "dependent_writes": reads}


def append_composite(overlay, bound, program, prefix, preceding, indexed):
    events = overlay.runtime.read_events(preceding.with_suffix(".json"))
    snapshot, snapshot_pin = overlay.text_carry(preceding, events)
    require(snapshot is not None, "Missing previous stock text state")
    model, immutable, _, _ = bound
    history = prefix.with_name("full.history.txt")
    label = f"frame {sampler.LAST_TIC} {digest(indexed.read_bytes())}"
    pins = immutable | {str(path): overlay.stock.digest(path) for path in (program, history, indexed)}
    pins[str(snapshot)] = snapshot_pin
    with overlay.runtime.hardware_lock():
        overlay.stock.arm(prefix, (program, "--commit-frame", overlay.stock.RUNTIME, model, history, label,
                                   snapshot, prefix.with_suffix(".text-state.bin")), pins)
    rows = overlay.runtime.read_events(prefix.with_suffix(".json"))
    parked = overlay.lazy.one(rows, "restored_previous")["parked_text"]
    require(parked == overlay.lazy.one(events, "handoff")["text_after_result"], "Composite lost the preceding carry")
    save_exact(prefix.with_suffix(".history.txt"), history.read_bytes() + (label + "\n").encode("ascii"))
    return rows, parked


def check_text_control(overlay, history, bound, prefix, output, handoff, parked):
    _, immutable, _, original = bound
    previous = prefix.with_suffix(".history.txt")
    pins = immutable | {str(previous): overlay.stock.digest(previous)}
    with overlay.runtime.hardware_lock():
        overlay.stock.arm(output, (history.probe, "--reference", overlay.stock.RUNTIME, original,
                                   bytes(handoff["visible_utf8"]).decode("ascii"), previous), pins)
    events = overlay.runtime.read_events(output.with_suffix(".json"))
    require(parked == overlay.lazy.one(events, "history_reference")["parked_text"]
            and handoff == overlay.lazy.one(events, "handoff"), "Untouched Prism text control differs")
    return pins[str(previous)]


def run(study, archive, prior_sampler, continuation, wall, output, *, preflight=False, ticker_source=None):
    overlay, history, original, previous = sampler.bind(study, archive)
    adapter = import_module("adapter")
    atlas = adapter.bind_ingress()
    ticker_source = ticker_source or continuation / "ticker/1024-callback-ports"
    output.mkdir(parents=True, exist_ok=False)
    report = {"schema": "qwen-it-run-doom.stock-discharge-draw-publication.v1", "runtime_revision": stock_launcher.REVISION,
              "scope": "Release of retained stock draw streams through final indexed and text publication",
              "whole_frame_stock_verified": False, "cases": {}}
    if not preflight:
        with patch.multiple(overlay, PROBE=history.probe, bind_history=history.bind_history,
                            bind_launch=history.bind_launch):
            bound = overlay.bind_launch(overlay.CHECKPOINT, original)
        graph = PageLookup(study)
        program = combat_frame_handoff.build(archive, output / "transport")
    for label, branch in (("attack", "straight"), ("yaw-attack", "yaw-minus-19")):
        name = output / label
        name.mkdir()
        with (stock_checkpoint(graph) if not preflight and label == "yaw-attack" else nullcontext()) as checkpoint:
            started = perf_counter_ns()
            staged, saved_draws, marked, info = prepare(continuation, wall, name, adapter, atlas, label, ticker_source)
            report["cases"][label] = info
            if preflight:
                prior = prior_sampler / f"{branch}-1024/sampler.verified.json"
                require(info["ingress_sha256"] == read(prior)["ingress_sha256"],
                        "Stock draw package differs from verified sampler ingress")
                continue
            parent_frames = [*previous, *[[tic, str(prior_sampler / f"{branch}-{tic}/full")]
                                        for tic in range(sampler.FIRST_TIC, sampler.LAST_TIC)]]
            prefix = name / "full"
            with patch.multiple(overlay, PROBE=history.probe, bind_history=history.bind_history):
                raw = overlay.run(staged, prefix, 0, bound_launch=(*bound[:3], None), frame_epoch=sampler.LAST_TIC,
                                  previous_frames=parent_frames, persist_text=True)
            indexed = prefix.with_suffix(".indexed").read_bytes()
            stores = prefix.with_suffix(".stores.bin").read_bytes()
            raw_events = overlay.runtime.read_events(prefix.with_suffix(".json"))
            raw_handoff = overlay.lazy.one(raw_events, "handoff")
            info["positions"]["sampling"] = raw["sampler_positions"]
            info["positions"]["sampler_text"] = text_positions(raw_handoff)
            if marked:
                require(checkpoint is not None, "Missing prepared palette checkpoint")
                table = sampler.read_tranmap(continuation / "terminal-ticker-render-link" / label)
                palette = name / "palette"
                cap = sum(draw["length"] for i, draw in enumerate(saved_draws, 1) if i in marked) * len(graph.stages)
                with stock_runs(graph, palette, position_cap=cap, checkpoint=checkpoint) as invoke:
                    indexed, stores, _ = invoke("composite", lambda call: composition(call, table, stores, marked))
                info["positions"]["translucency"] = read(palette / "discharge.verified.json")["positions"]
            indexed_path = name / "frame.indexed"
            save_exact(indexed_path, indexed)
            save_exact(name / "frame.stores.bin", stores)
            info["indexed_sha256"], info["stores_sha256"] = digest(indexed), digest(stores)
            final = name / "resolved" if marked else prefix
            if marked:
                events, parked = append_composite(overlay, bound, program, final, Path(parent_frames[-1][1]), indexed_path)
            else:
                events, parked = raw_events, overlay.lazy.one(raw_events, "config")["parked_text"]
            handoff = overlay.lazy.one(events, "handoff")
            require(bytes(handoff["visible_utf8"]) == f"frame {sampler.LAST_TIC} {info['indexed_sha256']}".encode("ascii"),
                    "Final history identifies different indexed pixels")
            if marked:
                info["positions"]["composite_text"] = text_positions(handoff)
            _, info["text_snapshot_sha256"] = overlay.text_carry(final, events)
            require(raw["prior_text_restored"] and info["text_snapshot_sha256"], "Missing restored stock text carry")
            info["draw_release_to_publication_seconds"] = (perf_counter_ns() - started) * 1e-9
        require(sum(info["positions"].values()) <= stock_launcher.FRAME_TARGET["positions"]
                and info["draw_release_to_publication_seconds"] <= stock_launcher.FRAME_TARGET["seconds"],
                "Stock draw-publication experiment exceeded the frame envelope")
        info["text_control_history_sha256"] = check_text_control(overlay, history, bound, prefix,
                                                                  name / "untouched", handoff, parked)
        info["native"] = compare_native(continuation / "native-detailed" / label, sampler.LAST_TIC,
                                        indexed, stores, overlay.STORE)
    save_exact(output / ("publication.preflight.json" if preflight else "publication.verified.json"), encode(report))


def text_positions(handoff):
    # The last label token is consumed by the next-token probe in the same process.
    return len(handoff["token_ids"])


def prepare(continuation, wall, name, adapter, atlas, label, ticker_source):
    state, opaque, overlays, pin = draw_inputs(continuation, wall, label, ticker_source)
    path = name / "sampler-input"
    staged = adapter.prepare(opaque, overlays, state, path, bound_ingress=atlas)
    saved_draws = read(path / "draws.json")
    marked = {i for i, draw in enumerate(saved_draws, 1) if draw.get("translucent")}
    info = {"poststate_sha256": pin, "positions": {}, "ingress_sha256": staged.receipt["ingress_sha256"],
            "draws_sha256": digest((path / "draws.json").read_bytes()), "draws": len(saved_draws),
            "translucent_draws": len(marked)}
    return path, saved_draws, marked, info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("study", "archive", "prior_sampler", "continuation", "wall", "output"):
        parser.add_argument(f"--{key.replace('_', '-')}", type=Path, required=True)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--ticker-source", type=Path, help="Require this stock ticker before consuming its retained draw products")
    args = parser.parse_args()
    run(*(getattr(args, key).resolve() for key in ("study", "archive", "prior_sampler", "continuation", "wall", "output")),
        preflight=args.preflight, ticker_source=args.ticker_source)
