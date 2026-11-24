"""Publish indexed discharge frames from independently retained stock draw stages."""

import argparse
from collections import defaultdict
from contextlib import nullcontext
from importlib import import_module
import json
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


def append_composite(overlay, bound, program, prefix, preceding, indexed, *, frame=sampler.LAST_TIC, history=None):
    events = overlay.runtime.read_events(preceding.with_suffix(".json"))
    snapshot, snapshot_pin = overlay.text_carry(preceding, events)
    require(snapshot is not None, "Missing previous stock text state")
    model, immutable, _, _ = bound
    predecessor_only = history is not None
    history = history if predecessor_only else prefix.with_name("full.history.txt")
    label = f"frame {frame} {digest(indexed.read_bytes())}"
    pins = immutable | {str(path): overlay.stock.digest(path) for path in (program, history, indexed)}
    pins[str(snapshot)] = snapshot_pin
    with overlay.runtime.hardware_lock():
        overlay.stock.arm(prefix, (program, "--commit-frame", overlay.stock.RUNTIME, model, history, label,
                                   snapshot, prefix.with_suffix(".text-state.bin")), pins)
    rows = overlay.runtime.read_events(prefix.with_suffix(".json"))
    parked = overlay.lazy.one(rows, "restored_previous")["parked_text"]
    handoff = overlay.lazy.one(rows, "handoff")
    require(parked == overlay.lazy.one(events, "handoff")["text_after_result"]
            and bytes(handoff["visible_utf8"]) == label.encode("ascii"), "Composite lost the preceding carry or final label")
    if not predecessor_only:
        save_exact(prefix.with_suffix(".history.txt"), history.read_bytes() + (label + "\n").encode("ascii"))
    return rows, parked


def bind_route_history(overlay, text_limit, previous_frames, frame_epoch, output):
    """Bind consecutive physical text labels from indexed samplers or resolved composites."""
    if not previous_frames:
        return None, {}
    epochs, prefixes = zip(*previous_frames, strict=True)
    require(list(epochs) == list(range(frame_epoch - len(epochs), frame_epoch))
            and epochs[0] > 0 and len(epochs) <= text_limit, "Preceding route labels must be consecutive and fit the text context")
    labels, pins = [], {}
    for epoch, previous in zip(epochs, prefixes, strict=True):
        prefix = Path(previous).resolve()
        pixels, events_path, composite = (prefix.with_suffix(ext) for ext in (".indexed", ".json", ".translucency.json"))
        indexed = pixels.read_bytes()
        events = overlay.runtime.read_events(events_path)
        image_pin = digest(indexed)
        label = f"frame {epoch} {image_pin}"
        if composite.is_file():
            raw = composite.read_bytes()
            report = json.loads(raw)
            frame_pin = report["indexed_sha256"]
            require(Path(report["prefix"]).resolve() == prefix, "Composite history has a different publication path")
            overlay.lazy.one(events, "restored_previous")
            pins[str(composite)] = digest(raw)
        else:
            frame_pin = overlay.lazy.one(events, "complete")["frame_sha256"]
        require(len(indexed) == overlay.q.FRAME_SIZE and frame_pin == image_pin
                and bytes(overlay.lazy.one(events, "handoff")["visible_utf8"]) == label.encode("ascii"),
                f"Preceding result does not bind frame {epoch}")
        labels.append(label)
        pins.update({str(pixels): image_pin, str(events_path): overlay.stock.digest(events_path)})
    history = output.with_suffix(".history.txt")
    raw = ("\n".join(labels) + "\n").encode("ascii")
    save_exact(history, raw)
    return history, pins | {str(history): digest(raw)}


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


def sample_raw_stores(overlay, history, bound, parent_frames, staged, prefix, program):
    model, immutable, stamps, _ = bound
    sources = [program, *(staged / name for name in ("ingress.bin", "ingress.json", "draws.json"))]
    require(all(overlay.identity(Path(path)) == stamp for path, stamp in stamps.items()), "Sampler inputs changed")
    pins = immutable | {str(path): overlay.stock.digest(path) for path in sources}
    with overlay.runtime.hardware_lock():
        overlay.stock.arm(prefix, (program, "--run-indexed", overlay.stock.RUNTIME, model, staged / "ingress.bin",
                                   prefix, 0, 2, sampler.LAST_TIC), pins)
    events = overlay.runtime.read_events(prefix.with_suffix(".json"))
    done = overlay.lazy.one(events, "complete")
    config = overlay.lazy.one(events, "config")
    require(done["parked_text_unchanged"] and not any(row["event"] == "handoff" for row in events)
            and done["charged_positions"] == done["sampler_positions"]
            and config["ingress_sha256"] == pins[str(staged / "ingress.bin")], "Raw sampler release differed")
    require(b"using device CUDA0 (NVIDIA GeForce GTX 1080)" in prefix.with_suffix(".stderr.log").read_bytes(),
            "Raw sampler missed the GTX 1080")
    overlay.audit(staged, prefix, events)
    history.bind_history(parent_frames, sampler.LAST_TIC, prefix)
    return {"sampler_positions": done["sampler_positions"], "prior_text_restored": False,
            "parked_text_positions": config["parked_text"]["position"]}


def publish_sample(overlay, history, bound, parent_frames, staged, name, marked, draws, *,
                   lookup=None, table=None, program=None, reference=None, libraries=None, single_text_handoff=False):
    """Sample current descriptors and return the final indexed publication timestamp."""
    prefix = name / "full"
    raw_only = bool(marked) and single_text_handoff
    if raw_only:
        raw = sample_raw_stores(overlay, history, bound, parent_frames, staged, prefix, program)
        positions = {"sampling": raw["sampler_positions"], "sampler_text": raw["parked_text_positions"]}
    else:
        with patch.multiple(overlay, PROBE=history.probe, bind_history=history.bind_history):
            raw = overlay.run(staged, prefix, 0, bound_launch=(*bound[:3], None), frame_epoch=sampler.LAST_TIC,
                              previous_frames=parent_frames, persist_text=True)
        raw_events = overlay.runtime.read_events(prefix.with_suffix(".json"))
        handoff = overlay.lazy.one(raw_events, "handoff")
        parked = overlay.lazy.one(raw_events, "config")["parked_text"]
        positions = {"sampling": raw["sampler_positions"], "sampler_text": text_positions(handoff, parked)}
    indexed = prefix.with_suffix(".indexed").read_bytes()
    stores = prefix.with_suffix(".stores.bin").read_bytes()
    indexed_path = name / "frame.indexed"

    def commit_pixels(image, ordered_stores):
        save_exact(indexed_path, image)
        save_exact(name / "frame.stores.bin", ordered_stores)
        return perf_counter_ns()

    if marked:
        require(lookup is not None and table is not None and program is not None, "Missing live palette inputs")
        graph, checkpoint = lookup
        palette = name / "palette"
        cap = sum(draw["length"] for i, draw in enumerate(draws, 1) if i in marked) * len(graph.stages)
        with stock_runs(graph, palette, position_cap=cap, checkpoint=checkpoint,
                        reference=reference, libraries=libraries) as invoke:
            indexed, stores, _ = invoke("composite", lambda call: composition(call, table, stores, marked))
            indexed_ns = commit_pixels(indexed, stores)
        positions["translucency"] = read(palette / "discharge.verified.json")["positions"]
    else:
        commit_pixels(indexed, stores)
        indexed_ns = raw["publication_ns"]
    image_pin, stores_pin = digest(indexed), digest(stores)
    final = name / "resolved" if marked else prefix
    if marked:
        events, parked = append_composite(overlay, bound, program, final, Path(parent_frames[-1][1]), indexed_path)
        handoff = overlay.lazy.one(events, "handoff")
        positions["composite_text"] = text_positions(handoff, parked)
    else:
        events = raw_events
    require(bytes(handoff["visible_utf8"]) == f"frame {sampler.LAST_TIC} {image_pin}".encode("ascii"),
            "Final history identifies different indexed pixels")
    _, snapshot = overlay.text_carry(final, events)
    require((raw["prior_text_restored"] or raw_only) and snapshot, "Missing restored stock text carry")
    return {"positions": positions, "indexed_sha256": image_pin, "stores_sha256": stores_pin,
            "indexed_artifact": "frame.indexed" if marked else "full.indexed",
            "text_snapshot_sha256": snapshot, "indexed_publication_ns": indexed_ns,
            "text_publication_ns": perf_counter_ns()}, handoff, parked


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
            table = sampler.read_tranmap(continuation / "terminal-ticker-render-link" / label) if marked else None
            frame, handoff, parked = publish_sample(
                overlay, history, bound, parent_frames, staged, name, marked, saved_draws,
                lookup=(graph, checkpoint) if marked else None, table=table, program=program)
            info.update(frame)
            info["draw_release_to_publication_seconds"] = (frame["text_publication_ns"] - started) * 1e-9
        require(sum(info["positions"].values()) <= stock_launcher.FRAME_TARGET["positions"]
                and info["draw_release_to_publication_seconds"] <= stock_launcher.FRAME_TARGET["seconds"],
                "Stock draw-publication experiment exceeded the frame envelope")
        info["text_control_history_sha256"] = check_text_control(overlay, history, bound, name / "full",
                                                                  name / "untouched", handoff, parked)
        indexed = (name / "frame.indexed").read_bytes()
        stores = (name / "frame.stores.bin").read_bytes()
        info["native"] = compare_native(continuation / "native-detailed" / label, sampler.LAST_TIC,
                                        indexed, stores, overlay.STORE)
    save_exact(output / ("publication.preflight.json" if preflight else "publication.verified.json"), encode(report))


def text_positions(handoff, parked):
    consumed = handoff["text_after_next"]["position"] - parked["position"]
    require(consumed == len(handoff["token_ids"]) + 1, "Text handoff position delta differs from transcript")
    # The stock restore also advances the prior snapshot's one pending token.
    return consumed + 1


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
