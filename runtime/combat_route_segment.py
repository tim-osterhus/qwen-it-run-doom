"""Measure a continuing E1M4 route frame from its physical parent to indexed publication."""

import argparse
from contextlib import nullcontext
from pathlib import Path
import sys
from time import perf_counter_ns
from unittest.mock import patch

from runtime import combat_live_draw_stock, combat_publish_stock, combat_route_ancestry, combat_route_first_actor
from runtime import combat_route_live_render, combat_route_south_geometry
from runtime import interactive_player, interactive_ticker, navigation_native, stock_launcher
from runtime.stock_session import digest, encode, event, read, require, save_exact


HISTORY_SCHEMA = "e1m4-physical-render-text-route-v2"


def physical_release(directory, display):
    """Bind a combined acceptance to the actual world and measured frame envelope."""
    release = directory.parent
    proof = read(release / "release.verified.json")
    candidate = read(release / "release.candidate.json")
    simulation_path = directory / "stock.verified.json"
    simulation = read(simulation_path)
    player_path = directory / "player.stock.json"
    ticker = event((directory / "ticker-stock.bus.json").read_bytes(), "complete")
    render = read(release / "render/render.stock.json")
    sampler = Path(render["prefix"]).with_suffix(".json").read_bytes()
    complete, config = (event(sampler, name) for name in ("complete", "config"))
    text = config["parked_text"]["position"]
    if render["preceding_text_restored"]:
        text = combat_publish_stock.text_positions(event(sampler, "handoff"), config["parked_text"])
    charged = {"player": read(player_path)["charged_positions"], "ticker": ticker["charged_positions"],
               "sampling": complete["sampler_positions"], "sampler_text": text}
    planes = render.get("stock_planes")
    if planes:
        plane_dir = release / "render/south-planes"
        if planes.get("no_plane_spans"):
            require(planes["positions"] == {"plane_rays": 0, "plane_writer": 0}
                    and read(plane_dir / "draws.json") == [], "Empty plane stage emitted work")
        else:
            bus = (plane_dir / "ray-writer.bus.json").read_bytes()
            require(digest(bus) == planes["bus_sha256"]
                    and event(bus, "complete")["charged_positions"] == sum(planes["positions"].values()),
                    "South plane charges differ from their stock bus")
        charged.update(planes["positions"])
    geometry = render.get("stock_geometry")
    if geometry:
        geometry_buses = combat_route_south_geometry.bus_evidence(release / "render/south-geometry", geometry["stages"])
        require(geometry_buses == geometry["buses"], "South geometry bus bindings changed")
        geometry_positions = 0
        for binding in geometry_buses.values():
            bus = Path(binding["path"]).read_bytes()
            positions = event(bus, "complete")["charged_positions"]
            require(digest(bus) == binding["sha256"] and positions == binding["positions"],
                    "South geometry bus differs from its recorded position charge")
            geometry_positions += positions
        require(geometry_positions == sum(geometry["positions"].values()) and not charged.keys() & geometry["positions"].keys(),
                "South geometry has an incomplete position ledger")
        charged.update(geometry["positions"])
    indexed_ns = complete["publication_qpc"] * 10**9 // complete["qpc_frequency_hz"]
    budget = stock_launcher.FRAME_TARGET
    require(proof["schema"] == "e1m4-continuous-route-indexed-release-v1"
            and proof["frame"] == display and proof["runtime_revision"] == stock_launcher.REVISION
            and all(proof.get(key) == value for key, value in candidate.items())
            and proof["simulation_receipt_sha256"] == digest(simulation_path.read_bytes())
            and simulation["player_sha256"] == digest(player_path.read_bytes())
            and simulation["ticker_positions"] == charged["ticker"]
            and proof["poststate_sha256"] == simulation["poststate_sha256"]
            == digest((directory / "post-ticker.stock.json").read_bytes())
            and proof["render"] == render and proof["indexed_ns"] == render["indexed_ns"] == indexed_ns
            and complete["frame_sha256"] == render["indexed_sha256"] == digest(Path(render["indexed_path"]).read_bytes())
            and render["stores_sha256"] == digest(Path(render["stores_path"]).read_bytes())
            and proof["within_measured_envelope"] and proof["native_render"]["native_store_oracle_available"]
            and proof["native_render"]["exact_indexed_bytes"] == 4000
            and charged == proof["positions"] and all(type(value) is int and value >= 0 for value in charged.values())
            and complete["charged_positions"] + text == sum(charged.values())
            and 0 < sum(charged.values()) == proof["charged_positions"] <= budget["positions"]
            and 0 < proof["indexed_ns"] - proof["release_ns"] <= budget["seconds"] * 10**9,
            f"Display {display} has no accepted combined release inside the frame target")
    return proof


def bind_history(renderer, manifest, path):
    """Restore physical render labels whose accepted world is the simulation's parent."""
    history = read(path)
    frames = history["frames"]
    require(history["schema"] == HISTORY_SCHEMA
            and frames and [item["display"] for item in frames] == list(range(1021, manifest["display"]))
            and frames[-1]["ticker_publication_sha256"] == read(
                Path(manifest["parent"]) / "stock.verified.json")["poststate_sha256"],
            "Rendered text history belongs to a different physical route")
    overlay = renderer.overlay
    previous_world = stock_launcher.ANCHOR_PINS[stock_launcher.CARRY]
    previous_prefix = Path(renderer.prior[-1][1])
    previous_events = overlay.runtime.read_events(previous_prefix.with_suffix(".json"))
    for item in frames:
        display = item["display"]
        simulation = Path(item["simulation"])
        post, _, pin = combat_route_live_render.published_ticker(simulation, display, previous_world)
        require(pin == item["ticker_publication_sha256"]
                and item["simulation_receipt_sha256"] == digest((simulation / "stock.verified.json").read_bytes()),
                "Rendered history carries a different physical ticker node")
        prefix = Path(item["prefix"])
        report = read(prefix.parent / "render.stock.json")
        require(report["poststate_sha256"] in (pin, digest(encode(post)))
                and Path(report["prefix"]).resolve() == prefix.resolve() and report["preceding_text_restored"],
                "Rendered text node does not bind its physical world")
        if display > 1024:
            accepted = physical_release(simulation, display)
            require(accepted["render"] == report, "Rendered text node came from a different release")
        else:
            backfill = read(prefix.parent / "text-route.verified.json")
            require(backfill["stock_ticker_sha256"] == pin and backfill["predecessor_stock_ticker_sha256"] == previous_world
                    and backfill["rendered"] == report and backfill["native_render"]["native_store_oracle_available"],
                    "Rendered history lost its verified backfill")
            if display == 1024:
                require(physical_release(simulation, display)["render"]["indexed_sha256"] == report["indexed_sha256"],
                        "Backfilled text does not describe the measured opening frame")
        events = overlay.runtime.read_events(prefix.with_suffix(".json"))
        snapshot, snapshot_pin = overlay.text_carry(prefix, events)
        handoff = overlay.lazy.one(events, "handoff")
        parked = overlay.lazy.one(events, "config")["parked_text"]
        prior_snapshot, prior_pin = overlay.text_carry(previous_prefix, previous_events)
        launch = read(prefix.with_suffix(".launch.json"))
        indexed = digest(prefix.with_suffix(".indexed").read_bytes())
        label = f"frame {display} {indexed}".encode("ascii")
        require(snapshot and snapshot_pin == item["snapshot_sha256"] and bytes(handoff["visible_utf8"]) == label
                and indexed == report["indexed_sha256"] and prior_snapshot
                and launch["sha256"].get(str(prior_snapshot)) == prior_pin
                and parked == overlay.lazy.one(previous_events, "handoff")["text_after_result"],
                "A physical text snapshot or frame label changed")
        previous_world, previous_prefix, previous_events = pin, prefix, events
    return frames, [*renderer.prior, *[[item["display"], Path(item["prefix"])] for item in frames]]


def compare_restored_text(renderer, bound, previous, prefix, handoff, parked):
    overlay = renderer.overlay
    original_prefix = prefix.with_name("original")
    previous_events = overlay.runtime.read_events(previous.with_suffix(".json"))
    prior_state, prior_pin = overlay.text_carry(previous, previous_events)
    require(prior_state, "Untouched text control needs the verified predecessor snapshot")
    _, immutable, _, original = bound
    history = prefix.with_suffix(".history.txt")
    history_pin = digest(history.read_bytes())
    program = renderer.program
    pins = immutable | {str(program): renderer.program_sha256, str(history): history_pin, str(prior_state): prior_pin}
    label = bytes(handoff["visible_utf8"]).decode("ascii")
    original_state = original_prefix.with_suffix(".text-state.bin")
    with overlay.runtime.hardware_lock():
        overlay.stock.arm(original_prefix, (program, "--commit-frame", overlay.stock.RUNTIME, original, history,
                                            label, prior_state, original_state), pins)
    events = overlay.runtime.read_events(original_prefix.with_suffix(".json"))
    require(parked == overlay.lazy.one(events, "restored_previous")["parked_text"]
            and handoff == overlay.lazy.one(events, "handoff")
            and original_state.read_bytes() == prefix.with_suffix(".text-state.bin").read_bytes(),
            "Untouched Bonsai differs after restoring the verified text predecessor")
    return history_pin


def verify_text(renderer, manifest, frames, rendered, simulated, simulation_dir, *, previous=None):
    prefix = Path(rendered["prefix"])
    overlay, adapter = renderer.overlay, renderer.history
    events = overlay.runtime.read_events(prefix.with_suffix(".json"))
    handoff = overlay.lazy.one(events, "handoff")
    parked = overlay.lazy.one(events, "config")["parked_text"]
    snapshot, snapshot_pin = overlay.text_carry(prefix, events)
    require(rendered["preceding_text_restored"] and snapshot, "Missing continuing Bonsai text state")
    original = overlay.MODELS / "original.temporary.gguf"
    with (patch.multiple(overlay, PROBE=renderer.text_probe, bind_launch=adapter.bind_launch),
          patch.object(adapter, "probe", renderer.text_probe)):
        bound = overlay.bind_launch(overlay.CHECKPOINT, original)
        if previous is None:
            control = combat_publish_stock.check_text_control(overlay, adapter, bound, prefix, prefix.with_name("original"),
                                                               handoff, parked)
        else:
            control = compare_restored_text(renderer, bound, previous, prefix, handoff, parked)
    return [*frames, {"display": manifest["display"], "prefix": str(prefix), "snapshot_sha256": snapshot_pin,
                      "simulation": str(simulation_dir),
                      "simulation_receipt_sha256": digest((simulation_dir / "stock.verified.json").read_bytes()),
                      "ticker_publication_sha256": simulated["poststate_sha256"], "untouched_history_sha256": control,
                      "untouched_control": "restore-verified-predecessor" if previous is not None else "replay-full-history"}]


def load_research(study, archive):
    # Import the player and native comparator before the archived renderer's
    # standalone helpers, which share some unqualified module names.
    legacy, _ = interactive_player.load_research(study, archive, compiler=True)
    closure = interactive_ticker.research(study, archive)
    anchor, _ = stock_launcher.read_anchor(stock_launcher.ROOT)
    navigation_native._oracle(study)
    return legacy, closure, anchor


def measure(study, archive, manifest_path, state_reference, draw_reference, renderer_work, output, *,
            render_history=None, south_planes_manifest=None, south_geometry=None, extended_text=False, research=None):
    """Execute the candidate once, then verify its stores and timing against the route."""
    legacy, closure, anchor = research if research is not None else load_research(study, archive)
    output = output.resolve()
    renderer = combat_route_live_render.prepare(study, archive, renderer_work,
                                               south_planes_manifest=south_planes_manifest, south_geometry=south_geometry,
                                               extended_text=extended_text)
    output.mkdir(parents=True, exist_ok=False)
    candidate = output / "simulation"
    runner_pin = digest(Path(__file__).read_bytes())
    released = perf_counter_ns()
    manifest = read(manifest_path)
    if manifest["display"] > 1024:
        physical_release(Path(manifest["parent"]), manifest["display"] - 1)
    frames, history = bind_history(renderer, manifest, render_history) if render_history is not None else ([], None)
    measured = []

    def after_ticker(post, player_positions, ticker_positions):
        renderer_receipt = combat_route_live_render.publish(renderer, post, output / "render",
                                                           previous_frames=history,
                                                           opening_charge=player_positions + ticker_positions)
        measured.append((post["frame"], player_positions, ticker_positions, renderer_receipt))

    combat_route_first_actor.run_capped(legacy, closure, anchor, manifest_path, state_reference, study,
                                      candidate, after_ticker=after_ticker)
    (display, player_positions, ticker_positions, rendered), = measured
    now = perf_counter_ns()
    require(released <= rendered["indexed_ns"] <= now, "Indexed timestamp falls outside the monotonic frame clock")
    simulated = read(candidate / "stock.verified.json")
    require(simulated["stock_execution_verified"] and simulated["command"] == manifest["command"]
            and simulated["poststate_sha256"] == rendered["poststate_sha256"]
            and simulated["ticker_positions"] == ticker_positions > 0 and player_positions > 0,
            "Render does not descend from the measured physical ticker")
    indexed = Path(rendered["indexed_path"]).read_bytes()
    stores = Path(rendered["stores_path"]).read_bytes()
    require(digest(indexed) == rendered["indexed_sha256"] and digest(stores) == rendered["stores_sha256"],
            "Published frame artifacts differ from their hardware receipts")
    positions = {"player": player_positions, "ticker": ticker_positions, **rendered["positions"]}
    require(len(positions) == len(rendered["positions"]) + 2
            and all(type(value) is int and value >= 0 for value in positions.values())
            and sum(rendered["positions"].values()) > 0,
            "Incomplete or conflicting position ledger")
    seconds = (rendered["indexed_ns"] - released) * 1e-9
    budget = stock_launcher.FRAME_TARGET
    proof = {
        "schema": "e1m4-continuous-route-indexed-release-v1",
        "frame": display, "command": manifest["command"],
        "runtime": stock_launcher.RUNTIME, "runtime_revision": stock_launcher.REVISION, "gpu": "NVIDIA GeForce GTX 1080",
        "runner_sha256": runner_pin, "prepared_command": True,
        "predecessor_world_sha256": simulated["prior_physical_ticker_sha256"],
        "poststate_sha256": simulated["poststate_sha256"],
        "simulation_receipt_sha256": digest((candidate / "stock.verified.json").read_bytes()),
        "release_ns": released, "indexed_ns": rendered["indexed_ns"], "release_to_indexed_seconds": seconds,
        "positions": positions, "charged_positions": sum(positions.values()),
        "target": budget, "within_measured_envelope": sum(positions.values()) <= budget["positions"] and seconds <= budget["seconds"],
        "native_state": simulated["native_comparison"], "render": rendered,
    }
    save_exact(output / "release.candidate.json", encode(proof))
    native = read(draw_reference.with_name("verified.json"))
    require(native["schema"] == "e1m4-route-independent-native-draws-v1"
            and native["all_indexed_hashes_match_reference"]
            and native["trace_sha256"] == digest(draw_reference.read_bytes()),
            "Render comparison lost the independently bound PrBoom+ store trace")
    native_rows = next(rows for frame, rows in combat_route_ancestry.trace_blocks(draw_reference, display)
                       if frame == display)
    native_render = combat_route_live_render.compare_frame(display, indexed, stores, renderer.adapter.STORE, native_rows)
    require(native_render["native_store_oracle_available"], "No independent ordered store record for this display")
    proof.update(native_render=native_render, native_draw_trace_sha256=native["trace_sha256"])
    if rendered.get("stock_geometry"):
        proof["native_geometry"] = combat_route_south_geometry.compare_published(native_rows, rendered["stock_geometry"])
    if history is not None and proof["within_measured_envelope"]:
        frames = verify_text(renderer, manifest, frames, rendered, simulated, candidate, previous=Path(history[-1][1]))
        history_proof = encode({"schema": HISTORY_SCHEMA, "frames": frames})
        save_exact(output / "history.verified.json", history_proof)
        proof["text_history_sha256"] = digest(history_proof)
    save_exact(output / "release.verified.json", encode(proof))
    return proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "archive", "prepared", "state-reference", "draw-reference", "renderer-work", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--render-history", type=Path)
    parser.add_argument("--extended-text", action="store_true")
    parser.add_argument("--south-planes-manifest", type=Path)
    parser.add_argument("--south-geometry-posts", type=Path, nargs="+")
    parser.add_argument("--south-geometry-models", type=Path)
    parser.add_argument("--south-geometry-language", type=Path)
    args = parser.parse_args()
    if bool(args.south_geometry_posts) != bool(args.south_geometry_models):
        parser.error("South geometry requires both calibration posts and a model directory")
    if args.extended_text and args.render_history is None:
        parser.error("Extended text requires an accepted render history")
    research = load_research(args.study, args.archive)
    if args.south_geometry_posts:
        # The archived player and renderer use these local module names.
        # The player already holds its imports when we mount the renderer.
        for name in ("probe", "qualify", "verify"):
            sys.modules.pop(name, None)
    geometry = (
        combat_route_south_geometry.prepare(args.study, [read(path) for path in args.south_geometry_posts],
                                            args.south_geometry_models, shared=args.south_geometry_language)
        if args.south_geometry_posts else nullcontext()
    )
    with geometry as prepared:
        if prepared is not None:
            combat_live_draw_stock.arm(prepared)
        proof = measure(args.study, args.archive, args.prepared, args.state_reference, args.draw_reference,
                        args.renderer_work, args.output, render_history=args.render_history,
                        south_planes_manifest=args.south_planes_manifest, south_geometry=prepared,
                        extended_text=args.extended_text, research=research)
    print(f"Display {proof['frame']} used {proof['charged_positions']} positions in {proof['release_to_indexed_seconds']:.2f} s")
    require(proof["within_measured_envelope"], "Continuing route exceeded the 17,000-position or 90-second frame target")


if __name__ == "__main__":
    main()
