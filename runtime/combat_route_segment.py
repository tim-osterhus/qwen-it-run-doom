"""Measure a continuing E1M4 route frame from its physical parent to indexed publication."""

import argparse
from contextlib import nullcontext
from hashlib import file_digest
import json
import os
from pathlib import Path
import sys
from time import perf_counter_ns
from unittest.mock import patch

from runtime import combat_live_draw_stock, combat_publish_stock, combat_route_ancestry, combat_route_first_actor
from runtime import combat_route_live_render, combat_route_south_geometry, combat_route_spos_transport
from runtime import combat_route_late_shot_transport
from runtime import combat_route_translucency as translucency
from runtime import interactive_player, interactive_ticker, navigation_native, stock_launcher
from runtime.combat_discharge_sampler_stock import TRANMAP_SHA
from runtime.combat_discharge_stock import stock_checkpoint
from runtime.combat_palette_stock import PageLookup, STAGES as PALETTE_STAGES
from runtime.stock_session import digest, encode, event, feedback_complete, read, require, save_exact
from verify_evidence import pinned


HISTORY_SCHEMA = "e1m4-physical-render-text-route-v2"
ARCHIVE_SCHEMA = "qwen-it-run-doom.stock-text-solid-archive-v1"


def snapshot_identity(path, events):
    file = path.stat()
    return [file.st_dev, file.st_ino, file.st_size, file.st_mtime_ns, file.st_ctime_ns, digest(encode(events))]


def archived_text(snapshot, marker, carry, cache):
    catalog_path = Path(marker["catalog"])
    catalog_bytes = pinned(catalog_path, marker["catalog_sha256"])
    catalog = json.loads(catalog_bytes)
    archive = Path(catalog["archive"])
    require(catalog["schema"] == ARCHIVE_SCHEMA and catalog["independently_restored"] is True and archive.is_file(),
            "Historical Bonsai snapshot lost its verified archive")
    stamp = snapshot_identity(archive, catalog)
    key = ("text-archive", archive)
    if cache.get(key) != stamp:
        with archive.open("rb") as stream:
            pin = file_digest(stream, "sha256").hexdigest()
        require(stamp == snapshot_identity(archive, catalog) and pin == catalog["archive_sha256"]
                and stamp[2] == catalog["archive_bytes"], "Historical Bonsai archive changed")
        cache[key] = stamp
    row, = (row for row in catalog["snapshots"] if row["member"] == marker["member"] and Path(row["original"]) == snapshot)
    require(row["snapshot_sha256"] == carry["snapshot_sha256"] and row["bytes"] == carry["bytes"],
            "Archived Bonsai snapshot differs from its physical publication")
    return snapshot, row["snapshot_sha256"], None


def audited_player_positions(directory, display, player):
    """Reconstruct the physical charge for explicit player continuations."""
    slide = player.get("slide")
    use = player.get("use_receipt_sha256")
    require(display not in combat_route_first_actor.SLIDE_DISPLAYS or slide is not None, "Missing physical player slide receipt")
    require((display == combat_route_first_actor.DOOR_DISPLAY) == (use is not None), "Missing or misplaced physical Use receipt")
    if slide is None and use is None:
        return player["charged_positions"]
    prefix = pinned(directory / f"player-{display}.json", player["prefix_receipt_sha256"])
    prefix_positions = event(prefix, "text_after_tic")["charged_positions"]
    require(prefix_positions == event(prefix, "complete")["total_positions"] == player["prefix_charged_positions"],
            "Player prefix charge differs from the stock log")
    if use is not None:
        path = directory / "use.stock.json"
        pinned(path, use)
        receipt = read(path)
        artifacts = receipt["artifacts_sha256"]
        require(receipt["schema"] == "e1m4-live-use-stock-v1" and receipt["stock_execution_verified"]
                and receipt["runtime_revision"] == stock_launcher.REVISION
                and set(artifacts) == {"use-stock.bus.json", "use-stock.f16.bin", "use-post.stock.json",
                                       "use-journal.stock.json", "use-ports.stock.json"},
                "Physical Use receipt or artifact set differs")
        for name, pin in artifacts.items():
            pinned(directory / name, pin)
        complete = feedback_complete((directory / "use-stock.bus.json").read_bytes())
        charge = complete["charged_positions"]
        require(type(charge) is int and charge > 0 and charge == receipt["charged_positions"] and complete["parked_text_unchanged"]
                and prefix_positions + charge == player["charged_positions"]
                and receipt["input_state_sha256"] == player["source_state_sha256"] == digest((directory / "pre.json").read_bytes())
                and receipt["post_use_state_sha256"] == player["movement_ingress_sha256"] == artifacts["use-post.stock.json"],
                "Use charge or bound pre-XY state differs from its stock artifacts")
        return prefix_positions + charge
    require(slide["receipt"] == "player-slide.stock.json", "Unexpected player slide receipt path")
    receipt_path = directory / slide["receipt"]
    pinned(receipt_path, slide["receipt_sha256"])
    receipt = read(receipt_path)
    require(receipt["schema"] == "e1m4-live-player-wall-slide-stock-v1" and receipt["stock_execution_verified"]
            and receipt["runtime_revision"] == stock_launcher.REVISION and receipt["bus"] == "slide-stock.bus.json"
            and receipt["snapshot"] == "slide-stock.f16.bin" and receipt["calls"] == "slide-ports.stock.json"
            and receipt["journal"] == "slide-journal.stock.json", "Unexpected slide receipt or artifact path")
    bus = pinned(directory / receipt["bus"], receipt["bus_sha256"])
    pinned(directory / receipt["snapshot"], receipt["snapshot_sha256"])
    pinned(directory / receipt["calls"], receipt["calls_sha256"])
    pinned(directory / receipt["journal"], receipt["journal_sha256"])
    complete = feedback_complete(bus)
    positions = complete["charged_positions"]
    require(type(positions) is int and positions > 0
            and complete["parked_text_unchanged"]
            and positions == receipt["charged_positions"] == slide["charged_positions"]
            and prefix_positions + positions == player["charged_positions"],
            "Slide charge differs from the stock bus")
    require(player["prefix_row"] == f"player-{display}.mv_commit.kv.f16.bin"
            and player["physical_kv_row"] == "player-slide.kv.f16.bin"
            and receipt["physical_kv_row_sha256"] == player["physical_kv_row_sha256"]
            and receipt["prefix_row_sha256"] == player["prefix_row_sha256"]
            and receipt["input_state_sha256"] == player["source_state_sha256"] == digest((directory / "pre.json").read_bytes())
            and receipt["post_player_state_sha256"] == player["post_player_state_sha256"]
            == digest((directory / "post-player.stock.json").read_bytes()), "Slide receipt does not bind the live player cut")
    pinned(directory / player["prefix_row"], player["prefix_row_sha256"])
    pinned(directory / player["physical_kv_row"], player["physical_kv_row_sha256"])
    return prefix_positions + positions


def audited_composite(directory, display, render, sampler, complete, raw_ns):
    """Bind a resolved release to its indexed-only sampler, stock palette and final text append."""
    directory = directory.resolve()
    final = directory / "full"
    raw = directory / "raw"
    blend = render["translucency"]
    staged = directory / "sampler-input"
    draws_bytes = (staged / "draws.json").read_bytes()
    draws = json.loads(draws_bytes)
    marked = translucency.marked_draws(draws)
    count = sum(draws[key - 1]["length"] for key in marked)
    sampler_events = [json.loads(line)["event"] for line in sampler.splitlines() if line.startswith(b"{")]
    raw_launch = read(raw.with_suffix(".launch.json"))["argv"]
    raw_args = raw_launch[raw_launch.index("--run-indexed") + 1:] if "--run-indexed" in raw_launch else []
    require(blend == read(final.with_suffix(".translucency.json")) and render["preceding_text_restored"]
            and Path(render["prefix"]) == Path(blend["prefix"]) == final
            and Path(render["indexed_path"]) == final.with_suffix(".indexed")
            and Path(render["stores_path"]) == final.with_suffix(".stores.bin")
            and Path(blend["raw_prefix"]) == raw and "handoff" not in sampler_events
            and len(raw_args) == 7 and raw_args[2:4] == [str(staged / "ingress.bin"), str(raw)]
            and raw_args[-3:] == [str(complete["charged_positions"] - complete["sampler_positions"]), "2", str(display)]
            and "text_carry" not in sampler_events and complete["parked_text_unchanged"] is True
            and complete["frame_sha256"] == blend["raw_indexed_sha256"] == digest(raw.with_suffix(".indexed").read_bytes())
            and blend["raw_stores_sha256"] == render["physical_sampler_audit"]["ordered_stores_sha256"]
            == digest(raw.with_suffix(".stores.bin").read_bytes())
            and blend["draws_sha256"] == digest(draws_bytes) == read(staged / "ingress.json")["draws_sha256"]
            and marked and blend["marked_draws"] == sorted(marked)
            and sum(blend["dependency_waves"]) == blend["marked_writes"] == count
            and blend["lookup_calls"] + blend["cache_hits"] == count
            and blend["raw_indexed_ns"] == raw_ns <= blend["indexed_ns"]
            and blend["tranmap_sha256"] == TRANMAP_SHA
            and blend["indexed_sha256"] == render["indexed_sha256"] and blend["stores_sha256"] == render["stores_sha256"],
            "Resolved route frame does not bind its indexed-only sampler")
    palette_dir = directory / "palette"
    palette_receipt = palette_dir / "discharge.verified.json"
    require(Path(blend["palette_receipt"]) == palette_receipt, "Invalid route palette receipt path")
    audit = pinned(palette_receipt, blend["palette_receipt_sha256"])
    audit = json.loads(audit)
    bus = pinned(palette_dir / "discharge.bus.json", blend["palette_bus_sha256"])
    require(audit["stock_execution_verified"] is True and audit["runtime_revision"] == stock_launcher.REVISION
            and audit["stock_bus_receipt_sha256"] == blend["palette_bus_sha256"]
            and audit["invocations"] == blend["lookup_calls"]
            and feedback_complete(bus)["charged_positions"] == audit["positions"] == blend["positions"]
            == blend["lookup_calls"] * len(PALETTE_STAGES), "Resolved route palette position charge differs")
    text = final.with_suffix(".json").read_bytes()
    parked = event(text, "restored_previous")["parked_text"]
    handoff = event(text, "handoff")
    carry = event(text, "text_carry")
    history_path = final.with_suffix(".history.txt")
    history = history_path.read_bytes()
    labels = history.splitlines()
    label = f"frame {display} {blend['indexed_sha256']}"
    launch = read(final.with_suffix(".launch.json"))
    commit_args = launch["argv"][launch["argv"].index("--commit-frame") + 1:] if "--commit-frame" in launch["argv"] else []
    require(len(commit_args) == 6 and commit_args[2:4] == [str(history_path), label]
            and launch["sha256"].get(commit_args[4]) and commit_args[5] == str(final.with_suffix(".text-state.bin"))
            and launch["sha256"].get(str(history_path)) == digest(history)
            and launch["sha256"].get(str(final.with_suffix(".indexed"))) == blend["indexed_sha256"]
            and labels and labels[-1].startswith(f"frame {display - 1} ".encode("ascii"))
            and label.encode("ascii") not in labels and bytes(handoff["visible_utf8"]) == label.encode("ascii")
            and handoff["index"] == len(labels) and carry["pending_token"] == handoff["token_ids"][-1]
            and carry["bytes"] == final.with_suffix(".text-state.bin").stat().st_size,
            "Resolved route text append differs from the final indexed label")
    return blend["indexed_ns"], {"translucency": blend["positions"],
                                 "composite_text": combat_publish_stock.text_positions(handoff, parked)}


def physical_release(directory, display):
    """Bind a combined acceptance to the actual world and measured frame envelope."""
    release = directory.parent
    proof = read(release / "release.verified.json")
    candidate = read(release / "release.candidate.json")
    simulation_path = directory / "stock.verified.json"
    simulation = read(simulation_path)
    player_path = directory / "player.stock.json"
    ticker_bytes = (directory / "ticker-stock.bus.json").read_bytes()
    ticker = feedback_complete(ticker_bytes)
    if "ticker_bus_sha256" in simulation:
        require(digest(ticker_bytes) == simulation["ticker_bus_sha256"], "Physical ticker bus receipt changed")
    companion = (combat_route_spos_transport.audited_charge(directory, display, simulation)
                 + combat_route_late_shot_transport.audited_charge(directory, display, simulation))
    if "post_weapon_sha256" in simulation:
        pinned(directory / "post-weapon.stock.json", simulation["post_weapon_sha256"])
    require(ticker["charged_positions"] == simulation.get("ticker_base_positions", simulation["ticker_positions"]),
            "Base ticker charge differs from its feedback bus")
    render = read(release / "render/render.stock.json")
    composite = render.get("translucency")
    sampler_prefix = (release / "render/raw") if composite else Path(render["prefix"])
    sampler = sampler_prefix.with_suffix(".json").read_bytes()
    complete, config = (event(sampler, name) for name in ("complete", "config"))
    text = config["parked_text"]["position"]
    if render["preceding_text_restored"] and not composite:
        text = combat_publish_stock.text_positions(event(sampler, "handoff"), config["parked_text"])
    charged = {"player": audited_player_positions(directory, display, read(player_path)),
               "ticker": ticker["charged_positions"] + companion,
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
    later = {}
    if composite:
        require(proof["release_ns"] <= indexed_ns, "Raw indexed sampler precedes the route command release")
        indexed_ns, later = audited_composite(release / "render", display, render, sampler, complete, indexed_ns)
        charged.update(later)
    else:
        require(complete["frame_sha256"] == render["indexed_sha256"], "Indexed sampler hash differs")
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
            and render["indexed_sha256"] == digest(Path(render["indexed_path"]).read_bytes())
            and render["stores_sha256"] == digest(Path(render["stores_path"]).read_bytes())
            and proof["within_measured_envelope"] and proof["native_render"]["native_store_oracle_available"]
            and proof["native_render"]["exact_indexed_bytes"] == 4000
            and charged == proof["positions"] and all(type(value) is int and value >= 0 for value in charged.values())
            and complete["charged_positions"] + text + sum(later.values()) == sum(charged.values())
            and 0 < sum(charged.values()) == proof["charged_positions"] <= budget["positions"]
            and 0 < proof["indexed_ns"] - proof["release_ns"] <= budget["seconds"] * 10**9
            and proof["release_to_indexed_seconds"] == (proof["indexed_ns"] - proof["release_ns"]) * 1e-9,
            f"Display {display} has no accepted combined release inside the frame target")
    return proof


def bind_history(renderer, manifest, path, snapshot_cache=None):
    """Restore physical render labels whose accepted world is the simulation's parent."""
    raw = path.read_bytes()
    history = json.loads(raw)
    frames = history["frames"]
    require(history["schema"] == HISTORY_SCHEMA
            and frames and [item["display"] for item in frames] == list(range(1021, manifest["display"]))
            and frames[-1]["ticker_publication_sha256"] == read(
                Path(manifest["parent"]) / "stock.verified.json")["poststate_sha256"],
            "Rendered text history belongs to a different physical route")
    overlay = renderer.overlay
    parent_release = Path(manifest["parent"]).parent / "release.verified.json"
    trusted = parent_release.is_file() and read(parent_release).get("text_history_sha256") == digest(raw)
    archive_cache = snapshot_cache if snapshot_cache is not None else {}

    def verified_snapshot(prefix, events, identity=None, *, historical=False):
        snapshot = prefix.with_suffix(".text-state.bin")
        if not snapshot.is_file():
            marker = snapshot.with_suffix(".archive.json")
            if historical and trusted and marker.is_file():
                return archived_text(snapshot, read(marker), overlay.lazy.one(events, "text_carry"), archive_cache)
            return (*overlay.text_carry(prefix, events), None)
        stamp = snapshot_identity(snapshot, events)
        cached = None if snapshot_cache is None else snapshot_cache.get(snapshot)
        if cached is not None and cached[0] == stamp:
            return (*cached[1], stamp)
        if trusted and identity == stamp:
            carry = overlay.lazy.one(events, "text_carry")
            require(carry["bytes"] == stamp[2], "Sealed historical snapshot length differs")
            verified = snapshot, carry["snapshot_sha256"]
        else:
            verified = overlay.text_carry(prefix, events)
            require(snapshot_identity(snapshot, events) == stamp, "Text snapshot changed while checking route history")
        if snapshot_cache is not None:
            snapshot_cache[snapshot] = stamp, verified
        return (*verified, stamp)

    previous_world = stock_launcher.ANCHOR_PINS[stock_launcher.CARRY]
    previous_prefix = Path(renderer.prior[-1][1])
    previous_events = overlay.runtime.read_events(previous_prefix.with_suffix(".json"))
    prior_snapshot, prior_pin, _ = verified_snapshot(previous_prefix, previous_events)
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
        snapshot, snapshot_pin, identity = verified_snapshot(prefix, events, item.get("snapshot_identity"),
                                                              historical=display < manifest["display"] - 1)
        handoff = overlay.lazy.one(events, "handoff")
        parked = overlay.lazy.one(events, "restored_previous" if report.get("translucency") else "config")["parked_text"]
        launch = read(prefix.with_suffix(".launch.json"))
        indexed = digest(prefix.with_suffix(".indexed").read_bytes())
        label = f"frame {display} {indexed}".encode("ascii")
        require(snapshot and snapshot_pin == item["snapshot_sha256"] and bytes(handoff["visible_utf8"]) == label
                and indexed == report["indexed_sha256"] and prior_snapshot
                and launch["sha256"].get(str(prior_snapshot)) == prior_pin
                and parked == overlay.lazy.one(previous_events, "handoff")["text_after_result"],
                "A physical text snapshot or frame label changed")
        previous_world, previous_events = pin, events
        prior_snapshot, prior_pin = snapshot, snapshot_pin
        item["snapshot_identity"] = identity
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
    snapshot = prefix.with_suffix(".text-state.bin")
    require(parked == overlay.lazy.one(events, "restored_previous")["parked_text"]
            and handoff == overlay.lazy.one(events, "handoff")
            and original_state.read_bytes() == snapshot.read_bytes(),
            "Untouched Bonsai differs after restoring the verified text predecessor")
    checked_link = original_state.with_suffix(".checked-link")
    try:
        os.link(snapshot, checked_link)
    except OSError:
        pass
    else:
        try:
            os.replace(checked_link, original_state)
        except OSError:
            checked_link.unlink(missing_ok=True)
    return history_pin


def verify_text(renderer, manifest, frames, rendered, simulated, simulation_dir, *, previous=None):
    prefix = Path(rendered["prefix"])
    overlay, adapter = renderer.overlay, renderer.history
    events = overlay.runtime.read_events(prefix.with_suffix(".json"))
    handoff = overlay.lazy.one(events, "handoff")
    parked = overlay.lazy.one(events, "restored_previous" if rendered.get("translucency") else "config")["parked_text"]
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
                      "snapshot_identity": snapshot_identity(snapshot, events),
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
            render_history=None, south_planes_manifest=None, south_geometry=None, extended_text=False, research=None,
            snapshot_cache=None, palette_lookup=None):
    """Execute the candidate once, then verify its stores and timing against the route."""
    legacy, closure, anchor = research if research is not None else load_research(study, archive)
    output = output.resolve()
    renderer = combat_route_live_render.prepare(study, archive, renderer_work,
                                               south_planes_manifest=south_planes_manifest, south_geometry=south_geometry,
                                               extended_text=extended_text, palette_lookup=palette_lookup)
    output.mkdir(parents=True, exist_ok=False)
    candidate = output / "simulation"
    runner_pin = digest(Path(__file__).read_bytes())
    history_startup_ns = 0
    if render_history is not None and snapshot_cache is not None and not snapshot_cache:
        # Read and attest the already accepted history once when opening a
        # batch. The timed command still binds the parent and loads its state.
        started = perf_counter_ns()
        bind_history(renderer, read(manifest_path), render_history, snapshot_cache)
        history_startup_ns = perf_counter_ns() - started
    released = perf_counter_ns()
    manifest = read(manifest_path)
    if manifest["display"] > 1024:
        physical_release(Path(manifest["parent"]), manifest["display"] - 1)
    frames, history = bind_history(renderer, manifest, render_history, snapshot_cache) if render_history is not None else ([], None)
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
    player_receipt = read(candidate / "player.stock.json")
    require(simulated["stock_execution_verified"] and simulated["command"] == manifest["command"]
            and simulated["poststate_sha256"] == rendered["poststate_sha256"]
            and simulated["ticker_positions"] == ticker_positions > 0
            and 0 < player_positions == audited_player_positions(candidate, display, player_receipt),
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
    if history_startup_ns:
        proof["accepted_history_startup_seconds"] = history_startup_ns * 1e-9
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
    parser.add_argument("--translucency", action="store_true", help="Prepare the palette service before command release")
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
    palette = stock_checkpoint(PageLookup(args.study)) if args.translucency else nullcontext()
    with geometry as prepared, palette as checkpoint:
        if prepared is not None:
            combat_live_draw_stock.arm(prepared)
        proof = measure(args.study, args.archive, args.prepared, args.state_reference, args.draw_reference,
                        args.renderer_work, args.output, render_history=args.render_history,
                        south_planes_manifest=args.south_planes_manifest, south_geometry=prepared,
                        extended_text=args.extended_text, research=research,
                        palette_lookup=(checkpoint[0], checkpoint) if checkpoint is not None else None)
    print(f"Display {proof['frame']} used {proof['charged_positions']} positions in {proof['release_to_indexed_seconds']:.2f} s")
    require(proof["within_measured_envelope"], "Continuing route exceeded the 17,000-position or 90-second frame target")


if __name__ == "__main__":
    main()
