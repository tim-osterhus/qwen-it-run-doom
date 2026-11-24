"""Run the pinned b12128 sampler on carried E1M4 combat draw streams."""

import argparse
from importlib import import_module
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

from runtime import stock_launcher
from runtime.build_forward_turn import digest, require, save_json
from runtime.interactive_renderer import ARCHIVE_INPUTS, no_processes
from runtime.interactive_run import history_sources


FIRST_TIC = 1021
LAST_TIC = 1024
BRANCHES = ("straight", "yaw-minus-19")
RENDER = Path("frame-1020-integrated-reciprocal/render")
TEXT_SHA = "4453a2cefe166cc5111e95d810c25ac6e7c79fd9288066d62072bfd0623098a1"
CHECKPOINT_SHA = "fcbfe7f23d052d2caa688fadfc3ce4c1d1bd69a1014d4001bf65c98bde022736"
TRANMAP_SHA = "c87ed8e66e8db585dd5bbaa7e101efec561f57f6c4da08eea572bc24e413d561"
COMPARE = {"full.indexed": ".indexed", "full.stores.bin": ".stores.bin", "sampler.journal.bin": ".journal.bin"}


def bind(study, archive):
    lazy = study.parent / "step3b/lazy_overlay"
    for name in ("history_extension1017.py", "long-history-probe/probe.exe"):
        require(digest((archive / name).read_bytes()) == ARCHIVE_INPUTS[name], f"Archived sampler changed: {name}")
    sys.path[:0] = [str(lazy), str(archive)]
    history = import_module("history_extension1017")
    require(Path(history.__file__).resolve() == archive / "history_extension1017.py", "Wrong sampler history adapter")
    overlay = history.overlay
    require(Path(overlay.__file__).resolve() == lazy / "run_lazy_overlay.py", "Wrong stock sampler adapter")
    require(digest(overlay.CHECKPOINT.read_bytes()) == CHECKPOINT_SHA, "Archived sampler checkpoint binding changed")
    original = overlay.MODELS / "original.temporary.gguf"

    _, proof = stock_launcher.read_anchor(stock_launcher.ROOT)
    prior = history_sources(study, archive, {"frame": FIRST_TIC - 1,
                            "history": [*proof["previous_frames"], [FIRST_TIC - 1, proof["indexed_sha256"]]]})
    prefix = archive / RENDER / "full"
    events = overlay.runtime.read_events(prefix.with_suffix(".json"))
    _, snapshot = overlay.text_carry(prefix, events)
    require(snapshot == TEXT_SHA, "Archived sampler text carry changed")
    return overlay, history, original, prior


def check_ingress(overlay, candidate, tic):
    staged = candidate / "sampler-input"
    receipt_raw = (staged / "ingress.json").read_bytes()
    receipt = json.loads(receipt_raw)
    data = (staged / "ingress.bin").read_bytes()
    draws_raw = (staged / "draws.json").read_bytes()
    atlas, _, _, _, feeds = overlay.decode_ingress(data, receipt)
    draws = json.loads(draws_raw)
    packets = sum((row["length"] + overlay.q.LANES - 1) // overlay.q.LANES for row in draws)
    positions = len(atlas.kinds) + packets + overlay.q.DRAIN
    require(receipt["ingress_sha256"] == digest(data) and receipt["draws_sha256"] == digest(draws_raw)
            and len(draws) == len(feeds) and receipt["packets"] == packets
            and receipt["candidate_writes"] == sum(row["length"] for row in draws)
            and positions <= stock_launcher.FRAME_TARGET["positions"], f"Invalid sampler ingress for tic {tic}")
    translucent = [draw_id for draw_id, row in enumerate(draws, 1) if row.get("translucent")]
    if translucent:
        read_tranmap(candidate)
        require(all((candidate / name).is_file() for name in ("sampler.indexed", "sampler.stores.bin", "translucency.json")),
                f"Missing CPU translucency witness for tic {tic}")
    require(all((candidate / name).is_file() for name in COMPARE), f"Missing CPU sampler witness for tic {tic}")
    return {"tic": tic, "candidate": str(candidate), "ingress_sha256": receipt["ingress_sha256"],
            "ingress_receipt_sha256": digest(receipt_raw), "draws_sha256": receipt["draws_sha256"],
            "mounted_pages": len(atlas.kinds), "packets": packets, "sampler_position_upper_bound": positions,
            "translucent_draw_ids": translucent}


def read_tranmap(candidate):
    table = (candidate / "tranmap.bin").read_bytes()
    require(len(table) == 256**2 and digest(table) == TRANMAP_SHA, "Translucency palette ROM changed")
    return table


def stage_lookups(overlay, table, requests, output):
    adapter = import_module("adapter")
    page = adapter.PAGE_BYTES
    # Page 0 serves the inactive lanes. Page 1 is the identity colormap.
    # Page 2 fills the calibration frame before the ordered lookup writes.
    data = bytes(page) + bytes(range(page)) + bytes(page) + table
    kinds = b"\x00\x01" + bytes(1 + len(table) // page)
    atlas = SimpleNamespace(data=data, kinds=kinds, assets={("T", 0): SimpleNamespace(base=3 * page, size=len(table))},
                            tables=(1,))
    fill = [{"path": "demo-progress", "kind": "fill", "address": top, "length": 80, "stride": 1, "color": 0}
            for top in range(0, overlay.q.FRAME_SIZE, 80)]
    lookups = [{"path": "masked-wall", "kind": "column", "address": address, "length": 1, "stride": 80,
                "asset_kind": "T", "asset_id": 0, "source_base": page * destination + source,
                "texheight": 0, "colormap": -1, "fraction": (0, 0), "step_x": 0, "step_y": 0}
               for _, _, address, destination, source in requests]
    draws = fill + lookups
    feeds = adapter.overlay_feeds(atlas, {}, 2 * page, draws)
    ingress = overlay.lazy.encode(atlas, adapter.pinned_model().ff, feeds)
    output.mkdir(parents=True)
    (output / "ingress.bin").write_bytes(ingress)
    draws_path = output / "draws.json"
    save_json(draws_path, draws)
    packets = sum((row["length"] + overlay.q.LANES - 1) // overlay.q.LANES for row in draws)
    save_json(output / "ingress.json", {"schema": "frame1000-combined-lazy-v1", "ingress_sha256": digest(ingress),
              "draws_sha256": digest(draws_path.read_bytes()), "opaque_draws": 0, "overlay_draws": len(draws),
              "packets": packets, "drain": overlay.q.DRAIN, "ffn_sha256": adapter.FFN_HASH,
              "candidate_writes": overlay.q.FRAME_SIZE + len(lookups),
              "closure": {"mounted_pages": len(kinds), "typed_pages_sha256": digest(kinds + data)}})
    return len(fill), len(kinds) + packets + overlay.q.DRAIN


def replay_stores(store, indexed_size, raw, translucent, resolved):
    indexed, ordered, pending, requests = bytearray(indexed_size), bytearray(), set(), []
    for index, (draw, address, shade) in enumerate(store.iter_unpack(raw)):
        if draw in translucent and index not in resolved:
            if address not in pending:
                requests.append((index, draw, address, indexed[address], shade))
                pending.add(address)
            continue
        pending.discard(address)
        shade = resolved.get(index, shade)
        indexed[address] = shade
        ordered.extend(store.pack(draw, address, shade))
    return bytes(indexed), bytes(ordered), requests


def blend(overlay, candidate, frame, output, raw, launch, started, opening):
    table = read_tranmap(candidate)
    store = overlay.STORE
    marked = set(frame["translucent_draw_ids"])
    model, pins, stamps, _ = launch
    resolved, groups = {}, []
    while True:
        indexed, stores, requests = replay_stores(store, overlay.q.FRAME_SIZE, raw, marked, resolved)
        if not requests:
            break
        group = output / f"tranmap-{len(groups) + 1}"
        inlet, prefix = group / "sampler-input", group / "lookup"
        first, upper = stage_lookups(overlay, table, requests, inlet)
        seconds_left = int(stock_launcher.FRAME_TARGET["seconds"] - (perf_counter_ns() - started) * 1e-9)
        require(seconds_left > 0 and opening + upper <= stock_launcher.FRAME_TARGET["positions"],
                "Physical translucency lookups exceed the remaining sampler budget")
        with patch.dict(overlay.stock.ENV, {"QWENPU_DIAGNOSTIC_TIMEOUT": str(seconds_left)}):
            timing = overlay.run(inlet, prefix, opening, bound_launch=(model, pins, stamps, None), frame_epoch=frame["tic"])
        received = list(store.iter_unpack(prefix.with_suffix(".stores.bin").read_bytes()))[-len(requests):]
        ledger = []
        for local, ((index, draw, address, destination, source), (draw_id, result_address, shade)) in enumerate(
            zip(requests, received, strict=True), first + 1
        ):
            require((draw_id, result_address) == (local, address), "Physical translucency destination differs")
            resolved[index] = shade
            ledger.append([draw, address, destination, source, shade])
        opening = timing["charged_positions"]
        groups.append({"positions": timing["sampler_positions"], "charged_positions": opening, "stores": ledger,
                       "journal_sha256": timing["journal_sha256"], "lookup_frame_sha256": timing["frame_sha256"]})
    require(len(stores) == len(raw) and groups, "Translucency did not resolve every physical store")
    (output / "composited.indexed").write_bytes(indexed)
    (output / "composited.stores.bin").write_bytes(stores)
    return indexed, stores, groups


def sample(overlay, candidate, frame, output, previous, launch):
    prefix = output / "full"
    started = perf_counter_ns()
    timing = overlay.run(candidate / "sampler-input", prefix, 0, bound_launch=launch,
                         frame_epoch=frame["tic"], previous_frames=previous, persist_text=True)
    elapsed = (timing["publication_ns"] - started) * 1e-9
    require(0 < timing["sampler_positions"] == timing["charged_positions"] <= frame["sampler_position_upper_bound"]
            and 0 < elapsed <= stock_launcher.FRAME_TARGET["seconds"]
            and timing["untouched_text_control_matched"] and timing["prior_text_restored"],
            f"Stock sampler charge, publication time or text carry failed at tic {frame['tic']}")
    require(check_ingress(overlay, candidate, frame["tic"]) == frame, "Sampler ingress changed during the trial")
    compare = COMPARE
    indexed, stores = (prefix.with_suffix(ext).read_bytes() for ext in (".indexed", ".stores.bin"))
    groups = []
    if frame["translucent_draw_ids"]:
        indexed, stores, groups = blend(overlay, candidate, frame, output, stores, launch, started, timing["sampler_positions"])
        elapsed = (perf_counter_ns() - started) * 1e-9
        require(elapsed <= stock_launcher.FRAME_TARGET["seconds"], "Composited translucency publication exceeded 90 seconds")
        compare = {"sampler.indexed": ".indexed", "sampler.stores.bin": ".stores.bin",
                   "sampler.journal.bin": ".journal.bin"}
        witness = json.loads((candidate / "translucency.json").read_bytes())
        require(witness["tranmap_sha256"] == TRANMAP_SHA and witness["store_groups"] == [row["stores"] for row in groups]
                and indexed == (candidate / "full.indexed").read_bytes()
                and stores == (candidate / "full.stores.bin").read_bytes(), "Physical translucency differs from the CPU witness")
    for name, suffix in compare.items():
        require((candidate / name).read_bytes() == prefix.with_suffix(suffix).read_bytes(),
                f"Physical sampler {name} differs from the CPU candidate at tic {frame['tic']}")
    charge = timing["sampler_positions"] + sum(row["positions"] for row in groups)
    require(charge <= stock_launcher.FRAME_TARGET["positions"], "Physical sampler and table lookups exceeded 17,000 positions")
    report = frame | timing | {"sampler_wall_seconds_to_indexed": elapsed, "cpu_outputs_byte_exact": True,
                               "indexed_sha256": digest(indexed), "stores_sha256": digest(stores),
                               "indexed_artifact": "composited.indexed" if groups else "full.indexed",
                               "physical_positions": charge, "translucency_lookup_groups": groups,
                               "physical_publication_sha256": digest(prefix.with_suffix(".json").read_bytes())}
    if groups:
        report["tranmap_sha256"] = TRANMAP_SHA
        report["text_handoff_indexed_sha256"] = timing["frame_sha256"]
    save_json(output / "sampler.verified.json", report)
    return str(prefix), report


def run(study, archive, output, candidates, *, preflight):
    overlay, history, original, prior = bind(study, archive)
    frames = {branch: [check_ingress(overlay, candidate, tic)
                      for tic, candidate in enumerate(paths, FIRST_TIC)] for branch, paths in candidates.items()}
    require(not any(frame["translucent_draw_ids"] for rows in frames.values() for frame in rows[:-1]),
            "Translucent publication must end the retained branch history")
    with (patch.multiple(overlay, PROBE=history.probe, bind_history=history.bind_history,
                         bind_launch=history.bind_launch),
          patch.dict(overlay.stock.ENV, {"QWENPU_DIAGNOSTIC_TIMEOUT": str(stock_launcher.FRAME_TARGET["seconds"])})):
        launch = overlay.bind_launch(overlay.CHECKPOINT, original)
        _, immutable, _, _ = launch
        baseline = json.loads((archive / RENDER / "full.launch.json").read_bytes())["sha256"]
        require(all(baseline.get(name) == sha for name, sha in immutable.items()),
                "Immutable launch inputs differ from the accepted stock sampler")
        output.mkdir(parents=True)
        report = {"schema": "e1m4-combat-discharge-sampler-b12128-v1", "scope": "physical sampler stage only",
                  "runtime": stock_launcher.RUNTIME, "runtime_revision": stock_launcher.REVISION,
                  "target": stock_launcher.FRAME_TARGET, "model_sha256": overlay.SOURCE_MODEL_SHA,
                  "launch_pins_sha256": immutable, "starting_text_state_sha256": TEXT_SHA,
                  "starting_history_through_tic": FIRST_TIC - 1, "stock_execution_verified": False, "branches": frames}
        save_json(output / "sampler.preflight.json", report)
        if preflight:
            return report

        physical = {}
        for branch, paths in candidates.items():
            previous, physical[branch] = list(prior), []
            for candidate, frame in zip(paths, frames[branch], strict=True):
                prefix, verified = sample(overlay, candidate, frame, output / f"{branch}-{frame['tic']}", previous, launch)
                previous.append([frame["tic"], prefix])
                physical[branch].append(verified)
                print(f"{branch} {frame['tic']}: {verified['physical_positions']} positions, "
                      f"{verified['sampler_wall_seconds_to_indexed']:.3f} seconds", flush=True)
    report |= {"branches": physical, "stock_execution_verified": True}
    save_json(output / "sampler.verified.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "archive", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for branch in BRANCHES:
        parser.add_argument(f"--{branch}", type=Path, nargs="+", metavar="CPU_RENDER",
                            help="Consecutive CPU render directories starting at tic 1021")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    candidates = {branch: [path.resolve(strict=True) for path in paths] for branch in BRANCHES
                  if (paths := vars(args)[branch.replace("-", "_")])}
    if not candidates or any(len(paths) > LAST_TIC - FIRST_TIC + 1 for paths in candidates.values()):
        parser.error("Supply one to four consecutive render directories for each requested branch")
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    if args.preflight:
        platform.uname()
        sys.addaudithook(no_processes)
    run(args.study.resolve(strict=True), args.archive.resolve(strict=True), args.output.resolve(), candidates,
        preflight=args.preflight)


if __name__ == "__main__":
    main()
