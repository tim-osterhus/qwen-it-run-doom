"""Prepare and run one Odysseus E1M4 navigation command on stock Prism."""

import argparse
import base64
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import platform
import re
import sys
from types import SimpleNamespace


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime import interactive_run, stock_launcher as plan, stock_session as stock


ANCHOR = 1020
ACTIONS = {
    ANCHOR: [{"id": "forward", "label": "Forward"}, {"id": "backward", "label": "Backward"}],
    1021: [{"id": "turn", "label": "Turn"}],
    1022: [],
}
TRACE_PINS = {"forward": stock.TRACE_SHA256, "backward": stock.BACKWARD_TRACE_SHA256}
NATIVE_INDEXED = {
    "forward": ("61bff701efb5221d7cb6b89ee36514faa19a5ce1420a3fde6e3ea735a76713df",
                "07c1d0f9b79243c7fdfe2acabecd9edbf37fb0f647bd819500d8463be6256bf6"),
    "backward": ("6cc5e731dafe31905568aa3a244c7218722667a2541ad774631bb514fff3bbc5",
                 "e87f6765a966e2e10ae240df889eedb3a23a1e1c38cf95af7d4fac3c417e12f7"),
}
SCHEMA = "doom-stock-navigation-v1"


def cpu_preflight(event, args):
    if event == "subprocess.Popen" or event.startswith(("os.exec", "os.spawn", "os.startfile")) or event == "os.system":
        raise RuntimeError("Navigation preflight cannot start external processes")
    if event == "ctypes.dlopen" and args[0] is not None:
        name = Path(os.fsdecode(args[0])).name.lower()
        if name.startswith(("nvcuda", "cudart", "cublas", "llama", "ggml")):
            raise RuntimeError("Navigation preflight cannot load a stock device runtime")


def sha(path):
    return stock.digest(path.read_bytes())


def anchor():
    head = stock.starting_head(plan.ROOT)
    pixels = plan.read_pinned(plan.ROOT, plan.INDEXED)
    return {"frame": ANCHOR, "actions": ACTIONS[ANCHOR], "state_sha256": head["carry_sha256"],
            "indexed_b64": base64.b64encode(pixels).decode("ascii")}


def emit(kind, **fields):
    print(json.dumps({"type": kind, **fields}, separators=(",", ":")), flush=True)


def file_pin(path):
    path = path.resolve(strict=True)
    return {"path": path.as_posix(), "sha256": sha(path)}


def checked(pin):
    path = Path(pin["path"]).resolve(strict=True)
    stock.require(sha(path) == pin["sha256"], f"Navigation input changed at {path}")
    return path


def shard_pins(exports):
    """Check that every mounted split has both GGUF headers and its bound language shard."""
    manifests = {}
    for path in sorted(exports.rglob("*.shards.json")):
        doc = stock.read(path)
        stock.require(doc["verified_base_sha256"] == plan.BASE_CHECKPOINT_SHA256,
                      f"Split model does not bind stock Bonsai at {path}")
        for role in ("primary", "language"):
            part = doc[role]
            shard = Path(part["path"]).resolve(strict=True)
            with shard.open("rb") as handle:
                stock.require(shard.stat().st_size == part["bytes"] and handle.read(4) == b"GGUF",
                              f"Stock {role} GGUF differs at {shard}")
            stock.require(re.fullmatch("[0-9a-f]{64}", part["sha256"]) is not None,
                          f"Stock GGUF has no content bound at {shard}")
        stock.require(doc["language"]["sha256"] == doc["shared_sha256"]
                      and os.path.samefile(doc["language"]["path"], doc["language"]["shared"]),
                      f"Stock split does not share the bound language shard at {path}")
        manifests[path.resolve().as_posix()] = sha(path)
    stock.require(len(manifests) >= 6, "Stock route is missing its player, ticker or clip splits")
    return manifests


def route_assets(study, exports, trace, branch, journal):
    trace = file_pin(trace)
    stock.require(trace["sha256"] == TRACE_PINS[branch], f"{branch} uses a different PrBoom+ trace")
    resolve = journal.compare.pinned_path
    projection = resolve((exports / "projection-two-load/projection.json").as_posix(), model_storage=True)
    variant = stock.read(projection)
    stock.require(variant["runtime"] == plan.RUNTIME and len(variant["domains"]) == 2,
                  "Navigation projection does not admit two stock camera domains")
    for role in ("slope_atan", "screen"):
        record = variant[role]
        for name, entry in record["files"].items():
            info = Path(name).stat()
            stock.require([info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns] == entry["identity"],
                          f"Navigation projection split changed at {name}")
    entries = {}
    for tic in (1021, 1022):
        paths = interactive_run.component_paths(exports, tic)
        _, _, components = interactive_run.pinned_manifests(paths, tic, resolve, branch)
        binding, pins, _ = interactive_run.fused_clip_inputs(study, exports, tic, resolve)
        player, ticker, renderer = (components[key][1] for key in ("player", "ticker", "renderer"))
        baseline = resolve(Path(renderer["live"]["projection"]).as_posix(), model_storage=True)
        stock.require(sha(baseline) == variant["baseline_manifest_sha256"] == renderer["live"]["projection_sha256"]
                      and renderer["domain"] in variant["domains"] and renderer["program_sha256"] ==
                      stock.read(exports / str(tic) / "clip-fused/core-fused.temporary.manifest.json")["program_sha256"],
                      f"{branch} tic {tic} projection, clip and renderer bindings differ")
        for path, wanted in ((paths["player"].with_name("player.shards.json"), player["stock_model_sha256"]),
                             (paths["ticker"].with_name(f"ticker-{tic}.shards.json"), ticker["model"]["virtual_sha256"]),
                             (exports / str(tic) / "clip-fused/core-fused.temporary.shards.json", binding["model_sha256"])):
            stock.require(stock.read(path)["original_monolith_sha256"] == wanted,
                          f"{branch} tic {tic} split does not match its circuit manifest")
        entries[str(tic)] = {"command": plan.route_command(tic, branch),
                             "components": {key: file_pin(path) for key, path in paths.items()},
                             "fused_clip": binding, "clip_inputs": pins}
    return {"exports": exports.resolve(strict=True).as_posix(), "trace": trace, "projection": file_pin(projection),
            "frames": entries, "shards": shard_pins(exports)}


def route_qualification(path, branch):
    return route_qualification_data(stock.read(path), branch)


def route_qualification_data(receipt, branch):
    stock.require(receipt["branch"] == branch and receipt["complete"] is True
                  and receipt["native_trace_sha256"] == TRACE_PINS[branch],
                  f"{branch} CPU qualification is incomplete")
    rows = receipt["frames"]
    stock.require([row["frame"] for row in rows] == [1021, 1022]
                  and all(row["command_hex"] == plan.route_command(row["frame"], branch)
                          and row["native_exact"] is True and row["indexed_bytes"] == 4000
                          and row["indexed_sha256"] == NATIVE_INDEXED[branch][row["frame"] - 1021]
                          and type(row["positions"]) is int and 0 < row["positions"] <= plan.FRAME_TARGET["positions"]
                          for row in rows), f"{branch} CPU position budget or native comparison is incomplete")
    return rows


def prepare(study, archive, forward, backward, forward_receipt, backward_receipt, bundle):
    journal = stock.research_journal(study)
    routes = {}
    for branch, exports, qualification in (("forward", forward, forward_receipt), ("backward", backward, backward_receipt)):
        trace = (plan.ROOT / "evidence/trace.native.log.gz" if branch == "forward" else
                 study / "freeplay-cpu/oracle/evidence/backward-turn/trace.native.log.gz")
        route_qualification(qualification, branch)
        routes[branch] = route_assets(study, exports, trace, branch, journal) | {"qualification": file_pin(qualification)}
    archive = archive.resolve(strict=True)
    validate_shared_anchor(study, archive)
    data = {"schema": SCHEMA, "runtime": plan.RUNTIME, "runtime_revision": plan.REVISION,
            "target": plan.FRAME_TARGET, "study": study.as_posix(), "archive": archive.as_posix(),
            "anchor_sha256": anchor()["state_sha256"], "routes": routes}
    stock.save_exact(bundle, stock.encode(data))


def validate_shared_anchor(study, archive):
    head = stock.starting_head(plan.ROOT)
    history = interactive_run.history_sources(study, archive, head)
    render = Path(history[-1][1]).parent
    timing = stock.read(render / "full.timing.json")
    with (render / "full.text-state.bin").open("rb") as source:
        from hashlib import sha256

        hashed = sha256()
        for block in iter(lambda: source.read(1 << 20), b""):
            hashed.update(block)
    stock.require(hashed.hexdigest() == timing["text_state_sha256"] ==
                  "4453a2cefe166cc5111e95d810c25ac6e7c79fd9288066d62072bfd0623098a1",
                  "The physically accepted tic 1020 text state changed")
    return head


def load_bundle(path):
    bundle = stock.read(path)
    stock.require(bundle.get("schema") == SCHEMA and bundle["runtime"] == plan.RUNTIME
                  and bundle["runtime_revision"] == plan.REVISION and bundle["target"] == plan.FRAME_TARGET
                  and bundle["anchor_sha256"] == anchor()["state_sha256"]
                  and set(bundle["routes"]) == set(TRACE_PINS), "Navigation bundle differs from its stock contract")
    return bundle


def check_route(bundle, branch, journal):
    route = bundle["routes"][branch]
    qualification = checked(route["qualification"])
    rows = route_qualification(qualification, branch)
    assets = route_assets(Path(bundle["study"]), Path(route["exports"]), checked(route["trace"]), branch, journal)
    stock.require(assets == {key: value for key, value in route.items() if key != "qualification"},
                  f"{branch} GPU worker metadata changed after CPU qualification")
    return route, rows


def accepted_parent(path, choice, journal, bundle):
    value = stock.read(path)
    if value["frame"] == ANCHOR:
        stock.require(value == anchor() and choice in TRACE_PINS,
                      "Choose Forward or Backward from the exact accepted anchor")
        return choice, stock.starting_head(plan.ROOT), None
    branch = value.get("branch")
    stock.require(value["frame"] == 1021 and choice == "turn" and branch in TRACE_PINS
                  and value["actions"] == ACTIONS[1021], "Choose Turn from your accepted navigation branch")
    job = path.parent
    publication = stock.read(job / "publication.json")
    run, receipt, carry = (checked(publication[name]) for name in ("proof", "comparison", "carry"))
    stock.require(run.name == "frame-live.json" and run.parent.parent == job
                  and receipt.is_relative_to(job) and carry.is_relative_to(job),
                  "The turn parent must be published by the accepted job directory")
    comparison = stock.read(receipt)
    head = journal.read_accepted(run.parent, receipt, carry)
    prior_proof = stock.read(run)
    status = journal.Session((job / "session.sqlite").resolve(strict=True)).status()
    released = stock.read(job / "request.json")
    stock.require(status["pending"] is None and status["head"] == head
                  and value["job_id"] == released["job_id"] == job.name
                  and value["command"] == released["command"] == released["branch"] == branch
                  and value["parent_state_sha256"] == released["parent_state_sha256"] == bundle["anchor_sha256"]
                  and value["positions"] == prior_proof["charged_positions"]
                  and value["wall_seconds"] == prior_proof["wall_seconds"],
                  "The turn requires the server-owned accepted job and journal")
    pixels = (run.parent / "render/full.indexed").read_bytes()
    stock_plan = stock.read(run.parent / "stock-plan.json")
    prepared = bundle["routes"][branch]["frames"]["1021"]
    for pin in prepared["components"].values():
        stock.require(stock_plan["components"][pin["path"]] == pin["sha256"],
                      "The turn parent used different prepared components")
    stock.require(head["frame"] == 1021 and head["prestate_sha256"] == bundle["anchor_sha256"]
                  and head["carry_sha256"] == value["state_sha256"] and head["command_hex"] == plan.route_command(1021, branch)
                  and comparison["native_trace_sha256"] == TRACE_PINS[branch]
                  and stock_plan.get("branch", "forward") == branch
                  and value["indexed_b64"] == base64.b64encode(pixels).decode("ascii")
                  and interactive_run.performance_target(prior_proof),
                  "The turn cannot read a stale or sibling physical carry")
    stock.verify_language(run.parent, 1021, prior_proof)
    return branch, head, run.parent


def execute(bundle, path, choice, output):
    stock.require(re.fullmatch("[0-9a-f]{32}", output.name) is not None,
                  "Navigation worker requires a server-issued job ID")
    study, archive = (Path(bundle[key]) for key in ("study", "archive"))
    journal = stock.research_journal(study)
    branch, head, prior = accepted_parent(path, choice, journal, bundle)
    prepared, _ = check_route(bundle, branch, journal)
    output.mkdir(exist_ok=False)
    stock.save_exact(output / "request.json", stock.encode(
        {"job_id": output.name, "command": choice, "branch": branch, "parent_state_sha256": head["carry_sha256"]}))
    route = stock.Route(journal, output / "session.sqlite", branch=branch, trace=checked(prepared["trace"]),
                        job_id=output.name)
    route.session.initialize(head)
    options = SimpleNamespace(projection_two_load=checked(prepared["projection"]), fused_clip=True,
                              prewarm_ticker=False, early_projection=False, measure_through_ceiling=False)
    emit("progress", message="Preparing stock Prism and the selected navigation branch")
    with redirect_stdout(sys.stderr):
        run, accepted, in_budget = interactive_run.run_frame(
            route, study, archive, Path(prepared["exports"]), output, prior, ("--lean-workers",), options)
    stock.require(in_budget and accepted["status"] == "accepted", "Navigation command was not accepted")
    result = accepted["result"]
    frame = result["frame"]
    proof = file_pin(run / "frame-live.json")
    comparison = file_pin(output / f"accepted/{frame}-attempt-{accepted['attempt']}/native-comparison.json")
    carry = file_pin(Path(result["carry_path"]))
    indexed = (run / "render/full.indexed").read_bytes()
    measured = stock.read(Path(proof["path"]))
    stock.require(proof["sha256"] == result["stock_frame_sha256"] and carry["sha256"] == result["carry_sha256"]
                  and comparison["sha256"] == result["native_comparison_sha256"] and len(indexed) == 4000,
                  "Odysseus publication differs from the accepted stock journal")
    stock.save_exact(output / "publication.json", stock.encode({"proof": proof, "comparison": comparison, "carry": carry}))
    public = {"job_id": output.name, "command": choice, "parent_state_sha256": head["carry_sha256"],
              "frame": frame, "indexed_b64": base64.b64encode(indexed).decode("ascii"),
              "state_sha256": result["carry_sha256"], "positions": measured["charged_positions"],
              "wall_seconds": measured["wall_seconds"]}
    stock.save_exact(output / "accepted-head.json", stock.encode(public | {"branch": branch, "actions": ACTIONS[frame]}))
    emit("result", head="accepted-head.json", **public)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=os.getenv("ODYSSEUS_DOOM_NAVIGATION_BUNDLE"))
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--make-anchor", type=Path)
    modes.add_argument("--check", action="store_true")
    modes.add_argument("--prepare", action="store_true")
    parser.add_argument("--study", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--forward", type=Path)
    parser.add_argument("--backward", type=Path)
    parser.add_argument("--forward-receipt", type=Path)
    parser.add_argument("--backward-receipt", type=Path)
    parser.add_argument("--head", type=Path)
    parser.add_argument("--command", choices=("forward", "backward", "turn"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    if args.make_anchor or args.prepare or args.check:
        platform.uname()
        sys.addaudithook(cpu_preflight)
    if args.make_anchor:
        stock.save_exact(args.make_anchor, stock.encode(anchor()))
    elif args.prepare:
        needed = (args.study, args.archive, args.forward, args.backward, args.forward_receipt, args.backward_receipt,
                  args.bundle)
        if not all(needed):
            parser.error("Prepare requires study, archive, both export directories, both receipts and bundle")
        prepare(*(path.resolve() for path in needed))
    elif args.check and args.bundle:
        bundle = load_bundle(args.bundle)
        study, archive = (Path(bundle[key]) for key in ("study", "archive"))
        validate_shared_anchor(study, archive)
        journal = stock.research_journal(study)
        routes = {branch: check_route(bundle, branch, journal)[1] for branch in TRACE_PINS}
        print(json.dumps({"runtime": plan.RUNTIME, "target": plan.FRAME_TARGET, "anchor": ANCHOR,
                          "stock_gpu_run": False, "routes": routes}, indent=2))
    elif args.bundle and args.head and args.command and args.output:
        execute(load_bundle(args.bundle), args.head.resolve(strict=True), args.command, args.output.resolve())
    else:
        parser.error("Use --make-anchor, --prepare, --check, or the Odysseus worker command")


if __name__ == "__main__":
    main()
