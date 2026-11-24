"""Release and accept the two stock commands through the existing durable journal."""

import argparse
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path, PureWindowsPath
import platform
import re
import sys
from unittest.mock import patch

from runtime import stock_launcher as plan
from stock_draw.qualify import cpu_only
from verify_evidence import canonical_draw

ROOT = Path(__file__).resolve().parents[1]
TRACE_SHA256 = "1c8b1951b6a0a4cbed20c4c420604f23c826a4a1bb4f5616ca76f17507eff98c"
BACKWARD_TRACE_SHA256 = "0530f9b462190a95af0ce01017145dfe07ebc7e3e514cec276cbd0ab8813dbef"


def digest(data):
    return sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def encode(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode("ascii")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_frame_budget(proof):
    require(0 < proof["charged_positions"] <= plan.FRAME_LIMITS["positions"]
            and 0 < proof["wall_seconds"] <= plan.FRAME_LIMITS["seconds"],
            "The forward-turn frame exceeds the 20,000-position or 90-second limit")


def save_exact(path, data):
    try:
        with path.open("xb") as out:
            out.write(data)
    except FileExistsError:
        require(path.read_bytes() == data, f"Existing publication differs at {path.name}")


def research_journal(study):
    source = study.resolve(strict=True) / "freeplay-cpu" / "session" / "session.py"
    loader = spec_from_file_location("stock_route_research_journal", source)
    module = module_from_spec(loader)
    loader.loader.exec_module(module)
    return module


def starting_head(root):
    _, proof = plan.read_anchor(root)
    history = proof["previous_frames"] + [[1020, plan.ANCHOR_PINS[plan.INDEXED]]]
    return {
        "frame": 1020,
        "carry_path": str((root / plan.CARRY).resolve(strict=True)),
        "carry_sha256": plan.ANCHOR_PINS[plan.CARRY],
        "history": history,
        "stock_frame_sha256": plan.ANCHOR_PINS[plan.PROOF],
        "native_comparison_sha256": plan.ANCHOR_PINS[plan.COMPARISON],
    }


def command_artifact(pending, pre):
    request = pending["input"]
    return {
        "schema": "step4b-interactive-command-v1",
        "runtime": plan.RUNTIME,
        "runtime_revision": plan.REVISION,
        "tic": request["frame"],
        "stock_plan_sha256": request["runtime_plan_sha256"],
        "prestate_sha256": request["parent"],
        "interactive_ticket_sha256": pending["ticket_sha256"],
        "command_offset": request["command_offset"],
        "original_hex": pre["demo"]["bytes"],
        "replacement_hex": request["command_hex"],
    }


def command_binding(pending, pre):
    artifact = command_artifact(pending, pre)
    replacement = artifact["replacement_hex"]
    return {"command_artifact": artifact, "command_artifact_sha256": digest(encode(artifact)),
            "command": pre["demo"] | {"bytes": replacement, "command": plan.command_fields(replacement)}}


def bind_worker_command(pre_bytes, plan_bytes, artifact_bytes, expected_sha):
    """Check an issued artifact at the worker boundary and produce the player branch input."""
    require(digest(artifact_bytes) == expected_sha, "Worker command artifact changed after release")
    artifact, pre, worker = (json.loads(data) for data in (artifact_bytes, pre_bytes, plan_bytes))
    frame = pre["epoch"]
    require(frame in (1021, 1022), "Worker prestate is outside the forward and turn route")
    command = plan.route_command(frame, worker.get("branch", "forward"))
    offset = 4093 + 4 * (frame - 1021)
    ticket = artifact.get("interactive_ticket_sha256")
    require(artifact.get("schema") == "step4b-interactive-command-v1"
            and worker.get("schema") == "step4b-interactive-plan-v1"
            and artifact.get("runtime") == worker.get("runtime") == plan.RUNTIME
            and artifact.get("runtime_revision") == worker.get("runtime_revision") == plan.REVISION
            and artifact.get("stock_plan_sha256") == digest(plan_bytes)
            and artifact.get("prestate_sha256") == worker.get("prestate_sha256") == digest(pre_bytes)
            and artifact.get("tic") == worker.get("frame") == frame
            and artifact.get("command_offset") == pre["demo"]["offset"] == offset
            and artifact.get("original_hex") == pre["demo"]["bytes"]
            and artifact.get("replacement_hex") == command and worker.get("interactive_command_domain") == [command]
            and isinstance(ticket, str) and re.fullmatch(r"[0-9a-f]{64}", ticket),
            "Worker command is outside the issued tic, carry, plan, or command")
    return {"tic": frame, "offset": offset, "bytes": bytes.fromhex(command),
            "artifact_sha256": expected_sha, "stock_plan_sha256": digest(plan_bytes),
            "player_plan_sha256": worker["player_plan_sha256"], "interactive_ticket_sha256": ticket}


def next_input(head, branch="forward"):
    frame = head["frame"] + 1
    require(frame in (1021, 1022), "Forward and turn are already accepted")
    return frame, plan.route_command(frame, branch), 4093 + (frame - 1021) * 4


def verified_components(spec, frame, resolve):
    components = {}
    for role, filename in (("player", "player-plan.json"), ("ticker", f"ticker-{frame}.manifest.json"),
                           ("renderer", "stock-tile.json")):
        keys = [key for key in spec["components"] if PureWindowsPath(key).name == filename]
        require(len(keys) == 1, f"Expected one pinned {role} component")
        name = keys[0]
        path = resolve(name, model_storage=True)
        require(path.suffix == ".json", f"Expected {role} manifest metadata")
        raw = path.read_bytes()
        expected = spec["components"][name]
        require(digest(raw) == expected, f"Worker {role} manifest differs from the plan")
        components[role] = (expected, json.loads(raw))
    player, ticker, renderer = (components[role][1] for role in ("player", "ticker", "renderer"))
    require(all(info.get("branch", "forward") == spec.get("branch", "forward")
                for info in (player, ticker, renderer)), "Worker components belong to another navigation branch")
    require(components["player"][0] == spec["player_plan_sha256"]
            and all(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value)
                    for value in (player.get("stock_model_sha256"), ticker.get("model", {}).get("virtual_sha256"),
                                  renderer.get("program_sha256")))
            and renderer.get("schema") in ("step4b-stock-renderer-tile-v1", "step4b-stock-renderer-tile-v2")
            and isinstance(renderer.get("pins"), dict) and renderer["pins"],
            "Worker component metadata lacks stock model and tile bindings")
    if (fused := spec.get("fused_clip")) is not None:
        from runtime.clip_feedback_transport import CAP, MANIFEST as TRANSPORT_MANIFEST

        pins = {}
        for filename in ("core-fused.temporary.manifest.json", TRANSPORT_MANIFEST):
            names = [name for name in spec["components"] if PureWindowsPath(name).name == filename]
            require(len(names) == 1, f"Expected one pinned {filename}")
            name, = names
            raw = resolve(name, model_storage=True).read_bytes()
            require(digest(raw) == spec["components"][name], f"Pinned {filename} differs from the plan")
            pins[filename] = digest(raw), json.loads(raw)
        manifest_sha, manifest = pins["core-fused.temporary.manifest.json"]
        _, transport = pins[TRANSPORT_MANIFEST]
        require(fused == {"manifest_sha256": manifest_sha, "transport_sha256": transport["adapter_sha256"],
                          "model_sha256": manifest["sha256"], "context": CAP}
                and transport["context"] == CAP and manifest["program_sha256"] == renderer["program_sha256"],
                "Fused clip bindings differ from the issued stock tile and transport")
    return components


def verify_ready(start, components, request):
    ready = start["immutable_ready"]
    player, ticker, renderer = (ready[role] for role in ("player", "ticker", "renderer"))
    require(player["ready"] == "player" and ticker["ready"] == "ticker" and renderer["ready"] == "renderer"
            and player["stock_plan_sha256"] == request["runtime_plan_sha256"]
            and player["player_plan_sha256"] == components["player"][0]
            and player["model_sha256"] == components["player"][1]["stock_model_sha256"]
            and ticker["model_sha256"] == components["ticker"][1]["model"]["virtual_sha256"]
            and renderer["tile_sha256"] == components["renderer"][0]
            and renderer["program_sha256"] == components["renderer"][1]["program_sha256"],
            "Held workers do not match the issued player, ticker, and renderer bindings")


def event(data, name):
    rows = (json.loads(line) for line in data.splitlines() if line.startswith(b"{"))
    found = [row for row in rows if row["event"] == name]
    require(len(found) == 1, f"Expected one {name} event")
    return found[0]


def feedback_complete(data):
    rows = [json.loads(line) for line in data.splitlines() if line.startswith(b"{")]
    require([row["event"] for row in rows] == ["context", "parked", "complete", "handoff"],
            "Stock feedback bus lifecycle differs")
    context, parked, complete, handoff = rows
    require(type(complete["charged_positions"]) is int and 0 < complete["charged_positions"] <= context["n_ctx"]
            and complete["parked_text_unchanged"] is True and complete["deferred_language_handoff"] is False
            and parked["text"]["position"] > 0 and handoff["text_after_result"]["position"] > parked["text"]["position"],
            "Stock feedback bus positions or text handoff differs")
    return complete


def check_original(path):
    launch = read(path)
    argv = launch["argv"]
    mode = argv.index("--reference")
    runtime, checkpoint = map(PureWindowsPath, argv[mode + 1:mode + 3])
    pins = {PureWindowsPath(name): value for name, value in launch["sha256"].items()}
    require("b12128-runtime" in runtime.parts and pins.get(checkpoint) == plan.BASE_CHECKPOINT_SHA256,
            "Original language control differs from the pinned Bonsai and runtime")
    return launch


def check_launch_input(launch, name, expected):
    pins = [value for path, value in launch["sha256"].items() if PureWindowsPath(path).name == name]
    require(pins == [expected], f"Launch record does not bind the retained {name}")


def verify_language(run, frame, proof):
    player = run / "player"
    prefix = f"player-{frame}"
    control = proof["player_language"]
    live = (player / f"{prefix}.json").read_bytes()
    candidate = (player / f"{prefix}-language.json").read_bytes()
    original = (player / f"{prefix}-original.json").read_bytes()
    parked = event(live, "config")["parked_text"]
    require(digest(candidate) == control["candidate_sha256"] and digest(original) == control["original_sha256"]
            and parked == event(candidate, "config")["parked_text"] == event(original, "config")["parked_text"]
            and event(candidate, "handoff") == event(original, "handoff"),
            "Retained player text state or logit handoff differs from the original")
    player_history = digest((player / f"{prefix}.handoff.bin").read_bytes())
    require(player_history == control["history_sha256"], "Retained player handoff history differs")
    for launch in (read(player / f"{prefix}-language.launch.json"), check_original(player / f"{prefix}-original.launch.json")):
        check_launch_input(launch, f"{prefix}.handoff.bin", player_history)
    render = run / "render"
    rendered = (render / "full.json").read_bytes()
    reference = (render / "full-original.json").read_bytes()
    timing = read(render / "full.timing.json")
    history = (render / "full.history.txt").read_bytes()
    history_hash = digest(history)
    prior = proof["previous_frames"]
    require(history.splitlines() == [f"frame {tic} {image}".encode("ascii") for tic, image in prior]
            and history_hash == proof["visible_history_sha256"], "Retained sampler history differs from the frame ledger")
    for launch in (read(render / "full.launch.json"), check_original(render / "full-original.launch.json")):
        check_launch_input(launch, "full.history.txt", history_hash)
    handoff = event(rendered, "handoff")
    final_label = f"frame {frame} {proof['indexed_sha256']}".encode("ascii")
    snapshot = digest((render / "full.text-state.bin").read_bytes())
    require(event(rendered, "config")["parked_text"] == event(reference, "history_reference")["parked_text"]
            and handoff == event(reference, "handoff")
            and handoff["index"] == len(prior) and bytes(handoff["visible_utf8"]) == final_label
            and snapshot == timing["text_state_sha256"] == event(rendered, "text_carry")["snapshot_sha256"],
            "Retained sampler state or logit handoff differs from the matched-history reference")


def verify_fused_clip(opaque, core, binding, renderer_positions):
    raw = (opaque / "core.bus.json").read_bytes()
    dispatch, clip = core["dispatch_positions"], core["clip_positions"]
    positions = dispatch + clip
    complete = event(raw, "complete")
    require(dispatch == renderer_positions["dispatch_positions"] > 0
            and clip == renderer_positions["clip_positions"] > 0 and positions <= binding["context"]
            and event(raw, "context")["n_ctx"] == binding["context"]
            and complete["charged_positions"] == positions and complete["parked_text_unchanged"] is True
            and core["fused_feedback"] == (binding | {"bus_sha256": digest(raw), "executed_positions": positions})
            and not (opaque / "core-clip.bus.json").exists(),
            "Physical fused renderer did not publish both routes from one bound stock context")


def verify_renderer(run, frame, proof, program_sha, fused_clip=None):
    """Bind retained physical topology publications to their sampler input."""
    render = run / "render"
    opaque = render / "opaque-stage"
    planes = opaque / "planes"
    core_raw = (opaque / "core.verified.json").read_bytes()
    core = json.loads(core_raw)
    screen = (opaque / "angles.screen-bank.json").read_bytes()
    clips = (opaque / "core.clips.bin").read_bytes()
    camera = core["camera"]
    post_hash = digest((run / "post-ticker.stock.json").read_bytes())
    require(core["program_sha256"] == program_sha and core["model_material_classification"] is True
            and core["model_endpoint_scale_and_step"] is True and core["suppressed"] is False
            and core["screen_bank_sha256"] == digest(screen) and core["clip_cache_sha256"] == digest(clips)
            and camera["frame"] == frame and camera["poststate_sha256"] == post_hash
            and camera["ticker_receipt_sha256"] == proof["ticker_receipt_sha256"],
            "Physical BSP and clip publications do not bind the accepted ticker and program")
    plane = read(planes / "planes.production.json")
    world = read(render / "world-input.json")
    require(plane["clip_journal_sha256"] == world["pins"]["clip_journal"] == digest(core_raw)
            and plane["clip_cache_sha256"] == world["pins"]["clip_cache"] == digest(clips),
            "Planes and overlays do not reference the same physical clip journal")
    silhouette = read(render / "silhouette.json")
    published = [*((planes, role, plane["stages"][role]["positions"]) for role in ("directory", "sweep")),
                 (render, "silhouette", silhouette["positions"])]
    if fused_clip is None:
        require("fused_feedback" not in core, "Unissued fused clip publication")
        published.extend(((opaque, "core", core["dispatch_positions"]), (opaque, "core-clip", core["clip_positions"])))
    else:
        verify_fused_clip(opaque, core, fused_clip, read(render / "renderer-trial.json")["positions"])
    for directory, role, positions in published:
        complete = event((directory / f"{role}.bus.json").read_bytes(), "complete")
        require(complete["charged_positions"] == positions > 0 and complete["parked_text_unchanged"] is True,
                f"Physical {role} route did not publish its charged work")
    for role in ("directory", "sweep"):
        path = planes / f"{role}.final.bin"
        require(digest(path.read_bytes()) == plane["stages"][role]["snapshot_sha256"], f"Physical {role} snapshot differs")
    require(digest((render / "silhouette.f16.bin").read_bytes()) == silhouette["snapshot_sha256"],
            "Physical overlay clip snapshot differs")
    sampler = render / "sampler-input"
    draw_raw = (sampler / "draws.json").read_bytes()
    plane_raw = (planes / "planes.draws.json").read_bytes()
    ingress = read(sampler / "ingress.json")
    launch = read(render / "full.launch.json")
    ingress_hash = digest((sampler / "ingress.bin").read_bytes())
    check_launch_input(launch, "draws.json", digest(draw_raw))
    check_launch_input(launch, "ingress.json", digest((sampler / "ingress.json").read_bytes()))
    check_launch_input(launch, "ingress.bin", ingress_hash)
    state = read(render / "sampler-state.json")
    require(ingress["ingress_sha256"] == ingress_hash == state["ingress_sha256"] and state["frame"] == frame
            and state["poststate_sha256"] == post_hash and state["ticker_receipt_sha256"] == proof["ticker_receipt_sha256"]
            and ingress["draws_sha256"] == digest(draw_raw) and plane["draws_sha256"] == digest(plane_raw),
            "Physical plane or sampler draw stream differs from its publication")
    draws = json.loads(draw_raw)
    for expected, paths in ((json.loads(plane_raw), {"floor", "ceiling", "sky"}),
                            (read(render / "world-draws.json"), {"world-sprite", "masked-wall"})):
        actual = [canonical_draw(row) for row in draws if row["path"] in paths]
        require(actual == [canonical_draw(row) for row in expected], "Physical sampler did not use the published draws")


class Route:
    def __init__(self, journal, database, root=ROOT, *, branch="forward", trace=None, job_id=None):
        self.journal = journal
        self.session = journal.Session(database)
        self.root = root
        plan.route_command(1021, branch)
        self.branch = branch
        self.trace = trace if trace is not None else root / "evidence/trace.native.log.gz"
        self.trace_sha256 = TRACE_SHA256 if branch == "forward" else BACKWARD_TRACE_SHA256
        self.job_id = job_id

    def open(self):
        self.session.initialize(starting_head(self.root))
        return self.session.status()

    def issue(self, worker_plan):
        head = self.session.head()
        frame, command, cursor = next_input(head, self.branch)
        pre_bytes = Path(head["carry_path"]).read_bytes()
        require(digest(pre_bytes) == head["carry_sha256"], "The accepted carry changed on disk")
        pre = json.loads(pre_bytes)
        require(pre["epoch"] == frame and pre["demo"]["offset"] == cursor, "The accepted carry has the wrong cursor")
        if frame == 1022:
            pins = pre["provenance"]["source_sha256"]
            require(pins.get("frame_run") == head["stock_frame_sha256"]
                    and pins.get("renderer_indexed") == head["history"][-1][1],
                    f"The turn requires the accepted physical {self.branch} publication")
            require(head.get("command_hex", plan.COMMANDS[0]) == plan.route_command(1021, self.branch),
                    "The turn cannot consume its sibling branch's accepted state")

        data = worker_plan.read_bytes()
        spec = json.loads(data)
        player_pin = spec.get("player_plan_sha256")
        components = spec.get("components", {})
        require(spec.get("schema") == "step4b-interactive-plan-v1"
                and spec.get("runtime") == plan.RUNTIME and spec.get("runtime_revision") == plan.REVISION
                and spec.get("base_checkpoint_sha256") == plan.BASE_CHECKPOINT_SHA256
                and spec.get("branch", "forward") == self.branch
                and spec.get("frame") == frame and spec.get("prestate_sha256") == head["carry_sha256"]
                and spec.get("interactive_command_domain") == [command]
                and isinstance(player_pin, str)
                and isinstance(components, dict)
                and all(isinstance(sha, str) and re.fullmatch(r"[0-9a-f]{64}", sha) for sha in components.values())
                and any(name.endswith("player-plan.json") and sha == player_pin for name, sha in components.items())
                and all(any(name.endswith(suffix) for name in components)
                        for suffix in (f"ticker-{frame}.manifest.json", "stock-tile.json")),
                "Worker plan does not bind the admitted stock route and its player, ticker, and renderer components")
        verified_components(spec, frame, self.journal.compare.pinned_path)
        identifier = f"{self.branch}-turn-{frame}"
        if self.job_id is not None:
            identifier = f"{self.job_id}-{identifier}"
        pending = self.session.submit(identifier, head["carry_sha256"], command, worker_plan)
        if pending["input"]["runtime_plan_sha256"] != digest(data):
            if pending["released"]:
                self.session.fail(pending["id"], pending["attempt"])
            raise ValueError("Worker plan changed during command release")
        return pending | command_binding(pending, pre)

    def accept(self, run, output):
        """Recheck one returned stock frame and derive its successor on CPU."""
        status = self.session.status()
        head, pending = status["head"], status["pending"]
        require(pending is not None, "No stock command is pending")
        frame, command, cursor = next_input(head, self.branch)
        pre_path = run / "pre-tic.json"
        pre_bytes = pre_path.read_bytes()
        stock_plan = run / "stock-plan.json"
        plan_bytes = stock_plan.read_bytes()
        require(digest(pre_bytes) == head["carry_sha256"]
                and digest(plan_bytes) == pending["input"]["runtime_plan_sha256"],
                "The returned prestate or worker plan does not match the issued stock command")
        pre = json.loads(pre_bytes)
        binding = command_binding(pending, pre)
        start = read(run / "start.json")
        proof = read(run / "frame-live.json")
        artifact_bytes = (run / "command.json").read_bytes()
        require(artifact_bytes == encode(binding["command_artifact"])
                and start.get("artifact_sha256") == binding["command_artifact_sha256"]
                and start.get("interactive_ticket_sha256") == proof.get("interactive_ticket_sha256")
                == pending["ticket_sha256"]
                and start["command"]["offset"] == cursor and start["command"]["bytes"] == command
                and proof.get("previous_frames") == head["history"],
                "The returned frame does not bind the issued command, ticket, cursor, and full history")
        bind_worker_command(pre_bytes, plan_bytes, artifact_bytes, binding["command_artifact_sha256"])
        check_frame_budget(proof)

        compare, continuation = self.journal.compare, self.journal.continuation
        spec = json.loads(plan_bytes)
        components = verified_components(spec, frame, compare.pinned_path)
        verify_ready(start, components, pending["input"])
        fused_clip = spec.get("fused_clip")
        require(start["immutable_ready"]["renderer"].get("fused_clip") == fused_clip,
                "Held renderer does not match the issued fused clip binding")
        verify_renderer(run, frame, proof, components["renderer"][1]["program_sha256"], fused_clip)
        verify_language(run, frame, proof)
        trace = self.trace
        require(digest(trace.read_bytes()) == self.trace_sha256, "The pinned branch PrBoom+ trace changed")
        rows = compare.window.read_log(trace, 1020, 1022)[0][frame]
        provenance = {
            "branch_tic": frame,
            "stock_plan_sha256": pending["input"]["runtime_plan_sha256"],
            "artifact_sha256": binding["command_artifact_sha256"],
            "original_hex": pre["demo"]["bytes"],
        }
        with patch.object(continuation, "FRAMES", (frame,)):
            physical = compare.load_publication(pre_path, run, compare.ABI, stock_plan)
            native = compare.compare_frame(physical, rows, provenance, compare.source_action_names(),
                                           compare.window.load_rom(), historical=False)
            successor = continuation.carry(pre_path, run / "post-ticker.stock.json", run / "ticker.with-hud.json",
                                           run / "render", frame=frame)
        successor["provenance"]["source_sha256"]["frame_run"] = physical["pins"]["stock_frame_sha256"]
        comparison = native | {"stock_plan_sha256": provenance["stock_plan_sha256"], "native_trace_sha256": self.trace_sha256}
        output = output / f"{frame}-attempt-{pending['attempt']}"
        output.mkdir(exist_ok=True, parents=True)
        receipt, carry = output / "native-comparison.json", output / f"pre-tic-{frame + 1}.json"
        save_exact(receipt, encode(comparison))
        save_exact(carry, continuation.encode(successor))
        return self.session.accept(pending["id"], pending["attempt"], run, receipt, carry)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--study", type=Path, required=True, help="Step 4B research tree")
    cli.add_argument("--database", type=Path, required=True)
    commands = cli.add_subparsers(dest="verb", required=True)
    commands.add_parser("open")
    commands.add_parser("status")
    issue = commands.add_parser("issue")
    issue.add_argument("worker_plan", type=Path)
    issue.add_argument("--artifact", type=Path, help="Write the exact command bytes for the worker")
    accept = commands.add_parser("accept")
    accept.add_argument("run", type=Path)
    accept.add_argument("output", type=Path)
    fail = commands.add_parser("fail")
    fail.add_argument("id")
    fail.add_argument("attempt", type=int)
    args = cli.parse_args()
    platform.uname()
    sys.addaudithook(cpu_only)
    try:
        if args.verb != "open" and not args.database.is_file():
            raise ValueError("Open the stock session first")
        route = Route(research_journal(args.study), args.database)
        if args.verb == "open":
            result = route.open()
        elif args.verb == "status":
            result = route.session.status()
        elif args.verb == "issue":
            result = route.issue(args.worker_plan)
            if args.artifact is not None:
                save_exact(args.artifact, encode(result["command_artifact"]))
        elif args.verb == "accept":
            result = route.accept(args.run, args.output)
        else:
            result = route.session.fail(args.id, args.attempt)
    except (OSError, ValueError, KeyError) as error:
        cli.error(str(error))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
