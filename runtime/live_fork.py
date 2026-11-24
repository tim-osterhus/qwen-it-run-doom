"""Run one admitted Odysseus move from the shared stock E1M4 fork."""

import argparse
import base64
from contextlib import redirect_stdout
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch


STUDY = (Path(__file__).resolve().parents[2] / "qwenpu-bonsai/work/stock-speed-study/stage5-portability"
         / "native4b/frontier/rethink/frame1000-stock-render/step4b")
EVIDENCE = Path.home() / ".codex/qwenpu-step4b-evidence/frozen-window-v2"
CLIP_TRANSPORT = (EVIDENCE.parent / "model-storage/forward-turn-stock-b12128/clip-context-4096"
                  / "clip_feedback_ctx4096.exe")
ANCHOR_TIC = 1012
PLAN_SHA256 = "885ea9076ed11dc49c2a66d8d4e341af00012a2aad188c1bf363996460d756d5"
ANCHOR_STATE_SHA256 = "c1768f59d19f719754cc0f5f73159af0102d71c2e88c49b404099ee3e938b43a"
ANCHOR_RUN_SHA256 = "0d7e2f51bd4636de3a3a237632f8d719d1d0acd8be49d20baaaa4180e9084be9"
ANCHOR_TEXT_SHA256 = "9de15b82d321d7c2337d778460d7bfeae15000ba123314d62f5dac2d999b9a8e"
ANCHOR_REFERENCE_SHA256 = "5950bec267fd7d515ad0ead8ed78dee2b103dbd7a1753617cd6a6edbc16d7eee"
ARTIFACT_SHA256 = "b926afe69ed3a88d087b9e8a19e0ff04186547e56b0f1a26f39aa96d9726ab06"
TRACES = {
    "forward": ("baseline-1003-1014", "081759c6f71fe0f5385d8bfa7311dc93335b2903bcba2eccaac2bbf3826d71cb"),
    "lower-thrust": ("heldout-1013-v2", "a8d53da212c5d3f4541be0a85810e62a3dd25c7dc20051248f70d571a482cdfc"),
}
COMMANDS = {"forward": "32000100", "lower-thrust": "31000100", "continue": "32000100"}
ACTIONS = {
    1012: [{"id": "forward", "label": "Forward"}, {"id": "lower-thrust", "label": "Lower thrust"}],
    1013: [{"id": "continue", "label": "Continue"}],
    1014: [],
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def checked(path, expected):
    require(digest(path) == expected, f"Pinned fork input changed at {path}")
    return path


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")


def event(kind, **fields):
    print(json.dumps({"type": kind, **fields}, separators=(",", ":")), flush=True)


def announce(message):
    event("progress", message=message)


def published(run, proof_sha):
    proof = read(checked(run / "frame-live.json", proof_sha))
    indexed = checked(run / "render/full.indexed", proof["indexed_sha256"]).read_bytes()
    require(len(indexed) == 4000 and proof["within_limits"] and proof["stock_plan_sha256"] == PLAN_SHA256
            and proof["player_language"]["untouched_language_handoff"] is True,
            "Fork frame did not publish the verified stock image and language handoff")
    return proof, base64.b64encode(indexed).decode("ascii")


def anchor(evidence):
    proof, indexed = published(evidence / "frame-1012-v1", ANCHOR_RUN_SHA256)
    state = read(checked(evidence / "pre-tic-1013.json", ANCHOR_STATE_SHA256))
    pins = state["provenance"]["source_sha256"]
    require(proof["frame"] == ANCHOR_TIC and state["epoch"] == ANCHOR_TIC + 1
            and pins["frame_run"] == ANCHOR_RUN_SHA256 and pins["renderer_indexed"] == proof["indexed_sha256"]
            and pins["frozen_stock_plan"] == PLAN_SHA256, "Fork anchor does not bind its physical predecessor")
    return {"frame": ANCHOR_TIC, "indexed_b64": indexed, "actions": ACTIONS[ANCHOR_TIC],
            "state_sha256": ANCHOR_STATE_SHA256}


def prefix_runs(evidence):
    return [evidence / (f"frame-{tic}-v2" if tic == 1011 else f"frame-{tic}-v1")
            for tic in range(1003, ANCHOR_TIC + 1)]


def export_clips(study, output):
    from runtime.clip_fusion import export
    from stock_draw.qualify import bind_sources

    bind_sources(study)
    from extended_tile import read_admission

    frozen = read(checked(study / "frozen-stock-window-v2.json", PLAN_SHA256))
    output.mkdir(parents=True, exist_ok=False)
    for frame in (1013, 1014):
        components = frozen["frames"][str(frame)]["components"]
        spec, = (name for name in components if name.endswith("stock-tile.json"))
        tile = checked(study.parent / spec, components[spec])
        binding = read(tile)["model_storage"]
        _, _, _, image, *_ = read_admission(tile.with_name("admission.json"))
        require(sha256(image).hexdigest() == read(tile)["program_sha256"], "Fork renderer WAD program changed")
        directory = output / str(frame)
        directory.mkdir()
        result = export(directory / "core-fused.temporary.gguf", image, original=Path(binding["original"]),
                        shared=Path(binding["language"]))
        print(f"Tic {frame} fused {result['ffn_rows']} FFN rows in {result['sha256']}", flush=True)


def prepare_fixture(evidence, output):
    """Create a private view of the accepted prefix and restore its last text cache."""
    source_anchor = anchor(evidence)
    runs = prefix_runs(evidence)
    prior = runs[-1] / "render"
    launch = read(checked(prior / "full-original.launch.json", ANCHOR_REFERENCE_SHA256))
    args = launch["argv"]
    reference = args.index("--reference")
    probe, runtime, base = map(Path, (args[reference - 1], *args[reference + 1:reference + 3]))
    for path in (probe, runtime / "llama.dll", base):
        checked(path, launch["sha256"][str(path)])

    output.mkdir(parents=True, exist_ok=False)
    for name in ("pre-tic-1013.json", "frozen-command.json"):
        (output / name).hardlink_to(evidence / name)
    for run in runs:
        files = (run.rglob("*") if run == runs[-1] else
                 [run / name for name in ("frame-live.json", "render/full.json", "render/full.indexed")])
        for source in files:
            if source.is_file():
                target = output / source.relative_to(evidence)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.hardlink_to(source)
    snapshot = output / prior.relative_to(evidence) / "full.text-state.bin"
    if not snapshot.is_file():
        proof = read(runs[-1] / "frame-live.json")
        visible = [*proof["previous_frames"], [ANCHOR_TIC, proof["indexed_sha256"]]]
        history = output / "restore-history.txt"
        history.write_bytes("".join(f"frame {tic} {sha}\n" for tic, sha in visible).encode("ascii"))
        with (output / "restore-text.jsonl").open("xb") as log, (output / "restore-text.stderr.log").open("xb") as errors:
            subprocess.run([probe, "--text-state-check", runtime, base, history, snapshot], check=True, timeout=100,
                           env=os.environ | {"CUDA_VISIBLE_DEVICES": "0"}, stdout=log, stderr=errors)
        report, = [json.loads(row) for row in (output / "restore-text.jsonl").read_bytes().splitlines()
                   if row.startswith(b"{")]
        require(report["snapshot_sha256"] == ANCHOR_TEXT_SHA256 and report["next_exact"] is True,
                "Fork text restore differs from the accepted anchor")
    checked(snapshot, ANCHOR_TEXT_SHA256)
    require(anchor(output) == source_anchor, "The private fork fixture changed the accepted anchor")


def parent_input(head_path, choice, evidence, plan, driver):
    head = read(head_path)
    frame = head["frame"]
    history = prefix_runs(evidence)
    if frame == ANCHOR_TIC:
        require(head == anchor(evidence) and choice in TRACES, "Choice is outside the accepted fork anchor")
        return evidence / "pre-tic-1013.json", history, choice
    require(frame == 1013 and choice == "continue" and head["branch"] in TRACES
            and head["actions"] == ACTIONS[1013], "Choose Continue from an accepted fork result")
    job = head_path.parent
    run = job / "stock"
    proof, indexed = published(run, head["proof_sha256"])
    comparison = read(checked(job / "native-comparison.json", head["native_sha256"]))
    require(proof["frame"] == frame and proof["prestate_sha256"] == ANCHOR_STATE_SHA256
            and head["indexed_b64"] == indexed and comparison["stock_frame_sha256"] == head["proof_sha256"]
            and comparison["native_trace_sha256"] == TRACES[head["branch"]][1]
            and comparison["command_hex"] == COMMANDS[head["branch"]], "Fork child does not bind its native comparison")
    pre = checked(job / "pre-tic-1014.json", head["state_sha256"])
    require(pre.read_bytes() == driver.encode(driver.successor(run / "pre-tic.json", run, stock_plan=plan)),
            "Fork follow-up did not consume the branch's published stock carry")
    return pre, [*history, run], head["branch"]


def compare_output(compare, study, plan, run, branch, choice, artifact_sha):
    capture, pin = TRACES[branch]
    trace = checked(study / "oracle" / capture / "trace.native.log.gz", pin)
    publication = compare.load_publication(run / "pre-tic.json", run, compare.ABI, plan)
    frame = publication["frame"]
    require(publication["command_hex"] == COMMANDS[choice], "Physical F16 command differs from the issued choice")
    provenance = {"branch_tic": 1013, "original_hex": COMMANDS["forward"], "artifact_sha256": ARTIFACT_SHA256,
                  "stock_plan_sha256": PLAN_SHA256} if branch == "lower-thrust" else {}
    require(publication["start"].get("artifact_sha256") == artifact_sha, "Live release used a different command artifact")
    rows = compare.window.read_log(trace, 1003, 1014)[0][frame]
    native = compare.compare_frame(publication, rows, provenance, compare.source_action_names(),
                                   compare.window.load_rom(), historical=False, baseline=(branch == "forward"))
    return native | {"native_trace_sha256": pin, "stock_plan_sha256": PLAN_SHA256, "branch": branch}


def execute(study, evidence, head_path, choice, output):
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    sys.path[:0] = [str(study.parent), str(study / "oracle")]
    from step4b import frame_live as driver
    from step4b.oracle import compare_candidate as compare

    plan = checked(study / "frozen-stock-window-v2.json", PLAN_SHA256)
    pre, history, branch = parent_input(head_path, choice, evidence, plan, driver)
    frame = read(pre)["epoch"]
    setup = read(plan)["frames"][str(frame)]
    paths = setup["components"]
    manifests = Path(os.getenv("DOOM_FORK_RENDER_MODELS", evidence.parent / "fused-models"))
    manifest = manifests / str(frame) / "core-fused.temporary.manifest.json"
    transport = Path(os.getenv("DOOM_FORK_CLIP_TRANSPORT", CLIP_TRANSPORT))
    renderer = Path(__file__).with_name("live_fork_renderer.py").resolve(strict=True)

    def component(suffix):
        name, = (name for name in paths if name.endswith(suffix))
        return driver.ROOT / name

    output.mkdir(parents=True, exist_ok=True)
    require(not any(output.iterdir()), "Each stock command requires a fresh output directory")
    release = {"job_id": output.name, "command": choice, "command_hex": COMMANDS[choice], "frame": frame,
               "accepted_head_sha256": digest(head_path), "prestate_sha256": digest(pre),
               "fused_manifest_sha256": digest(manifest), "clip_transport_sha256": digest(transport)}
    request = output / "request.json"
    save(request, release)
    run = output / "stock"
    artifact = checked(evidence / "frozen-command.json", ARTIFACT_SHA256) if choice == "lower-thrust" else None
    artifact_sha = ARTIFACT_SHA256 if artifact is not None else None

    def logged_stage(script, *args):
        subprocess.run((sys.executable, "-B", str(script), *map(str, args)), cwd=driver.ROOT,
                       check=True, timeout=240, stdout=sys.stderr)

    hold_worker = driver.hold_worker

    def hold(role, script, log, *args, environment=None):
        if role == "renderer":
            script = renderer
            environment = (environment or {}) | {"DOOM_FORK_STUDY": str(study),
                           "DOOM_FORK_FUSED_CLIP": str(manifest.resolve(strict=True)),
                           "DOOM_FORK_CLIP_FEEDBACK_TRANSPORT": str(transport.resolve(strict=True))}
        return hold_worker(role, script, log, *args, environment=environment)

    announce("Preparing stock Prism b12128")
    with redirect_stdout(sys.stderr), patch.multiple(driver, stage=logged_stage, hold_worker=hold):
        result = driver.run(SimpleNamespace(
            pre=pre, output=run, previous=history, stock_plan=plan, text_anchor=None,
            player_plan=component("player-plan.json"), ticker_script=component(f"ticker_{frame}.py"),
            tile=component("stock-tile.json").parent, bounded_reciprocal=setup["bounded_reciprocal"],
            serial_projection=setup["serial_projection"], projection_bus=driver.ROOT / setup["projection_bus"],
            artifact=artifact, artifact_sha256=artifact_sha,
        ))
    require(0 < result["charged_positions"] <= 17_000 and 0 < result["wall_seconds"] <= 90,
            "Stock frame exceeded the 17,000-position or 90-second target")
    core = read(run / "render/opaque-stage/core.verified.json")["fused_feedback"]
    require(core["manifest_sha256"] == release["fused_manifest_sha256"]
            and core["transport_sha256"] == release["clip_transport_sha256"],
            "Clip publication differs from the command's fused renderer binding")
    announce("Comparing the live frame with PrBoom+")
    comparison = compare_output(compare, study, plan, run, branch, choice, artifact_sha)
    comparison_path = output / "native-comparison.json"
    save(comparison_path, comparison)
    proof_sha = digest(run / "frame-live.json")
    proof, indexed = published(run, proof_sha)
    if frame == 1013:
        carry = output / "pre-tic-1014.json"
        carry.write_bytes(driver.encode(driver.successor(pre, run, stock_plan=plan)))
        state_sha = digest(carry)
    else:
        state_sha = comparison["poststate_sha256"]
    public = {"frame": frame, "indexed_b64": indexed, "state_sha256": state_sha,
              "positions": proof["charged_positions"], "wall_seconds": proof["wall_seconds"]}
    save(output / "accepted-head.json", public | {"branch": branch, "actions": ACTIONS[frame],
         "proof_sha256": proof_sha, "native_sha256": digest(comparison_path), "request_sha256": digest(request),
         "job_id": output.name, "command": choice, "parent_state_sha256": release["prestate_sha256"]})
    event("result", head="accepted-head.json", job_id=output.name, command=choice,
          parent_state_sha256=release["prestate_sha256"], **public)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=Path(os.getenv("DOOM_FORK_STUDY", STUDY)))
    parser.add_argument("--evidence", type=Path, default=Path(os.getenv("DOOM_FORK_EVIDENCE", EVIDENCE)))
    tools = parser.add_mutually_exclusive_group()
    tools.add_argument("--prepare-fixture", type=Path)
    tools.add_argument("--make-anchor", type=Path)
    tools.add_argument("--export-clips", type=Path)
    parser.add_argument("--head", type=Path)
    parser.add_argument("--command", choices=COMMANDS)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.export_clips:
        if args.head or args.command or args.output:
            parser.error("Use --export-clips by itself")
        export_clips(args.study.resolve(strict=True), args.export_clips.resolve())
        return
    evidence = args.evidence.resolve(strict=True)
    if args.prepare_fixture:
        if args.head or args.command or args.output:
            parser.error("Use --prepare-fixture by itself")
        prepare_fixture(evidence, args.prepare_fixture.resolve())
    elif args.make_anchor:
        if args.head or args.command or args.output:
            parser.error("Use --make-anchor by itself")
        save(args.make_anchor, anchor(evidence))
    elif args.head and args.command and args.output:
        execute(args.study.resolve(strict=True), evidence, args.head.resolve(strict=True), args.command, args.output.resolve())
    else:
        parser.error("Use --make-anchor or pass --head, --command and --output")


if __name__ == "__main__":
    main()
