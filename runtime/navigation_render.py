"""Qualify and export the carried backward-turn stock renderer on CPU."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from runtime import clip_feedback_transport, interactive_renderer, stock_launcher
from runtime.build_forward_turn import ROOT, digest, require, save_json
from runtime.navigation_native import load_route


FRAMES = (1021, 1022)
WIDGET = ROOT / "runtime/anchor/hud.widget.json"
BRANCH = "backward"
ANCHOR = 1020
RAY_GAP_CAP = {1021: 0x900000, 1022: 0x910000}


def read(path):
    return json.loads(path.read_bytes())


def build_evidence(study, cpu, evidence):
    backward = load_route(study, "backward-turn")
    forward = load_route(study, "forward-turn")
    parent = stock_launcher.ANCHOR_PINS[stock_launcher.CARRY]
    records = []
    evidence.mkdir()
    for frame in FRAMES:
        copies = {kind: (cpu / f"{frame}-{kind}.cpu.json").read_bytes() for kind in ("pre", "post")}
        pre, post = map(json.loads, copies.values())
        require(pre["frame"] == pre["epoch"] == post["frame"] == post["epoch"] == frame,
                f"CPU renderer input has the wrong epoch at tic {frame}")
        pre_sha, post_sha = map(digest, copies.values())
        if frame == FRAMES[0]:
            require(pre_sha == parent, "Backward renderer starts from a different stock 1020 carry")
        else:
            require(pre["provenance"]["source_sha256"]["cpu_poststate"] == parent,
                    "Renderer turn input does not descend from the backward tic")
        command = stock_launcher.route_command(frame, BRANCH)
        offset = 4093 + (frame - FRAMES[0]) * 4
        require(backward.receipt["frames"][str(frame)]["command"]["raw_hex"] == command
                and pre["demo"]["offset"] == offset and post["demo"]["offset"] == offset + 4
                and post["demo"]["command"] == stock_launcher.command_fields(command),
                f"Backward renderer input has the wrong command or cursor at tic {frame}")
        record = {"frame": frame, "command_hex": command, "command_offset": offset,
                  "prestate_sha256": pre_sha, "poststate_sha256": post_sha,
                  "ray_gap_max": RAY_GAP_CAP[frame]}
        if frame == FRAMES[0]:
            record["stale_reply_control"] = [44, 58, [1546, 55, 59]]
        else:
            # The full unit includes positive and zero denominators at seg 1752.
            record["camera_x_half_cell"] = True
        records.append(record)
        for kind, raw in copies.items():
            (evidence / f"{frame}-{kind}.cpu.json").write_bytes(raw)
        parent = post_sha

    trace = backward.trace_path.read_bytes()
    require(digest(trace) == backward.trace_sha256, "Backward native trace changed while staging evidence")
    (evidence / "trace.native.log.gz").write_bytes(trace)
    indexed = forward.trace_path.with_name("frame1022.indexed").read_bytes()
    other = backward.trace_path.with_name("frame1022.indexed").read_bytes()
    different = sum(a != b for a, b in zip(indexed, other, strict=True))
    require(different > 0, "Backward then turn must differ from forward then turn")
    (evidence / "forward-turn-1022.indexed").write_bytes(indexed)
    route = {"branch": BRANCH, "anchor": ANCHOR, "frames": records, "native_trace_sha256": backward.trace_sha256,
             "branch_controls": {"forward-turn": {"frame_1022_different_pixels": different}}}
    save_json(evidence / "two-command.json", route)
    return route


def run_stage(module, *args, stdout=None):
    env = os.environ | {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    subprocess.run([sys.executable, "-B", "-m", module, *map(str, args)], cwd=ROOT, env=env, check=True, stdout=stdout)


def position_ledger(projection, geometry, topology, planes, draws, *, stock_wall_seeds=None):
    stages = draws["stages"]
    walls = stages["walls"]
    require(walls["clip"]["positions"] == topology["clip"]["positions"]
            and walls["positions"] == sum(walls[key]["positions"] for key in ("clip", "texture", "emitter")),
            "Renderer wall ledger and recurrent clip ledger disagree")
    emitter = walls["emitter"]
    wall_positions = emitter["positions"]
    if stock_wall_seeds is not None:
        wall_positions += stock_wall_seeds - emitter["seed_rows"]
    return {
        "slope": projection["positions"]["slope"],
        "atan": projection["positions"]["atan"],
        "screen_projection": projection["positions"]["screen"],
        **{name: stage["positions"] for name, stage in geometry["stages"].items()},
        "bsp_dispatch": topology["dispatcher"]["positions"],
        "recurrent_clip": topology["clip"]["positions"],
        "wall_texture": walls["texture"]["positions"],
        "wall_emitter": wall_positions,
        **{f"plane_{name}": stage["positions"] for name, stage in planes["stages"].items()},
        "world_overlay": stages["world"]["positions"],
        "screen_layers": stages["screen"]["total_positions"],
        "sampler": stages["sampler"]["positions"],
    }


def draw_receipt(output, record, draws):
    frame = record["frame"]
    path = output / "draws" / str(frame)
    sampler = draws["stages"]["sampler"]
    native = draws["native"] | {"draws_sha256": digest((path / "sampler-input/draws.json").read_bytes())}
    receipt = path / "cpu-render.json"
    frame_report = record | {
        "scope": "CPU stock circuits, exact ordered draws, per-destination stores, and indexed output",
        "sampler_positions": sampler["positions"], "row_orders": sampler["ffn_accumulation_orders"], "native": native,
    }
    if receipt.is_file():
        require(read(receipt) == frame_report, f"Existing draw receipt differs at tic {frame}")
    else:
        save_json(receipt, frame_report)
    return native


def render_report(output, route):
    manifests = {"projection": "projection/build.json", "geometry": "geometry/build.json",
                 "topology": "topology/build.json", "planes": "planes/build.json", "draws": "draws/report.json",
                 "route": "evidence/two-command.json"}
    manifests |= {f"fused_clip_{tic}": f"clip-fused-{tic}.json" for tic in FRAMES}
    tile = interactive_renderer.reference_tile()
    reciprocal = (tile / ".models/wall-reciprocal.temporary.layout.json").read_bytes()
    reciprocal_sha = read(tile / "stock-tile.json")["pins"]["reciprocal"]
    require(digest(reciprocal) == reciprocal_sha, "Retained stock wall reciprocal layout changed")
    reciprocal = json.loads(reciprocal)
    wall_seeds = reciprocal["seed_count"]
    require(wall_seeds == reciprocal["wire"]["seed"]["full_pages"], "Stock wall reciprocal seed ledger differs")
    report = {"schema": "qwen-it-run-doom.backward-render-cpu.v1", "branch": BRANCH,
              "runtime_target": stock_launcher.RUNTIME,
              "stock_execution_verified": False, "native_trace_sha256": route["native_trace_sha256"],
              "stock_wall_reciprocal_layout_sha256": reciprocal_sha,
              "files_sha256": {path: digest((output / path).read_bytes()) for path in manifests.values()}, "frames": []}
    for record in route["frames"]:
        frame = record["frame"]
        projection, geometry, topology, planes, draws = (
            interactive_renderer.frame_row(output / manifests[key], frame)
            for key in ("projection", "geometry", "topology", "planes", "draws")
        )
        clip = read(output / manifests[f"fused_clip_{frame}"])
        clip_positions = clip["dispatch_positions"] + clip["clip_positions"]
        require(clip["frame"] == frame and clip["program_sha256"] == topology["wad_program_sha256"]
                and clip["terminal_f16_sha256"] == topology["clip"]["terminal_f16_sha256"]
                and clip_positions <= clip_feedback_transport.CAP,
                f"Fused clip proof differs from the CPU renderer at tic {frame}")
        emitter = draws["stages"]["walls"]["emitter"]
        require(emitter["scales"][1] <= reciprocal["scale_max"]
                and emitter["positions"] - emitter["seed_rows"] == 38 * emitter["batches"],
                "Stock wall reciprocal envelope or per-batch charge differs from the CPU proof")
        ledger = position_ledger(projection, geometry, topology, planes, draws, stock_wall_seeds=wall_seeds)
        stock_positions = sum(ledger.values())
        cpu_positions = stock_positions - wall_seeds + emitter["seed_rows"]
        sampler = draws["stages"]["sampler"]
        native = draw_receipt(output, record, draws)
        report["frames"].append(record | {
            "positions": ledger, "renderer_positions": stock_positions, "sampler_seed_rows": sampler["seed_rows"],
            "cpu_renderer_positions": cpu_positions, "wall_reciprocal_seed_rows": wall_seeds,
            "cpu_wall_reciprocal_seed_rows": emitter["seed_rows"],
            "native": native, "camera_domain": projection["domain"], "fused_clip_ffn_rows": clip["ffn_rows"],
            "fused_clip_positions": clip_positions,
        })
    save_json(output / "render-report.json", report)
    return report


def build(study, cpu, output):
    output.mkdir()
    evidence = output / "evidence"
    route = build_evidence(study, cpu, evidence)

    def run(module, name, *extra):
        run_stage(module, "--study", study, "--output", output / name, "--evidence", evidence, *extra)

    run("runtime.build_projection", "projection")
    run("runtime.build_forward_turn", "geometry")
    run("runtime.build_topology", "topology", "--projection", output / "projection", "--geometry", output / "geometry")
    run("runtime.build_planes", "planes", "--topology", output / "topology")
    run("stock_draw.qualify", "draws", "--widget", WIDGET, "--geometry", output / "geometry",
        "--planes", output / "planes", "--topology", output / "topology")
    for frame in FRAMES:
        with (output / f"clip-fused-{frame}.json").open("x", encoding="utf-8") as receipt:
            run_stage("runtime.clip_fusion", "--study", study, "qualify", output, frame, "--evidence", evidence,
                      stdout=receipt)
    return render_report(output, route)


def link_transport(study, output):
    directory = "clip-context-4096"
    inherited = output.with_name("forward-turn-stock-b12128") / directory
    source = clip_feedback_transport.checked_bus(inherited / clip_feedback_transport.EXE, study=study)
    target = output / directory
    if target.is_dir():
        return clip_feedback_transport.checked_bus(target / source.name, study=study)
    target.mkdir()
    for name in (source.name, f"{clip_feedback_transport.STEM}.cpp", clip_feedback_transport.MANIFEST):
        os.link(inherited / name, target / name)
    return clip_feedback_transport.checked_bus(target / source.name, study=study)


def projection_models(study, binding, domains, output):
    from runtime import interactive_projection

    projection = output / "projection" / interactive_projection.MANIFEST
    two_load = output / "projection-two-load" / interactive_projection.MANIFEST
    if projection.is_file():
        with interactive_projection.bind(study, projection) as plan:
            require(plan["domains"] == domains, "Existing projection uses different camera domains")
    else:
        interactive_projection.export(projection.parent, study, binding, domains)
    if two_load.is_file():
        with interactive_projection.bind(study, projection, two_load=two_load):
            pass
    else:
        interactive_projection.export_two_load(two_load.parent, study, binding, projection)
    return projection, two_load


def clip_model(study, binding, program, output):
    manifest = output.with_suffix(".manifest.json")
    if not manifest.is_file():
        output.parent.mkdir(parents=True, exist_ok=True)
        run_stage("runtime.clip_fusion", "--study", study, "export", program, output,
                  "--original", binding["original"], "--shared", binding["language"])
    return manifest


def export(study, archive, cpu, output):
    report = read(cpu / "render-report.json")
    require(report["branch"] == BRANCH and report["stock_execution_verified"] is False
            and all(digest((cpu / path).read_bytes()) == pin for path, pin in report["files_sha256"].items()),
            "Backward renderer qualification changed")
    evidence = cpu / "evidence"
    route = read(evidence / "two-command.json")
    require(route["branch"] == BRANCH, "Backward renderer evidence has a different branch")
    reference = interactive_renderer.check_archive(archive)
    binding = read(reference / "stock-tile.json")["model_storage"]
    domains = [row["camera_domain"] for row in report["frames"]]
    projection, two_load = projection_models(study, binding, domains, output)
    transport = link_transport(study, output)
    files = [projection, two_load, transport]
    for frame in FRAMES:
        tile = output / str(frame) / "renderer"
        tile.parent.mkdir(parents=True, exist_ok=True)
        manifest = tile / "stock-tile.json"
        if not manifest.is_file():
            run_stage("runtime.interactive_renderer", "--study", study, "--archive", archive, "export",
                      "--frame", frame, "--cpu", cpu, "--tile", tile, "--projection", projection, "--evidence", evidence)
        exported = interactive_renderer.load_tile(tile)
        require(exported["branch"] == BRANCH and exported["live"]["frame"] == frame
                and exported["domain"] == domains[frame - FRAMES[0]]
                and Path(exported["live"]["projection"]) == projection
                and exported["pins"]["admission"] == interactive_renderer.frame_row(
                    cpu / "geometry/build.json", frame)["files_sha256"]["admission.json"],
                "Exported renderer tile has another branch or geometry binding")
        program = cpu / "projection" / str(frame) / "wad-program.bin"
        proof = read(cpu / f"clip-fused-{frame}.json")
        require(digest(program.read_bytes()) == proof["program_sha256"] == exported["program_sha256"],
                "Fused clip program and renderer tile differ")
        fused_manifest = clip_model(study, binding, program, tile.parent / "clip-fused/core-fused.temporary.gguf")
        require(all(proof[key] == value for key, value in read(fused_manifest).items() if key != "sha256"),
                "Exported fused clip circuit differs from the CPU proof")
        files += [manifest, fused_manifest]
    result = {"branch": BRANCH, "cpu_report_sha256": digest((cpu / "render-report.json").read_bytes()),
              "files_sha256": {str(path.relative_to(output)): digest(path.read_bytes()) for path in files}}
    save_json(output / "renderer-export.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--archive", type=Path, help="Pinned frame 1020 archive required for export")
    parser.add_argument("action", choices=("build", "export"))
    parser.add_argument("--cpu", type=Path, required=True,
                        help="CPU ticker directory for build, CPU renderer directory for export")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    study, cpu, output = args.study.resolve(strict=True), args.cpu.resolve(strict=True), args.output.resolve()
    if args.action == "export":
        if args.archive is None:
            parser.error("--archive is required for export")
        report = export(study, args.archive.resolve(strict=True), cpu, output)
    else:
        report = build(study, cpu, output)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
