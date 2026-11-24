"""Run carried BSP control packets through the stock recurrent dispatcher."""

import argparse
from contextlib import ExitStack, contextmanager, nullcontext
from importlib import import_module
import json
import os
from pathlib import Path
import platform
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np

from runtime import combat_bsp_branch as branch, combat_projection_probe as projection, combat_weapon_stock as transport
from runtime import stock_launcher
from runtime.bsp_branch import option_rows
from runtime.build_forward_turn import require, save_json
from runtime.combat_discharge_stock import GPU, pinned_model
from runtime.stock_session import digest, read
from stock_draw.bsp import terminal_packet
from stock_draw.qualify import cpu_only, encode


def load_controls(directory, states, graph):
    report = read(directory / "discharge.verified.json")
    calls_raw = (directory / "discharge.calls.json").read_bytes()
    abi = graph.abi()
    require(report["stock_execution_verified"] and report["runtime_revision"] == stock_launcher.REVISION
            and report["base_checkpoint_sha256"] == stock_launcher.BASE_CHECKPOINT_SHA256
            and report["gpu"] == GPU and report["abi"] == json.loads(json.dumps(abi))
            and report["untouched_bonsai_same_history"] and digest(calls_raw) == report["calls_sha256"],
            "BSP controls lack the pinned physical selector proof")
    index = {call["case"]: call for call in json.loads(calls_raw)}
    for name, state, pin in states:
        label = f"{name}-{state['frame']}"
        call = index[label]
        require(graph.inputs(branch.camera_from(state)) == call["operands"],
                f"The physical BSP control belongs to a different camera for {label}")
        yield label, state, pin, graph.controls(call["output"])


def stock_states(states, continuation):
    for name, state, pin in states:
        frame = state["frame"]
        terminal = frame == 1024
        directory = continuation / ("ticker" if terminal else "ticker-chain") / str(frame)
        receipt_path = directory / "ticker.verified.json"
        receipt = read(receipt_path)
        schema = "e1m4-discharge-ticker-stock-v1" if terminal else "e1m4-windup-ticker-stock-v1"
        raw = (directory / name / "post-ticker.stock.json").read_bytes()
        require(receipt["schema"] == schema and receipt["frame"] == frame
                and receipt["stock_execution_verified"] and receipt["untouched_bonsai_same_history"]
                and receipt["runtime_revision"] == stock_launcher.REVISION and receipt["gpu"] == GPU
                and receipt["base_checkpoint_sha256"] == stock_launcher.BASE_CHECKPOINT_SHA256
                and digest(raw) == receipt["cases"][name]["poststate_sha256"] == pin,
                f"Unverified physical ticker poststate for {name}-{frame}")
        yield name, json.loads(raw) | {"tail": state["tail"]}, pin


def consume_windows(admit, projection_result):
    emitted = projection_result.pop("screen_by_pc")
    return dict(zip(emitted, admit.normalize_windows(emitted.values()), strict=True))


def cpu_handoff(study, states, control_dir, output, frames, native, manifest):
    prepared = branch.setup(study, states)
    admit, frontend, angles, domain, root, code, image, points, options, graph = prepared
    dispatch = admit.live_dispatch
    engine = dispatch.build(code, model_facts=True)
    project = projection.cpu_windows(study, manifest, angles)
    output.mkdir(parents=True)
    report = {}
    for label, state, pin, control in load_controls(control_dir, states, graph):
        frame = state["frame"]
        if frame not in frames:
            continue
        camera = branch.camera_from(state)
        selected = option_rows(options, control)
        bank, reverse_bank = (project(camera, points, selected, reverse=reverse) for reverse in (False, True))
        require(bank == reverse_bank, f"Stock-layout projection depends on accumulation order at {label}")
        windows = consume_windows(admit, bank)
        args = (admit, frontend, angles, domain, root, code, points, options, engine, state, control)
        result = branch.replay_case(*args, windows=windows)
        actual = branch.check_case(result, dispatch.bsp, code, root)
        wall = next(pc for pc in actual["visits"] if code[pc][0] == dispatch.bsp.WALL
                    and code[pc][2] == actual["fragments"][0][0])
        suppressed = (0, 0, admit.screen_kernel.SUBPIXEL)
        changed = branch.replay_case(*args, windows=windows | {wall: suppressed})
        require(changed[3] != result[3] and changed[1].clip_columns != result[1].clip_columns,
                f"Changed screen terminal did not change dispatcher fragments and clip columns at {label}")
        if native:
            actual["native"] = branch.check_native(native / label.rsplit("-", 1)[0], frame, camera, result[1])
        report[label] = actual | {"poststate_sha256": pin, "projection": bank,
                                  "screen_sha256": digest(encode(windows)),
                                  "causal_window_control": {"pc": wall, "record": code[wall][2],
                                                            "original": windows[wall], "supplied": suppressed,
                                                            "changed_fragments": True, "changed_clip_columns": True}}
        print(label, bank["positions"], actual["positions"], flush=True)
    save_json(output / "projection-handoff.cpu.json", {"schema": "e1m4-projection-dispatch-cpu-v1", "cases": report,
              "program_sha256": digest(image), "projection_manifest_sha256": digest(manifest.read_bytes())})
    return report


def endpoint_sink(joined, engine, wire, scales=None):
    class EndpointClip(joined.ClipSink):
        def wall(self, scene, packet, side, back, suppress, model_flags=None):
            for col in {packet.first, packet.end - 1}:
                key = (packet.seg, col)
                if key not in self.scale_bank:
                    if scales is None:
                        self.scale_bank[key] = joined.diagnostic_scales(scene, packet.seg, col, col + 1, 0)[0]
                    else:
                        require(key in scales, f"Physical endpoint bank has no segment {packet.seg} column {col}")
                        self.scale_bank[key] = scales[key]
            super().wall(scene, packet, side, back, suppress, model_flags)

    return EndpointClip(engine, wire, scale_bank={}, source_checks=True)


@contextmanager
def stock_clips(api, models, logical, prefix, *, scales=None):
    import live_clip_join as joined

    circuit = joined.with_step.build()
    wire = joined.clips.abi(circuit)
    manifest = read(logical.with_suffix(".manifest.json"))
    require(manifest["row_sha256"] == wire["row_sha256"] == joined.with_step.row_pin(circuit),
            "Clip checkpoint does not bind the stock interpolation and carry")
    model = models.resolve(logical, manifest["sha256"])
    with api.bus(model, circuit, prefix) as engine:
        sink = endpoint_sink(joined, engine, wire, scales)
        proof = {}
        yield sink, proof
        snapshot = engine.snapshot()
        meta, _, values = api.range_run.read_snapshot(snapshot)
        indices = np.argsort(meta[:, 0])
        np.testing.assert_array_equal(meta[indices, 0], [row["terminal_position"] for row in sink.tiles])
        require(np.all(meta[indices, 4] == circuit.actions[joined.clips.TERMINAL]), "Stock clip terminal action changed")
        width, channels = joined.clips.LANES, len(joined.clips.OUT)
        np.testing.assert_array_equal(values[indices, 2, width], 1)
        np.testing.assert_array_equal(values[indices, 3, channels], 1)
        packets = np.concatenate((values[indices, 2, :width], values[indices, 3, :channels]), axis=1)
        expected = terminal_packet(sink.tiles, wire)
        np.testing.assert_array_equal(packets, np.frombuffer(expected, dtype="<f2").reshape(packets.shape))
        columns = []
        for tile, row in zip(sink.tiles, packets.astype("f4") * 256, strict=True):
            for lane, active in enumerate(row[:width]):
                if active:
                    x = tile["tile_first"] + lane
                    step = tile["scale_step"]
                    columns.append((tile["segment"], x, tile["scale"] + (x - tile["first"]) * step, step,
                                    int(row[width + lane]) - 1, int(row[2 * width + lane]) - 1))
    prefix.with_suffix(".clips.bin").write_bytes(snapshot)
    proof.update({"positions": engine.positions, "tiles": len(sink.tiles), "snapshot_sha256": digest(snapshot),
                  "terminal_f16_sha256": digest(packets.tobytes()), "columns": columns,
                  "row_sha256": wire["row_sha256"], "model_sha256": manifest["sha256"]})


def write_clip_handoff(prefix, sink, scene, entry, frame, camera, program_sha256):
    path = prefix.with_suffix(".handoff.json")
    endpoint_image = b"".join(struct.pack("<HBI", seg, x, value) for (seg, x), value in sorted(sink.scale_bank.items()))
    prefix.with_suffix(".scales.bin").write_bytes(endpoint_image)
    clip = entry["stock_clip"]
    endpoint = entry.get("endpoint")
    save_json(path, {"schema": "e1m4-recurrent-clip-handoff-v1", "frame": frame, "camera": camera,
              "poststate_sha256": entry["poststate_sha256"], "program_sha256": program_sha256,
              "clip_cache_sha256": clip["snapshot_sha256"], "clip_bus_sha256": clip["bus_sha256"],
              "clip_positions": clip["positions"], "dispatch_positions": entry["positions"],
              "fragments": entry["fragments"], "wall_ranges": entry["wall_ranges"],
              "tiles": sink.tiles, "leaf_events": sink.leaves,
              "screen_state": {"top_clip": scene.top_clip, "bottom_clip": scene.bottom_clip, "solid": scene.solid},
              "scale_provenance": "physical distance and endpoint scale" if endpoint else "source endpoint arithmetic",
              "endpoint_input": endpoint, "scale_bank_sha256": digest(endpoint_image),
              "projection": entry.get("projection", {}).get("screen_sha256")})
    return digest(path.read_bytes())


def verify_bus(api, prefix, positions, untouched):
    path = prefix.with_suffix(".bus.json")
    observed = api.receipt(path)
    done = observed["complete"]
    require(0 < positions == done["charged_positions"] <= stock_launcher.FRAME_TARGET["positions"]
            and done["parked_text_unchanged"] and observed["parked"]["text"] == untouched["parked"]["text"]
            and observed["handoff"] == untouched["handoff"]
            and f"using device CUDA0 ({GPU})".encode() in prefix.with_suffix(".stderr.log").read_bytes(),
            f"Stock feedback receipt differs for {prefix.name}")
    return digest(path.read_bytes())


def retained_geometry(screen_dir, scale_dir, program_sha256):
    screen_path = screen_dir / "dispatch.verified.json"
    scale_path = scale_dir / "endpoint-scale.verified.json"
    previous, stock = read(screen_path), read(scale_path)
    screen_sha, scale_sha = digest(screen_path.read_bytes()), digest(scale_path.read_bytes())
    require(previous["schema"] == "e1m4-recurrent-dispatch-stock-v1"
            and stock["schema"] == "e1m4-endpoint-scale-stock-v1" and stock["stock_execution_verified"]
            and previous["runtime_revision"] == stock["runtime_revision"] == stock_launcher.REVISION
            and previous["gpu"] == stock["gpu"] == GPU
            and previous["untouched_bonsai_same_history"] and stock["untouched_bonsai_same_history"]
            and previous["program_sha256"] == program_sha256 and stock["input_dispatch_sha256"] == screen_sha,
            "Retained stock endpoint bank does not belong to this physical projection and WAD program")

    def case(label, camera, pin):
        screen = previous["cases"][label]["projection"]
        endpoint = stock["cases"][label]
        windows_path = screen_dir / f"{label}-projection.screen.json"
        windows_raw = windows_path.read_bytes()
        bank = json.loads(windows_raw)
        scales_raw = (scale_dir / f"{label}.scales.bin").read_bytes()
        basis_raw = (scale_dir / f"{label}.basis.bin").read_bytes()
        require(digest(windows_raw) == screen["screen_sha256"]
                and digest(scales_raw) == endpoint["scale_bank_sha256"] and digest(basis_raw) == endpoint["basis_sha256"]
                and bank["program_sha256"] == program_sha256 and bank["camera"] == camera
                and bank["poststate_sha256"] == endpoint["poststate_sha256"] == pin,
                f"Retained physical geometry changed for {label}")
        windows = {int(pc): tuple(row) for pc, row in bank["screen_by_pc"].items()}
        scales = {(seg, x): val for seg, x, val in struct.iter_unpack("<HBI", scales_raw)}
        require(len(scales) == endpoint["scale_cells"] == len(scales_raw) // struct.calcsize("<HBI"),
                f"Retained physical scale bank keys differ for {label}")
        return windows, scales, windows_raw, screen | {"dispatch_receipt_sha256": screen_sha}, {
            key: endpoint[key] for key in ("positions", "charged_positions", "scale_bank_sha256", "basis_sha256")
        } | {"receipt_sha256": scale_sha}

    return case


def run(study, states, control_dir, output, frames, trace_dir, clip_model=None, *,
        projection_model=None, screen_proof=None, endpoint_proof=None):
    require((screen_proof is None) == (endpoint_proof is None)
            and (screen_proof is None or (clip_model is not None and projection_model is None)),
            "Retained endpoint replay requires its physical screen and clip checkpoint")
    setup = branch.setup(study, states)
    admit, frontend, angles, domain, root, code, image, points, options, graph = setup
    controls = [control for control in load_controls(control_dir, states, graph) if control[1]["frame"] in frames]
    dispatch = admit.live_dispatch
    circuit = dispatch.build(code, model_facts=True)
    require(len(circuit.rows) <= dispatch.stock.FFN, "Threaded WAD dispatcher exceeds the stock FFN")
    api, models, requests = map(import_module, ("stock_dispatch", "stock_models", "plane_requests"))
    base, shared = pinned_model(api)
    api.range_run.library_pins()
    fields = (*dispatch.IDENTITY, "selected_first", "selected_end")
    wire = {"draft_count": len(circuit.actions), "score_lanes": list(range(dispatch.stock.SCORE, dispatch.stock.SCORE + 7)),
            "terminal_action": circuit.actions["wall_reply"],
            "request": {"group": 3, "gain": 256, "tag_channel": len(fields)}}
    output.mkdir(parents=True, exist_ok=False)
    (output / "wad-program.bin").write_bytes(image)
    program_sha256 = digest(image)
    replay_banks = retained_geometry(screen_proof, endpoint_proof, program_sha256) if screen_proof else None
    environment = api.environment()
    environment.pop("QWENPU_RENDER_DEFER_LANGUAGE", None)
    ports = api.PORTS | {"camera_base_side", "camera_equal", "camera_on_byte"}
    results = {}
    with TemporaryDirectory(prefix="discharge-dispatch-", dir=transport.STORAGE) as stage:
        logical = Path(stage) / "dispatch.gguf"
        with patch.object(models, "SHARED", shared):
            split = models.build_split(logical, requests.packet_weights(circuit, wire, fields),
                                       original=base, draft_count=wire["draft_count"])
        require(split["verified_base_sha256"] == stock_launcher.BASE_CHECKPOINT_SHA256
                and Path(split["language"]["path"]).samefile(shared), "Dispatcher export changed Bonsai language")
        model = models.resolve(logical, split["original_monolith_sha256"])
        with api.range_run.hardware_lock(), patch.multiple(api, PORTS=ports, environment=lambda: environment), ExitStack() as stack:
            if clip_model is not None or projection_model is not None:
                from projection_transport import CAP, checked_bus
                from runtime.interactive_renderer import compact_feedback

                executable = checked_bus(study / "renderer/projection-ctx2048/projection_feedback_ctx2048.exe")
                stack.enter_context(compact_feedback(api, executable, CAP))
            project = stack.enter_context(projection.stock_windows(study, projection_model, angles)) if projection_model else None
            receipt = output / "untouched.bus.json"
            with (output / "untouched.stderr.log").open("wb") as stderr:
                subprocess.run((api.BUS, "--reference", api.NATIVE.RUNTIME, base, receipt), check=True, timeout=45,
                               env=environment, stdout=subprocess.DEVNULL, stderr=stderr,
                               creationflags=subprocess.CREATE_NO_WINDOW)
            untouched = api.receipt(receipt)
            for label, state, pin, control in controls:
                prefix = output / label
                clip_prefix = output / (label + "-clip")
                started = perf_counter()
                camera = branch.camera_from(state)
                bank = windows = scales = endpoint = None
                if project:
                    projection_prefix = output / f"{label}-projection"
                    selected = option_rows(options, control)
                    bank = project(camera, projection_prefix, points, selected)
                    windows = consume_windows(admit, bank)
                    require(bank["charged_positions"] == sum(bank["positions"].values()), "Projection position ledger differs")
                    bank["bus_sha256"] = {role: verify_bus(api, output / f"{projection_prefix.name}-{role}", positions,
                                                          untouched) for role, positions in bank["positions"].items()}
                    screen_path = projection_prefix.with_suffix(".screen.json")
                    save_json(screen_path, {"camera": camera, "poststate_sha256": pin,
                              "program_sha256": program_sha256, "screen_by_pc": windows,
                              "selected_options_sha256": digest(encode(selected)), "stock_projection": bank})
                    bank["screen_sha256"] = digest(screen_path.read_bytes())
                if replay_banks:
                    windows, scales, screen_raw, bank, endpoint = replay_banks(label, camera, pin)
                    (output / f"{label}-projection.screen.json").write_bytes(screen_raw)
                dispatch_started = perf_counter()
                clips = stock_clips(api, models, clip_model, clip_prefix, scales=scales) if clip_model else nullcontext((None, {}))
                with api.bus(model, circuit, prefix) as engine, clips as (sink, clip_proof):
                    ready = perf_counter()
                    result = branch.replay_case(admit, frontend, angles, domain, root, code, points, options,
                                                engine, state, control, sink=sink, windows=windows)
                    elapsed = perf_counter() - ready
                dispatch_bus_sha = verify_bus(api, prefix, engine.positions, untouched)
                logical_result = branch.check_case(result, dispatch.bsp, code, root)
                require(engine.positions == logical_result["positions"], f"Stock dispatcher charge differs for {label}")
                entry = logical_result | {
                    "poststate_sha256": pin, "stock_ready_seconds": ready - dispatch_started,
                    "stock_dispatch_wall_seconds": elapsed, "max_feedback_residue": engine.highest_residue,
                    "dispatch_bus_sha256": dispatch_bus_sha,
                }
                if bank:
                    entry["projection"] = bank
                if endpoint:
                    entry["endpoint"] = endpoint
                if clip_model:
                    clip_proof["bus_sha256"] = verify_bus(api, clip_prefix, clip_proof["positions"], untouched)
                    require(clip_proof.pop("columns") == result[1].clip_columns,
                            f"Stock retained columns differ from the source check at {label}")
                    entry["stock_clip"] = clip_proof
                entry["handoff_positions"] = (engine.positions + clip_proof.get("positions", 0)
                                              + (bank["charged_positions"] if project else 0))
                require(entry["handoff_positions"] <= stock_launcher.FRAME_TARGET["positions"],
                        f"Projection-dispatch handoff exceeds frame positions at {label}")
                if endpoint:
                    entry["linked_render_positions"] = (
                        entry["handoff_positions"] + bank["charged_positions"] + endpoint["charged_positions"])
                    require(entry["linked_render_positions"] <= stock_launcher.FRAME_TARGET["positions"],
                            f"Joined retained geometry and live clip exceed frame positions at {label}")
                if trace_dir:
                    entry["native"] = branch.check_native(trace_dir / label.rsplit("-", 1)[0], state["frame"],
                                                          camera, result[1])
                if clip_model:
                    clip_proof["handoff_sha256"] = write_clip_handoff(clip_prefix, sink, result[1], entry, state["frame"],
                                                                     camera, program_sha256)
                entry["handoff_wall_seconds"] = perf_counter() - started
                require(entry["handoff_wall_seconds"] <= stock_launcher.FRAME_TARGET["seconds"],
                        f"Projection-dispatch handoff exceeds frame time at {label}")
                save_json(prefix.with_suffix(".candidate.json"), entry)
                results[label] = entry
    report = {"schema": "e1m4-recurrent-dispatch-stock-v1", "runtime_revision": stock_launcher.REVISION,
              "gpu": GPU, "scope": {"control_and_dispatch": "physical BSP controls and recurrent PCs",
                                    "screen": "physical slope, atan and screen" if project or replay_banks else "source projection",
                                    "clip": "physical recurrent clip and interpolation" if clip_model else "source clip",
                                    "endpoint_scales": ("retained physical distance and endpoint scale"
                                                        if replay_banks else "source endpoint arithmetic")},
              "whole_frame_stock_verified": False, "program_sha256": program_sha256, "ffn_rows": len(circuit.rows),
              "model_sha256": split["original_monolith_sha256"], "untouched_bonsai_same_history": True,
              "physical_selector_sha256": digest((control_dir / "discharge.verified.json").read_bytes()), "cases": results}
    save_json(output / "dispatch.verified.json", report)
    return results


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("study", "carry", "discharge", "control", "output"):
        cli.add_argument(f"--{key}", type=Path, required=True)
    cli.add_argument("--native", type=Path)
    cli.add_argument("--clip-model", type=Path)
    cli.add_argument("--projection-model", type=Path)
    cli.add_argument("--screen-proof", type=Path, help="Reuse verified physical projection windows")
    cli.add_argument("--endpoint-proof", type=Path, help="Consume verified physical endpoint and basis banks")
    cli.add_argument("--ticker-continuation", type=Path, help="Read the sealed emitted stock ticker poststates")
    cli.add_argument("--cpu-projection", action="store_true", help="Check projection-to-dispatch causality on the CPU layout")
    cli.add_argument("--frame", type=int, choices=(1021, 1022, 1023, 1024), action="append", required=True)
    args = cli.parse_args()
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    if args.cpu_projection:
        require(args.projection_model is not None, "CPU projection requires the model layout manifest")
        platform.uname()
        sys.addaudithook(cpu_only)
    states = list(branch.load_states(args.carry, args.discharge))
    if args.ticker_continuation:
        states = list(stock_states(states, args.ticker_continuation))
    # The selector graph is built over the original eight-pose hull. The
    # dispatcher uses that same immutable WAD program for both cases.
    scope = (args.study, states, args.control, args.output, set(args.frame), args.native)
    if args.cpu_projection:
        results = cpu_handoff(*scope, args.projection_model)
    else:
        results = run(*scope, args.clip_model, projection_model=args.projection_model,
                      screen_proof=args.screen_proof, endpoint_proof=args.endpoint_proof)
    print({case: row["positions"] for case, row in results.items()}, flush=True)


if __name__ == "__main__":
    main()
