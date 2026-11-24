"""Run carried BSP control packets through the stock recurrent dispatcher."""

import argparse
from contextlib import ExitStack, contextmanager, nullcontext
from importlib import import_module
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np

from runtime import combat_bsp_branch as branch, combat_weapon_stock as transport, stock_launcher
from runtime.build_forward_turn import require, save_json
from runtime.combat_discharge_stock import GPU, pinned_model
from runtime.stock_session import digest, read
from stock_draw.bsp import terminal_packet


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


def endpoint_sink(joined, engine, wire):
    class EndpointClip(joined.ClipSink):
        def wall(self, scene, packet, side, back, suppress, model_flags=None):
            self.scale_bank = {(packet.seg, col): joined.diagnostic_scales(scene, packet.seg, col, col + 1, 0)[0]
                               for col in {packet.first, packet.end - 1}}
            super().wall(scene, packet, side, back, suppress, model_flags)

    return EndpointClip(engine, wire, scale_bank={}, source_checks=True)


@contextmanager
def stock_clips(api, models, logical, prefix):
    import live_clip_join as joined

    circuit = joined.with_step.build()
    wire = joined.clips.abi(circuit)
    manifest = read(logical.with_suffix(".manifest.json"))
    require(manifest["row_sha256"] == wire["row_sha256"] == joined.with_step.row_pin(circuit),
            "Clip checkpoint does not bind the stock interpolation and carry")
    model = models.resolve(logical, manifest["sha256"])
    with api.bus(model, circuit, prefix) as engine:
        sink = endpoint_sink(joined, engine, wire)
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


def run(study, states, control_dir, output, frames, trace_dir, clip_model=None):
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
            if clip_model is not None:
                from projection_transport import CAP, checked_bus
                from runtime.interactive_renderer import compact_feedback

                executable = checked_bus(study / "renderer/projection-ctx2048/projection_feedback_ctx2048.exe")
                stack.enter_context(compact_feedback(api, executable, CAP))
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
                clips = stock_clips(api, models, clip_model, clip_prefix) if clip_model else nullcontext((None, {}))
                with api.bus(model, circuit, prefix) as engine, clips as (sink, clip_proof):
                    ready = perf_counter()
                    result = branch.replay_case(admit, frontend, angles, domain, root, code, points, options,
                                                engine, state, control, sink=sink)
                    elapsed = perf_counter() - ready
                observed = api.receipt(prefix.with_suffix(".bus.json"))
                done = observed["complete"]
                logical_result = branch.check_case(result, dispatch.bsp, code, root)
                require(0 < engine.positions == logical_result["positions"] == done["charged_positions"]
                        <= stock_launcher.FRAME_TARGET["positions"] and done["parked_text_unchanged"]
                        and observed["parked"]["text"] == untouched["parked"]["text"]
                        and observed["handoff"] == untouched["handoff"]
                        and f"using device CUDA0 ({GPU})".encode() in prefix.with_suffix(".stderr.log").read_bytes(),
                        f"Stock dispatcher receipt differs for {label}")
                entry = logical_result | {
                    "poststate_sha256": pin, "stock_ready_seconds": ready - started,
                    "stock_dispatch_wall_seconds": elapsed, "max_feedback_residue": engine.highest_residue,
                }
                if clip_model:
                    receipt = api.receipt(clip_prefix.with_suffix(".bus.json"))
                    require(receipt["complete"]["charged_positions"] == clip_proof["positions"]
                            and receipt["parked"]["text"] == untouched["parked"]["text"]
                            and receipt["handoff"] == untouched["handoff"]
                            and f"using device CUDA0 ({GPU})".encode() in clip_prefix.with_suffix(".stderr.log").read_bytes(),
                            "Stock clip position or language proof differs")
                    require(clip_proof.pop("columns") == result[1].clip_columns,
                            f"Stock retained columns differ from the source check at {label}")
                    entry["stock_clip"] = clip_proof
                save_json(prefix.with_suffix(".candidate.json"), entry)
                if trace_dir:
                    entry["native"] = branch.check_native(trace_dir / label.rsplit("-", 1)[0], state["frame"],
                                                          branch.camera_from(state), result[1])
                results[label] = entry
    report = {"schema": "e1m4-recurrent-dispatch-stock-v1", "runtime_revision": stock_launcher.REVISION,
              "gpu": GPU, "scope": ("Physical BSP controls, PCs, recurrent clip and interpolation with source screen and scales"
                                    if clip_model else "Physical BSP controls and recurrent PCs with source screen and clip"),
              "whole_frame_stock_verified": False, "program_sha256": digest(image), "ffn_rows": len(circuit.rows),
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
    cli.add_argument("--frame", type=int, choices=(1021, 1022, 1023, 1024), action="append", required=True)
    args = cli.parse_args()
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    states = list(branch.load_states(args.carry, args.discharge))
    # The selector graph is built over the original eight-pose hull. The
    # dispatcher uses that same immutable WAD program for both cases.
    results = run(args.study, states, args.control, args.output, set(args.frame), args.native, args.clip_model)
    print({case: row["positions"] for case, row in results.items()}, flush=True)


if __name__ == "__main__":
    main()
