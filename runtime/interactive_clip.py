"""Run live BSP dispatch and recurrent clipping in one stock context."""

from contextlib import contextmanager
import json
import struct
from unittest.mock import patch

import numpy as np

from runtime import clip_feedback_transport, clip_fusion
from runtime.build_forward_turn import digest, require


def fused_clips(wall, prefix, scene, summary, stock_scale, projection, world_state, prepared, binding):
    combined, dispatcher, clip, model, wire = prepared
    stock = wall.dispatch
    scale_path = stock_scale / "scale-bank.bin"
    scale_bytes = scale_path.read_bytes()
    bank = {(seg, x): value for seg, x, value in struct.iter_unpack("<HBI", scale_bytes)}
    require(len(bank) == summary["scale"]["cells"], "Fused clip scale bank has the wrong size")
    screen_bytes = projection.read_bytes()
    screen = json.loads(screen_bytes)
    require(screen["immutable_program_sha256"] == summary["program"]["sha256"], "Fused clip screen bank has the wrong program")
    windows = {int(pc): tuple(triple) for pc, triple in screen["screen_by_pc"].items()}

    with stock.range_run.hardware_lock(), stock.bus(model, combined, prefix, wave_size=2) as engine:
        dispatch_engine, clip_engine = clip_fusion.bind_feedback(stock, engine, dispatcher, clip)
        sink = wall.clip.ClipSink(clip_engine, wire, scale_bank=bank, source_checks=False)
        visits, fragments, actions = wall.admit.live_dispatch.replay(
            dispatch_engine, scene, summary["program"]["root_pc"], windows, False, sink=sink
        )
        snapshot = engine.snapshot()
        dispatch_positions = dispatch_engine.positions
        clip_positions = clip_engine.charged_positions
        require(dispatch_positions == sum(actions.values()) and clip_positions > 0
                and dispatch_positions + clip_positions == engine.positions <= clip_feedback_transport.CAP,
                "Fused stock dispatch and clip charge differs from its physical context")

    meta, _, values = stock.physical.read_snapshot(snapshot)
    index = np.argsort(meta[:, 0])
    np.testing.assert_array_equal(meta[index, 0], [row["terminal_position"] for row in sink.tiles])
    np.testing.assert_array_equal(meta[index, 4], np.full(len(index), clip.actions[wall.clip.clips.TERMINAL]))
    np.testing.assert_array_equal(values[index, 3, :len(wall.clip.clips.OUT)].astype("f4") * 256,
                                  [row["output"] for row in sink.tiles])
    np.testing.assert_array_equal(values[index, 2, :wall.clip.clips.LANES].astype("f4") * 256,
                                  [row["selected"] for row in sink.tiles])
    bus_path = prefix.with_suffix(".bus.json")
    events = stock.receipt(bus_path)
    done = events["complete"]
    require(events["context"]["n_ctx"] == clip_feedback_transport.CAP
            and done["charged_positions"] == engine.positions and done["parked_text_unchanged"] is True,
            "Fused stock feedback receipt differs from the live context")
    publication = {
        "profile": wall.CASE, "suppressed": False, "model_endpoint_scale_and_step": True,
        "model_material_classification": True, "tiles": sink.tiles, "leaf_events": sink.leaves,
        "range_count": len(fragments), "tile_count": len(sink.tiles), "model_visits": visits,
        "model_fragments": fragments, "camera": screen["camera_source"], "clip_cache_sha256": digest(snapshot),
        "screen_bank_sha256": digest(screen_bytes), "scale_bank_sha256": digest(scale_bytes),
        "program_sha256": summary["program"]["sha256"],
        "ticker_prefix": str(world_state.with_name(world_state.name.removesuffix(".poststate.json"))),
        "dispatch_positions": dispatch_positions, "clip_positions": clip_positions,
        "fused_feedback": binding | {"bus_sha256": digest(bus_path.read_bytes()), "executed_positions": engine.positions},
    }
    wall.scale.save(prefix.with_suffix(".clips.bin"), snapshot)
    wall.admit.write_json(prefix.with_suffix(".verified.json"), publication)
    return publication


@contextmanager
def mount(wall, manifest_path, transport, study):
    raw = manifest_path.read_bytes()
    manifest = json.loads(raw)
    executable = clip_feedback_transport.checked_bus(transport, study=study)
    binding = {"manifest_sha256": digest(raw), "transport_sha256": digest(executable.read_bytes()),
               "model_sha256": manifest["sha256"], "context": clip_feedback_transport.CAP}

    def prepare(summary, code, _variants, _models):
        program = b"".join(struct.pack("<BBHHH", *row) for row in code)
        combined, dispatcher, clip = clip_fusion.build(program)
        pin = clip_fusion.circuit_pin(program, combined, dispatcher, clip)
        require(manifest == (pin | {"sha256": manifest["sha256"]})
                and pin["program_sha256"] == summary["program"]["sha256"],
                "Fused clip checkpoint differs from the admitted dispatcher and clip circuits")
        logical = manifest_path.with_suffix("").with_suffix(".gguf")
        # The split manifest is resolved by the same verified stock model loader as the other workers.
        model = wall.stock_models.resolve(logical, manifest["sha256"])
        return combined, dispatcher, clip, model, wall.clip.clips.abi(clip)

    def render(prefix, scene, summary, _code, stock_scale, projection, world_state, _variants, _models, *, prepared):
        return fused_clips(wall, prefix, scene, summary, stock_scale, projection, world_state, prepared, binding)

    with (patch.multiple(wall.dispatch, BUS=executable, CAP=clip_feedback_transport.CAP),
          patch.multiple(wall, prepare_clips=prepare, clips=render)):
        yield binding
