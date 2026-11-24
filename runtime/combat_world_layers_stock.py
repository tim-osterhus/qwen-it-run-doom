"""Bind recurrent clip and actor terminals to the stock world draw workers."""

import argparse
from collections import Counter
from contextlib import contextmanager
from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path
import struct
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from runtime import combat_bsp_branch as branch, stock_launcher
from runtime.combat_discharge_render import MF_TRANSLUCENT
from runtime.combat_discharge_stock import GPU
from runtime.stock_session import digest, encode, read, require, save_exact
from stock_draw.bsp import bind_inputs, terminal_packet
from stock_draw.qualify import bind_sources
from verify_evidence import canonical_draw


def load_module(name, path):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def stage(continuation, core, label):
    import frontend
    import live_clip_join as joined
    import world_ingress

    raw_state = (continuation / "ticker/1024" / label / "post-ticker.stock.json").read_bytes()
    ticker = read(continuation / "ticker/1024/ticker.verified.json")["cases"][label]
    name = f"{label}-1024"
    report = read(core / "dispatch.verified.json")
    verified = report["cases"][name]
    handoff_path = core / f"{name}-clip.handoff.json"
    handoff = read(handoff_path)
    snapshot = (core / f"{name}-clip.clips.bin").read_bytes()
    require(report["runtime_revision"] == stock_launcher.REVISION and report["untouched_bonsai_same_history"]
            and handoff["schema"] == "e1m4-recurrent-clip-handoff-v1" and handoff["frame"] == 1024
            and digest(raw_state) == handoff["poststate_sha256"] == ticker["poststate_sha256"]
            == verified["poststate_sha256"] and handoff["program_sha256"] == report["program_sha256"]
            and digest(handoff_path.read_bytes()) == verified["stock_clip"]["handoff_sha256"]
            and digest(snapshot) == verified["stock_clip"]["snapshot_sha256"], "World draw ingress changed")
    state = read(continuation / "ticker/1024" / label / "post-ticker.stock.json")
    camera = branch.camera_from(state)
    require(camera == handoff["camera"], "World draw camera differs from the physical ticker")
    tiles = handoff["tiles"]
    wire = joined.clips.abi(joined.with_step.build())
    meta, _, values = joined.range_run.read_snapshot(snapshot)
    order = np.argsort(meta[:, 0])
    width = wire["tile_width"]
    channels = len(wire["request"]["channels"])
    actual = np.concatenate((values[order, 2, :width], values[order, 3, :channels]), axis=1)
    np.testing.assert_array_equal(meta[order, 0], [row["terminal_position"] for row in tiles])
    np.testing.assert_array_equal(actual, np.frombuffer(terminal_packet(tiles, wire), dtype="<f2").reshape(actual.shape))
    require(digest(actual.tobytes()) == verified["stock_clip"]["terminal_f16_sha256"], "Retained world clip F16 changed")
    basis_source = world_ingress.physical.basis
    angles = frontend.Angles(basis_source.SOURCE, Counter())
    wad = frontend.Map(basis_source.WAD, state, angles)
    animation = [(kind, index, value) for kind, _, _, _, index, value in state["tail_entry"]["animations"]]
    scene = frontend.Renderer(wad, angles, camera, animation)
    scene.top_clip, scene.bottom_clip, scene.solid = (handoff["screen_state"][key] for key in ("top_clip", "bottom_clip", "solid"))
    endpoint = continuation / "endpoint-scale-stock-frontier"
    geometry = read(endpoint / "endpoint-scale.verified.json")
    case = geometry["cases"][name]
    scale_data = (endpoint / f"{name}.scales.bin").read_bytes()
    basis_data = (endpoint / f"{name}.basis.bin").read_bytes()
    require(geometry["stock_execution_verified"] and geometry["input_dispatch_sha256"] == digest(
        (core / "dispatch.verified.json").read_bytes()) and case["poststate_sha256"] == digest(raw_state)
        and digest(scale_data) == case["scale_bank_sha256"] and digest(basis_data) == case["basis_sha256"],
        "Retained stock wall basis or endpoint banks changed")
    scales = {(seg, col): scale for seg, col, scale in struct.iter_unpack("<HBI", scale_data)}
    basis = {seg: (distance, offset) for seg, distance, offset in struct.iter_unpack("<Hii", basis_data)}
    old_scales = (core / f"{name}-clip.scales.bin").read_bytes()
    require(digest(old_scales) == handoff["scale_bank_sha256"]
            and all(scales[seg, col] == value for seg, col, value in struct.iter_unpack("<HBI", old_scales)),
            "Stock wall scales differ from the recurrent clip ingress")
    inputs = bind_inputs(scene, state, (scales, basis), handoff["fragments"], handoff["leaf_events"], tiles, width)
    inputs["camera"] = camera
    inputs |= {"profile": "baseline", "camera_cache": {"poststate_sha256": digest(raw_state)},
               "player_actor": state["player"]["id"], "animations": animation}
    return inputs, scene, state, verified


@contextmanager
def retain_translucency(state):
    import world_draws

    original = world_draws.posts

    def with_flag(candidates, selected, assets, rom):
        rows = []
        for candidate, choice in zip(candidates, selected, strict=True):
            records = original([candidate], [choice], assets, rom)
            sprite = candidate[0].actor
            translucent = sprite is not None and state["thinkers"][str(sprite.actor)]["state"]["flags"] & MF_TRANSLUCENT
            for data, descriptor in records:
                rows.append((data, descriptor | ({"translucent": True} if translucent else {})))
        return rows

    with patch.object(world_draws, "posts", with_flag):
        yield


def verify_buses(directory, core, charges):
    import stock_dispatch

    control = stock_dispatch.receipt(core / "untouched.bus.json")
    pins = {}
    for role, count in zip(("silhouette", "masked", "order", "linked-post"), charges, strict=True):
        path = directory / f"{role}.bus.json"
        events = stock_dispatch.receipt(path)
        require(events["complete"]["charged_positions"] == count and events["complete"]["parked_text_unchanged"]
                and events["parked"]["text"] == control["parked"]["text"] and events["handoff"] == control["handoff"]
                and GPU in (directory / f"{role}.stderr.log").read_text(), f"Stock world {role} receipt changed")
        pins[role] = digest(path.read_bytes())
    return pins


def run(study, continuation, core, output):
    bind_sources(study)
    import world_ingress

    legacy = study.parent / "step3b"
    io = SimpleNamespace(load=read, save=lambda path, value: save_exact(path, encode(value)))
    with patch.dict(sys.modules, {"frame_trial": io}):
        worker = load_module("combat_world_legacy_worker", legacy / "frame_worker.py")
    actor_root = continuation / "actor-stock-1024"
    actors = read(actor_root / "actor.verified.json")
    require(actors["stock_execution_verified"] and actors["runtime_revision"] == stock_launcher.REVISION,
            "World overlays require the stock-projected actor records")
    output.mkdir(parents=True, exist_ok=False)
    reports = {}
    for label in ("attack", "yaw-attack"):
        name = f"{label}-1024"
        source, scene, state, verified = stage(continuation, core, label)
        actor = read(actor_root / name / "actor-projection.json")
        expected = actors["cases"][name]
        require(expected["poststate_sha256"] == verified["poststate_sha256"]
                and expected["visible_records_sha256"] == digest(encode(actor["sprites"])),
                "World overlays have stale stock actor projection")
        destination = output / name
        destination.mkdir()
        spec = SimpleNamespace(profile="baseline", output=destination, models=legacy / ".models")
        save_exact(destination / "sprites.json", encode({"sprites": actor["sprites"]}))
        def source_scene(*_, **__):
            return scene, source["camera_cache"]

        with patch.object(world_ingress, "prepare", return_value=source), patch.object(
                world_ingress.stock_dispatch, "source", source_scene):
            world = worker.geometry_input(spec)(0, 0)
        witnessed = read(destination / "world-input.json")
        require(digest(encode([actor["id"] for actor in witnessed["actors"]])) == expected["actor_ids_sha256"],
                "World silhouette selected a different set of actors")
        order = worker.order_world(spec)(sum(world.values()), 0)
        with retain_translucency(state):
            posts = worker.geometry_output(spec)(sum(world.values()) + sum(order.values()), 0)
        buses = verify_buses(destination, core, (world["silhouette"], world["masked_columns"], order["world_order"],
                                               sum(posts.values())))
        draws = read(destination / "world-draws.json")
        reference = read(continuation / "terminal-ticker-render-link" / label / "sampler-input/draws.json")
        reference = [row for row in reference if row["path"] in ("world-sprite", "masked-wall")]
        def fields(row):
            return canonical_draw(row), bool(row.get("translucent"))

        require(list(map(fields, draws)) == list(map(fields, reference)),
                f"{label} stock world draw stream differs from the previously qualified renderer")
        reports[name] = {"positions": world | order | posts, "draws": len(draws),
                         "physical_bus_sha256": buses,
                         "draw_sha256": digest((destination / "world-draws.json").read_bytes()),
                         "poststate_sha256": verified["poststate_sha256"],
                         "physical_clip_handoff_sha256": verified["stock_clip"]["handoff_sha256"],
                         "physical_actor_records_sha256": expected["visible_records_sha256"]}
    save_exact(output / "world-layers.verified.json", encode({
        "schema": "qwen-it-run-doom.stock-combat-world-draws.v1", "runtime_revision": stock_launcher.REVISION,
        "scope": "Physical overlay geometry and ordering from retained clip, basis, and endpoint banks",
        "cases": reports,
    }))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("study", "continuation", "core", "output"):
        cli.add_argument(f"--{key}", type=Path, required=True)
    args = cli.parse_args()
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    run(*(getattr(args, key).resolve() for key in ("study", "continuation", "core", "output")))
