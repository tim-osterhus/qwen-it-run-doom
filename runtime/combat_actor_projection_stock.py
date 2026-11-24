"""Verify the two carried 1024 actor projections on the stock linked worker."""

import argparse
from collections import Counter
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from runtime import combat_actor_projection as actor, stock_launcher
from runtime.build_forward_turn import require, save_json
from runtime.combat_discharge_stock import GPU, pinned_model
from runtime.combat_weapon_stock import STORAGE
from stock_draw.qualify import bind_sources, digest, encode, read


def run(args):
    bind_sources(args.study.resolve(strict=True))
    import numpy as np

    import actor_rotation as rotation
    import actor_transform as transform
    import actor_variant
    from branch_admission import admit
    from project_actors import STAGES

    spec = spec_from_file_location("combat_linked_actor_worker", actor_variant.PROJECTION / "stock_projection.py")
    worker = module_from_spec(spec)
    spec.loader.exec_module(worker)
    dispatch = worker.dispatch
    states = list(actor.load_states(args.carry, args.discharge))
    proof = read(args.cpu)
    leaves_raw = args.dispatch.read_bytes()
    leaves = json.loads(leaves_raw)
    require(proof["schema"] == "qwen-it-run-doom.combat-actor-projection.v1"
            and proof["bsp_receipt_sha256"] == digest(leaves_raw)
            and leaves["schema"] == "e1m4-recurrent-dispatch-stock-v1"
            and leaves["runtime_revision"] == stock_launcher.REVISION and leaves["untouched_bonsai_same_history"],
            "Actor CPU qualification must bind the supplied pinned physical BSP leaves")
    untouched = dispatch.receipt(args.dispatch.with_name("untouched.bus.json"))
    angles = admit.cert.opaque.Angles(admit.cert.SOURCE, Counter())
    assets = admit.fixed_atlas.Assets(admit.fixed_atlas.SOURCE, admit.fixed_atlas.WAD, admit.fixed_atlas.SUPPORT)
    pairs, _, yaws = actor.compile_linked(angles, [state["player"] for _, state, _ in states])
    require(all(pair.fingerprint == proof["layouts"][name]["row_sha256"] for name, pair in pairs.items()),
            "Physical actor circuits differ from CPU qualification")
    base, shared = pinned_model(dispatch)
    dispatch.range_run.library_pins()
    actual_cases = tuple((branch, state, pin) for branch, state, pin in states if state["frame"] == actor.DISCHARGE_FRAME)
    expected_positions = {branch: sum(row["charged_positions"] for row in proof["cases"][f"{branch}-1024"]["positions"].values())
                          for branch, _, _ in actual_cases}
    require(expected_positions == {"attack": 716, "yaw-attack": 883}, "Unexpected paired actor position budget")
    args.output.mkdir(parents=True, exist_ok=False)

    unshifted = rotation.inputs

    def rotation_inputs(camera, actors, assets):
        packet = unshifted(camera, actors, assets)
        for axis in "xy":
            high = camera[axis] // transform.F
            shift = max(-512, min(511, high)) - high
            packet[f"c{axis}h"] += shift
            for lane in range(rotation.LANES):
                packet[rotation.name(lane, f"{axis}h")] += shift
        return packet

    def check_bus(prefix, positions):
        bus = dispatch.receipt(prefix.with_suffix(".bus.json"))
        done = bus["complete"]
        require(done["charged_positions"] == positions and done["parked_text_unchanged"]
                and bus["parked"]["text"] == untouched["parked"]["text"]
                and bus["handoff"] == untouched["handoff"]
                and f"using device CUDA0 ({GPU})".encode() in prefix.with_suffix(".stderr.log").read_bytes(),
                f"Stock actor bus receipt differs for {prefix.name}")

    environment = dispatch.environment()
    environment.pop("QWENPU_RENDER_DEFER_LANGUAGE", None)
    reports = {}
    with (TemporaryDirectory(prefix="discharge-actors-", dir=STORAGE) as stage,
          patch.multiple(dispatch, environment=lambda: environment, CAP=max(expected_positions.values())),
          patch.object(rotation, "inputs", rotation_inputs)):
        model_dir = Path(stage) / "models"
        with patch.object(actor_variant, "SHARDS", shared.parent):
            actor_variant.export(pairs, model_dir, base)
        with patch.object(worker, "Linked", side_effect=lambda _angles, group: pairs[group]):
            models = worker.LinkedBuses(angles, model_dir)
        manifests = read(model_dir / "actor-linked.json")
        for branch, state, pin in actual_cases:
            label = f"{branch}-1024"
            expected = proof["cases"][label]
            traversal = leaves["cases"][label]
            require(expected["poststate_sha256"] == traversal["poststate_sha256"] == pin, f"Stale actor inputs for {label}")
            world = admit.cert.opaque.Map(admit.cert.WAD, state, angles)
            actors = actor.actors_from_leaves(world, state, traversal["leaves"])
            require(len(actors) == expected["prospects"]
                    and digest(encode([row["id"] for row in actors])) == expected["actor_ids_sha256"],
                    f"Stock BSP actor ingress differs from CPU proof for {label}")
            camera = state["player"]
            evidence = args.output / label
            projected = worker.run({"actors": actors, "camera": camera, "player_actor": camera["id"]}, assets, models, evidence)
            terminal = sha256()
            for name in STAGES:
                stats = projected["physical"][name]
                payload = (evidence / f"{name}.f16.bin").read_bytes()
                values = np.asarray(worker.retained_rows(payload, stats["terminal_positions"], pairs[stats["context_group"]].wires[name]["request"]))
                terminal.update((values.astype("<f4") / 256).astype("<f2").tobytes())
            for group, names in worker.GROUPS.items():
                check_bus(evidence / group, sum(projected["physical"][name]["positions"] for name in names))
            require(terminal.hexdigest() == expected["terminal_f16_sha256"]
                    and digest(encode(projected["sprites"])) == expected["visible_records_sha256"]
                    and projected["ledger"] == expected["positions"]
                    and projected["charged_positions"] == expected_positions[branch], f"Stock actor output differs for {label}")
            reports[label] = expected | {"physical": projected["physical"], "charged_positions": projected["charged_positions"]}

        pair, model, _ = models.stages["transform"]
        camera = actual_cases[0][1]["player"]
        bad_angle = (yaws[0] + 1) << transform.opaque.FINE_SHIFT
        entry = pair.entry("transform", transform.inputs(camera | {"angle": bad_angle}, [camera]))
        reject = "transform:reject"
        path = (*pair.schedules["transform"][:3], reject)
        prefix = args.output / "invalid-yaw"
        with dispatch.range_run.hardware_lock(), dispatch.bus(model, pair.circuit, prefix) as engine:
            for index, (phase, expected) in enumerate(zip(path, (*path[1:], reject), strict=True)):
                winner = engine.step(phase, raw=worker.raw(pair.circuit, entry) if index == 0 else None)
                require(winner == expected and np.isfinite(engine.raw).all(), "Stock actor yaw fault route diverged")
            require(engine.positions == len(path), "Invalid actor yaw exceeded its position budget")
        check_bus(prefix, len(path))

    save_json(args.output / "actor.verified.json", {
        "schema": "qwen-it-run-doom.combat-actor-projection-stock.v1", "stock_execution_verified": True,
        "runtime_revision": stock_launcher.REVISION, "gpu": GPU, "cpu_receipt_sha256": digest(args.cpu.read_bytes()),
        "bsp_receipt_sha256": digest(leaves_raw), "manifest_sha256": {k: v["manifest_sha256"] for k, v in manifests.items()},
        "invalid_yaw_bam": bad_angle, "invalid_yaw_positions": len(path),
        "charged_positions": sum(expected_positions.values()) + len(path), "cases": reports,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "carry", "discharge", "cpu", "dispatch", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    run(parser.parse_args())
