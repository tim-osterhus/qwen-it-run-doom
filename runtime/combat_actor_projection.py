"""Qualify linked stock actor projection on carried E1M4 combat poststates."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import sys
from unittest.mock import patch

from runtime import stock_launcher
from runtime.build_forward_turn import require, save_json
from runtime.combat_bsp_branch import load_states
from runtime.combat_carry import CARRY_FRAMES, DISCHARGE_FRAME
from stock_draw.qualify import bind_sources, cpu_only, digest, encode


ACTOR_OPERANDS = ("id", "x", "y", "z", "angle", "sprite", "frame", "flags", "light")


def compile_linked(angles, cameras):
    """Build shared actor stages with fixed-point trig at the admitted live fine yaws."""
    import actor_transform as transform
    from link_projection import GROUPS, Linked

    unit = transform.F
    fine_shift = transform.opaque.FINE_SHIFT
    cameras = tuple(cameras)
    require(cameras and all(0 <= camera["angle"] < 1 << 32 for camera in cameras),
            "Actor projection needs cameras with unsigned BAM words")
    yaws = sorted({camera["angle"] >> fine_shift for camera in cameras})
    lo, hi = yaws[0], yaws[-1]
    domain = {axis: (min(camera[axis] for camera in cameras) // unit * unit,
                     (max(camera[axis] for camera in cameras) // unit + 1) * unit) for axis in "xy"}
    # The original transform accepts the upper fine word at its exact BAM boundary.
    domain["angle"] = (lo << fine_shift, hi << fine_shift)
    require(max(camera["angle"] for camera in cameras) <= domain["angle"][1],
            "The highest live fine yaw must be at its BAM boundary")
    original_ingress = transform.camera_ingress
    gaps = [(left, right) for left, right in zip(yaws, yaws[1:]) if right > left + 1]

    def sparse_ingress(circuit):
        original_ingress(circuit)
        index = {"yaw3": 32, "yaw2_upper": 1}
        for left, right in gaps:
            circuit.step("yaw", index, left + 1, {"fault": 1})
            circuit.step("yaw", index, right, {"fault": -1})

    def sparse_lookup(circuit, phase, selector, first, values, outputs):
        require(phase == "trig" and selector == "yaw" and first == lo and len(values) == hi - lo + 1,
                "Unexpected transform trigonometric lookup")
        circuit.written[phase].update(outputs)
        previous = values[0]
        circuit.linear(phase, {}, dict(zip(outputs, previous, strict=True)), 1)
        for yaw in yaws[1:]:
            current = values[yaw - lo]
            changes = {key: new - old for key, old, new in zip(outputs, previous, current, strict=True) if new != old}
            if changes:
                circuit.step(phase, {selector: 1}, yaw, changes)
            previous = current

    with (patch.multiple(transform, CAMERA_DOMAIN=domain, camera_ingress=sparse_ingress, ordinary_lookup=sparse_lookup),
          patch.multiple(transform.g, YAW_LO=lo, YAW_HI=hi)):
        pairs = {key: Linked(angles, key) for key in GROUPS}
    return pairs, domain, yaws


def actors_from_leaves(world, state, leaves):
    """Read live actor links in first-visited sector order from BSP leaf IDs."""
    from world_ingress import actor_inputs, sector_inputs

    sectors, members = sector_inputs(world, state, ({"record": leaf} for leaf in leaves))
    seen, first_visits = set(), []
    for sector in sectors:
        index = sector["sector"]
        first_visits.append(index not in seen)
        seen.add(index)
    return actor_inputs(sectors, members, first_visits)


def project_linked(pairs, actors, camera, assets, player, *, reverse=False, run_packets=None):
    """Project ordered actors. A stock runner takes linked entries and returns terminal byte words."""
    import numpy as np

    import actor_rotation as rotation
    from actor_transform import F
    from feedback import evaluate
    from link_projection import GROUPS
    from project_actors import STAGES, project
    from qualify_projection import SIGNED, read_packet

    stages = {stage: pairs[group] for group, names in GROUPS.items() for stage in names}
    # Rotation uses deltas. Rebase both coordinates to retain its signed camera guard.
    shifts = {axis: max(-512, min(511, camera[axis] // F)) - camera[axis] // F for axis in "xy"}
    terminal = sha256()

    def decode(stage, packets):
        pair = stages[stage]
        entries = []
        for packet in packets:
            if stage == "rotation" and any(shifts.values()):
                packet = packet.copy()
                for axis, shift in shifts.items():
                    packet[f"c{axis}h"] += shift
                    for lane in range(rotation.LANES):
                        packet[rotation.name(lane, f"{axis}h")] += shift
            entries.append(pair.entry(stage, packet))
        values = (evaluate(pair.circuit, pair.schedules[stage], entries, pair.outputs[stage], reverse=reverse, full=True)
                  if run_packets is None else np.asarray(run_packets(stage, pair, entries)))
        np.testing.assert_array_equal(values, values.astype(np.uint8))
        terminal.update((values.astype("<f4") / 256).astype("<f2").tobytes())
        return [read_packet(row, STAGES[stage].FIELDS, SIGNED[stage]) for row in values]

    sprites, culls, positions = project(actors, camera, assets, player, decode)
    return sprites, culls, positions, terminal.hexdigest()


def rejected_yaws(pair, yaws, camera, actor):
    """Check the reject route outside and between admitted fine yaws in both orders."""
    import actor_transform as transform
    from feedback import evaluate

    fine_shift = transform.opaque.FINE_SHIFT
    lo, hi = yaws[0], yaws[-1]
    invalid = {index for index in (lo - 1, hi + 1) if 0 <= index < 1 << (32 - fine_shift)}
    for left, right in zip(yaws, yaws[1:]):
        if right > left + 1:
            invalid.update((left + 1, (left + right) // 2, right - 1))
    schedule = pair.schedules["transform"]
    reject = "transform:reject"
    controls = {index << fine_shift: (*schedule[:3], reject) for index in invalid}
    controls[(hi << fine_shift) + 1] = (*schedule[:4], reject)
    for angle, path in sorted(controls.items()):
        packet = transform.inputs(camera | {"angle": angle}, [actor])
        entry = pair.entry("transform", packet)
        for reverse in (False, True):
            evaluate(pair.circuit, path, [entry], pair.outputs["transform"][:1], reverse=reverse, full=True)
    return sorted(controls)


def evaluate(study, states, bsp=None, *, frame=None):
    bind_sources(study.resolve(strict=True))
    from actor_variant import CODES, Prospects, VISIBLE
    from actor_transform import stock
    from branch_admission import admit

    angles = admit.cert.opaque.Angles(admit.cert.SOURCE, Counter())
    assets = admit.fixed_atlas.Assets(admit.fixed_atlas.SOURCE, admit.fixed_atlas.WAD, admit.fixed_atlas.SUPPORT)
    pairs, domain, yaws = compile_linked(angles, [state["player"] for _, state, _ in states])
    layouts = {group: {"ffn_rows": len(pair.circuit.rows), "row_sha256": pair.fingerprint}
               for group, pair in pairs.items()}
    print(f"Admitted fine yaws {yaws}, FFN capacity {stock.FFN}, layouts {layouts}", flush=True)
    first = states[0][1]
    rejected = rejected_yaws(pairs["transform-rotation"], yaws, first["player"], first["thinkers"]["1"]["state"])
    bsp_cases = {}
    bsp_ingress = "BSP replay leaves"
    if bsp is not None:
        bsp_cases = bsp["cases"]
        if bsp["schema"] == "e1m4-recurrent-dispatch-stock-v1":
            require(bsp["runtime_revision"] == stock_launcher.REVISION and bsp["untouched_bonsai_same_history"],
                    "BSP dispatcher receipt lacks the pinned stock runtime proof")
            bsp_ingress = "stock recurrent BSP leaves"
        else:
            require(bsp["schema"] == "qwen-it-run-doom.combat-bsp-branch.v1", "Unexpected BSP branch receipt")
            if bsp["stock_execution_verified"]:
                bsp_ingress = "BSP replay leaves from stock branch controls"
    cases = {}
    for branch, state, pin in states:
        tic = state["frame"]
        if frame is not None and tic != frame:
            continue
        label = f"{branch}-{tic}"
        camera = state["player"]
        world = admit.cert.opaque.Map(admit.cert.WAD, state, angles)
        source = Prospects(world, angles, state, assets, camera)
        source.walk(len(world.nodes) - 1)
        reference = [actor | {"light": light} for actor, light in source.prospects]
        expected_culls = {actor: CODES[reason] for actor, reason in source.results.items()}
        actors, ingress = reference, "source BSP walk"
        if label in bsp_cases:
            traversal = bsp_cases[label]
            require(traversal["poststate_sha256"] == pin, f"BSP leaves belong to a different poststate for {label}")
            actors = actors_from_leaves(world, state, traversal["leaves"])
            ingress = bsp_ingress
            require([tuple(actor[key] for key in ACTOR_OPERANDS) for actor in actors]
                    == [tuple(actor[key] for key in ACTOR_OPERANDS) for actor in reference],
                    f"BSP actor operands or encounter order differ from the source walk for {label}")
        observed = [project_linked(pairs, actors, camera, assets, camera["id"], reverse=reverse)
                    for reverse in (False, True)]
        require(observed[0] == observed[1], f"Actor packets differ between FFN accumulation orders for {label}")
        sprites, culls, positions, terminal = observed[0]
        require(culls == expected_culls, f"Actor culls differ from the source projection for {label}")
        expected = [{key: getattr(sprite, key) for key in VISIBLE} for sprite in source.vissprites]
        require([{key: sprite[key] for key in VISIBLE} for sprite in sprites] == expected,
                f"Visible actor fields or encounter order differ from the source projection for {label}")
        cases[label] = {"poststate_sha256": pin,
                        "poststate_input": "composed discharge" if tic == DISCHARGE_FRAME else "CPU carry",
                        "actor_ingress": ingress, "prospects": len(actors), "vissprites": len(sprites),
                        "actor_ids_sha256": digest(encode([actor["id"] for actor in actors])),
                        "visible_records_sha256": digest(encode(sprites)), "culls": dict(Counter(culls.values())),
                        "positions": positions, "terminal_f16_sha256": terminal}
        print(f"{label}: {len(actors)} prospects, {len(sprites)} visible, packets {terminal}", flush=True)

    return {"schema": "qwen-it-run-doom.combat-actor-projection.v1", "camera_domain": domain, "fine_yaws": yaws,
            "layouts": layouts,
            "stock_ffn_capacity": stock.FFN, "stock_execution_verified": False, "ffn_accumulation_orders": 2,
            "off_domain_bam_rejected_both_orders": rejected, "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "carry", "discharge", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--bsp", type=Path, help="BSP branch or recurrent stock dispatch receipt with ordered leaves")
    parser.add_argument("--frame", type=int, choices=(*CARRY_FRAMES, DISCHARGE_FRAME),
                        help="Qualify both branches at this tic using the shared eight-camera build")
    args = parser.parse_args()
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    platform.uname()
    sys.addaudithook(cpu_only)
    states = list(load_states(args.carry, args.discharge))
    bsp = args.bsp.read_bytes() if args.bsp else None
    report = evaluate(args.study, states, json.loads(bsp) if bsp else None, frame=args.frame)
    if bsp:
        report["bsp_receipt_sha256"] = digest(bsp)
    save_json(args.output, report)


if __name__ == "__main__":
    main()
