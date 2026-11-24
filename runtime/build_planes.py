"""Build and verify stock-shaped plane directory, sweep, ray, and writer packets."""

import argparse
from collections import Counter
import json
from pathlib import Path
import platform
import sys
from unittest.mock import patch

from runtime.build_forward_turn import ROOT, digest, require, save_json, sparse_rows
from runtime.build_topology import read_topology
from stock_draw.plane_sweep import PlaneSweep
from stock_draw.qualify import cpu_only, encode
from verify_evidence import canonical_draw, native_draws, native_tics, pinned

PLANE_PATHS = {"floor", "ceiling", "sky"}
GAP_CAP = {1021: 0x780000, 1022: 0x900000}


def stage(output, name, source, circuit, wire, ingress, packets):
    save_json(output / f"{name}.abi.json", wire)
    sparse_rows(output / f"{name}.rows.json", circuit, wire, compact_abi=True)
    (output / f"{name}.inputs.f32").write_bytes(b"".join(source.encode_feedback(wire, row).tobytes() for row in ingress))
    (output / f"{name}.cpu-outputs.f16").write_bytes(b"".join(packet.tobytes() for packet in packets))
    return {"ffn_rows": wire["ffn_rows"], "row_sha256": wire["row_sha256"], "batches": len(ingress),
            "positions": len(ingress) * wire["positions_in_batch"]}


def build_tic(planes, ray, sweep, assets, angles, output, post, receipt, topology):
    tic = receipt["frame"]
    camera = post["player"] | {"extralight": 0}
    world = planes.opaque.Map(planes.WAD, post, angles)
    animations = [(kind, index, value) for kind, _, _, _, index, value in post["tail_entry"]["animations"]]
    scene = planes.PlaneInputs(world, angles, camera, animations)
    packet, topology_record = topology
    require(all(camera[key] == value for key, value in packet["inputs"]["camera"].items()),
            f"Tic {tic} topology camera differs from the plane camera")
    clip_hash = digest(encode(packet["tiles"]))
    require(clip_hash == packet["clip_receipt"]["terminal_fields_sha256"],
            f"Tic {tic} clip terminal journal differs from its CPU receipt")
    output.mkdir()
    scene.commands, stages, sweep_receipt = sweep.run(scene, packet["leaf_events"], packet["tiles"], output)
    print(f"Tic {tic}: {len(scene.commands)} commands from stock directory and sweep", flush=True)
    yaw = scene.angle >> planes.FINE_SHIFT
    old_gap = ray.MAX_GAP
    source_gaps = {(abs(height - scene.z), y) for y, _, _, height, _, _ in scene.commands if height is not None}
    beyond_old_gap = sorted(key for key in source_gaps if key[0] > old_gap)
    gap_cap = receipt.get("ray_gap_max", GAP_CAP[tic])
    if "ray_gap_max" not in receipt and gap_cap > old_gap:
        require(beyond_old_gap == [(9_424_216, 34)], "Unexpected ray outside the earlier gap bound")
    arithmetic = None
    with patch.multiple(ray, YAW_LO=yaw, YAW_HI=yaw + 64):
        if beyond_old_gap:
            try:
                list(ray.ray_inputs(scene))
            except AssertionError:
                pass
            else:
                raise ValueError("Widening control was admitted with the earlier ray bound")
        with patch.object(ray, "MAX_GAP", gap_cap):
            ray_circuit = ray.build(angles)
            ray_groups = list(ray.ray_inputs(scene))
            if beyond_old_gap:
                arithmetic = ray.check_arithmetic(ray_circuit, angles)
    writer = planes.build(angles, planes.mounted_flat_base(scene, assets))
    reference_factors = planes.projection_tensor(scene)
    row_orders = []
    for reverse in (False, True):
        physical = [planes.evaluate_packet(ray_circuit, ray.STAGES, ray.OUTPUT, ingress, reverse, full=True)
                    for _, ingress in ray_groups]
        factors = {key: decoded for (keys, _), packet in zip(ray_groups, physical, strict=True)
                   for key, decoded in zip(keys, ray.decode(packet))}
        require(factors == reference_factors, f"Tic {tic} ray outputs differ from exact arithmetic")
        writer_inputs = list(planes.batch_inputs(scene, factors))
        emitted = [planes.render_packet(writer, ingress, reverse, full=True) for ingress in writer_inputs]
        draws = [draw for packet in emitted for draw in planes.decode_packet(packet)]
        row_orders.append((physical, writer_inputs, emitted, draws))
    physical, writer_inputs, emitted, draws = row_orders[0]
    other = row_orders[1]
    require(writer_inputs == other[1] and draws == other[3]
            and all(a.tobytes() == b.tobytes() for a, b in zip(physical, other[0], strict=True))
            and all(a.tobytes() == b.tobytes() for a, b in zip(emitted, other[2], strict=True)),
            f"Tic {tic} plane packets differ by accumulation order")

    ray_stage = stage(output, "rays", planes, ray_circuit, ray.abi(ray_circuit),
                      [inputs for _, inputs in ray_groups], physical)
    writer_stage = stage(output, "writer", planes, writer, planes.abi(writer), writer_inputs, emitted)
    save_json(output / "cpu-plane-draws.json", draws)
    result = {"frame": tic, "cpu_poststate_sha256": receipt["poststate_sha256"], "yaw_band": [yaw, yaw + 64],
              "ray_gap_max": gap_cap, "max_observed_ray_gap": max(key[0] for key in reference_factors),
              "ray_keys": len(reference_factors), "draws": len(draws), "cpu_rounding_orders": 2,
              "earlier_gap_rejected": bool(beyond_old_gap), "rays_beyond_earlier_gap": beyond_old_gap,
              "widened_ray_arithmetic": arithmetic,
              "topology_sha256": topology_record["topology_sha256"], "clip_terminal_fields_sha256": clip_hash,
              "directory_and_sweep": sweep_receipt, "stages": stages | {"rays": ray_stage, "writer": writer_stage},
              "files_sha256": {path.name: digest(path.read_bytes()) for path in sorted(output.iterdir())}}
    return draws, result


def build(study, output, topology, evidence=ROOT / "evidence"):
    plane_sources = study.resolve(strict=True).parent / "opaque3a" / "final" / "planes"
    sys.path.insert(0, str(plane_sources))
    import plane_requests as planes
    import ray_factors as ray
    from assets import Assets

    require(Path(planes.__file__).resolve().parent == plane_sources, "Wrong plane compiler")
    sweep = PlaneSweep(plane_sources)
    angles = planes.opaque.Angles(planes.SOURCE, Counter())
    assets = Assets(planes.SOURCE, planes.WAD, planes.SUPPORT)
    route = json.loads((evidence / "two-command.json").read_bytes())
    output.mkdir()
    results = []
    for receipt in route["frames"]:
        tic = receipt["frame"]
        post = json.loads(pinned(evidence / f"{tic}-post.cpu.json", receipt["poststate_sha256"]))
        draws, record = build_tic(planes, ray, sweep, assets, angles, output / str(tic), post, receipt,
                                  read_topology(topology, receipt))
        results.append((draws, record))

    native = native_tics(pinned(evidence / "trace.native.log.gz", route["native_trace_sha256"]))
    report = {"schema": "qwen-it-run-doom.cpu-plane-build.v2", "runtime_target": "stock Prism b12128",
              "plane_ingress": "CPU-evaluated stock leaf visibility and recurrent wall clip terminal marks",
              "stock_execution_verified": False, "frames": []}
    for draws, record in results:
        tic = record["frame"]
        reference = [row for row in native_draws(native[tic]) if row["path"] in PLANE_PATHS]
        require([canonical_draw(row) for row in draws] == [canonical_draw(row) for row in reference],
                f"Tic {tic} plane draw stream differs from PrBoom+")
        report["frames"].append(record | {"all_draws_matched_native": True})
        print(f"Tic {tic}: {len(draws)} plane draws from {record['ray_keys']} rays", flush=True)
    save_json(output / "build.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--topology", type=Path, required=True,
                        help="CPU topology build for the same post-tic states")
    parser.add_argument("--evidence", type=Path, default=ROOT / "evidence")
    args = parser.parse_args()
    platform.uname()
    sys.addaudithook(cpu_only)
    build(args.study, args.output, args.topology, args.evidence)
