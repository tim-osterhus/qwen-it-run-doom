"""Build and CPU-check the b12128 distance and scale stages for E1M4 tics 1021–1022."""

import argparse
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import struct
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def digest(data):
    return sha256(data).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def save_json(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(value, file, indent=2)
        file.write("\n")


def camera_domain(probe, camera, receipt):
    domain = probe.tile(camera, probe.U)
    if receipt.get("camera_x_half_cell"):
        domain["x"] = probe.tile(camera, probe.U // 2)["x"]
    return domain


def sparse_rows(output, circuit, wire, *, compact_abi=False):
    rows = [[sorted(part.items()) for part in row] for row in circuit.rows]
    require(len(rows) == wire["ffn_rows"] <= wire["ffn_capacity"], "Stock FFN capacity exceeded")
    separators = (",", ":") if compact_abi else None
    require(digest(json.dumps(rows, separators=separators).encode()) == wire["row_sha256"],
            "Sparse circuit differs from its ABI")
    with output.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(rows, file, separators=(",", ":"))
        file.write("\n")


def distance_packets(stock, circuit, groups, along):
    distance = stock.admit.distance
    orders = []
    for reverse in (False, True):
        half, basis = {}, {}
        for oblique, phases in ((False, distance.AXIS_PHASES), (True, distance.OBLIQUE_ALONG_PHASES)):
            active = [row for row in groups if row[1] == phases]
            if not active:
                continue
            packed = distance.run(circuit, [row[0] for row in active], oblique, reverse=reverse, along=True)
            half_rows, basis_rows = stock.scale.basis_values([row[2] for row in active], packed, along)
            half.update(half_rows)
            basis.update(basis_rows)
        orders.append((half, basis))
    require(orders[0] == orders[1], "Distance circuit depends on accumulation order")
    return orders[0]


def scale_packets(stock, circuit, groups, angles):
    import numpy as np
    from feedback import evaluate

    orders = []
    sine = partial(stock.cells.SineROM(angles).read, query_gain=stock.fused.QUERY_GAIN, compact_key=True)
    for reverse in (False, True):
        bank = {}
        for phases in (stock.fused.CORE, stock.fused.MAX_PHASES, stock.RESTORE):
            active = [row for row in groups if row[1] == phases]
            if not active:
                continue
            raw = evaluate(circuit, phases, [row[0] for row in active], stock.fused.fast.OUTPUT, reverse=reverse, read=sine)
            require(np.all((0 <= raw) & (raw < 256))
                    and np.array_equal((raw / 256).astype("<f2").astype(np.float32) * 256, raw),
                    "Scale publication does not round-trip through F16 bytes")
            words = raw.astype(np.uint8).reshape(-1, stock.cells.LANES, 4).copy().view("<u4")[:, :, 0]
            for (_, _, keys), decoded in zip(active, words, strict=True):
                for key, word in zip(keys, decoded[:len(keys)], strict=True):
                    require(key not in bank, f"Duplicate scale packet {key}")
                    bank[key] = int(word)
        orders.append(bank)
    require(orders[0] == orders[1], "Scale circuit depends on accumulation order")
    return orders[0]


def verify_source(probe, camera, post, content, angles, wide, wall_basis, bank):
    stock, cert = probe.stock, probe.cert
    positive, negative, records, _, world, _, _ = content
    basis = stock.cells.basis
    live_world = cert.opaque.Map(cert.WAD, post, angles)
    require(wall_basis.keys() == records.keys(), "Incomplete distance and offset basis")
    for seg, measured in wall_basis.items():
        expected = basis.operands(camera, basis.read_basis(live_world, seg))
        require(measured == expected, f"Source distance or offset differs for segment {seg}")
    cells = {(cell.seg, cell.x): cell for cell in (*positive, *negative, *wide)}
    require(bank.keys() == cells.keys(), "Incomplete scale bank")
    for (seg, col), word in bank.items():
        record = world.seg_basis[seg]
        ray = angles.rays[col]
        half = 2 * (cert.source_distance(record, camera["x"], camera["y"]) // 2)
        denominator = cert.opaque.fixed_mul(half, angles.sine[((1 << 30) + ray) >> 19])
        numerator = (angles.focal_y // cert.F) * angles.sine[(camera["angle"] + ray - record[5]) >> 19 & 8191]
        _, _, _, line, side, _ = world.segs[seg]
        sector = post["sectors"][str(world.sides[world.lines[line][5 + side]][-1])]
        height = max(1, (sector["ceilingheight"] - sector["floorheight"]) >> 16)
        cap = stock.fused.MAX_SCALE[max(0, (height >> 7).bit_length() - 1)]
        require(cells[seg, col].admits(numerator, denominator)
                and word == stock.fused.fast.exact_scale(numerator, denominator, cap),
                f"Source quotient differs at segment {seg}, column {col}")


def build_tic(probe, output, state_bytes, receipt):
    tic = receipt["frame"]
    post_sha = digest(state_bytes)
    require(post_sha == receipt["poststate_sha256"], f"Unrecognized CPU poststate for tic {tic}")
    post = json.loads(state_bytes)
    require(post["epoch"] == tic, f"Wrong CPU epoch for tic {tic}")
    camera = {key: post["player"][key] for key in ("x", "y", "angle", "pitch", "fixedcolormap", "viewz")}
    camera["extralight"] = 0
    stock, admit = probe.stock, probe.admit
    domain = camera_domain(probe, camera, receipt)
    output.mkdir()
    admission = output / "admission.json"
    with (patch.object(probe.fixed, "mounted_atlas", probe.with_brown144),
          patch.object(probe.cert, "certificate_report", probe.certificate),
          patch.object(admit, "scale_worklist", probe.route_uncertified_cells)):
        summary, *_ = admit.prepare(domain)
        save_json(admission, summary)
        summary, content, angles, distance, joined, wide, image = stock.geometry(admission)
    (output / "wad-program.bin").write_bytes(image)
    _, _, records, _, _, along, pins = content
    pins = pins | {"cpu_poststate_sha256": post_sha}
    atlas_groups = stock.scale.atlas_rows(camera, records, along)
    half, wall_basis = distance_packets(stock, distance, atlas_groups, along)
    groups = stock.rows(camera, post["sectors"], content, half, wide)
    bank = scale_packets(stock, joined, groups, angles)
    verify_source(probe, camera, post, content, angles, wide, wall_basis, bank)
    # A changed physical operand must fail the source check.
    first = next(iter(bank))
    try:
        verify_source(probe, camera, post, content, angles, wide, wall_basis, bank | {first: bank[first] ^ 1})
    except ValueError as exc:
        if "Source quotient differs" not in str(exc):
            raise
    else:
        raise ValueError("Corrupted scale passed the source comparison")

    basis_image = b"".join(struct.pack("<Hii", seg, *pair) for seg, pair in sorted(wall_basis.items()))
    scale_image = b"".join(stock.scale.BANK.pack(seg, col, value) for (seg, col), value in sorted(bank.items()))
    (output / "cpu-wall-basis.bin").write_bytes(basis_image)
    (output / "cpu-scale-bank.bin").write_bytes(scale_image)
    distance_wire = admit.distance.abi(distance, True, True, True)
    scale_wire = stock.abi(joined)
    stage_artifacts = {}
    for name, circuit, wire, rows, seeds, bindings in (
        ("distance", distance, distance_wire, atlas_groups, b"", pins),
        ("scale", joined, scale_wire, groups, stock.cells.seed_rows(joined, angles, compact_key=True).tobytes(),
         pins | {"cpu_wall_basis_sha256": digest(basis_image)}),
    ):
        spec = stock.scale.write_stage(output / name, circuit, wire, rows, seeds, camera, bindings)
        stock.scale.read_stage(output / name)
        sparse_rows(output / f"{name}.rows.json", circuit, wire)
        stage_artifacts[name] = {"positions": spec["seed_count"] + sum(map(len, spec["actions"])),
                                 "ffn_rows": wire["ffn_rows"], "row_sha256": wire["row_sha256"]}

    artifacts = {path.name: digest(path.read_bytes()) for path in sorted(output.iterdir())}
    return {"frame": tic, "command_hex": receipt["command_hex"], "cpu_poststate_sha256": post_sha,
            "camera": camera, "distance_segments": len(wall_basis), "scale_cells": len(bank),
            "restoring_division_cells": len(wide), "cpu_rounding_orders": 2, "corrupted_scale_rejected": True,
            "stages": stage_artifacts, "files_sha256": artifacts}


def build(study, output, evidence=ROOT / "evidence"):
    renderer = study.resolve(strict=True) / "freeplay-cpu" / "renderer"
    sys.path.insert(0, str(renderer))
    import branch_admission as probe

    require(Path(probe.__file__).resolve().parent == renderer, "Wrong CPU renderer compiler")
    receipts = json.loads((evidence / "two-command.json").read_bytes())["frames"]
    output.mkdir()
    report = {"schema": "qwen-it-run-doom.cpu-geometry-build.v1", "runtime_target": "stock Prism b12128",
              "stock_execution_verified": False, "frames": []}
    for receipt in receipts:
        tic = receipt["frame"]
        stage = build_tic(probe, output / str(tic), (evidence / f"{tic}-post.cpu.json").read_bytes(), receipt)
        report["frames"].append(stage)
        print(f"Tic {tic}: {stage['distance_segments']} distances and {stage['scale_cells']} scales", flush=True)
    save_json(output / "build.json", report)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--study", type=Path, required=True, help="Path to the CPU-qualified Step 4B research tree")
    cli.add_argument("--output", type=Path, required=True, help="Fresh directory for staged circuit artifacts")
    cli.add_argument("--evidence", type=Path, default=ROOT / "evidence")
    args = cli.parse_args()
    build(args.study, args.output, args.evidence)
