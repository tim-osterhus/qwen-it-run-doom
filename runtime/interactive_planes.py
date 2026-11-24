"""Export and run the stock plane tail for the two carried renderer tics."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import platform
import sys
from unittest.mock import patch

import numpy as np

from runtime.build_forward_turn import ROOT, digest, require, save_json
from runtime.build_planes import GAP_CAP, PLANE_PATHS
from runtime.build_topology import read_topology
from stock_draw.plane_sweep import PlaneSweep
from stock_draw.qualify import cpu_only
from verify_evidence import canonical_draw, native_draws, native_tics, pinned

MODEL_KEYS = ("directory_model", "sweep_model", "combined_manifest")
BUS_NAMES = ("directory", "sweep", "ray-writer")
REFERENCE = (Path.home() / ".codex/qwenpu-step4b-evidence/model-storage"
             / "tile-1020-odysseus-qualified-reciprocal101887/planes-models.json")


def read(path):
    return json.loads(Path(path).read_bytes())


def load_delivery(study):
    source = (Path(study).resolve(strict=True).parent / "opaque3a/final/planes/live_output")
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    import run_planes

    require(Path(run_planes.__file__).resolve().parent == source, "Wrong stock plane producer")
    return run_planes


@contextmanager
def ray_domain(delivery, domain, frame, gap_cap=None):
    fine = 1 << delivery.p.FINE_SHIFT
    lower, upper = domain["angle"]
    lo, hi = lower // fine, upper // fine
    require(lower % fine == upper % fine == 0 and hi - lo == 64 and 4096 < lo < hi < 6144,
            "Plane ray model needs one aligned yaw band in the supported quadrant")
    if gap_cap is None:
        gap_cap = GAP_CAP.get(frame, 0x780000)
    with patch.multiple(delivery.rays, YAW_LO=lo, YAW_HI=hi, MAX_GAP=gap_cap):
        yield [lo, hi]


def check_rows(serial, expected, yaw_band):
    require(expected["yaw_band"] == yaw_band,
            "Plane compiler domain differs from the CPU proof")
    for name, program in serial.items():
        stage = expected["stages"][name]
        require(all(program.wire[key] == stage[key] for key in ("row_sha256", "ffn_rows")),
                f"Stock {name} plane rows differ from the CPU proof")


def export(tile, study, domain, frame, model_storage, *, reference_config=None, expected=None):
    """Write one packed ray/writer shard and bind the existing directory and sweep."""
    require(frame in GAP_CAP, f"Plane export has no certified gap for tic {frame}")
    tile = Path(tile).resolve(strict=True)
    delivery = load_delivery(study)
    reference = read(reference_config or REFERENCE)
    previous = read(reference["preflight"])
    fixed_paths = {name: str(Path(reference[key]).resolve(strict=True))
                   for name, key in zip(BUS_NAMES[:2], MODEL_KEYS[:2], strict=True)}
    require(all(previous["references"][name] == path for name, path in fixed_paths.items()),
            "Inherited plane model references differ from their preflight")
    old_shard = read(reference["combined_manifest"])
    shared = Path(model_storage["language"]).resolve(strict=True)
    base = Path(model_storage["original"]).resolve(strict=True)
    require(str(shared) == old_shard["language"]["shared"]
            and model_storage["language_sha256"] == old_shard["shared_sha256"]
            and model_storage["original_sha256"] == old_shard["verified_base_sha256"]
            and str(base) == old_shard["verified_base"], "Plane export uses a different language checkpoint")
    gap_cap = expected["ray_gap_max"] if expected is not None else GAP_CAP[frame]
    with ray_domain(delivery, domain, frame, gap_cap) as yaw_band:
        serial, _ = delivery.preflight(None, verify_assets=False)
        if expected is not None:
            require(expected["frame"] == frame, "Plane CPU proof belongs to another tic")
            check_rows(serial, expected, yaw_band)
        for name in BUS_NAMES[:2]:
            require(previous["row_sha256"][name] == serial[name].wire["row_sha256"],
                    f"Inherited {name} checkpoint uses different circuit rows")
        split, _ = delivery.share_ray_writer(serial)

    combined = Path(reference["combined_manifest"]).resolve(strict=True)
    preflight = Path(reference["preflight"]).resolve(strict=True)
    stamps = previous["inputs"].copy()
    matching = split.stats["row_sha256"] == previous["row_sha256"]["ray-writer"]
    if matching:
        require(previous["references"]["ray-writer"] == str(combined)
                and all(previous["combined_layout"][key] == value for key, value in split.stats.items()),
                "Inherited ray/writer checkpoint uses a different linked layout")
    else:
        for path in (str(combined), str(combined.with_suffix("").with_suffix(".layout.json")),
                     previous["models"]["ray-writer"], old_shard["language"]["path"]):
            del stamps[path]
    require(all(delivery.file_stamp(path) == stamp for path, stamp in stamps.items()),
            "An inherited stock plane input changed since preflight")

    if not matching:
        prefix = tile / "plane-ray-writer"
        shard, layout = delivery.joined.export(split, base, prefix, shared)
        require(shard["shared_sha256"] == model_storage["language_sha256"]
                and Path(shard["language"]["path"]).samefile(shared), "Plane export did not retain the shared language")
        primary = Path(shard["primary"]["path"])
        combined = prefix.with_suffix(".shards.json")
        preflight = tile / "planes-preflight.json"
        paths = (combined, layout, primary, Path(shard["language"]["path"]))
        stamps.update({str(path): delivery.file_stamp(path) for path in paths})
        save_json(preflight, {
            "references": fixed_paths | {"ray-writer": str(combined)},
            "row_sha256": previous["row_sha256"] | {"ray-writer": split.stats["row_sha256"]},
            "models": previous["models"] | {"ray-writer": str(primary)},
            "combined_layout": read(layout),
            "inputs": stamps,
        })
    config = tile / "planes-models.json"
    save_json(config, {key: fixed_paths[name] for name, key in zip(BUS_NAMES[:2], MODEL_KEYS[:2], strict=True)}
              | {"combined_manifest": str(combined), "preflight": str(preflight), "frame": frame,
                 "yaw_band": yaw_band, "ray_gap_max": gap_cap})
    return config


def audit_publications(delivery, serial, combined, journal, output, report):
    """Check terminal snapshots and stock bus receipts before charging the stage."""
    output = Path(output)
    core = read(journal)
    require(report["clip_journal_sha256"] == digest(Path(journal).read_bytes())
            and report["clip_cache_sha256"] == core["clip_cache_sha256"],
            "Plane receipt does not bind the recurrent clip publication")
    buses = {name: delivery.stock_api().receipt(output / f"{name}.bus.json") for name in BUS_NAMES}
    parked = buses["directory"]["parked"]["text"]
    handoff = buses["directory"].get("handoff")
    require(all(bus["parked"]["text"] == parked and bus.get("handoff") == handoff
                and bus["complete"]["parked_text_unchanged"] for bus in buses.values()),
            "Plane contexts did not preserve the same untouched language state")

    stages = {}
    for name, program in (serial | combined).items():
        expected = report["stages"][name]
        ledger = read(output / f"{name}.ledger.json")
        require(expected["rows_sha256"] == program.wire["row_sha256"]
                and len(ledger) == expected["publications"], f"Plane {name} ledger differs from its compiled ABI")
        raw = pinned(output / f"{name}.final.bin", expected["snapshot_sha256"])
        meta, _, values = delivery.w.read_snapshot(raw)
        by_position = {int(row[0]): i for i, row in enumerate(meta)}
        positions = [record["terminal_position"] for record in ledger]
        order = [by_position[position] for position in positions]
        spec = program.wire["request"]
        require(len(order) == len(set(order)) and all(meta[i, 4] == program.wire["terminal_action"] for i in order)
                and all(values[i, spec["group"], spec["tag_channel"]] == 1 for i in order),
                f"Plane {name} snapshot contains a different terminal route")
        terminal = values[order]
        require(digest(terminal.tobytes()) == expected["f16_sha256"],
                f"Plane {name} retained F16 values differ from the publication")
        stages[name] = terminal

    counts = {name: report["stages"][name]["positions"] for name in stages}
    positions = {name: bus["complete"]["charged_positions"] for name, bus in buses.items()}
    require(positions == {"directory": counts["directory"], "sweep": counts["sweep"],
                          "ray-writer": counts["rays"] + counts["writer"]}
            and sum(positions.values()) == report["plane_stage_positions"],
            "Plane bus charged positions differ from the stage receipts")
    pinned(output / "planes.draws.json", report["draws_sha256"])
    return stages, positions


def prepare(args):
    """Prepare the physical continuation worker plane role."""
    import continuation_worker as worker
    from successor_bridge import CASE, bind_legacy_ports

    delivery = load_delivery(worker.admit.ROOT / "step4b")
    domain = read(args.admission)["domain"]
    config = read(args.planes_config)
    frame = config["frame"]
    gap_cap = config["ray_gap_max"]
    with ray_domain(delivery, domain, frame, gap_cap) as yaw_band:
        require(config["yaw_band"] == yaw_band, "Plane config and renderer admission domains differ")
        model = delivery.prepare_production(*(config[key] for key in MODEL_KEYS), prechecked=config["preflight"])
    stage = args.output / "opaque-stage"
    journal = stage / "core.verified.json"
    output = stage / "planes"

    def run(_opening, _start, inputs, _task):
        require(inputs.frame == frame, "Plane tile belongs to another physical tic")
        with (ray_domain(delivery, domain, frame, gap_cap),
              bind_legacy_ports(inputs, domain, stage / "ticker", plane_journal=delivery.j)):
            report = delivery.produce(journal, CASE, output, model)
        _, positions = audit_publications(delivery, model.serial, model.combined, journal, output, report)
        return {"plane_draws": sum(positions.values())}

    return run


def scene_for(delivery, state, angles):
    player = state["player"]
    camera = {key: player[key] for key in ("x", "y", "viewz", "angle", "pitch", "fixedcolormap")}
    camera["extralight"] = 0
    world = delivery.p.opaque.Map(delivery.p.WAD, state, angles)
    if "tail" in state:
        animations = state["tail"]["animations"]
    else:
        animations = [(kind, index, value) for kind, _, _, _, index, value in state["tail_entry"]["animations"]]
    return delivery.p.PlaneInputs(world, angles, camera, animations)


def replay(delivery, serial, combined, scene, report, fragments):
    records = {}
    unused = Path(".")
    planes, directory, _ = delivery.directory_stage(serial["directory"], scene, report, fragments,
                                                    None, unused, records, production=True)
    scene.commands, sweep = delivery.sweep_stage(serial["sweep"], scene, planes, None, unused, 1)
    draws, rays, _, writer, _, _ = delivery.combined_stage(combined, scene, None, unused, records)
    captures = dict(zip(delivery.NAMES, (directory, sweep, rays, writer), strict=True))
    return draws, captures


def dense_packet(program, operands, reverse):
    data = {program.registers[name]: value for name, value in operands.items()}
    phase = program.entry
    for _ in range(program.limit - 1):
        phase, data = program.circuit.ffn(phase, data, reverse, True)
    require(phase == program.terminal, f"Full linked {program.name} rows did not reach the terminal")
    group, fields = program.heads[0]
    values = [data.get(name, 0) for name in fields]
    require(all(0 <= value <= 255 for value in values), "Linked plane F16 publication exceeds byte lanes")
    packet = np.zeros((4, 256), dtype="<f2")
    packet[group, :len(fields)] = np.asarray(values, dtype=np.float32) / 256
    packet[group, len(fields)] = 1
    return packet


def qualify(study, cpu_root, output, retained):
    """Replay recurrent clip ingress and check native draws and retained device packets."""
    delivery = load_delivery(study)
    cpu_root, retained = Path(cpu_root), Path(retained)
    evidence = ROOT / "evidence"
    route = read(evidence / "two-command.json")
    native = native_tics(pinned(evidence / "trace.native.log.gz", route["native_trace_sha256"]))
    cpu_records = {item["frame"]: item for item in read(cpu_root / "planes/build.json")["frames"]}
    parser = PlaneSweep(delivery.j.PLANES)
    angles = delivery.p.opaque.Angles(delivery.p.SOURCE, delivery.Counter())
    result = {"runtime_target": "stock Prism b12128", "stock_execution_verified": False, "frames": []}
    for receipt in route["frames"]:
        frame = receipt["frame"]
        expected = cpu_records[frame]
        state = json.loads(pinned(evidence / f"{frame}-post.cpu.json", receipt["poststate_sha256"]))
        topology, topology_record = read_topology(cpu_root / "topology", receipt)
        require(expected["topology_sha256"] == topology_record["topology_sha256"]
                and expected["cpu_poststate_sha256"] == receipt["poststate_sha256"],
                f"CPU plane proof has another clip journal or poststate at tic {frame}")
        domain = {"angle": [word << delivery.p.FINE_SHIFT for word in expected["yaw_band"]]}
        scene = scene_for(delivery, state, angles)
        fragments = list(parser.fragments(topology["tiles"]))
        source = topology | {"range_count": len(fragments)}
        with ray_domain(delivery, domain, frame) as yaw_band:
            serial, assets = delivery.preflight(None, verify_assets=False)
            check_rows(serial, expected, yaw_band)
            split, combined = delivery.share_ray_writer(serial)
            draws, captures = replay(delivery, serial, combined, scene, source, fragments)
            batches = list(delivery.ray_input(scene))
            factors, _ = delivery.ray_results(scene, batches, captures["rays"].values, {})
            require(factors == delivery.p.projection_tensor(scene), f"Wrong fixed-point plane rays at tic {frame}")
            widened = sorted(key for key in factors if key[0] > GAP_CAP[1021])
            require([list(key) for key in widened] == expected["rays_beyond_earlier_gap"],
                    f"Rays beyond the earlier gap differ at tic {frame}")
            if widened:
                with patch.object(delivery.rays, "MAX_GAP", GAP_CAP[1021]):
                    flat_base = delivery.p.mounted_flat_base(scene, assets)
                    narrower = delivery.build("rays", angles, flat_base)
                fault = tuple(narrower.circuit.actions)[narrower.wire["fault_action"]]
                for keys, row in batches:
                    if any(abs(height - scene.z) > GAP_CAP[1021] for height, _ in keys):
                        for reverse in (False, True):
                            phase, data = narrower.circuit.ffn(narrower.entry, row, reverse, True)
                            require(phase == "gap" and narrower.circuit.ffn(phase, data, reverse, True)[0] == fault,
                                    "Earlier ray circuit admitted the widened ingress")
            inputs = {"rays": [row for _, row in batches], "writer": delivery.p.batch_inputs(scene, factors)}
            for name, rows in inputs.items():
                for row, packet in zip(rows, captures[name].values, strict=True):
                    for reverse in (False, True):
                        require(np.array_equal(dense_packet(combined[name], row, reverse), packet),
                                f"Dense linked {name} terminal differs at tic {frame}")
        reference = [canonical_draw(row) for row in native_draws(native[frame]) if row["path"] in PLANE_PATHS]
        require([canonical_draw(row) for row in draws] == reference, f"Ordered native plane draws differ at tic {frame}")
        for name in ("directory", "sweep"):
            capture = captures[name]
            values = capture.values[:, 3] if name == "directory" else capture.values
            require(digest(values.tobytes()) == expected["stages"][name]["terminal_f16_sha256"],
                    f"Terminal {name} bytes differ from the two-order CPU proof at tic {frame}")
        result["frames"].append({
            "frame": frame, "yaw_band": yaw_band, "ray_gap_max": GAP_CAP[frame], "ray_keys": len(factors),
            "max_gap": max(gap for gap, _ in factors), "ordered_native_draws": len(reference),
            "rays_rejected_by_earlier_circuit": widened,
            "full_linked_row_orders": 2, "linked_row_sha256": split.stats["row_sha256"],
            "stages": {name: {"positions": capture.positions, "publications": len(capture.values),
                              "f16_sha256": digest(capture.values.tobytes())} for name, capture in captures.items()},
        })
        print(f"Tic {frame}: {len(reference)} ordered native plane draws and {len(factors)} exact ray keys", flush=True)

    core = retained / "core.verified.json"
    journal = read(core)
    state = read(retained / "ticker.poststate.json")
    scene = scene_for(delivery, state, angles)
    fragments = list(delivery.j.fragments(journal, retained / "core.clips.bin", production=True))
    domain = read(REFERENCE.with_name("stock-tile.json"))["domain"]
    with ray_domain(delivery, domain, 1020):
        serial, _ = delivery.preflight(None, verify_assets=False)
        _, combined = delivery.share_ray_writer(serial)
        physical = retained / "planes"
        prior = read(physical / "planes.production.json")
        terminal, positions = audit_publications(delivery, serial, combined, core, physical, prior)
        draws, captures = replay(delivery, serial, combined, scene, journal, fragments)
    require(draws == read(physical / "planes.draws.json"), "Replay differs from ordered tic 1020 device draws")
    for name, captured in captures.items():
        require(captured.positions == prior["stages"][name]["positions"]
                and np.array_equal(captured.values, terminal[name]),
                f"CPU {name} replay differs from the retained tic 1020 device protocol")
    result["retained_1020"] = {"ordered_draws": len(draws), "matched_all_terminal_f16": True,
                               "bus_charged_positions": positions,
                               "clip_cache_sha256": journal["clip_cache_sha256"],
                               "draw_sha256": prior["draws_sha256"]}
    save_json(Path(output), result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--cpu-root", type=Path, required=True)
    parser.add_argument("--retained", type=Path, required=True, help="1020 opaque-stage archive")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    platform.uname()
    sys.addaudithook(cpu_only)
    qualify(args.study, args.cpu_root, args.output, args.retained)
