"""Evaluate checked-in stock draw circuit source on the two carried branch tics."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import struct
import sys

import verify_evidence as native


REPO = Path(__file__).resolve().parents[1]
SCHEMA = "doom-continuation-stock-draw-cpu-v1"


def digest(raw):
    return sha256(raw).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def encode(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def bind_sources(study):
    root = study.parent
    final = root / "opaque3a/final"
    legacy = root / "step3b"
    sys.path[:0] = [str(path) for path in (
        study / "renderer", root / "step4a/renderer", root / "layers", legacy,
        legacy / "screen_layers", legacy / "lazy_overlay", legacy / "world_projection",
        legacy / "world_order", final / "range/eager_scale/live_operands",
        final / "planes", final / "traversal", final / "runtime", study / "freeplay-cpu/renderer",
    )]


def cpu_only(event, args):
    if event == "open" and isinstance(args[0], (str, bytes)):
        path = str(args[0]).lower()
        if ".gguf" in path or path.endswith(".safetensors"):
            raise RuntimeError("Stock draw qualification cannot open model files")
    if event in {"subprocess.Popen", "os.system", "os.exec", "os.spawn", "os.startfile"}:
        raise RuntimeError("Stock draw qualification cannot launch external processes")


def bind_state(post, anchor):
    tail = post["tail_entry"]
    counter, visible, *_ = tail["hud"]
    frame = post["frame"]
    elapsed = post["boundary"]["gametic"] - anchor["gametic"]
    if elapsed != frame - 1020 or anchor["message_counter"] - elapsed != counter:
        raise ValueError("The carried HUD countdown does not descend from the 1020 widget")
    widget = anchor | {"message_counter": counter + 1, "visible": bool(visible),
                       "gametic": post["boundary"]["gametic"]}
    state = post | {"tail": {"hud_counter": counter, "status": tail["status"],
                             "animations": [(kind, index, value) for kind, _, _, _, index, value
                                            in tail["animations"]]}}
    return state, widget


def screen_draws(screen, circuit, assets, state, widget):
    import numpy as np

    terminal = [[], []]
    results = []
    for reverse, packets in zip((False, True), terminal, strict=True):
        def call(port, data):
            row = screen.packet(circuit, port, data, reverse)
            packets.append((port, row.copy()))
            return screen.decode(row)

        results.append(screen.compute(call, assets, state, widget))
    if results[0] != results[1]:
        raise ValueError("Screen draw descriptors differ between FFN accumulation orders")
    for (left_port, left), (right_port, right) in zip(*terminal, strict=True):
        if left_port != right_port:
            raise ValueError("Screen operation routes differ between FFN accumulation orders")
        np.testing.assert_array_equal(left.view("<u2"), right.view("<u2"))
    (hud, _, progress, weapon), ledger = results[0]
    return weapon + hud + progress, ledger | {
        "ffn_rows": len(circuit.rows), "row_sha256": screen.abi(circuit)["row_sha256"],
        "terminal_f16_sha256": digest(b"".join(row.tobytes() for _, row in terminal[0])),
        "ffn_accumulation_orders": 2,
    }


def require_same(candidate, expected, canonical, label):
    if len(candidate) != len(expected):
        raise ValueError(f"{label} draw count differs: {len(candidate)} != {len(expected)}")
    for index, (actual, reference) in enumerate(zip(candidate, expected, strict=True), 1):
        if canonical(actual) != canonical(reference):
            raise ValueError(f"{label} draw {index} differs: {canonical(actual)} != {canonical(reference)}")


def source_draws(scene, rows, assets):
    result = []
    for row in rows:
        if row["kind"] == "span":
            source = {"asset_kind": "F", "asset_id": assets.lump_ids[row["asset"]], "source_base": 0}
        else:
            texture = row["texture_id"]
            source = {"asset_kind": "T", "asset_id": texture,
                      "source_base": row["source_column"] * scene.map.texture_dims[texture][1]}
        result.append(row | source | {"translation": -1})
    return result


def source_planes(scene, assets):
    start = len(scene.runs)
    scene.draw_planes()
    return source_draws(scene, scene.runs[start:], assets)


def sample(adapter, sampler, draw_cpu, catalog, base_atlas, opaque, overlays, state, output):
    atlas = draw_cpu.mount(catalog, base_atlas, opaque)
    prepared = adapter.prepare(opaque, overlays, state, output / "sampler-input", bound_ingress=(catalog, atlas))
    model, atlas = prepared.model, prepared.atlas
    tensors = model.attention()
    observed = []
    for reverse in (False, True):
        ready = list(sampler.ready_feeds(model.ff, prepared.feeds, reverse))
        if len(ready) != prepared.receipt["packets"] or sum(map(bool, ready)) != len(prepared.draws):
            raise ValueError("Sampler feedback does not cover every draw")
        cache = sampler.DemandReplay(model, atlas, tensors)
        journal, _ = adapter.q.replay(model, cache, ready, reverse)
        frame, stores = adapter.compose(journal.tobytes(), prepared.draws)
        observed.append((frame, stores, journal.tobytes(), len(cache.row_by_id)))
    if observed[0] != observed[1]:
        raise ValueError("Sampler stores differ between FFN accumulation orders")
    frame, stores, journal, seeds = observed[0]
    (output / "full.indexed").write_bytes(frame)
    (output / "full.stores.bin").write_bytes(stores)
    (output / "sampler.journal.bin").write_bytes(journal)
    return {"positions": seeds + len(ready) + adapter.q.DRAIN, "seed_rows": seeds,
            "journal_sha256": digest(journal), "ffn_accumulation_orders": 2}


def checked_geometry(directory, accepted, state):
    frame = accepted["frame"]
    post = accepted["poststate_sha256"]
    row, = [report for report in read(directory / "build.json")["frames"] if report["frame"] == frame]
    if row["cpu_poststate_sha256"] != post or row["command_hex"] != accepted["command_hex"]:
        raise ValueError(f"Geometry bank belongs to a different frame {frame} post-tic state")
    if any(row["camera"][key] != state["player"][key] for key in row["camera"] if key != "extralight"):
        raise ValueError(f"Geometry bank belongs to a different frame {frame} camera")

    def unpack(name, layout, key_size):
        path = directory / str(frame) / name
        packets = list(struct.iter_unpack(layout, native.pinned(path, row["files_sha256"][name])))
        keys = [packet[:key_size] for packet in packets]
        if keys != sorted(set(keys)):
            raise ValueError(f"Invalid ordered or repeated geometry keys in {name}")
        return {key: packet[key_size:] for key, packet in zip(keys, packets, strict=True)}

    raw_scales = unpack("cpu-scale-bank.bin", "<HBI", 2)
    scale = {key: value[0] for key, value in raw_scales.items()}
    basis = {key[0]: value for key, value in unpack("cpu-wall-basis.bin", "<Hii", 1).items()}
    return (scale, basis), {"producer": "source-evaluated stock distance and scale circuits",
                            "input_sha256": row["files_sha256"], "stages": row["stages"]}


def verify_render(output, draws, rows, tic):
    native.verify_draws(draws, rows, tic)
    raw_stores = (output / "full.stores.bin").read_bytes()
    stores = list(native.STORE.iter_unpack(raw_stores))
    native_stores = [(int(row[1]), int(row[3]), int(row[4])) for row in rows if row[0] == "RF_W" and row[5] == "-1"]
    order = native.store_order(stores)
    if Counter(stores) != Counter(native_stores) or order != native.store_order(native_stores) or len(order) != native.PIXELS:
        raise ValueError(f"Tic {tic} differs from PrBoom+ in indexed stores or per-destination store order")
    indexed = (output / "full.indexed").read_bytes()
    epoch, expected = native.one(rows, "RF_END")
    if int(epoch) != tic or indexed != bytes.fromhex(expected):
        raise ValueError(f"Tic {tic} differs from the PrBoom+ indexed frame")
    return {"draws": len(draws), "stores": len(stores), "ordered_destinations": len(order),
            "indexed_bytes": len(indexed), "stores_sha256": digest(raw_stores), "indexed_sha256": digest(indexed)}


def qualify(study, widget_path, output, evidence, plane_directory=None, geometry_directory=None, topology_directory=None):
    bind_sources(study)
    import frontend
    import world_ingress  # Load the texture source before switching to the sampler qualifier.

    sys.modules.pop("qualify", None)  # The texture and sampler source trees have different qualifiers.
    import adapter
    import draw_cpu
    import qualify_overlay_lazy as sampler
    import screen
    from .walls import draw as draw_walls
    from .world import WorldCircuits, draw as draw_world, draw_from_ingress

    if topology_directory is not None and (geometry_directory is None or plane_directory is None):
        raise ValueError("Live topology requires the matching geometry and plane builds")
    if topology_directory is not None:
        from runtime.build_topology import read_topology
        from . import bsp

    widget_bytes = widget_path.read_bytes()
    anchor = json.loads(widget_bytes)
    prior = read(evidence / "two-command.json")
    catalog, base_atlas = adapter.bind_ingress()
    screen_circuit = screen.build(catalog)
    world_circuits = WorldCircuits()
    source_paths = (adapter.SOURCE, adapter.WAD, adapter.SUPPORT)
    report = {"schema": SCHEMA, "native_trace_sha256": prior["native_trace_sha256"],
              "hud_widget_sha256": digest(widget_bytes), "frames": []}
    output.mkdir()
    completed = []
    for accepted in prior["frames"]:
        frame = accepted["frame"]
        post_bytes = (evidence / f"{frame}-post.cpu.json").read_bytes()
        if digest(post_bytes) != accepted["poststate_sha256"]:
            raise ValueError(f"Unexpected CPU poststate for frame {frame}")
        state, widget = bind_state(json.loads(post_bytes), anchor)
        if geometry_directory is None:
            geometry, geometry_receipt = None, {"producer": "exact source wall basis and endpoint arithmetic"}
        else:
            geometry, geometry_receipt = checked_geometry(geometry_directory, accepted, state)
        screen_rows, screen_receipt = screen_draws(screen, screen_circuit, catalog, state, widget)
        canonical = [native.canonical_draw(row) for row in screen_rows]
        (output / f"{frame}-screen.canonical.json").write_bytes(encode(canonical))
        print(f"Frame {frame} screen stage generated {len(screen_rows)} descriptors", flush=True)
        stage_topology = None
        recurrent_clips = None
        if topology_directory is None:
            world_rows, world_receipt, scene, inputs = draw_world(world_circuits, frontend, state, catalog, source_paths, geometry)
        else:
            packet, stage_topology = read_topology(topology_directory, accepted)
            hashes = geometry_receipt["input_sha256"]
            if (stage_topology["wad_program_sha256"], stage_topology["scale_bank_sha256"]) != (
                hashes["wad-program.bin"], hashes["cpu-scale-bank.bin"]
            ):
                raise ValueError(f"Topology belongs to a different frame {frame} geometry bank")
            scene, inputs = bsp.hydrate(state, packet, frontend, source_paths)
            recurrent_clips = packet["tiles"], packet["clip_receipt"]
            world_rows, world_receipt, scene, inputs = draw_from_ingress(
                world_circuits, frontend, state, catalog, scene, inputs, *recurrent_clips
            )
        canonical = [native.canonical_draw(row) for row in world_rows]
        (output / f"{frame}-world.canonical.json").write_bytes(encode(canonical))
        print(f"Frame {frame} world stage generated {len(world_rows)} descriptors", flush=True)
        wall_rows, wall_receipt = draw_walls(scene, inputs, catalog, recurrent_clips)
        canonical = [native.canonical_draw(row) for row in wall_rows]
        (output / f"{frame}-walls.canonical.json").write_bytes(encode(canonical))
        print(f"Frame {frame} wall stage generated {len(wall_rows)} descriptors", flush=True)
        if plane_directory is None:
            planes = source_planes(scene, catalog)
            plane_receipt = {"producer": "source PrBoom-derived visplane arithmetic"}
        else:
            pin, = [row for row in read(plane_directory / "build.json")["frames"] if row["frame"] == frame]
            if pin["cpu_poststate_sha256"] != digest(post_bytes):
                raise ValueError(f"Plane descriptors belong to a different frame {frame} post-tic state")
            if stage_topology is not None and pin.get("topology_sha256") != stage_topology["topology_sha256"]:
                raise ValueError(f"Plane descriptors belong to a different frame {frame} topology packet")
            filename = "cpu-plane-draws.json"
            data = native.pinned(plane_directory / str(frame) / filename, pin["files_sha256"][filename])
            planes = json.loads(data)
            producer = ("stock plane directory, sweep, ray and writer circuits from recurrent clips" if stage_topology else
                        "source-evaluated stock ray and writer circuits from scalar spans")
            plane_receipt = {"producer": producer,
                             "input_sha256": digest(data), "stages": pin["stages"]}
        opaque = wall_rows + planes
        overlays = world_rows + screen_rows
        all_rows = opaque + overlays
        destination = output / str(frame)
        destination.mkdir()
        sample_receipt = sample(adapter, sampler, draw_cpu, catalog, base_atlas, opaque, overlays, state, destination)
        canonical = [native.canonical_draw(row) for row in all_rows]
        raw = encode(canonical)
        (output / f"{frame}-draws.canonical.json").write_bytes(raw)
        report["frames"].append({
            "frame": frame, "poststate_sha256": digest(post_bytes), "command_hex": accepted["command_hex"],
            "stages": {"geometry": geometry_receipt, "screen": screen_receipt, "world": world_receipt, "walls": wall_receipt,
                       "planes": plane_receipt, "sampler": sample_receipt, **({"topology": stage_topology} if stage_topology else {})},
            "canonical_draws_sha256": digest(raw),
            "draws_by_path": dict(Counter(row["path"] for row in all_rows)),
        })
        completed.append((frame, destination, all_rows))
    frames = native.native_tics(native.pinned(evidence / "trace.native.log.gz", prior["native_trace_sha256"]))
    for (frame, destination, draws), row in zip(completed, report["frames"], strict=True):
        row["native"] = verify_render(destination, draws, frames[frame], frame)
        print(f"Frame {frame} matched native draws, stores, per-destination order, and indexed pixels", flush=True)
    report["controls"] = {}
    indexed = (output / "1022/full.indexed").read_bytes()
    for route, control in prior["branch_controls"].items():
        alternate = (evidence / f"{route}-1022.indexed").read_bytes()
        count = sum(a != b for a, b in zip(indexed, alternate, strict=True))
        if count <= 0 or count != control["frame_1022_different_pixels"]:
            raise ValueError(f"Turn output has an unexpected pixel difference for {route}")
        report["controls"][route] = {"different_pixels": count, "indexed_sha256": digest(alternate)}
    (output / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


def main():
    import platform

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True, help="path to the private research step4b source")
    parser.add_argument("--widget", type=Path, required=True, help="path to the accepted frame 1020 HUD widget")
    parser.add_argument("--output", type=Path, required=True, help="fresh output directory")
    parser.add_argument("--evidence", type=Path, default=REPO / "evidence")
    parser.add_argument("--planes", type=Path, help="directory of independently generated per-frame plane descriptors")
    parser.add_argument("--geometry", type=Path, help="directory of independently generated per-frame scale and wall basis banks")
    parser.add_argument("--topology", type=Path, help="directory of recurrent BSP and clip packets from the projection and geometry banks")
    options = parser.parse_args()
    platform.uname()  # Resolve NumPy's Windows host metadata before disabling subprocesses.
    sys.addaudithook(cpu_only)
    qualify(options.study.resolve(), options.widget, options.output, options.evidence, options.planes, options.geometry,
            options.topology)


if __name__ == "__main__":
    main()
