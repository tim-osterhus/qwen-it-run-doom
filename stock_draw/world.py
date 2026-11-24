"""Evaluate stock world-overlay circuits from recurrent clip terminals."""

from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from .qualify import digest, encode


class WorldCircuits:
    def __init__(self):
        import linked_post
        import silhouette
        import stock_order

        self.silhouette = silhouette.build()
        self.order = stock_order.Linked(tuple(build() for build in stock_order.BUILD))
        self.posts = linked_post.build()


def clip_ingress(frontend, ingress, angles, world, camera, state, geometry):
    """Collect reference fragments and clip columns for standalone qualification."""
    class ClipIngress(frontend.Renderer):
        def wall_range(self, seg, line, side, back, closed, first, end):
            before = self.solid
            super().wall_range(seg, line, side, back, closed, first, end)
            after = self.solid | (((1 << end) - (1 << first)) if closed else 0)
            physical = ingress.physical
            rec = physical.basis.read_basis(world, seg)
            distance, _ = basis = physical.basis.operands(camera, rec)
            _, _, _, _, _, angle, _ = world.seg_basis[seg]
            ray = angles.rays[end - 1]
            n = frontend.fixed_mul(angles.focal_y, angles.sine[(self.angle + ray - angle) >> 19 & 8191])
            d = frontend.fixed_mul(distance, angles.sine[(frontend.A90 + ray) >> 19 & 8191])
            height = max(1, (self.front.ceiling - self.front.floor) >> 16)
            index = max(0, (height >> 7).bit_length() - 1)
            cap = (2048, 1024, 1024, 512, 512, 256, 256, 128, 64)[index] * frontend.F
            endpoint = max(256, min(cap, frontend.fixed_div(n, d))) if d > (n >> 16) else cap
            saved = self.ranges[-1]
            left = saved["scale"]
            if geometry is not None:
                scales, bases = geometry
                actual = (scales.get((seg, first)), scales.get((seg, end - 1)), bases.get(seg))
                if actual != (left, endpoint, basis):
                    raise ValueError(f"Stock geometry disagrees with source wall basis or endpoint for seg {seg}")
                left, endpoint, basis = actual
            columns = [(x, self.top_clip[x], self.bottom_clip[x], before >> x & 1, after >> x & 1)
                       for x in range(first, end)]
            walls.append({"fragment": len(walls) + 1, "seg": seg, "line": line, "first": first, "end": end,
                          "scale1": left, "scale2": endpoint, "scale_step": saved["scale_step"],
                          "flags": [int(closed)], "line_flags": world.lines[line][2], "columns": columns,
                          "vertices": [world.vertices[i] for i in world.segs[seg][:2]],
                          "front_back": ingress.sectors(self.front, back), "basis": basis,
                          "side": {key: side[key] for key in ("midtexture", "rowoffset")}})

    walls = []
    scene = ClipIngress(world, angles, camera, state["tail"]["animations"])
    scene.walk(len(world.nodes) - 1)
    leaves, members = ingress.sector_inputs(world, state, [{"record": leaf} for leaf in scene.subsector_ids])
    return scene, {"camera": camera, "walls": walls, "leaves": leaves, "linked_members": members}


def bind_clip_columns(walls, tiles, kernel, width):
    """Bind wall silhouettes to the clip circuit's terminal lanes."""
    lanes, height = kernel.LANES, kernel.HEIGHT
    fields = [kernel.OUTPUTS.index(kind) * lanes for kind in kernel.STATE]
    state = [(0, height + 1, 0)] * width
    terminals = iter(tiles)
    position = -1
    result = []
    for fragment, wall in enumerate(walls, 1):
        seg, first, end = (wall[key] for key in ("seg", "first", "end"))
        if fragment != wall["fragment"] or not 0 <= first < end <= width:
            raise ValueError(f"Invalid stock overlay fragment {fragment}")
        columns = []
        for at in range(first // lanes * lanes, end, lanes):
            tile = next(terminals, None)
            if tile is None:
                raise ValueError(f"Missing stock clip terminal for fragment {fragment} at x={at}")
            identity = (fragment, seg, first, end, at, at + lanes, int(at + lanes >= end))
            tile_identity = tuple(tile[key] for key in ("fragment", "segment", "first", "end", "tile_first",
                                                         "next_tile", "fragment_done"))
            if identity != tile_identity or tile["terminal_position"] <= position:
                raise ValueError(f"Unexpected stock clip terminal for fragment {fragment} at x={at}")
            position = tile["terminal_position"]
            if (tile["scale"], tile["scale_step"], tile["wall_flags"][-1]) != (
                wall["scale1"], wall["scale_step"], wall["flags"][-1]
            ):
                raise ValueError(f"Stock clip terminal operands differ for fragment {fragment}")
            selected, output = tile["selected"], tile["output"]
            if len(selected) != lanes or len(output) != len(kernel.OUTPUTS) * lanes:
                raise ValueError(f"Invalid stock clip terminal width for fragment {fragment}")
            for lane, active in enumerate(selected):
                x = at + lane
                previous = state[x]
                top, bottom, solid = (output[field + lane] for field in fields)
                if (not 0 <= top <= height + 1 or not 0 <= bottom <= height + 1 or solid not in (0, 1)
                        or active != int(first <= x < end) or (active and previous[2])
                        or (not active and (top, bottom, solid) != previous)):
                    raise ValueError(f"Invalid stock clip state for fragment {fragment} at x={x}")
                if active:
                    state[x] = (top, bottom, solid)
                    columns.append((x, top - 1, bottom - 1, previous[2], solid))
        result.append(wall | {"columns": columns})
    if next(terminals, None) is not None:
        raise ValueError("Unexpected stock clip terminals after the final fragment")
    top = [value - 1 for value, _, _ in state]
    bottom = [value - 1 for _, value, _ in state]
    solid = sum(value << x for x, (_, _, value) in enumerate(state))
    return result, (top, bottom, solid)


def actor_packets(angles, assets, actors, camera, player):
    import actor_rotation as rotation
    import actor_transform as transform
    from feedback import evaluate
    from link_projection import GROUPS, Linked
    from project_actors import STAGES, project
    from qualify_projection import SIGNED, VISIBLE, read_packet

    one = 65536
    yaw = ((camera["angle"] - 1) >> 19) // 64 * 64
    domain = {axis: (camera[axis] // one * one, (camera[axis] // one + 1) * one) for axis in "xy"}
    domain["angle"] = (yaw << 19, (yaw + 64) << 19)
    observations, packet_bytes = [], [[], []]
    # Rotation reads only actor-minus-camera deltas. Shift both signed high
    # limbs by whole map units to keep the original stock camera guard.
    shifts = {axis: max(-512, min(511, camera[axis] // one)) - camera[axis] // one for axis in "xy"}
    rotation_rebased = any(shifts.values())
    with (patch.object(transform, "CAMERA_DOMAIN", domain),
          patch.multiple(transform.g, YAW_LO=yaw, YAW_HI=yaw + 64)):
        pairs = {name: Linked(angles, name) for name in GROUPS}
        by_stage = {stage: pairs[name] for name, stages in GROUPS.items() for stage in stages}
        for reverse, archive in zip((False, True), packet_bytes, strict=True):
            def decode(stage, packets):
                pair = by_stage[stage]
                if stage == "rotation" and rotation_rebased:
                    rebased = []
                    for packet in packets:
                        packet = packet.copy()
                        for axis, shift in shifts.items():
                            packet[f"c{axis}h"] += shift
                            for lane in range(rotation.LANES):
                                packet[rotation.name(lane, f"{axis}h")] += shift
                        rebased.append(packet)
                    packets = rebased
                data = [pair.entry(stage, packet) for packet in packets]
                fields = evaluate(pair.circuit, pair.schedules[stage], data, pair.outputs[stage],
                                  reverse=reverse, full=True)
                np.testing.assert_array_equal(fields, fields.astype(np.uint8))
                archive.append((fields.astype("<f4") / 256).astype("<f2").tobytes())
                return [read_packet(row, STAGES[stage].FIELDS, SIGNED[stage]) for row in fields]

            observations.append(project(actors, camera, assets, player, decode))
    if observations[0] != observations[1] or packet_bytes[0] != packet_bytes[1]:
        raise ValueError("Linked actor projection differs between FFN accumulation orders")
    sprites, culls, positions = observations[0]
    return sprites, VISIBLE, {"row_sha256": {name: pair.fingerprint for name, pair in pairs.items()},
                              "ffn_rows": {name: len(pair.circuit.rows) for name, pair in pairs.items()},
                              "terminal_f16_sha256": digest(b"".join(packet_bytes[0])),
                              "actor_culls": dict(Counter(culls.values())), "positions_by_route": positions,
                              "yaw_band_fine": [yaw, yaw + 64],
                              "rotation_origin_shift_units": shifts,
                              "positions": sum(row["charged_positions"] for row in positions.values())}


def mask_packets(mask, scene, walls, silhouettes):
    physical = mask.physical
    t = mask.texture
    circuit = t.build([ray >> t.opaque.FINE_SHIFT for ray in scene.angles.rays[:80]], masked_middle=True)
    blocks, entries = [], []
    for row, shape in zip(walls, silhouettes, strict=True):
        if not shape["masked"]:
            continue
        seg, first, end = (row[key] for key in ("seg", "first", "end"))
        line, side, front, back = physical.source_fields(scene, seg)
        scale = {"scale": row["scale1"], "scale_step": row["scale_step"]}
        event = (seg, line, side, front, back, None, first, end, scale, (), {})
        for tile in range(first // t.LANES, (end - 1) // t.LANES + 1):
            blocks.append((row["fragment"], tile * t.LANES, first, end))
            entries.append(physical.encode(scene, event, tile, *row["basis"]))
    first, reads, packet = physical.replay(circuit, entries, scene.angles, False)
    second, other_reads, reversed_packet = physical.replay(circuit, entries, scene.angles, True)
    np.testing.assert_array_equal(packet.view("<u2"), reversed_packet.view("<u2"))
    np.testing.assert_array_equal(reads, other_reads)
    if first != second:
        raise ValueError("Masked texture decoding differs between FFN accumulation orders")
    cols = mask.bind_columns(blocks, first)
    wire = t.abi(circuit)
    return cols, {"positions": 64 + len(entries) * len(t.STAGES), "entries": len(entries),
                  "ffn_rows": len(circuit.rows), "row_sha256": wire["row_sha256"],
                  "terminal_f16_sha256": digest(packet.tobytes())}


def order_packets(order, linked, sprites, walls):
    results, archives = [], []
    for reverse in (False, True):
        stats, archive = {}, []

        def call(program, entries):
            stats[program.program] = 0
            for data in entries:
                values = linked.cpu(program, data, reverse)
                stats[program.program] += len(program.stages)
                half = (np.asarray(values, dtype=np.float32) / order.GAIN).astype("<f2")
                np.testing.assert_array_equal(half.astype(np.float32) * order.GAIN, values)
                archive.append(half.tobytes())
                yield values

        results.append((order.execute(linked.programs, sprites, walls, call), stats))
        archives.append(archive)
    if results[0] != results[1] or archives[0] != archives[1]:
        raise ValueError("World order differs between FFN accumulation orders")
    (_, _, _, events), stats = results[0]
    return events, {"positions": sum(stats.values()), "positions_by_route": stats,
                    "row_sha256": linked.fingerprint, "ffn_rows": len(linked.circuit.rows),
                    "terminal_f16_sha256": digest(b"".join(archives[0]))}


def post_packets(linked_post, linked, name, rows):
    groups = list(linked_post.batches(name, rows))
    c = next(program for program in linked.programs if program.program == name)
    forward, reverse = (np.asarray([linked.cpu(c, data, backward) for _, data in groups], dtype=np.float32)
                        for backward in (False, True))
    np.testing.assert_array_equal(forward, reverse)
    half = (forward / linked_post.order.GAIN).astype("<f2")
    restored = half.astype(np.float32) * linked_post.order.GAIN
    np.testing.assert_array_equal(restored, forward)
    return linked_post.decode(name, groups, restored), {
        "positions": len(groups) * len(c.stages), "entries": len(rows), "ffn_rows": len(linked.circuit.rows),
        "row_sha256": linked.fingerprint, "terminal_f16_sha256": digest(half.tobytes()),
    }


def draw(circuits, frontend, state, assets, source_paths, geometry=None):
    import world_ingress as ingress

    from .walls import stock_clips

    source, wad, _ = source_paths
    angles = frontend.Angles(source, Counter())
    world = frontend.Map(wad, state, angles)
    camera = camera_for(state)
    scene, inputs = clip_ingress(frontend, ingress, angles, world, camera, state, geometry)
    tiles, clip_receipt = stock_clips(ingress.physical, scene, inputs)
    return draw_from_ingress(circuits, frontend, state, assets, scene, inputs, tiles, clip_receipt)


def camera_for(state):
    return {key: state["player"][key] for key in ("x", "y", "viewz", "angle", "pitch", "fixedcolormap")} | {
        "extralight": 0
    }


def checked_clip_input(scene, inputs, tiles, receipt, kernel, width, camera):
    if inputs["camera"] != camera or (scene.x, scene.y, scene.z, scene.angle) != tuple(
        camera[key] for key in ("x", "y", "viewz", "angle")
    ):
        raise ValueError("Stock overlay clip terminals belong to a different camera")
    if (receipt["tiles"], receipt["fragments"], receipt["terminal_fields_sha256"]) != (
        len(tiles), len(inputs["walls"]), digest(encode(tiles))
    ):
        raise ValueError("Stock overlay clip terminal receipt differs")
    walls, terminal = bind_clip_columns(inputs["walls"], tiles, kernel, width)
    if terminal != (scene.top_clip, scene.bottom_clip, scene.solid):
        raise ValueError("Stock overlay clip state differs from the recurrent carry")
    return inputs | {"walls": walls}


def draw_from_ingress(circuits, frontend, state, assets, scene, inputs, tiles, clip_receipt):
    import linked_post
    import masked_middle as mask
    import order
    import silhouette
    import world_draws
    import world_ingress as ingress

    camera = camera_for(state)
    inputs = checked_clip_input(scene, inputs, tiles, clip_receipt, ingress.physical.CLIP, frontend.WIDTH, camera)
    angles, world = scene.angles, scene.map
    clips, visits = silhouette.cpu(circuits.silhouette, inputs)
    if (clips, visits) != silhouette.cpu(circuits.silhouette, inputs, True):
        raise ValueError("Stock silhouette differs between FFN accumulation orders")
    actors = ingress.actor_inputs(inputs["leaves"], inputs["linked_members"], visits)
    rows, visible, actor_receipt = actor_packets(angles, assets, actors, camera, state["player"]["id"])
    scalar = frontend.LayerRenderer(world, angles, state, assets, camera)
    for actor in actors:
        scalar.project_sprite(actor, actor["light"])
    for row, reference in zip(rows, scalar.vissprites, strict=True):
        if any(row[field] != getattr(reference, field) for field in visible):
            raise ValueError(f"Actor {row['actor']} differs from exact source projection")
    sprites = [SimpleNamespace(**row) for row in rows]
    masked, mask_receipt = mask_packets(mask, scene, inputs["walls"], clips)
    wall_list = order.selected_walls(inputs["walls"], clips)
    events, order_receipt = order_packets(order, circuits.order, sprites, wall_list)
    walls = [row | clip for row, clip in zip(inputs["walls"], clips, strict=True)]
    candidates = world_draws.candidates(events, sprites, walls, masked, actors, camera, assets)
    selected, column_receipt = post_packets(linked_post, circuits.posts, "columns", [row for _, row in candidates])
    posts = world_draws.posts(candidates, selected, assets, world_draws.reciprocal_rom())
    projected, post_receipt = post_packets(linked_post, circuits.posts, "posts", [row for row, _ in posts])
    batches = list(silhouette.entries(camera, inputs["walls"], inputs["leaves"]))
    receipt = {
        "silhouette": {"positions": len(batches) * len(silhouette.STAGES), "walls": len(walls), "leaves": len(visits),
                       "ffn_rows": len(circuits.silhouette.rows), "row_sha256": silhouette.wire(circuits.silhouette)["row_sha256"],
                       "results_sha256": digest(encode([clips, visits]))},
        "actor_projection": actor_receipt, "masked_columns": mask_receipt, "order": order_receipt,
        "sprite_columns": column_receipt, "overlay_posts": post_receipt,
        "positions": sum((len(batches) * len(silhouette.STAGES), *(part["positions"] for part in
                         (actor_receipt, mask_receipt, order_receipt, column_receipt, post_receipt)))),
        "ffn_accumulation_orders": 2,
        "ingress": "Stock recurrent terminal clip state from the live post-tic wall fragments",
        "clip_binding": {"tiles": len(tiles), "terminal_fields_sha256": clip_receipt["terminal_fields_sha256"],
                         "columns_sha256": digest(encode([wall["columns"] for wall in inputs["walls"]]))},
    }
    return world_draws.descriptors(posts, projected), receipt, scene, inputs
