"""Use stock clip, texture, and reciprocal emitter source on the branch fragments."""

from types import SimpleNamespace

import numpy as np

from .qualify import digest, encode


class ClipFeedback:
    """CPU binding for the stock ClipSink's byte and FP32 feedback ports."""

    def __init__(self, circuit, clips, reverse):
        self.c = circuit
        self.clips = clips
        self.reverse = reverse
        self.raw = None
        self.positions = 0

    def step(self, phase, raw=None, keep=False):
        raw = self.raw if raw is None else raw
        data = {name: raw[self.c.lane(name)[0]] / self.clips.GAIN for name in self.c.lanes
                if raw[self.c.lane(name)[0]]}
        self.positions += 1
        # Shared carry rows can be registered under another phase.
        winner, values = self.c.ffn(phase, data, self.reverse, full=True)
        self.raw = np.zeros(self.clips.stock.WIDTH, dtype="<f4")
        self.raw[:2] = (8192, 24576)
        for name, value in values.items():
            self.raw[self.c.lane(name)[0]] = value * self.clips.GAIN
        return winner


def stock_clips(physical, source, inputs):
    from live_clip_join import ClipSink, clips, with_step

    circuit = with_step.build()
    wire = clips.abi(circuit)
    walls = inputs["walls"]
    banks = {}
    for wall in walls:
        seg, first, end = (wall[key] for key in ("seg", "first", "end"))
        for key, scale in (((seg, first), wall["scale1"]), ((seg, end - 1), wall["scale2"])):
            if banks.setdefault(key, scale) != scale:
                raise ValueError(f"Source replay disagrees on endpoint {key}")
    runs = []
    for reverse in (False, True):
        engine = ClipFeedback(circuit, clips, reverse)
        sink = ClipSink(engine, wire, scale_bank=banks, source_checks=False)
        scene = SimpleNamespace(map=source.map, angles=source.angles, x=source.x, y=source.y, z=source.z,
                                top_clip=[-1] * 80, bottom_clip=[50] * 80, solid=0)
        for wall in walls:
            seg, first, end = (wall[key] for key in ("seg", "first", "end"))
            _, side, scene.front, back = physical.source_fields(scene, seg)
            packet = SimpleNamespace(seg=seg, first=first, end=end, closed=bool(wall["flags"][-1]))
            sink.wall(scene, packet, side, back, False)
            for x, top, bottom, _, solid in wall["columns"]:
                if (scene.top_clip[x], scene.bottom_clip[x], scene.solid >> x & 1) != (top, bottom, solid):
                    raise ValueError(f"Stock clip disagrees with source fragment {wall['fragment']} at x={x}")
            if (sink.tiles[-1]["scale"], sink.tiles[-1]["scale_step"]) != (wall["scale1"], wall["scale_step"]):
                raise ValueError(f"Stock scale interpolation disagrees with source fragment {wall['fragment']}")
        runs.append((sink.tiles, engine.positions))
    if runs[0] != runs[1]:
        raise ValueError("Stock clip terminal outputs differ between FFN accumulation orders")
    tiles, positions = runs[0]
    return tiles, {"positions": positions, "ffn_rows": len(circuit.rows), "row_sha256": wire["row_sha256"],
                   "tiles": len(tiles), "fragments": len(walls), "terminal_fields_sha256": digest(encode(tiles)),
                   "full_ffn": True, "checked_accumulation_orders": 2}


def texture_input(physical, scene, tiles, wall_inputs):
    entries, texture_tiles = [], []
    for index, tile in enumerate(tiles):
        spans = []
        terms = tile["output"]
        t = physical.texture
        for lane, selected in enumerate(tile["selected"]):
            for tier in t.TIERS:
                lo, hi = (terms[physical.CLIP.OUTPUTS.index(f"{tier}_{part}_plus_1") * t.LANES + lane] - 1
                          for part in ("lo", "hi"))
                if selected and lo <= hi:
                    spans.append((lane, tier, lo, hi))
        if spans:
            frag, seg, x, first, end = (tile[key] for key in ("fragment", "segment", "tile_first", "first", "end"))
            line, side, front, back = physical.source_fields(scene, seg)
            scale = {"scale": tile["scale"], "scale_step": tile["scale_step"]}
            event = (seg, line, side, front, back, None, first, end, scale, (), {})
            entries.append(physical.encode(scene, event, x // t.LANES, *wall_inputs[frag - 1]["basis"]))
            texture_tiles.append(physical.Tile(index, frag, seg, x, spans))
    return entries, texture_tiles


def draw(scene, inputs, catalog, recurrent_clips=None):
    from world_ingress import physical

    tiles, clip_receipt = stock_clips(physical, scene, inputs) if recurrent_clips is None else recurrent_clips
    texture_entries, texture_tiles = texture_input(physical, scene, tiles, inputs["walls"])
    texture = physical.circuit(scene.angles)
    t = physical.texture
    forward, addresses, f16 = physical.replay(texture, texture_entries, scene.angles, False)
    reverse, reversed_addresses, reversed_f16 = physical.replay(texture, texture_entries, scene.angles, True)
    np.testing.assert_array_equal(addresses, reversed_addresses)
    np.testing.assert_array_equal(f16.view("<u2"), reversed_f16.view("<u2"))
    if forward != reverse:
        raise ValueError("Stock wall texture decoding differs between FFN accumulation orders")
    rows = physical.compact_clip(f16, texture_tiles)
    wall = physical.wall
    emitter = physical.post_clip_rounded.build()
    batches, entries = physical.wall_batches(emitter, rows)
    seeds = wall.seeds()
    memory = wall.rom.PhysicalROM(seeds)
    raw_draws, positions = [], len(seeds)
    for batch in batches:
        first, route = wall.run(emitter, memory, batch, full=True)
        second, other_route = wall.run(emitter, memory, batch, reverse=True, full=True)
        if first is None or first != second or route != other_route:
            raise ValueError("Stock wall emitter did not produce matching terminal descriptors")
        raw_draws.extend(first)
        positions += len(route)
    bad = batches[0][0]
    correct = bad["scale0"] + 256 * bad["scale1"]
    page = (correct - wall.SCALE_MIN) // wall.rom.PAGE_BYTES
    rejected, _ = wall.run(emitter, memory, [bad], wrong_page=(page + 1) % len(seeds), full=True)
    if rejected is not None:
        raise ValueError("Wall emitter accepted a mismatched reciprocal page")
    draws = []
    for row in raw_draws:
        asset_id, tex_col = row["texture_id"], row["source_column"]
        asset = catalog.get("T", asset_id)
        draws.append({"path": "wall", "kind": "column", "address": row["address"], "stride": row["stride"],
                      "length": row["length"], "flags": 1, "step_x": row["step_x"], "step_y": 0,
                      "texheight": row["texheight"], "asset": asset.name, "asset_kind": "T", "asset_id": asset_id,
                      "source_base": tex_col * asset.height, "colormap": row["colormap"], "map_index": 0,
                      "fraction": [row["frac"], 0], "translation": -1})
    scales = [row["scale0"] + 256 * row["scale1"] for row in rows]
    texture_positions = len(list(t.seed_values(scene.angles.tangent))) + len(texture_entries) * len(t.STAGES)
    return draws, {"clip": clip_receipt, "texture": {
        "positions": texture_positions, "entries": len(texture_entries), "ffn_rows": len(texture.rows),
        "row_sha256": t.abi(texture)["row_sha256"], "terminal_f16_sha256": digest(f16.tobytes()),
    }, "emitter": {"positions": positions, "batches": len(batches), "ffn_rows": len(emitter.rows),
                   "row_sha256": wall.abi(emitter)["row_sha256"], "entries_sha256": digest(entries),
                   "scales": [min(scales), max(scales)], "seed_rows": len(seeds), "wrong_page_rejected": True},
        "positions": clip_receipt["positions"] + texture_positions + positions, "ffn_accumulation_orders": 2}
