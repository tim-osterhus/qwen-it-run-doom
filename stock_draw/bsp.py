"""Evaluate the stock-layout BSP dispatcher and persistent wall clip circuit."""

from collections import Counter
from itertools import groupby
import json
import struct
from types import SimpleNamespace

from .qualify import digest, encode
from .walls import ClipFeedback


def camera_from(state):
    return {key: state["player"][key] for key in ("x", "y", "viewz", "angle", "pitch", "fixedcolormap")} | {
        "extralight": 0,
    }


def make_scene(frontend, state, source, wad, camera):
    angles = frontend.Angles(source, Counter())
    world = frontend.Map(wad, state, angles)
    return frontend.Renderer(world, angles, camera, state["tail"]["animations"])


def hydrate(state, packet, frontend, source_paths):
    """Mount the terminal screen state and build downstream view operands."""
    camera = camera_from(state)
    if camera != packet["inputs"]["camera"]:
        raise ValueError("BSP packet camera differs from carried state")
    scene = make_scene(frontend, state, *source_paths[:2], camera)
    terminal = packet["terminal"]
    scene.top_clip, scene.bottom_clip, scene.solid = (terminal[key] for key in ("top_clip", "bottom_clip", "solid"))
    scene.subsector_ids = [event["record"] for event in packet["leaf_events"]]
    scene.scalestep = packet["tiles"][-1]["scale_step"]
    return scene, packet["inputs"]


def bind_inputs(scene, state, geometry, fragments, leaves, tiles, lanes):
    import world_ingress as ingress

    scales, basis = geometry
    walls = []
    occupancy = 0
    for ordinal, ((group, values), (seg, first, end, updated)) in enumerate(
            zip(groupby(tiles, key=lambda tile: tile["fragment"]), fragments, strict=True), 1):
        if ordinal != group:
            raise ValueError(f"Clip tiles are out of sequence at fragment {ordinal}")
        line, side, front, back = ingress.physical.source_fields(scene, seg)
        rows = list(values)
        head = rows[0]
        columns = []
        for tile in rows:
            if (tile["segment"], tile["first"], tile["end"], tile["scale"], tile["scale_step"], tile["wall_flags"]) != (
                    seg, first, end, scales[seg, first], head["scale_step"], head["wall_flags"]):
                raise ValueError(f"Clip tile differs from its BSP fragment {ordinal}")
            for lane, selected in enumerate(tile["selected"]):
                if selected:
                    x = tile["tile_first"] + lane
                    columns.append((x, tile["output"][lane] - 1, tile["output"][lanes + lane] - 1,
                                    occupancy >> x & 1, updated >> x & 1))
        if not rows[-1]["fragment_done"] or [column[0] for column in columns] != list(range(first, end)):
            raise ValueError(f"Clip tiles do not cover BSP fragment {ordinal}")
        walls.append({"fragment": ordinal, "seg": seg, "line": line, "first": first, "end": end,
                      "scale1": head["scale"], "scale2": scales[seg, end - 1], "scale_step": head["scale_step"],
                      "flags": head["wall_flags"], "line_flags": scene.map.lines[line][2], "columns": columns,
                      "vertices": [scene.map.vertices[i] for i in scene.map.segs[seg][:2]],
                      "front_back": ingress.sectors(front, back), "basis": basis[seg],
                      "side": {key: side[key] for key in ("midtexture", "rowoffset")}})
        occupancy = updated
    leaf_rows, members = ingress.sector_inputs(scene.map, state, leaves)
    return {"camera": camera_from(state), "walls": walls, "leaves": leaf_rows, "linked_members": dict(members)}


def ordered_events(leaves, walls):
    by_cut = groupby(leaves, key=lambda row: row["fragment"])
    cut, entries = next(by_cut, (None, ()))
    for ordinal, (seg, first, end, solid) in enumerate(walls):
        if cut == ordinal:
            yield from ({"type": "leaf", **leaf} for leaf in entries)
            cut, entries = next(by_cut, (None, ()))
        yield {"type": "fragment", "fragment": ordinal + 1, "seg": seg, "first": first, "end": end, "solid": solid}
    if cut == len(walls):
        yield from ({"type": "leaf", **leaf} for leaf in entries)
        cut, _ = next(by_cut, (None, ()))
    if cut is not None:
        raise ValueError("A BSP leaf names an invalid fragment cut")


def replay_live(dispatch, circuit, scene, code, root, windows, controls, reverse=False, *, sink=None, full=True):
    """Consume a live side terminal and record each dispatched branch successor."""
    if any(controls[kind].keys() != {pc for pc, row in enumerate(code) if row[0] == op}
           for kind, op in (("side", dispatch.bsp.SIDE), ("box", dispatch.bsp.BOX))):
        raise ValueError("Live BSP controls have different typed PC keys")
    trace = []

    class Replay:
        model_facts = circuit.model_facts

        def ffn(self, phase, data, reverse, full):
            if phase == "fetch":
                self.pc = dispatch.find_pc(data)
            if phase == "side":
                # The legacy dispatcher's conditional jump consumes this bit.
                data |= {"camera_base_side": controls["side"][self.pc], "camera_equal": 0, "camera_on_byte": 0}
            following, out = circuit.ffn(phase, data, reverse, full)
            if phase in ("side", "box_branch"):
                kind = "side" if phase == "side" else "box"
                _, flag, record, _, _ = code[self.pc]
                trace.append((self.pc, kind, record, flag, controls[kind][self.pc],
                              out.get("taken", 0), dispatch.find_pc(out)))
            return following, out

    replay = dispatch.replay(Replay(), scene, root, windows, reverse, sink=sink, full=full)
    return *replay, trace


def source_control_trace(scene, opcodes, code, root, unit):
    """Walk the typed program with direct source side, projection and clipping."""
    visits, branches = [], []
    pc = root
    while pc:
        visits.append(pc)
        op, flag, record, fall, jump = code[pc]
        branch = False
        if op == opcodes.LEAF:
            scene.open_leaf(record)
        elif op == opcodes.WALL:
            scene.add_seg(record)
        elif op == opcodes.BOX:
            offset = 4 + 4 * flag
            bbox = tuple(word * unit for word in scene.map.nodes[record][offset:offset + 4])
            branch = scene.visible_box(bbox)
            top, bottom, left, right = bbox
            column = 0 if scene.x <= left else 2 if scene.x >= right else 1
            row = 0 if scene.y >= top else 2 if scene.y <= bottom else 1
            branches.append((pc, "box", record, flag, column + 4 * row, int(branch), jump if branch else fall))
        elif op == opcodes.SIDE:
            branch = int(scene.side(scene.map.nodes[record]))
            branches.append((pc, "side", record, flag, branch, branch, jump if branch else fall))
        pc = jump if branch else fall
    return visits + [0], branches


def verify_native(packet, rows, frame):
    """Match native wall emission and clip columns in their captured order."""
    from verify_evidence import one

    camera = packet["inputs"]["camera"]
    if list(map(int, one(rows, "OR_CAMERA")))[:6] != [
            *(camera[key] for key in ("x", "y", "viewz", "angle")), 80, 50]:
        raise ValueError(f"Tic {frame} BSP camera differs from the native camera")
    leaf = None
    expected_ranges = []
    for event in packet["events"]:
        if event["type"] == "leaf":
            leaf = event["record"]
        else:
            wall = packet["inputs"]["walls"][event["fragment"] - 1]
            expected_ranges.append((leaf, wall["seg"], wall["line"], wall["first"], wall["end"]))
    ranges = [tuple(map(int, row[1:6])) for row in rows if row[0] == "OR_RANGE"]
    if ranges != expected_ranges:
        raise ValueError(f"Tic {frame} ordered subsector and wall ranges differ from PrBoom+")

    native_columns = [tuple(map(int, row[3:7] + row[-2:])) for row in rows if row[0] == "OR_CLIP"]
    columns = []
    for wall in packet["inputs"]["walls"]:
        for x, top, bottom, _, _ in wall["columns"]:
            step = wall["scale_step"]
            columns.append((wall["seg"], x, wall["scale1"] + (x - wall["first"]) * step, step, top, bottom))
    if native_columns != columns:
        for index, (actual, expected) in enumerate(zip(columns, native_columns), 1):
            if actual != expected:
                raise ValueError(f"Tic {frame} clip column {index} differs from PrBoom+: {actual} != {expected}")
        raise ValueError(f"Tic {frame} clip column count differs from PrBoom+")
    return {"ordered_wall_ranges": len(ranges), "ordered_clip_columns": len(columns),
            "native_range_sha256": digest(encode(ranges)), "native_clip_sha256": digest(encode(native_columns))}


def source_reference(frontend, scene, state, dispatch, joined, code, root, packet):
    """Check the recurrent result against the independent scalar BSP and clip implementation."""
    class Reference(frontend.Renderer):
        def __init__(self):
            super().__init__(scene.map, scene.angles, camera_from(state), state["tail"]["animations"])
            self.history = []
            self.leaves = []
            self.steps = []

        def open_leaf(self, leaf):
            dispatch.bsp.ThreadedTraversal.open_leaf(self, leaf)
            self.leaves.append({"record": leaf, "fragment": len(self.history),
                                "model_visibility": (self.floor is not None, self.ceiling is not None)})

        def subsector(self, leaf):
            self.open_leaf(leaf)
            count, first = self.map.subsectors[leaf]
            for seg in range(first, first + count):
                self.add_seg(seg)

        def wall_range(self, seg, line, side, back, closed, first, end):
            flags = joined.signed_clip_bits(self, SimpleNamespace(closed=closed), side, back)
            super().wall_range(seg, line, side, back, closed, first, end)
            solid = self.solid | (((1 << end) - (1 << first)) if closed else 0)
            self.history.append((seg, first, end, solid))
            self.steps.append((self.ranges[-1]["scale"], self.scalestep, flags,
                               self.top_clip[first:end], self.bottom_clip[first:end]))

    full = Reference()
    full.walk(len(full.map.nodes) - 1)
    if full.history != packet["model_fragments"] or full.leaves != packet["leaf_events"]:
        raise ValueError("Stock BSP chronology differs from the unpruned source traversal")
    if any(getattr(full, name) != value for name, value in packet["terminal"].items()):
        raise ValueError("Stock BSP terminal screen state differs from the source traversal")
    for wall, (scale, step, flags, top, bottom) in zip(packet["inputs"]["walls"], full.steps, strict=True):
        actual_top, actual_bottom = ([column[index] for column in wall["columns"]] for index in (1, 2))
        if (wall["scale1"], wall["scale_step"], wall["flags"], actual_top, actual_bottom) != (
                scale, step, flags, top, bottom):
            raise ValueError(f"Stock clip differs from source fragment {wall['fragment']}")

    # Evaluate the immutable program against direct WAD projection, geometry and
    # mutable source clipping to check PCs as well as the visible emissions.
    threaded = Reference()
    visits, _ = source_control_trace(threaded, dispatch.bsp, code, root, frontend.F)
    if visits != packet["model_visits"] or threaded.history != full.history or threaded.leaves != full.leaves:
        raise ValueError("Stock BSP PCs differ from direct source evaluation of the WAD program")
    return {"ordered_pcs": len(visits), "ordered_leaves": len(full.leaves),
            "ordered_fragments": len(full.history), "pc_sha256": digest(encode(visits)),
            "ordered_event_sha256": digest(encode(packet["events"])),
            "terminal_sha256": digest(encode(packet["terminal"]))}


def terminal_packet(tiles, wire):
    width = wire["tile_width"]
    channels = len(wire["request"]["channels"])
    layout = struct.Struct(f"<{width + channels}e")
    packets = []
    for tile in tiles:
        selected, output = tile["selected"], tile["output"]
        if (len(selected) != width or len(output) != channels or any(bit not in (0, 1) for bit in selected)
                or any(not 0 <= word <= 51 for word in output)):
            raise ValueError("Invalid clip terminal publication")
        words = [*selected, *output]
        raw = layout.pack(*(word / 256 for word in words))
        if words != [int(value * 256) for value in layout.unpack(raw)]:
            raise ValueError("Clip terminal differs after F16 publication")
        packets.append(raw)
    return b"".join(packets)


def stale_reply(dispatch, dispatcher, joined, feedback, scene, root, windows, wire, scales, packet, frame,
                control=None):
    """Clear one newly solid bit on the dispatcher reply and look for the next changed fragment."""
    cause, column, goal = control or {
        1021: (47, 58, (1546, 55, 59)),
        1022: (20, 0, (1734, 0, 1)),
    }[frame]
    baseline = packet["model_fragments"]

    class Diverged(Exception):
        pass

    class MutatedSink(joined.ClipSink):
        def wall(self, view, fragment, side, back, suppress, flags):
            ordinal = self.fragment_id + 1
            current = (fragment.seg, fragment.first, fragment.end)
            if ordinal > len(baseline) or current != tuple(baseline[ordinal - 1][:3]):
                raise Diverged(ordinal, current)
            # The clip circuit keeps its real screen carry. Only the published
            # reply routed into the dispatcher reuses the prior occupancy bit.
            previous = view.solid
            super().wall(view, fragment, side, back, suppress, flags)
            if ordinal == cause:
                bit = 1 << column
                if previous & bit or not view.solid & bit:
                    raise ValueError("Stale-reply control did not encounter a newly solid column")
                view.solid &= ~bit

    sink = MutatedSink(feedback, wire, scale_bank=scales, source_checks=False)
    try:
        dispatch.replay(dispatcher, scene, root, windows, False, sink=sink)
    except Diverged as error:
        ordinal, changed = error.args
        if ordinal != cause + 1 or changed != tuple(goal):
            raise ValueError(f"Unexpected first BSP divergence after the stale reply: {error.args}") from error
        return {"reply_fragment": cause, "reply_segment": baseline[cause - 1][0], "stale_column": column,
                "changed_fragment": ordinal, "baseline": baseline[ordinal - 1][:3], "mutated": changed}
    raise ValueError("A stale clip reply did not change BSP traversal")


def build_tic(state, screen, geometry, program_bytes, directory, *, stale_control=None):
    import frontend
    import live_clip_join as joined
    import live_dispatch as dispatch
    from world_ingress import physical

    camera = camera_from(state)
    if screen["camera"] != camera or screen["wad_program_sha256"] != digest(program_bytes):
        raise ValueError("Projection bank does not match the carried camera and program")
    code = tuple(struct.iter_unpack("<BBHHH", program_bytes))
    root = screen["root_pc"]
    if not 0 < root < len(code) <= 1 << dispatch.DIGITS or code[0] != (0, 0, 0, 0, 0):
        raise ValueError("Invalid BSP program or root")
    if any(not (0 < op <= dispatch.bsp.SIDE and flag in (0, 1) and fall < pc and jump < pc)
           for pc, (op, flag, _, fall, jump) in enumerate(code) if pc):
        raise ValueError("BSP program has an invalid typed record or successor")
    windows = {int(pc): tuple(row) for pc, row in screen["screen_by_pc"].items()}
    if windows.keys() != {pc for pc, (op, *_) in enumerate(code) if op in (dispatch.bsp.WALL, dispatch.bsp.BOX)}:
        raise ValueError("Projection PC keys differ from the typed WAD program")
    dispatcher = dispatch.build(code, model_facts=True)
    clip = joined.with_step.build()
    wire = joined.clips.abi(clip)
    results = []
    for reverse in (False, True):
        scene = make_scene(frontend, state, physical.basis.SOURCE, physical.basis.WAD, camera)
        feedback = ClipFeedback(clip, joined.clips, reverse)
        sink = joined.ClipSink(feedback, wire, scale_bank=geometry[0], source_checks=False)
        visits, fragments, actions = dispatch.replay(dispatcher, scene, root, windows, reverse, sink=sink)
        terminal = {key: getattr(scene, key) for key in ("top_clip", "bottom_clip", "solid")}
        results.append((visits, fragments, actions, sink.leaves, sink.tiles, terminal, feedback.positions))
    if results[0] != results[1]:
        raise ValueError("BSP or clip output differs between FFN accumulation orders")
    visits, fragments, actions, leaves, tiles, terminal, clip_positions = results[0]
    inputs = bind_inputs(scene, state, geometry, fragments, leaves, tiles, joined.clips.LANES)
    dispatch_rows = json.dumps(dispatcher.rows, separators=(",", ":")).encode()
    clip_rows = json.dumps(clip.rows, separators=(",", ":")).encode()
    if digest(clip_rows) != wire["row_sha256"]:
        raise ValueError("Clip rows differ from the stock ABI pin")
    clip_publication = terminal_packet(tiles, wire)
    dispatch_wire = {
        "width": dispatch.stock.WIDTH, "raw_gain": dispatch.STATE_GAIN, "ffn_rows": len(dispatcher.rows),
        "ffn_capacity": dispatch.stock.FFN, "phase_ids": dispatcher.actions, "routes": dispatcher.next,
        "anchor_lanes": [0, 1], "anchor_values": [dispatch.stock.FEEDBACK, 3 * dispatch.stock.FEEDBACK],
        "raw_lanes": {name: dispatcher.lane(name)[0] for name in dispatcher.lanes},
        "work_lanes": {name: dispatcher.lane(name)[1] for name in dispatcher.lanes},
        "external_words": sorted(joined.dispatch_run.PORTS),
        "score_lanes": list(range(dispatch.stock.SCORE, dispatch.stock.SCORE + 7)),
        "row_sha256": digest(dispatch_rows),
    }
    packet = {
        "model_visits": visits, "model_fragments": fragments, "leaf_events": leaves, "tiles": tiles,
        "events": list(ordered_events(leaves, fragments)), "inputs": inputs, "terminal": terminal,
        "dispatch_receipt": {"positions": sum(actions.values()), "action_counts": dict(actions),
                             "ffn_rows": len(dispatcher.rows), "row_sha256": dispatch_wire["row_sha256"],
                             "checked_accumulation_orders": 2, "full_ffn": True, "feedback": "ideal integer lanes"},
        "clip_receipt": {"positions": clip_positions, "tiles": len(tiles), "fragments": len(fragments),
                         "ffn_rows": len(clip.rows), "row_sha256": wire["row_sha256"],
                         "terminal_fields_sha256": digest(encode(tiles)),
                         "terminal_f16_sha256": digest(clip_publication),
                         "checked_accumulation_orders": 2, "full_ffn": True, "feedback": "ideal integer lanes"},
    }
    packet["source"] = source_reference(frontend, scene, state, dispatch, joined, code, root, packet)
    frame = state["frame"]
    mutation_scene = make_scene(frontend, state, physical.basis.SOURCE, physical.basis.WAD, camera)
    packet["stale_reply_control"] = stale_reply(dispatch, dispatcher, joined, ClipFeedback(clip, joined.clips, False),
                                                mutation_scene, root, windows, wire, geometry[0], packet, frame,
                                                stale_control)
    for name, rows in (("dispatch", dispatch_rows), ("clip", clip_rows)):
        (directory / f"{name}.rows.json").write_bytes(rows)
    (directory / "clip-outputs.f16").write_bytes(clip_publication)
    (directory / "dispatch.abi.json").write_bytes(encode(dispatch_wire))
    (directory / "clip.abi.json").write_bytes(encode(wire | {"cpu_output_layout": ["selected", "output"]}))
    return packet
