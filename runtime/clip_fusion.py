"""Compile stock BSP dispatch and recurrent clipping into one MTP circuit."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import struct
from tempfile import TemporaryDirectory
from types import SimpleNamespace


DISPATCH_PREFIX = "dispatch:"
DISPATCH_OFFSET = 32
SCHEMA = "qwen-it-run-doom.stock-clip-fusion.v1"
MODEL = "core-fused.temporary.gguf"


def row_pin(circuit):
    return sha256(json.dumps(circuit.rows, separators=(",", ":")).encode()).hexdigest()


def dispatch_rows(dispatcher, stock, free_fields):
    free = {dispatcher.lane(field)[0] for field in free_fields}
    gate = {dispatcher.phase("init"): 256, 0: -128 / stock.ANCHOR}
    up = {0: 1 / stock.ANCHOR}
    combined = {}
    rows = []
    for row_gate, row_up, down in dispatcher.rows:
        if row_gate == gate and row_up == up and down.keys() <= free:
            if len(down) != 1 or combined.keys() & down.keys():
                raise ValueError("Unexpected BSP free-column initialization")
            if not combined:
                rows.append((gate, up, combined))
            combined.update(down)
        else:
            rows.append((row_gate, row_up, down))
    if combined.keys() != free:
        raise ValueError("BSP initialization does not cover every screen column")
    return rows


def merge_disjoint_rows(rows):
    """Share gate/up calculations when their output register sets are disjoint."""
    groups = {}
    merged = []
    for gate, up, down in rows:
        key = tuple(sorted(gate.items())), tuple(sorted(up.items()))
        targets = groups.setdefault(key, [])
        for other in targets:
            if not other.keys() & down.keys():
                other.update(down)
                break
        else:
            new = down.copy()
            targets.append(new)
            merged.append((gate, up, new))
    return merged


def combine(dispatcher, clip):
    import live_dispatch as dispatch

    stock = dispatch.stock
    if len(clip.actions) > DISPATCH_OFFSET or len(dispatcher.actions) > DISPATCH_OFFSET:
        raise ValueError("Clip or dispatcher actions do not fit the fused action ranges")
    combined = type(clip)()
    combined.actions.update(clip.actions)
    for action in range(len(clip.actions), DISPATCH_OFFSET):
        combined.actions[f"reserved:{action}"] = action
    combined.actions.update({DISPATCH_PREFIX + phase: DISPATCH_OFFSET + action
                             for phase, action in dispatcher.actions.items()})

    # Leave every clip register at its original location for the cache ABI.
    lanes = {name: clip.lane(name) for name in clip.lanes}
    used = {lane for pair in lanes.values() for lane in pair}
    used.update(range(16))
    used.update(range(stock.ACT, stock.ACT + stock.VOCAB))
    used.update(range(stock.SCORE, stock.SCORE + 7))
    available = [lane for lane in range(stock.WIDTH) if lane not in used]
    size = len(dispatcher.lanes)
    if len(available) < 2 * size:
        raise ValueError("BSP and clip registers exceed the stock feedback width")
    remap = {stock.ACT + action: stock.ACT + DISPATCH_OFFSET + action
             for action in dispatcher.actions.values()}
    for name, raw, work in zip(dispatcher.lanes, available[:size], available[size:2 * size], strict=True):
        lanes[DISPATCH_PREFIX + name] = raw, work
        source_raw, source_work = dispatcher.lane(name)
        remap[source_raw], remap[source_work] = raw, work
    combined.lanes = lanes
    combined.lane = lanes.__getitem__

    def remap_terms(terms):
        return {remap.get(lane, lane): value for lane, value in terms.items()}

    combined.rows.extend(clip.rows)
    combined.rows.extend(tuple(remap_terms(terms) for terms in row)
                         for row in dispatch_rows(dispatcher, stock, dispatch.FREE))
    # Dispatcher scores originally encode IDs below 32. Bias bit 5
    # by two to move from -1 to +1 in the fused action vocabulary.
    gate = {remap[stock.ACT + action]: 256 for action in dispatcher.actions.values()}
    gate[0] = -128 / stock.ANCHOR
    combined.rows.append((gate, {0: 1 / stock.ANCHOR}, {stock.SCORE + 5: 2 / 128}))
    if len(combined.rows) > stock.FFN:
        combined.rows[:] = merge_disjoint_rows(combined.rows)
    if len(combined.rows) > stock.FFN:
        raise ValueError("BSP and clip rows exceed the stock FFN capacity")
    return combined


def build(program_bytes):
    import live_clip_join as joined

    code = tuple(struct.iter_unpack("<BBHHH", program_bytes))
    dispatcher = joined.dispatch.build(code, model_facts=True)
    clip = joined.with_step.build()
    return combine(dispatcher, clip), dispatcher, clip


def circuit_pin(program_bytes, combined, dispatcher, clip):
    return {
        "schema": SCHEMA,
        "program_sha256": sha256(program_bytes).hexdigest(),
        "row_sha256": row_pin(combined),
        "dispatch_row_sha256": row_pin(dispatcher),
        "clip_row_sha256": row_pin(clip),
        "ffn_rows": len(combined.rows),
        "registers": len(combined.lanes),
        "actions": combined.actions,
        "dispatch_action_offset": DISPATCH_OFFSET,
    }


def export(path, program_bytes, *, original, shared):
    import live_clip_join as joined

    path = Path(path)
    if path.suffix != ".gguf" or path.with_suffix(".manifest.json").exists():
        raise ValueError("Use a fresh fused .gguf logical checkpoint path")
    combined, dispatcher, clip = build(program_bytes)
    receipt = joined.stock_models.shard_models.write_split(
        path.with_suffix(""), joined.clips.weights(combined), base=original,
        draft_count=len(combined.actions), shared=shared,
    )
    manifest = circuit_pin(program_bytes, combined, dispatcher, clip) | {"sha256": receipt["original_monolith_sha256"]}
    with path.with_suffix(".manifest.json").open("x", encoding="utf-8") as output:
        json.dump(manifest, output, indent=2)
        output.write("\n")
    return manifest


def dispatch_view(combined, dispatcher):
    lanes = {name: combined.lane(DISPATCH_PREFIX + name) for name in dispatcher.lanes}
    return SimpleNamespace(actions=dispatcher.actions, lanes=lanes, lane=lanes.__getitem__,
                           model_facts=dispatcher.model_facts)


def bind_feedback(stock_dispatch, engine, dispatcher, clip):
    class DispatchFeedback(stock_dispatch.Feedback):
        def step(self, phase, raw=None, keep=False):
            winner = engine.step(DISPATCH_PREFIX + phase, self.raw if raw is None else raw, keep=keep)
            local = winner.removeprefix(DISPATCH_PREFIX)
            if local == winner or local not in self.c.actions:
                raise ValueError(f"Fused dispatch escaped into action {winner}")
            self.raw = engine.raw
            self.positions += 1
            self.decode_calls += 1
            return local

    class ClipFeedback:
        def __init__(self):
            self.c = clip
            self.raw = None
            self.charged_positions = 0

        @property
        def positions(self):
            return engine.positions

        def step(self, phase, raw=None, keep=False):
            winner = engine.step(phase, self.raw if raw is None else raw, keep=keep)
            if winner not in self.c.actions:
                raise ValueError(f"Fused clip escaped into action {winner}")
            self.raw = engine.raw
            self.charged_positions += 1
            return winner

        def snapshot(self):
            return engine.snapshot()

    dispatch = DispatchFeedback(None, dispatch_view(engine.c, dispatcher), engine.prefix)
    return dispatch, ClipFeedback()


def qualify(cpu, frame, evidence=None):
    import frontend
    import live_clip_join as joined
    import numpy as np
    from runtime.build_forward_turn import ROOT
    from runtime.build_topology import read_topology
    from stock_draw import bsp
    from stock_draw.qualify import bind_state, checked_geometry, read
    from verify_evidence import pinned
    from world_ingress import physical

    evidence = ROOT / "evidence" if evidence is None else evidence
    record, = (row for row in read(evidence / "two-command.json")["frames"] if row["frame"] == frame)
    expected, topology = read_topology(cpu / "topology", record)
    post = pinned(evidence / f"{frame}-post.cpu.json", record["poststate_sha256"])
    state, _ = bind_state(json.loads(post), read(ROOT / "runtime/anchor/hud.widget.json"))
    (scales, _), _ = checked_geometry(cpu / "geometry", record, state)
    projection = cpu / "projection" / str(frame)
    program = pinned(projection / "wad-program.bin", topology["wad_program_sha256"])
    screen = json.loads(pinned(projection / "cpu-screen-bank.json", topology["screen_bank_sha256"]))
    windows = {int(pc): tuple(window) for pc, window in screen["screen_by_pc"].items()}
    terminal = pinned(cpu / "topology" / str(frame) / "clip-outputs.f16", topology["clip"]["terminal_f16_sha256"])
    combined, dispatcher, clip = build(program)
    manifest = circuit_pin(program, combined, dispatcher, clip)
    if (manifest["dispatch_row_sha256"], manifest["clip_row_sha256"]) != (
            topology["dispatcher"]["row_sha256"], topology["clip"]["row_sha256"]):
        raise ValueError("Fused inputs differ from the qualified source circuits")
    wire = joined.clips.abi(clip)
    raw_gain = np.float32(wire["raw_gain"])
    raw_lanes = np.asarray([combined.lane(name)[0] for name in combined.lanes])
    names = tuple(combined.lanes)
    pub_fields = (*joined.clips.ACTIVE, *joined.clips.OUT)
    publication = np.asarray([clip.lane(name)[0] for name in pub_fields])

    class CpuBus:
        def __init__(self, prefix, reverse):
            self.c = combined
            self.prefix = prefix
            self.reverse = reverse
            self.positions = 0
            self.clip_positions = 0
            self.retained = {}

        def step(self, phase, raw, *, keep=False):
            values = raw[raw_lanes] / raw_gain
            data = {names[i]: int(values[i]) for i in values.nonzero()[0]}
            if keep:
                if phase != joined.clips.TERMINAL:
                    raise ValueError(f"Fused CPU replay retained nonterminal action {phase}")
                # Stock attention projects the terminal input before the FFN.
                fields = (raw[publication] / (raw_gain * 256)).astype("<f2")
                self.retained[self.positions] = (self.clip_positions, fields.tobytes())
            winner, result = self.c.ffn(phase, data, self.reverse, full=True)
            self.raw = np.zeros(wire["width"], dtype="<f4")
            self.raw[:2] = wire["anchor_values"]
            for name, value in result.items():
                self.raw[self.c.lane(name)[0]] = value * raw_gain
            self.positions += 1
            self.clip_positions += int(not phase.startswith(DISPATCH_PREFIX))
            return winner

    def scene():
        return bsp.make_scene(frontend, state, physical.basis.SOURCE, physical.basis.WAD, bsp.camera_from(state))

    all_positions = []
    with TemporaryDirectory(prefix="doom-fusion-cpu-") as scratch:
        for reverse in (False, True):
            engine = CpuBus(Path(scratch) / "feedback", reverse)
            traversal, feedback = bind_feedback(joined.dispatch_run, engine, dispatcher, clip)
            sink = joined.ClipSink(feedback, wire, scale_bank=scales, source_checks=False)
            current = scene()
            visits, fragments, actions = joined.dispatch.replay(
                traversal, current, screen["root_pc"], windows, reverse, sink=sink,
            )
            saved_tiles = [tile | {"terminal_position": engine.retained[tile["terminal_position"]][0]}
                           for tile in sink.tiles]
            screen_state = {key: getattr(current, key) for key in expected["terminal"]}
            for key, value in {"model_visits": visits, "model_fragments": fragments, "leaf_events": sink.leaves,
                               "tiles": saved_tiles, "terminal": screen_state, "events": list(bsp.ordered_events(
                                   sink.leaves, fragments))}.items():
                if json.loads(json.dumps(value)) != expected[key]:
                    raise ValueError(f"Fused CPU replay differs from tic {frame} in {key}")
            if (list(engine.retained) != [tile["terminal_position"] for tile in sink.tiles]
                    or b"".join(fields for _, fields in engine.retained.values()) != terminal
                    or bsp.terminal_packet(sink.tiles, wire) != terminal):
                raise ValueError(f"Fused CPU replay changed tic {frame} clip terminal F16 bytes")
            if (dict(actions) != topology["dispatcher"]["action_counts"]
                    or traversal.positions != topology["dispatcher"]["positions"]
                    or feedback.charged_positions != topology["clip"]["positions"]
                    or engine.positions != traversal.positions + feedback.charged_positions):
                raise ValueError(f"Fused CPU replay changed the tic {frame} action ledger")
            all_positions.append(list(engine.retained))

        engine = CpuBus(Path(scratch) / "stale", False)
        traversal, feedback = bind_feedback(joined.dispatch_run, engine, dispatcher, clip)
        control = bsp.stale_reply(joined.dispatch, traversal, joined, feedback, scene(), screen["root_pc"],
                                  windows, wire, scales, expected, frame, record.get("stale_reply_control"))
    if json.loads(json.dumps(control)) != expected["stale_reply_control"] or all_positions[0] != all_positions[1]:
        raise ValueError(f"Fused CPU replay changed the tic {frame} feedback chronology")
    return manifest | {"frame": frame, "dispatch_positions": topology["dispatcher"]["positions"],
                       "clip_positions": topology["clip"]["positions"], "terminal_positions": all_positions[0],
                       "terminal_f16_sha256": sha256(terminal).hexdigest(), "stale_reply_control": control,
                       "checked_accumulation_orders": 2}


def main():
    from stock_draw.qualify import bind_sources, cpu_only
    import sys

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    prove = commands.add_parser("qualify")
    prove.add_argument("cpu", type=Path)
    prove.add_argument("frame", type=int, choices=(1021, 1022))
    prove.add_argument("--evidence", type=Path)
    write = commands.add_parser("export")
    write.add_argument("program", type=Path)
    write.add_argument("path", type=Path)
    write.add_argument("--original", required=True, type=Path)
    write.add_argument("--shared", required=True, type=Path)
    args = parser.parse_args()
    bind_sources(args.study.resolve(strict=True))
    if args.command == "qualify":
        platform.uname()
        sys.addaudithook(cpu_only)
        result = qualify(args.cpu, args.frame, args.evidence)
    else:
        result = export(args.path, args.program.read_bytes(), original=args.original, shared=args.shared)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
