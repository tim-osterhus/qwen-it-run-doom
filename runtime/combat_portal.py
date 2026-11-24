"""Stock-layout portal guard for the E1M4 shotgun sound alert."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import runpy
import sys

from runtime import stock_launcher
from runtime.build_forward_turn import require
from runtime.combat_noise import SOUND_BLOCK, TWO_SIDED
from runtime.stock_session import encode, save_exact
from stock_draw.qualify import bind_sources, cpu_only


BATCH = 16
STAGES = ("entry", "admit", "terminal")
HEIGHT_FIELDS = ("front_floor", "front_ceiling", "back_floor", "back_ceiling")
EDGE_FIELDS = (*HEIGHT_FIELDS, "two_sided", "sound_block", "blocks")
RESULT_FIELDS = ("traverse", "next_blocks")
INPUTS = tuple(f"{i}_{field}" for i in range(BATCH) for field in EDGE_FIELDS)
OUTPUTS = tuple(f"{i}_{field}" for i in range(BATCH) for field in RESULT_FIELDS)
HEIGHT_MIN, HEIGHT_MAX = -(1 << 14), (1 << 14) - 1
FRACUNIT = 1 << 16


class PortalGraph:
    def __init__(self, study):
        study = Path(study).resolve(strict=True)
        bind_sources(study)
        self.port = import_module("plane_requests")
        expected = study.parent / "opaque3a/final/planes/plane_requests.py"
        require(Path(self.port.__file__).resolve() == expected, "Wrong stock Requests compiler")
        self.circuit = self.build()

    def build(self):
        c = self.port.Requests()
        for phase, following in zip(STAGES, STAGES[1:]):
            c.route(phase, following)
        c.route("terminal", "terminal")
        for i in range(BATCH):
            front_floor, front_ceiling, back_floor, back_ceiling, sided, sound, blocks = (
                f"{i}_{field}" for field in EDGE_FIELDS
            )
            fail, total = f"{i}_fail", f"{i}_total"
            for floor in (front_floor, back_floor):
                for ceiling in (front_ceiling, back_ceiling):
                    c.step("entry", {floor: 1, ceiling: -1}, 0, {fail: 1})
            c.step("entry", {sound: 1, blocks: 1}, 2, {fail: 1})
            c.linear("entry", {sound: 1, blocks: 1}, {total: 1})
            c.step("admit", {sided: 1, fail: -1}, 1, {f"{i}_traverse": 1})
            # total is at most two, and two always sets fail.
            c.step("admit", {sided: 1, fail: -2, total: 1}, 2, {f"{i}_next_blocks": 1})
        c.seal(STAGES, INPUTS, OUTPUTS)
        return c

    def abi(self):
        c, p = self.circuit, self.port
        return {
            "schema": "e1m4-stock-sound-portal-v1", "runtime": stock_launcher.RUNTIME,
            "width": p.stock.WIDTH, "ffn_capacity": p.stock.FFN, "ffn_rows": len(c.rows),
            "row_sha256": p.row_fingerprint(c), "phase_ids": c.actions, "routes": c.next,
            "draft_count": len(c.actions), "entry_action": c.actions["entry"],
            "terminal_action": c.actions["terminal"], "entry_fields": INPUTS,
            "entry_lanes": [c.lane(k)[0] for k in INPUTS], "anchor_lanes": [0, 1],
            "anchor_values": [p.stock.FEEDBACK, 3 * p.stock.FEEDBACK], "raw_gain": p.STATE_GAIN,
            "positions": len(STAGES), "batch_size": BATCH, "signed_height_bounds": [HEIGHT_MIN, HEIGHT_MAX],
            "score_lanes": list(range(p.stock.SCORE, p.stock.SCORE + 7)),
            "request": {"group": 3, "gain": 256, "action": c.actions["terminal"],
                        "channels": list(range(len(OUTPUTS))), "tag_channel": len(OUTPUTS), "tag": 1,
                        "fields_per_cell": [(name, 1) for name in RESULT_FIELDS]},
        }

    def weights(self):
        return self.port.packet_weights(self.circuit, self.abi(), OUTPUTS)

    def inputs(self, edges):
        require(0 < len(edges) <= BATCH, "Expected one stock portal batch")
        fields = []
        for edge in edges:
            require(len(edge) == len(EDGE_FIELDS) and all(type(value) is int for value in edge),
                    "Malformed portal operands")
            heights, bits = edge[:4], edge[4:]
            require(all(HEIGHT_MIN <= height <= HEIGHT_MAX for height in heights)
                    and all(bit in (0, 1) for bit in bits), "Portal operands outside the admitted range")
            fields.extend(edge)
        fields.extend([0] * (len(INPUTS) - len(fields)))
        return dict(zip(INPUTS, fields, strict=True))

    def packet(self, edges, *, reverse=False):
        return self.port.evaluate_packet(self.circuit, STAGES, OUTPUTS, self.inputs(edges), reverse, full=True)

    def decode(self, packet, count):
        import numpy as np

        tag = len(OUTPUTS)
        require(0 < count <= BATCH and packet.shape == (self.port.stock.HEAD,)
                and packet.dtype == np.dtype("<f2") and packet[tag] == 1
                and not packet[2 * count:tag].any() and not packet[tag + 1:].any(),
                "Malformed portal terminal")
        cells = packet[:2 * count].reshape(-1, 2).astype(np.float32) * 256
        require(np.all((cells == 0) | (cells == 1)) and np.all(cells[:, 1] <= cells[:, 0]),
                "Bad traversal or sound count in portal terminal")
        return [tuple(map(int, row)) for row in cells]


def whole_units(height):
    # This bound also keeps PrBoom+'s signed fixed-point openrange subtraction in range.
    require(type(height) is int and height % FRACUNIT == 0
            and HEIGHT_MIN <= height // FRACUNIT <= HEIGHT_MAX, "Expected whole map-unit sector height")
    return height // FRACUNIT


def edge_operands(flags, front, back, sectors, blocks):
    def pair(sector):
        row = sectors[str(sector)]
        return whole_units(row["floorheight"]), whole_units(row["ceilingheight"])

    require(back is not None or not flags & TWO_SIDED, "Two-sided line lacks a back sector")
    return (*pair(front), *(pair(back) if back is not None else (0, 0)),
            int(bool(flags & TWO_SIDED)), int(bool(flags & SOUND_BLOCK)), blocks)


def schedule(state, lines, evaluate):
    """Hand sectors to the guard and follow its decisions in native line order."""
    target = str(state["player"]["id"])
    origin = state["thinkers"][target]["state"]["sector"]
    adjacency = defaultdict(list)
    for _, _, _, _, flags, _, front, back in lines:
        adjacency[front].append((flags, front, back, back))
        if back is not None and back != front:
            adjacency[back].append((flags, front, back, front))

    pending = [(origin, 0)]
    best, visits = {}, []
    while pending:
        sector, blocks = pending.pop()
        if best.get(sector, 2) <= blocks:
            continue
        best[sector] = blocks
        visits.append((sector, blocks))
        neighbors = adjacency[sector]
        next_edges = []
        for i in range(0, len(neighbors), BATCH):
            batch = neighbors[i:i + BATCH]
            raw = [edge_operands(flags, front, back, state["sectors"], blocks) for flags, front, back, _ in batch]
            for (_, _, _, other), (traverse, next_blocks) in zip(batch, evaluate(raw), strict=True):
                if traverse:
                    require(other is not None, "Portal guard emitted a missing neighbor")
                    next_edges.append((other, next_blocks))
        pending.extend(reversed(next_edges))
    return visits


def qualification(graph, state, lines, footprint):
    def run(current):
        packet_hash, counts = sha256(), Counter()
        comparisons = []

        def evaluate(edges):
            forward = graph.packet(edges)
            reverse = graph.packet(edges, reverse=True)
            require(forward.tobytes() == reverse.tobytes(), "Portal terminal changed with FFN accumulation order")
            packet_hash.update(forward.tobytes())
            counts.update(invocations=1, edges=len(edges), positions=len(STAGES), padding=BATCH - len(edges))
            results = graph.decode(forward, len(edges))
            comparisons.extend(zip(edges, results, strict=True))
            return results

        visits = schedule(current, lines, evaluate)
        check_edges(comparisons)
        return visits, dict(counts) | {"terminal_f16_sha256": packet_hash.hexdigest(), "visits": len(visits)}

    visits, closed_metrics = run(state)
    door = "263"
    closed = state["sectors"][door]
    require(closed["floorheight"] == closed["ceilingheight"], "Expected the closed live carry door")
    opened = state | {"sectors": state["sectors"] | {door: closed | {"ceilingheight": 140 * FRACUNIT}}}
    open_visits, open_metrics = run(opened)
    require(int(door) not in dict(visits) and dict(open_visits).get(int(door)) == 1,
            "Opening the live ceiling did not admit the sound-blocking door")
    door_edges = [
        (edge_operands(flags, front, back, opened["sectors"], 0),
         edge_operands(flags, front, back, opened["sectors"], 1))
        for _, _, _, _, flags, _, front, back in lines
        if int(door) in (front, back) and flags & TWO_SIDED and flags & SOUND_BLOCK
    ]
    control = [row for pair in door_edges for row in pair]
    require(0 < len(control) <= BATCH, "Unexpected number of sound-blocking door edges")
    a, b = graph.packet(control), graph.packet(control, reverse=True)
    require(a.tobytes() == b.tobytes(), "Door control terminal changed with FFN accumulation order")
    outcomes = graph.decode(a, len(control))
    check_edges(zip(control, outcomes, strict=True))
    require(((1, 1), (0, 0)) in list(zip(outcomes[::2], outcomes[1::2], strict=True)),
            "Door control did not distinguish unused and used sound budget")

    return {
        "carry_cut": state["provenance"]["prior_epoch"], "epoch": state["epoch"],
        **match_native(state, visits, footprint), "closed": closed_metrics, "open": open_metrics,
        "door_control": {"sector": int(door), "closed_visited": False, "opened_blocks": 1,
                         "edges": control, "terminals": outcomes},
    }


def match_native(state, visits, footprint):
    """Compare completed candidate visits to the independent native capture."""
    observed_raw = footprint.read_bytes()
    observed = json.loads(observed_raw)
    rows = [[state["boundary"]["leveltime"], sector, blocks, state["validcount"] + 1] for sector, blocks in visits]
    require(observed["schema"] == "m3-native-noise-observation-v1"
            and observed["fields"] == ["leveltime", "sector", "soundblocks", "validcount"]
            and observed["rows"] == rows, "Ordered portal visits differ from the native sound trace")
    return {"native_observation_sha256": sha256(observed_raw).hexdigest(), "native_rows_matched": len(rows),
            "ordered_visits": rows}


def check_edges(pairs):
    for (front_floor, front_ceiling, back_floor, back_ceiling, two_sided, sound_block, blocks), actual in pairs:
        next_blocks = blocks + sound_block
        traverse = (two_sided and max(front_floor, back_floor) < min(front_ceiling, back_ceiling)
                    and next_blocks <= 1)
        expected = (1, next_blocks) if traverse else (0, 0)
        require(actual == expected, "Portal guard disagrees with independent signed overlap and budget check")


def read_inputs(study):
    raw = stock_launcher.read_pinned(stock_launcher.ROOT, stock_launcher.CARRY)
    state = json.loads(raw)
    research = study.resolve().parent.parent
    wad = research / "frame1000-live-frame/compile/pins/freedoom1.wad"
    parser = runpy.run_path(str(research / "frame1000-tic/chase/probe.py"))
    require(parser["WAD_SHA"] == state["provenance"]["source_sha256"]["iwad"], "Carry and map pins differ")
    lumps, _ = parser["read_wad"](wad, "E1M4")
    heights = {int(i): (row["floorheight"], row["ceilingheight"]) for i, row in state["sectors"].items()}
    return state, parser["Map"](lumps, heights, {}).lines


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--study", type=Path, required=True)
    cli.add_argument("--footprint", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    import_module("numpy")
    sys.addaudithook(cpu_only)
    graph = PortalGraph(args.study)
    state, lines = read_inputs(args.study)
    result = qualification(graph, state, lines, args.footprint)
    save_exact(args.output, encode({
        "abi": graph.abi(), "stock_execution_verified": False, "ffn_accumulation_orders": 2,
        "carry_sha256": stock_launcher.ANCHOR_PINS[stock_launcher.CARRY],
        "iwad_sha256": state["provenance"]["source_sha256"]["iwad"],
        **result,
    }))


if __name__ == "__main__":
    main()
