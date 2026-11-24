"""Stock-layout ceiling and timer step for an unobstructed normal manual door.

The caller supplies the selected door and live sector geometry. Use-line dispatch,
thinker insertion and removal, occupancy, world publication, sounds, and rendering
belong to the surrounding runtime. The active output describes the ceiling slot.
"""

import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import sys

from runtime import stock_launcher
from runtime.build_forward_turn import require
from stock_draw.qualify import bind_sources, cpu_only


FRACUNIT = 1 << 16
SPEED = 2
STAGES = ("entry", "select", "pack", "terminal")
HEIGHTS = ("floorheight", "ceilingheight", "topheight")
INPUTS = (*HEIGHTS, "direction", "topwait", "topcountdown", "active")
OUTPUTS = ("ceilingheight", "direction", "topcountdown", "active")
OUTPUT_LANES = tuple(f"{name}_out" for name in OUTPUTS)
TRACE_FIELDS = ("type", "direction", "speed", "topheight", "topwait", "topcountdown", "lighttag", "ceilingheight", "active")
DOORS = {(18, 172): (84, 359), (263, 1837): (552, 835), (263, 1832): (1071, 1354)}
BASELINE_SHA256 = "1ce51e7b0e09894600e6df6a10b70280c1983454e2ef78be218955cdba9a9ae0"
ROUTE_SHA256 = "d44758ea625b5a917c94e8289e776851edeb09d15fc275437521599cd4c7224c"
CONTROL_SHA256 = "59ed5acc884156102b2c17f54d47fa75ae6ff921269e2251fbc0999369055e36"


class DoorGraph:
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

        # The wire stores direction + 1, making the two moving cases 0 and 2.
        c.linear("entry", {"active": 1}, {"waiting": 1})
        c.step("entry", {"active": 2, "direction": 1}, 4, {"opening": 1, "waiting": -1})
        c.step("entry", {"active": 2, "direction": -1}, 2, {"closing": 1, "waiting": -1})

        # T_MovePlane reports pastdest only on strict overshoot. Landing at the
        # destination leaves the same direction and triggers the stop next tic.
        c.step("select", {"ceilingheight": 1, "topheight": -1}, 1 - SPEED,
               {"past_top": 1}, selected="opening")
        c.step("select", {"floorheight": 1, "ceilingheight": -1}, 1 - SPEED,
               {"past_floor": 1}, selected="closing")
        c.step("select", {"topcountdown": -1}, -1, {"wait_end": 1}, selected="waiting")

        c.linear("pack", {"ceilingheight": 1, "opening": SPEED, "closing": -SPEED}, {"ceilingheight_out": 1})
        c.linear("pack", {"topheight": 1, "ceilingheight": -1}, {"ceilingheight_out": 1}, -SPEED, when="past_top")
        c.linear("pack", {"floorheight": 1, "ceilingheight": -1}, {"ceilingheight_out": 1}, SPEED, when="past_floor")
        c.linear("pack", {"direction": 1, "past_top": -1, "wait_end": -1}, {"direction_out": 1})
        c.linear("pack", {"topcountdown": 1, "waiting": -1}, {"topcountdown_out": 1})
        c.linear("pack", {"topwait": 1, "topcountdown": -1}, {"topcountdown_out": 1}, when="past_top")
        c.linear("pack", {"active": 1, "past_floor": -1}, {"active_out": 1})
        c.seal(STAGES, INPUTS, OUTPUT_LANES)
        return c

    def abi(self):
        c, p = self.circuit, self.port
        return {
            "schema": "e1m4-stock-manual-door-v1", "runtime": stock_launcher.RUNTIME,
            "width": p.stock.WIDTH, "ffn_capacity": p.stock.FFN,
            "ffn_rows": len(c.rows), "row_sha256": p.row_fingerprint(c),
            "phase_ids": c.actions, "routes": c.next, "draft_count": len(c.actions),
            "entry_action": c.actions["entry"], "terminal_action": c.actions["terminal"],
            "entry_fields": INPUTS, "entry_lanes": [c.lane(name)[0] for name in INPUTS],
            "anchor_lanes": [0, 1], "anchor_values": [p.stock.FEEDBACK, 3 * p.stock.FEEDBACK],
            "raw_gain": p.STATE_GAIN, "positions": len(STAGES),
            "score_lanes": list(range(p.stock.SCORE, p.stock.SCORE + 7)),
            "height_unit_fixed16": FRACUNIT, "direction_bias": 1,
            "request": {"group": 3, "gain": 256, "action": c.actions["terminal"],
                        "channels": list(range(len(OUTPUTS))), "tag_channel": len(OUTPUTS), "tag": 1,
                        "fields": [(name, 1) for name in OUTPUTS]},
        }

    def weights(self):
        return self.port.packet_weights(self.circuit, self.abi(), OUTPUT_LANES)

    @staticmethod
    def inputs(inputs):
        require(set(inputs) == set(INPUTS) and all(type(value) is int for value in inputs.values()),
                "Expected the declared integer door fields")
        require(all(inputs[name] % FRACUNIT == 0 for name in HEIGHTS), "Expected whole map-unit door heights")
        fields = inputs | {name: inputs[name] // FRACUNIT for name in HEIGHTS}
        require(0 <= fields["floorheight"] <= fields["ceilingheight"] <= fields["topheight"] <= 255
                and fields["active"] in (0, 1) and fields["direction"] in (-1, 0, 1)
                and 0 <= fields["topcountdown"] <= fields["topwait"] <= 255 and fields["topwait"] > 0
                and (not fields["active"] or fields["direction"] != 0 or fields["topcountdown"] > 0),
                "Door operands outside the admitted range")
        fields["direction"] += 1
        return fields

    def packet(self, inputs, *, reverse=False):
        return self.port.evaluate_packet(self.circuit, STAGES, OUTPUT_LANES, self.inputs(inputs), reverse, full=True)

    def decode(self, packet):
        import numpy as np

        tag = len(OUTPUTS)
        require(packet.shape == (self.port.stock.HEAD,) and packet.dtype == np.dtype("<f2")
                and packet[tag] == 1 and not packet[tag + 1:].any(), "Malformed door terminal")
        values = packet[:tag].astype(np.float32) * 256
        require(np.all((0 <= values) & (values <= 255) & (values == np.floor(values)))
                and values[1] <= 2 and values[3] <= 1, "Invalid door terminal fields")
        ceiling, direction, countdown, active = map(int, values)
        return {"ceilingheight": ceiling * FRACUNIT, "direction": direction - 1,
                "topcountdown": countdown, "active": active}


def trace(path, pin):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == pin, f"Native door trace changed: {path}")
    rows, dispatch = defaultdict(list), []
    if path.suffix == ".gz":
        raw = gzip.decompress(raw)
    for line in raw.decode("latin1").splitlines():
        if line.startswith("FP_DOOR "):
            _, phase, tic, sector, linedef, *details = line.split()
            row = dict(zip(TRACE_FIELDS, map(int, details), strict=True))
            rows[int(sector), int(linedef)].append((int(tic), phase, row))
        elif line.startswith("FP_SPECIAL "):
            dispatch.append(tuple(map(int, line.split()[1:])))
    return rows, dispatch


def checked_step(graph, inputs, packets):
    forward = graph.packet(inputs).tobytes()
    reverse = graph.packet(inputs, reverse=True)
    require(forward == reverse.tobytes(), "Door terminal changed with FFN accumulation order")
    packets.update(forward)
    return graph.decode(reverse)


def native_inputs(row, floorheight):
    return {name: row[name] for name in INPUTS if name != "floorheight"} | {"floorheight": floorheight}


def qualify(graph, study, route, control):
    evidence = study / "freeplay-cpu/interactions/evidence"
    baseline, baseline_dispatch = trace(evidence / "baseline.native.txt", BASELINE_SHA256)
    rows, dispatch = trace(route / "native.log.gz", ROUTE_SHA256)
    control_rows, control_dispatch = trace(control / "native.log.gz", CONTROL_SHA256)
    require(control_rows == baseline and control_dispatch == baseline_dispatch
            and {key: rows[key] for key in baseline} == baseline, "The paired runs differ before the new door")
    require(set(rows) == DOORS.keys() and dispatch == [(start, key[1], 0, 1) for key, (start, _) in DOORS.items()],
            "Unexpected native door identities or dispatch order")
    route_receipt, control_receipt = (json.loads((path / "receipt.json").read_bytes()) for path in (route, control))
    require(route_receipt["first_tic"] == control_receipt["first_tic"] == 1021
            and route_receipt["unchanged_demo_prefix_sha256"] == control_receipt["unchanged_demo_prefix_sha256"],
            "The paired command streams have different starting histories")
    command_pairs = zip(route_receipt["commands"], control_receipt["commands"], strict=True)
    require([(tic, a, b) for tic, (a, b) in enumerate(command_pairs, 1021) if a != b]
            == [(1072, "00000002", "00000000")], "The paired commands differ beyond the new door's use bit")

    carry = json.loads(stock_launcher.read_pinned(stock_launcher.ROOT, stock_launcher.CARRY))
    cases = []
    for (sector, line), (start, end) in DOORS.items():
        native = rows[sector, line]
        require([(tic, phase) for tic, phase, _ in native] == [(tic, phase) for tic in range(start, end + 1)
                for phase in ("before", "after")], f"Missing native phase for door {line}")
        first = native[0][2]
        sector_state = carry["sectors"][str(sector)]
        require(sector_state["floorheight"] == sector_state["ceilingheight"] == first["ceilingheight"],
                f"Door {line} does not start with the closed carry geometry")
        require(all((row["type"], row["speed"], row["lighttag"], row["topheight"], row["topwait"])
                    == (0, SPEED * FRACUNIT, 0, first["topheight"], first["topwait"]) for _, _, row in native),
                f"Native door {line} changed immutable operands")
        inputs = native_inputs(first, sector_state["floorheight"]) | {"ceilingheight": sector_state["ceilingheight"]}
        packets = sha256()
        for (tic, _, before), (_, _, after) in zip(native[::2], native[1::2], strict=True):
            require(all(inputs[name] == before[name] for name in OUTPUTS), f"Door {line} carry differs at leveltime {tic}")
            result = checked_step(graph, inputs, packets)
            require(all(result[name] == after[name] for name in OUTPUTS), f"Door {line} output differs at leveltime {tic}")
            inputs.update(result)
        require(inputs["active"] == 0, f"Door {line} did not reach its observed removal")
        cases.append({"sector": sector, "line": line, "first_leveltime": start, "last_leveltime": end,
                      "thinker_steps": len(native) // 2, "terminal_f16_sha256": packets.hexdigest(), "final": result})

    # The without-use trace contains no thinker for this line. Run the same
    # ceiling and metadata with an inactive slot to check the kernel's no-op.
    first = rows[263, 1832][0][2]
    closed = carry["sectors"]["263"]
    inactive = native_inputs(first, closed["floorheight"]) | {"active": 0, "ceilingheight": closed["ceilingheight"]}
    expected = {name: inactive[name] for name in OUTPUTS}
    packets = sha256()
    result = checked_step(graph, inactive, packets)
    require(result == expected, "Inactive door changed the closed control geometry or timer")
    return {"baseline_sha256": BASELINE_SHA256, "route_sha256": ROUTE_SHA256, "control_sha256": CONTROL_SHA256,
            "ffn_accumulation_orders": 2, "thinker_steps": sum(case["thinker_steps"] for case in cases), "doors": cases,
            "without_use_control": {"line": 1832, "native_thinker_steps": 0, "suppressed_command_tic": 1072,
                                    "result": result, "terminal_f16_sha256": packets.hexdigest()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--route", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    args = parser.parse_args()
    import_module("numpy")
    sys.addaudithook(cpu_only)
    graph = DoorGraph(args.study)
    print(json.dumps({"abi": graph.abi(), "stock_execution_verified": False,
                      **qualify(graph, args.study, args.route, args.control)}, indent=2))


if __name__ == "__main__":
    main()
