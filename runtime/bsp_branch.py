"""Build the live camera control packet for a threaded WAD program."""

from collections import defaultdict
from importlib import import_module
import struct

import numpy as np

from runtime.build_forward_turn import require
from stock_draw.qualify import digest


ROW = struct.Struct("<BBHHH")
STOP, LEAF, WALL, BOX, SIDE = range(5)
FRAC = 16
UNIT = 1 << FRAC
STAGES = ("entry", "select", "terminal")
STATIONS = frozenset((0, 1, 2, 4, 5, 6, 8, 9, 10))


def option_rows(options, controls):
    """Select the wall endpoints and live back-box corners before projection."""
    if {pc for pc, row in options.items() if row["operation"] == BOX} != controls["box"].keys():
        raise ValueError("BSP stations and projection options have different PC keys")
    selected = {}
    for pc, row in options.items():
        kind = row["operation"]
        require(kind in (WALL, BOX), f"Invalid projection operation at BSP PC {pc}")
        key = "wall" if kind == WALL else str(controls["box"][pc])
        require(key in row["options"], f"Invalid projection alternative at BSP PC {pc}")
        selected[pc] = row | {"options": {key: row["options"][key]}}
    return selected


class BranchGraph:
    stages = STAGES

    def __init__(self, domain, code, nodes):
        self.port = import_module("plane_requests")
        self.domain = {axis: tuple(domain[axis]) for axis in "xy"}
        self.origins = {axis: (lo >> FRAC) << FRAC for axis, (lo, _) in self.domain.items()}
        require(all(type(lo) is int and type(hi) is int and -(1 << 31) <= lo <= hi < 1 << 31
                    for lo, hi in self.domain.values()), "Invalid signed BSP camera bounds")
        self.program_pin = digest(b"".join(ROW.pack(*row) for row in code))
        self.fixed = {"side": {}, "box": {}}
        self.variables = []
        self.input_limbs = set()
        self.constants, self.tests = {}, defaultdict(dict)
        for pc, (op, flag, record, _, _) in enumerate(code):
            if op not in (BOX, SIDE):
                continue
            require(record < len(nodes) and flag in (0, 1), f"Invalid WAD branch record at PC {pc}")
            node = nodes[record]
            kind = "side" if op == SIDE else "box"
            base, tests = self.partition(node[:4]) if op == SIDE else self.box(node[4 + 4 * flag:8 + 4 * flag])
            if not tests:
                self.fixed[kind][pc] = base
                continue
            self.variables.append((kind, pc))
            name = f"{kind}:{pc}"
            self.constants[name] = base
            for terms, cut, amount in tests:
                outputs = self.tests[tuple(terms.items()), cut]
                outputs[name] = outputs.get(name, 0) + amount
        self.outputs = tuple(f"{kind}:{pc}" for kind, pc in self.variables)
        self.entry_fields = tuple(f"{axis}:{shift}:{part}" for axis, shift in sorted(self.input_limbs)
                                  for part in ("whole", "lo", "hi"))
        self.circuit = self.build()

    def compare(self, axis, threshold, direction, amount):
        """Compile a whole-unit threshold or the first fixed-point value after it."""
        lo, hi = self.domain[axis]
        if direction > 0 and lo >= threshold or direction < 0 and hi < threshold:
            return amount, []
        if direction > 0 and hi < threshold or direction < 0 and lo >= threshold:
            return 0, []
        whole, tie = divmod(threshold - self.origins[axis], UNIT)
        require(tie in (0, 1), "WAD control threshold is not integral")
        self.input_limbs.add((axis, FRAC))
        terms = {f"{axis}:{FRAC}:whole": direction * (2 if tie else 1)}
        if tie:
            terms[f"{axis}:{FRAC}:tail"] = direction
        cut = (whole * (2 if tie else 1) + tie) * direction + int(direction < 0)
        return 0, [(terms, cut, amount)]

    def partition(self, node):
        x, y, dx, dy = node
        require(dx or dy, "Invalid zero BSP partition")
        if not dx:
            return self.compare("x", x * UNIT + 1, -1 if dy > 0 else 1, 1)
        if not dy:
            return self.compare("y", y * UNIT + 1, 1 if dx > 0 else -1, 1)
        for axis, origin in (("x", x), ("y", y)):
            lo, hi = self.domain[axis]
            require(not lo < origin * UNIT <= hi, "Diagonal BSP domain crosses a partition origin")
        right_negative = (dy < 0) != (self.domain["x"][0] < x * UNIT)
        left_negative = (dx < 0) != (self.domain["y"][0] < y * UNIT)
        if left_negative != right_negative:
            return int(right_negative), []

        # Signed dyadic FixedMul floors each term before the comparison.
        terms, origin_term = {}, 0
        for axis, origin, coefficient in (("y", y, dx), ("x", x, dy)):
            magnitude = abs(coefficient)
            require(magnitude <= UNIT and not magnitude & (magnitude - 1),
                    "Dynamic diagonal BSP deltas must be powers of two")
            shift = FRAC + 1 - magnitude.bit_length()
            polarity = 1 if coefficient > 0 else -1
            weight = polarity if axis == "y" else -polarity
            terms[f"{axis}:{shift}:whole"] = weight
            if coefficient < 0:
                terms[f"{axis}:{shift}:tail"] = weight
            self.input_limbs.add((axis, shift))
            origin_term += weight * ((self.origins[axis] - origin * UNIT) >> shift)
        return 0, [(terms, -origin_term, 1)]

    def box(self, bounds):
        top, bottom, left, right = (value * UNIT for value in bounds)
        base, tests = 0, []
        for axis, threshold, direction, amount in (
                ("x", left + 1, 1, 1), ("x", max(left + 1, right), 1, 1),
                ("y", top, -1, 4), ("y", min(bottom + 1, top), -1, 4)):
            increment, more = self.compare(axis, threshold, direction, amount)
            base += increment
            tests.extend(more)
        return base, tests

    def build(self):
        c = self.port.Requests()
        for phase, following in zip(STAGES, (*STAGES[1:], STAGES[-1]), strict=True):
            c.route(phase, following)
        for axis, shift in sorted(self.input_limbs):
            prefix = f"{axis}:{shift}"
            c.step("entry", {f"{prefix}:lo": 1, f"{prefix}:hi": 1}, 1, {f"{prefix}:tail": 1})
        for name, base in self.constants.items():
            if base:
                c.linear("select", {}, {name: 1}, base)
        for (terms, cut), outputs in sorted(self.tests.items()):
            c.step("select", dict(terms), cut, outputs)
        require(len(self.outputs) < self.port.stock.HEAD, "BSP control publication exceeds one stock value head")
        c.seal(STAGES, self.entry_fields, self.outputs)
        return c

    def abi(self):
        c, p = self.circuit, self.port
        return {
            "schema": "qwen-it-run-doom.bsp-live-control.v1", "camera_domain": self.domain,
            "program_sha256": self.program_pin, "variable_controls": self.variables,
            "width": p.stock.WIDTH, "ffn_rows": len(c.rows), "ffn_capacity": p.stock.FFN,
            "row_sha256": p.row_fingerprint(c), "phase_ids": c.actions, "routes": c.next,
            "draft_count": len(c.actions), "terminal_action": c.actions["terminal"],
            "positions": len(STAGES), "entry_fields": self.entry_fields,
            "entry_lanes": [c.lane(k)[0] for k in self.entry_fields],
            "anchor_lanes": [0, 1], "anchor_values": [p.stock.FEEDBACK, 3 * p.stock.FEEDBACK],
            "raw_gain": p.STATE_GAIN, "score_lanes": list(range(p.stock.SCORE, p.stock.SCORE + 7)),
            "request": {"group": 3, "gain": 256, "action": c.actions["terminal"],
                        "channels": list(range(len(self.outputs))), "tag_channel": len(self.outputs), "tag": 1},
        }

    def inputs(self, camera):
        for axis, (lo, hi) in self.domain.items():
            require(type(camera[axis]) is int and lo <= camera[axis] <= hi,
                    f"BSP camera {axis} outside the admitted domain")
        fields = {}
        for axis, shift in sorted(self.input_limbs):
            quotient, remainder = divmod(camera[axis] - self.origins[axis], 1 << shift)
            prefix = f"{axis}:{shift}"
            fields.update({f"{prefix}:whole": quotient, f"{prefix}:lo": remainder & 255,
                           f"{prefix}:hi": remainder >> 8})
        return fields

    def packet(self, operands, *, reverse=False, full=True):
        return self.port.evaluate_packet(self.circuit, STAGES, self.outputs, operands, reverse, full=full)

    def weights(self):
        return self.port.packet_weights(self.circuit, self.abi(), self.outputs)

    def encode_feedback(self, operands):
        return self.port.encode_feedback(self.abi(), operands)

    def decode(self, packet):
        tag = len(self.outputs)
        require(packet.shape == (self.port.stock.HEAD,) and packet.dtype == np.dtype("<f2")
                and packet[tag] == 1 and not packet[tag + 1:].any(), "Malformed BSP control publication")
        values = {}
        for (kind, pc), raw in zip(self.variables, packet[:tag], strict=True):
            value = float(raw) * 256
            admitted = (0, 1) if kind == "side" else STATIONS
            require(value in admitted, f"Malformed BSP {kind} at PC {pc}")
            values[f"{kind}:{pc}"] = int(value)
        return values

    def controls(self, values):
        require(values.keys() == set(self.outputs), "BSP control publication keys differ from the program")
        controls = {kind: rows.copy() for kind, rows in self.fixed.items()}
        for kind, pc in self.variables:
            value = values[f"{kind}:{pc}"]
            require(type(value) is int and value in ((0, 1) if kind == "side" else STATIONS),
                    f"Invalid BSP {kind} value at PC {pc}")
            controls[kind][pc] = value
        return controls
