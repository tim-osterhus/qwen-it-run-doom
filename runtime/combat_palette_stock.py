"""Resolve dependent indexed stores through one warmed stock lookup context."""

from importlib import import_module
from struct import Struct

import numpy as np

from runtime import combat_discharge_sampler_stock as sampler
from runtime.build_forward_turn import require
from stock_draw.qualify import bind_sources


STAGES = ("entry", "select", "terminal")
BYTES = tuple(f"byte_{index}" for index in range(16))
INPUTS = ("nibble", *BYTES)
OUTPUTS = ("shade",)
STORE = Struct("<HHB")


class PageLookup:
    """Select one byte from a pinned table page on the stock Requests worker."""

    stages = STAGES

    def __init__(self, study):
        bind_sources(study)
        p = self.port = import_module("plane_requests")
        c = self.circuit = p.Requests()
        c.route("entry", "select")
        c.route("select", "terminal")
        c.route("terminal", "terminal")
        for index, field in enumerate(BYTES):
            gate = f"choose_{index}"
            c.step("entry", {"nibble": 1}, index, {gate: 1})
            c.step("entry", {"nibble": 1}, index + 1, {gate: -1})
            c.linear("select", {field: 1}, {"shade": 1}, when=gate)
        c.seal(STAGES, INPUTS, OUTPUTS)
        self.wire = {"ffn_capacity": p.stock.FFN, "ffn_rows": len(c.rows), "row_sha256": p.row_fingerprint(c),
                     "draft_count": len(c.actions), "terminal_action": c.actions["terminal"], "positions": len(STAGES),
                     "entry_fields": INPUTS, "entry_lanes": [c.lane(key)[0] for key in INPUTS],
                     "anchor_lanes": [0, 1], "anchor_values": [p.stock.FEEDBACK, 3 * p.stock.FEEDBACK],
                     "raw_gain": p.STATE_GAIN, "score_lanes": list(range(p.stock.SCORE, p.stock.SCORE + 7)),
                     "request": {"group": 3, "gain": 256, "action": c.actions["terminal"],
                                 "channels": [0], "tag_channel": 1, "tag": 1, "fields": [("shade", 1)]}}

    def abi(self):
        return self.wire

    def weights(self):
        return self.port.packet_weights(self.circuit, self.wire, OUTPUTS)

    def encode_feedback(self, operands):
        return self.port.encode_feedback(self.wire, operands)

    def packet(self, operands, *, reverse=False, full=True):
        return self.port.evaluate_packet(self.circuit, STAGES, OUTPUTS, operands, reverse, full=full)

    def decode(self, packet):
        data = float(packet[0]) * 256
        require(packet.shape == (self.port.stock.HEAD,) and packet.dtype == np.dtype("<f2") and packet[1] == 1
                and not packet[2:].any() and 0 <= data <= 255 and data == int(data), "Invalid lookup terminal")
        return {"shade": int(data)}


def composition(invoke, table, raw, draw_ids):
    resolved, groups = {}, []
    while True:
        indexed, ordered, pending = sampler.replay_stores(STORE, 4000, raw, draw_ids, resolved)
        if not pending:
            return indexed, ordered, groups
        group = []
        for index, draw, address, prior, source in pending:
            nif = prior * 256 + source
            start = nif & ~15
            operands = {"nibble": nif & 15} | dict(zip(BYTES, table[start:start + 16], strict=True))
            shade = invoke(operands)["shade"]
            resolved[index] = shade
            group.append([draw, address, prior, source, shade])
        groups.append(group)
