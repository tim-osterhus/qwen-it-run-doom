"""Stock-layout arithmetic for the Doom-compatible E1M4 shotgun discharge."""

from collections import Counter
from importlib import import_module
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
from unittest.mock import patch

from runtime import stock_launcher
from runtime.stock_session import require
from stock_draw.qualify import bind_sources


UNIT = 1 << 16
SLOPE_LIMIT = UNIT
MASK32 = (1 << 32) - 1
GAME_BANK = 49
RNG_PHASES = ("rng_begin", "rng_low", "rng_carry", "rng_emit")
PRODUCT_CARRIES = ("carry3", "carry4", "carry5", "carry6", "carry7")
STAGES = ("entry", *RNG_PHASES, *PRODUCT_CARRIES, "pack", "terminal")
AXES = "xyz"
SLOPES = ("lower", "upper", "bottom", "top", "slope")
RNG_FIELDS = ("rng_index", *(f"rng_seed{i}" for i in range(4)), "rng_misc")
INPUTS = (*RNG_FIELDS, "is_line", "eligible", *SLOPES, "gun_byte", "misfire1", "misfire2",
          "angle2", "angle3", "health_bias", "damage_in", "is_hit", "impact", "thing", "puff",
          "jitter1", "jitter2", "look_byte", "duration", "death_tics",
          *(f"factor{i}" for i in range(3)),
          *(f"{axis}_{name}{i}" for axis in AXES for name in ("base", "coeff") for i in range(4)))
OUTPUTS = (*RNG_FIELDS[:-1], "rng_draw", "aim_stop", "aim_take", "impact_take", "damage",
           "angle2_out", "angle3_out", "health_out", "killed", "lastlook", "duration_out", "kill_tics",
           *(f"{name}_out{i}" for name in ("lower", "upper", "middle") for i in range(3)),
           *(f"{axis}_out{i}" for axis in AXES for i in range(4)))


def limbs(name, value, size=4, *, signed=False):
    digits = list((value % (256 ** size)).to_bytes(size, "little"))
    if signed and digits[-1] >= 128:
        digits[-1] -= 256
    return {f"{name}{i}": digit for i, digit in enumerate(digits)}


def word(row, name, size=4, *, signed=False):
    return int.from_bytes(bytes(row[f"{name}{i}"] for i in range(size)), "little", signed=signed)


class HitscanGraph:
    stages = STAGES

    def __init__(self, study):
        study = Path(study).resolve(strict=True)
        bind_sources(study)
        self.port = import_module("plane_requests")
        require(Path(self.port.__file__).resolve() == study.parent / "opaque3a/final/planes/plane_requests.py",
                "Wrong stock Requests compiler")
        self.combat = runpy.run_path(str(study / "freeplay-cpu/combat/combat.py"))
        self.source_path = self.combat["PINS"] / "prboom-plus-source.tgz"
        self.source = self.combat["Source"](self.source_path)
        self.angles = self.combat["ANGLES"](self.source_path, Counter())
        sys.path.insert(0, str(study.parents[1] / "frame1000-tic/fit"))
        self.rng = import_module("random_compat")
        self.circuit = self.build()
        self.row_sha = self.port.row_fingerprint(self.circuit)

    def build(self):
        c = self.port.Requests()
        for stage in STAGES:
            c.phase(stage)
        for current, following in zip(STAGES, STAGES[1:]):
            if current not in RNG_PHASES:
                c.route(current, following)
        c.route("terminal", "terminal")
        # Reuse the source-pinned RNG table and exact four-phase seed update.
        adapter = SimpleNamespace(row=c.row, linear=c.linear, step=c.step, route=c.route, rows=c.rows,
                                  work_lane=lambda name: c.lane(name)[1], raw_lane=lambda name: c.lane(name)[0],
                                  keep=lambda *_: None)
        with patch.dict(self.rng.movement.STAGES, {}, clear=True):
            self.rng.patch_program(adapter, self.source.rng_table, "carry3",
                                   phase_ids=tuple(c.actions[phase] for phase in RNG_PHASES))

        self.select_rows(c)
        self.scalar_rows(c)
        self.coordinate_rows(c)
        self.seal(c)
        return c

    def seal(self, circuit):
        circuit.seal(STAGES, INPUTS, OUTPUTS)

    def floor(self, c, phase, terms, divisor, out, *, bias=0):
        c.linear(phase, {key: coefficient / divisor for key, coefficient in terms.items()}, {out: 1},
                 -(divisor - 1) / (2 * divisor) + bias / divisor)
        c.linear(phase, {}, {out: 1}, self.port.BIAS)

    def select_rows(self, c):
        c.step("entry", {"bottom": 1, "lower": -1}, 1, {"raise_lower": 1})
        c.step("entry", {"upper": 1, "top": -1}, 1, {"drop_upper": 1})
        c.step("entry", {"slope": 1, "bottom": -1}, 0, {"within": 1})
        c.step("entry", {"top": 1, "slope": -1}, 0, {"within": 1})
        c.linear("rng_begin", {"lower": 1}, {"clipped_lower": 1})
        c.linear("rng_begin", {"bottom": 1, "lower": -1}, {"clipped_lower": 1}, when="raise_lower")
        c.linear("rng_begin", {"upper": 1}, {"clipped_upper": 1})
        c.linear("rng_begin", {"top": 1, "upper": -1}, {"clipped_upper": 1}, when="drop_upper")
        c.step("rng_begin", {"within": 1, "eligible": 4, "is_line": -8}, 6, {"impact_take": 1})
        c.step("rng_begin", {"within": -1, "eligible": -4, "is_line": 8}, 3, {"impact_take": 1})
        c.step("rng_low", {"clipped_upper": 1, "clipped_lower": -1}, 0, {"touches": 1})
        c.step("rng_low", {"clipped_upper": 1, "clipped_lower": -1}, 1, {"separated": 1})
        c.step("rng_low", {"clipped_upper": -1, "clipped_lower": -1}, 1, {"mid_negative": 1})
        c.step("rng_carry", {"is_line": -4, "eligible": 1, "touches": 1}, 2, {"aim_take": 1})
        c.step("rng_carry", {"is_line": 4, "eligible": -1, "separated": -1}, 3, {"aim_stop": 1})
        self.floor(c, "rng_carry", {"clipped_upper": 1, "clipped_lower": 1, "mid_negative": 1}, 2, "mid_bias")
        c.linear("rng_emit", {"mid_bias": 1}, {"middle": 1}, -self.port.BIAS)
        for name, raw in (("lower", "clipped_lower"), ("upper", "clipped_upper"), ("middle", "middle")):
            for k in (1, 2):
                self.floor(c, "carry3", {raw: 1}, 256 ** k, f"{name}_q{k}_bias", bias=SLOPE_LIMIT)
                c.linear("carry4", {f"{name}_q{k}_bias": 1}, {f"{name}_q{k}": 1}, -self.port.BIAS)
            c.linear("carry5", {raw: 1, f"{name}_q1": -256}, {f"{name}_out0": 1}, SLOPE_LIMIT)
            c.linear("carry5", {f"{name}_q1": 1, f"{name}_q2": -256}, {f"{name}_out1": 1})
            c.linear("carry5", {f"{name}_q2": 1}, {f"{name}_out2": 1})

    def scalar_rows(self, c):
        self.floor(c, "entry", {"gun_byte": 171}, 512, "gun_quot_bias")
        c.linear("rng_begin", {"gun_quot_bias": 1}, {"gun_quot": 1}, -self.port.BIAS)
        c.linear("rng_low", {"gun_byte": 5, "gun_quot": -15}, {"damage": 1}, 5)
        c.linear("entry", {"angle2": 1, "angle3": 256, "misfire1": 4, "misfire2": -4}, {"angle_high": 1})
        for k in (1, 2):
            self.floor(c, "rng_begin", {"angle_high": 1}, 256 ** k, f"angle_q{k}_bias")
            c.linear("rng_low", {f"angle_q{k}_bias": 1}, {f"angle_q{k}": 1}, -self.port.BIAS)
        c.linear("rng_carry", {"angle_high": 1, "angle_q1": -256}, {"angle2_out": 1})
        c.linear("rng_carry", {"angle_q1": 1, "angle_q2": -256}, {"angle3_out": 1})
        c.linear("entry", {"health_bias": 1, "damage_in": -1}, {"health_out": 1}, when="is_hit")
        c.step("rng_begin", {"health_out": -1, "is_hit": 256}, 128, {"killed": 1})
        for name, source in (("look", "look_byte"), ("duration", "duration")):
            self.floor(c, "entry", {source: 1}, 4, f"{name}_q_bias")
            c.linear("rng_begin", {f"{name}_q_bias": 1}, {f"{name}_q": 1}, -self.port.BIAS)
        c.linear("rng_low", {"look_byte": 1, "look_q": -4}, {"lastlook": 1})
        puff_tics = self.source.state(self.source.state_ids["S_PUFF1"])[2]
        require(puff_tics >= 4, "Puff duration requires a minimum clamp")
        c.linear("rng_low", {"duration": -1, "duration_q": 4}, {"duration_out": 1}, puff_tics)
        c.linear("rng_low", {"death_tics": 1, "duration": -1, "duration_q": 4}, {"raw_kill_tics": 1})
        c.step("rng_carry", {"raw_kill_tics": 1}, 1, {"positive_kill_tics": 1})
        c.linear("rng_emit", {}, {"kill_tics": 1}, 1)
        c.linear("rng_emit", {"raw_kill_tics": 1}, {"kill_tics": 1}, -1, when="positive_kill_tics")

    def coordinate_rows(self, c):
        c.linear("entry", {"factor0": 1, "impact": -128, "thing": 64}, {"adjusted0": 1})
        c.linear("entry", {"factor1": 1, "thing": -1}, {"adjusted1": 1})
        c.linear("entry", {"factor2": 1}, {"adjusted2": 1})
        c.linear("entry", {"jitter1": 1, "jitter2": -1}, {"puff_jitter": 1}, when="puff")
        for axis in AXES:
            def diagonal(k):
                return f"{axis}_diagonal{k}"

            def carry(k):
                return f"{axis}_carry{k}"

            def extra(k):
                return f"{axis}_extra{k}"

            def partial(k):
                return f"{axis}_partial{k}"

            for i in range(3):
                for j in range(4):
                    c.multiply_bytes("rng_begin", f"adjusted{i}", f"{axis}_coeff{j}", diagonal(i + j))
            for k in range(2, 6):
                terms = {f"{axis}_base{k - 2}": 1}
                if axis == "z" and k == 3:
                    terms["puff_jitter"] = 4
                c.linear("rng_begin", terms, {diagonal(k): 1})
            # First divide each product diagonal in parallel. A second, small
            # carry accounts for its predecessor's quotient and extra carry.
            for k in range(6):
                self.floor(c, "rng_low", {diagonal(k): 1}, 256, f"{carry(k)}_bias")
                c.linear("rng_carry", {f"{carry(k)}_bias": 1}, {carry(k): 1}, -self.port.BIAS)
            for k, phase in enumerate(PRODUCT_CARRIES, 1):
                c.linear("rng_emit", {diagonal(k): 1, carry(k): -256, carry(k - 1): 1}, {partial(k): 1})
                terms = {partial(k): 1} | ({extra(k - 1): 1} if k > 1 else {})
                c.quotient(phase, terms, extra(k), 256, -1024, 1280)
            for k in range(2, 6):
                c.linear("pack", {partial(k): 1, extra(k - 1): 1, extra(k): -256}, {f"{axis}_out{k - 2}": 1})

    def abi(self):
        c, p = self.circuit, self.port
        return {"schema": "e1m4-stock-shotgun-discharge-v1", "runtime": stock_launcher.RUNTIME,
                "width": p.stock.WIDTH, "ffn_capacity": p.stock.FFN, "ffn_rows": len(c.rows),
                "row_sha256": self.row_sha, "phase_ids": c.actions, "routes": c.next,
                "draft_count": len(c.actions), "entry_action": c.actions["entry"],
                "terminal_action": c.actions["terminal"], "entry_fields": INPUTS,
                "entry_lanes": [c.lane(name)[0] for name in INPUTS], "anchor_lanes": [0, 1],
                "anchor_values": [p.stock.FEEDBACK, 3 * p.stock.FEEDBACK], "raw_gain": p.STATE_GAIN,
                "positions": len(STAGES), "score_lanes": list(range(p.stock.SCORE, p.stock.SCORE + 7)),
                "request": {"group": 3, "gain": 256, "action": c.actions["terminal"],
                            "channels": list(range(len(OUTPUTS))), "tag_channel": len(OUTPUTS), "tag": 1,
                            "fields": [(name, 1) for name in OUTPUTS]}}

    def weights(self):
        return self.port.packet_weights(self.circuit, self.abi(), OUTPUTS)

    def encode_feedback(self, operands):
        return self.port.encode_feedback(self.abi(), self.inputs(operands))

    def packet(self, operands, *, reverse=False, full=True):
        return self.port.evaluate_packet(self.circuit, STAGES, OUTPUTS, self.inputs(operands), reverse, full=full)

    @staticmethod
    def inputs(operands):
        require(set(operands) <= set(INPUTS) and all(type(value) is int for value in operands.values()),
                "Unexpected hitscan operands")
        return dict.fromkeys(INPUTS, 0) | operands

    def decode(self, packet):
        import numpy as np

        tag = len(OUTPUTS)
        require(packet.shape == (self.port.stock.HEAD,) and packet.dtype == np.dtype("<f2")
                and packet[tag] == 1 and not packet[tag + 1:].any(), "Malformed hitscan terminal")
        data = packet[:tag].astype(np.float32) * 256
        require(np.all((0 <= data) & (data <= 255) & (data == np.floor(data))), "Invalid hitscan terminal fields")
        return dict(zip(OUTPUTS, map(int, data), strict=True))

    def discharge(self, carry, invoke, *, world_factory=None):
        """Schedule hitscan packets from the carried world and publish their effects."""
        require(carry["boundary"]["compatibility_level"] == 3 and carry["boundary"]["demo_insurance"] == 0,
                "Hitscan graph requires Doom compatibility without demo insurance")
        world = (world_factory or self.combat["ShotWorld"])(carry)
        rng = SimpleNamespace(state=carry["rng"].copy(), requests=[])
        rng.state["seed"] = rng.state.pop("seeds").copy()
        source = self.source
        events = []

        def draw(name):
            old = rng.state["seed"][GAME_BANK]
            row = invoke({"rng_index": rng.state["rndindex"], **limbs("rng_seed", old)})
            index, value, new = row["rng_index"], row["rng_draw"], word(row, "rng_seed")
            rng.state["rndindex"] = index
            rng.state["seed"][GAME_BANK] = new
            request = [source.rng_classes[name], GAME_BANK, index, old, new, value]
            rng.requests.append(request)
            events.append(["FS_RAND", *request])
            return value

        def puff(point):
            jitter1, jitter2 = draw("pr_spawnpuff"), draw("pr_spawnpuff")
            look, duration = draw("pr_lastlook"), draw("pr_spawnpuff")
            result = invoke(coordinates(point) | {"puff": 1, "jitter1": jitter1, "jitter2": jitter2,
                                                "look_byte": look, "duration": duration})
            spot = projected(result)
            publisher = getattr(world, "publish_puff", None)
            if publisher is not None:
                publisher(source, *spot, result["lastlook"], result["duration_out"])
            else:
                base_tics = source.state(source.state_ids["S_PUFF1"])[2]
                world.spawn_puff(source, spot, 0, result["lastlook"], base_tics - result["duration_out"])

        def damage_barrel(ident, actor, damage):
            require(actor["type"] == self.combat["MT_BARREL"] and actor["flags"] & self.combat["MF_NOBLOOD"]
                    and 0 < actor["health"] < 128 and actor["z"] - world.player["z"] <= 64 * UNIT,
                    "Damage is outside the admitted dry-barrel branch")
            fine = self.angles.point(actor["x"] - world.player["x"], actor["y"] - world.player["y"]) >> 19
            coeff = (source.sine[fine + 2048] << 13, source.sine[fine] << 13, 0)
            result = invoke(coordinates((actor["momx"], actor["momy"], 0), coeff) | limbs("factor", damage, 3)
                            | {"health_bias": actor["health"] + 128, "damage_in": damage, "is_hit": 1})
            actor["momx"], actor["momy"], _ = projected(result)
            actor["health"] = result["health_out"] - 128
            if result["killed"]:
                actor["flags"] &= ~(self.combat["MF_SHOOTABLE"] | (1 << 14) | (1 << 24) | (1 << 9))
                actor["flags"] |= (1 << 20) | (1 << 10)
                actor["height"] >>= 2
                actor["state"] = source.state_ids["S_BEXP"]
                actor["sprite"], actor["frame"], tics, callback, _ = source.state(actor["state"])
                require(callback == "NULL", "Barrel death requires an immediate callback")
                actor["tics"] = invoke({"death_tics": tics, "duration": draw("pr_killtics")})["kill_tics"]
            else:
                draw("pr_painchance")  # The source barrel has zero pain chance.
                actor["reactiontime"] = 0
                if not actor["threshold"]:
                    actor["lastenemy"] = actor["target"]
                    actor["target"], actor["threshold"] = 1, 100
            events.append(["FP_HEALTH", ident, actor["health"]])

        angle = world.player["angle"]
        slope = 0
        for aim_angle in (angle, (angle + (1 << 26)) & MASK32, (angle - (1 << 26)) & MASK32):
            distance = 1024 * UNIT
            target, slope = self.aim(world, invoke, aim_angle, distance)
            events.append(["FP_AIM", aim_angle, distance, target, slope])
            if target:
                break
        distance = 2048 * UNIT
        for _ in range(7):
            gun, left, right = draw("pr_gunshot"), draw("pr_misfire"), draw("pr_misfire")
            shot = invoke({"gun_byte": gun, "misfire1": left, "misfire2": right,
                           "angle2": (angle >> 16) & 255, "angle3": angle >> 24})
            pellet = (angle & 65535) | (shot["angle2_out"] << 16) | (shot["angle3_out"] << 24)
            damage = shot["damage"]
            events.append(["FP_PELLET", pellet, distance, slope, damage])
            hit = self.impact(world, invoke, pellet, distance, slope)
            if hit is None:
                continue
            kind, ident, frac, point = hit
            if kind == "thing":
                actor = world.actors[ident]
                events.append(["FP_THING", ident, frac, *point, actor["health"]])
                puff(point)
                damage_barrel(ident, actor, damage)
            else:
                events.append(["FP_WALL", ident, frac, *point])
                if kind == "wall":
                    events.append(["FP_PUFF", *point])
                    puff(point)
        return events, world, rng

    def intercept_operands(self, world, distance, frac, kind, ident, *, aim):
        # The source-derived integer DDA and slope divisions provide geometry
        # operands. Selection and clipping use the stock packet terminal.
        dist = self.combat["fixed_mul"](distance, frac)
        if kind == "line":
            _, _, _, _, flags, special, front, back = world.world.lines[ident]
            require(aim or special not in (24, 46, 47), "Gun-triggered linedef requires a world update")
            if not flags & self.combat["ML_TWOSIDED"]:
                return {"is_line": 1, "eligible": 0, "bottom": -SLOPE_LIMIT, "top": SLOPE_LIMIT}
            open_, lo, hi = world.opening(front, back, dist)
            return {"is_line": 1, "eligible": int(open_ or not aim),
                    "bottom": limited_slope(lo, -SLOPE_LIMIT), "top": limited_slope(hi, SLOPE_LIMIT)}
        actor = world.actors[ident]
        if ident == 1 or not actor["flags"] & self.combat["MF_SHOOTABLE"]:
            return {"is_line": 0, "eligible": 0, "bottom": -SLOPE_LIMIT, "top": SLOPE_LIMIT}
        lo, hi = world.slopes(actor, dist)
        return {"is_line": 0, "eligible": 1,
                "bottom": limited_slope(lo, -SLOPE_LIMIT), "top": limited_slope(hi, SLOPE_LIMIT)}

    def aim(self, world, invoke, angle, distance):
        _, hits = world.trace(self.source, angle, distance)
        lower, upper = -40960, 40960
        for frac, kind, ident in hits:
            operands = self.intercept_operands(world, distance, frac, kind, ident, aim=True)
            result = invoke(operands | {"lower": lower, "upper": upper})
            if result["aim_stop"]:
                break
            if result["aim_take"]:
                return ident, word(result, "middle_out", 3) - SLOPE_LIMIT
            if kind == "line":
                lower = word(result, "lower_out", 3) - SLOPE_LIMIT
                upper = word(result, "upper_out", 3) - SLOPE_LIMIT
        return 0, 0

    def impact(self, world, invoke, angle, distance, slope):
        require(distance == 2048 * UNIT, "Impact coordinates require the shotgun's missile range")
        (x, y, dx, dy), hits = world.trace(self.source, angle, distance)
        projection = coordinates((x, y, world.shootz), (dx, dy, slope << 11))
        for frac, kind, ident in hits:
            operands = self.intercept_operands(world, distance, frac, kind, ident, aim=False)
            result = invoke(operands | projection | limbs("factor", frac, 3)
                            | {"slope": slope, "impact": 1, "thing": int(kind == "thing")})
            if not result["impact_take"]:
                continue
            point = projected(result)
            if kind == "thing":
                return kind, ident, frac, point
            front, back = world.world.lines[ident][-2:]
            sky = front in world.sky and (point[2] > world.world.sectors[front][1] or back in world.sky)
            return "sky" if sky else "wall", ident, frac, point
        return None


def limited_slope(value, absent):
    # Native autoaim always clips toward its initial [-40960, 40960] span.
    return absent if value is None else max(-SLOPE_LIMIT, min(SLOPE_LIMIT, value))


def coordinates(point, coefficient=(0, 0, 0)):
    return {name: digit for axis, base, coeff in zip(AXES, point, coefficient, strict=True)
            for name, digit in (limbs(f"{axis}_base", base) | limbs(f"{axis}_coeff", coeff, signed=True)).items()}


def projected(packet):
    return [word(packet, f"{axis}_out", signed=True) for axis in AXES]
