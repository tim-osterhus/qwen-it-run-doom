"""Continue the E1M4 east-corridor monster attack callbacks."""

from heapq import merge
from importlib import import_module
from math import gcd

from runtime import combat_hitscan
from runtime.stock_session import digest, require


MASK32 = (1 << 32) - 1
MF_AMBUSH = 1 << 5
MF_SHADOW = 1 << 18
MISSILE_RANGE = 2048 * combat_hitscan.UNIT


def target_for(live, actor):
    if not actor["target"]:
        return None
    record = live["thinkers"].get(str(actor["target"]))
    require(record is not None and record["kind"] == "mobj", "Monster attack needs a live mobj target")
    return record["state"]


def face_target(live, actor, bearing, rng):
    """Apply A_FaceTarget, including the two ordered draws for a shadow target."""
    target = target_for(live, actor)
    if target is None:
        return
    actor["flags"] &= ~MF_AMBUSH
    actor["angle"] = bearing(actor, target) & MASK32
    if target["flags"] & MF_SHADOW:
        first = rng.request("pr_facetarget")
        actor["angle"] = (actor["angle"] + ((first - rng.request("pr_facetarget")) << 21)) & MASK32


def source_bearing(angles, actor, target):
    dx, dy = (target[axis] - actor[axis] for axis in "xy")
    require(max(abs(dx), abs(dy)) < 1 << 29, "Monster bearing needs the admitted native SlopeDiv range")
    return angles.point(dx, dy)


class BearingPackets:
    """Run the stock-layout integer slope and typed atan graphs for a live mobj pair."""

    def __init__(self, study, pins, domain):
        from runtime.build_projection import build_slope
        from runtime.combat_discharge_world import load_angles
        from runtime.interactive_projection import renderer

        stage = renderer(study).projection.stage
        self.stage = stage
        self.domain = domain
        self.angles = load_angles(pins)
        self.slope = build_slope(stage.slope, (domain,))
        self.atan = stage.atan_snap.build()
        seeds = stage.atan.seeds(self.atan, stage.atan.pages(self.angles.arctangent))
        self.cache = stage.atan.Cache(self.atan, stage.atan_snap.weights(self.atan), seeds)
        self.calls = []

    def __call__(self, actor, target):
        from runtime.build_projection import slope_inputs

        stage = self.stage
        point = target["x"], target["y"]
        words = slope_inputs(stage.slope, actor, (point,), self.domain)
        expected = source_bearing(self.angles, actor, target)
        slopes, bams = [], []
        for reverse in (False, True):
            slope = stage.slope.run(self.slope, words, reverse=reverse, full=True)
            bam = stage.atan_snap.run(self.atan, self.cache, stage.atan.inputs(slope[:1]), reverse=reverse)
            require(bam is not None and all(value == expected for value in bam),
                    "Monster stock atan differs from native integer bearing")
            slopes.append(stage.slope.packet([value for pair in slope for value in pair]).tobytes())
            bams.append(stage.atan.packet(bam).tobytes())
        require(slopes[0] == slopes[1] and bams[0] == bams[1], "Monster bearing changed with FFN accumulation order")
        self.calls.append({"actor": actor["id"], "target": target["id"], "xy": [[actor["x"], actor["y"]], list(point)],
                           "slope_index_octant": slope[0], "angle": bam[0], "slope_f16_sha256": digest(slopes[0]),
                           "atan_f16_sha256": digest(bams[0]),
                           "positions": len(stage.slope.STAGES) + len(stage.atan_snap.STAGES)})
        return bam[0]


class SPosHitscan(combat_hitscan.HitscanGraph):
    """Reuse hitscan geometry, with the shotgun guy's spread and damage."""

    def inputs(self, operands):
        require(all(not value for key, value in operands.items() if key not in self.circuit.lanes),
                "Shotgun guy hitscan received a damage-publication operand")
        return {key: value for key, value in super().inputs(operands).items() if key in self.circuit.lanes}

    def scalar_rows(self, circuit):
        # floor(205 * byte / 1024) equals floor(byte / 5) for an RNG byte.
        self.floor(circuit, "entry", {"gun_byte": 205}, 1024, "gun_quot_bias")
        circuit.linear("rng_begin", {"gun_quot_bias": 1}, {"gun_quot": 1}, -self.port.BIAS)
        circuit.linear("rng_low", {"gun_byte": 3, "gun_quot": -15}, {"damage": 1}, 3)
        circuit.linear("entry", {"angle2": 1, "angle3": 256, "misfire1": 16, "misfire2": -16}, {"angle_high": 1})
        for k in (1, 2):
            self.floor(circuit, "rng_begin", {"angle_high": 1}, 256 ** k, f"angle_q{k}_bias")
            circuit.linear("rng_low", {f"angle_q{k}_bias": 1}, {f"angle_q{k}": 1}, -self.port.BIAS)
        circuit.linear("rng_carry", {"angle_high": 1, "angle_q1": -256}, {"angle2_out": 1})
        circuit.linear("rng_carry", {"angle_q1": 1, "angle_q2": -256}, {"angle3_out": 1})
        for name in ("look_byte", "duration"):
            self.floor(circuit, "entry", {name: 1}, 4, f"{name}_quot_bias")
            circuit.linear("rng_begin", {f"{name}_quot_bias": 1}, {f"{name}_quot": 1}, -self.port.BIAS)
        circuit.linear("rng_low", {"look_byte": 1, "look_byte_quot": -4}, {"lastlook": 1})
        puff_tics = self.source.state(self.source.state_ids["S_PUFF1"])[2]
        require(puff_tics >= 4, "Puff duration requires a minimum clamp")
        circuit.linear("rng_low", {"duration": -1, "duration_quot": 4}, {"duration_out": 1}, puff_tics)
        # Keep the existing port layout while the admitted attack leaves health alone.
        circuit.linear("pack", {}, {"health_out": 1, "kill_tics": 1, "killed": 1})

    def intercept_operands(self, world, distance, frac, kind, ident, *, aim):
        if kind == "thing" and ident in (1, world.player["id"]):
            actor = world.actors[ident]
            eligible = ident != world.player["id"] and bool(actor["flags"] & self.combat["MF_SHOOTABLE"])
            limit = combat_hitscan.SLOPE_LIMIT
            if eligible:
                dist = self.combat["fixed_mul"](distance, frac)
                lo, hi = world.slopes(actor, dist)
                lo, hi = combat_hitscan.limited_slope(lo, -limit), combat_hitscan.limited_slope(hi, limit)
            else:
                lo, hi = -limit, limit
            return {"is_line": 0, "eligible": int(eligible), "bottom": lo, "top": hi}
        return super().intercept_operands(world, distance, frac, kind, ident, aim=aim)


class SPosPackets:
    """Bind the existing ray producers to the monster hitscan packet order."""

    def __init__(self, study):
        from runtime import combat_intercept_order_stock as order
        from runtime import combat_ray_fraction_stock as division, combat_ray_stock as ray

        self.ray, self.division, self.order = ray, division, order
        self.hit = SPosHitscan(study)
        determinants = ray.RayGraph(study)
        self.graphs = {"hitscan": self.hit, "ray_determinants": determinants,
                       "ray_fractions": division.FractionGraph(determinants.port), "ray_order": order.InterceptOrderGraph(study)}
        self.fields = {"hitscan": combat_hitscan.OUTPUTS, "ray_determinants": ray.OUTPUTS,
                       "ray_fractions": division.OUTPUTS, "ray_order": order.OUTPUTS}

    def parts(self):
        return [(name, graph.circuit, ((name, graph.stages, self.fields[name]),)) for name, graph in self.graphs.items()]

    def transport(self, stock, extra=()):
        """Build the stock dispatch model and its relocated call entry points."""
        bundle, packing = (import_module(name) for name in ("chase_bundle", "ticker_bundle"))
        parts = [*extra, *self.parts()]

        class Program(bundle.ChaseBundle):
            def __init__(self):
                self.circuit, self.ports, self.outputs = packing.combine(parts)
                terminal = self.ports["ray_order"].stages[-1]
                actions = tuple(name for name in self.circuit.actions if name != terminal) + (terminal,)
                require(len(actions) < 128, "Shotgun guy stock transport exceeds the action ID capacity")
                self.wire = stock.wire(self.circuit, actions, self.outputs)

        return Program()

    def inputs(self, name, words):
        if name == "ray_order":
            return words
        return self.graphs[name].inputs(words)

    def rng(self, live, invoke):
        """Use the same transport for the ordered Doom-compatibility attack draws."""
        vanilla_rng = self.hit.combat["VanillaRNG"]
        input_words = self.hit.inputs

        class PacketRNG(vanilla_rng):
            def request(self, name):
                require(name in ("pr_facetarget", "pr_sposattack", "pr_spawnpuff", "pr_lastlook"),
                        "Shotgun guy RNG received a different callback's draw")
                bank = combat_hitscan.GAME_BANK
                old = self.state["seed"][bank]
                index = self.state["rndindex"]
                words = {"rng_index": index, **combat_hitscan.limbs("rng_seed", old)}
                row = invoke("hitscan", input_words(words))
                updated, value = row["rng_index"], row["rng_draw"]
                seed = combat_hitscan.word(row, "rng_seed")
                require(updated == (index + 1) & 255, "Shotgun guy RNG returned a stale terminal")
                self.state["rndindex"], self.state["seed"][bank] = updated, seed
                self.requests.append([self.source.rng_classes[name], bank, updated, old, seed, value])
                return value

        require(live["boundary"]["compatibility_level"] == 3 and not live["boundary"]["demo_insurance"],
                "Shotgun guy RNG needs the shared Doom gameplay bank")
        raw = live["rng"]
        return PacketRNG(self.hit.source, raw | {"seed": raw["seeds"]}, insurance=False)

    def attack(self, live, actor, bearing, rng, invoke):
        """Consume a terminal backend of signature (port_name, operands) in callback order."""
        from runtime.combat_discharge_world import linked_world

        def packet(name, words):
            return invoke(name, self.inputs(name, words))

        def intersect(cast, segments):
            fields = []
            for words, chunk in self.ray.batches(cast, segments):
                decoded = packet("ray_determinants", words)
                fields.extend(self.ray.results(decoded, len(chunk)))
            output, crossing = [-1] * len(fields), []
            for index, (_, _, crossed, denominator, numerator) in enumerate(fields):
                if not crossed:
                    continue
                if not denominator:
                    output[index] = 0
                elif abs(numerator) <= abs(denominator):
                    divisor = gcd(numerator, denominator)
                    crossing.append((index, (numerator // divisor, denominator // divisor)))
                else:
                    # Truncation can still round a value immediately above one to one.
                    require((numerator ^ denominator) < 0 or
                            (abs(numerator) - abs(denominator)) * self.ray.UNIT >= abs(denominator),
                            "Monster ray needs an expanded FixedDiv range")
            for offset in range(0, len(crossing), self.division.BATCH):
                batch = crossing[offset:offset + self.division.BATCH]
                terminal = packet("ray_fractions", self.division.entries([pair for _, pair in batch]))
                for (index, _), fraction in zip(batch, self.division.fractions(terminal, len(batch)), strict=True):
                    output[index] = fraction
            return output

        def ordered(_, candidates):
            near = [row for row in candidates if row[0] <= self.ray.UNIT]
            chunks = [self.order.ordered(near[offset:offset + self.order.SEATS], lambda words: packet("ray_order", words))
                      for offset in range(0, len(near), self.order.SEATS)]
            return list(merge(*chunks, key=lambda row: row[0]))

        world = self.ray.trace_world(linked_world(self.hit.combat), intersect, order=ordered)
        return spos_attack(live, actor, bearing, rng, self.hit, lambda words: packet("hitscan", words), world)


def spos_attack(live, actor, bearing, rng, graph, invoke, world_factory):
    """Produce the compatibility-3 shotgun-guy attack through the no-damage branch."""
    from runtime.combat_discharge_world import scatter_puffs, stamp_hash

    if target_for(live, actor) is None:
        return {"events": [], "paths": [], "puff_ids": []}
    require(live["boundary"]["compatibility_level"] == 3 and not live["boundary"]["demo_insurance"],
            "Shotgun guy attack needs Doom compatibility without demo insurance")
    source = graph.source
    require(source.state(actor["state"])[3] == "A_SPosAttack", "Shotgun guy attack requires its entered source state")
    face_target(live, actor, bearing, rng)
    world = world_factory(live)
    world.player = world.actors[actor["id"]]  # The shared ray walker calls the shooter `player`.
    world.shootz = actor["z"] + (actor["height"] >> 1) + 8 * combat_hitscan.UNIT
    base = actor["angle"]
    target, slope = graph.aim(world, invoke, base, MISSILE_RANGE)
    events, ids = [["aim", base, MISSILE_RANGE, target, slope]], []
    for _ in range(3):
        left, right, damage_draw = (rng.request("pr_sposattack") for _ in range(3))
        shot = invoke({"gun_byte": damage_draw, "misfire1": left, "misfire2": right,
                       "angle2": (base >> 16) & 255, "angle3": base >> 24})
        angle = (base & 65535) | (shot["angle2_out"] << 16) | (shot["angle3_out"] << 24)
        damage = shot["damage"]
        require(angle == (base + ((left - right) << 20)) & MASK32 and damage == ((damage_draw % 5) + 1) * 3,
                "Shotgun guy spread or damage differs from source")
        events.append(["pellet", angle, MISSILE_RANGE, slope, damage])
        hit = graph.impact(world, invoke, angle, MISSILE_RANGE, slope)
        if hit is None:
            continue
        kind, identity, fraction, point = hit
        require(kind != "thing", "Shotgun guy hit needs the monster damage branch")
        events.append([kind, identity, fraction, *point])
        if kind == "wall":
            first, second = rng.request("pr_spawnpuff"), rng.request("pr_spawnpuff")
            lastlook, duration = rng.request("pr_lastlook"), rng.request("pr_spawnpuff")
            result = invoke(combat_hitscan.coordinates(point) | {"puff": 1, "jitter1": first, "jitter2": second,
                            "look_byte": lastlook, "duration": duration})
            world.publish_puff(source, *combat_hitscan.projected(result), result["lastlook"], result["duration_out"])
            ids.extend(scatter_puffs(live, (world.puffs[-1],)))

    live.update(validcount=world.validcount, line_stamps=world.stamps)
    live["scratch"]["line_stamps_sha256_i32le"] = stamp_hash(world.stamps)
    scratch = live["scratch"]["map"]
    if ids and not scratch["actor"]:
        final = world.puffs[-1]
        x, y, radius = (final[key] for key in ("x", "y", "radius"))
        scratch.update(top=y + radius, bottom=y - radius, left=x - radius, right=x + radius)
    return {"events": events, "paths": world.paths, "puff_ids": ids}
