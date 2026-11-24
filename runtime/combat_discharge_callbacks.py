"""Stock numeric callback ports for the admitted terminal discharge tic."""

from copy import copy

from runtime.combat_hitscan import limbs, word
from runtime.stock_session import require


STAGES = ("entry", "publish", "terminal")
PUFF_Z = tuple(f"z{index}" for index in range(4))
LOOK_OUTPUT = ("threshold", "pursuecount", "lastlook", "target", "sound_sight", "player_sight")
LOOK_INPUT = ("target", "soundtarget", "lastlook", "bearing_high", "bearing_tail", "distance_high", "distance_tail")
CHASE_ANGLE = tuple(f"angle{index}" for index in range(4))
CHASE_OUTPUT = ("next_reaction", "next_threshold", "next_count", *CHASE_ANGLE, "missile_sight", "move_first")
REPLAN_OUTPUT = ("xdir", "ydir", "diagonal", "turnaround", "prefer_y")
AXIS_OUTPUT = ("first", "second")
PORTS = ("puff_z", "idle_look", "chase_rng", "chase_entry", "chase_replan", "chase_axis")
MF_JUSTHIT = 1 << 6


def puff_z_kernel(stock):
    circuit = stock.Requests()
    for current, following in zip(STAGES, (*STAGES[1:], STAGES[-1]), strict=True):
        circuit.route(current, following)
    # The admitted P_ZMovement step has positive whole-unit momentum.
    # Both fractional bytes survive, including on negative fixed-point Z.
    low = {"z2": 1, "momentum": 1}
    circuit.step("entry", low, 256, {"carry": 1})
    circuit.step("entry", low | {"z3": 256}, 65536, {"wrap": 1})
    circuit.linear("publish", low | {"carry": -256}, {"z2": 1})
    circuit.linear("publish", {"z3": 1, "carry": 1, "wrap": -256}, {"z3": 1})
    circuit.seal(STAGES, (*PUFF_Z, "momentum"), PUFF_Z)
    return circuit


def look_kernel(stock):
    circuit = stock.Requests()
    for current, following in zip(STAGES, (*STAGES[1:], STAGES[-1]), strict=True):
        circuit.route(current, following)
    circuit.step("entry", {"soundtarget": 1}, 1, {"sound_sight": 1})
    # The admitted single-player scan stops before checking player 0 when lastlook is 1.
    circuit.linear("entry", {}, {"due": 1}, 1)
    circuit.step("entry", {"lastlook": 1}, 1, {"due": -1})
    circuit.step("entry", {"lastlook": 1}, 2, {"due": 1})
    circuit.step("entry", {"bearing_high": 2, "bearing_tail": 1}, 129, {"past_90": 1})
    circuit.step("entry", {"bearing_high": -1}, -191, {"before_270": 1})
    circuit.step("entry", {"distance_high": 2, "distance_tail": 1}, 129, {"beyond_64": 1})
    circuit.linear("publish", {"due": 1}, {"player_sight": 1})
    circuit.step("publish", dict.fromkeys(("due", "past_90", "before_270", "beyond_64"), 1), 4,
                 {"player_sight": -1})
    circuit.linear("publish", {"target": 1}, {"target": 1})
    circuit.linear("publish", {"soundtarget": 1, "target": -1}, {"target": 1}, when="sound_sight")
    circuit.linear("publish", {}, dict.fromkeys(("threshold", "pursuecount", "lastlook"), 1))
    circuit.seal(STAGES, LOOK_INPUT, LOOK_OUTPUT)
    return circuit


def chase_kernel(stock):
    circuit = stock.Requests()
    for current, following in zip(STAGES, (*STAGES[1:], STAGES[-1]), strict=True):
        circuit.route(current, following)
    circuit.linear("entry", {"reactiontime": 1}, {"next_reaction": 1})
    circuit.step("entry", {"reactiontime": 1}, 1, {"next_reaction": -1})
    circuit.linear("entry", {"threshold": 1}, {"threshold_tick": 1})
    circuit.step("entry", {"threshold": 1}, 1, {"threshold_tick": -1})
    circuit.step("entry", {"target_health": 1}, 1, {"target_alive": 1})
    circuit.linear("publish", {"threshold_tick": 1}, {"next_threshold": 1}, when="target_alive")

    # Doom turns one octant toward the movement angle using a signed BAM difference.
    difference = {"angle_octant": 1, "movedir": -1}
    circuit.linear("entry", {"angle_octant": 1}, {"rotated": 1}, -1)
    for threshold, change in ((-4, 2), (0, -1), (1, -1), (4, 2)):
        circuit.step("entry", difference, threshold, {"rotated": change})
    circuit.step("entry", {"movedir": 1}, 8, {"keep_angle": 1})
    circuit.step("entry", {"movedir": -1}, -7, {"turning": 1})
    circuit.linear("publish", {"rotated": 32}, {"angle3": 1}, when="turning")
    circuit.step("publish", {"rotated": -1}, 1, {"angle3": 256}, selected="turning")
    circuit.step("publish", {"rotated": 1}, 8, {"angle3": -256}, selected="turning")
    for index, output in enumerate(CHASE_ANGLE):
        circuit.linear("publish", {f"input_angle{index}": 1}, {output: 1}, when="keep_angle")

    circuit.linear("entry", {"movecount": 1}, {"next_count": 1}, -1)
    circuit.step("entry", {"movecount": 1}, 0, {"zero_count": 1})
    circuit.step("entry", {"movecount": 1}, 1, {"zero_count": -1, "positive_count": 1})
    circuit.step("publish", {"zero_count": 1, "has_missile": 1}, 2, {"missile_sight": 1})
    circuit.step("publish", {"positive_count": 1, "turning": 1}, 2, {"move_first": 1})
    circuit.seal(STAGES, ("reactiontime", "threshold", "target_health", "angle_octant", "movedir", "movecount",
                          "has_missile", *(f"input_angle{index}" for index in range(4))), CHASE_OUTPUT)
    return circuit


def pack_chase(actor, target, has_missile):
    return limbs("input_angle", actor["angle"]) | {
        "reactiontime": actor["reactiontime"], "threshold": actor["threshold"], "target_health": target["health"],
        "angle_octant": actor["angle"] >> 29, "movedir": actor["movedir"], "movecount": actor["movecount"],
        "has_missile": int(has_missile),
    }


def replan_kernel(stock):
    circuit = stock.Requests()
    for current, following in zip(STAGES, (*STAGES[1:], STAGES[-1]), strict=True):
        circuit.route(current, following)
    for axis, positive, negative in (("x", "east", "west"), ("y", "north", "south")):
        circuit.step("entry", {axis + "hi": 2, axis + "tail": 1}, 21, {positive: 1})
        circuit.step("entry", {axis + "hi": -1}, 11, {negative: 1})
    circuit.linear("publish", {}, {"xdir": 1, "ydir": 1, "diagonal": 1}, 8)
    for axis, direction, offset in (("xdir", "east", -8), ("xdir", "west", -4),
                                    ("ydir", "north", -6), ("ydir", "south", -2)):
        circuit.linear("publish", {}, {axis: 1}, offset, when=direction)
    for xdir, ydir, diagonal in (("east", "north", 1), ("west", "north", 3),
                                 ("west", "south", 5), ("east", "south", 7)):
        eligible = f"diagonal{diagonal}_eligible"
        opposite = diagonal ^ 4
        circuit.step("entry", {"movedir": 1}, opposite + 1, {eligible: 1})
        circuit.step("entry", {"movedir": -1}, 1 - opposite, {eligible: 1})
        circuit.step("publish", {xdir: 1, ydir: 1, eligible: 1}, 3, {"diagonal": diagonal - 8})

    circuit.linear("entry", {"movedir": 1}, {"turnaround": 1}, 4)
    circuit.step("entry", {"movedir": 1}, 4, {"turnaround": -8})
    circuit.step("entry", {"movedir": 1}, 8, {"turnaround": 4})

    # |dy| exceeds |dx| exactly when dy+dx and dy-dx have the same nonzero sign.
    for value in ("sum", "diff"):
        circuit.step("entry", {value + "hi": 2, value + "tail": 1}, 1, {value + "pos": 1})
        circuit.step("entry", {value + "hi": -1}, 1, {value + "neg": 1})
    for sign in ("pos", "neg"):
        circuit.step("publish", {"sum" + sign: 1, "diff" + sign: 1}, 2, {"prefer_y": 1})
    circuit.seal(STAGES, ("movedir", *(name + field for name in ("x", "y", "sum", "diff")
                                       for field in ("hi", "tail"))), REPLAN_OUTPUT)
    return circuit


def axis_kernel(stock):
    circuit = stock.Requests()
    for current, following in zip(STAGES, (*STAGES[1:], STAGES[-1]), strict=True):
        circuit.route(current, following)
    order = {"draw": 1, "prefer_y": 256}
    circuit.step("entry", order, 201, {"swap": 1})
    circuit.step("entry", {key: -value for key, value in order.items()}, -200, {"keep": 1})
    circuit.linear("publish", {}, {"first": 1, "second": 1}, 8)
    for axis, normal, swapped in (("xdir", "first", "second"), ("ydir", "second", "first")):
        eligible, code = axis + "_eligible", axis + "_code"
        circuit.step("entry", {axis: 1, "turnaround": -1}, 1, {eligible: 1})
        circuit.step("entry", {axis: -1, "turnaround": 1}, 1, {eligible: 1})
        circuit.step("entry", {axis: 1}, 8, {eligible: -1})
        circuit.linear("entry", {axis: 1}, {code: 1}, -8)
        circuit.step("publish", {eligible: 1, "keep": 1}, 2, {normal: 1}, selected=code)
        circuit.step("publish", {eligible: 1, "swap": 1}, 2, {swapped: 1}, selected=code)
    circuit.seal(STAGES, ("draw", "prefer_y", "xdir", "ydir", "turnaround"), AXIS_OUTPUT)
    return circuit


def pack_replan(actor, target):
    dx, dy = (target[axis] - actor[axis] for axis in "xy")
    data = {"movedir": actor["movedir"]}
    for name, value in (("x", dx), ("y", dy), ("sum", dy + dx), ("diff", dy - dx)):
        data[name + "hi"] = value >> 16
        data[name + "tail"] = int(bool(value & 0xffff))
    return data


def run_replan(movement, actor, target, invoke, no_dir):
    movement.events.append(["P_NewChaseDir"])
    actor["strafecount"] = 0
    old_dir = actor["movedir"]
    xdir, ydir, diagonal, turnaround, prefer_y = invoke("chase_replan", pack_replan(actor, target))
    if diagonal != no_dir and movement.try_walk(actor, diagonal, "diagonal"):
        return
    draw = movement.rng.request("pr_newchase")
    first, second = invoke("chase_axis", {"draw": draw, "prefer_y": prefer_y, "xdir": xdir,
                                          "ydir": ydir, "turnaround": turnaround})
    for direction, phase in ((first, "axis first"), (second, "axis second"), (old_dir, "old direction")):
        if direction != no_dir and movement.try_walk(actor, direction, phase):
            return
    increasing = movement.rng.request("pr_newchasedir") & 1
    sweep = range(no_dir) if increasing else range(no_dir - 1, -1, -1)
    for direction in sweep:
        if direction != turnaround and movement.try_walk(actor, direction, "direction sweep"):
            return
    actor["movedir"] = turnaround
    if turnaround != no_dir and not movement.try_walk(actor, turnaround, "turnaround"):
        actor["movedir"] = no_dir


def run_chase(raw, actor, target, source, lumps, chase, check_sight, invoke, *, stock_replan=False):
    """Drive the source movement continuations with the stock chase-entry packet."""
    config = raw["config"] | raw["boundary"]
    probe = chase.probe
    require(config["compatibility_level"] == 3 and not config["demo_insurance"] and not config["mbf_features"]
            and not config["netgame"] and not config["monster_friction"] and not config["force_monster_avoid_hazards"]
            and config["comp_dropoff"] and config["comp_staylift"]
            and config["gameskill"] < 4 and not config["fastparm"], "Unsupported stock chase compatibility")
    params = source.types[actor["type"]]
    unsupported = (probe.MF_NOSECTOR | probe.MF_NOBLOCKMAP | probe.MF_DROPOFF |
                   probe.MF_PICKUP | probe.MF_NOCLIP | probe.MF_FLOAT | probe.MF_TELEPORT | probe.MF_MISSILE |
                   probe.MF_SKULLFLY | probe.MF_BOUNCES | probe.MF_FRIEND)
    require(params["radius"] == actor["radius"] and params["height"] == actor["height"]
            and actor["health"] > 0 and actor["z"] == actor["floorz"] and not any(actor[f"mom{axis}"] for axis in "xyz")
            and not actor["flags"] & unsupported and not actor["intflags"] and not actor["strafecount"]
            and 0 <= actor["movedir"] <= probe.NO_DIR and actor["reactiontime"] >= 0 and actor["threshold"] >= 0
            and target["id"] == actor["target"] and target["type"] == 0 and target["flags"] & probe.MF_SHOOTABLE
            and source.state(actor["state"])[3] == "A_Chase", "Stock chase needs a grounded monster and shootable player")
    before = actor.copy()
    live_actor = before.copy()
    entry = dict(zip(CHASE_OUTPUT, invoke("chase_entry", pack_chase(actor, target, params["missilestate"] not in chase.NULL)),
                     strict=True))
    live_actor.update(reactiontime=entry["next_reaction"], threshold=entry["next_threshold"],
                      angle=word(entry, "angle"))
    events = []
    rng = chase.LoggedRNG(source, raw, events)
    after_attack = bool(live_actor["flags"] & probe.MF_JUSTATTACKED)
    no_melee = not params["meleestate"] or params["meleestate"] in chase.NULL
    shotgun_guy = actor["type"] == 2 and no_melee and params["missilestate"] == "S_SPOS_ATK1"
    possessed = actor["type"] == 1 and no_melee and params["missilestate"] == "S_POSS_ATK1"
    imp = actor["type"] == source.troop_type and params["meleestate"] == params["missilestate"] == "S_TROO_ATK1"
    if after_attack:
        require(shotgun_guy or imp, "Chase needs a separate post-attack replan for this actor type")
        live_actor["flags"] &= ~probe.MF_JUSTATTACKED
    else:
        if not no_melee:
            distance = probe.approx_distance(target["x"] - actor["x"], target["y"] - actor["y"])
            require(distance >= probe.MELEE_RANGE - 20 * probe.UNIT + source.player_info_radius, "Live melee attack branch")
        if entry["missile_sight"] and check_sight(raw, live_actor, target):
            # Sight precedes retaliation and reaction checks. P_HitFriend
            # returns false for the admitted non-friendly actors.
            require(not live_actor["flags"] & MF_JUSTHIT, "Chase needs the live retaliation branch")
            if not live_actor["reactiontime"]:
                require(shotgun_guy or possessed or imp, "Chase needs the live missile attack branch for this actor type")
                distance = probe.approx_distance(target["x"] - actor["x"], target["y"] - actor["y"])
                base_range = 64 if imp else 192
                threshold = min(200, (distance - base_range * probe.UNIT) >> 16)
                if rng.request("pr_missrange") >= threshold:
                    require(shotgun_guy or imp, "Chase needs the live possessed attack branch")
                    state = source.state_ids[params["missilestate"]]
                    require(source.state(state)[3] == "A_FaceTarget", "Monster has a different missile entry action")
                    # A_FaceTarget reads the target and shadow flag, then
                    # updates angle and ambush during the typed state entry.
                    live_actor["flags"] |= probe.MF_JUSTATTACKED
                    return finish_chase(raw, actor, live_actor, rng, state)
        live_actor["movecount"] = entry["next_count"]

    actors = chase.actors_from(raw)
    terrain = chase.read_world(raw, lumps, actors)
    local_source = copy(source)
    local_source.troop = params
    movement = chase.Controller(local_source, terrain, rng, config, events)
    if after_attack or not entry["move_first"] or not movement.try_move(live_actor, "initial"):
        if stock_replan:
            run_replan(movement, live_actor, target, invoke, probe.NO_DIR)
        else:
            movement.new_direction(live_actor, target)
    if not after_attack and params["activesound"] not in chase.NULL:
        rng.request("pr_see")
    chase.stamp_attempts(raw, live_actor, movement.attempts, terrain)
    if movement.attempts and movement.attempts[-1]["reason"] == "accepted":
        chase.relink(raw, actors, live_actor, before, terrain, movement.attempts[-1])
    return finish_chase(raw, actor, live_actor, rng)


def finish_chase(raw, actor, updated, rng, enter_state=None):
    actor.update(updated)
    raw["rng"].update(rndindex=rng.state["rndindex"], prndindex=rng.state["prndindex"], seeds=rng.state["seed"])
    return rng.requests, enter_state


def pack_puff_z(actor):
    return dict(zip(PUFF_Z, actor["z"].to_bytes(4, "little", signed=True), strict=True)) | {
        "momentum": actor["momz"] >> 16,
    }


def pack_look(actor, soundtarget, bearing, distance):
    return {"target": actor["target"], "soundtarget": soundtarget, "lastlook": actor["lastlook"],
            "bearing_high": bearing >> 24, "bearing_tail": int(bool(bearing & 0xffffff)),
            "distance_high": distance >> 16, "distance_tail": int(bool(distance & 0xffff))}


def chase_rng(logged_rng, adapter, invoke):
    class StockChaseRng(logged_rng):
        def request(self, name):
            requested = self.source.rng_classes[name]
            banks = adapter.input_state(self.state | {"seeds": self.state["seed"]})
            draw = adapter.decode(invoke("chase_rng", banks | {"requested": requested}))
            bank = draw["effective"]
            old = self.state["seed"][bank]
            self.state["seed"][bank] = draw["seed"]
            self.state["prndindex" if bank == 48 else "rndindex"] = draw["index"]
            self.requests.append([requested, bank, draw["index"], old, draw["seed"], draw["value"]])
            self.events.append(["rng", requested])
            return draw["value"]

    return StockChaseRng
