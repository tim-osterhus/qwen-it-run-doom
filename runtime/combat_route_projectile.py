"""Qualify the first E1M4 route projectile from its carried callback inputs."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys
import tarfile

from runtime import combat_route_carry as route, stock_launcher
from runtime.combat_discharge_world import box_crosses_line, load_combat
from runtime.stock_session import digest, encode, require, save_exact
from stock_draw.qualify import cpu_only


DISPLAY = 1136
LAST = 1148
ATTACKER = 29
UNIT = route.UNIT
XYZ = ("x", "y", "z")
PREV = ("prev_x", "prev_y", "prev_z")
MOMENTUM = ("momx", "momy", "momz")
ACTOR_FIELDS = route.ACTOR_FIELDS + ("movedir", "movecount", "reactiontime", "threshold", "target", "tracer", "lastenemy")
EXTRA_FIELDS = PREV + ("gear", "strafecount", "pursuecount", "lastlook", "friction", "movefactor", "validcount",
                      "sector", "bnext", "snext")
TRACE_TAGS = {"FS_RNG", "FS_RAND", "TT_ENTER_STATE", "B4_STATE_ACTION"}
CARRY_SHA256 = "2d8af39ee94bf04533e2afdcb728cf4d694424f1137880825baa80a01e138133"
RNG_CUT_SHA256 = "4ed4f9bfe7c66b2c0737da73954b62f788faac8d43aa3570e4a7e9770465af9a"


def actor(rows, point, identity):
    primary = route.one(rows, "FS_ACTOR", point, identity)
    _, *extra = route.one(rows, "TT_MOBJ", point, identity)
    return (dict(zip(ACTOR_FIELDS, primary, strict=True)) |
            dict(zip(EXTRA_FIELDS, extra[:len(EXTRA_FIELDS)], strict=True)) |
            {"touching_sectors": tuple(extra[len(EXTRA_FIELDS):])})


def callback(rows, identity):
    start, stop = callback_bounds(rows, identity)
    return rows[start + 1:stop]


def callback_bounds(rows, identity):
    start = rows.index(["FS_CALL", "before", str(identity), "mobj"])
    stop = rows.index(["FS_CALL", "after", str(identity), "mobj"])
    return start, stop


def rng_entry(rows, point="tick-before"):
    rndindex, prndindex, *seeds = route.one(rows, "FS_RNG", point)
    return {"rndindex": rndindex, "prndindex": prndindex, "seed": seeds}


def profiles(archive, names=("MT_TROOPSHOT", "MT_PLAYER")):
    with tarfile.open(archive) as src:
        files = {name: src.extractfile(member).read().decode("latin1")
                 for member in src.getmembers() for name in ("info.c", "info.h", "p_mobj.h")
                 if member.name.endswith(f"/prboom2/src/{name}")}
    header = files["info.h"]
    flags = {flag: int(value, 16) for flag, value in re.findall(
        r"^#define\s+(MF_\w+)\s+\(uint_64_t\)\((0x[\da-fA-F]+)\)", files["p_mobj.h"], re.M)}
    types = re.findall(r"^\s*(MT_\w+)\s*,", header, re.M)
    profiles = {}
    for name in names:
        body = re.search(r"\{\s*// " + name + r"\n([^}]+)\}", files["info.c"])[1]
        fields = {field: value.strip() for value, field in re.findall(r"^\s*([^\n]+?),?\s*//\s*(\w+)", body, re.M)}
        fields["type"] = types.index(name)
        fields["flags"] = sum(flags[flag] for flag in fields["flags"].split("|"))
        for key in ("speed", "radius", "height"):
            fields[key] = int(fields[key].removesuffix("*FRACUNIT")) * UNIT
        for key in ("spawnhealth", "reactiontime", "damage", "mass", "painchance"):
            fields[key] = int(fields[key])
        profiles[name] = fields
    return profiles, flags


def enter_state(actor, source, state):
    sprite, frame, tics, action, _ = source.state(state)
    actor.update(state=state, sprite=sprite, frame=frame, tics=tics)
    return action


def position(stage, shot, x, y, flags):
    """Reuse the source collision walk with the missile's pass-through rules."""
    world = stage.world
    cached = []
    for cell in world.cells(x, y, shot["radius"] + stage.probe["MAX_RADIUS"]):
        for other in world.blocks[cell]:
            neutral = (other["id"] == shot["target"] or shot["z"] > other["z"] + other["height"]
                       or shot["z"] + shot["height"] < other["z"])
            if neutral and other["flags"] & flags["MF_SOLID"]:
                cached.append((other, other["flags"]))
                other["flags"] &= ~flags["MF_SOLID"]
    lines = world.lines
    world.lines = [line[:4] + (line[4] & ~3,) + line[5:] if line[-1] is not None else line for line in lines]
    result = {}
    try:
        accepted = world.position(shot.copy(), x, y, result)
    finally:
        world.lines = lines
        for other, previous in cached:
            other["flags"] = previous
    return accepted, result


def link_sector(stage, shot):
    chain = stage.sector_lists.setdefault(shot["sector"], [])
    shot["snext"] = chain[0]["id"] if chain else 0
    chain.insert(0, shot)
    update_touching(stage.world, shot)


def update_touching(world, shot):
    touched = {}
    for x, y in world.cells(shot["x"], shot["y"], shot["radius"]):
        index = world.blockmap[4 + y * world.width + x]
        while (line_id := world.blockmap[index]) != 0xffff:
            index += 1
            line = world.lines[line_id]
            if box_crosses_line(shot["x"], shot["y"], shot["radius"], line):
                touched.update(dict.fromkeys(sector for sector in line[-2:] if sector is not None))
    touched[shot["sector"]] = None
    previous = shot["touching_sectors"]
    shot["touching_sectors"] = tuple(sector for sector in reversed(touched) if sector not in previous) + tuple(
        sector for sector in previous if sector in touched)


def move(stage, shot, x, y, dropoff, flags, *, relink=True):
    accepted, trial = position(stage, shot, x, y, flags)
    if accepted:
        if relink:
            stage.unlink_sector(shot)
        shot.update(x=x, y=y, **{key: trial[key] for key in (*route.HEIGHTS, "subsector", "sector")})
        if relink:
            link_sector(stage, shot)
        else:
            update_touching(stage.world, shot)
    return {"before": (shot["id"], shot["movedir"], x, y, dropoff), "accepted": int(accepted),
            "things": trial["things"], "lines": trial["lines"], "heights": tuple(trial[key] for key in route.HEIGHTS),
            "floatok": int(trial["floatok"]), "blocker": trial.get("blocker"), "reason": trial["reason"]}


def check_move(observed, result):
    require(route.one(observed, "TT_MOVE", "before") == result["before"], "Projectile move operands differ")
    accepted, floor, ceiling, dropoff, _, floatok = route.one(observed, "TT_MOVE", "after")
    require((accepted, floor, ceiling, dropoff, floatok) == (result["accepted"], *result["heights"], result["floatok"]),
            "Projectile move result differs")
    for kind, key in (("TT_THING", "things"), ("TT_LINE", "lines")):
        require([int(row[1]) for row in observed if row[0] == kind] == result[key], f"Projectile {key} order differs")


class Launch:
    def __init__(self, stage, combat, frames, rng):
        self.stage = stage
        self.combat = combat
        self.source = combat["source"]
        archive = combat["PINS"] / "prboom-plus-source.tgz"
        metadata, self.flags = profiles(archive)
        self.info, self.player_info = metadata["MT_TROOPSHOT"], metadata["MT_PLAYER"]
        self.angles = combat["ANGLES"](archive, Counter())
        self.frames = frames
        self.rng = rng
        self.projectile = None
        self.dispatch_before = None

    def source_attack(self):
        stage, source, flags = self.stage, self.source, self.flags
        imp = stage.actors[ATTACKER]
        fields = actor(self.frames, "tick-before", ATTACKER)
        imp.update({key: val for key, val in fields.items() if key not in ("bnext", "snext")})
        self.source_before = imp.copy()
        require(imp["type"] == source.troop_type and imp["tics"] == 1 and not any(imp[k] for k in MOMENTUM)
                and imp["z"] == imp["floorz"], "Source needs a different thinker branch")
        require(imp["target"] == stage.player["id"] and not stage.player["flags"] & flags["MF_SHADOW"],
                "Source target needs a different attack branch")
        target = stage.player.copy()
        self.target = {k: target[k] for k in (*XYZ, "id")}
        imp.update(zip(PREV, (imp[key] for key in XYZ), strict=True))
        next_state = source.state(imp["state"])[-1]
        require(enter_state(imp, source, next_state) == "A_TroopAttack", "Source does not enter its attack action")
        dx, dy = target["x"] - imp["x"], target["y"] - imp["y"]
        distance = stage.probe["approx_distance"](dx, dy)
        require(distance >= 44 * UNIT + source.player_info_radius, "Source reached melee range")
        imp["angle"] = self.angles.point(dx, dy)
        imp["flags"] &= ~flags["MF_AMBUSH"]
        self.source_after = imp.copy()
        self.projectile = self.spawn(imp, target, distance)

    def spawn(self, imp, target, distance):
        stage, source, info, flags = self.stage, self.source, self.info, self.flags
        x, y, z = imp["x"], imp["y"], imp["z"] + 32 * UNIT
        leaf = stage.world.locate(x, y)
        sector = stage.world.leaf_sectors[leaf]
        floor, ceiling = stage.world.sectors[sector]
        lastlook = self.rng.request("pr_lastlook") % 4
        identity = stage.thinkers.append("mobj")
        prev, following, references = stage.thinkers.links[imp["id"]]
        stage.thinkers.links[imp["id"]] = prev, following, references + 1
        shot = dict.fromkeys((*ACTOR_FIELDS, *EXTRA_FIELDS), 0)
        shot.update(id=identity, type=info["type"], x=x, y=y, z=z, prev_x=x, prev_y=y, prev_z=z,
                    radius=info["radius"], height=info["height"], health=info["spawnhealth"], flags=info["flags"],
                    floorz=floor, ceilingz=ceiling, dropoffz=floor, subsector=leaf, sector=sector,
                    reactiontime=info["reactiontime"], lastlook=lastlook, friction=source.friction,
                    target=imp["id"], angle=imp["angle"], touching_sectors=())
        require(shot["flags"] & flags["MF_NOBLOCKMAP"], "Projectile needs blockmap insertion")
        enter_state(shot, source, source.state_ids[info["spawnstate"]])
        fine = shot["angle"] >> 19
        speed = info["speed"]
        shot.update(momx=self.combat["fixed_mul"](speed, source.sine[fine + 2048]),
                    momy=self.combat["fixed_mul"](speed, source.sine[fine]),
                    momz=self.combat["trunc_div"](target["z"] - imp["z"], max(1, distance // speed)))
        stage.actors[identity] = shot
        link_sector(stage, shot)
        shot["tics"] = max(1, shot["tics"] - (self.rng.request("pr_missile") & 3))
        for coord, momentum in zip(XYZ, MOMENTUM, strict=True):
            shot[coord] += shot[momentum] >> 1
        self.half_move = move(stage, shot, shot["x"], shot["y"], 0, flags)
        require(self.half_move["accepted"], "Projectile spawn collided before its first dispatch")
        return shot

    def step(self, identity):
        if identity == ATTACKER:
            self.source_attack()
        elif self.projectile is not None and identity == self.projectile["id"]:
            shot = self.projectile
            self.dispatch_before = shot.copy()
            shot.update(zip(PREV, (shot[key] for key in XYZ), strict=True))
            self.full_move = move(self.stage, shot, shot["x"] + shot["momx"], shot["y"] + shot["momy"], 1, self.flags)
            require(self.full_move["accepted"], "Projectile hit a blocker on its birth display")
            shot["z"] += shot["momz"]
            require(shot["flags"] & self.flags["MF_NOGRAVITY"] and shot["floorz"] < shot["z"]
                    and shot["z"] + shot["height"] <= shot["ceilingz"] and shot["tics"] > 1,
                    "Projectile requires a height or state transition branch")
            shot["tics"] -= 1


def replay(study, carry, ingress, next_id, commands, rng):
    anchor, _ = stock_launcher.read_anchor(stock_launcher.ROOT)
    prefix = carry["prefix"]
    stage = route.LiftWindow(route.source_inputs(study), anchor, carry["lift"]["ingress_queue"], next_id,
                             ingress[route.FIRST], prefix)
    for display in range(route.FIRST, DISPLAY):
        stage.step(display, ingress[display], stock_launcher.command_fields(commands[display]))
    last = carry["lift"]["frames"][-1]
    require(last["display"] == DISPLAY - 1 and stage.queue == last["queue"] and stage.floor == last["floor"]
            and dict(zip(route.MOTION, stage.movement_egress, strict=True)) == last["player_motion"],
            "Projectile run did not reach the qualified player, queue and lift carry")
    combat = load_combat(study)
    draws = combat["VanillaRNG"](combat["source"], rng, insurance=False)
    launch = Launch(stage, combat, ingress[DISPLAY], draws)
    journal = stage.step(DISPLAY, ingress[DISPLAY], stock_launcher.command_fields(commands[DISPLAY]), actor_step=launch.step)
    return stage, launch, journal


def compare(stage, launch, journal, rows, draws):
    shot = launch.projectile
    require(shot is not None and launch.dispatch_before is not None, "Projectile did not dispatch on its birth display")
    identity = shot["id"]
    require(stage.movement_egress == route.native_motion(rows, "callback-after"), "Carried deployment target differs")
    expected_journal = {"FS_CALL", "B4_THINKER_FREE", "B4_DISPATCH_RETIRED"}
    require(journal == [row for row in rows if row[0] in expected_journal], "Projectile allocation or dispatch order differs")
    require(stage.thinkers.links == route.thinker_links(rows, "tick-after"), "Projectile thinker links or source reference differ")
    require(stage.queue == route.native_queue(rows, "tick-after"), "Projectile run changed the carried queue")
    for point, prediction, who in (("callback-before", launch.source_before, ATTACKER),
                                   ("callback-after", launch.source_after, ATTACKER),
                                   ("callback-before", launch.dispatch_before, identity),
                                   ("callback-after", shot, identity), ("tick-after", shot, identity)):
        observed = actor(rows, point, who)
        differences = {key: (prediction.get(key), val) for key, val in observed.items() if prediction.get(key) != val}
        require(not differences, f"Actor {who} {point} differs: {differences}")
    attacker = callback(rows, ATTACKER)
    projectile = callback(rows, identity)
    require([route.values(row[1:]) for row in attacker if row[0] == "TT_ENTER_STATE"] ==
            [(ATTACKER, launch.source_after["state"])], "Attack state entry differs")
    require(launch.rng.requests == callback_draws(rows, draws, ATTACKER),
            "Attack RNG requests differ")
    check_move(attacker, launch.half_move)
    check_move(projectile, launch.full_move)


def replay_requests(rng, rows):
    names = {value: key for key, value in rng.source.rng_classes.items()}
    for row in rows:
        if row[0] == "FS_RAND":
            rng.request(names[int(row[1])])


def callback_draws(rows, draws, identity):
    start, stop = callback_bounds(rows, identity)
    preceding = sum(row[0] == "FS_RAND" for row in rows[:start])
    draws_in_callback = sum(row[0] == "FS_RAND" for row in rows[start:stop])
    return draws[preceding:preceding + draws_in_callback]


def expected_rng(combat, reference, initial):
    def init(state):
        return combat["VanillaRNG"](combat["source"], state, insurance=False)

    result = {}
    normalized = init(initial)
    for display, rows in reference.items():
        raw = init(rng_entry(rows))
        replay_requests(raw, rows)
        require(raw.requests == [list(map(int, row[1:])) for row in rows if row[0] == "FS_RAND"]
                and raw.state == rng_entry(rows, "tick-after"), f"Native RNG journal differs at {display}")
        normalized.requests.clear()
        replay_requests(normalized, rows)
        require([row[:3] + row[-1:] for row in normalized.requests] == [row[:3] + row[-1:] for row in raw.requests],
                f"Accepted and native RNG streams differ at {display}")
        result[display] = (normalized.requests.copy(), {**normalized.state, "seed": normalized.state["seed"].copy()})
    return result


def flight_world(stage, rows, preceding, flags):
    beginning = route.actors(rows, "tick-before")
    after = route.actors(rows, "callback-after")
    stage.world = stage.probe["Map"](stage.lumps, route.sector_heights(rows, "tick-before"), {})
    stage.world.lines = [line[:5] + (0,) + line[6:] for line in stage.world.lines]
    world = stage.world
    heads = {int(cell): int(head) for cell, head in route.rows(rows, "TT_BLOCK", "tick-before")}
    route.linked_blocks(world, heads, beginning)
    moved = set()
    moving = None
    for row in preceding:
        if row[:2] == ["TT_MOVE", "before"]:
            moving = int(row[2])
        elif row[:3] == ["TT_MOVE", "after", "1"]:
            moved.add(moving)
        elif row[:2] == ["FS_CALL", "after"] and row[3] == "mobj":
            who = int(row[2])
            before, current = beginning[who], after[who]
            old_cell, new_cell = world.cell(before), world.cell(current)
            if not before["flags"] & flags["MF_NOBLOCKMAP"] and (who in moved or old_cell != new_cell):
                world.blocks[old_cell].remove(before)
                if not current["flags"] & flags["MF_NOBLOCKMAP"]:
                    world.blocks[new_cell].insert(0, before)
            before.update(current)
            moved.clear()
    return beginning


def hit_player(launch, rng, shot, player, armor, damagecount):
    info, flags = launch.player_info, launch.flags
    require(player["type"] == info["type"] and player["flags"] & flags["MF_SHOOTABLE"]
            and not player["flags"] & (flags["MF_SKULLFLY"] | flags["MF_NOCLIP"]) and player["threshold"],
            "Projectile damage requires a different target branch")
    damage = (rng.request("pr_damage") % 8 + 1) * launch.info["damage"]
    require(player["health"] > damage, "Projectile needs the player death branch")
    fine = launch.angles.point(player["x"] - shot["x"], player["y"] - shot["y"]) >> 19
    thrust = damage * (UNIT >> 3) * 100 // info["mass"]
    sine, mul = launch.source.sine, launch.combat["fixed_mul"]
    player["momx"] += mul(thrust, sine[fine + 2048])
    player["momy"] += mul(thrust, sine[fine])
    player["reactiontime"] = 0
    saved = min(armor["armorpoints"], damage // (3 if armor["armortype"] == 1 else 2)) if armor["armortype"] else 0
    points = armor["armorpoints"] - saved
    player["health"] -= damage - saved
    require(rng.request("pr_painchance") < info["painchance"], "Projectile needs the no-pain branch")
    player["flags"] |= flags["MF_JUSTHIT"]
    state = launch.source.state_ids[info["painstate"]]
    require(enter_state(player, launch.source, state) == "NULL", "Player pain has an unhandled action")
    return {"damage": damage, "saved": saved, "health": player["health"], "armorpoints": points,
            "damagecount": min(100, max(0, damagecount - 1) + damage - saved),
            "actor": {k: player[k] for k in (*MOMENTUM, "health", "state", "sprite", "frame", "tics", "flags", "reactiontime")}}


def fly(stage, launch, ingress):
    rng = launch.combat["VanillaRNG"](launch.source, launch.rng.state, insurance=False)
    _, stop = callback_bounds(ingress[DISPLAY], ATTACKER)
    replay_requests(rng, ingress[DISPLAY][stop:])
    first_draws = launch.rng.requests + rng.requests
    first_rng = {**rng.state, "seed": rng.state["seed"].copy()}
    shot = launch.projectile.copy()
    frames = []
    for display in range(DISPLAY + 1, LAST + 1):
        rows = ingress[display]
        start, stop = callback_bounds(rows, shot["id"])
        rng.requests.clear()
        replay_requests(rng, rows[:start])
        own_draws = len(rng.requests)
        before = shot.copy()
        before.pop("snext")
        shot.update(zip(PREV, (shot[key] for key in XYZ), strict=True))
        movement = impact = None
        entries = []
        if shot["flags"] & launch.flags["MF_MISSILE"]:
            actors = flight_world(stage, rows, rows[:start], launch.flags)
            movement = move(stage, shot, shot["x"] + shot["momx"], shot["y"] + shot["momy"], 1, launch.flags, relink=False)
            if movement["accepted"]:
                shot["z"] += shot["momz"]
            else:
                require(movement["reason"] == "solid actor" and movement["blocker"] == stage.player["id"],
                        "Projectile needs a different impact branch")
                player_state = route.one(rows, "FS_PLAYER", "tick-before", stage.player["id"])
                require(player_state[16:18] == (stage.inventory["health"], stage.inventory["armorpoints"]),
                        "Projectile damage does not consume the carried health and armor")
                target = actor(rows, "callback-after", stage.player["id"])
                require(all(target[key] == actors[stage.player["id"]][key] for key in XYZ),
                        "Damage target differs from the ordered collision world")
                impact = hit_player(launch, rng, shot, target, stage.inventory, player_state[22])
                entries.append((stage.player["id"], impact["actor"]["state"]))
                shot.update(dict.fromkeys(MOMENTUM, 0))
                death = launch.source.state_ids[launch.info["deathstate"]]
                require(enter_state(shot, launch.source, death) == "NULL", "Projectile explosion has an unhandled action")
                entries.append((shot["id"], death))
                shot["tics"] = max(1, shot["tics"] - (rng.request("pr_explode") & 3))
                shot["flags"] &= ~launch.flags["MF_MISSILE"]
        require(shot["flags"] & launch.flags["MF_NOGRAVITY"] and shot["floorz"] < shot["z"]
                and shot["z"] + shot["height"] <= shot["ceilingz"], "Projectile needs a vertical collision branch")
        shot["tics"] -= 1
        if not shot["tics"]:
            state = launch.source.state(shot["state"])[-1]
            require(enter_state(shot, launch.source, state) == "NULL", "Projectile needs a state action")
            entries.append((shot["id"], state))
        direct_rng = rng.requests[own_draws:]
        replay_requests(rng, rows[stop:])
        after = shot.copy()
        after.pop("snext")
        frames.append({"display": display, "before": before, "after": after,
                       "move": movement, "impact": impact, "state_entries": entries, "projectile_rng": direct_rng,
                       "all_rng": rng.requests.copy(), "rng_after": {**rng.state, "seed": rng.state["seed"].copy()}})
    return {"launch_draws": first_draws, "launch_rng_after": first_rng, "frames": frames}


def compare_flight(flight, reference, rng_expected):
    require((flight["launch_draws"], flight["launch_rng_after"]) == rng_expected[DISPLAY],
            "Launch display RNG egress differs")
    for frame in flight["frames"]:
        display = frame["display"]
        rows = reference[display]
        who = frame["before"]["id"]
        observed = callback(rows, who)
        for point, result in (("callback-before", frame["before"]), ("callback-after", frame["after"])):
            native = actor(rows, point, who)
            differences = {key: (val, native[key]) for key, val in result.items() if val != native[key]}
            require(not differences, f"Projectile {point} differs at {display}: {differences}")
        if frame["move"]:
            check_move(observed, frame["move"])
        else:
            require(not route.rows(observed, "TT_MOVE", "before"), f"Unexpected projectile move at {display}")
        require(frame["state_entries"] == [route.values(row[1:]) for row in observed if row[0] == "TT_ENTER_STATE"],
                f"Projectile state entries differ at {display}")
        draws, rng_after = rng_expected[display]
        require(frame["projectile_rng"] == callback_draws(rows, draws, who) and frame["all_rng"] == draws
                and frame["rng_after"] == rng_after, f"Projectile RNG carry differs at {display}")
        if (impact := frame["impact"]) is not None:
            player = route.one(rows, "FS_PLAYER", "tick-after", 1)
            expected = actor(rows, "tick-after", 1)
            require((impact["health"], impact["armorpoints"], impact["damagecount"]) == (player[16], player[17], player[22])
                    and all(expected[key] == value for key, value in impact["actor"].items()),
                    f"Projectile damage effects differ at {display}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--study", type=Path, required=True)
    cli.add_argument("--trace", type=Path, required=True)
    cli.add_argument("--carry", type=Path, required=True)
    cli.add_argument("--ingress-trace", type=Path)
    cli.add_argument("--ingress-sha256")
    cli.add_argument("--rng-ingress", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--flight-output", type=Path)
    args = cli.parse_args()
    sys.addaudithook(cpu_only)
    native = json.loads(route.FIXTURE.read_bytes())
    reference_pin = native["continuous_capture"]["logs"]["trace"]["sha256"]
    demo = native["demo1"]
    commands = dict(enumerate(demo["command_packets_hex"], demo["first_display"]))
    carry_raw = args.carry.read_bytes()
    require(digest(carry_raw) == CARRY_SHA256, "The qualified player and lift carry differs")
    require(bool(args.ingress_trace) == bool(args.ingress_sha256), "Supply both the ingress trace and its SHA-256")
    ingress_pin = args.ingress_sha256 or reference_pin
    last = LAST if args.flight_output else DISPLAY
    next_id, ingress = route.trace_window(args.ingress_trace or args.trace, ingress_pin, route.FIRST, last,
                                           extra_tags=TRACE_TAGS)
    native_rng = rng_entry(ingress[DISPLAY])
    rng_raw = args.rng_ingress.read_bytes() if args.rng_ingress else None
    rng = native_rng
    if rng_raw is not None:
        require(args.ingress_trace is not None and digest(rng_raw) == RNG_CUT_SHA256,
                "Expected the accepted-anchor RNG cut from the independent source replay")
        cut = json.loads(rng_raw)
        source = actor(ingress[DISPLAY], "tick-before", ATTACKER)
        source["touching_sectors"] = list(source["touching_sectors"])
        recorded = cut["tick_before"]["actors"][str(ATTACKER)]
        require(cut["display"] == DISPLAY and all(recorded[key] == val for key, val in source.items()),
                "The accepted RNG cut does not bind the source actor ingress")
        rng = cut["tick_before"]["rng"].copy()
        rng["seed"] = rng.pop("seeds")
        require(all(rng[key] == native_rng[key] for key in ("rndindex", "prndindex")),
                "The accepted RNG indices differ from source replay")
    stage, launch, journal = replay(args.study, json.loads(carry_raw), ingress, next_id, commands, rng)
    flight = fly(stage, launch, ingress) if args.flight_output else None
    _, reference = route.trace_window(args.trace, reference_pin, DISPLAY, last, extra_tags=TRACE_TAGS)
    rng_expected = expected_rng(launch.combat, reference, rng)
    compare(stage, launch, journal, reference[DISPLAY], rng_expected[DISPLAY][0])
    if flight is not None:
        compare_flight(flight, reference, rng_expected)
    output = {"schema": "e1m4-route-projectile-v1", "display": DISPLAY, "carry_sha256": CARRY_SHA256,
              "reference_trace_sha256": reference_pin, "ingress_trace_sha256": ingress_pin,
              "source": {"before": launch.source_before, "after": launch.source_after}, "target": launch.target,
              "allocation": {"id": launch.projectile["id"], "kind": "mobj",
                             "predecessor": stage.thinkers.links[launch.projectile["id"]][0]},
              "callback_before": launch.dispatch_before, "callback_after": launch.projectile,
              "spawn_move": launch.half_move, "dispatch_move": launch.full_move,
              "rng_requests": launch.rng.requests, "rng_after_attack": launch.rng.state,
              "journal_sha256": digest(encode(journal)), "native_comparison_exact": True, "stock_execution_verified": False}
    if rng_raw is not None:
        output["accepted_rng_cut_sha256"] = digest(rng_raw)
    save_exact(args.output, encode(output))
    if flight is not None:
        report = {"schema": "e1m4-route-projectile-flight-v1", "launch_sha256": digest(encode(output)),
                  "reference_trace_sha256": reference_pin, "ingress_trace_sha256": ingress_pin,
                  "external_inputs": "Nonprojectile callback actor records and RNG request classes, tick-before block heads and sector geometry",
                  "comparison_scope": "Projectile physical state, touched sectors, RNG carry and player impact effects",
                  "native_comparison_exact": True, "stock_execution_verified": False}
        save_exact(args.flight_output, encode(report | flight))


if __name__ == "__main__":
    main()
