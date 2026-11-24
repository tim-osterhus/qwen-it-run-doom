"""Produce the first E1M4 imp projectile from the live typed callback world."""

from functools import partial
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

from runtime import combat_collision_stock as collision, combat_route_carry as carry
from runtime import combat_route_east_actor as east
from runtime.combat_hitscan import limbs, word
from runtime.stock_session import require


PORT = "projectile_step"
STAGES = collision.MOVE_STAGES
XYZ = ("x", "y", "z")
FIELDS = tuple(f"{axis}{index}" for axis in XYZ for index in range(4))
UNIT = carry.UNIT
FIRST = 1136
IMPACT = 1144


def kernel(stock):
    """Add the live signed position and motion words with exact byte carries."""
    circuit = collision.routes(stock, STAGES)
    inputs = []
    for axis in XYZ:
        for index, phase in enumerate(STAGES[:-1]):
            coordinate, delta = (f"{axis}{kind}{index}" for kind in ("c", "d"))
            target = f"{axis}{index}"
            inputs.extend((coordinate, delta))
            terms = {coordinate: 1, delta: 1}
            if index:
                terms[f"{axis}carry{index - 1}"] = 1
            circuit.linear(phase, terms, {target: 1})
            carry = {f"{axis}carry{index}": 1} if index < 3 else {}
            circuit.step(phase, terms, 256, {target: -256, **carry})
    circuit.seal(STAGES, inputs, FIELDS)
    return circuit


def parts(stock):
    return [(PORT, kernel(stock), ((PORT, STAGES, FIELDS),))]


def advance(actor, invoke=None, *, half=False):
    delta = {axis: actor["mom" + axis] >> half for axis in XYZ}
    if invoke is None:
        return {axis: actor[axis] + delta[axis] for axis in XYZ}
    words = {key: value for axis in XYZ for key, value in
             (limbs(axis + "c", actor[axis]) | limbs(axis + "d", delta[axis])).items()}
    terminal = invoke(PORT, words)
    return {axis: word(terminal, axis, signed=True) for axis in XYZ}


def births(before, after, journal):
    if not journal["attacks"]:
        return {}
    attack, = journal["attacks"]
    identity, originator = attack["id"], attack["originator"]
    key = str(identity)
    record = after["thinkers"][key]
    predecessor = before["sentinel"]["prev"]
    require(identity == before["next_thinker_id"] and key not in before["thinkers"]
            and len(journal["xy"]) == len(journal["z"]) == 1
            and record["id"] == journal["xy"][0]["before"][0] == journal["z"][0]["id"] == identity
            and record["prev"] == predecessor and record["next"] == 0
            and after["thinkers"][str(predecessor)]["next"] == after["sentinel"]["prev"] == identity
            and record["state"]["target"] == originator
            and after["thinkers"][str(originator)]["references"] == before["thinkers"][str(originator)]["references"] + 1,
            "Projectile birth lost its ordered links, allocation, reference or same-tic movement")
    return {key: record}


def compare_journal(rows, journal):
    from runtime import combat_route_projectile as source_route

    for launch in journal["attacks"]:
        observed = source_route.callback(rows, launch["originator"])
        draws = [list(map(int, row[1:4] + row[-1:])) for row in observed if row[0] == "FS_RAND"]
        require(draws == launch["rng_events"], "Native imp attack RNG differs")
        source_route.check_move(observed, launch["half_move"])
    for trial in journal["xy"]:
        source_route.check_move(source_route.callback(rows, trial["before"][0]), trial)
    result = {"births": [launch["id"] for launch in journal["attacks"]],
              "xy_callbacks": len(journal["xy"]), "z_callbacks": len(journal["z"])}
    if impact := journal.get("impact"):
        trial = next(trial for trial in journal["xy"] if not trial["accepted"])
        identity = trial["before"][0]
        observed = source_route.callback(rows, identity)
        draws = [list(map(int, row[1:4] + row[-1:])) for row in observed if row[0] == "FS_RAND"]
        require(draws == impact["rng_events"], "Native fireball damage or explosion RNG differs")
        result["impact"] = {key: impact["effect"][key] for key in ("damage", "saved", "health", "armorpoints", "damagecount")}
        result["impact"]["actor"] = identity
    return result


class Projectile:
    def __init__(self, study, closure):
        from runtime import combat_route_projectile
        from runtime.combat_discharge_world import load_combat

        self.reference = combat_route_projectile
        self.combat = load_combat(study)
        self.source, self.lumps, _ = closure.source_inputs()
        archive = self.combat["PINS"] / "prboom-plus-source.tgz"
        profiles, self.flags = self.reference.profiles(archive)
        self.info = profiles["MT_TROOPSHOT"]
        self.player_info = profiles["MT_PLAYER"]
        self.angles = self.combat["ANGLES"](archive, self.combat["Counter"]())
        self.chase = import_module("chase_callback")
        self.bearing = partial(east.source_bearing, self.angles)
        self.stock = closure.base.STOCK

    def parts(self):
        return parts(self.stock)

    def terrain(self, live):
        return self.chase.read_world(live, self.lumps, self.chase.actors_from(live))

    def birth_stamps(self, live, shot, terrain):
        live["validcount"] += 1
        count = live["validcount"]
        radius = shot["radius"]
        for bx, by in terrain.cells(shot["x"], shot["y"], radius):
            index = terrain.blockmap[4 + by * terrain.width + bx]
            end = terrain.blockmap.index(65535, index)
            for line in terrain.blockmap[index:end]:
                live["line_stamps"][line] = count
        self.reference.update_touching(terrain, shot)
        shot["touching_sectors"] = list(shot["touching_sectors"])

    def attack(self, live, actor, rng, invoke=None, *, bearing=None):
        """Consume an already entered A_TroopAttack and append the live fireball."""
        from runtime.combat_discharge_world import scatter_puffs

        source_route = self.reference
        target = east.target_for(live, actor)
        if target is None:
            return None
        source, flags, info = self.source, self.flags, self.info
        require(source.state(actor["state"])[3] == "A_TroopAttack" and actor["type"] == source.troop_type
                and target["type"] == self.player_info["type"]
                and live["boundary"]["compatibility_level"] == 3 and not live["boundary"]["demo_insurance"],
                "Projectile launch needs the entered Doom-compatible imp attack")
        bearing = self.bearing if bearing is None else bearing
        east.face_target(live, actor, bearing, rng)
        x, y, z = actor["x"], actor["y"], actor["z"] + 32 * UNIT
        distance = self.chase.probe.approx_distance(target["x"] - x, target["y"] - y)
        require(distance >= 44 * UNIT + source.player_info_radius, "Imp target needs the melee attack branch")
        terrain = self.terrain(live)
        leaf = terrain.locate(x, y)
        sector = terrain.leaf_sectors[leaf]
        floor, ceiling = terrain.sectors[sector]
        shot = dict.fromkeys((*source_route.ACTOR_FIELDS, *source_route.EXTRA_FIELDS), 0)
        shot.update(type=info["type"], x=x, y=y, z=z, prev_x=x, prev_y=y, prev_z=z,
                    floorz=floor, dropoffz=floor, ceilingz=ceiling, subsector=leaf, sector=sector,
                    radius=info["radius"], height=info["height"], health=info["spawnhealth"], flags=info["flags"],
                    reactiontime=info["reactiontime"], lastlook=rng.request("pr_lastlook") % 4,
                    friction=source.friction, target=actor["id"], touching_sectors=(), seestate=source.state_ids["S_NULL"])
        require(shot["flags"] & flags["MF_NOBLOCKMAP"], "Fireball needs a blockmap insertion")
        require(source_route.enter_state(shot, source, source.state_ids[info["spawnstate"]]) == "NULL",
                "Unexpected imp missile spawn action")
        self.birth_stamps(live, shot, terrain)
        identity, = scatter_puffs(live, (shot,))
        shot = live["thinkers"][str(identity)]["state"]
        live["thinkers"][str(actor["id"])]["references"] += 1
        angle = bearing(actor, target)
        if target["flags"] & east.MF_SHADOW:
            left = rng.request("pr_shadow")
            angle = (angle + ((left - rng.request("pr_shadow")) << 20)) & east.MASK32
        fine = angle >> 19
        speed = info["speed"]
        mul = self.combat["fixed_mul"]
        shot.update(angle=angle, momx=mul(speed, source.sine[fine + 2048]), momy=mul(speed, source.sine[fine]),
                    momz=self.combat["trunc_div"](target["z"] - actor["z"], max(1, distance // speed)))
        shot["tics"] = max(1, shot["tics"] - (rng.request("pr_missile") & 3))
        half = advance(shot, invoke, half=True)
        shot["z"] = half["z"]
        trial = self.try_xy(live, shot, terrain, half["x"], half["y"], 0, invoke)
        require(trial["accepted"], "Imp fireball collided during its spawn half-step")
        return {"id": identity, "originator": actor["id"], "target": target["id"], "distance": distance,
                "half_move": trial, "birth": shot.copy()}

    def try_xy(self, live, shot, terrain, x, y, dropoff, invoke):
        require(shot["type"] == self.info["type"] and shot["flags"] & self.flags["MF_MISSILE"],
                "Projectile XY needs the live flying fireball")
        before = shot.copy()
        stage = SimpleNamespace(world=terrain, probe=vars(self.chase.probe))
        numeric = collision.position(lambda name, words: list(invoke(name, words).values()), self.chase.probe) if invoke else None
        if numeric is None:
            accepted, trial = self.reference.position(stage, shot, x, y, self.flags)
        else:
            with patch.object(terrain, "position", partial(numeric, terrain)):
                accepted, trial = self.reference.position(stage, shot, x, y, self.flags)
        trial.update(x=x, y=y)
        self.chase.stamp_attempts(live, shot, [trial], terrain)
        if accepted:
            chain = carry.sector_chains(self.chase.actors_from(live))
            old = chain[before["sector"]]
            index = old.index(shot)
            if index:
                old[index - 1]["snext"] = before["snext"]
            old.remove(shot)
            after = chain.get(trial["sector"], ())
            shot.update(x=x, y=y, **{key: trial[key] for key in (*carry.HEIGHTS, "subsector", "sector")},
                        snext=after[0]["id"] if after else 0)
            self.reference.update_touching(terrain, shot)
            shot["touching_sectors"] = list(shot["touching_sectors"])
        return {"before": (shot["id"], shot["movedir"], x, y, dropoff), "accepted": int(accepted),
                "things": trial["things"], "lines": trial["lines"], "floatok": int(trial["floatok"]),
                "heights": tuple(trial[key] for key in carry.HEIGHTS), "reason": trial["reason"],
                "blocker": trial.get("blocker"), "contact_lines": trial["contacts"]}

    def xy(self, live, shot, invoke=None):
        require(any(shot["mom" + axis] for axis in "xy") and
                all(abs(shot["mom" + axis]) <= 15 * UNIT for axis in "xy"), "Imp fireball needs unsplit XY movement")
        trial = advance(shot, invoke)
        return self.try_xy(live, shot, self.terrain(live), trial["x"], trial["y"], 1, invoke)

    def z(self, shot, invoke=None):
        require(shot["type"] == self.info["type"] and shot["flags"] & self.flags["MF_NOGRAVITY"],
                "Projectile Z needs the no-gravity fireball")
        z = advance(shot, invoke)["z"]
        require(shot["floorz"] < z and z + shot["height"] < shot["ceilingz"], "Imp fireball needs a plane impact branch")
        return {"z": z}

    def impact(self, live, shot, trial, rng):
        """Apply the live player collision and explosion before the thinker resumes Z."""
        require(not trial["accepted"] and trial["reason"] == "solid actor" and trial["blocker"] == live["player"]["id"],
                "Projectile impact needs a separate nonplayer or wall branch")
        player = live["player"]
        target = live["thinkers"][str(player["id"])]["state"]
        require(player["health"] == target["health"] and player["armortype"] in (0, 1, 2),
                "Projectile impact needs current player health and armor type")
        source_route = self.reference
        # P_PlayerThink has already decremented the damage counter. The
        # source helper for the older flight fixture takes its pre-player value.
        damage = source_route.hit_player(self, rng, shot, target, player, player["damagecount"] + 1)
        player.update({key: damage[key] for key in ("health", "armorpoints", "damagecount")})
        player.update({key: target[key] for key in source_route.MOMENTUM})
        if player["armorpoints"] == 0:
            player["armortype"] = 0
        shot.update(dict.fromkeys(source_route.MOMENTUM, 0))
        death = self.source.state_ids[self.info["deathstate"]]
        require(source_route.enter_state(shot, self.source, death) == "NULL", "Projectile explosion needs a state action")
        shot["tics"] = max(1, shot["tics"] - (rng.request("pr_explode") & 3))
        shot["flags"] &= ~self.flags["MF_MISSILE"]
        return damage | {"originator": shot["target"], "state_entries": [[player["id"], target["state"]], [shot["id"], death]]}
