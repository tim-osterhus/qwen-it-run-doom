"""Drive the existing shotgun packets at the E1M4 imp-facing player cut."""

from collections import Counter
from copy import deepcopy
from heapq import merge
from math import gcd

from runtime import combat_hitscan as hit, combat_noise, combat_weapon
from runtime.stock_session import require


UNIT = hit.UNIT
MASK32 = (1 << 32) - 1
INVENTORY_FIELDS = ("shells", "extralight")


def weapon_inventory(state, *, initial=None):
    """Read both carried weapon scalars, or bind one explicit legacy ingress."""
    player = state["player"]
    present = player.keys() & set(INVENTORY_FIELDS)
    require(not present or len(present) == len(INVENTORY_FIELDS), "Incomplete carried weapon inventory")
    inventory = {key: player[key] for key in INVENTORY_FIELDS} if present else initial
    require(inventory is not None and set(inventory) == set(INVENTORY_FIELDS)
            and all(type(inventory[key]) is int and 0 <= inventory[key] <= maximum
                    for key, maximum in zip(INVENTORY_FIELDS, (50, 2), strict=True)),
            "Shotgun inventory requires carried shell and light scalars")
    return inventory


def carry_inventory(state, inventory):
    """Preserve the stock weapon scalars in a typed player publication."""
    return state | {"player": state["player"] | weapon_inventory({"player": inventory})}


def weapon_cut(pre, command, source, lines, invoke, *, shells=None, extralight=None):
    """Publish the psprite terminal after player motion and before mobj dispatch."""
    initial = None if shells is None and extralight is None else {"shells": shells, "extralight": extralight}
    inventory = weapon_inventory(pre, initial=initial)
    require(initial is None or initial == inventory, "Explicit weapon inventory differs from the carried scalars")
    operands = combat_weapon.carried_operands(pre, command, **inventory)
    terminal = invoke("weapon", operands)
    require(not terminal["fault"], "Player psprites left the admitted shotgun phase")
    cut = deepcopy(pre)
    visits = []
    if terminal["noise_alert"]:
        cut, visits = combat_noise.apply_noise(cut, lines)
    actor = cut["thinkers"]["1"]["state"]
    state = terminal["actor_state"]
    sprite, frame = source.state(state)[:2]
    actor.update(state=state, tics=terminal["actor_tics"], sprite=sprite, frame=frame)
    player = cut["player"]
    player.update({key: terminal[key] for key in ("attackdown", "weapon_state", "weapon_tics", "flash_tics")},
                  flash_state=terminal["flash_state_plus_1"] - 1)
    if terminal["ready_bob"]:
        fine = (128 * cut["boundary"]["leveltime"]) & 8191
        player.update(weapon_x=UNIT + (player["bob"] * source.sine[fine + 2048] >> 16),
                      weapon_y=32 * UNIT + (player["bob"] * source.sine[fine & 4095] >> 16))
    player.update(flash_x=player["weapon_x"], flash_y=player["weapon_y"])
    if "shells" in player:
        player.update({key: terminal[key] for key in INVENTORY_FIELDS})
    return cut, terminal, visits


def neutral_cooldown(player, source, inventory):
    """Advance the source shotgun recoil frames after the stock flash has cleared."""
    state = player["weapon_state"]
    require(state in range(source.state_ids["S_SGUN2"], source.state_ids["S_SGUN7"] + 1)
            and player["weapon_tics"] > 0 and player["readyweapon"] == 2 and player["pendingweapon"] == 10
            and player["attackdown"] == 1 and player["flash_state"] == -1 and player["flash_tics"] == 0
            and inventory["extralight"] == 0, "Shotgun cooldown needs the neutral unlit path")
    tics = player["weapon_tics"] - 1
    events = []
    if not tics:
        state = source.state(state)[-1]
        _, _, tics, action, _ = source.state(state)
        require(tics > 0 and action == "NULL", "Shotgun cooldown needs a separate refire callback")
        events.append(["B4_PSPRITE_ENTRY", 1, 0, state])
    player.update(weapon_state=state, weapon_tics=tics)
    return events


def native_birth_aliases(pre, rows, identities, prior=None):
    """Bind observer IDs to the live allocation and first-dispatch order."""
    aliases = {} if prior is None else prior.copy()
    first = pre["next_thinker_id"]
    require(list(identities) == list(range(first, first + len(identities))) and not aliases.keys() & set(identities),
            "Native aliasing needs newly allocated thinker IDs in live order")
    existing = {aliases.get(int(key), int(key)) for key in pre["thinkers"]}
    discovered = [int(row[2]) for row in rows if row[:2] == ["FS_CALL", "before"] and int(row[2]) not in existing]
    require(len(discovered) == len(set(discovered)) == len(identities), "Native observer saw a different birth count or order")
    aliases.update(zip(identities, discovered, strict=True))
    require(len(aliases) == len(set(aliases.values())), "Native aliases overlap another allocation")
    return aliases


def native_journal(ticker, aliases):
    """Translate external observer IDs while retaining the committed stock journal."""
    if not aliases:
        return ticker

    def translate(identity):
        return aliases.get(identity, identity)

    trace = ticker["trace"].copy()
    for key in ("dispatch_order", "state_entries"):
        trace[key] = [[translate(who), term] for who, term in trace[key]]
    callbacks = [call | {"actor": translate(call["actor"])} for call in ticker["callbacks"]]
    projected = ticker | {"trace": trace, "callbacks": callbacks}
    if "late_effects" in ticker:
        projected["late_effects"] = [{key: translate(value) if key in ("id", "sector_prev", "sector_next") else value
                                        for key, value in event.items()} for event in ticker["late_effects"]]
    if "spos_attacks" in ticker:
        projected["spos_attacks"] = [attack | {"puff_ids": [translate(who) for who in attack["puff_ids"]]}
                                     for attack in ticker["spos_attacks"]]
    for key in ("puff_lifecycle", "late_lifecycle"):
        if key in ticker:
            projected[key] = [event | {field: translate(event[field]) for field in
                                      ("id", "prev", "next", "sector_prev", "sector_next") if field in event}
                              for event in ticker[key]]
    return projected


def compare_discharge(rows, weapon_cut, discharge_cut, journal, *, prior_aliases=None):
    """Compare the late player discharge, including source allocation and RNG order."""
    from runtime import combat_route_carry as carry, combat_route_projectile as source
    from runtime.combat_discharge_world import translated_actor, verify_seed_journal

    commands = {"FP_AIM", "FP_PELLET", "FP_THING", "FP_HEALTH"}
    require(journal["events"] == [[row[0], *map(int, row[1:])] for row in rows if row[0] in commands],
            "Native aim, ordered pellet impacts or imp health differ")
    start, stop = (next(i for i, row in enumerate(rows) if row[:2] == ["FP_PLAYER", point]) for point in ("before", "after"))
    phase = rows[start:stop]
    observed_draws = [list(map(int, row[1:4] + row[-1:])) for row in phase if row[0] == "FS_RAND"]
    draws = journal["rng_requests"]
    require([[*row[:3], row[-1]] for row in draws] == observed_draws, "Native pellet RNG requests differ")
    verify_seed_journal(weapon_cut["rng"], discharge_cut["rng"], draws)
    require(tuple([discharge_cut["validcount"], *discharge_cut["line_stamps"]]) == carry.one(rows, "LF_STAMPS", "actor1-after"),
            "Native line stamp publication differs during the discharge")
    map_fields = ("actor", "x", "y", "flags", "top", "bottom", "left", "right", "floorz", "ceilingz", "dropoffz",
                  "floatok", "felldown", "floorline", "ceilingline", "blockline", "numspechit", "sector_list_active")
    scratch = discharge_cut["scratch"]["map"]
    require(tuple(scratch[key] for key in map_fields) == carry.one(rows, "LF_MAP", "actor1-after"),
            "Native discharge map scratch differs")
    aliases = native_birth_aliases(weapon_cut, rows, journal["blood_ids"], prior_aliases)

    def translate(identity):
        return aliases.get(identity, identity)

    entries = [list(map(int, row[1:])) for row in phase if row[0] == "TT_ENTER_STATE" and row[1] != "1"]
    require(entries == [[translate(who), state] for who, state in journal["ordered_state_entries"]],
            "Native blood, pain or death state entries differ")
    links = carry.thinker_links(rows, "tick-after")
    imp, = journal["hit_ids"]
    predecessor = weapon_cut["sentinel"]["prev"]
    for who in (1, imp, predecessor, *journal["blood_ids"]):
        record = discharge_cut["thinkers"][str(who)]
        require((translate(record["prev"]), translate(record["next"]), record["references"]) == links[translate(who)],
                "Native shot thinker links or references differ")
    for who in (imp, *journal["blood_ids"]):
        actor = translated_actor(discharge_cut["thinkers"][str(who)]["state"], translate)
        observed = source.actor(rows, "callback-before", translate(who))
        actor["touching_sectors"] = tuple(actor["touching_sectors"])
        if who != imp and actor["snext"] != observed["snext"]:
            # The prior fireball runs before these births and relinks at the
            # sector head, exposing its old successor under the first blood.
            old_successor = actor["snext"]
            fireball = source.actor(rows, "callback-before", old_successor)
            moved = source.actor(rows, "callback-after", old_successor)
            require(fireball["type"] == 31 and fireball["sector"] == moved["sector"] == actor["sector"]
                    and (fireball["x"], fireball["y"]) != (moved["x"], moved["y"]),
                    "Native blood sector successor did not admit the preceding fireball relink")
            actor["snext"] = fireball["snext"]
        require(all(actor[key] == value for key, value in observed.items()), f"Native actor {who} differs at the discharge cut")
    require(discharge_cut["next_thinker_id"] == weapon_cut["next_thinker_id"] + len(journal["blood_ids"]),
            "Late shotgun allocation cursor differs from the blood births")
    return {"aliases": aliases, "blood_ids": journal["blood_ids"], "rng_draws": len(draws), "imp": imp,
            "validcount": discharge_cut["validcount"]}


def packet_world(combat, invoke):
    """Use retained intersection packets along the source's steep block walk."""
    from runtime import combat_intercept_order_stock as order
    from runtime import combat_ray_fraction_stock as fraction, combat_ray_stock as ray
    from runtime.combat_discharge_world import linked_world

    memo = {}

    def geometry(name, words):
        key = name, tuple(words.items())
        if key not in memo:
            memo[key] = invoke(name, words)
        return memo[key]

    def intersect(cast, segments):
        roots = []
        for words, batch in ray.batches(cast, segments):
            roots.extend(ray.results(geometry("ray", words), len(batch)))
        output, crossings = [-1] * len(roots), []
        for index, (_, _, crossed, denominator, numerator) in enumerate(roots):
            if not crossed:
                continue
            if not denominator:
                output[index] = 0
            elif abs(numerator) <= abs(denominator):
                divisor = gcd(numerator, denominator)
                crossings.append((index, (numerator // divisor, denominator // divisor)))
            else:
                require((numerator ^ denominator) < 0 or
                        (abs(numerator) - abs(denominator)) * UNIT >= abs(denominator),
                        "Imp-facing ray needs a wider FixedDiv domain")
        for offset in range(0, len(crossings), fraction.BATCH):
            group = crossings[offset:offset + fraction.BATCH]
            row = geometry("fraction", fraction.entries([pair for _, pair in group]))
            for (index, _), value in zip(group, fraction.fractions(row, len(group)), strict=True):
                output[index] = value
        return output

    def ordered(_, candidates):
        near = [row for row in candidates if row[0] <= UNIT]
        chunks = [order.ordered(near[i:i + order.SEATS], lambda words: invoke("order", words))
                  for i in range(0, len(near), order.SEATS)]
        return list(merge(*chunks, key=lambda row: row[0]))

    return ray.trace_world(linked_world(combat), intersect, order=ordered)


def discharge(pre, graph, invoke, *, world_factory=None):
    """Run the live seven-pellet discharge and publish a fresh typed thinker cut."""
    from runtime import combat_route_defeat as defeat, combat_route_projectile as projectile
    from runtime.combat_discharge_world import MOBJ_REFERENCES, scatter_puffs, stamp_hash

    require(pre["boundary"]["compatibility_level"] == 3 and not pre["boundary"]["demo_insurance"],
            "Imp-facing shotgun requires compatibility 3 without demo insurance")
    source, combat = graph.source, graph.combat
    archive = combat["PINS"] / "prboom-plus-source.tgz"
    metadata, flags = projectile.profiles(archive, ("MT_BLOOD",))
    profile = metadata["MT_BLOOD"]
    require(profile["flags"] & flags["MF_NOBLOCKMAP"] and int(source.troop["mass"]) == 100,
            "Imp-facing damage requires the admitted thrust and blood profiles")
    world = (world_factory or packet_world(combat, invoke))(pre)
    player = world.player
    bank = hit.GAME_BANK
    def emit(words):
        return invoke("hit", graph.inputs(words))

    class PacketRNG(combat["VanillaRNG"]):
        def request(self, name):
            old = self.state["seed"][bank]
            index = self.state["rndindex"]
            packet = emit({"rng_index": index, **hit.limbs("rng_seed", old)})
            value = super().request(name)
            require((packet["rng_index"], hit.word(packet, "rng_seed"), packet["rng_draw"]) ==
                    (self.state["rndindex"], self.state["seed"][bank], value), "Shotgun RNG terminal differs from source")
            return packet["rng_draw"]

    rng = PacketRNG(source, pre["rng"] | {"seed": pre["rng"]["seeds"]}, insurance=False)
    cut = deepcopy(pre)
    angle = player["angle"]
    aim_distance, distance = 1024 * UNIT, 2048 * UNIT
    target, slope = graph.aim(world, emit, angle, aim_distance)
    require(target and world.actors[target]["type"] == source.troop_type, "Shotgun aim needs a different target branch")
    imp = world.actors[target]
    events = [["FP_AIM", angle, aim_distance, target, slope]]
    blood, entries, ordered_entries = [], [], []
    fine = graph.angles.point(imp["x"] - player["x"], imp["y"] - player["y"]) >> 19
    coefficient = (source.sine[fine + 2048] << 13, source.sine[fine] << 13, 0)
    for _ in range(7):
        value, left, right = (rng.request(name) for name in ("pr_gunshot", "pr_misfire", "pr_misfire"))
        pellet = emit({"gun_byte": value, "misfire1": left, "misfire2": right,
                       "angle2": (angle >> 16) & 255, "angle3": angle >> 24})
        yaw = (angle & 65535) | pellet["angle2_out"] << 16 | pellet["angle3_out"] << 24
        damage = pellet["damage"]
        impact = graph.impact(world, emit, yaw, distance, slope)
        require(impact is not None and impact[:2] == ("thing", target), "Shotgun requires a different pellet impact branch")
        _, _, frac, point = impact
        events.extend((["FP_PELLET", yaw, distance, slope, damage], ["FP_THING", target, frac, *point, imp["health"]]))
        birth = defeat.spawn_blood(world, source, profile, rng, point, damage)
        first, second, look, duration = [request[-1] for request in rng.requests[-4:]]
        jitter = emit(hit.coordinates(point) | {"puff": 1, "jitter1": first, "jitter2": second,
                                                "look_byte": look, "duration": duration})
        require((*hit.projected(jitter), jitter["lastlook"]) == tuple(birth[key] for key in ("x", "y", "z", "lastlook")),
                "Blood jitter terminal differs from source")
        birth.update(seestate=source.state_ids["S_NULL"], touching_sectors=list(birth["touching_sectors"]))
        blood.append(birth)
        if damage <= 12:
            ordered_entries.append([pre["next_thinker_id"] + len(blood) - 1, birth["state"]])
        require(0 < imp["health"] < 128, "Imp health leaves the retained damage codec")
        damage_row = emit(hit.coordinates((imp["momx"], imp["momy"], 0), coefficient) | hit.limbs("factor", damage, 3)
                          | {"health_bias": imp["health"] + 128, "damage_in": damage, "is_hit": 1})
        entered = defeat.damage_imp(imp, player, damage, source, combat["fixed_mul"], flags, graph.angles, rng)
        px, py, _ = hit.projected(damage_row)
        hp = damage_row["health_out"] - 128
        require((px, py, hp, damage_row["killed"]) == (imp["momx"], imp["momy"], imp["health"], int(hp <= 0)),
                "Imp damage or thrust terminal differs from source")
        imp.update(momx=px, momy=py, health=hp)
        if entered is not None:
            entries.append(["TT_ENTER_STATE", target, entered])
            ordered_entries.append([target, entered])
        events.append(["FP_HEALTH", target, hp])

    thinkers = cut["thinkers"]
    old = pre["thinkers"][str(target)]["state"]
    references = Counter(imp[key] for key in MOBJ_REFERENCES)
    references.subtract(old[key] for key in MOBJ_REFERENCES)
    for identity, delta in references.items():
        if identity and delta:
            thinkers[str(identity)]["references"] += delta
    thinkers[str(target)]["state"] = imp
    ids = scatter_puffs(cut, blood)
    cut.update(validcount=world.validcount, line_stamps=world.stamps.copy(),
               rng={"rndindex": rng.state["rndindex"], "prndindex": rng.state["prndindex"], "seeds": rng.state["seed"].copy()})
    cut["scratch"]["line_stamps_sha256_i32le"] = stamp_hash(cut["line_stamps"])
    scratch = cut["scratch"]["map"]
    if not scratch["actor"]:
        x, y, radius = (blood[-1][key] for key in ("x", "y", "radius"))
        scratch.update(top=y + radius, bottom=y - radius, left=x - radius, right=x + radius)
    return cut, {"events": events, "state_entries": entries, "rng_requests": rng.requests,
                 "ordered_state_entries": ordered_entries, "blood_ids": ids, "hit_ids": [target], "paths": world.paths}


def blood_z(actor, invoke=None):
    """Publish in-air blood Z and gravity at the ordinary P_ZMovement seam."""
    from runtime.combat_route_projectile_live import advance

    require(actor["type"] == 38 and actor["flags"] == 16 and not (actor["momx"] or actor["momy"]),
            "Blood movement needs the vertical-only branch")
    z = advance(actor, invoke)["z"]
    if z <= actor["floorz"]:
        require(actor["momz"] <= 0, "Blood starts below the admitted floor")
        return {"z": actor["floorz"], "momz": 0}
    require(z + actor["height"] <= actor["ceilingz"], "Blood vertical movement needs a ceiling clip")
    return {"z": z, "momz": actor["momz"] - UNIT if actor["momz"] else -2 * UNIT}


def corpse_action(actor, action, source, rng=None):
    """Dispatch the imp's source death scream or loss of solidity."""
    require(actor["type"] == source.troop_type and actor["health"] <= 0 and actor["flags"] & (1 << 20)
            and source.state(actor["state"])[3] == action, "Imp aftermath needs an entered corpse action")
    if action == "A_Scream":
        require(source.troop["deathsound"] == "sfx_bgdth1" and rng is not None, "Imp death has a different scream branch")
        rng.request("pr_scream")
    else:
        require(action == "A_Fall", "Imp aftermath has an unsupported action")
        actor["flags"] &= ~(1 << 1)


def damage_face(old_status, face, player, direction):
    """Evaluate the pinned PrBoom+ light monster damage status-face branch."""
    require(0 < player["damagecount"] <= 20 and 0 < player["health"] <= old_status["oldhealth"] <= player["health"] + 20
            and face["priority"] < 8 and not player["bonuscount"] and not player["cheats"] and not any(player["powers"]),
            "Status face needs the admitted direction and light-damage branch")
    angle, attacker = direction
    difference = abs(attacker - angle)
    right = difference > 1 << 31 if attacker > angle else difference <= 1 << 31
    facial_tilt = 7 if difference < 1 << 29 else 3 if right else 4
    index = 8 * ((100 - min(player["health"], 100)) * 5 // 101) + facial_tilt
    return {"priority": 7, "last": face["last_attackdown"] + 1, "count": 34, "index": index}


def corpse_xy(live, actor, source, lumps, chase, invoke=None):
    """Publish the grounded imp corpse's admitted move and source relinks."""
    from runtime import combat_collision_stock as collision

    require(actor["type"] == source.troop_type and actor["flags"] & (1 << 20) and actor["health"] <= 0
            and actor["z"] == actor["floorz"] == actor["dropoffz"] and not actor["momz"],
            "Imp corpse movement needs the grounded dead actor")
    require(all(abs(actor[key]) <= 15 * UNIT for key in ("momx", "momy"))
            and max(abs(actor[key]) for key in ("momx", "momy")) >= 4096,
            "Imp corpse movement needs the unsplit friction branch")
    before = actor.copy()
    actors = chase.actors_from(live)
    terrain = chase.read_world(live, lumps, actors)
    motion = collision.barrel_motion(actor, invoke) if invoke else None
    x, y = (motion[axis] if motion else actor[axis] + actor["mom" + axis] for axis in "xy")
    trial = {"x": x, "y": y}
    accepted = terrain.position(actor, x, y, trial)
    require(not trial["contacts"] or all(not terrain.lines[line][5] for line in trial["contacts"]),
            "Imp corpse movement reached a special linedef")
    trial["accepted"] = int(accepted)
    chase.stamp_attempts(live, actor, [trial], terrain)
    if not accepted:
        require(trial["reason"] == "step up" and actor == before, "Imp corpse needs a different rejected movement branch")
        actor.update(momx=0, momy=0, intflags=(actor["intflags"] | 2) & ~1, gear=0)
        return trial
    require(trial["floorz"] == actor["z"], "Imp corpse needs a different accepted floor")
    actor.update(x=x, y=y, **{key: trial[key] for key in ("subsector", "floorz", "ceilingz", "dropoffz")})
    chase.relink(live, actors, actor, before, terrain, trial)
    for key in ("momx", "momy"):
        actor[key] = motion[key] if motion else chase.probe.fixed_mul(actor[key], actor["friction"])
    actor["friction"] = source.friction
    return trial
