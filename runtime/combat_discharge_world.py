"""Publish the admitted E1M4 shotgun hitscan and its live thinker writes."""

from collections import Counter
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from importlib import import_module
import runpy
import struct
from unittest.mock import patch

from runtime import combat_attack_tic, combat_discharge_callbacks as callbacks, combat_weapon, navigation_native
from runtime import combat_collision_stock, combat_route_east_actor, combat_route_hud, combat_route_lift_live, combat_route_puffs
from runtime import combat_route_late_effects, combat_route_late_shot, combat_route_projectile_live
from runtime import combat_sight_stock
from runtime.stock_session import require


UNIT = 1 << 16
PUFF_RADIUS = 20 * UNIT
PUFF_FLAGS = (1 << 4) | (1 << 9) | (1 << 30)  # MF_NOBLOCKMAP, MF_NOGRAVITY, MF_TRANSLUCENT
MOBJ_REFERENCES = ("target", "tracer", "lastenemy")


def load_combat(study):
    combat = runpy.run_path(str(study / "freeplay-cpu/combat/combat.py"))
    combat["source"] = combat["Source"](combat["PINS"] / "prboom-plus-source.tgz")
    return combat


def stamp_hash(stamps):
    return sha256(struct.pack(f"<{len(stamps)}i", *stamps)).hexdigest()


def point_on_line(x, y, px, py, dx, dy):
    # P_BoxOnLineSide handles vertical/horizontal lines without this test.
    return ((y - py) * (dx >> 16) >> 16) >= ((dy >> 16) * (x - px) >> 16)


def box_crosses_line(x, y, radius, line):
    ax, ay, bx, by = line[:4]
    left, right, bottom, top = x - radius, x + radius, y - radius, y + radius
    if right <= min(ax, bx) or left >= max(ax, bx) or top <= min(ay, by) or bottom >= max(ay, by):
        return False
    dx, dy = bx - ax, by - ay
    if not dy:
        return (bottom > ay) != (top > ay)
    if not dx:
        return (left < ax) != (right < ax)
    low, high = (right, left) if (dx < 0) == (dy < 0) else (left, right)
    return point_on_line(low, bottom, ax, ay, dx, dy) != point_on_line(high, top, ax, ay, dx, dy)


def linked_world(combat):
    class ShotWorld(combat["ShotWorld"]):
        def spawn_puff(self, source, point, jitter, lastlook, duration):
            x, y, z = point
            _, _, tics, _, _ = source.state(source.state_ids["S_PUFF1"])
            self.publish_puff(source, x, y, z + (jitter << 10), lastlook % 4, max(1, tics - (duration & 3)))

        def publish_puff(self, source, x, y, z, lastlook, tics):
            # P_SpawnMobj puts puffs in the sector and thinker chains. The
            # MF_NOBLOCKMAP bit keeps them out of subsequent pellet traces.
            self.validcount += 1
            world = self.world
            subsector = world.locate(x, y)
            sector = world.leaf_sectors[subsector]
            floor, ceiling = world.sectors[sector]
            state = source.state_ids["S_PUFF1"]
            sprite, frame, _, _, _ = source.state(state)
            touched = {}
            for bx, by in world.cells(x, y, PUFF_RADIUS):
                offset = world.blockmap[4 + bx + by * world.width]
                while (line_id := world.blockmap[offset]) != 65535:
                    offset += 1
                    if self.stamps[line_id] == self.validcount:
                        continue
                    self.stamps[line_id] = self.validcount
                    line = world.lines[line_id]
                    if box_crosses_line(x, y, PUFF_RADIUS, line):
                        for contact in line[-2:]:
                            if contact is not None:
                                touched[contact] = None
            touched[sector] = None
            self.puffs.append(dict(
                type=combat["MT_PUFF"], x=x, y=y, z=z, angle=0, pitch=0, momx=0, momy=0, momz=UNIT,
                floorz=floor, ceilingz=ceiling, dropoffz=floor, radius=PUFF_RADIUS, height=16 * UNIT,
                subsector=subsector, sprite=sprite, frame=frame, state=state, flags=PUFF_FLAGS, tics=tics,
                intflags=0, health=1000, movedir=0, movecount=0, reactiontime=8 * (self.snapshot["config"]["gameskill"] != 4),
                threshold=0, target=0, tracer=0, lastenemy=0, prev_x=x, prev_y=y, prev_z=z, gear=0,
                strafecount=0, pursuecount=0, lastlook=lastlook, friction=source.friction, movefactor=0,
                validcount=0, sector=sector, bnext=0, touching_sectors=list(reversed(touched)),
                seestate=source.state_ids["S_NULL"],
            ))

    return ShotWorld


def scatter_puffs(state, puffs):
    thinkers, sentinel = (state[key] for key in ("thinkers", "sentinel"))
    actors = [r["state"] for r in thinkers.values() if r["kind"] == "mobj" and not r["state"]["flags"] & 8]
    following = {actor["snext"] for actor in actors}
    sector_heads = {actor["sector"]: actor["id"] for actor in actors if actor["id"] not in following}
    first_free = max(map(int, thinkers)) + 1
    next_id = state.get("next_thinker_id", first_free)
    require(next_id >= first_free, "Puff allocation cursor predates a live thinker")
    new_ids = []
    for identity, fields in enumerate(puffs, next_id):
        tail = sentinel["prev"]
        sector = fields["sector"]
        actor = fields | {"id": identity, "snext": sector_heads.get(sector, 0)}
        thinkers[str(identity)] = dict(id=identity, kind="mobj", prev=tail, next=0, references=0, state=actor)
        thinkers[str(tail)]["next"] = identity
        sentinel["prev"] = sector_heads[sector] = identity
        new_ids.append(identity)
    if "next_thinker_id" in state:
        state["next_thinker_id"] = next_id + len(new_ids)
    return new_ids


def spos_births(before, after, attacks):
    ids = [identity for attack in attacks for identity in attack["puff_ids"]]
    next_id = before["next_thinker_id"]
    require(ids == list(range(next_id, next_id + len(ids))) and after["next_thinker_id"] == next_id + len(ids),
            "Live hitscan allocation cursor or order differs")
    new = {str(identity): after["thinkers"][str(identity)] for identity in ids}
    require(before["thinkers"].keys().isdisjoint(new)
            and all(row["kind"] == "mobj" and row["state"]["type"] == 37 for row in new.values()),
            "Live hitscan birth did not allocate a new puff")
    return new


def apply_discharge(pre, combat, *, evaluate=None):
    """Scatter an ordered discharge into a fresh typed world before thinker 1."""
    require(pre["epoch"] == 1024 and pre["boundary"]["compatibility_level"] == 3
            and not pre["boundary"]["demo_insurance"], "Discharge world requires the admitted compatibility-3 cut")
    factory = linked_world(combat)
    if evaluate is None:
        discharge = combat["discharge"]
        with patch.dict(discharge.__globals__, {"ShotWorld": factory}):
            events, world, rng = discharge(pre, combat["source"])
    else:
        events, world, rng = evaluate(pre, factory)
    require(isinstance(world, factory), "Discharge evaluator did not publish linked puff operands")
    cut = deepcopy(pre)
    thinkers = cut["thinkers"]
    hit_ids = list(dict.fromkeys(event[1] for event in events if event[0] == "FP_HEALTH"))
    for identity in hit_ids:
        old = pre["thinkers"][str(identity)]["state"]
        actor = world.actors[identity]
        for field in MOBJ_REFERENCES:
            previous, current = old[field], actor[field]
            if previous != current:
                if previous:
                    thinkers[str(previous)]["references"] -= 1
                if current:
                    thinkers[str(current)]["references"] += 1
        thinkers[str(identity)]["state"] = deepcopy(actor)
    new_ids = scatter_puffs(cut, world.puffs)
    cut.update(validcount=world.validcount, line_stamps=world.stamps.copy(),
               rng={"seeds": rng.state["seed"].copy(), **{k: rng.state[k] for k in ("rndindex", "prndindex")}})
    cut["scratch"]["line_stamps_sha256_i32le"] = stamp_hash(cut["line_stamps"])
    scratch = cut["scratch"]["map"]
    if world.puffs and not scratch["actor"]:
        x, y = (world.puffs[-1][axis] for axis in "xy")
        scratch.update(top=y + PUFF_RADIUS, bottom=y - PUFF_RADIUS, left=x - PUFF_RADIUS, right=x + PUFF_RADIUS)
    deaths = [[event[1], world.actors[event[1]]["state"]] for event in events
              if event[0] == "FP_HEALTH" and event[2] <= 0]
    return cut, {"events": events, "path_cells": [list(cell) for path in world.paths for cell in path],
                 "puff_ids": new_ids, "hit_ids": hit_ids, "death_entries": deaths, "rng_after": cut["rng"],
                 "validcount": [pre["validcount"], cut["validcount"]]}


def puff_z(actor, invoke=None):
    require(actor["type"] == 37 and actor["flags"] == PUFF_FLAGS and actor["momz"] == UNIT,
            "Puff left the admitted vertical movement branch")
    if invoke is None:
        z = actor["z"] + actor["momz"]
    else:
        z = int.from_bytes(bytes(invoke("puff_z", callbacks.pack_puff_z(actor))), "little", signed=True)
    require(actor["floorz"] < z and z + actor["height"] <= actor["ceilingz"],
            "Puff crossed the admitted vertical clearance")
    return {"z": z}


def barrel_xy(world, actor, source, lumps, chase, invoke=None):
    require(actor["type"] == 30 and actor["z"] == actor["floorz"] == actor["dropoffz"]
            and actor["flags"] & (1 << 20) and not actor["momz"], "Barrel left the admitted corpse movement branch")
    require(all(-30 * UNIT <= actor[k] <= 15 * UNIT for k in ("momx", "momy"))
            and max(abs(actor[k]) for k in ("momx", "momy")) >= 4096, "Barrel momentum needs a separate XY branch")
    before = actor.copy()
    actors = chase.actors_from(world)
    terrain = chase.read_world(world, lumps, actors)
    motion = combat_collision_stock.barrel_motion(actor, invoke) if invoke is not None else None
    x, y = (motion[axis] if motion is not None else actor[axis] + actor["mom" + axis] for axis in "xy")
    trial = {"x": x, "y": y}
    require(terrain.position(actor, x, y, trial) and not trial["contacts"]
            and trial["floorz"] == actor["z"], "Barrel movement needs an unadmitted collision response")
    trial["reason"] = "accepted"
    chase.stamp_attempts(world, actor, [trial], terrain)
    actor.update(x=x, y=y, **{key: trial[key] for key in ("subsector", "floorz", "ceilingz", "dropoffz")})
    chase.relink(world, actors, actor, before, terrain, trial)
    for axis in ("momx", "momy"):
        actor[axis] = motion[axis] if motion is not None else chase.probe.fixed_mul(actor[axis], actor["friction"])
    actor["friction"] = source.friction


def sight_check(world, actor, target, ray, los_projection):
    require(all(world["sector_extra"][str(obj["sector"])]["heightsec"] == -1 for obj in (actor, target)),
            "Line of sight needs height transfers")
    result = ray(actor, target)
    if result.reason == "REJECT":
        return False
    world["validcount"] += 1
    los = los_projection(actor, target)
    for event in result.visits:
        if event[0] == "line":
            world["line_stamps"][event[1]] = world["validcount"]
            if event[2] == "opening":
                los["bottom_slope"], los["top_slope"] = event[-2:]
    world["scratch"]["los"] = los
    return result.visible


def idle_look(world, actor, target, angles, check_sight, approx_distance, invoke=None):
    require(not world["player"]["cheats"] and world["player"]["health"] > 0
            and not actor["flags"] & (1 << 34), "Look callback requires one eligible player")
    sound_target = world["sector_extra"][str(actor["sector"])]["soundtarget"]
    if sound_target:
        require(sound_target == 1 and actor["flags"] & 32, "Look callback requires blocked ambush sight")
    if invoke is not None or (actor["lastlook"] - 1) & 3:
        dx, dy = (target[axis] - actor[axis] for axis in "xy")
        bearing = (angles.point(dx, dy) - actor["angle"]) & 0xffffffff
        distance = approx_distance(dx, dy)
    else:
        bearing = distance = 0
    if invoke is None:
        threshold = pursuecount = lastlook = 0
        new_target, sound_sight = sound_target or actor["target"], bool(sound_target)
        player_sight = ((actor["lastlook"] - 1) & 3) and not (
            (1 << 30) < bearing < (3 << 30) and distance > 64 * UNIT)
    else:
        threshold, pursuecount, lastlook, new_target, sound_sight, player_sight = invoke(
            "idle_look", callbacks.pack_look(actor, sound_target, bearing, distance))
    actor.update(threshold=threshold, pursuecount=pursuecount)
    if new_target != actor["target"]:
        if actor["target"]:
            world["thinkers"][str(actor["target"])]["references"] -= 1
        world["thinkers"][str(new_target)]["references"] += 1
        actor["target"] = new_target
    if sound_sight:
        if check_sight(world, actor, target):
            return True
    if player_sight:
        # P_LookForPlayers tries the single live player up to two times.
        require(not check_sight(world, actor, target) and not check_sight(world, actor, target),
                "Idle actor can see the player")
    actor["lastlook"] = lastlook
    return False


def ticker_kernels(closure, pre, *, stock_callbacks=False, stock_sight=False, stock_collision=False, stock_chase=False,
                   stock_replan=False):
    """Build the source kernels and the two entry routes of the thinker batch."""
    base = closure.base
    thinker = import_module("thinker_program")
    clock = base.clock
    source, _, _ = closure.source_inputs()
    program = thinker.ThinkerProgram()
    definitions = clock.animation_definitions(pre)
    with patch.multiple(clock, ANIM_START=1016, ANIM_END=1024):
        clock_program, clock_fields = clock.build(definitions, rapid_face=True)
    parts = [("thinker", program.batch, (("thinker", thinker.STAGES, thinker.PHYSICAL_FIELDS),
                                         ("thinker_resume", thinker.RESUME_STAGES, thinker.PHYSICAL_FIELDS)))]
    rng = base.rng.build(source.rng_table)
    for name, kernel, stages, fields in (
        ("strobe", base.strobe.build(), base.strobe.STAGES, base.strobe.OUTPUT),
        ("clock", clock_program, clock.STAGES, clock_fields),
        ("status_rng", rng, base.rng.STAGES, base.rng.OUTPUT),
        ("status_face", base.status_face.build(), base.status_face.STAGES, base.status_face.OUTPUT),
    ):
        ports = ((name, stages, fields),)
        if stock_callbacks and name == "status_rng":
            ports += (("chase_rng", stages, fields),)
        parts.append((name, kernel, ports))
    if stock_callbacks:
        for name, kernel, fields in (
            ("puff_z", callbacks.puff_z_kernel(base.STOCK), callbacks.PUFF_Z),
            ("idle_look", callbacks.look_kernel(base.STOCK), callbacks.LOOK_OUTPUT),
        ):
            parts.append((name, kernel, ((name, callbacks.STAGES, fields),)))
    if stock_chase or stock_replan:
        parts.append(("chase_entry", callbacks.chase_kernel(base.STOCK),
                      (("chase_entry", callbacks.STAGES, callbacks.CHASE_OUTPUT),)))
    if stock_replan:
        for name, build, fields in (("chase_replan", callbacks.replan_kernel, callbacks.REPLAN_OUTPUT),
                                    ("chase_axis", callbacks.axis_kernel, callbacks.AXIS_OUTPUT)):
            parts.append((name, build(base.STOCK), ((name, callbacks.STAGES, fields),)))
    if stock_sight:
        for name, build, stages, fields in (
            ("sight_gate", combat_sight_stock.gate_kernel, combat_sight_stock.GATE_STAGES, combat_sight_stock.GATE_OUTPUT),
            ("sight_slope", combat_sight_stock.slope_kernel, combat_sight_stock.SLOPE_STAGES, combat_sight_stock.SLOPE_OUTPUT),
        ):
            parts.append((name, build(base.STOCK), ((name, stages, fields),)))
    if stock_collision:
        parts.extend(combat_collision_stock.kernels(base.STOCK))
    return program, definitions, parts


def ticker_cut(closure, pre, cut, movement_evidence, discharge_evidence, *, kernels=None, backend=None,
               collision_journal=None, door_binding=None, lift=None, crossings=(), xy_pickups=(), spos=None, projectile=None):
    """Retire the ordered thinker chain and publish gameplay and clocks from kernel packets."""
    base, continuation = closure.base, closure.continuation
    chase = import_module("admit_1003").chase
    thinker = import_module("thinker_program")
    look, clock = base.frozen.look, base.clock
    source, lumps, _ = closure.source_inputs()
    geometry = chase.read_world(cut, lumps, chase.actors_from(cut))
    ray = look.Sight(lumps, geometry)
    angles = load_angles(look.PINS)
    program, definitions, parts = ticker_kernels(closure, pre) if kernels is None else kernels
    require(clock.animation_definitions(pre) == clock.animation_definitions(cut) == definitions,
            "Ticker animations differ from the compiled source definitions")
    ports = {name: (kernel, stages, fields) for _, kernel, routes in parts for name, stages, fields in routes}
    with patch.multiple(clock, ANIM_START=1016, ANIM_END=1024):
        clock_words = clock.encode(pre, definitions) | {"health": cut["player"]["health"]}
    inputs = cut["thinkers"]["1"]["state"]
    completed = thinker.CompletedPlayerThinker(pre["epoch"], pre["thinkers"]["1"]["state"]["state"],
                                                inputs["state"], inputs["tics"], movement_evidence["movement_row_sha256"])

    def evaluate(reverse):
        world = deepcopy(cut)
        draws = [event[1:] for event in discharge_evidence["events"] if event[0] == "FS_RAND"]
        callback_positions = Counter(strobe=0)
        door_movers = []
        lift_movers = []
        pickup_retirements = []
        projectiles = {"attacks": [], "xy": [], "z": []}
        attacks = []
        puff_lifecycle = []
        late_effects = []
        puff_ids = set(discharge_evidence["puff_ids"])
        blood_ids = set(discharge_evidence.get("blood_ids", ()))
        if projectile is not None:
            blood_ids.update(row["id"] for row in world["thinkers"].values()
                             if row["kind"] == "mobj" and row["state"]["type"] == 38)
        if door_binding is not None:
            puff_ids.update(row["id"] for row in world["thinkers"].values()
                            if row["kind"] == "mobj" and row["state"]["type"] == 37)

        def packet(name, words):
            kernel, stages, fields = ports[name]
            if backend is not None:
                return backend(name, words)
            return thinker.cpu_packet(kernel, stages, fields, words, reverse)

        def values(name, words):
            if name in ("strobe", "door_ticker", combat_route_lift_live.PORT, combat_route_projectile_live.PORT) or name in callbacks.PORTS:
                callback_positions[name] += len(ports[name][1])
            if name in combat_sight_stock.PORTS or name in combat_collision_stock.PORTS:
                callback_positions[name] += len(ports[name][1])
            return thinker.unpack_packet(packet(name, words), len(ports[name][2]))

        def thinker_packet(_kernel, stages, _fields, words, _reverse):
            return packet("thinker" if stages == thinker.STAGES else "thinker_resume", words)

        def check_sight(live, actor, target):
            if "sight_gate" in ports:
                require(all(live["sector_extra"][str(obj["sector"])]["heightsec"] == -1 for obj in (actor, target)),
                        "Line of sight needs height transfers")
                return combat_sight_stock.check(live, actor, target, ray, look, values)
            return sight_check(live, actor, target, ray, look.los_projection)

        callback_rng = (patch.object(chase, "LoggedRNG", callbacks.chase_rng(chase.LoggedRNG, base.rng, values))
                        if "chase_rng" in ports else nullcontext())
        collision = (patch.object(chase.probe.Map, "position", combat_collision_stock.position(
            values, chase.probe, collision_journal if not reverse else None))
                     if "collision_box" in ports else nullcontext())

        def callback(request, live):
            actor = live["thinkers"][str(request.actor)]["state"]
            player = live["thinkers"]["1"]["state"]
            if request.action == "P_ZMovement" and request.actor in blood_ids:
                return thinker.CallbackResult({request.actor: combat_route_late_shot.blood_z(actor, door_invoke)})
            if (projectile is not None and request.action == "P_XYMovement"
                    and actor.get("type") == source.troop_type and actor["health"] <= 0):
                combat_route_late_shot.corpse_xy(live, actor, source, lumps, chase, values)
                return thinker.CallbackResult()
            if (projectile is not None and actor.get("type") == source.troop_type and actor["health"] <= 0
                    and request.action in ("A_Scream", "A_Fall")):
                with callback_rng:
                    rng = chase.LoggedRNG(source, live, [])
                    combat_route_late_shot.corpse_action(actor, request.action, source, rng)
                draws.extend(rng.requests)
                live["rng"].update(rndindex=rng.state["rndindex"], prndindex=rng.state["prndindex"], seeds=rng.state["seed"])
                return thinker.CallbackResult()
            if projectile is not None and actor.get("type") == projectile.info["type"]:
                if request.action == "P_XYMovement":
                    trial = projectile.xy(live, actor, door_invoke)
                    projectiles["xy"].append(trial)
                    if not trial["accepted"]:
                        require(pre["epoch"] == combat_route_projectile_live.IMPACT and "impact" not in projectiles,
                                "Imp fireball reached an unbound impact callback")
                        with callback_rng:
                            rng = chase.LoggedRNG(source, live, [])
                            effect = projectile.impact(live, actor, trial, rng)
                        draws.extend(rng.requests)
                        live["rng"].update(rndindex=rng.state["rndindex"], prndindex=rng.state["prndindex"], seeds=rng.state["seed"])
                        origin = live["thinkers"][str(effect["originator"])]["state"]
                        direction = [player["angle"], angles.point(origin["x"] - player["x"], origin["y"] - player["y"])]
                        projectiles["impact"] = {"effect": effect, "direction": direction,
                                                  "rng_events": [[*draw[:3], draw[-1]] for draw in rng.requests]}
                    return thinker.CallbackResult()
                if request.action == "P_ZMovement":
                    vertical = projectile.z(actor, door_invoke)
                    projectiles["z"].append({"id": request.actor, **vertical})
                    return thinker.CallbackResult({request.actor: vertical})
            if request.action == "P_ZMovement" and request.actor in puff_ids:
                return thinker.CallbackResult({request.actor: puff_z(actor, values if "puff_z" in ports else None)})
            if request.action == "P_XYMovement" and request.actor in discharge_evidence["hit_ids"]:
                barrel_xy(live, actor, source, lumps, chase, values if "barrel_motion" in ports else None)
            elif request.action == "A_Look":
                if idle_look(live, actor, player, angles, check_sight, chase.probe.approx_distance,
                             values if "idle_look" in ports else None):
                    require(player["flags"] & chase.probe.MF_SHOOTABLE, "Sound target is no longer shootable")
                    wake, _, sound_variants = look.look_types(look.SOURCE, source, (actor["type"],))[actor["type"]]
                    if sound_variants > 1:
                        with callback_rng:
                            rng = chase.LoggedRNG(source, live, [])
                            rng.request("pr_see")
                        draws.extend(rng.requests)
                        live["rng"].update(rndindex=rng.state["rndindex"], prndindex=rng.state["prndindex"],
                                           seeds=rng.state["seed"])
                    return thinker.CallbackResult(enter_state=wake[0])
            elif request.action == "A_Chase":
                if "chase_entry" in ports:
                    with callback_rng:
                        requests, enter_state = callbacks.run_chase(live, actor, player, source, lumps, chase, check_sight,
                                                                   values, stock_replan="chase_replan" in ports)
                    draws.extend(requests)
                    return thinker.CallbackResult(enter_state=enter_state)
                # A missile probe in this cut is blocked by sight. The
                # existing source chase covers the remainder of A_Chase.
                missile = actor["movecount"] == 0 and source.types[actor["type"]]["missilestate"] not in chase.NULL
                if missile:
                    require(not check_sight(live, actor, player), "Chase needs the live missile attack branch")
                guard = chase.require
                with callback_rng, patch.object(chase, "require", lambda ok, label: guard(
                    ok or label == "Live active-sound branch" or (missile and label == "Live missile branch"), label,
                )):
                    packet = chase.chase_callback(live, request.actor, source, lumps, entered=True)
                draws.extend(packet["rng"])
            elif request.action == "A_FaceTarget":
                with callback_rng:
                    rng = chase.LoggedRNG(source, live, [])
                    combat_route_east_actor.face_target(
                        live, actor, lambda origin, dest: combat_route_east_actor.source_bearing(angles, origin, dest), rng)
                draws.extend(rng.requests)
                live["rng"].update(rndindex=rng.state["rndindex"], prndindex=rng.state["prndindex"],
                                   seeds=rng.state["seed"])
            elif request.action == "A_TroopAttack" and projectile is not None:
                with callback_rng:
                    rng = chase.LoggedRNG(source, live, [])
                    launch = projectile.attack(live, actor, rng, door_invoke)
                require(launch is not None, "Imp projectile needs its carried target")
                draws.extend(rng.requests)
                live["rng"].update(rndindex=rng.state["rndindex"], prndindex=rng.state["prndindex"], seeds=rng.state["seed"])
                projectiles["attacks"].append(launch | {"rng_events": [[*draw[:3], draw[-1]] for draw in rng.requests]})
            elif request.action == "A_SPosAttack" and spos is not None:
                producer, invoke = spos
                rng = producer.rng(live, invoke)
                attack = producer.attack(
                    live, actor, lambda origin, dest: combat_route_east_actor.source_bearing(angles, origin, dest), rng, invoke)
                draws.extend(rng.requests)
                live["rng"].update(rndindex=rng.state["rndindex"], prndindex=rng.state["prndindex"], seeds=rng.state["seed"])
                puff_ids.update(attack["puff_ids"])
                attacks.append({"actor": request.actor, **attack,
                                "rng_events": [[*draw[:3], draw[-1]] for draw in rng.requests]})
            elif request.action == "T_StrobeFlash":
                words = {key: actor[key] for key in base.strobe.STATE}
                changed = dict(zip(base.strobe.OUTPUT, values("strobe", words), strict=True))
                require(changed == base.strobe.expected(words), "Strobe terminal differs from its source transition")
                actor.update(changed)
                live["sectors"][str(actor["sector"])]["lightlevel"] = changed["lightlevel"]
            else:
                raise thinker.UnsupportedCallback(request)
            return thinker.CallbackResult()

        def door_invoke(name, words):
            return dict(zip(ports[name][2], values(name, words), strict=True))

        scheduler = nullcontext() if door_binding is None else door_binding.scheduler(thinker, door_invoke, door_movers)
        puffs = nullcontext()
        if projectile is not None and pre["epoch"] > combat_route_projectile_live.IMPACT:
            puffs = combat_route_late_effects.scheduler(thinker, late_effects)
        elif door_binding is not None and any(combat_route_puffs.is_puff(row) for row in world["thinkers"].values()):
            puffs = combat_route_puffs.scheduler(thinker, puff_lifecycle)
        lifts = nullcontext() if lift is None else lift.scheduler(thinker, door_invoke, lift_movers, pickup_retirements)
        with collision, scheduler, puffs, lifts, patch.object(program, "backend", thinker_packet):
            trace = thinker.run_thinkers(world, callback, program=program, reverse=reverse, completed_player=completed)
        pickup_sprite = None if lift is None else combat_route_lift_live.pickup_sprite(xy_pickups, lift_movers)
        clock_input = clock_words | {"health": world["player"]["health"]}
        if door_binding is not None:
            clock_input = combat_route_hud.clock_ingress(clock_input, pickup_sprite=pickup_sprite)
        tail = clock.decode(values("clock", clock_input), definitions)
        banks = base.rng.input_state(world["rng"])
        requests = [tail["face"]["rng_request"]]
        status_rng = base.rng.decode(values("status_rng", banks | {"requested": requests[0]}))
        require([status_rng] == base.rng.scalar(banks, requests, source.rng_table), "Status RNG terminal differs")
        bank = status_rng["effective"]
        draws.append([status_rng[key] for key in ("requested", "effective", "index")]
                     + [world["rng"]["seeds"][bank], status_rng["seed"], status_rng["value"]])
        entry = world["tail_entry"]
        face_player = world["player"] if lift is None else combat_route_lift_live.face_player(world["player"])
        impact = projectiles.get("impact")
        direction = None
        if impact is not None:
            direction = impact["direction"]
        elif projectile is not None and face_player["damagecount"]:
            fireballs = [actor for row in world["thinkers"].values() if row["kind"] == "mobj"
                         and (actor := row["state"])["type"] == projectile.info["type"]]
            require(len(fireballs) == 1 and not fireballs[0]["flags"] & projectile.flags["MF_MISSILE"],
                    "Carried damage requires the exploded live fireball")
            origin = world["thinkers"][str(fireballs[0]["target"])]["state"]
            direction = [face_player["angle"],
                         angles.point(origin["x"] - face_player["x"], origin["y"] - face_player["y"])]
        if direction is not None:
            expected_face = combat_route_late_shot.damage_face(entry["status"], entry["face"], face_player, direction)
            face_words = base.status_face.operands(entry["status"], entry["face"], face_player | {"damagecount": 0}, status_rng["value"])
            face_words |= {key: expected_face[key] for key in ("priority", "index")}
            face_words["count"] = expected_face["count"] + 1
        else:
            face_words = base.status_face.operands(entry["status"], entry["face"], face_player, status_rng["value"])
            expected_face = base.status_face.reference(face_words)
        face = dict(zip(base.status_face.OUTPUT, values("status_face", face_words), strict=True))
        require(face == expected_face, "Status face terminal differs")
        tail["face"].update(priority=face["priority"], last_attackdown=face["last"] - 1,
                            facecount=face["count"], faceindex=face["index"])
        clock.commit(world, tail, status_rng)
        if door_binding is not None:
            combat_route_hud.commit_clock(pre["tail_entry"], world["tail_entry"], pickup_sprite=pickup_sprite)
        world["scratch"]["line_stamps_sha256_i32le"] = stamp_hash(world["line_stamps"])
        world["state_version"] = continuation.POST_VERSION
        entries = [list(event) for event in trace.state_entries]
        require(entries and entries[0][0] == 1, "Discharge lost the player actor state entry")
        boundary = int(bool(entries and entries[0][0] == 1))
        entries[boundary:boundary] = discharge_evidence["death_entries"]
        if impact is not None:
            dispatch_order = {who: index for index, (who, _) in enumerate(trace.dispatch)}
            _, impact_actor = impact["effect"]["state_entries"]
            insertion = next((index for index, (who, _) in enumerate(entries)
                              if dispatch_order[who] >= dispatch_order[impact_actor[0]]), len(entries))
            entries[insertion:insertion] = impact["effect"]["state_entries"]
        positions = (dict(trace.positions) | dict(callback_positions) |
                     {"clock": len(clock.STAGES), "status_face": len(base.status_face.STAGES),
                      "status_rng": len(base.rng.STAGES)})
        report = {"callbacks": [asdict(c) for c in trace.callbacks], "trace": {
            "dispatch_order": [list(event) for event in trace.dispatch],
            "state_entries": entries,
            "completed_player": asdict(trace.completed_player), "discarded_slots": trace.discarded_slots,
            "rng_events": [[*draw[:3], draw[-1]] for draw in draws], "rng_journal": draws,
        }, "positions": positions, "status_face": tail["face"],
            "ffn_rows": sum(len(circuit.rows) for _, circuit, _ in parts)}
        if door_binding is not None:
            report["door_movers"] = door_movers
        if lift is not None:
            report["lift"] = {"crossings": list(crossings), "xy_pickups": list(xy_pickups), "movers": lift_movers,
                              "retirements": pickup_retirements}
        if spos is not None:
            report["spos_attacks"] = attacks
        if puff_lifecycle:
            report["puff_lifecycle"] = puff_lifecycle
        if late_effects:
            report["late_effects"] = late_effects
        if direction is not None:
            report["damage_face_direction"] = direction
        if projectile is not None:
            report["projectile"] = projectiles
        return world, report

    post, report = evaluate(False)
    if backend is None:
        require((post, report) == evaluate(True), "Ticker differs by CPU accumulation order")
    report["total_positions"] = sum(report["positions"].values())
    pre_allocations = (*discharge_evidence["puff_ids"], *discharge_evidence.get("blood_ids", ()))
    new = {str(identity): cut["thinkers"][str(identity)] for identity in pre_allocations}
    require(len(new) == len(pre_allocations), "Discharge reused a spawned actor ID")
    if spos is not None:
        new.update(spos_births(pre, post, report["spos_attacks"]))
    projectile_births = {} if projectile is None else combat_route_projectile_live.births(cut, post, report["projectile"])
    new.update(projectile_births)
    # The shared continuation validator checks fixed record schemas. Supply
    # the admitted spawn records for shape checking across this allocation.
    shape = pre | {"thinkers": pre["thinkers"] | new}
    if events := report.get("puff_lifecycle"):
        shape = combat_route_puffs.ticker_shape(shape, post, events)
    if events := report.get("late_effects"):
        shape = combat_route_late_effects.ticker_shape(shape, post, events)
    require(pre["thinkers"].keys().isdisjoint(new), "Ticker birth reused a live thinker ID")
    pickup_sprite = None
    verified_post = post
    if lift is None:
        require(shape["thinkers"].keys() == post["thinkers"].keys(), "Ticker allocations differ from the ordered callbacks")
    else:
        moves = report["lift"]
        shape, verified_post = lift.verify_after(pre, cut, post, crossings, xy_pickups, moves["movers"],
                                                 moves["retirements"], shape=shape, extra_allocations=len(new),
                                                 player_allocations=tuple(discharge_evidence.get("blood_ids", ())),
                                                 impact=report.get("projectile", {}).get("impact"))
        pickup_sprite = combat_route_lift_live.pickup_sprite(xy_pickups, moves["movers"])
    if "damage_face_direction" in report:
        # The impact callback and lift ledger above check the actual damage.
        # The inherited validator still requires the static cosmetic face branch.
        verified_post = verified_post | {"player": verified_post["player"] | {"damagecount": 0}}
    with patch.object(continuation, "FRAMES", (pre["epoch"],)):
        options = {"effective_command": cut["demo"]["command"], "physical_face": report["status_face"]}
        if door_binding is not None:
            combat_route_hud.verify_ticker(continuation.verify_ticker, shape, verified_post, pickup_sprite=pickup_sprite, **options)
        else:
            continuation.verify_ticker(shape, post, **options)
    return post, report


def load_angles(pins):
    path = pins.parents[2] / "frame1000-live-frame/frontend/probe.py"
    return runpy.run_path(str(path))["Angles"](pins / "prboom-plus-source.tgz", Counter())


def translated_actor(actor, translate):
    keys = ("id", "bnext", "snext", *MOBJ_REFERENCES)
    return actor | {key: translate(actor[key]) for key in keys if key in actor}


def translated_world(state, aliases):
    def translate(value):
        return aliases.get(value, value)

    thinkers = {}
    for row in state["thinkers"].values():
        links = {key: translate(row[key]) for key in ("id", "next", "prev")}
        thinkers[str(links["id"])] = row | links | {"state": translated_actor(row["state"], translate)}
    return state | {
        "thinkers": thinkers,
        "sentinel": {key: translate(value) for key, value in state["sentinel"].items()},
        "block_heads": {cell: translate(value) for cell, value in state["block_heads"].items()},
        "player": {key: value for key, value in state["player"].items() if key not in ("shells", "extralight")},
    }


def compatibility_event(event):
    if event[0] == "FS_RAND":
        return [*event[:4], event[-1]]
    return event


def verify_seed_journal(pre, post, draws):
    rng = deepcopy(pre)
    for requested, bank, index, old, new, _ in draws:
        index_field = "prndindex" if bank == 48 else "rndindex"
        require(bank == (48 if requested == 48 else 49) and index == (rng[index_field] + 1) & 255
                and rng["seeds"][bank] == old
                and new == (old * 1664525 + 221297 + 2 * bank) & 0xffffffff,
                "RNG journal differs from its carried seed or index")
        rng["seeds"][bank], rng[index_field] = new, index
    require(rng == post, "RNG journal does not reach its published state")


def compare_native(study, pre, cut, post, ticker, discharge_evidence, directory, *, weapon_evidence):
    """Verify an already generated discharge against its independent PrBoom+ capture."""
    frame = pre["epoch"]
    window, pin = combat_attack_tic.native_window(directory, frame)
    rows = window[frame]
    check = navigation_native._oracle(study)
    native = check.native
    tables = native.oracle.TIC["parse_tables"](rows, check.window.load_rom())
    for state in (pre, cut, post):
        check.validate_links(state)
    native.compare_snapshot(translated_world(pre, {}), rows, "tick-before", tables)
    native.compare_demo(pre, rows, "tick-before", frame)
    native.compare_demo(post, rows, "tick-after", frame)
    native.compare_view(pre, window[frame - 1])
    native.compare_view(post, rows)
    tail = check.compare_tail(pre, post, rows, historical=False)

    ps_before, p0 = combat_weapon.native_observation(rows, "before")
    ps_after, p1 = combat_weapon.native_observation(rows, "after")
    actor_before = pre["thinkers"]["1"]["state"]
    player_before = pre["player"]
    shot_before = actor_before | pre["rng"] | {key: player_before[key] for key in ("shells", "extralight")}
    shot_before["validcount"] = pre["validcount"]
    require(p0 == {key: shot_before[key] for key in p0}, "Native weapon callback ingress differs")
    require(ps_before == {key: pre["demo"]["command"]["buttons"] if key == "buttons" else player_before[key]
                          for key in ps_before}, "Native pre-shot psprite state differs")
    terminal = weapon_evidence["weapon_terminal"]
    require(terminal["discharge"] == 1, "Weapon terminal needs a discharge request")
    shot_after = shot_before | {key: terminal[key] for key in ("shells", "extralight")}
    shot_after.update(state=terminal["actor_state"], tics=terminal["actor_tics"],
                      validcount=discharge_evidence["validcount"][1],
                      **{key: discharge_evidence["rng_after"][key] for key in ("rndindex", "prndindex")})
    require(p1 == {key: shot_after[key] for key in p1}, "Native weapon callback exit differs")
    require(ps_after == {key: pre["demo"]["command"]["buttons"] if key == "buttons" else post["player"][key]
                         for key in ps_after}, "Native post-shot psprite state differs")
    require(all(post["player"][key] == terminal[key] for key in ("shells", "extralight")),
            "Weapon terminal did not reach the published world")

    start, end = (next(i for i, row in enumerate(rows) if row[:2] == ["FP_PLAYER", tag]) for tag in ("before", "after"))
    phase = rows[start + 1:end]
    phase_events = [[row[0], *map(int, row[1:])] for row in phase
                    if row[0] in ("FS_RAND", "TT_ENTER_STATE") or row[0].startswith(("FP_", "B4_PSPRITE_"))]
    psprites = weapon_evidence["weapon_phase_events"]
    require(len(psprites) == 4, "Discharge needs two ordered psprite entries and actions")
    deaths = iter(discharge_evidence["death_entries"])
    kill_tics_class, = (key for key, name in enumerate(tables["rng"]["class_names"]) if name == "pr_killtics")
    merged = [*psprites[:2], ["TT_ENTER_STATE", 1, terminal["actor_state"]], *psprites[2:]]
    for event in discharge_evidence["events"]:
        if event[:2] == ["FS_RAND", kill_tics_class]:
            merged.append(["TT_ENTER_STATE", *next(deaths)])
        merged.append(event)
    require(next(deaths, None) is None and list(map(compatibility_event, merged)) == list(map(compatibility_event, phase_events)),
            "Ordered shotgun callback effects differ")
    verify_seed_journal(pre["rng"], discharge_evidence["rng_after"],
                        [row[1:] for row in merged if row[0] == "FS_RAND"])
    require(discharge_evidence["path_cells"] == [list(map(int, row[2:])) for row in phase
                                                if row[:2] == ["TT_CELL", "thing"]], "Shot path cells differ")

    actors = native.oracle.TIC["actor"](rows, "callback-before", tables["mobj_info"])
    puff_ids = discharge_evidence["puff_ids"]
    native_puffs = [a for a in actors.values() if a["type"] == 37 and str(a["id"]) not in pre["thinkers"]]
    aliases = {identity: actor["id"] for identity, actor in zip(puff_ids, native_puffs, strict=True)}
    for identity, actor in zip(puff_ids, native_puffs, strict=True):
        candidate = cut["thinkers"][str(identity)]["state"] | {"id": aliases[identity]}
        require(all(candidate[key] == actor[key] for key in candidate if key != "snext"),
                f"Native puff {actor['id']} entry differs")
    for identity in discharge_evidence["hit_ids"]:
        native.exact_dict(actors[identity], cut["thinkers"][str(identity)]["state"], f"Barrel {identity} entry")
    require([cut["validcount"], *cut["line_stamps"]] == native.integers(rows, "LF_STAMPS", "actor1-after"),
            "Player movement stamps differ after hitscan")
    map_scratch = dict(zip(native.MAP_FIELDS, native.integers(rows, "LF_MAP", "actor1-after"), strict=True))
    native.exact_dict(map_scratch, cut["scratch"]["map"], "Player movement scratch after hitscan")
    completed = native.oracle.TIC["actor"](rows, "callback-after", tables["mobj_info"])[1]
    native.exact_dict(completed, translated_actor(cut["thinkers"]["1"]["state"], lambda value: aliases.get(value, value)),
                      "Completed player thinker")

    normalized = translated_world(post, aliases)
    native.compare_snapshot(normalized, rows, "tick-after", tables)
    native_pre, native_post = (native.oracle.TIC["rng_snapshot"](rows, tag) for tag in ("tick-before", "tick-after"))
    stop = next(i for i, row in enumerate(rows) if row[:2] == ["FS_RNG", "tick-after"])
    rng_count = native.compare_rng(pre, post, rows[:stop], tables)
    native_draws = [list(map(int, row[1:])) for row in rows[:stop] if row[0] == "FS_RAND"]
    require(ticker["trace"]["rng_events"] == [[*row[:3], row[-1]] for row in native_draws],
            "Published compatibility RNG order differs")
    verify_seed_journal(native_pre, native_post, native_draws)
    verify_seed_journal(pre["rng"], post["rng"], ticker["trace"]["rng_journal"])
    require(post["scratch"]["line_stamps_sha256_i32le"] == check.stamps_hash(post["line_stamps"]), "Bad stamp hash")
    display = post["boundary"] | {key: post["publication"][f"{key}_next"] for key in ("gametic", "maketic")}
    require(display == native.oracle.numeric("BOUNDARY", check.window.one(rows, "FS_BOUNDARY", "display-after")),
            "Display clocks differ")
    native.compare_scratch_and_tail(post | {"validcount": post["validcount"] + 1}, rows, "display-after")

    def translate(records):
        return [[aliases.get(identity, identity), arg] for identity, arg in records]

    trace = ticker["trace"]
    native_ticker = ticker | {"trace": trace | {key: translate(trace[key]) for key in ("dispatch_order", "state_entries")},
                              "callbacks": [r | {"actor": aliases.get(r["actor"], r["actor"])}
                                            for r in ticker["callbacks"]]}
    entries = [event[1:] for event in psprites if event[0] == "B4_PSPRITE_ENTRY"]
    order = check.compare_order(native_ticker, rows, check.source_action_names(), frame, entries)
    return {"trace_sha256": pin, "typed_world_exact": True, "discharge_events": len(merged), "rng_draws": rng_count,
            "rng_seed_recurrence_exact_within_each_run": True,
            "native_seed_words_differ_at_ingress": sum(a != b for a, b in zip(pre["rng"]["seeds"], native_pre["seeds"], strict=True)),
            "puff_native_ids": aliases, "hit_ids": discharge_evidence["hit_ids"], "tail": tail, **order}
