"""Extend the accepted E1M4 commands through imp 29's permanent corpse on CPU."""

import argparse
from collections import Counter
from pathlib import Path
import platform
import sys

from runtime import combat_queue_carry as queue, combat_route_ancestry as ancestry
from runtime import combat_route_carry as route, combat_route_projectile as projectile, combat_weapon
from runtime import navigation_native, stock_launcher
from runtime.combat_discharge_world import box_crosses_line, load_combat
from runtime.stock_session import digest, encode, read, require, save_exact
from stock_draw.qualify import cpu_only


ATTACK, FIRE, LAST = 1140, 1143, 1172
IMP, PLAYER = ancestry.IMP, 1
UNIT = route.UNIT


def ordered(rows, tags):
    return [[row[0], *map(int, row[1:])] for row in rows if row[0] in tags]


def focused_trace(path, demo, prefix, window, anchor_rng, last=LAST):
    blocks = ancestry.trace_blocks(path, last)
    _, preamble = next(blocks)
    marker, = [row[1:] for row in preamble if row[0] == "B4_LOADED_DEMO"]
    require(marker == ["1", str(len(demo)), demo.hex()], "PrBoom+ loaded a different command stream")
    accepted_rng = anchor_rng
    raw_rng = None
    frames, fingerprints, images, rng_ingress = {}, {}, {}, {}
    previous = None
    for expected, (display, rows) in zip(range(ancestry.ANCHOR, last + 1), blocks, strict=True):
        require(display == expected, f"Missing source display {expected}")
        window.observe_command(rows, prefix, demo, display)
        indexed = window.frame_bytes(rows, "RF_END", display)
        require(window.one(rows, "RF_HASH") == [str(display), window.fnv64(indexed)], "Source frame hash differs")
        require(previous is None or previous == window.frame_bytes(rows, "RF_BEGIN", display), "Source frame carry differs")
        previous = indexed
        fingerprints[display] = ancestry.fingerprint(rows)
        images[display] = digest(indexed)
        # The accepted end of 1020 is the entry to 1021. The source trace
        # also verifies the raw seed words of its own separate process.
        rndindex, prndindex, *seeds = route.one(rows, "FS_RNG", "tick-before")
        local = {"rndindex": rndindex, "prndindex": prndindex, "seeds": seeds}
        require(raw_rng is None or raw_rng == local, f"Source process-local RNG carry differs at {display}")
        raw_rng, _, _ = ancestry.carried_rng(rows, local, check_words=True)
        if display > ancestry.ANCHOR:
            require((rndindex, prndindex) == tuple(accepted_rng[key] for key in ("rndindex", "prndindex")),
                    f"Accepted RNG carry differs at {display}")
            rng_ingress[display] = accepted_rng
            accepted_rng, _, _ = ancestry.carried_rng(rows, accepted_rng)
        if display >= ATTACK - 1:
            frames[display] = rows
    return frames, fingerprints, images, rng_ingress


def run_weapon(graph, frames, commands):
    psprite, player = combat_weapon.native_observation(frames[ATTACK - 1], "after")
    actor = projectile.actor(frames[ATTACK - 1], "tick-after", PLAYER)
    live = combat_weapon.operands(psprite | {"health": player["health"]}, actor, 0,
                                  shells=player["shells"], extralight=player["extralight"])
    published = []
    for display in range(ATTACK, FIRE + 1):
        command = commands[display - ancestry.FIRST]
        require(command[:6] == "000000", "The carried weapon needs a stationary player")
        live["buttons"] = int(command[6:], 16)
        result = combat_weapon.compare_native(graph, frames[display], live, display)
        output = result["output"]
        published.append(result | {"command": command})
        require(output["actor_tics"] == -1 or output["actor_tics"] > 1, "Player needs a thinker state transition")
        live.update({key: output[key] for key in (*combat_weapon.WEAPON_CARRY, "actor_state", "actor_tics")})
        if live["actor_tics"] != -1:
            live["actor_tics"] -= 1
    return published


def damage_imp(imp, player, damage, source, fixed_mul, flags, angles, rng):
    info = source.troop
    require(imp["health"] > 0 and imp["flags"] & flags["MF_SHOOTABLE"]
            and not imp["flags"] & (flags["MF_SKULLFLY"] | flags["MF_NOCLIP"])
            and imp["z"] - player["z"] <= 64 * UNIT and not imp["intflags"] & 1,
            "Pellet damage needs a different imp damage branch")
    fine = angles.point(imp["x"] - player["x"], imp["y"] - player["y"]) >> 19
    thrust = damage * (UNIT >> 3) * 100 // int(info["mass"])
    imp["momx"] += fixed_mul(thrust, source.sine[fine + 2048])
    imp["momy"] += fixed_mul(thrust, source.sine[fine])
    imp["health"] -= damage
    state = None
    if imp["health"] <= 0:
        for flag in ("MF_SHOOTABLE", "MF_FLOAT", "MF_SKULLFLY", "MF_NOGRAVITY"):
            imp["flags"] &= ~flags[flag]
        imp["flags"] |= flags["MF_CORPSE"] | flags["MF_DROPOFF"]
        imp["height"] >>= 2
        state = info["xdeathstate"] if imp["health"] < -int(info["spawnhealth"]) else info["deathstate"]
    elif rng.request("pr_painchance") < int(info["painchance"]):
        imp["flags"] |= flags["MF_JUSTHIT"]
        state = info["painstate"]
    if state is not None:
        require(projectile.enter_state(imp, source, source.state_ids[state]) == "NULL", "Unexpected immediate damage action")
    if imp["health"] > 0:
        imp["reactiontime"] = 0
        if not imp["threshold"]:
            require(not imp["lastenemy"], "Imp damage needs a different retarget branch")
            imp.update(lastenemy=imp["target"], target=PLAYER, threshold=100)
    else:
        imp["tics"] = max(1, imp["tics"] - (rng.request("pr_killtics") & 3))
    return imp["state"] if state is not None else None


def spawn_blood(shot, source, blood, rng, point, damage):
    x, y, z = point
    z += (rng.request("pr_spawnblood") - rng.request("pr_spawnblood")) << 10
    lastlook = rng.request("pr_lastlook") % 4
    duration = rng.request("pr_spawnblood") & 3
    world = shot.world
    leaf = world.locate(x, y)
    sector = world.leaf_sectors[leaf]
    floor, ceiling = world.sectors[sector]
    touched = {}
    shot.validcount += 1
    for bx, by in world.cells(x, y, blood["radius"]):
        offset = world.blockmap[4 + bx + by * world.width]
        while (line_id := world.blockmap[offset]) != 65535:
            offset += 1
            if shot.stamps[line_id] != shot.validcount:
                shot.stamps[line_id] = shot.validcount
                line = world.lines[line_id]
                if box_crosses_line(x, y, blood["radius"], line):
                    touched.update(dict.fromkeys(s for s in line[-2:] if s is not None))
    touched[sector] = None
    actor = dict.fromkeys((*projectile.ACTOR_FIELDS, *projectile.EXTRA_FIELDS), 0)
    actor.update(x=x, y=y, z=z, momz=2 * UNIT, prev_x=x, prev_y=y, prev_z=z, type=blood["type"],
                 height=blood["height"], radius=blood["radius"], flags=blood["flags"], health=blood["spawnhealth"],
                 floorz=floor, ceilingz=ceiling, dropoffz=floor, sector=sector, subsector=leaf, lastlook=lastlook,
                 reactiontime=blood["reactiontime"], friction=source.friction, touching_sectors=tuple(reversed(touched)))
    state = "S_BLOOD3" if damage < 9 else "S_BLOOD2" if damage <= 12 else blood["spawnstate"]
    require(projectile.enter_state(actor, source, source.state_ids[state]) == "NULL", "Unexpected blood spawn action")
    if state == blood["spawnstate"]:
        actor["tics"] = max(1, actor["tics"] - duration)
    return actor


def shotcut(combat, rows, carried_rng):
    source = combat["source"]
    archive = combat["PINS"] / "prboom-plus-source.tgz"
    metadata, flags = projectile.profiles(archive, ("MT_BLOOD",))
    angles = combat["ANGLES"](archive, Counter())
    rng = combat["VanillaRNG"](source, carried_rng | {"seed": carried_rng["seeds"]}, insurance=False)
    validcount, *stamps = route.one(rows, "LF_STAMPS", "tick-before")
    start = next(i for i, row in enumerate(rows) if row[:2] == ["FP_PLAYER", "before"])
    projectile.replay_requests(rng, rows[:start])
    rng.requests.clear()
    actors = route.actors(rows, "tick-before")
    for identity in (IMP, PLAYER):
        actors[identity] = projectile.actor(rows, "tick-before", identity)
    heights = route.sector_heights(rows, "tick-before")
    heads = dict(route.values(raw) for raw in route.rows(rows, "TT_BLOCK", "tick-before"))
    snapshot = {"thinkers": {k: {"kind": "mobj", "state": a} for k, a in actors.items()},
                "sectors": {i: {"floorheight": f, "ceilingheight": c} for i, (f, c) in heights.items()},
                "block_heads": {str(k): v for k, v in heads.items()}, "validcount": validcount, "line_stamps": stamps}
    shot = combat["ShotWorld"](snapshot)
    player, imp = shot.player, shot.actors[IMP]
    _, before = combat_weapon.native_observation(rows, "before")
    require(all(player[key] == before[key] for key in ("x", "y", "z", "angle", "height"))
            and not any(player[key] for key in projectile.MOMENTUM) and validcount == before["validcount"],
            "Player or line stamps leave the stationary shotcut")
    angle = player["angle"]
    target, slope = shot.aim(source, angle, 1024 * UNIT)
    require(target == IMP and imp["type"] == source.troop_type, "The initial aim requires a different target branch")
    events = [["FP_AIM", angle, 1024 * UNIT, target, slope]]
    blood, state_entries = [], []
    for _ in range(7):
        amount = 5 * (rng.request("pr_gunshot") % 3 + 1)
        yaw = (angle + ((rng.request("pr_misfire") - rng.request("pr_misfire")) << 18)) & 0xffffffff
        kind, identity, fraction, point = shot.impact(source, yaw, 2048 * UNIT, slope)
        require((kind, identity) == ("thing", IMP), "Pellet needs a different impact branch")
        events.extend((["FP_PELLET", yaw, 2048 * UNIT, slope, amount],
                       ["FP_THING", identity, fraction, *point, imp["health"]]))
        blood.append(spawn_blood(shot, source, metadata["MT_BLOOD"], rng, point, amount))
        state = damage_imp(imp, player, amount, source, combat["fixed_mul"], flags, angles, rng)
        if state is not None:
            state_entries.append(["TT_ENTER_STATE", IMP, state])
        events.append(["FP_HEALTH", identity, imp["health"]])
    require(imp["health"] <= 0, "The CPU pellets did not defeat the imp")
    result = {"events": events, "state_entries": state_entries, "rng_requests": rng.requests,
              "line_stamps": [shot.validcount, *shot.stamps], "imp": imp.copy(), "blood": blood}
    return result, shot.world, heads, actors, flags


def compare_actor(prediction, observed, label, *, omit=()):
    differences = {key: (value, observed[key]) for key, value in prediction.items()
                   if key not in omit and value != observed[key]}
    require(not differences, f"{label}: {differences}")


def compare_shot(result, rows):
    require(result["events"] == ordered(rows, {"FP_AIM", "FP_PELLET", "FP_THING", "FP_HEALTH"}),
            "Shotgun aim, ordered impacts or imp health differ")
    start = next(i for i, row in enumerate(rows) if row[:2] == ["FP_PLAYER", "before"])
    stop = next(i for i, row in enumerate(rows) if row[:2] == ["FP_PLAYER", "after"])
    draws = ordered(rows[start:stop], {"FS_RAND"})
    require([entry[:3] + entry[-1:] for entry in result["rng_requests"]] ==
            [row[1:4] + row[-1:] for row in draws], "Lethal discharge RNG draws differ")
    require(result["state_entries"] == [row for row in ordered(rows[start:stop], {"TT_ENTER_STATE"}) if row[1] == IMP],
            "Imp pain and death entries differ")
    require(tuple(result["line_stamps"]) == route.one(rows, "LF_STAMPS", "actor1-after"), "Discharge line stamps differ")
    compare_actor(result["imp"], projectile.actor(rows, "callback-before", IMP), "Death-cut actor differs")
    previous_ids = set(route.thinker_links(rows, "tick-before"))
    new_ids = [int(row[2]) for row in rows if row[:2] == ["FS_CALL", "before"] and int(row[2]) not in previous_ids]
    require(len(new_ids) == len(set(new_ids)) == len(result["blood"]), "Blood allocations differ")
    # IDs are assigned by the observer on first observation. Its dispatch
    # order, unlike its numeric IDs, follows the seven allocations in order.
    links = route.thinker_links(rows, "tick-after")
    tail, _ = route.one(rows, "TT_CAP", "tick-before")
    chain = [tail, *new_ids, 0]
    require(all(links[who] == (before, after, 0) for before, who, after in zip(chain, chain[1:], chain[2:])),
            "Blood thinker chain or reference counts differ")
    return new_ids


def blood_ticker(source, blood, identities, frames):
    lifetimes = []
    for identity, start in zip(identities, blood, strict=True):
        actor = start | {"id": identity}
        entries = []
        retired = None
        for display in range(FIRE, LAST):
            rows = frames[display]
            before = projectile.actor(rows, "callback-before", identity)
            compare_actor(actor, before, f"Blood {identity} ingress differs at {display}", omit=("snext",))
            actor["prev_z"] = actor["z"]
            if actor["z"] != actor["floorz"] or actor["momz"]:
                actor["z"] += actor["momz"]
                if actor["z"] <= actor["floorz"]:
                    actor.update(z=actor["floorz"], momz=0)
                else:
                    actor["momz"] = actor["momz"] - UNIT if actor["momz"] else -2 * UNIT
                    require(actor["z"] + actor["height"] <= actor["ceilingz"], "Blood needs a ceiling clip")
            else:
                actor["intflags"] = (actor["intflags"] | 2) & ~1
            actor["tics"] -= 1
            if not actor["tics"]:
                next_state = source.state(actor["state"])[-1]
                if next_state == source.state_ids["S_NULL"]:
                    require(["FS_CALL", "after", str(identity), "remove"] in rows, "Blood removal differs")
                    require(["B4_THINKER_FREE", str(identity)] in frames[display + 1]
                            and ["B4_DISPATCH_RETIRED", str(identity)] in frames[display + 1], "Blood retirement differs")
                    retired = display + 1
                    break
                require(projectile.enter_state(actor, source, next_state) == "NULL", "Blood requires a state action")
                entries.append([display, next_state])
            compare_actor(actor, projectile.actor(rows, "callback-after", identity),
                          f"Blood {identity} egress differs at {display}", omit=("snext",))
        require(retired is not None, "Blood did not retire before the terminal corpse")
        lifetimes.append({"id": identity, "state_entries": entries, "marked_for_removal": retired - 1, "retired": retired})
    return lifetimes


def corpse_ticker(combat, imp, world, heads, actors, flags, frames, rng_ingress):
    source = combat["source"]
    imp = imp.copy()
    actors[IMP] = imp
    route.linked_blocks(world, heads, actors)
    history = []
    for display in range(FIRE, LAST + 1):
        rows = frames[display]
        compare_actor(imp, projectile.actor(rows, "callback-before", IMP), f"Corpse ingress differs at {display}", omit=("snext",))
        imp.update(zip(projectile.PREV, (imp[k] for k in projectile.XYZ), strict=True))
        move = None
        if imp["momx"] or imp["momy"]:
            require(all(-15 * UNIT < imp[k] < 15 * UNIT for k in ("momx", "momy")), "Corpse needs a split XY move")
            x, y = (imp[k] + imp["mom" + k] for k in "xy")
            old_cell = world.cell(imp)
            trial = {}
            accepted = world.position(imp, x, y, trial)
            move = {"before": (IMP, imp["movedir"], x, y, 1), "accepted": int(accepted), "floatok": int(trial["floatok"]),
                    "heights": tuple(trial[k] for k in route.HEIGHTS), "things": trial["things"], "lines": trial["lines"],
                    "reason": trial["reason"]}
            if accepted:
                world.blocks[old_cell].remove(imp)
                current_chain = world.blocks[world.cell(imp)]
                imp["bnext"] = current_chain[0]["id"] if current_chain else 0
                current_chain.insert(0, imp)
                imp["sector"] = trial["sector"]
                projectile.update_touching(world, imp)
            if not accepted or all(-4096 < imp[k] < 4096 for k in ("momx", "momy")):
                imp.update(momx=0, momy=0)
            else:
                for key in ("momx", "momy"):
                    imp[key] = combat["fixed_mul"](imp[key], imp["friction"])
                imp["friction"] = source.friction
        require(imp["z"] == imp["floorz"] and not imp["momz"], "Corpse needs a vertical move")
        if not (imp["momx"] or imp["momy"]):
            imp.update(intflags=(imp["intflags"] | 2) & ~1, gear=0)
        action = state_entry = scream_draw = None
        if imp["tics"] != -1:
            imp["tics"] -= 1
            if not imp["tics"]:
                next_state = source.state(imp["state"])[-1]
                action = projectile.enter_state(imp, source, next_state)
                state_entry = next_state
                if action == "A_Fall":
                    imp["flags"] &= ~flags["MF_SOLID"]
                elif action == "A_Scream":
                    require(source.troop["deathsound"] == "sfx_bgdth1", "Corpse needs a different scream branch")
                    start, _ = projectile.callback_bounds(rows, IMP)
                    initial = rng_ingress[display]
                    rng = combat["VanillaRNG"](source, initial | {"seed": initial["seeds"]}, insurance=False)
                    projectile.replay_requests(rng, rows[:start])
                    rng.request("pr_scream")
                    scream_draw = rng.requests[-1]
                else:
                    require(action == "NULL", "Corpse needs an unsupported state action")
        compare_actor(imp, projectile.actor(rows, "callback-after", IMP), f"Corpse egress differs at {display}", omit=("snext",))
        journal = projectile.callback(rows, IMP)
        if move is not None:
            projectile.check_move(journal, move)
        else:
            require(not route.rows(journal, "TT_MOVE", "before"), "Unexpected corpse movement")
        require(ordered(journal, {"TT_ENTER_STATE"}) == ([] if state_entry is None else [["TT_ENTER_STATE", IMP, state_entry]]),
                f"Corpse state entry differs at {display}")
        require(ordered(journal, {"B4_STATE_ACTION"}) == ([] if action in (None, "NULL") else [["B4_STATE_ACTION", IMP, state_entry]]),
                f"Corpse action order differs at {display}")
        draws = ordered(journal, {"FS_RAND"})
        require([row[1:4] + row[-1:] for row in draws] == ([] if scream_draw is None else [scream_draw[:3] + scream_draw[-1:]]),
                f"Corpse RNG differs at {display}")
        history.append({"display": display, "actor": {k: v for k, v in imp.items() if k != "snext"},
                        "movement": move, "state_entry": state_entry, "action": action, "scream_draw": scream_draw})
    return history


def verify(study, iwad, reference, output):
    fixture = read(route.FIXTURE)
    sealed_trace = fixture["continuous_capture"]["logs"]["trace"]["sha256"]
    require(digest(reference.read_bytes()) == sealed_trace, "Retained ordered route reference differs from its pin")
    demo_receipt = fixture["demo1"]
    commands = demo_receipt["command_packets_hex"]
    attack_index = ATTACK - ancestry.FIRST
    control = commands.copy()
    require(control[attack_index] == "00000001", "Accepted trigger command differs")
    control[attack_index] = "00000000"
    _, original, demo = ancestry.patched_iwad(iwad, commands)
    _, _, no_attack = ancestry.patched_iwad(iwad, control)
    altered = queue.packet_cursor(ATTACK) + 3
    require(digest(demo) == demo_receipt["played_demo_sha256"] and demo[:altered] == no_attack[:altered]
            and demo[altered + 1:] == no_attack[altered + 1:] and (demo[altered], no_attack[altered]) == (1, 0),
            "The attack control must change exactly one byte")
    extension = demo[queue.packet_cursor(ancestry.LAST + 1):queue.packet_cursor(LAST + 1)]
    require(extension == bytes((LAST - ancestry.LAST) * 4), "Continuation must retain neutral commands")
    anchor, _ = stock_launcher.read_anchor(stock_launcher.ROOT)
    window = navigation_native._oracle(study).window
    canonical = output / "canonical.log.gz"
    control_trace = output / "without-attack.log.gz"
    frames, fingerprints, indexed, rng = focused_trace(canonical, demo, original, window, anchor["rng"])
    previous = ancestry.trace_blocks(reference, ancestry.LAST)
    next(previous)
    for expected, (display, rows) in zip(range(ancestry.ANCHOR, ancestry.LAST + 1), previous, strict=True):
        require(display == expected and ancestry.fingerprint(rows) == fingerprints[display],
                f"Source replay differs from the retained route at {expected}")
    require(indexed[ancestry.ANCHOR] == stock_launcher.ANCHOR_PINS[stock_launcher.INDEXED],
            "Source replay missed the stock frame 1020 anchor")
    controls, control_fingerprints, _, _ = focused_trace(control_trace, no_attack, original, window, anchor["rng"])
    require(all(fingerprints[display] == control_fingerprints[display] for display in range(ancestry.ANCHOR, ATTACK)),
            "The attack control diverged before the changed command")
    graph = combat_weapon.WeaponGraph(study)
    weapon = run_weapon(graph, frames, commands)
    idle = run_weapon(graph, controls, control)
    require(weapon[-1]["output"]["discharge"] and all(not frame["output"]["discharge"] for frame in idle),
            "Trigger and control did not produce distinct weapon requests")
    combat = load_combat(study)
    result, world, heads, actors, flags = shotcut(combat, frames[FIRE], rng[FIRE])
    identities = compare_shot(result, frames[FIRE])
    blood = blood_ticker(combat["source"], result["blood"], identities, frames)
    corpse = corpse_ticker(combat, result["imp"], world, heads, actors, flags, frames, rng)
    terminal = combat["source"].state_ids["S_TROO_DIE5"]
    stable = next(frame["display"] for frame in corpse if frame["actor"]["state"] == terminal)
    end = corpse[-1]["actor"]
    require(end["tics"] == -1 and not end["flags"] & (flags["MF_SOLID"] | flags["MF_SHOOTABLE"]),
            "The corpse did not become inert")
    control_imp = projectile.actor(controls[LAST], "tick-after", IMP)
    require(control_imp["health"] > 0 and all(not ordered(frame, {"FP_PELLET"}) for frame in controls.values()),
            "The cleared trigger did not preserve a live imp")
    impact = FIRE + 1
    require(route.one(frames[impact - 1], "FS_PLAYER", "tick-after", PLAYER)[16:18] == (67, 1)
            and route.one(frames[impact], "FS_PLAYER", "tick-after", PLAYER)[16:18] == (59, 0),
            "The original airborne projectile impact changed")
    return {"schema": "e1m4-route-imp-defeat-v1", "stock_gameplay_continuation_verified": False,
            "first_unported_stock_route_update": {"display": 1021, "actor": IMP, "action": "A_Chase"},
            "source_prefix_sha256": demo_receipt["preserved_header_and_packets_sha256"],
            "native_reference_sha256": sealed_trace, "native_reference_matched_through": ancestry.LAST,
            "played_demo_sha256": digest(demo), "trace_sha256": digest(canonical.read_bytes()),
            "command_extension": {"first_display": ancestry.LAST + 1, "last_display": LAST, "packet": "00000000"},
            "source_last_display": LAST, "indexed_sha256": indexed, "normalized_trace_sha256": fingerprints,
            "weapon_carry": weapon, "shotgun_discharge_display": FIRE, "shot": result,
            "blood_lifetimes": blood, "corpse_ticker": corpse, "permanent_corpse_display": stable,
            "projectile_hit_display": impact,
            "control": {"display": ATTACK, "command": control[attack_index], "trace_sha256": digest(control_trace.read_bytes()),
                        "played_demo_sha256": digest(no_attack), "imp": control_imp, "weapon_carry": idle},
            "cpu_scope": "Weapon packets from one source ingress. Shotgun and corpse movement from the causal 1143 source cut. "
                         "Death scream consumes surrounding thinker RNG classes from the independently generated source trace. "
                         "Blood and corpse actor comparisons exclude their sector-list successor."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "iwad", "reference", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--engine", type=Path, help="Capture fresh native traces with the pinned extended observer")
    args = parser.parse_args()
    iwad = args.iwad.read_bytes()
    if args.engine is not None:
        args.output.mkdir(parents=True, exist_ok=False)
        commands = read(route.FIXTURE)["demo1"]["command_packets_hex"]
        for capture in ("canonical", "without-attack"):
            patched, _, _ = ancestry.patched_iwad(iwad, commands)
            ancestry.run_engine(args.engine, patched, args.output / f"{capture}.log.gz", LAST)
            commands[ATTACK - ancestry.FIRST] = "00000000"
    platform.uname()
    sys.addaudithook(cpu_only)
    report = verify(args.study, iwad, args.reference, args.output)
    save_exact(args.output / "defeat.json", encode(report))


if __name__ == "__main__":
    main()
