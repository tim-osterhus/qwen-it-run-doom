"""Qualify the E1M4 lift and pickups at the native display 1102 cut on CPU."""

import argparse
from dataclasses import dataclass
import gzip
from hashlib import sha256
from importlib import import_module
from io import BytesIO
import json
from pathlib import Path
import runpy
import struct
import sys

from runtime import combat_queue_carry, stock_launcher
from runtime.stock_session import encode, require, save_exact
from stock_draw.qualify import cpu_only


FIRST, LAST = 1102, 1116
UNIT = 1 << 16
SPECIAL, NOSECTOR, PICKUP, COUNTITEM = 1, 1 << 3, 1 << 11, 1 << 23
MOTION = ("x", "y", "z", "angle", "momx", "momy", "momz", "floorz", "ceilingz", "dropoffz", "subsector")
ACTOR_FIELDS = (
    "id", "type", "x", "y", "z", "angle", "pitch", "momx", "momy", "momz", "floorz", "ceilingz", "dropoffz",
    "radius", "height", "subsector", "sprite", "frame", "state", "flags", "tics", "intflags", "health",
)
LINK_FIELDS = ("bnext", "snext")
HEIGHTS = ("floorz", "ceilingz", "dropoffz")
FIXTURE = stock_launcher.ROOT / "evidence/stock-cpu/e1m4-combat-native.json"
CANONICAL_TAIL = range(1149, 1173)


def canonical_command(display):
    if display in CANONICAL_TAIL:
        return "00000000"
    demo = json.loads(FIXTURE.read_bytes())["demo1"]
    require(demo["first_display"] <= display <= demo["last_display"], "Display is outside the canonical command stream")
    return demo["command_packets_hex"][display - demo["first_display"]]


def values(row):
    return tuple(map(int, row))


def source_inputs(study):
    study = study.resolve(strict=True)
    interactions = study / "freeplay-cpu/interactions"
    sys.path.insert(0, str(interactions))
    interaction = import_module("interaction")
    pickups = import_module("pickups")
    require(all(Path(module.__file__).resolve().parent == interactions for module in (interaction, pickups)),
            "Loaded a different portability interaction module")
    probe = runpy.run_path(str(study.parents[1] / "frame1000-tic/chase/probe.py"))
    lumps, _ = probe["read_wad"](interaction.IWAD, "E1M4")
    return interaction, pickups, probe, lumps


def trace_window(path, pin, first=FIRST, last=LAST, *, extra_tags=()):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == pin, "The independent continuous trace differs from the pinned capture")
    maximum_id, frame = 0, 0
    frames = {}
    tags = {"FS_ACTOR", "FS_PLAYER", "FP_PLAYER", "FS_SECTOR", "FS_CALL", "FS_STROBE", "FS_OTHER", "FS_DEMO",
            "TT_CAP", "TT_LINK", "TT_MOBJ", "TT_BLOCK", "TT_MOVE", "TT_LINE", "TT_THING", "B4_DISPATCH_RETIRED", "B4_THINKER_FREE",
            "B4_RESPAWN_ITEM", "N4_TAIL_RESPAWN", "N4_TAIL_RESPAWN_ACTION"}
    tags.update(extra_tags)
    with gzip.open(BytesIO(raw), "rt", encoding="ascii") as source:
        for line in source:
            tag = line.partition(" ")[0]
            if tag == "N4_TIC":
                frame = int(line.split()[1])
                if first <= frame <= last:
                    frames[frame] = []
                elif frame > last:
                    break
            elif first <= frame <= last and tag in tags:
                frames[frame].append(line.split())
            elif frame < first:
                if tag == "TT_LINK":
                    maximum_id = max(maximum_id, int(line.split()[2]))
                elif tag == "B4_THINKER_FREE":
                    maximum_id = max(maximum_id, int(line.split()[1]))
    require(list(frames) == list(range(first, last + 1)), "Missing tics in the independent trace window")
    return maximum_id + 1, frames


def rows(frame, tag, point):
    return [r[2:] for r in frame if r[:2] == [tag, point]]


def one(frame, tag, point, identity=None):
    match, = [r for r in rows(frame, tag, point) if identity is None or int(r[0]) == identity]
    return values(match)


def actors(frame, point):
    result = {int(row[0]): dict(zip(ACTOR_FIELDS, values(row), strict=False)) for row in rows(frame, "FS_ACTOR", point)}
    for row in rows(frame, "TT_MOBJ", point):
        identity = int(row[0])
        result[identity].update(zip(LINK_FIELDS, values(row[12:14]), strict=True))
        result[identity]["sector"] = int(row[11])
    return result


def sector_heights(frame, point):
    return {int(row[0]): values(row[1:3]) for row in rows(frame, "FS_SECTOR", point)}


def thinker_links(frame, point):
    return {int(who): values(rest) for who, *rest in rows(frame, "TT_LINK", point)}


def native_queue(frame, point):
    deathmatch, head, tail, capacity, queued, oldest = one(frame, "N4_TAIL_RESPAWN", point)
    fields = ("slot", "x", "y", "angle", "type", "options", "leveltime")
    return {"deathmatch": deathmatch, "head": head, "tail": tail, "capacity": capacity, "queued": queued,
            "oldest_queued_leveltime": oldest, "items": [dict(zip(fields, values(row), strict=True))
                                                        for row in rows(frame, "B4_RESPAWN_ITEM", point)]}


def linked_blocks(world, heads, actors):
    for x in range(world.width):
        for y in range(world.height):
            block = world.blocks[x, y] = []
            identity = heads.get(y * world.width + x, 0)
            while identity:
                require(len(block) < len(actors), f"Block link cycle at {(x, y)}")
                record = actors[identity]
                block.append(record)
                identity = record["bnext"]


def unlink_block(block, actor):
    index = block.index(actor)
    if index:
        block[index - 1]["bnext"] = actor["bnext"]
    block.pop(index)


def sector_chains(actors):
    visible = {who: actor for who, actor in actors.items() if not actor["flags"] & NOSECTOR}
    followers = {actor["snext"] for actor in visible.values()}
    chains = {}
    for head, actor in visible.items():
        if head in followers:
            continue
        room = actor["sector"]
        require(room not in chains, f"Multiple render list heads in sector {room}")
        chain = chains[room] = []
        current = head
        while current:
            require(len(chain) < len(visible), f"Render list cycle in sector {room}")
            record = visible[current]
            require(record["sector"] == room, f"Thing {current} is linked into the wrong sector")
            chain.append(record)
            current = record["snext"]
    return chains


def movement_ingress(player, command, interaction, level):
    require(not command["sidemove"] and not command["buttons"] & ~interaction.BT_USE,
            "Movement needs a separate command branch")
    player["angle"] = (player["angle"] + (command["angleturn"] << 16)) & 0xffffffff
    fine = player["angle"] >> 19
    factor = command["forwardmove"] * 2048 if player["z"] <= player["floorz"] else 0
    player["momx"] += interaction.fixed_mul(factor, level.sine[fine + 2048])
    player["momy"] += interaction.fixed_mul(factor, level.sine[fine])
    return tuple(player[key] for key in MOTION)


def commit_move(player, world, trial, x, y):
    unlink_block(world.blocks[world.cell(player)], player)
    player.update(x=x, y=y, **{key: trial[key] for key in (*HEIGHTS, "subsector")})
    destination = world.blocks[world.cell(player)]
    player["bnext"] = destination[0]["id"] if destination else 0
    destination.insert(0, player)


def finish_motion(player, interaction):
    if player["z"] <= player["floorz"]:
        for key in ("momx", "momy"):
            player[key] = interaction.fixed_mul(player[key], 59392)
    z = player["z"] + player["momz"]
    player["momz"] = (player["momz"] or -UNIT) - UNIT if z > player["floorz"] else 0
    player["z"] = max(z, player["floorz"])
    return tuple(player[key] for key in MOTION)


def native_motion(frame, point):
    row = dict(zip(ACTOR_FIELDS, one(frame, "FS_ACTOR", point, 1), strict=False))
    return tuple(row[key] for key in MOTION)


def slide_wall(player, world, level, interaction):
    x, y, r, dx, dy = (player[key] for key in ("x", "y", "radius", "momx", "momy"))
    lead_x, lead_y = (r if step > 0 else -r for step in (dx, dy))
    best = None
    for corner_x, corner_y in ((x + lead_x, y + lead_y), (x - lead_x, y + lead_y), (x + lead_x, y - lead_y)):
        end_x, end_y = corner_x + dx, corner_y + dy
        start_x = corner_x + UNIT if (corner_x - level.origin_x) % interaction.BLOCK == 0 else corner_x
        start_y = corner_y + UNIT if (corner_y - level.origin_y) % interaction.BLOCK == 0 else corner_y
        ray = (start_x, start_y, end_x - start_x, end_y - start_y)
        cells = interaction.path_cells(level, start_x, start_y, end_x, end_y)
        for identity in dict.fromkeys(line for cell in cells for line in level.cell_lines(*cell, True)):
            line = level.lines[identity]
            side = interaction.side_of
            if max(abs(ray[2]), abs(ray[3])) > 16 * UNIT:
                lx, ly, ldx, ldy = line.divline
                sides = side(lx, ly, ray, True), side(lx + ldx, ly + ldy, ray, True)
            else:
                sides = side(start_x, start_y, line.divline), side(end_x, end_y, line.divline)
            if sides[0] == sides[1]:
                continue
            frac = interaction.intercept_fraction(ray, line.divline)
            if not 0 <= frac <= UNIT or (best and frac >= best[0]):
                continue
            if line.back is None:
                if side(x, y, line.divline):
                    continue
            else:
                front, back = world.sectors[line.front], world.sectors[line.back]
                ceiling, floor = min(front[1], back[1]), max(front[0], back[0])
                if ceiling - max(floor, player["z"]) >= player["height"] and floor - player["z"] <= 24 * UNIT:
                    continue
            best = (frac, identity)
    require(best is not None, "Slide needs a separate stair-step branch")
    return best


def slide_player(player, world, level, interaction, move):
    fraction, line_id = slide_wall(player, world, level, interaction)
    x, y, dx, dy = (player[key] for key in ("x", "y", "momx", "momy"))
    near = fraction - 0x800
    mul = interaction.fixed_mul
    if near > 0:
        require(move(x + mul(dx, near), y + mul(dy, near)), "Slide approach blocked before the wall")
    remainder = UNIT - fraction
    _, _, line_dx, line_dy = level.lines[line_id].divline
    require(not line_dx or not line_dy, "Slide needs a separate diagonal wall branch")
    player["momx"] = mul(dx, remainder) if line_dx else 0
    player["momy"] = mul(dy, remainder) if line_dy else 0
    require(move(player["x"] + player["momx"], player["y"] + player["momy"]), "Slide continuation is blocked")
    return {"line": line_id, "fraction": fraction}


def anchored_motion(study, trace_path, historical):
    """Carry the anchored player and door projection to the lift trigger."""
    anchor, _ = stock_launcher.read_anchor(stock_launcher.ROOT)
    verification = json.loads(FIXTURE.read_bytes())
    commands = verification["demo1"]["command_packets_hex"]
    first = verification["demo1"]["first_display"]
    trace_pin = verification["continuous_capture"]["logs"]["trace"]["sha256"]
    interaction, _, probe, lumps = source_inputs(study)
    level = interaction.Level.load()
    doors = interaction.Interaction(level, anchor)
    actors = {int(name): thinker["state"].copy() for name, thinker in anchor["thinkers"].items()
              if thinker["kind"] == "mobj"}
    player = actors[anchor["player"]["id"]]
    sectors = {int(name): (sector["floorheight"], sector["ceilingheight"]) for name, sector in anchor["sectors"].items()}
    world = probe["Map"](lumps, sectors, {})
    world.lines = [line[:5] + (0,) + line[6:] for line in world.lines]
    linked_blocks(world, {int(cell): head for cell, head in anchor["block_heads"].items()}, actors)
    projected = {}
    queue = historical["queue"] | {"deathmatch": historical["deathmatch"]}
    for display in range(first, FIRST):
        command = commands[display - first]
        cmd = stock_launcher.command_fields(command)
        pre = tuple(player[key] for key in MOTION)
        ingress = movement_ingress(player, cmd, interaction, level)
        use_events = doors.use(player, cmd["buttons"])
        attempts = []

        def move(x, y):
            trial = {}
            accepted = world.position(player.copy(), x, y, trial, player=True)
            attempts.append((x, y, accepted, trial))
            if accepted:
                for line_id in trial["contacts"]:
                    line = level.lines[line_id]
                    side = interaction.side_of
                    require(not line.special or side(player["x"], player["y"], line.divline) == side(x, y, line.divline),
                            f"Prefix crossed special {line.special} before the first use at {display}")
                commit_move(player, world, trial, x, y)
            return accepted

        slide = None
        if not move(player["x"] + player["momx"], player["y"] + player["momy"]):
            slide = slide_player(player, world, level, interaction, move)
        egress = finish_motion(player, interaction)
        door_events = doors.tick_doors()
        changed_sectors = {row[2] for row in door_events}
        for sector in changed_sectors:
            world.sectors[sector] = doors.sectors[sector]
        projected[display] = (pre, ingress, egress, attempts, slide, use_events, door_events)
    stop = next(reversed(projected))
    _, frames = trace_window(trace_path, trace_pin, first, stop)
    proof = []
    door_activations = []
    for display, (pre, ingress, egress, attempts, slide, use_events, door_events) in projected.items():
        native = frames[display]
        require(pre == native_motion(native, "tick-before") and ingress == native_motion(native, "callback-before"),
                f"Carried pose or thrust differs at display {display}")
        require(queue == native_queue(native, "tick-before") == native_queue(native, "tick-after"),
                f"Unexpected queue change in the anchored motion prefix at display {display}")
        begin = native.index(["FS_CALL", "before", "1", "mobj"])
        end = native.index(["FS_CALL", "after", "1", "mobj"])
        callback = native[begin:end]
        starts = [i for i, row in enumerate(callback) if row[:2] == ["TT_MOVE", "before"]]
        ends = [i for i, row in enumerate(callback) if row[:2] == ["TT_MOVE", "after"]]
        observed_moves = []
        for start, end, (x, y, accepted, trial) in zip(starts, ends, attempts, strict=True):
            attempt, result = callback[start:end], callback[end]
            require(values(attempt[0][2:]) == (1, 0, x, y, 1) and int(result[2]) == accepted,
                    f"Move attempt differs at display {display}")
            require(trial["things"] == [int(row[1]) for row in attempt if row[0] == "TT_THING"]
                    and trial["lines"] == [int(row[1]) for row in attempt if row[0] == "TT_LINE"],
                    f"Ordered block contacts differ at display {display}")
            observed_moves.append({"x": x, "y": y, "accepted": accepted, "contacts": trial["contacts"],
                                   "thing_checks": len(trial["things"]), "line_checks": len(trial["lines"])})
        require(egress == native_motion(native, "callback-after") == native_motion(native, "tick-after"),
                f"Carried move egress differs at display {display}")
        for event in door_events:
            _, phase, sector, *_, ceiling, _ = event
            require(ceiling == sector_heights(native, f"tick-{phase}")[sector][1],
                    f"Carried door ceiling differs at display {display}")
        door_activations.extend(" ".join(map(str, ("FP_SPECIAL", display - 1, *event[1:])))
                                for event in use_events if event[0] == "SPECIAL")
        proof.append({"display": display, "moves": observed_moves, "slide": slide, "player_motion": dict(zip(MOTION, egress)),
                      "door_events": door_events, "use_events": use_events})
    require(door_activations == [row for row in verification["observations"]["ordered_event_rows_in_command_window"]
                                 if row.startswith("FP_SPECIAL ")], "Anchored use dispatch differs")
    final_doors = [{"state": vars(door), "heights": doors.sectors[sector],
                    "id": max(map(int, anchor["thinkers"])) + 1} for sector, door in doors.doors.items()]
    return {"schema": "doom-e1m4-anchored-motion-prefix-v1", "anchor_sha256": stock_launcher.ANCHOR_PINS[stock_launcher.CARRY],
            "native_trace_sha256": trace_pin, "scope": "player motion, axis-aligned slide, and manual door geometry", "frames": proof,
            "final_queue": queue, "next_command": {"display": stop + 1, "bytes": commands[stop + 1 - first]},
            "final_doors": final_doors,
            "terminal_motion_sha256": sha256(encode(proof[-1]["player_motion"])).hexdigest(),
            "stock_execution_verified": False}


class Thinkers:
    def __init__(self, frame, next_id):
        self.links = thinker_links(frame, "tick-before")
        self.tail, self.head = one(frame, "TT_CAP", "tick-before")
        self.kinds = {int(row[0]): kind for tag, kind in (("FS_ACTOR", "mobj"), ("FS_STROBE", "strobe"), ("FS_OTHER", "other"))
                      for row in rows(frame, tag, "tick-before")}
        self.next_id = next_id
        self.pending = set()

    def append(self, kind="other"):
        identity = self.next_id
        self.next_id += 1
        prev, _, refs = self.links[self.tail]
        self.links[self.tail] = prev, identity, refs
        self.links[identity] = self.tail, 0, 0
        self.kinds[identity] = kind
        self.tail = identity
        return identity

    def remove(self, identity):
        prev, following, refs = self.links[identity]
        if refs:
            return False
        if prev:
            p_prev, _, p_refs = self.links[prev]
            self.links[prev] = p_prev, following, p_refs
        else:
            self.head = following
        if following:
            _, n_next, n_refs = self.links[following]
            self.links[following] = prev, n_next, n_refs
        else:
            self.tail = prev
        self.pending.remove(identity)
        del self.links[identity], self.kinds[identity]
        return True

    def run(self, phase):
        journal = []
        identity = self.head
        while identity:
            kind = "remove" if identity in self.pending else self.kinds[identity]
            journal.append(["FS_CALL", "before", str(identity), kind])
            _, following, _ = self.links[identity]
            if kind == "remove" and self.remove(identity):
                journal.extend((["B4_THINKER_FREE", str(identity)], ["B4_DISPATCH_RETIRED", str(identity)]))
                identity = following
                continue
            phase(identity)
            journal.append(["FS_CALL", "after", str(identity), kind])
            _, following, _ = self.links[identity]
            identity = following
        return journal


@dataclass
class Lift:
    line: int
    sector: int
    low: int
    high: int
    speed: int = 4 * UNIT
    wait: int = 35 * 3
    status: str = "down"
    countdown: int = 0

class LiftWindow:
    def __init__(self, modules, anchor, queue, next_id, initial, prefix=None):
        self.interaction, self.pickups, self.probe, self.lumps = modules
        self.level = self.interaction.Level.load()
        self.queue = queue
        self.thinkers = Thinkers(initial, next_id)
        self.lift = self.lift_id = None
        self.player = actors(initial, "tick-before")[1]
        self.door = None
        if prefix is not None:
            player_motion = prefix["frames"][-1]["player_motion"]
            require(player_motion == {key: self.player[key] for key in MOTION},
                    "Anchored prefix player output differs from the lift ingress")
            self.player.update(player_motion)
            door, = prefix["final_doors"]
            self.door = self.interaction.Door(**door["state"])
            self.door_height = tuple(door["heights"])
            self.door_id = door["id"]
            require(self.thinkers.kinds[self.door_id] == "other", "Anchored door thinker absent at the lift ingress")
        first_player = one(initial, "FS_PLAYER", "tick-before", 1)
        require((first_player[16], first_player[17], first_player[23]) ==
                tuple(anchor["player"][key] for key in ("health", "armorpoints", "bonuscount")),
                "The held-out inventory fields differ from the accepted stock carry")
        self.inventory = dict(zip(("health", "armorpoints", "armortype", "bonuscount", "itemcount"),
                                  (first_player[16], first_player[17], 0, first_player[23], 0), strict=True))
        self.spawnpoints = {row[:3]: row for row in struct.iter_unpack("<5h", self.lumps["THINGS"])}
        self.carried_pickups = {}
        self.events = []
        self.attempts = []

    def sample_world(self, frame):
        external = actors(frame, "tick-before")
        if self.frame > LAST:
            # An intervening enemy callback may change a link beside the player.
            # The player's own pose and next movement remain carried.
            self.player.update({key: external[1][key] for key in LINK_FIELDS})
        external[1] = self.player
        for identity, actor in self.carried_pickups.items():
            require(all(external[identity][key] == actor[key] for key in HEIGHTS + ("z",)),
                    f"Pickup {identity} ingress differs from its carried lift height")
            self.carried_pickups[identity] = external[identity] = external[identity] | {
                key: actor[key] for key in HEIGHTS + ("z",)}
        self.actors = external
        sectors = sector_heights(frame, "tick-before")
        if self.lift is not None:
            sector = self.lift.sector
            require(sectors[sector][0] == self.floor, "Lift ingress differs from the carried floor")
            sectors[sector] = self.floor, sectors[sector][1]
        if self.door is not None:
            require(sectors[self.door.sector] == self.door_height, "Door ingress differs from its carried geometry")
            sectors[self.door.sector] = self.door_height
        self.world = self.probe["Map"](self.lumps, sectors, {})
        # The shared collision checker handles the geometry. Crossing actions
        # use the live specials after an accepted move.
        self.world.lines = [line[:5] + (0,) + line[6:] for line in self.world.lines]
        heads = {int(cell): int(head) for cell, head in rows(frame, "TT_BLOCK", "tick-before")}
        linked_blocks(self.world, heads, external)
        self.sector_lists = sector_chains(external)
        self.touched_cells, self.touched_sectors = set(), set()

    def unlink_sector(self, actor):
        sector = actor["sector"]
        chain = self.sector_lists[sector]
        index = chain.index(actor)
        if index:
            chain[index - 1]["snext"] = actor["snext"]
        chain.pop(index)
        self.touched_sectors.add(sector)

    def touch(self, actor, x, y, phase):
        for cell in self.world.cells(x, y, actor["radius"] + self.probe["MAX_RADIUS"]):
            block = self.world.blocks[cell]
            for candidate in tuple(block):
                if not candidate["flags"] & SPECIAL:
                    continue
                if candidate["sprite"] not in self.pickups.SPRITES:
                    require(max(abs(candidate["x"] - x), abs(candidate["y"] - y)) >= candidate["radius"] + actor["radius"],
                            f"Contact needs an unadmitted pickup sprite {candidate['sprite']}")
                    continue
                contact = self.pickups.Contact(
                    **{k: candidate[k] for k in ("sprite", "x", "y", "z", "radius")},
                    trial_x=x, trial_y=y, player_z=actor["z"], player_radius=actor["radius"], player_height=actor["height"],
                    mobj_health=actor["health"], **self.inventory, count_item=int(bool(candidate["flags"] & COUNTITEM)),
                    maxhealth=100, maxhealthbonus=200, max_armor=200,
                )
                status, effects = contact.apply()
                identity = candidate["id"]
                if status != "xy_miss":
                    self.attempts.append({"display": self.frame, "phase": phase, "id": identity, "status": status,
                                          "delta_z": candidate["z"] - actor["z"]})
                if effects is None:
                    continue
                _, _, _, _, health, mobj_health, armor, armortype, bonuscount, itemcount = effects
                self.inventory.update(health=health, armorpoints=armor, armortype=armortype,
                                      bonuscount=bonuscount, itemcount=itemcount)
                actor["health"] = mobj_health
                spawnpoint = self.spawnpoints[candidate["x"] // UNIT, candidate["y"] // UNIT,
                                              (candidate["angle"] >> 30) * 90]
                require(combat_queue_carry.eligible(candidate["type"], candidate["flags"]),
                        f"Pickup {identity} has an unadmitted respawn rule")
                self.queue = combat_queue_carry.append_item(self.queue, spawnpoint, self.frame - 1) | {
                    "deathmatch": self.queue["deathmatch"]}
                self.thinkers.pending.add(identity)
                self.carried_pickups.pop(identity, None)
                unlink_block(block, candidate)
                self.touched_cells.add(cell)
                self.unlink_sector(candidate)
                self.events.append({"display": self.frame, "phase": phase, "id": identity,
                                    "fields": [self.frame - 1, candidate["type"], *effects]})

    def position(self, actor, x, y, phase):
        is_player = actor["id"] == 1
        if is_player:
            require(actor["flags"] & PICKUP, "Live fixture actor cannot collect specials")
            self.touch(actor, x, y, phase)
        cells = self.world.cells(x, y, actor["radius"] + self.probe["MAX_RADIUS"])
        suppressed = [thing for cell in cells for thing in self.world.blocks[cell] if thing["flags"] & SPECIAL]
        for thing in suppressed:
            thing["flags"] ^= SPECIAL
        trial = {}
        try:
            accepted = self.world.position(actor.copy(), x, y, trial, player=is_player)
        finally:
            for thing in suppressed:
                thing["flags"] ^= SPECIAL
        return accepted, trial

    def player_step(self):
        p = self.player
        self.movement_ingress = movement_ingress(p, self.command, self.interaction, self.level)
        self.player_moves = []

        def move(x, y):
            accepted, trial = self.position(p, x, y, "player-xy")
            self.player_moves.append((x, y, int(accepted)))
            if accepted:
                self.cross(p, {"x": x, "y": y}, trial["contacts"])
                self.touched_cells.add(self.world.cell(p))
                self.unlink_sector(p)
                commit_move(p, self.world, trial, x, y)
                self.touched_cells.add(self.world.cell(p))
                sector = p["sector"] = trial["sector"]
                chain = self.sector_lists.setdefault(sector, [])
                p["snext"] = chain[0]["id"] if chain else 0
                chain.insert(0, p)
                self.touched_sectors.add(sector)
            return accepted

        self.slide = None
        if not move(p["x"] + p["momx"], p["y"] + p["momy"]):
            self.slide = slide_player(p, self.world, self.level, self.interaction, move)
        self.player_links_after_move = (p["sector"], p["bnext"], p["snext"])
        self.movement_egress = finish_motion(p, self.interaction)

    def cross(self, old, new, lines):
        for line_id in reversed(lines):
            line = self.level.lines[line_id]
            if line.special in (0, 62):  # Special 62 is dispatched by use, not crossing.
                continue
            side = self.interaction.side_of
            if side(old["x"], old["y"], line.divline) == side(new["x"], new["y"], line.divline):
                continue
            require(line.special == 88, f"Unadmitted crossing special {line.special}")
            sector, = [i for i, row in enumerate(struct.iter_unpack("<hh8s8shhh", self.lumps["SECTORS"]))
                       if row[-1] == line.tag]
            if self.lift is not None:
                require(sector == self.lift.sector, "Crossing targets a second lift sector")
                continue
            self.floor = self.world.sectors[sector][0]
            low = min(self.world.sectors[i][0] for i in (sector, *self.level.neighbors[sector]))
            self.lift = Lift(line_id, sector, low, self.floor)
            self.lift_id = self.thinkers.append()

    def lift_step(self):
        lift = self.lift
        if self.frame == FIRST:
            self.carried_pickups = {who: actor for who, actor in self.actors.items()
                                    if actor["flags"] & SPECIAL and self.world.leaf_sectors[actor["subsector"]] == lift.sector}
        self.floor -= lift.speed
        require(self.floor >= lift.low, "The fixture continues beyond the descending lift")
        self.world.sectors[lift.sector] = self.floor, self.world.sectors[lift.sector][1]
        boundary = [line[:4] for line in self.world.lines if lift.sector in line[-2:]]
        ox, oy = self.world.origin
        padding = self.probe["MAX_RADIUS"]
        left = (min(min(x, u) for x, _, u, _ in boundary) - ox - padding) >> 23
        right = (max(max(x, u) for x, _, u, _ in boundary) - ox + padding) >> 23
        bottom = (min(min(y, v) for _, y, _, v in boundary) - oy - padding) >> 23
        top = (max(max(y, v) for _, y, _, v in boundary) - oy + padding) >> 23
        for x in range(left, right + 1):
            for y in range(bottom, top + 1):
                for actor in tuple(self.world.blocks[x, y]):
                    if actor["id"] != 1 and actor["id"] not in self.carried_pickups:
                        continue
                    on_floor = actor["z"] == actor["floorz"]
                    _, trial = self.position(actor, actor["x"], actor["y"], "lift-height")
                    actor.update({key: trial[key] for key in HEIGHTS})
                    actor["z"] = actor["floorz"] if on_floor else min(actor["z"], actor["ceilingz"] - actor["height"])

    def step(self, frame, fixture, cmd, *, actor_step=None):
        self.frame = frame
        self.command = cmd
        require(not cmd["sidemove"] and not cmd["buttons"], "The lift fixture needs a separate command branch")
        self.sample_world(fixture)
        self.inventory["bonuscount"] = max(0, self.inventory["bonuscount"] - 1)

        def phase(identity):
            if identity == 1:
                self.player_step()
            elif identity == self.lift_id:
                self.lift_step()
            elif self.door is not None and identity == self.door_id:
                floor, ceiling = self.door_height
                ceiling, active = self.door.tick(floor, ceiling)
                require(active, "Continuing prefix reached the door retirement branch")
                self.door_height = self.world.sectors[self.door.sector] = (floor, ceiling)
            elif actor_step is not None and self.thinkers.kinds[identity] == "mobj":
                actor_step(identity)

        return self.thinkers.run(phase)


def qualify(study, trace_path, historical, prefix=None):
    native = json.loads(FIXTURE.read_bytes())
    anchor, _ = stock_launcher.read_anchor(stock_launcher.ROOT)
    last = 1135 if prefix is not None else LAST
    next_id, frames = trace_window(trace_path, native["continuous_capture"]["logs"]["trace"]["sha256"], FIRST,
                                   last + int(prefix is not None))
    boundary = frames.pop(last + 1) if prefix is not None else None
    queue = historical["queue"] | {"deathmatch": historical["deathmatch"]}
    if prefix is not None:
        require(prefix["next_command"]["display"] == FIRST and prefix["final_queue"] == queue,
                "Anchored prefix queue or cursor differs from the lift ingress")
        queue = prefix["final_queue"]
    stage = LiftWindow(source_inputs(study), anchor, queue, next_id, frames[FIRST], prefix)
    ingress = {key: stage.player[key] for key in MOTION}
    expected_journal = {"FS_CALL", "B4_THINKER_FREE", "B4_DISPATCH_RETIRED"}
    post_rows = []
    for frame, fixture in frames.items():
        require(stage.thinkers.links == thinker_links(fixture, "tick-before")
                and stage.queue == native_queue(fixture, "tick-before"),
                f"The carried thinker links or queue differ before display {frame}")
        command = native["demo1"]["command_packets_hex"][frame - native["demo1"]["first_display"]]
        journal = stage.step(frame, fixture, stock_launcher.command_fields(command))
        require(journal == [row for row in fixture if row[0] in expected_journal],
                f"The thinker dispatch or retirement order differs at display {frame}")
        require(stage.thinkers.links == thinker_links(fixture, "tick-after"),
                f"The thinker chain differs at display {frame}")
        require(stage.queue == native_queue(fixture, "tick-after")
                and ["N4_TAIL_RESPAWN_ACTION", "skip-deathmatch"] in fixture,
                f"The queue differs at display {frame}")
        final_sectors = sector_heights(fixture, "tick-after")
        require(stage.floor == final_sectors[stage.lift.sector][0],
                f"The carried lift floor differs at display {frame}")
        if stage.door is not None:
            require(stage.door_height == final_sectors[stage.door.sector], f"Door geometry differs after display {frame}")
        after = actors(fixture, "tick-after")
        observed_links = one(fixture, "TT_MOBJ", "callback-after", 1)[11:14]
        require(stage.player_links_after_move == observed_links, f"Player relink differs at display {frame}")
        if frame <= LAST:
            block_heads = {int(cell): int(head) for cell, head in rows(fixture, "TT_BLOCK", "tick-after")}
            render_lists = sector_chains(after)
            for x, y in stage.touched_cells:
                block = stage.world.blocks[x, y]
                head = block[0]["id"] if block else 0
                require(head == block_heads.get(y * stage.world.width + x, 0)
                        and all(actor["bnext"] == after[actor["id"]]["bnext"] for actor in block),
                        f"Block unlink or relink differs at {(x, y)} on display {frame}")
            for sector in stage.touched_sectors:
                ids = [actor["id"] for actor in stage.sector_lists.get(sector, [])]
                require(ids == [actor["id"] for actor in render_lists.get(sector, [])],
                        f"Sector unlink or relink differs at {sector} on display {frame}")
        for point, observed, fields in (("callback-before", stage.movement_ingress, MOTION),
                                        ("callback-after", stage.movement_egress, MOTION)):
            row = dict(zip(ACTOR_FIELDS, one(fixture, "FS_ACTOR", point, 1), strict=False))
            require(observed == tuple(row[key] for key in fields), f"Player {point} movement differs at display {frame}")
        for identity, actor in ({1: stage.player} | stage.carried_pickups).items():
            fields = HEIGHTS + ("z",)
            got = tuple(actor[key] for key in fields)
            expected = tuple(after[identity][key] for key in fields)
            require(got == expected, f"Thing {identity} height clip differs at display {frame}: {got} != {expected}")
        player = one(fixture, "FS_PLAYER", "tick-after", 1)
        require(tuple(stage.inventory[key] for key in ("health", "armorpoints", "bonuscount")) ==
                (player[16], player[17], player[23]), f"Pickup effects differ at display {frame}")
        post_rows.append({"display": frame, "floor": stage.floor, "player_motion": dict(zip(MOTION, stage.movement_egress)),
                          "inventory": stage.inventory.copy(), "queue": stage.queue,
                          "door_heights": stage.door_height if stage.door is not None else None,
                          "dispatch_sha256": sha256(encode(journal)).hexdigest(), "journal_rows": len(journal),
                          "dispatches": sum(row[:2] == ["FS_CALL", "before"] for row in journal),
                          "retired": [int(row[1]) for row in journal if row[0] == "B4_THINKER_FREE"]})
    observed = [values(row.split()[1:]) for row in native["observations"]["ordered_event_rows_in_command_window"]
                if row.startswith("FP_PICKUP ")]
    ammo = (100, 10, 0)  # The held-out movement cut has no ammo changes.
    require([(*event["fields"], *ammo) for event in stage.events] == observed, "Ordered pickup callback fields differ")
    require(stage.events[0]["phase"] == "lift-height" and stage.events[1]["phase"] == stage.events[2]["phase"] == "player-xy",
            "Pickup phases changed")
    misses = [row for row in stage.attempts if row["id"] == stage.events[0]["id"]
              and row["display"] == stage.events[0]["display"] and row["phase"] == "player-xy"]
    require(len(misses) == 1 and misses[0]["status"] == "z_miss", "Early contact incorrectly collects the armor")
    source = "accepted 1020 player motion through the anchored prefix" if prefix else "native display 1102 player ingress"
    next_boundary = None
    if boundary is not None:
        frame = last + 1
        command = native["demo1"]["command_packets_hex"][frame - native["demo1"]["first_display"]]
        stage.step(frame, boundary, stock_launcher.command_fields(command))
        begin = boundary.index(["FS_CALL", "before", "1", "mobj"])
        end = boundary.index(["FS_CALL", "after", "1", "mobj"])
        attempts = boundary[begin:end]
        observed = [(int(before[4]), int(before[5]), int(after[2])) for before, after in zip(
            (row for row in attempts if row[:2] == ["TT_MOVE", "before"]),
            (row for row in attempts if row[:2] == ["TT_MOVE", "after"]), strict=True)]
        require(stage.player_moves == observed and stage.movement_egress == native_motion(boundary, "callback-after"),
                "First post-lift wall slide differs")
        new_id, = thinker_links(boundary, "tick-after").keys() - stage.thinkers.links.keys()
        row = one(boundary, "FS_ACTOR", "tick-after", new_id)
        next_boundary = {"display": frame, "verified_player_slide": stage.slide, "verified_player_move_attempts": observed,
                         "unmodeled_thinker_allocation": {"id": new_id, "type": row[1], "source_id": row[27]}}
    return {"schema": "doom-e1m4-lift-window-v1", "scope": "CPU player motion, lift and pickup lifecycle",
            "anchor_sha256": stock_launcher.ANCHOR_PINS[stock_launcher.CARRY], "source": source,
            "external_inputs": "Native ancillary actor records, block links and non-lift sector geometry at each display",
            "ingress_motion_sha256": sha256(encode(ingress)).hexdigest(), "ingress_queue": queue,
            "native_trace_sha256": native["continuous_capture"]["logs"]["trace"]["sha256"],
            "lift": {"id": stage.lift_id, **vars(stage.lift)}, "frames": post_rows, "pickups": stage.events,
            "phase_order_control": misses[0], "next_boundary": next_boundary, "stock_execution_verified": False}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--study", type=Path, required=True)
    cli.add_argument("--trace", type=Path, required=True)
    cli.add_argument("--queue", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    scope = cli.add_mutually_exclusive_group()
    scope.add_argument("--anchored-motion", action="store_true", help="Check the accepted-anchor motion prefix")
    scope.add_argument("--continue-lift", action="store_true", help="Feed the anchored player and queue through the lift window")
    args = cli.parse_args()
    sys.addaudithook(cpu_only)
    historical = json.loads(args.queue.read_bytes())
    require(historical["schema"] == combat_queue_carry.SCHEMA and historical["frame"] == 1020
            and historical["source_sha256"]["stock_carry"] == stock_launcher.ANCHOR_PINS[stock_launcher.CARRY],
            "Expected the independently recovered queue for the accepted stock anchor")
    if args.anchored_motion or args.continue_lift:
        prefix = anchored_motion(args.study, args.trace, historical)
        if args.continue_lift:
            receipt = {"prefix": prefix, "lift": qualify(args.study, args.trace, historical, prefix)}
        else:
            receipt = prefix
    else:
        receipt = qualify(args.study, args.trace, historical)
    save_exact(args.output, encode(receipt | {"historical_queue_sha256": sha256(args.queue.read_bytes()).hexdigest()}))


if __name__ == "__main__":
    main()
