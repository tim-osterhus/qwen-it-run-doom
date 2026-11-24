"""Use and advance a compatibility-3 normal door from the live E1M4 carry."""

from contextlib import contextmanager
from dataclasses import dataclass, replace
from unittest.mock import patch

import numpy as np

from runtime import combat_collision_stock as collision, combat_door as door
from runtime import combat_intercept_order_stock as order, combat_ray_fraction_stock as division
from runtime import combat_ray_stock as ray, combat_route_carry as carry
from runtime.combat_discharge_world import box_crosses_line, stamp_hash
from runtime.stock_session import require


UNIT = 1 << 16
USE_ACTION = "T_VerticalDoor"
DOOR_PORT = "door_ticker"
BOX_PORT = "collision_box"
HEIGHT_FIELDS = (*carry.HEIGHTS, "z", "gear")
MF_DROPPED = 1 << 17
MIF_FALLING, MAXGEAR = 1, 22


@dataclass(frozen=True)
class DoorRequest:
    epoch: int
    actor: int
    action: str = USE_ACTION


class DoorPorts:
    """Use the previously qualified stock request layouts without changing their rows."""

    def __init__(self, study):
        determinants = ray.RayGraph(study)
        self.port = determinants.port
        self.fraction = division.FractionGraph(self.port)
        self.door = door.DoorGraph(study)
        geometries = (("ray_determinants", determinants, ray.OUTPUTS),
                      ("ray_fractions", self.fraction, division.OUTPUTS),
                      ("ray_order", order.InterceptOrderGraph(study), order.OUTPUTS))
        self.kernels = {name: (graph.circuit, graph.stages, fields) for name, graph, fields in geometries}
        self.kernels[DOOR_PORT] = (self.door.circuit, door.STAGES, door.OUTPUT_LANES)
        self.kernels[BOX_PORT] = (collision.box_kernel(self.port), collision.BOX_STAGES, collision.BOX_OUTPUT)

    def parts(self):
        """Supply these ports to the existing Requests bundle compiler."""
        return [(name, kernel, ((name, stages, fields),)) for name, (kernel, stages, fields) in self.kernels.items()]

    def packet(self, role, words, *, reverse=False):
        kernel, stages, fields = self.kernels[role]
        packet = self.port.evaluate_packet(kernel, stages, fields, words, reverse, full=True)
        count = len(fields)
        require(packet.shape == (self.port.stock.HEAD,) and packet.dtype == np.dtype("<f2")
                and packet[count] == 1 and not packet[count + 1:].any(), f"Malformed stock {role} packet")
        values = packet[:count].astype(np.float32) * 256
        require(np.all(np.isfinite(values)) and np.all(values == np.trunc(values)), f"Invalid stock {role} fields")
        return packet, dict(zip(fields, map(int, values), strict=True))

    def cpu(self, role, words, *, reverse=False):
        return self.packet(role, words, reverse=reverse)[1]

    def step(self, operands, invoke):
        values = invoke(DOOR_PORT, self.door.inputs(operands))
        require(values.keys() == set(door.OUTPUT_LANES), "Unexpected live door terminal fields")
        ceiling, direction, countdown, active = (values[name] for name in door.OUTPUT_LANES)
        require(all(type(value) is int for value in values.values())
                and 0 <= ceiling <= 255 and 0 <= direction <= 2 and 0 <= countdown <= 255 and active in (0, 1),
                "Unexpected live door terminal values")
        return {"ceilingheight": ceiling * UNIT, "direction": direction - 1,
                "topcountdown": countdown, "active": active}


def stamp(world, lines):
    world["validcount"] += 1
    validcount = world["validcount"]
    for line in lines:
        world["line_stamps"][line] = validcount
    world["scratch"]["line_stamps_sha256_i32le"] = stamp_hash(world["line_stamps"])
    return validcount


def sector_opening(sectors, front, back):
    floor, ceiling = sectors[front]
    back_floor, back_ceiling = sectors[back]
    return max(floor, back_floor), min(ceiling, back_ceiling), min(floor, back_floor)


class DoorLive:
    def __init__(self, study):
        self.source, _, self.probe, self.lumps = carry.source_inputs(study)
        self.level = self.source.Level.load()
        self.ports = DoorPorts(study)

    @contextmanager
    def scheduler(self, thinker, invoke, journal):
        """Use the stock special selection row and dispatch the typed door service in place."""
        actor_words = thinker.actor_words
        run_thinkers = thinker.run_thinkers

        def encode_record(record, config, states, phase, target):
            if record["kind"] != "door":
                return actor_words(record, config, states, phase, target)
            require(phase == "start" and target is None and record["state"]["id"] == record["id"],
                    "Door must enter through the generic special operation")
            return {"id": record["id"], "strobe": 1}

        def run(world, callback, **kwargs):
            requests = {}

            def dispatch(request, live):
                record = live["thinkers"][str(request.actor)]
                if record["kind"] != "door":
                    return callback(request, live)
                require(request.action == "T_StrobeFlash" and request not in requests
                        and request.source_state is None and request.prior_state is None,
                        "Door selected an incompatible stock thinker operation")
                typed = replace(request, action=USE_ACTION)
                outcome = self.step(typed, live, invoke)
                require(not outcome["pending_retirement"], "Door retirement needs a pending-thinker dispatcher")
                journal.append(outcome)
                requests[request] = typed
                return thinker.CallbackResult()

            trace = run_thinkers(world, dispatch, **kwargs)
            trace.callbacks[:] = [requests.get(request, request) for request in trace.callbacks]
            return trace

        with patch.multiple(thinker, actor_words=encode_record, run_thinkers=run):
            yield

    def sectors(self, world):
        return {int(identity): (row["floorheight"], row["ceilingheight"]) for identity, row in world["sectors"].items()}

    def special(self, world, line):
        return world.get("line_specials", {}).get(str(line), self.level.lines[line].special)

    def use_ray(self, pose, invoke):
        level = self.level
        x, y, angle = (pose[key] for key in ("x", "y", "angle"))
        fine = angle >> 19
        end_x, end_y = x + 64 * level.sine[fine + 2048], y + 64 * level.sine[fine]
        sx = x + UNIT if (x - level.origin_x) % self.source.BLOCK == 0 else x
        sy = y + UNIT if (y - level.origin_y) % self.source.BLOCK == 0 else y
        cast = (sx, sy, end_x - sx, end_y - sy)
        cells = list(self.source.path_cells(level, sx, sy, end_x, end_y))
        lines = list(dict.fromkeys(line for cell in cells for line in level.cell_lines(*cell, True)))
        traced = []
        for start in range(0, len(lines), ray.BATCH):
            batch = lines[start:start + ray.BATCH]
            words = {}
            for slot, identity in enumerate(batch):
                lx, ly, dx, dy = level.lines[identity].divline
                words.update(ray.operands(slot, cast, (lx, ly, lx + dx, ly + dy)))
            decoded = invoke("ray_determinants", words)
            traced.extend((identity, num, den)
                          for identity, (_, _, crosses, den, num) in zip(batch, ray.results(decoded, len(batch)), strict=True)
                          if crosses and den and (not num or (num < 0) == (den < 0)) and abs(num) <= abs(den))
        intercepts = []
        for start in range(0, len(traced), division.BATCH):
            batch = traced[start:start + division.BATCH]
            operands = division.entries([(num, den) for _, num, den in batch])
            decoded = invoke("ray_fractions", self.ports.fraction.inputs(operands))
            intercepts.extend((fraction, "line", identity) for fraction, (identity, _, _) in
                              zip(division.fractions(decoded, len(batch)), batch, strict=True))
        def order_packet(words):
            output = invoke("ray_order", words)
            require(output.keys() == set(order.OUTPUTS) and set(output.values()) == set(range(1, order.SEATS + 1)),
                    "Malformed live Use intercept order")
            return output

        return cells, lines, order.ordered(intercepts, order_packet)

    def apply_use(self, world, pose, buttons, invoke):
        """Run the player action after turning and before the player XY callback."""
        player = world["player"]
        require(world["boundary"]["compatibility_level"] == 3 and player["id"] == 1
                and player["usedown"] in (0, 1) and type(buttons) is int,
                "Use requires a compatibility-3 player command and latch")
        held = int(bool(buttons & self.source.BT_USE))
        before = player["usedown"]
        events, cells, lines, birth = [], [], [], None
        if held and not before:
            actor = world["thinkers"]["1"]["state"]
            require((pose["x"], pose["y"]) == (actor["x"], actor["y"]), "Use must precede player XY movement")
            cells, lines, hits = self.use_ray(pose, invoke)
            sectors = self.sectors(world)
            for frac, _, identity in hits:
                line = self.level.lines[identity]
                special = self.special(world, identity)
                events.append(["INTERCEPT", identity, frac, special])
                if special:
                    side = self.source.side_of(pose["x"], pose["y"], line.divline)
                    if side == 0 and line.back is not None and special != 88:
                        require(special == 1 and line.tag == 0, f"Unsupported manual action on line {identity}")
                        birth = self.prepare_door(world, sectors, identity, line.back)
                    events.append(["SPECIAL", identity, side, int(birth is not None)])
                    break
                opening = 0
                if line.back is not None:
                    floor, ceiling, _ = sector_opening(sectors, line.front, line.back)
                    opening = ceiling - floor
                if opening <= 0:
                    events.append(["WALL", identity, opening])
                    break
            else:
                raise ValueError("Clear Use ray needs the compatibility no-way traversal")
            epoch = stamp(world, lines)
            if birth is not None:
                actor_id, tail = birth["id"], birth["prev"]
                world["thinkers"][str(actor_id)] = birth
                world["thinkers"][str(tail)]["next"] = actor_id
                world["sentinel"]["prev"] = actor_id
                world["next_thinker_id"] = actor_id + 1
                world["sector_extra"][str(birth["state"]["sector"])]["ceilingdata"] = actor_id
        else:
            epoch = None
        player["usedown"] = held
        return {"epoch": world["epoch"], "usedown": [before, held], "validcount": epoch, "cells": cells,
                "lines": lines, "events": events, "birth": birth and {**birth, "state": birth["state"].copy()}}

    def prepare_door(self, world, sectors, line, sector):
        extra = world["sector_extra"][str(sector)]
        require(not any(extra.get(key) for key in ("ceilingdata", "floordata", "lightingdata")),
                f"Sector {sector} already owns a mover")
        records = world["thinkers"]
        identity, tail = world["next_thinker_id"], world["sentinel"]["prev"]
        require(type(identity) is int and identity > max(map(int, records)) and world["sentinel"]["id"] == 0
                and records[str(tail)]["next"] == 0, "Invalid door allocation cursor or thinker tail")
        floor, ceiling = sectors[sector]
        top = min(sectors[neighbor][1] for neighbor in self.level.neighbors[sector]) - 4 * UNIT
        self.ports.door.inputs({"floorheight": floor, "ceilingheight": ceiling, "topheight": top, "direction": 1,
                               "topwait": 150, "topcountdown": 0, "active": 1})
        return {"kind": "door", "id": identity, "prev": tail, "next": 0, "references": 0,
                "state": {"id": identity, "line": line, "sector": sector, "type": 0, "speed": 2 * UNIT,
                          "lighttag": 0, "topheight": top, "topwait": 150, "direction": 1, "topcountdown": 0,
                          "active": 1, "next_dispatch": world["epoch"]}}

    def step(self, request, world, invoke):
        """Advance the requested mover in order and commit its height clips together."""
        actor_id = request.actor
        record = world["thinkers"].get(str(actor_id), {})
        require(request.action == USE_ACTION and request.epoch == world["epoch"] and record.get("kind") == "door"
                and record["id"] == actor_id, "Stale or mistyped door thinker request")
        state = record["state"]
        sector = str(state["sector"])
        extra = world["sector_extra"][sector]
        require(state["id"] == actor_id and state["next_dispatch"] == request.epoch and state["active"] == 1
                and extra.get("ceilingdata") == actor_id, "Stale door thinker dispatch or sector owner")
        require((state["type"], state["speed"], state["lighttag"]) == (0, 2 * UNIT, 0), "Unsupported moving door type")
        geometry = world["sectors"][sector]
        operands = {key: (geometry if key in ("floorheight", "ceilingheight") else state)[key] for key in door.INPUTS}
        terminal = self.ports.step(operands, invoke)
        visits, trials = [], []
        actors = {int(identity): row["state"] for identity, row in world["thinkers"].items() if row["kind"] == "mobj"}
        if operands["direction"]:
            sectors = self.sectors(world)
            sectors[int(sector)] = operands["floorheight"], terminal["ceilingheight"]
            terrain = self.probe["Map"](self.lumps, sectors, {})
            staged_actors = {identity: actor.copy() for identity, actor in actors.items()}
            carry.linked_blocks(terrain, {int(cell): who for cell, who in world["block_heads"].items()}, staged_actors)
            visits, trials = self.height_walk(world, terrain, int(sector), invoke)
            if operands["direction"] == -1 or terminal["direction"] == 0:
                require(all(trial["fits"] or not trial["shootable"] for trial in trials),
                        "Obstructed door needs the compatibility rollback walk")

        geometry["ceilingheight"] = terminal["ceilingheight"]
        state.update({key: terminal[key] for key in ("active", "direction", "topcountdown")}, next_dispatch=request.epoch + 1)
        retired = not terminal["active"]
        if retired:
            extra["ceilingdata"] = 0
            record["kind"] = "pending_remove"
        for trial in trials:
            actors[trial["id"]].update(trial["after"])
            if trial["id"] == world["player"]["id"]:
                world["player"]["z"] = trial["after"]["z"]
            trial["validcount"] = stamp(world, trial["lines"])
            world["scratch"]["map"] = trial["scratch"].copy()
        return {"epoch": request.epoch, "id": actor_id, "sector": int(sector), "input": operands, "terminal": terminal,
                "visits": visits, "trials": trials, "pending_retirement": retired}

    def height_walk(self, world, terrain, sector, invoke, *, pickup=None):
        segments = [line for line in terrain.lines if sector in line[-2:]]
        require(bool(segments), f"Moving sector {sector} has no boundary")
        ox, oy = terrain.origin
        pad = self.probe["MAX_RADIUS"]
        left = max(0, (min(min(line[0], line[2]) for line in segments) - ox - pad) >> 23)
        right = min(terrain.width - 1, (max(max(line[0], line[2]) for line in segments) - ox + pad) >> 23)
        bottom = max(0, (min(min(line[1], line[3]) for line in segments) - oy - pad) >> 23)
        top = min(terrain.height - 1, (max(max(line[1], line[3]) for line in segments) - oy + pad) >> 23)
        visits, trials = [], []
        for x in range(left, right + 1):
            for y in range(bottom, top + 1):
                visits.append(["TT_CELL", "thing", x, y])
                block = terrain.blocks[x, y]
                for actor in tuple(block):
                    if actor not in block:
                        continue
                    trial = self.height_trial(world, terrain, actor, visits, invoke, pickup=pickup)
                    actor.update(trial["after"])
                    trials.append(trial)
        return visits, trials

    def height_trial(self, world, terrain, actor, visits, invoke, *, pickup=None):
        visits.extend((["TT_EVENT", "P_CheckPosition"], ["TT_EVENT", "R_PointInSubsector"]))
        x, y, radius = (actor[key] for key in ("x", "y", "radius"))
        box = {"top": y + radius, "bottom": y - radius, "left": x - radius, "right": x + radius}
        floor, ceiling = terrain.heights(terrain.leaf_sectors[terrain.locate(x, y)])
        dropoff = floor
        flags, probe = actor["flags"], self.probe
        blockline = floorline = ceilingline = -1
        lines, specials = [], []

        def boxes(candidates):
            def masks(name, words):
                output = invoke(name, words)
                return [output[key] for key in collision.BOX_OUTPUT]

            return collision.scan(masks, candidates)

        def things(cells):
            for cell in cells:
                for other in terrain.blocks.get(cell, ()):
                    reach = radius + other["radius"]
                    ox, oy = other["x"], other["y"]
                    yield cell, other, ((x, ox - reach), (ox + reach, x), (y, oy - reach), (oy + reach, y))

        def line_boxes(cells):
            seen = set()
            for cell in cells:
                for identity in self.level.cell_lines(*cell, True):
                    if identity in seen:
                        continue
                    seen.add(identity)
                    px, py, qx, qy = terrain.lines[identity][:4]
                    yield cell, identity, ((box["right"], min(px, qx)), (max(px, qx), box["left"]),
                                           (box["top"], min(py, qy)), (max(py, qy), box["bottom"]))

        def cell_order(kind, extent, scan):
            xl, xh, yl, yh = terrain.bounds(x, y, extent)
            cells = [(bx, by) for bx in range(xl, xh + 1) for by in range(yl, yh + 1)]
            pending = iter(cells)
            previous = None
            for cell, item, overlap in boxes(scan(cells)):
                if cell != previous:
                    for current in pending:
                        visits.append(["TT_CELL", kind, *current])
                        if current == cell:
                            break
                    previous = cell
                yield item, overlap
            visits.extend(["TT_CELL", kind, *cell] for cell in pending)

        blocked = False
        if not flags & probe["MF_NOCLIP"]:
            relevant = probe["MF_SOLID"] | probe["MF_SPECIAL"] | probe["MF_SHOOTABLE"] | probe["MF_TOUCHY"]
            for other, overlap in cell_order("thing", radius + probe["MAX_RADIUS"], things):
                visits.append(["TT_THING", other["id"]])
                other_flags = other["flags"]
                if not overlap or actor["id"] == other["id"] or not other_flags & relevant:
                    continue
                require(not other_flags & probe["MF_TOUCHY"] and not flags & (probe["MF_SKULLFLY"] | probe["MF_MISSILE"]
                        | probe["MF_BOUNCES"]), "Height clip needs an actor impact callback")
                dz = other["z"] - actor["z"]
                if flags & probe["MF_PICKUP"] and other_flags & probe["MF_SPECIAL"]:
                    if pickup is not None:
                        pickup(terrain, actor, other, x, y)
                    else:
                        require(actor["health"] <= 0 or not -8 * UNIT <= dz <= actor["height"],
                                "Height clip needs a live pickup callback")
                if other_flags & probe["MF_SOLID"]:
                    blocked = True
                    break
            if not blocked:
                for identity, overlap in cell_order("line", radius, line_boxes):
                    lines.append(identity)
                    visits.append(["TT_LINE", identity])
                    line = terrain.lines[identity]
                    if not overlap or not box_crosses_line(x, y, radius, line):
                        continue
                    _, _, _, _, line_flags, _, front, back = line
                    if back is None:
                        blockline = identity
                        break
                    blocking = probe["ML_BLOCKING"]
                    if actor["id"] != 1 and not flags & probe["MF_FRIEND"]:
                        blocking |= probe["ML_BLOCKMONSTERS"]
                    if not flags & (probe["MF_MISSILE"] | probe["MF_BOUNCES"]) and line_flags & blocking:
                        break
                    opened_floor, opened_ceiling, low_floor = sector_opening(terrain.sectors, front, back)
                    if opened_ceiling < ceiling:
                        ceiling, ceilingline, blockline = opened_ceiling, identity, identity
                    if opened_floor > floor:
                        floor, floorline, blockline = opened_floor, identity, identity
                    dropoff = min(dropoff, low_floor)
                    if self.special(world, identity):
                        specials.append(identity)

        z, gear = actor["z"], actor["gear"]
        if z == actor["floorz"]:
            z = floor
            if actor["intflags"] & MIF_FALLING and gear >= MAXGEAR:
                gear = 0
        else:
            z = min(z, ceiling - actor["height"])
        fits = ceiling - floor >= actor["height"]
        require(fits or (actor["health"] > 0 and not flags & MF_DROPPED), "Height clip requires gib or drop removal")
        scratch = world["scratch"]["map"] | box | {"actor": actor["id"], "flags": flags, "x": x, "y": y,
            "floorz": floor, "ceilingz": ceiling, "dropoffz": dropoff, "blockline": blockline, "floorline": floorline,
            "ceilingline": ceilingline, "numspechit": len(specials)}
        require(len(specials) <= 8, "Height clip needs compatibility spechit overrun handling")
        return {"id": actor["id"], "before": {key: actor[key] for key in HEIGHT_FIELDS}, "fits": fits,
                "shootable": bool(flags & self.probe["MF_SHOOTABLE"]), "specials": specials, "lines": lines,
                "after": {"floorz": floor, "ceilingz": ceiling, "dropoffz": dropoff, "z": z, "gear": gear},
                "scratch": scratch}


def records(world):
    return {key: row for key, row in world["thinkers"].items() if row["kind"] == "door"}


def native_sector_metadata(world):
    """The observer gives door ownership through typed links instead of sector fields."""
    sectors = world["sector_extra"].copy()
    for record in records(world).values():
        sector = str(record["state"]["sector"])
        metadata = sectors[sector].copy()
        require(metadata.pop("ceilingdata", None) == record["id"], "Door sector ownership changed")
        sectors[sector] = metadata
    return world | {"sector_extra": sectors}


def ticker_shape(ingress, cut):
    """Extend the historical validator's shape by exactly the queued door birth."""
    before, after = records(ingress), records(cut)
    if after == before:
        return ingress
    newborn = after.keys() - before.keys()
    require(len(newborn) == 1 and all(after.get(key) == row for key, row in before.items()),
            "Use changed a queued or active door")
    key, = newborn
    record = after[key]
    who, tail = ingress["next_thinker_id"], ingress["sentinel"]["prev"]
    require(key == str(who) and record["id"] == record["state"]["id"] == who
            and record["prev"] == tail and record["next"] == record["references"] == 0
            and cut["thinkers"][str(tail)]["next"] == cut["sentinel"]["prev"] == who
            and cut["sentinel"]["next"] == ingress["sentinel"]["next"] and cut["next_thinker_id"] == who + 1,
            "Door allocation changed beyond its two thinker links")
    sector = str(record["state"]["sector"])
    extras = ingress["sector_extra"] | {sector: ingress["sector_extra"][sector] | {"ceilingdata": who}}
    require(cut["sector_extra"] == extras and record["state"]["next_dispatch"] == ingress["epoch"],
            "Unexpected door sector ownership or dispatch epoch")
    return ingress | {"thinkers": ingress["thinkers"] | {key: record}, "sector_extra": extras,
                      "next_thinker_id": cut["next_thinker_id"]}


def compare_snapshot(native, world, rows, point, tables):
    """Compare the legacy fields, then match the added door's native linked record."""
    doors = records(world)
    if not doors:
        native.compare_snapshot(world, rows, point, tables)
        return
    narrowed = [row for row in rows if not (row[:2] == ["TT_LINK", point] and row[2] in doors)]
    projected = world | {"thinkers": {key: row for key, row in world["thinkers"].items() if key not in doors}}
    native.compare_snapshot(projected, narrowed, point, tables)
    links = carry.thinker_links(rows, point)
    other = {key: int(pending) for key, pending in carry.rows(rows, "FS_OTHER", point)}
    for key, row in doors.items():
        require(links[int(key)] == tuple(row[field] for field in ("prev", "next", "references")) and other.get(key) == 0
                and world["sector_extra"][str(row["state"]["sector"])].get("ceilingdata") == row["id"],
                f"Native door {key} links, type or sector ownership differ at {point}")


def compare_dispatch(check, journal, rows, display, movers):
    """Keep the actual typed callback in the receipt while comparing native other-thinker rows."""
    ids = {mover["id"] for mover in movers}
    typed = [call for call in journal["callbacks"] if call["actor"] in ids]
    require([call["actor"] for call in typed] == [mover["id"] for mover in movers]
            and all(call["action"] == USE_ACTION and call["epoch"] == display and call["source_state"] is None for call in typed),
            "Typed door callback journal differs from dispatched movers")
    ranks = {who: index for index, (who, _) in enumerate(journal["trace"]["dispatch_order"])}
    for index, call in enumerate(journal["callbacks"]):
        who = call["actor"]
        if who in ids:
            require(all(ranks[row["actor"]] < ranks[who] for row in journal["callbacks"][:index])
                    and all(ranks[row["actor"]] > ranks[who] for row in journal["callbacks"][index + 1:]),
                    "Door callback was published outside its native dispatch order")
    for mover in movers:
        who = str(mover["id"])
        start, end = [rows.index(["FS_CALL", phase, who, "other"]) for phase in ("before", "after")]
        visits = [row for row in rows[start + 1:end] if row[0] in ("TT_CELL", "TT_EVENT", "TT_THING", "TT_LINE")]
        require(visits == [list(map(str, row)) for row in mover["visits"]], f"Native door {who} height clip visits differ")
    trace = journal["trace"]
    adapted = journal | {"trace": trace | {"dispatch_order": [[who, "other" if who in ids else kind]
                                                                for who, kind in trace["dispatch_order"]]},
                         "callbacks": [call for call in journal["callbacks"] if call["actor"] not in ids]}
    return check.compare_order(adapted, rows, check.source_action_names(), display, trace["psprite_entries"])


def compare_movers(ingress, post, movers, use, observations):
    """Bind the actual door terminal to its inherited or newly allocated record."""
    fields = ("sector", "line", "type", "direction", "speed", "topheight", "topwait", "topcountdown",
              "lighttag", "ceilingheight", "active")
    leveltime = ingress["boundary"]["leveltime"]
    expected_rows = [row for row in observations if row.split()[2] == str(leveltime)]
    emitted = []
    for mover in movers:
        who, sector = str(mover["id"]), str(mover["sector"])
        old = ingress["thinkers"].get(who) or (use["birth"] if use is not None else None)
        require(old and old["kind"] == "door" and str(old["state"]["sector"]) == sector and str(old["id"]) == who
                and mover["epoch"] == ingress["epoch"],
                "Door callback has no matching carried or newly allocated mover")
        incoming, outgoing = old["state"], post["thinkers"][who]["state"]
        geometry = ingress["sectors"][sector]
        require(mover["input"] == {key: (geometry if key in ("ceilingheight", "floorheight") else incoming)[key]
                                   for key in door.INPUTS}, "Door operands differ from the incoming mover")
        terminal = mover["terminal"]
        require(outgoing == incoming | {key: terminal[key] for key in ("active", "direction", "topcountdown")} |
                {"next_dispatch": ingress["epoch"] + 1} and post["sectors"][sector]["ceilingheight"] == terminal["ceilingheight"],
                "Door record or sector does not carry the consumed terminal")
        for phase, state, height in (("before", incoming, geometry["ceilingheight"]),
                                     ("after", outgoing, terminal["ceilingheight"])):
            values = state | {"ceilingheight": height}
            emitted.append(f"FP_DOOR {phase} {leveltime} " + " ".join(str(values[key]) for key in fields))
    require(not expected_rows or emitted == expected_rows, "Native typed door fields differ")
    return len(expected_rows)
