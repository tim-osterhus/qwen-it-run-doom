"""Compatibility-3 E1M4 lift, pickup publication, and pending thinker retirement."""

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, replace
import struct
from unittest.mock import patch

import numpy as np

from runtime import combat_queue_carry as queue, combat_route_carry as carry, stock_launcher
from runtime.stock_session import require


ACTION = "T_PlatRaise"
REMOVE_ACTION = "P_RemoveThinkerDelayed"
PORT = "lift_ticker"
UNIT = 1 << 16
STAGES = ("entry", "select", "move", "limbs", "pack", "terminal")
INPUTS = ("floor", "low", "down", "wait", "countdown")
OUTPUTS = ("floor_low", "floor_high", "down_out", "up_out", "countdown_out")
BIAS, SPEED, WAIT = 512, 4, 105
INVENTORY = ("health", "armorpoints", "armortype", "bonuscount", "itemcount")
SLOTS = ("floordata", "ceilingdata", "lightingdata")


@dataclass(frozen=True)
class LiftRequest:
    epoch: int
    actor: int
    action: str = ACTION


class LiftGraph:
    """Consume whole-unit signed floor heights with native strict overshoot."""

    def __init__(self, port):
        self.port = port
        graph = port.Requests()
        for phase, target in zip(STAGES, (*STAGES[1:], STAGES[-1]), strict=True):
            graph.route(phase, target)
        graph.step("entry", {"down": 1, "low": 1, "floor": -1}, 2 - SPEED, {"close": 1})
        graph.step("select", {"down": 1, "close": 1}, 2, {"past": 1})
        graph.step("select", {"down": -2, "countdown": -1}, -1, {"up_out": 1})
        graph.linear("move", {"floor": 1, "down": -SPEED}, {"floor_result": 1})
        graph.linear("move", {"low": 1, "floor": -1}, {"floor_result": 1}, SPEED, when="past")
        for boundary in (256, 512, 768):
            graph.step("limbs", {"floor_result": 1}, boundary, {"floor_high": 1})
        graph.linear("pack", {"floor_result": 1, "floor_high": -256}, {"floor_low": 1})
        graph.linear("pack", {"down": 1, "past": -1}, {"down_out": 1})
        graph.linear("pack", {"countdown": 1, "down": 1}, {"countdown_out": 1}, -1)
        graph.linear("pack", {"wait": 1, "countdown": -1}, {"countdown_out": 1}, when="past")
        graph.seal(STAGES, INPUTS, OUTPUTS)
        self.circuit = graph

    def part(self):
        return PORT, self.circuit, ((PORT, STAGES, OUTPUTS),)

    def words(self, floor, state):
        low = state["low"]
        status, countdown = state["status"], state["countdown"]
        require(not floor % UNIT and not low % UNIT and -BIAS <= low // UNIT <= floor // UNIT < BIAS
                and status in ("down", "waiting") and state["wait"] == WAIT and 0 <= countdown <= WAIT
                and (status == "down" or (floor == low and countdown > 0)),
                "Lift state needs the signed descent or bottom-wait branch")
        return {"floor": floor // UNIT + BIAS, "low": low // UNIT + BIAS, "down": int(status == "down"),
                "wait": WAIT, "countdown": countdown}

    def packet(self, words, *, reverse=False):
        return self.port.evaluate_packet(self.circuit, STAGES, OUTPUTS, words, reverse, full=True)

    def decode(self, packet):
        count = len(OUTPUTS)
        require(packet.shape == (self.port.stock.HEAD,) and packet.dtype == np.dtype("<f2")
                and packet[count] == 1 and not packet[count + 1:].any(), "Malformed stock lift terminal")
        values = packet[:count].astype(np.float32) * 256
        require(np.all(np.isfinite(values)) and np.all(values == np.trunc(values)), "Nonintegral stock lift terminal")
        return dict(zip(OUTPUTS, map(int, values), strict=True))

    def terminal(self, result):
        require(result.keys() == set(OUTPUTS) and all(type(value) is int for value in result.values()),
                "Unexpected lift terminal fields")
        low, high, down, up, count = (result[key] for key in OUTPUTS)
        require(0 <= low < 256 and 0 <= high < 4 and down in (0, 1) and up in (0, 1) and down + up <= 1 and 0 <= count <= WAIT,
                "Unexpected lift terminal values")
        return {"floorheight": (low + high * 256 - BIAS) * UNIT, "status": "down" if down else "up" if up else "waiting",
                "countdown": count}


def queue_from_prefix(world, prefix):
    """Install the independently recovered pre-route queue once before carry."""
    require(prefix["schema"] == queue.SCHEMA and prefix["frame"] == queue.FRAME
            and prefix["source_sha256"]["stock_carry"] == stock_launcher.ANCHOR_PINS[stock_launcher.CARRY]
            and all(prefix["source_sha256"][name] == pin for name, pin in queue.INPUT_PINS.items())
            and "item_respawn" not in world["tail_entry"] and world["tail_entry"]["deathmatch"] == prefix["deathmatch"] == 0,
            "The carried world already owns another respawn queue or prefix")
    world["tail_entry"]["item_respawn"] = deepcopy(prefix["queue"])


def retire_pending(world, request):
    """Run one delayed removal at its thinker slot and preserve the allocation cursor."""
    who = request.actor
    rows, sentinel = world["thinkers"], world["sentinel"]
    record = rows.get(str(who), {})
    require(request.action == REMOVE_ACTION and request.epoch == world["epoch"]
            and record.get("kind") == "pending_remove" and record["id"] == who
            and record.get("retire_at", record["removed_at"]) <= request.epoch, "Stale or mistyped pending thinker request")
    require(record["references"] >= 0, "Invalid pending thinker reference count")
    if record["references"]:
        return {"id": who, "retired": False, "references": record["references"], "next": record["next"]}
    prev, following = record["prev"], record["next"]
    left = rows[str(prev)] if prev else sentinel
    right = rows[str(following)] if following else sentinel
    require(left["next"] == right["prev"] == who, "Pending thinker backlinks changed before retirement")
    left["next"], right["prev"] = following, prev
    del rows[str(who)]
    return {"id": who, "retired": True, "references": 0, "prev": prev, "next": following}


def pickup_pending(record):
    return (record["kind"] == "pending_remove" and "retire_at" in record
            and bool(record["state"].get("flags", 0) & carry.SPECIAL))


def lift_records(world):
    return {key: record for key, record in world["thinkers"].items() if record["kind"] == "lift"}


def pickup_events(xy_pickups, movers):
    height = [event for move in movers for event in move["pickups"]]
    require(all(event["phase"] == "player-xy" for event in xy_pickups)
            and all(event["phase"] == "lift-height" for event in height), "Pickup journal lost its ordered contact phase")
    return [event for event in [*xy_pickups, *height] if event["status"] == "collected"]


def pickup_sprite(xy_pickups, movers):
    events = pickup_events(xy_pickups, movers)
    return events[-1]["sprite"] if events else None


def face_player(player):
    """Admit bonus face operands after checking the non-weapon pickup counters."""
    if not player["bonuscount"]:
        return player
    require(0 < player["bonuscount"] <= 6 * player["itemcount"] and player["itemcount"] > 0,
            "Status face needs a carried non-weapon bonus counter")
    return player | {"bonuscount": 0}


def prepare_shape(ingress, cut, crossings, player_allocations=()):
    """Bind the sole appended floor slot without changing pre-tic clocks or inventory."""
    births = [event["birth"] for event in crossings if event["birth"] is not None]
    before, after = lift_records(ingress), lift_records(cut)
    require(all(after.get(key) == record for key, record in before.items()) and
            after.keys() - before.keys() == {str(record["id"]) for record in births} and len(births) <= 1,
            "Unreceipted lift activation or altered pending lift")
    if not births:
        cursor = ingress["next_thinker_id"]
        require(cut["next_thinker_id"] == cursor + len(player_allocations)
                and player_allocations == tuple(range(cursor, cut["next_thinker_id"]))
                and all(str(who) not in ingress["thinkers"] and cut["thinkers"][str(who)]["kind"] == "mobj"
                        and cut["thinkers"][str(who)]["state"]["type"] == 38 for who in player_allocations),
                "Player cut altered the lift allocation cursor")
        return ingress
    require(not player_allocations, "Simultaneous lift and blood allocation needs ordered validation")
    (record,) = births
    who, tail = ingress["next_thinker_id"], ingress["sentinel"]["prev"]
    key, sector = str(who), str(record["state"]["sector"])
    extra = ingress["sector_extra"] | {sector: ingress["sector_extra"][sector] | {"floordata": who}}
    require(record == after[key] and record["id"] == record["state"]["id"] == who
            and record["prev"] == tail and record["next"] == record["references"] == 0
            and record["state"]["next_dispatch"] == ingress["epoch"]
            and cut["thinkers"][str(tail)]["next"] == cut["sentinel"]["prev"] == who
            and cut["sentinel"]["next"] == ingress["sentinel"]["next"]
            and cut["sector_extra"] == extra and cut["next_thinker_id"] == who + 1,
            "Lift allocation or floor-slot ownership changed beyond the committed crossing")
    return ingress | {"thinkers": ingress["thinkers"] | {key: record}, "sector_extra": extra,
                      "next_thinker_id": cut["next_thinker_id"]}


class _VisitedRecords(dict):
    """Keep the inherited iterator's visited count when a slot has retired."""

    retired = 0

    def __len__(self):
        return super().__len__() + self.retired


class LiftLive:
    def __init__(self, door, pickup_source):
        self.door, self.pickups = door, pickup_source
        self.graph = LiftGraph(door.ports.port)
        self.spawnpoints = {}
        for record in struct.iter_unpack("<5h", door.lumps["THINGS"]):
            self.spawnpoints.setdefault(record[:3], []).append(record)

    @contextmanager
    def scheduler(self, thinker, invoke, movers, retirements):
        """Drive typed lift and pickup callbacks through the stock thinker selection rows."""
        actor_words, run_thinkers = thinker.actor_words, thinker.run_thinkers

        def encode_record(record, config, states, phase, target):
            if record["kind"] != "lift" and not pickup_pending(record):
                return actor_words(record, config, states, phase, target)
            require(phase == "start" and target is None and record["state"]["id"] == record["id"],
                    "Lift lifecycle must select the stock special operation")
            return {"id": record["id"], "strobe": 1}

        def run(world, callback, *, program=None, **kwargs):
            program = thinker.ThinkerProgram() if program is None else program
            original = world["thinkers"]
            pending, typed = [], {}
            records = _VisitedRecords(original)
            evaluate = program.evaluate

            def reclaim():
                if pending:
                    request = pending.pop()
                    result = retire_pending(world, request)
                    records.retired += int(result["retired"])
                    retirements.append(result | {"action": REMOVE_ACTION, "display": request.epoch})

            def begin_batch(*args, **options):
                # The previous stock slot has read its successor and flushed
                # speculative rows. Reclaim it before the next row is packed.
                reclaim()
                return evaluate(*args, **options)

            def dispatch(request, live):
                record = live["thinkers"][str(request.actor)]
                if record["kind"] != "lift" and not pickup_pending(record):
                    return callback(request, live)
                require(not pending and request.action == "T_StrobeFlash" and request not in typed
                        and request.source_state is None and request.prior_state is None,
                        "Lift lifecycle selected an incompatible stock operation")
                if record["kind"] == "lift":
                    selected = replace(request, action=ACTION)
                    movers.append(self.step(selected, live, invoke))
                else:
                    selected = replace(request, action=REMOVE_ACTION)
                    pending.append(selected)
                typed[request] = selected
                return thinker.CallbackResult()

            world["thinkers"] = records
            try:
                with patch.object(program, "evaluate", begin_batch):
                    trace = run_thinkers(world, dispatch, program=program, **kwargs)
                reclaim()  # Remaining request was the final stock slot.
                trace.callbacks[:] = [typed.get(request, request) for request in trace.callbacks]
            finally:
                original.clear()
                original.update(records)
                world["thinkers"] = original
            return trace

        with patch.multiple(thinker, actor_words=encode_record, run_thinkers=run):
            yield

    def cross(self, world, before, trial):
        """Run floor special 88 from ordered contacts after an accepted player relink."""
        actor = world["thinkers"]["1"]["state"]
        require(world["boundary"]["compatibility_level"] == 3 and world["player"]["id"] == 1
                and trial["reason"] == "accepted" and (actor["x"], actor["y"]) == (trial["x"], trial["y"]),
                "Lift crossing requires the committed player XY trial")
        events = []
        for identity in reversed(trial["contacts"]):
            line = self.door.level.lines[identity]
            if self.door.special(world, identity) != 88:
                continue
            side = self.door.source.side_of
            previous, current = side(before["x"], before["y"], line.divline), side(actor["x"], actor["y"], line.divline)
            events.append({"line": identity, "tag": line.tag, "sides": [previous, current],
                           "before": [before["x"], before["y"]], "after": [actor["x"], actor["y"]],
                           "validcount": trial.get("relink_validcount"),
                           "birth": self.activate(world, identity, line.tag) if previous != current else None})
        return events

    def activate(self, world, line, tag):
        require(tag, "Lift needs the tagged floor special")
        sectors = [key for key, metadata in world["sector_extra"].items() if metadata["tag"] == tag]
        require(len(sectors) == 1, "Lift requires a single tagged sector")
        key, = sectors
        sector = int(key)
        metadata = world["sector_extra"][key]
        if any(metadata.get(slot) for slot in SLOTS):
            return None
        rows, sentinel, who = world["thinkers"], world["sentinel"], world["next_thinker_id"]
        tail = sentinel["prev"]
        require(type(who) is int and who > max(map(int, rows)) and rows[str(tail)]["next"] == 0,
                "Invalid lift allocation cursor or thinker tail")
        floor = world["sectors"][key]["floorheight"]
        low = min(world["sectors"][str(neighbor)]["floorheight"] for neighbor in (sector, *self.door.level.neighbors[sector]))
        state = {"id": who, "line": line, "sector": sector, "tag": tag, "speed": SPEED * UNIT, "low": low,
                 "high": floor, "status": "down", "wait": WAIT, "countdown": 0, "next_dispatch": world["epoch"]}
        self.graph.words(floor, state)
        row = {"id": who, "kind": "lift", "prev": tail, "next": 0, "references": 0, "state": state}
        rows[str(who)] = row
        rows[str(tail)] = rows[str(tail)] | {"next": who}
        world["sentinel"] = sentinel | {"prev": who}
        world["sector_extra"] = world["sector_extra"] | {key: metadata | {"floordata": who}}
        world["next_thinker_id"] = who + 1
        return row | {"state": state.copy()}

    def touch(self, world, terrain, actor, other, x, y, phase, *, dispatcher=None):
        """Consume a current thing candidate from XY or the moving-floor height walk."""
        probe = self.door.probe
        who = other["id"]
        rows, player = world["thinkers"], world["player"]
        record = rows.get(str(who), {})
        require(phase in ("player-xy", "lift-height") and actor["id"] == player["id"] == 1
                and actor["flags"] & probe["MF_PICKUP"] and other["flags"] & probe["MF_SPECIAL"]
                and actor is rows["1"]["state"] and record.get("kind") == "mobj" and other is record["state"],
                "Stale or mistyped pickup candidate")
        current = 1 if phase == "player-xy" else dispatcher
        require(current == 1 or rows.get(str(current), {}).get("kind") == "lift", "Pickup has no current thinker dispatcher")
        leveltime = world["boundary"]["leveltime"]
        require(leveltime == world["epoch"] - 1, "Pickup must consume the current leveltime")
        inventory = {key: player[key] for key in INVENTORY}
        contact = self.pickups.Contact(**{key: other[key] for key in ("sprite", "x", "y", "z", "radius")},
            trial_x=x, trial_y=y, player_z=actor["z"], player_radius=actor["radius"], player_height=actor["height"],
            mobj_health=actor["health"], **inventory, count_item=int(bool(other["flags"] & carry.COUNTITEM)),
            maxhealth=100, maxhealthbonus=200, max_armor=200)
        status, fields = contact.apply()
        event = {"id": who, "sprite": other["sprite"], "phase": phase, "leveltime": leveltime,
                 "status": status, "delta_z": other["z"] - actor["z"]}
        if fields is None:
            return event
        cell = terrain.cell(other)
        block = terrain.blocks[cell]
        require(sum(value is other for value in block) == 1 and block[0]["id"] ==
                world["block_heads"].get(str(cell[0] + cell[1] * terrain.width)), "Pickup block head is stale")
        mobjs = {int(key): row["state"] for key, row in rows.items() if row["kind"] == "mobj"}
        sector = other["sector"]
        chain = carry.sector_chains(mobjs)[sector]
        at = next(i for i, value in enumerate(chain) if value is other)
        do_queue = queue.eligible(other["type"], other["flags"])
        before_queue = world["tail_entry"]["item_respawn"]
        items, head, tail = (before_queue[key] for key in ("items", "head", "tail"))
        require(before_queue["capacity"] == queue.CAPACITY and 0 <= head < queue.CAPACITY and 0 <= tail < queue.CAPACITY
                and before_queue["queued"] == len(items) == (head - tail) % queue.CAPACITY
                and all(item["slot"] == (tail + offset) % queue.CAPACITY and item["leveltime"] <= leveltime
                        for offset, item in enumerate(items))
                and before_queue["oldest_queued_leveltime"] == (items[0]["leveltime"] if items else -1),
                "Pickup respawn queue is stale")
        after_queue = queue.append_item(before_queue, self.spawnpoint(other), leveltime) if do_queue else before_queue
        # If the slot has already run, the delayed callback belongs to the next tic.
        later = rows[str(current)]["next"]
        remaining = len(rows)
        while later and later != who:
            require(remaining > 0 and str(later) in rows, "Broken pickup thinker order")
            remaining -= 1
            later = rows[str(later)]["next"]
        retire_at = world["epoch"] + int(later == 0)

        removed_from = {"block": cell, "block_head": block[0]["id"], "sector": sector, "sector_head": chain[0]["id"]}
        carry.unlink_block(block, other)
        block_key = str(cell[0] + cell[1] * terrain.width)
        if block:
            world["block_heads"][block_key] = block[0]["id"]
        else:
            del world["block_heads"][block_key]
        if at:
            chain[at - 1]["snext"] = other["snext"]
        chain.pop(at)
        other["touching_sectors"] = []
        record.update(kind="pending_remove", removed_at=world["epoch"], retire_at=retire_at)
        _, _, _, _, health, mobj_health, armorpoints, armortype, bonuscount, itemcount = fields
        actor["health"] = mobj_health
        player.update(health=health, armorpoints=armorpoints, armortype=armortype, bonuscount=bonuscount, itemcount=itemcount)
        world["tail_entry"]["item_respawn"] = after_queue
        return event | {"native_fields": [leveltime, other["type"], *fields], "before_inventory": inventory,
                        "after_inventory": {key: player[key] for key in INVENTORY}, "queued": do_queue,
                        "object_links_before": removed_from, "object_links_after": {"block_head": block[0]["id"] if block else 0,
                        "sector_head": chain[0]["id"] if chain else 0}, "pending": who, "retire_at": retire_at}

    def spawnpoint(self, actor):
        require(actor["x"] % UNIT == actor["y"] % UNIT == 0, "Pickup needs its source spawnpoint")
        records = self.spawnpoints.get((actor["x"] // UNIT, actor["y"] // UNIT, (actor["angle"] >> 30) * 90), ())
        require(len(records) == 1, "Pickup spawnpoint is missing or ambiguous")
        return records[0]

    def step(self, request, world, invoke):
        from runtime.combat_route_door_live import stamp

        rows, who = world["thinkers"], request.actor
        record = rows.get(str(who), {})
        require(request.action == ACTION and request.epoch == world["epoch"] and record.get("kind") == "lift"
                and record["id"] == who, "Stale or mistyped lift thinker request")
        state = record["state"]
        sector = str(state["sector"])
        require(state["id"] == who and state["next_dispatch"] == request.epoch and state["speed"] == SPEED * UNIT
                and world["sector_extra"][sector].get("floordata") == who, "Stale lift thinker dispatch or sector owner")
        current = world["sectors"][sector]["floorheight"]
        words = self.graph.words(current, state)
        terminal = self.graph.terminal(invoke(PORT, words))
        visits, trials, pickups = [], [], []
        if state["status"] == "down":
            candidate = deepcopy(world)
            candidate["sectors"][sector]["floorheight"] = terminal["floorheight"]
            actors = {int(key): row["state"] for key, row in candidate["thinkers"].items() if row["kind"] == "mobj"}
            terrain = self.door.probe["Map"](self.door.lumps, self.door.sectors(candidate), {})
            carry.linked_blocks(terrain, {int(cell): head for cell, head in candidate["block_heads"].items()}, actors)

            def touch(terrain, actor, other, x, y):
                result = self.touch(candidate, terrain, actor, other, x, y, "lift-height", dispatcher=who)
                if result["status"] != "xy_miss":
                    pickups.append(result)

            visits, trials = self.door.height_walk(candidate, terrain, int(sector), invoke, pickup=touch)
            require(all(trial["fits"] or not trial["shootable"] for trial in trials), "Obstructed floor lift requires rollback")
            for trial in trials:
                trial["validcount"] = stamp(candidate, trial["lines"])
                candidate["scratch"]["map"] = trial["scratch"].copy()
                if trial["id"] == candidate["player"]["id"]:
                    candidate["player"]["z"] = trial["after"]["z"]
            for key, changed in candidate["thinkers"].items():
                original = rows[key]
                if changed != original:
                    original["state"].update(changed["state"])
                    original.update({field: value for field, value in changed.items() if field != "state"})
            for key in ("player", "block_heads", "line_stamps", "scratch", "tail_entry", "validcount"):
                world[key] = candidate[key]
        world["sectors"][sector]["floorheight"] = terminal["floorheight"]
        state.update(status=terminal["status"], countdown=terminal["countdown"], next_dispatch=request.epoch + 1)
        return {"epoch": request.epoch, "id": who, "sector": int(sector), "input": words, "terminal": terminal,
                "visits": visits, "trials": trials, "pickups": pickups}

    def verify_after(self, ingress, cut, post, crossings, xy_pickups, movers, retirements, *, shape=None,
                     extra_allocations=0, player_allocations=(), impact=None):
        """Check lift/health/queue effects before adapting the historical ticker verifier."""
        initial = prepare_shape(ingress, cut, crossings, player_allocations)
        shape = initial if shape is None else shape
        before_lifts, after_lifts = lift_records(initial), lift_records(post)
        require(before_lifts.keys() == after_lifts.keys() == {str(mover["id"]) for mover in movers}
                and len(movers) == len(before_lifts), "Each live lift needs one typed dispatch")
        for mover in movers:
            key, sector = str(mover["id"]), str(mover["sector"])
            prior, current = before_lifts[key]["state"], after_lifts[key]["state"]
            floor = ingress["sectors"][sector]["floorheight"]
            terminal = mover["terminal"]
            require(mover["epoch"] == ingress["epoch"] and prior["sector"] == mover["sector"]
                    and mover["input"] == self.graph.words(floor, prior)
                    and current == prior | {field: terminal[field] for field in ("status", "countdown")} |
                    {"next_dispatch": ingress["epoch"] + 1}
                    and post["sectors"][sector] == ingress["sectors"][sector] | {"floorheight": terminal["floorheight"]}
                    and post["sector_extra"][sector].get("floordata") == mover["id"],
                    "Lift terminal does not bind its state, sector ownership and geometry")

        events = pickup_events(xy_pickups, movers)
        inventory = {key: ingress["player"][key] for key in INVENTORY}
        inventory["bonuscount"] = max(0, inventory["bonuscount"] - 1)
        current_queue = ingress["tail_entry"]["item_respawn"]
        leveltime = ingress["boundary"]["leveltime"]
        rows = shape["thinkers"] | before_lifts
        by_id = {}
        for event in events:
            key = str(event["id"])
            require(key not in by_id and key in ingress["thinkers"] and ingress["thinkers"][key]["kind"] == "mobj",
                    "Pickup receipt must track one live original object")
            by_id[key] = event
            actor = ingress["thinkers"][key]["state"]
            sprite, fields = event["sprite"], event["native_fields"]
            require(sprite in (self.pickups.ARMOR_BONUS, self.pickups.HEALTH_BONUS) and sprite == actor["sprite"]
                    and fields[:5] == [leveltime, actor["type"], sprite, actor["x"], actor["y"]]
                    and event["before_inventory"] == inventory and event["leveltime"] == leveltime
                    and event["pending"] == actor["id"], "Pickup receipt differs from live source inventory or object")
            inventory = inventory | {"bonuscount": inventory["bonuscount"] + 6,
                                     "itemcount": inventory["itemcount"] + int(bool(actor["flags"] & carry.COUNTITEM))}
            if sprite == self.pickups.ARMOR_BONUS:
                inventory.update(armorpoints=min(200, inventory["armorpoints"] + 1), armortype=inventory["armortype"] or 1)
            else:
                inventory["health"] = min(200, inventory["health"] + 1)
            require(event["after_inventory"] == inventory and fields[6:] ==
                    [inventory["health"], *(inventory[field] for field in INVENTORY)],
                    "Pickup receipt lost a source health, armor, item or bonus write")
            queued = queue.eligible(actor["type"], actor["flags"])
            require(event["queued"] == queued, "Pickup changed its respawn eligibility")
            if queued:
                current_queue = queue.append_item(current_queue, self.spawnpoint(actor), leveltime)
            if key in post["thinkers"]:
                old, pending = rows[key], post["thinkers"][key]
                require(pickup_pending(pending) and pending["removed_at"] == ingress["epoch"] and
                        pending["retire_at"] == event["retire_at"] and not pending["state"]["touching_sectors"],
                        "Picked object lost its deferred removal record")
                rows[key] = old | {field: pending[field] for field in ("kind", "removed_at", "retire_at")}
        retired = set()
        for event in retirements:
            key = str(event["id"])
            require(key not in retired and event["display"] == ingress["epoch"] and event["action"] == REMOVE_ACTION,
                    "Unordered pickup retirement receipt")
            retired.add(key)
            old = rows[key]
            require((pickup_pending(old) or key in by_id) and event["retired"] == (key not in post["thinkers"]),
                    "Pickup retire result lost its pending or retained slot")
            if event["retired"]:
                del rows[key]
        if impact is not None:
            effect = impact["effect"]
            prior = cut["player"]
            player = post["player"]
            require(not events and inventory["health"] == prior["health"]
                    and inventory["armorpoints"] == prior["armorpoints"]
                    and 0 < effect["saved"] <= effect["damage"]
                    and effect["health"] == inventory["health"] - effect["damage"] + effect["saved"]
                    and effect["armorpoints"] == inventory["armorpoints"] - effect["saved"]
                    and effect["damagecount"] == min(100, prior["damagecount"] + effect["damage"] - effect["saved"])
                    and player["damagecount"] == effect["damagecount"]
                    and all(player[key] == effect["actor"][key] for key in ("health", "momx", "momy", "momz")),
                    "Impact inventory does not descend from the live armor, health and momentum")
            inventory.update(health=effect["health"], armorpoints=effect["armorpoints"],
                             armortype=inventory["armortype"] if effect["armorpoints"] else 0)
        require(rows.keys() == post["thinkers"].keys() and post["next_thinker_id"] == initial["next_thinker_id"] + extra_allocations
                and post["tail_entry"]["item_respawn"] == current_queue and
                {key: post["player"][key] for key in INVENTORY} == inventory
                and post["thinkers"]["1"]["state"]["health"] == inventory["health"],
                "Unreceipted pickup inventory, queue, allocation or actor change")
        legacy_pre = shape | {"thinkers": rows, "sector_extra": initial["sector_extra"],
                              "next_thinker_id": initial["next_thinker_id"],
                              "tail_entry": shape["tail_entry"] | {"item_respawn": current_queue}}
        return legacy_pre, post | {"player": face_player(post["player"])}

    def compare_crossings(self, crossings, rows, display):
        """Check accepted geometry and special-side transitions within the native player slot."""
        from runtime.combat_discharge_world import box_crosses_line

        start, stop = (rows.index(["FS_CALL", phase, "1", "mobj"]) for phase in ("before", "after"))
        player = carry.actors(rows, "tick-before")[1]
        current = player["x"], player["y"]
        attempts, expected, native_lines = None, [], []
        for row in rows[start + 1:stop]:
            if row[:2] == ["TT_MOVE", "before"]:
                attempts = tuple(map(int, row[4:6]))
                native_lines = []
            elif row[0] == "TT_LINE":
                native_lines.append(int(row[1]))
            elif row[:2] == ["TT_MOVE", "after"] and int(row[2]):
                require(attempts is not None, "Native accepted lift trial has no coordinates")
                for identity in reversed(native_lines):
                    line = self.door.level.lines[identity]
                    if line.special != 88:
                        continue
                    x, y, dx, dy = line.divline
                    if box_crosses_line(*attempts, player["radius"], (x, y, x + dx, y + dy)):
                        side = self.door.source.side_of
                        expected.append((identity, line.tag, [*current], [*attempts],
                                         [side(*current, line.divline), side(*attempts, line.divline)]))
                current = attempts
        require(expected == [(event["line"], event["tag"], event["before"], event["after"], event["sides"])
                             for event in crossings], "Native accepted lift contacts or side order differ")
        before = carry.thinker_links(rows, "tick-before")
        after = carry.thinker_links(rows, "tick-after")
        births = [event["birth"] for event in crossings if event["birth"] is not None]
        for birth in births:
            who, prev = birth["id"], birth["prev"]
            require(who not in before and after[who] == (prev, 0, 0) and after[prev][1] == who
                    and rows.index(["FS_CALL", "before", str(who), "other"]) > stop,
                    f"Native lift {who} did not append and dispatch at display {display}")
        stamps = carry.one(rows, "LF_STAMPS", "actor1-after")
        for event in crossings:
            if event["validcount"] is not None:
                require(event["validcount"] == stamps[0] and stamps[event["line"] + 1] == stamps[0],
                        "Lift activation did not follow the physical player relink stamps")
        return len(expected)


def native_snapshot(world, rows, point):
    records = {key: row for key, row in world["thinkers"].items() if row["kind"] == "lift" or pickup_pending(row)}
    links = carry.thinker_links(rows, point)
    other = dict(carry.rows(rows, "FS_OTHER", point))
    for key, row in records.items():
        require(links[int(key)] == tuple(row[field] for field in ("prev", "next", "references"))
                and other.get(key) == str(int(pickup_pending(row))), f"Native lift/pickup slot {key} differs at {point}")
    thinkers = {key: row for key, row in world["thinkers"].items() if key not in records}
    player = {key: value for key, value in world["player"].items() if key not in ("armortype", "itemcount")}
    return world | {"thinkers": thinkers, "player": player}, [
        row for row in rows if not (row[:2] == ["TT_LINK", point] and row[2] in records)]


def native_sector_metadata(world):
    metadata = world["sector_extra"].copy()
    for row in lift_records(world).values():
        key = str(row["state"]["sector"])
        sector = metadata[key].copy()
        require(sector.pop("floordata", None) == row["id"], "Lift floor backlink changed")
        metadata[key] = sector
    return world | {"sector_extra": metadata}


def native_dispatch(status, rows, movers, retirements):
    actions = {move["id"]: (ACTION, move["epoch"]) for move in movers} | {
        event["id"]: (REMOVE_ACTION, event["display"]) for event in retirements}
    expected = {event["id"] for event in retirements}
    free = [event["id"] for event in retirements if event["retired"]]
    for marker in ("B4_THINKER_FREE", "B4_DISPATCH_RETIRED"):
        require(free == [int(row[1]) for row in rows if row[0] == marker and int(row[1]) in expected],
                "Native pickup retirement order differs")
    for mover in movers:
        who = str(mover["id"])
        first, last = [rows.index(["FS_CALL", phase, who, "other"]) for phase in ("before", "after")]
        visits = [row for row in rows[first + 1:last] if row[0] in ("TT_CELL", "TT_EVENT", "TT_THING", "TT_LINE")]
        require(visits == [list(map(str, row)) for row in mover["visits"]], "Native lift-height collision order differs")
    for retirement in retirements:
        who = str(retirement["id"])
        require(["FS_CALL", "before", who, "remove"] in rows and
                (["FS_CALL", "after", who, "remove"] in rows) != retirement["retired"],
                "Native pickup delayed callback or retained-reference branch differs")
    callbacks = [call for call in status["callbacks"] if call["actor"] in actions]
    require(len(callbacks) == len(actions) == len(movers) + len(retirements)
            and all((call["action"], call["epoch"]) == actions[call["actor"]] and call["source_state"] is None
                    for call in callbacks), "Typed lift or delayed-removal callback differs")
    dispatch = [[who, "remove" if who in expected else "other" if who in actions else kind]
                for who, kind in status["trace"]["dispatch_order"]]
    return status | {"callbacks": [call for call in status["callbacks"] if call not in callbacks],
                     "trace": status["trace"] | {"dispatch_order": dispatch}}


def compare_pickups(xy_pickups, movers, leveltime, observations):
    actual = [event["native_fields"] for event in pickup_events(xy_pickups, movers)]
    prefix = f"FP_PICKUP {leveltime} "
    expected = [list(map(int, row.split()[1:-3])) for row in observations if row.startswith(prefix)]
    require(actual == expected, "Native ordered pickup inventory or source position differs")
    return {"pickup_count": len(actual), "pickup_sprite": pickup_sprite(xy_pickups, movers)}
