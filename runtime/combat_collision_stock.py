"""Stock box tests, move clearance, and the terminal discharge barrel motion."""

from importlib import import_module
from itertools import islice

from runtime.combat_hitscan import limbs, word
from runtime.stock_session import require


UNIT = 1 << 16
FRICTION = 59392
BATCH = 8
BOX_STAGES = ("entry", "publish", "terminal")
BOX_OUTPUT = tuple(f"mask{i}" for i in range(BATCH))
DIAGONAL_STAGES = ("entry", "side", "publish", "terminal")
MOVE_STAGES = ("entry", "byte1", "byte2", "publish", "terminal")
MOVE_OUTPUT = tuple(f"{key}{i}" for key in ("x", "y", "momx", "momy") for i in range(4))
PORTS = ("collision_box", "collision_diagonal", "barrel_motion")


def routes(stock, stages):
    c = stock.Requests()
    for current, following in zip(stages, (*stages[1:], stages[-1]), strict=True):
        c.route(current, following)
    return c


def box_kernel(stock):
    c = routes(stock, BOX_STAGES)
    fields = []
    for slot, mask in enumerate(BOX_OUTPUT):
        for edge in range(4):
            name = f"{slot}_{edge}"
            ah, bh, al, bl = (name + key for key in ("ah", "bh", "al", "bl"))
            fields.extend((ah, bh, al, bl))
            high_ge, high_gt, low_gt = (name + key for key in ("ge", "gt", "low"))
            c.step("entry", {ah: 1, bh: -1}, 0, {high_ge: 1})
            c.step("entry", {ah: 1, bh: -1}, 1, {high_gt: 1})
            c.step("entry", {al: 1, bl: -1}, 1, {low_gt: 1})
            c.step("publish", {high_gt: 2, high_ge: 1, low_gt: 1}, 2, {mask: 1 << edge})
    c.seal(BOX_STAGES, fields, BOX_OUTPUT)
    return c


def diagonal_kernel(stock):
    c = routes(stock, DIAGONAL_STAGES)
    fields = []
    for corner in range(2):
        for axis in "xy":
            name = f"{axis}{corner}"
            high, low = name + "hi", name + "lo"
            fields.extend((high, low))
            # abs(dx) = abs(dy) = 48 map units on the admitted diagonal.
            # FixedMul(48, n) takes floor(3*n / 4096), including negative n.
            c.linear("entry", {high: 3}, {name: 1})
            for threshold in (4096, 8192):
                c.step("entry", {low: 3}, threshold, {name: 1})
        c.step("side", {f"y{corner}": 1, f"x{corner}": -1}, 0, {"sides": 1})
    c.step("publish", {"sides": 1}, 1, {"contact": 1})
    c.step("publish", {"sides": 1}, 2, {"contact": -1})
    c.seal(DIAGONAL_STAGES, fields, ("contact",))
    return c


def movement_kernel(stock):
    c = routes(stock, MOVE_STAGES)
    numeric = import_module("plane_requests")
    fields = []
    for axis in "xy":
        for index, phase in enumerate(MOVE_STAGES[:-1]):
            coord, momentum, carry = (f"{axis}{key}{index}" for key in ("c", "m", "carry"))
            fields.extend((coord, momentum))
            terms = {coord: 1, momentum: 1}
            if index:
                terms[f"{axis}carry{index - 1}"] = 1
            c.linear(phase, terms, {f"{axis}{index}": 1})
            dest = {f"{axis}{index}": -256}
            if index < 3:
                dest[carry] = 1
            c.step(phase, terms, 256, dest)

        # 59392/65536 = 29/32. Input m = 32*high + low with low unsigned.
        high, low, scaled = (axis + key for key in ("hi", "lo", "scaled"))
        fields.extend((high, low))
        c.linear("entry", {high: 29, low: 1}, {scaled: 1})
        for threshold in (1, 33, 65):
            c.step("entry", {low: 3}, threshold, {scaled: -1})
        q256, q65536 = axis + "q256", axis + "q65536"
        for divisor, quotient in ((256, q256), (65536, q65536)):
            numeric.floor_power_two(c, "byte1", {scaled: 1}, divisor, quotient + "bias")
            c.linear("byte2", {quotient + "bias": 1}, {quotient: 1}, -numeric.BIAS)
        c.linear("publish", {scaled: 1, q256: -256}, {f"mom{axis}0": 1})
        c.linear("publish", {q256: 1, q65536: -256}, {f"mom{axis}1": 1})
        c.linear("publish", {q65536: 1}, {f"mom{axis}2": 1})
        c.step("publish", {q65536: -1}, 1, {f"mom{axis}2": 256, f"mom{axis}3": 255})
    c.seal(MOVE_STAGES, fields, MOVE_OUTPUT)
    return c


def kernels(stock):
    return tuple((name, build(stock), ((name, stages, fields),))
                 for name, build, stages, fields in (
                     ("collision_box", box_kernel, BOX_STAGES, BOX_OUTPUT),
                     ("collision_diagonal", diagonal_kernel, DIAGONAL_STAGES, ("contact",)),
                     ("barrel_motion", movement_kernel, MOVE_STAGES, MOVE_OUTPUT),
                 ))


def barrel_motion(actor, invoke):
    require(actor["friction"] == FRICTION, "Barrel momentum needs a different friction coefficient")
    data = {}
    for axis in "xy":
        momentum = actor["mom" + axis]
        require(-30 * UNIT <= momentum <= 15 * UNIT, "Barrel momentum needs a split XY move")
        data.update(limbs(axis + "c", actor[axis]))
        data.update(limbs(axis + "m", momentum))
        data.update({axis + "hi": momentum >> 5, axis + "lo": momentum & 31})
    result = dict(zip(MOVE_OUTPUT, invoke("barrel_motion", data), strict=True))
    return {key: word(result, key, signed=True) for key in ("x", "y", "momx", "momy")}


def comparisons(invoke, batch):
    data = {}
    for slot, edges in enumerate(batch):
        for edge, (left, right) in enumerate(edges):
            for side, coordinate in (("a", left), ("b", right)):
                key = f"{slot}_{edge}{side}"
                data[key + "h"] = coordinate >> 16
                data[key + "l"] = coordinate & 0xffff
    masks = invoke("collision_box", data)
    require(len(masks) == BATCH and all(0 <= mask <= 15 for mask in masks), "Malformed stock collision mask")
    return masks[:len(batch)]


def diagonal_contact(invoke, x, y, radius, line):
    px, py, qx, qy = line[:4]
    dx, dy = qx - px, qy - py
    magnitude = abs(dx)
    require(magnitude == abs(dy) and magnitude in (16 * UNIT, 48 * UNIT, 64 * UNIT), "Collision needs another diagonal slope")
    corner = -radius if (dx < 0) == (dy < 0) else radius
    data = {}
    for index, sign in enumerate((1, -1)):
        for axis, rel, coefficient in (("x", x + sign * radius - px, dy), ("y", y + sign * corner - py, dx)):
            rel = -rel if coefficient < 0 else rel
            if magnitude == 48 * UNIT:
                high, low = rel >> 12, rel & 4095
            else:
                # For a power of two the fixed multiply is an arithmetic shift.
                # Put that word in the high limb with a zero low limb.
                # The existing stock comparison applies the same factor of
                # three to each side, preserving both order and equality.
                shift = 16 - ((magnitude // UNIT).bit_length() - 1)
                high, low = rel >> shift, 0
            data[f"{axis}{index}hi"] = high
            data[f"{axis}{index}lo"] = low
    contact, = invoke("collision_diagonal", data)
    require(contact in (0, 1), "Malformed stock diagonal contact")
    return bool(contact)


def scan(invoke, candidates):
    candidates = iter(candidates)
    while batch := list(islice(candidates, BATCH)):
        masks = comparisons(invoke, [edges for _, _, edges in batch])
        for (cell, record, _), mask in zip(batch, masks, strict=True):
            yield cell, record, mask == 15


def position(invoke, probe, journal=None, *, grounded_player=False):
    """Bind candidate decisions into the source trial, with host walks and links."""
    def test(terrain, actor, x, y, attempt, player=False):
        require(not player or (grounded_player and actor["z"] == actor["floorz"] and not actor["momz"]),
                "Stock collision requires the admitted grounded player trial")
        visits = terrain.metrics["bsp_node_visits"]
        leaf = terrain.locate(x, y)
        sector = terrain.leaf_sectors[leaf]
        floor, ceiling = terrain.heights(sector)
        dropoff, radius = floor, actor["radius"]
        attempt.update(subsector=leaf, sector=sector, bsp_depth=terrain.metrics["bsp_node_visits"] - visits,
                       things=[], lines=[], contacts=[], thing_cells=[], line_cells=[],
                       floorz=floor, ceilingz=ceiling, dropoffz=dropoff, floatok=False)

        def things():
            for cell in terrain.cells(x, y, radius + probe.MAX_RADIUS):
                for other in terrain.blocks[cell]:
                    reach = radius + other["radius"]
                    ox, oy = other["x"], other["y"]
                    yield cell, other, ((x, ox - reach), (ox + reach, x), (y, oy - reach), (oy + reach, y))

        seen = set()

        def lines():
            for cell in terrain.cells(x, y, radius):
                bx, by = cell
                start = terrain.blockmap[4 + by * terrain.width + bx]
                end = terrain.blockmap.index(0xffff, start)
                for identity in terrain.blockmap[start:end]:
                    if identity in seen:
                        continue
                    seen.add(identity)
                    px, py, qx, qy = terrain.lines[identity][:4]
                    yield cell, identity, ((x + radius, min(px, qx)), (max(px, qx), x - radius),
                                           (y + radius, min(py, qy)), (max(py, qy), y - radius))

        terrain.metrics["try_move_calls"] += 1
        # Cell traversal is recorded even when a cell's linked thing list is empty.
        thing_cells = list(terrain.cells(x, y, radius + probe.MAX_RADIUS))
        for cell, other, overlap in scan(invoke, things()):
            identity, flags = other["id"], other["flags"]
            attempt["things"].append(identity)
            terrain.metrics["thing_candidates"] += 1
            terrain.touched_objects.add(identity)
            if not overlap or identity == actor["id"]:
                continue
            require(not flags & probe.MF_TOUCHY, "Touchy actor contact")
            if player:
                require(not flags & probe.MF_SPECIAL, "Player trial needs live pickup semantics")
            if flags & probe.MF_SOLID:
                attempt["thing_cells"] = thing_cells[:thing_cells.index(cell) + 1]
                terrain.touched_block_cells.update(attempt["thing_cells"])
                attempt.update(reason="solid actor", blocker=identity)
                return False
        attempt["thing_cells"] = thing_cells
        terrain.touched_block_cells.update(thing_cells)

        line_cells = list(terrain.cells(x, y, radius))
        nonactivating_contact = False
        crossable_contact = False
        for cell, identity, overlap in scan(invoke, lines()):
            attempt["lines"].append(identity)
            terrain.metrics["line_candidates"] += 1
            terrain.touched_lines.add(identity)
            if not overlap:
                continue
            px, py, qx, qy, flags, special, front, back = terrain.lines[identity]
            terrain.metrics["line_box_side_comparisons"] += 1
            if px != qx and py != qy and not diagonal_contact(invoke, x, y, radius, terrain.lines[identity]):
                continue
            attempt["contacts"].append(identity)
            blocking = probe.ML_BLOCKING | (0 if player else probe.ML_BLOCKMONSTERS)
            if back is None or flags & blocking:
                require(not nonactivating_contact, "Earlier special contact needs the blocked-trial branch")
                attempt["line_cells"] = line_cells[:line_cells.index(cell) + 1]
                terrain.touched_line_cells.update(attempt["line_cells"])
                attempt.update(reason="blocking line", blocker=identity)
                return False
            if special:
                require(not player and actor["type"] != 0 and actor["z"] == actor["floorz"] and not actor["momz"]
                        and special in (62, 103, 109, 126),
                        "Contacted special needs line activation")
                nonactivating_contact |= special == 109
                if special == 126:
                    old_side = probe.point_side(actor["x"], actor["y"], px, py, qx - px, qy - py)
                    new_side = probe.point_side(x, y, px, py, qx - px, qy - py)
                    crossable_contact |= new_side != old_side
            floor1, ceil1 = terrain.heights(front)
            floor2, ceil2 = terrain.heights(back)
            floor, ceiling, dropoff = max(floor, floor1, floor2), min(ceiling, ceil1, ceil2), min(dropoff, floor1, floor2)
            attempt.update(floorz=floor, ceilingz=ceiling, dropoffz=dropoff)
        attempt["line_cells"] = line_cells
        terrain.touched_line_cells.update(line_cells)

        z, height = actor["z"], actor["height"]
        mask, = comparisons(invoke, [((ceiling, floor + height - 1), (ceiling, z + height - 1),
                                      (z + 24 * UNIT, floor - 1), (dropoff + 24 * UNIT, floor - 1))])
        attempt["floatok"] = bool(mask & 1)
        if actor["flags"] & probe.MF_DROPOFF:
            mask |= 8
        for bit, reason in enumerate(("clearance", "headroom", "step up", "dropoff")):
            if not mask & (1 << bit):
                require(not nonactivating_contact, "Earlier special contact needs the blocked-trial branch")
                attempt.update(reason=reason)
                return False
        attempt.update(reason="accepted")
        require(not crossable_contact, "Monster crossed a teleport line")
        actor.update(x=x, y=y, floorz=floor, ceilingz=ceiling, dropoffz=dropoff, subsector=leaf)
        if not player:
            actor.update(z=floor, flags=actor["flags"] & ~probe.MF_INFLOAT)
        return True

    if journal is None:
        return test

    def observe(terrain, actor, x, y, attempt, player=False):
        direction = actor["movedir"]
        accepted = test(terrain, actor, x, y, attempt, player)
        journal.append({"actor": actor["id"], "direction": direction, "x": x, "y": y, "accepted": accepted, **attempt})
        return accepted

    return observe


def compare_trials(trials, rows, aliases):
    """Check both candidate walks and the exact native P_TryMove inputs and result."""
    native = []
    active = None
    for row in rows:
        if row[:2] == ["TT_MOVE", "before"]:
            require(active is None, "Overlapping native movement observations")
            active = {"before": list(map(int, row[2:6])), "things": [], "lines": []}
        elif row[:2] == ["TT_MOVE", "after"]:
            require(active is not None, "Native movement result has no ingress")
            if active["before"][0] != 1:
                native.append(active | {"after": list(map(int, row[2:]))})
            active = None
        elif active is not None and row[0] in ("TT_THING", "TT_LINE"):
            active["things" if row[0] == "TT_THING" else "lines"].append(int(row[1]))
    require(active is None and len(native) == len(trials), "Native nonplayer trial count differs")
    for trial, observed in zip(trials, native, strict=True):
        accepted = int(trial["accepted"])
        expected = {"before": [trial[key] for key in ("actor", "direction", "x", "y")],
                    "things": [aliases.get(identity, identity) for identity in trial["things"]], "lines": trial["lines"],
                    "after": [accepted, *(trial[key] for key in ("floorz", "ceilingz", "dropoffz")), -accepted,
                              int(trial["floatok"])]}
        require(expected == observed, f"Native movement trial differs for actor {trial['actor']}")
    return native
