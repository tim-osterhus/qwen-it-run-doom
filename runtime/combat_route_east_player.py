"""Compile the stock player through the east corridor and west return."""

from contextlib import contextmanager, nullcontext
from copy import deepcopy
from importlib import import_module
from itertools import product
from unittest.mock import patch

from runtime.stock_session import require


TURN = 1052
DISPLAYS = range(TURN, 1056)
APPROACH_DISPLAYS = range(1056, 1059)
SATURATED_DISPLAYS = range(1059, 1067)
LATE_DISPLAYS = range(1067, 1071)
RETURN_TURN = 1071
USE_DISPLAY = 1072
WEST_TURN = 1073
WEST_DISPLAYS = range(WEST_TURN, 1079)
WEST_ACCELERATION = range(1079, 1085)
WEST_SATURATED = range(1085, 1095)
WEST_EXIT = range(1095, 1100)
NORTH_TURN = 1100
NORTH_APPROACH = range(1101, 1103)
NORTH_DROP = 1103
NORTH_FALL = range(NORTH_DROP, 1107)
EXTRA_ITEM_DISPLAY = 1057
TURN_COMMAND = bytes.fromhex("00004000")
FORWARD_COMMAND = bytes.fromhex("32000000")
RETURN_COMMAND = bytes.fromhex("0000c000")
USE_COMMAND = bytes.fromhex("00000002")
CELLS = ((14, 10), (14, 11))
EXTRA_CELLS = ((15, 10), (15, 11))
LAST_CELLS = ((16, 10), (16, 11))
RELINK_CELLS = (CELLS[0], EXTRA_CELLS[0])
WEST_RELINK_CELLS = (EXTRA_CELLS[0], LAST_CELLS[0])
NORTH_CELLS = ((13, 10), (13, 11))
NORTH_RELINK_CELLS = (NORTH_CELLS[0], CELLS[0])
NORTH_UPPER_RELINK = (NORTH_CELLS[1], CELLS[1])
NORTH_ITEMS = (60, 59, 57, 55)
NORTH_LEAF = 572
LIFT_LINE = 307
NORTH_CONTACT = "lift_line_contact"
EXTRA_ITEM = 329
EXTRA_ITEM_OVERLAP = "East item overlaps the certified player movement box"
BOUNDS = (-554, -544, -816, -815)
LEAF = 562
LATE_LEAVES = ((563, -400, 569), (567, -384, 558))
EAST_MOMENTUM = ((8, 14), (0, 0))
WEST_MOMENTUM = ((-15, -9), (-1, -1))
NORTH_MOMENTUM = ((-13, -10), (1, 3))
FALL_MOMENTUM = ((-10, -10), (4, 4))


def command_for(display):
    require(TURN <= display < NORTH_FALL.stop, "Display is outside the east player profile")
    if display == USE_DISPLAY:
        return USE_COMMAND
    if display in (RETURN_TURN, WEST_TURN, NORTH_TURN):
        return RETURN_COMMAND
    return TURN_COMMAND if display == TURN else FORWARD_COMMAND


def release_use_latch(ingress, command):
    """Apply the released Use button before the west turn's XY prefix."""
    player = ingress["player"]
    require(ingress["epoch"] == WEST_TURN and command == RETURN_COMMAND and player["usedown"] == 1,
            "The west turn requires the latched Use state and released button")
    return ingress | {"player": player | {"usedown": 0}}


def fall_reference(cpu, ingress, command, tables):
    """Source arithmetic for the lift drop and subsequent free fall."""
    actor = ingress["thinkers"]["1"]["state"]
    airborne = ingress["epoch"] != NORTH_DROP
    source = cpu.source_move(ingress, bytes(4) if airborne else command, tables)
    momentum = source["thrusts"][-1]
    source["command"] = cpu.command_fields(command)
    source["friction_momentum"] = momentum
    if airborne:
        source["camera"]["viewz"] = actor["z"] + ingress["player"]["viewheight"]
    return source


def verify_fall(cpu, player, ingress, movement, command):
    reference = fall_reference(cpu, ingress, command, player.tables)
    cpu.exact(movement["emitted"], reference)
    actor = ingress["thinkers"]["1"]["state"]
    z, momz = actor["z"], actor["momz"]
    output = movement["emitted"]["packets"]["movement"]
    require((output["z"], output["momz"]) == (z + momz, momz - cpu.UNIT if momz else -2 * cpu.UNIT),
            "Stock player free-fall packet differs from source gravity")


def calculate_bob(cpu, program, tables, clock, anchors):
    """Use source Q16 arithmetic over the live low bytes of either sign."""
    uncapped = cpu.uncapped
    squares, split, quotient, parity, products, publish = uncapped.PHASES
    samples = [[(anchor + offset) ** 2 >> 16 for offset in range(256)] for anchor in anchors]
    lows = tuple(map(min, samples))
    bob_base = (sum(lows) >> 10) << 8
    square_max = sum(map(max, samples)) - 4 * bob_base
    bob_max = square_max >> 2
    require(bob_base + bob_max < 16 * cpu.UNIT, "Momentum cell reaches the capped bob branch")
    for axis, base, values in zip("xy", lows, samples, strict=True):
        uncapped.table(program, squares, f"m{axis}0", 0, (f"square_{axis}",),
                       [(value - base,) for value in values])

    total = {"square_x": 1, "square_y": 1}
    residue = sum(lows) - 4 * bob_base
    program.linear(split, total, {"square_sum": 1}, residue)
    for edge in range(256, square_max + 1, 256):
        program.step(split, total, edge - residue, {"square_high": 1})
    for divisor, output in ((4, "bob_delta"), (8, "half_delta")):
        program.linear(quotient, {"square_high": 256 // divisor}, {output: 1})
        for edge in range(divisor, 256, divisor):
            program.step(quotient, {"square_sum": 1, "square_high": -256}, edge, {output: 1})

    program.keep(parity, ("bob_delta", "half_delta"))
    program.keep(products, ("bob_delta",))
    weapon = (128 * clock) & 8191
    _, _, top, _ = cpu.extended.source_weapon()
    quantities = (
        ("view_delta", "half_delta", bob_base // 2, bob_max // 2, 0,
         cpu.trig(tables.rom, (409 * clock) & 8191)[1], uncapped.VIEW),
        ("x_delta", "bob_delta", bob_base, bob_max, cpu.UNIT,
         cpu.trig(tables.rom, weapon)[0], uncapped.ORIGIN[:4]),
        ("y_delta", "bob_delta", bob_base, bob_max, top * cpu.UNIT,
         cpu.trig(tables.rom, weapon & 4095)[1], uncapped.ORIGIN[4:]),
    )
    for output, selector, origin, limit, bias, coefficient, lanes in quantities:
        start = ((origin * coefficient) >> 16) + bias
        end = (((origin + limit) * coefficient) >> 16) + bias
        slope = round(coefficient / cpu.UNIT)
        if slope:
            program.linear(products, {selector: slope}, {output: 1})
        uncapped.table(program, products, selector, 0, (output,),
                       [((((origin + offset) * coefficient) >> 16) + bias - start - slope * offset,)
                        for offset in range(limit + 1)])
        uncapped.pack(program, output, start, min(start, end), max(start, end), lanes,
                      signed_top=lanes == uncapped.VIEW)
    uncapped.pack(program, "bob_delta", bob_base, bob_base, bob_base + bob_max, uncapped.BOB)
    program.keep("mv_publish", uncapped.BOB)
    cpu.bind.copy_many(program, uncapped.BOB, cpu.bind.S_OK[2:-1])


def allow_uncapped_momentum(cpu, program):
    """Remove the cap's negative-X restriction after keeping the live signed bounds."""
    phase = "mv_guard"
    terms = {program.work["mx2"]: -512, program.work["mx3"]: -512 * 256}
    maximum = cpu.extended.source_weapon()[-1]
    threshold = 1 - (65536 - maximum)
    gates = [terms | {0: 512 * (offset - threshold) / cpu.port.thrust.ANCHOR} for offset in (.25, .75)]
    require(cpu.bind.a.clear_rows(program, lambda label, row: label == phase and row[0] in gates
                                 and program.raw["mv_bad"] in row[2]) == 2,
            "The cap's inherited negative-X admission rows changed")


@contextmanager
def uncapped_bob(cpu, clock, anchors, line_cells=None):
    """Install the signed uncapped camera using the stock packet layout."""
    inherited = cpu.compile_player

    def compile_player(requested_clock, requested_anchors=None, *, coasting=True):
        require((requested_clock, requested_anchors, coasting) == (clock, anchors, False),
                "East profile requires the admitted clock, momentum cell and full command path")

        def calculate(program, tables):
            calculate_bob(cpu, program, tables, clock, anchors)

        with (patch.object(cpu.uncapped, "calculate", calculate),
              patch.object(cpu, "compact_products", lambda *_: None)):
            program, wire, tables, plan = inherited(clock, anchors, coasting=False)
        allow_uncapped_momentum(cpu, program)
        cpu.bind.ticker_chase.relocate(program)
        if line_cells is not None:
            plan = with_line_effects(cpu, tables, plan, line_cells)
        return program, wire, tables, plan | {"graph_sha256": cpu.port.graph_hash(program),
                                             "ffn_rows": len(program.labels) - program.labels.count("vacant")}

    with patch.object(cpu, "compile_player", compile_player):
        yield


def certificate(cpu, tables, box, center_cells, line_cells, thing_cells, *, leaf_edges=(), admit_lift=False):
    world, unit = tables.world, cpu.UNIT
    west, east, south, north = box
    corners = tuple(product((west, east), (south, north)))
    require({world.cell({"x": x, "y": y}) for x, y in corners} == set(center_cells)
            and {cell for x, y in corners for cell in world.cells(x, y, 16 * unit)} == set(line_cells)
            and {cell for x, y in corners for cell in world.cells(x, y, 48 * unit)} == set(thing_cells),
            "East corridor blockmap footprint changed")
    regions = []
    left, leaf = west, NORTH_LEAF if admit_lift else LEAF
    for index, edge, following in leaf_edges:
        x, _, dx, dy, *_ = world.nodes[index]
        require(x == edge * unit and dx == 0 and dy, "East corridor BSP divider changed")
        if left <= min(east, x):
            regions.append((left, min(east, x), leaf))
        left, leaf = max(left, x + 1), following
    if left <= east:
        regions.append((left, east, leaf))
    for left, right, leaf in regions:
        require(world.leaf_sectors[leaf] == (33 if leaf == NORTH_LEAF else cpu.port.base.SECTOR),
                "East corridor sector changed")
        for index, side in cpu.port.base.leaf_path(world, leaf):
            x, y, dx, dy, *_ = world.nodes[index]
            require(not (dx and dy and (left <= x <= right or south <= y <= north))
                    and {cpu.port.base.probe.point_side(px, py, x, y, dx, dy, bsp=True)
                         for px, py in product((left, right), (south, north))} == {side},
                    "East corridor crosses a BSP partition")
    radius = 16 * unit
    for line in {identity for cell in line_cells for identity in cpu.extended.cell_lines(world, cell)}:
        x, y, end_x, end_y, flags, special, front, back = world.lines[line]
        if admit_lift and line == LIFT_LINE:
            require((x, y, end_x, end_y, flags, special, front, back) ==
                    (-576 * unit, -832 * unit, -576 * unit, -576 * unit, 20, 88, 31, 33),
                    "North corridor lift geometry changed")
            continue
        require(west - radius >= max(x, end_x) or east + radius <= min(x, end_x)
                or south - radius >= max(y, end_y) or north + radius <= min(y, end_y),
                "East corridor contacts a map line")
    return thing_cells


@contextmanager
def north_thing_ingress(cpu, legacy=None):
    """Check the full pickup chain while using the stock one-witness input ABI."""
    inherited = cpu.relink.operand

    def operand(wire, raw, tables, plan, frozen=None):
        display = raw["epoch"]
        falling = display in NORTH_FALL
        require(display in NORTH_APPROACH or falling, "North thing scan is outside the admitted lift approach")
        mover = raw["thinkers"]["1"]["state"]
        radius = mover["radius"]
        _, _, _, north = plan["corridor_fx16"]
        if falling:
            tables.states.update(cpu.port.source_program()[1])
            unit = cpu.UNIT
            floor = raw["sectors"]["33"]["floorheight"]
            z, momz = mover["z"], mover["momz"]
            require(mover["sector"] == 33 and mover["subsector"] == NORTH_LEAF and -16 * unit <= floor <= -4 * unit
                    and floor < z + momz <= z <= 0 and -5 * unit <= z and -4 * unit <= momz
                    and not (z % unit or momz % unit or floor % unit) and raw["player"]["viewheight"] == 41 * unit
                    and (mover["z"] > mover["floorz"]) == (display != NORTH_DROP), "North player left the admitted free fall")
            trial_xy = fall_reference(cpu, raw, command_for(display), tables)["trial"]
        heads = raw["block_heads"].copy()
        checked = []
        for cell in NORTH_CELLS:
            block = str(cell[0] + cell[1] * tables.world.width)
            who = heads.pop(block, 0)
            while who:
                row = raw["thinkers"][str(who)]
                actor = row["state"]
                require(who in NORTH_ITEMS and who not in checked and row["kind"] == "mobj"
                        and actor["flags"] & cpu.port.base.probe.MF_SPECIAL and tables.world.cell(actor) == cell
                        and (radius, actor["radius"]) == (16 * cpu.UNIT, 20 * cpu.UNIT), "North pickup is inside the movement extent")
                reach = radius + actor["radius"]
                if falling:
                    separated = (max(abs(actor[axis] - target) for axis, target in zip("xy", trial_xy, strict=True)) >= reach
                                 or not -8 * unit <= actor["z"] - z <= mover["height"])
                else:
                    separated = actor["y"] - north >= reach
                require(separated, "North pickup is inside the movement extent")
                checked.append(who)
                who = actor["bnext"]
        require(tuple(checked) == NORTH_ITEMS, "North pickup blockmap order changed")
        packed = raw | {"block_heads": heads}
        if not falling:
            return inherited(wire, packed, tables, plan, frozen)

        demo = cpu.bind.player_demo
        player_inputs = demo.player_inputs

        def checked_inputs(state, command):
            actor = state["thinkers"]["1"]["state"]
            record = state["thinkers"]["1"] | {"state": actor | {"floorz": actor["z"]}}
            validated, _ = player_inputs(state | {"thinkers": state["thinkers"] | {"1": record}}, command)
            return validated, actor

        with (patch.object(cpu.port.base, "SECTOR", 33), patch.object(demo, "player_inputs", checked_inputs)):
            entry = inherited(wire, packed, tables, plan, frozen)
        for name, cell in zip(cpu.relink.HEADS[:2], plan["block_cells"], strict=True):
            value = raw["block_heads"].get(str(cell), 0)
            require(value in (0, 1, cpu.port.base.COLLIDER, *NORTH_ITEMS), "Unqualified north relink head")
            entry[plan["block_ingress_lanes"][name]] = value
        return entry

    with (patch.object(cpu.relink, "operand", operand),
          patch.object(legacy, "operand", operand) if legacy is not None else nullcontext()):
        yield


def extra_item_clearance(cpu, raw, tables, plan):
    record = raw["thinkers"][str(EXTRA_ITEM)]
    actor = record["state"]
    radius = raw["thinkers"]["1"]["state"]["radius"]
    require(record["kind"] == "mobj" and actor["type"] == 77 and actor["flags"] & cpu.port.base.probe.MF_SPECIAL
            and (radius, actor["radius"]) == (16 * cpu.UNIT, 20 * cpu.UNIT), "East scan needs the live pickup and radii")
    west, east, south, north = plan["corridor_fx16"]
    x, y = actor["x"], actor["y"]
    reach = radius + actor["radius"]
    separation = max(west - x, x - east, south - y, y - north)
    require(separation >= reach, EXTRA_ITEM_OVERLAP)
    bx, by = EXTRA_CELLS[1]
    world = tables.world
    cell = str(bx + by * world.width)
    require(world.cell(actor) == (bx, by) and raw["block_heads"].get(cell) == EXTRA_ITEM and actor["bnext"] == 0,
            "East scan needs the pickup alone in the expanded blockmap cell")
    return {"actor": EXTRA_ITEM, "separation": separation, "combined_radius": reach, "cell": cell}


@contextmanager
def extra_thing_ingress(cpu, display, legacy=None):
    """Prove the second item clear before adapting the single-witness packer."""
    if not EXTRA_ITEM_DISPLAY <= display < NORTH_TURN:
        yield
        return
    inherited = cpu.relink.operand

    def operand(wire, raw, tables, plan, frozen=None):
        proof = extra_item_clearance(cpu, raw, tables, plan)
        heads = raw["block_heads"].copy()
        del heads[proof["cell"]]
        return inherited(wire, raw | {"block_heads": heads}, tables, plan, frozen)

    with patch.object(cpu.relink, "operand", operand):
        if legacy is None:
            yield
        else:
            with patch.object(legacy, "operand", operand):
                yield


@contextmanager
def usedown_ingress(cpu, legacy=None):
    """Pack movement after the completed Use phase while keeping its live state."""
    inherited = cpu.relink.operand
    make_command = cpu.make_command

    def operand(wire, raw, tables, plan, frozen=None):
        player = raw["player"]
        tail = raw["sentinel"]["prev"]
        door = raw["thinkers"].get(str(tail), {})
        require(raw["epoch"] == USE_DISPLAY and player["usedown"] == 1 and door.get("kind") == "door"
                and door["state"]["next_dispatch"] == raw["epoch"]
                and raw["sector_extra"][str(door["state"]["sector"])].get("ceilingdata") == tail,
                "Stock player requires the completed Use phase")
        # The older packer's latch guard predates Use. It does not pack
        # usedown, so only the packer view needs the accepted value.
        return inherited(wire, raw | {"player": player | {"usedown": 0}}, tables, plan, frozen)

    def artifact(state, graph, command, limit):
        if state["epoch"] == USE_DISPLAY and command == USE_COMMAND:
            return {"schema": cpu.SCHEMA, "epoch": state["epoch"], "state_sha256": cpu.state_digest(state),
                    "graph_sha256": graph, "effective_hex": command.hex()}
        return make_command(state, graph, command, limit)

    with (patch.object(cpu.relink, "operand", operand), patch.object(cpu, "make_command", artifact),
          patch.object(legacy, "operand", operand) if legacy is not None else nullcontext()):
        yield


def admit_use_buttons(cpu, program):
    for phase, field, fault in (("entry", "in_demo3", "bad"), ("mv_guard", cpu.bind.COMMAND_OUT[-1], "mv_bad")):
        terms = {program.work[field]: 512}
        gates = [terms | {0: 512 * (offset - 1) / cpu.port.thrust.ANCHOR} for offset in (.25, .75)]
        require(cpu.bind.a.clear_rows(program, lambda label, row: label == phase and row[0] in gates
                                     and program.raw[fault] in row[2]) == 2,
                "Stock player's zero-button guard changed")


@contextmanager
def use_plan(cpu):
    inherited = cpu.port.component_plan

    def component_plan(*args, **kwargs):
        plan = inherited(*args, **kwargs)
        return plan | {"command": plan["command"] | {"admitted_buttons_mask": USE_COMMAND[-1]}}

    with patch.object(cpu.port, "component_plan", component_plan):
        yield


def scan_east(cpu, inherited, program, tables, line_cells, *, block_cells=RELINK_CELLS):
    """Publish the horizontal center-cell relink and ordered line-cell bits."""
    inherited(program, tables)
    bind, relink = cpu.bind, cpu.relink
    old, new = relink.OLD_EAST, relink.NEW_EAST
    for phase, output in (("mv_path", old), ("mv_clearance", new)):
        require(bind.a.clear_rows(program, lambda label, row: label == phase and set(row[2]) == {program.raw[output]}) == 2,
                "Inherited horizontal relink selector layout changed")

    _, _, x2, x3 = cpu.port.movement.word("move_in", "x")
    divider = tables.world.origin[0] // cpu.UNIT + 128 * block_cells[1][0]
    program.step("mv_path", {x2: 1, x3: 256}, 65536 + divider, {old: 1})
    program.step("mv_clearance", {"unit_trial_x": 1}, divider, {new: 1})
    addresses = [x + y * tables.world.width for x, y in block_cells]
    low, high = cpu.port.thrust.word_limbs(addresses[0], 2)
    require(addresses[1] == addresses[0] + 1 and low < 255, "East relink address carries into another byte")
    cpu.uncapped.remove_destinations(program, "mv_decide", relink.ADDRESSES)
    first, second, third, fourth = relink.ADDRESSES
    program.linear("mv_decide", {old: 1}, {first: 1}, low)
    program.linear("mv_decide", {new: 1}, {third: 1}, low)
    program.linear("mv_decide", {}, {second: 1, fourth: 1}, high)

    scan = cpu.extended.SCAN
    phase = "mv_clearance"
    cpu.uncapped.remove_destinations(program, phase, (scan,))
    if line_cells == (*CELLS, *EXTRA_CELLS, *LAST_CELLS):
        origin = tables.world.origin[0] // cpu.UNIT
        program.linear(phase, {}, {scan: 1}, 15)
        program.step(phase, {"unit_trial_x": 1}, origin + 128 * EXTRA_CELLS[0][0] + 16, {scan: -3})
        program.step(phase, {"unit_trial_x": 1}, origin + 128 * LAST_CELLS[0][0] - 16, {scan: 48})
        return
    program.linear(phase, {}, {scan: 1}, 3)
    if line_cells[0][0] == block_cells[0][0]:
        program.step(phase, {"unit_trial_x": 1}, divider - 16, {scan: 12})
        program.step(phase, {"unit_trial_x": 1}, divider + 16, {scan: -3})
    elif line_cells[-1] == LAST_CELLS[-1]:
        program.step(phase, {"unit_trial_x": 1}, divider + 128 - 16, {scan: 12})


def with_line_effects(cpu, tables, plan, line_cells):
    return plan | {"effects": plan["effects"] | {"line_cells": line_cells,
                   "line_addresses": [cpu.extended.cell_lines(tables.world, cell) for cell in line_cells]}}


def north_contact_port(cpu, program, wire, plan):
    bind, stock = cpu.bind, cpu.port.stock
    matrices = bind.weights(program)
    attention = tuple(matrices["attn_" + name] for name in ("q", "k", "v", "output"))
    pair = next(pair for pair in bind.quiet_pairs(program, attention, bind.EARLY)
                if pair[0] not in program.relink_lanes)
    bind.name_pair(program, NORTH_CONTACT, pair)
    program.relink_lanes += (pair[0],)
    group = wire["movement_commit_physical_group"]
    reserved = set(program.b4_outputs.values())
    reserved.update(channel for spec in wire["live_frame_state"].values()
                    if isinstance(spec, dict) and spec.get("group") == group for channel in spec["channels"])
    channel = next(i for i in range(135, 224) if i not in reserved and not attention[2][group * stock.HEAD + i].any())
    program.b4_outputs[NORTH_CONTACT] = channel
    phase = "mv_clearance"
    program.step(phase, {"unit_trial_x": 1, "fraction_x": 1}, -591, {NORTH_CONTACT: 1})
    program.step(phase, {"unit_trial_x": 1}, -560, {NORTH_CONTACT: -1})
    bind.copy_many(program, (NORTH_CONTACT,), ("mv_decide", "mv_finish", "mv_snap", "mv_snap_mid", "mv_snap_next", "mv_publish"))
    packet = plan["effects"]["packet"]
    packet["fields"].append((NORTH_CONTACT, 1))
    packet["channels"].append(channel)
    plan["effects"]["thing_columns"] = (13, 14)


def north_handoff(study, ingress, cut, effects, plan):
    """Consume the stock terminal's lift contact and relink the live player."""
    from runtime import combat_route_carry as carry

    require((ingress["epoch"] in NORTH_APPROACH or ingress["epoch"] in NORTH_FALL) and cut["epoch"] == ingress["epoch"]
            and effects[NORTH_CONTACT] in (0, 1), "Stale or malformed north player terminal")
    _, _, _, lumps = carry.source_inputs(study)
    chase = import_module("chase_callback")
    raw = deepcopy(ingress)
    actors = chase.actors_from(raw)
    terrain = chase.read_world(raw, lumps, actors)
    before = actors[1]
    actor = cut["thinkers"]["1"]["state"].copy()
    x, y, radius = (actor[key] for key in ("x", "y", "radius"))
    line_mask = effects["line_cell_mask"]
    line_cells = [tuple(cell) for bit, cell in enumerate(plan["effects"]["line_cells"]) if line_mask & (1 << bit)]
    columns = plan["effects"]["thing_columns"]
    thing_mask, row_mask = effects["thing_x_mask"], effects["thing_y_mask"]
    thing_cells = [(column, row) for bit, column in enumerate(columns) if thing_mask & (1 << bit) for row in (10, 11)]
    require(row_mask == 24 and line_cells == list(terrain.cells(x, y, radius))
            and thing_cells == list(terrain.cells(x, y, radius + 32 * 65536)), "North stock scan mask differs from its trial")
    leaf = terrain.locate(x, y)
    sector = terrain.leaf_sectors[leaf]
    require(leaf == actor["subsector"] and terrain.sectors[sector] == (actor["floorz"], actor["ceilingz"]),
            "North stock movement did not publish the matching leaf and sector aperture")
    line = terrain.lines[LIFT_LINE]
    touches = x - radius < line[0] < x + radius and y + radius > line[1] and y - radius < line[3]
    require(bool(effects[NORTH_CONTACT]) == touches, "North stock lift contact does not match the trial box")
    lines = list(dict.fromkeys(identity for cells, addresses in zip(plan["effects"]["line_cells"],
        plan["effects"]["line_addresses"], strict=True) if tuple(cells) in line_cells for identity in addresses))
    trial = {"reason": "accepted", "x": x, "y": y, "subsector": leaf, "sector": sector, "line_cells": line_cells,
             "thing_cells": thing_cells, "things": [item["id"] for cell in thing_cells for item in terrain.blocks[cell]],
             "lines": lines, "contacts": [LIFT_LINE] if effects[NORTH_CONTACT] else [], "floatok": True,
             **{key: actor[key] for key in carry.HEIGHTS}}
    chase.stamp_attempts(raw, actor, [trial], terrain)
    chase.relink(raw, actors, actor, before, terrain, trial)
    require(all(raw[key] == cut[key] for key in ("validcount", "line_stamps", "scratch", "block_heads")),
            "North stock cut differs from the ordered world relink")
    record = cut["thinkers"]["1"] | {"state": actor}
    return cut | {"thinkers": raw["thinkers"] | {"1": record}}, trial


@contextmanager
def fall_sector_guard(cpu):
    movement = cpu.port.movement
    original = movement.exact_word_guard

    def guard(program, phase, source, name, expected, bad):
        if phase == "mv_path" and name == "sector_floor":
            return
        if phase == "mv_path" and name == "sector":
            expected = 33
        return original(program, phase, source, name, expected, bad)

    with patch.object(movement, "exact_word_guard", guard):
        yield


@contextmanager
def fall_projection(cpu):
    """Restore signed momentum bytes to the established movement packet."""
    bind, movement, stock = cpu.bind, cpu.port.movement, cpu.port.stock
    inherited = bind.weights

    def weights(program):
        result = inherited(program)
        values = result["attn_v"]
        for limb in movement.word("out", "momz")[2:]:
            row = 3 * stock.HEAD + movement.OUT.index(limb)
            lane = program.work["pub_" + limb]
            require(values[row, lane] == 0, "Stock momentum Z already has a projection edge")
            values[row, lane] = 1 / 256
        return result

    with patch.object(bind, "weights", weights):
        yield


def fall_arithmetic(cpu, program, *, airborne):
    """Keep the original command packet while selecting the free-fall move."""
    bind, movement = cpu.bind, cpu.port.movement
    scan_z = movement.word("scan", "z")
    scan_momz = movement.word("scan", "momz")
    z_guard = {program.work[name]: 1 for name in (*scan_z, *scan_momz)}
    require(bind.a.clear_rows(program, lambda label, row: label == "mv_guard" and row[1] == z_guard
                             and program.raw["mv_bad"] in row[2]) == 1, "Inherited grounded player guard changed")
    for words in (scan_z, scan_momz):
        program.linear("mv_guard", dict.fromkeys(words[:2], 1), {"mv_bad": 1})
    if airborne:
        products = {program.raw[f"w{axis}{digit}"] for axis in "xy" for digit in (1, 2, 3)}
        require(bind.a.clear_rows(program, lambda label, row: label == "fixed_mul"
                                 and set(row[2]) <= products and row[2]) == 24,
                "Stock thrust product layout changed")
        view = cpu.uncapped.VIEW
        cpu.uncapped.remove_destinations(program, "mv_guard", view)
        program.linear("mv_guard", {scan_z[2]: 1}, {view[2]: 1}, 41)
        program.step("mv_guard", {scan_z[3]: 1}, 128, {view[2]: -256})

    for current, output in zip(cpu.port.thrust.MOM, movement.FRICTION_MOM, strict=True):
        program.linear("mv_move3", {current: 1}, {output: 1})
    bind.a.reroute(program, "mv_move3", lambda: program.route("mv_move3", "mv_path"))

    phase = "mv_finish"
    z, momz = (movement.word("move_in", field)[2] for field in ("z", "momz"))
    out_z, out_momz = (movement.word("out", field) for field in ("z", "momz"))
    cpu.uncapped.remove_destinations(program, phase, (*out_z, *out_momz))
    step = {z: 1, momz: 1}
    program.digit(phase, step, out_z[2], None, 0, 510)
    program.step(phase, step, 1, {out_z[3]: 255})
    program.linear(phase, {momz: 1}, {out_momz[2]: 1}, -1)
    program.step(phase, {momz: -1}, 0, {out_momz[2]: 255})
    program.linear(phase, {}, {out_momz[3]: 255}, 1)
    for field in ("z", "momz", "floorz", "dropoffz"):
        signed_limbs = movement.word("out", field)[2:]
        bind.copy_many(program, signed_limbs, ("mv_snap", "mv_snap_mid", "mv_snap_next"))
        for limb in signed_limbs:
            program.linear("mv_publish", {limb: 1}, {"pub_" + limb: 1})
    cpu.extended.release_suffix(program)


@contextmanager
def saturated_bob(cpu, clocks, line_cells, *, use=False, momentum=EAST_MOMENTUM, north=False, falling=False, airborne=False):
    inherited = cpu.compile_player

    def compile_player(clock, anchors=None, *, coasting=True):
        require(clock in clocks and anchors is None and coasting, "East saturated camera requires its admitted clock and packet layout")
        with patch.object(cpu, "restrict_clock", lambda *_: None), fall_sector_guard(cpu) if falling else nullcontext():
            program, wire, tables, plan = inherited(clocks.start)
        with patch.object(cpu.bind, "guard_outside", lambda *_: None):
            cpu.uncapped.admit(program)
        allow_uncapped_momentum(cpu, program)
        if use:
            admit_use_buttons(cpu, program)
        if north:
            north_contact_port(cpu, program, wire, plan)
        if falling:
            fall_arithmetic(cpu, program, airborne=airborne)
        for axis, (low, high) in zip("xy", momentum, strict=True):
            cpu.bind.guard_outside(program, "mv_guard", {f"m{axis}2": 1, f"m{axis}3": 256},
                                  low & 65535, high & 65535, "mv_bad")
        cpu.bind.ticker_chase.relocate(program)
        plan = with_line_effects(cpu, tables, plan, line_cells)
        return program, wire, tables, plan | {"clock": clock, "graph_sha256": cpu.port.graph_hash(program),
                "ffn_rows": len(program.labels) - program.labels.count("vacant")}

    with patch.object(cpu, "compile_player", compile_player):
        yield


@contextmanager
def profile(cpu, ingress):
    from runtime import combat_route_first_actor as south

    display = ingress["epoch"]
    command = command_for(display)
    clock = display - 1
    tables = cpu.port.base.source_tables()
    tables.states.update(cpu.port.source_program()[1])
    falling = display in NORTH_FALL
    airborne = falling and display != NORTH_DROP
    source = fall_reference(cpu, ingress, command, tables) if falling else cpu.source_move(ingress, command, tables)
    anchors = tuple(value & ~255 for value in source["thrusts"][-1])
    horizontal = display >= SATURATED_DISPLAYS.start
    east_saturated = horizontal and display <= WEST_TURN
    west_saturated = display in WEST_SATURATED or display in WEST_EXIT or display == NORTH_TURN
    north = display in NORTH_APPROACH or falling
    use = display == USE_DISPLAY
    leaf_edges = ()
    bounds = BOUNDS
    if display in APPROACH_DISPLAYS:
        bounds = (-546, -539, -816, -815) if display == APPROACH_DISPLAYS.start else (-540, -525, -816, -815)
    thing_cells = (*CELLS, *EXTRA_CELLS) if display >= EXTRA_ITEM_DISPLAY else CELLS
    center_cells, line_cells = (CELLS[0],), CELLS
    block_cells = RELINK_CELLS
    clocks = range(clock, clock + 1)
    if east_saturated:
        bounds = (-526, -440, -816, -815)
        center_cells, line_cells = RELINK_CELLS, (*CELLS, *EXTRA_CELLS)
        clocks = range(SATURATED_DISPLAYS.start - 1, SATURATED_DISPLAYS.stop - 1)
        require(8 * cpu.UNIT <= source["thrusts"][-1][0] < 15 * cpu.UNIT,
                "East thrust left the saturated bob momentum range")
    if display >= LATE_DISPLAYS.start:
        south_facing = display >= RETURN_TURN
        east_edge = -363 if use else -374 if south_facing else -387
        bounds = (-441, east_edge, -816, -815)
        center_cells = (EXTRA_CELLS[0],)
        line_cells = (*EXTRA_CELLS, *LAST_CELLS) if south_facing else EXTRA_CELLS
        thing_cells = (*CELLS, *EXTRA_CELLS, *LAST_CELLS)
        leaf_edges = LATE_LEAVES if south_facing else LATE_LEAVES[:1]
        clocks = range(clock, clock + 1) if south_facing else range(LATE_DISPLAYS.start - 1, LATE_DISPLAYS.stop - 1)
    if display in WEST_DISPLAYS or display in WEST_ACCELERATION:
        bounds = (-441, -335, -816, -815)
        center_cells = block_cells = WEST_RELINK_CELLS
    if west_saturated:
        require(all(low <= word // cpu.UNIT <= high
                    for (low, high), word in zip(WEST_MOMENTUM, source["thrusts"][-1], strict=True)),
                "West thrust left the signed saturated bob momentum range")
        if display in WEST_SATURATED:
            bounds = (-476, -364, -816, -815)
            center_cells, block_cells = (EXTRA_CELLS[0],), WEST_RELINK_CELLS
            line_cells = (*CELLS, *EXTRA_CELLS, *LAST_CELLS)
            clocks = range(WEST_SATURATED.start - 1, WEST_SATURATED.stop - 1)
        elif display in WEST_EXIT:
            bounds = (-547, -474, -816, -815)
            center_cells = block_cells = RELINK_CELLS
            line_cells = thing_cells = (*CELLS, *EXTRA_CELLS)
            leaf_edges = ()
            clocks = range(WEST_EXIT.start - 1, WEST_EXIT.stop - 1)
        else:
            bounds = (-560, -545, -816, -815)
            center_cells = (CELLS[0],)
            line_cells = thing_cells = CELLS
            leaf_edges = ()
    if display in NORTH_APPROACH:
        require(all((ingress["sectors"][str(sector)]["floorheight"], ingress["sectors"][str(sector)]["ceilingheight"])
                    == (0, 160 * cpu.UNIT) for sector in (31, 33)), "North corridor lift floor already moved")
        bounds = (-583, -559, -816, -811)
        center_cells, block_cells = (CELLS[0],), NORTH_RELINK_CELLS
        line_cells, thing_cells = CELLS, (*NORTH_CELLS, *CELLS)
        leaf_edges = ((566, -576, LEAF),)
        clocks = range(NORTH_APPROACH.start - 1, NORTH_APPROACH.stop - 1)
    if falling:
        thing_cells = (*NORTH_CELLS, *CELLS)
        leaf_edges = ((566, -576, LEAF),)
        if display == NORTH_DROP:
            bounds = (-593, -582, -812, -807)
            center_cells = block_cells = CELLS
            line_cells = CELLS
        else:
            bounds = (-622, -592, -808, -794)
            center_cells = block_cells = NORTH_UPPER_RELINK
            line_cells = (*NORTH_CELLS, *CELLS)
            clocks = range(NORTH_DROP, NORTH_FALL.stop - 1)
    box = tuple(value * cpu.UNIT for value in bounds)
    with south.capped_movement(cpu, south.FAR_ITEM_RELINK_DISPLAY):
        select = cpu.leaf_selection
        inherited_scan = cpu.scan

        def east_leaf(program):
            base = cpu.port.base
            replace_step = base.replace_step
            edges = {"unit_trial_x": (554, 1 - bounds[0]), "unit_trial_y": (810, 1 - bounds[2])}

            def extend_lower_edge(program, phase, terms, before, after, output):
                for axis in "xy":
                    unit = f"unit_trial_{axis}"
                    donor, edge = edges[unit]
                    if phase == "mv_clearance" and terms == {unit: -1, f"fraction_{axis}": -1} and after == donor:
                        after = edge
                return replace_step(program, phase, terms, before, after, output)

            with patch.object(base, "replace_step", extend_lower_edge):
                select(program)
            leaf = LEAF
            if north:
                phase = "mv_clearance"
                base.replace_step(program, phase, {"unit_trial_x": -1, "unit_radius": 1}, 585, 713, "mv_bad")
                program.step(phase, {"unit_trial_x": -1, "fraction_x": -1}, 576, {cpu.SOUTH_LEAF: LEAF - NORTH_LEAF})
                scan_x = cpu.relink.THING_X
                cpu.uncapped.remove_destinations(program, phase, (scan_x,))
                program.linear(phase, {}, {scan_x: 1}, 2)
                program.step(phase, {"unit_trial_x": -1}, 569, {scan_x: 1})
                if falling:
                    program.step(phase, {"unit_trial_x": 1, "fraction_x": 1}, -591, {"mv_bad": 1})
                if airborne:
                    base.replace_step(program, phase, {"unit_trial_x": -1, "unit_radius": 1}, 617, 745, "mv_bad")
            else:
                for _, edge, following in leaf_edges:
                    program.step("mv_clearance", {"unit_trial_x": 1, "fraction_x": 1}, edge + 1,
                                 {cpu.SOUTH_LEAF: leaf - following})
                    leaf = following
            for index, expected in enumerate(command):
                cpu.bind.guard_outside(program, "entry", {f"in_demo{index}": 1}, expected, expected, "bad")

        def scan(program, tables):
            if display != NORTH_DROP:
                return scan_east(cpu, inherited_scan, program, tables, line_cells, block_cells=block_cells)
            inherited_scan(program, tables)
            scan_mask = cpu.extended.SCAN
            cpu.uncapped.remove_destinations(program, "mv_clearance", (scan_mask,))
            program.linear("mv_clearance", {}, {scan_mask: 1}, 3)

        with (patch.multiple(cpu, BOX=box, leaf_selection=east_leaf,
                             certificate=lambda tables: certificate(cpu, tables, box, center_cells, line_cells, thing_cells,
                                                                    leaf_edges=leaf_edges, admit_lift=north)),
              south.capped_camera(cpu, ingress, tables, clocks)):
            proof = {"momentum_cell_anchors": anchors, "source_trial": source["trial"], "clock": clock}
            with (patch.multiple(cpu, CELLS=block_cells, scan=scan) if horizontal else nullcontext(),
                  use_plan(cpu) if use else nullcontext(), fall_projection(cpu) if falling else nullcontext()):
                if east_saturated or west_saturated or north:
                    momentum = FALL_MOMENTUM if falling else NORTH_MOMENTUM if north else WEST_MOMENTUM if west_saturated else EAST_MOMENTUM
                    with saturated_bob(cpu, clocks, line_cells, use=use, momentum=momentum, north=north,
                                       falling=falling, airborne=airborne):
                        yield proof | {"compiler_anchors": None, "bob_clock_range": [clocks.start, clocks.stop - 1]}
                else:
                    with uncapped_bob(cpu, clock, anchors, line_cells if horizontal else None):
                        yield proof | {"compiler_anchors": anchors}
