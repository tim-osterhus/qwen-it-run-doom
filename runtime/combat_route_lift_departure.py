"""Stock movement across the E1M4 lift's Use-only side line."""

from contextlib import contextmanager, nullcontext
from copy import copy, deepcopy
from functools import partial
from importlib import import_module
from itertools import product
from typing import NamedTuple
from unittest.mock import patch

from runtime import combat_discharge_player_stock, combat_route_carry as carry
from runtime import combat_route_east_player as east, combat_route_lift_player as lift
from runtime.combat_discharge_world import box_crosses_line
from runtime.stock_session import require


DISPLAYS = range(1116, 1119)
COMMAND = east.FORWARD_COMMAND
LEAF = 526
SECTOR = 34
BLOCK_CELLS = lift.BLOCK_CELLS
LINE_CELLS = ((13, 11),)
THING_CELLS = tuple(product((12, 13), (11, 12)))
BOUNDS = (-719, -705, -730, -706)
INGRESS_BOUNDS = (-719, -700, -740, -706)
WITNESS = 59


def certificate(cpu, tables, box):
    world, unit = tables.world, cpu.UNIT
    west, east_edge, south, north = box
    corners = tuple(product((west, east_edge), (south, north)))
    radius = 16 * unit
    require(world.leaf_sectors[LEAF] == SECTOR
            and {world.cell({"x": x, "y": y}) for x, y in corners} == {BLOCK_CELLS[0]}
            and {cell for x, y in corners for cell in world.cells(x, y, radius)} == set(LINE_CELLS)
            and {cell for x, y in corners for cell in world.cells(x, y, radius + 32 * unit)} == set(THING_CELLS),
            "Lift departure changed its blockmap footprint")
    for index, side in cpu.port.base.leaf_path(world, LEAF):
        x, y, dx, dy, *_ = world.nodes[index]
        require({cpu.port.base.probe.point_side(px, py, x, y, dx, dy, bsp=True) for px, py in corners} == {side},
                "Lift departure crosses a BSP partition")
    x, y, end_x, end_y, flags, special, front, back = world.lines[lift.USE_LINE]
    require((x, y, end_x, end_y, flags, special, front, back) == (-704 * unit, -576 * unit, -704 * unit,
            -832 * unit, 4, 62, SECTOR, 33) and west + radius > x > east_edge and north + radius < y
            and south - radius > end_y and cpu.extended.cell_lines(world, LINE_CELLS[0]) == (0, lift.USE_LINE),
            "Lift departure changed its Use-only aperture")
    return THING_CELLS


@contextmanager
def aperture_guard(cpu, sectors=(SECTOR,)):
    movement = cpu.port.movement
    exact = movement.exact_word_guard

    def guard(program, phase, source, name, expected, bad):
        if phase == "mv_path" and name == "sector_floor":
            return
        if phase == "mv_path" and name == "sector":
            if len(sectors) == 1:
                expected, = sectors
            else:
                low, *high = movement.word(source, name)
                program.linear(phase, dict.fromkeys(high, 1), {bad: 1}, 1)
                for sector in sectors:
                    program.step(phase, {low: 1}, sector, {bad: -1})
                    program.step(phase, {low: 1}, sector + 1, {bad: 1})
                return
        exact(program, phase, source, name, expected, bad)

    with patch.object(movement, "exact_word_guard", guard):
        yield


@contextmanager
def profile(cpu, ingress):
    from runtime import combat_route_first_actor as route

    display = ingress["epoch"]
    require(display in DISPLAYS, "Player is outside the lift departure profile")
    clocks = range(DISPLAYS.start - 1, DISPLAYS.stop - 1)
    tables = cpu.port.base.source_tables()
    tables.states.update(cpu.port.source_program()[1])
    box = tuple(value * cpu.UNIT for value in BOUNDS)
    source = cpu.source_move(ingress, COMMAND, tables)
    with route.capped_movement(cpu, route.FAR_ITEM_RELINK_DISPLAY):
        select, scan = cpu.leaf_selection, cpu.scan

        def select_leaf(program):
            select(program)
            phase = "mv_clearance"
            replace = cpu.port.base.replace_step
            for old in (554, 704):
                replace(program, phase, {"unit_trial_x": -1, "fraction_x": -1}, old, 1 - BOUNDS[0], "mv_bad")
            for old in (585, 617):
                replace(program, phase, {"unit_trial_x": -1, "unit_radius": 1}, old, 17 - BOUNDS[0], "mv_bad")
            replace(program, phase, {"unit_thing_x": -1}, 617, 49 - BOUNDS[0], "mv_bad")
            program.linear(phase, {}, {cpu.SOUTH_LEAF: 1}, east.LEAF - LEAF)
            scan_x, scan_y = cpu.relink.THING_X, cpu.relink.THING_Y
            cpu.uncapped.remove_destinations(program, phase, (scan_x, scan_y))
            program.linear(phase, {}, {scan_x: 3, scan_y: 16}, 1)
            row_edge = tables.world.origin[1] // cpu.UNIT + 128 * 12
            program.step(phase, {"unit_trial_y": 1}, row_edge - 48, {scan_y: 32})
            for index, byte in enumerate(COMMAND):
                cpu.bind.guard_outside(program, "entry", {f"in_demo{index}": 1}, byte, byte, "bad")

        def scan_cells(program, tables):
            east.scan_east(cpu, scan, program, tables, LINE_CELLS, block_cells=BLOCK_CELLS)
            phase, mask = "mv_clearance", cpu.extended.SCAN
            cpu.uncapped.remove_destinations(program, phase, (mask,))
            program.linear(phase, {}, {mask: 1}, 1)

        contact = east.north_contact_port

        def use_contact(cpu, program, wire, plan):
            contact(cpu, program, wire, plan)
            phase, field = "mv_clearance", east.NORTH_CONTACT
            cpu.uncapped.remove_destinations(program, phase, (field,))
            program.linear(phase, {}, {field: 1}, 1)
            plan["effects"]["thing_columns"] = (12, 13)

        def ground(cpu, program, *, airborne):
            require(not airborne, "Lift departure needs grounded movement")
            lift.ground_arithmetic(cpu, program)

        with (patch.object(cpu.port.base, "COLLIDER", WITNESS),
              patch.multiple(cpu, BOX=box, CELLS=BLOCK_CELLS, leaf_selection=select_leaf, scan=scan_cells,
                             certificate=lambda tables: certificate(cpu, tables, box)),
              route.capped_camera(cpu, ingress, tables, clocks),
              patch.multiple(east, fall_sector_guard=aperture_guard, fall_arithmetic=ground, north_contact_port=use_contact),
              east.saturated_bob(cpu, clocks, LINE_CELLS, momentum=((-7, -5), (10, 11)), north=True, falling=True)):
            yield {"clock": display - 1, "compiler_anchors": None, "source_trial": source["trial"]}


def clear_things(world, raw, box, cells):
    west, east_edge, south, north = box
    radius = raw["thinkers"]["1"]["state"]["radius"]
    seen = []
    for bx, by in cells:
        who = raw["block_heads"].get(str(bx + by * world.width), 0)
        while who:
            row = raw["thinkers"][str(who)]
            actor = row["state"]
            require(row["kind"] == "mobj" and who not in seen and world.cell(actor) == (bx, by),
                    "Lift departure needs live ordered thing links")
            if who != 1:
                x, y = actor["x"], actor["y"]
                require(max(west - x, x - east_edge, south - y, y - north) >= radius + actor["radius"],
                        "A thing overlaps the lift departure extent")
            seen.append(who)
            who = actor["bnext"]
    return seen


@contextmanager
def ingress_scope(cpu, legacy=None):
    base, relink, demo = cpu.port.base, cpu.relink, cpu.bind.player_demo
    inherited, player_inputs = relink.operand, demo.player_inputs

    def actual_inputs(raw, command):
        player, actor = raw["player"], raw["thinkers"]["1"]["state"]
        player_inputs(raw | {"player": player | {"jump_tics": 0}}, command | {"command": cpu.command_fields(COMMAND)})
        return player, actor

    def operand(wire, raw, tables, plan, frozen=None):
        player, actor = raw["player"], raw["thinkers"]["1"]["state"]
        display, unit = raw["epoch"], cpu.UNIT
        sector = 33 if display == DISPLAYS.start else SECTOR
        floor = raw["sectors"]["33"]["floorheight"]
        require(display in DISPLAYS and actor["sector"] == sector and actor["floorz"] == actor["z"] == floor
                and -64 * unit <= floor <= -56 * unit and not floor % unit and actor["momz"] == 0
                and raw["sectors"][str(SECTOR)]["floorheight"] == -256 * unit
                and all(raw["sectors"][room]["ceilingheight"] == 160 * unit for room in ("33", str(SECTOR)))
                and 0 <= player["bonuscount"] <= 9 and not (player["damagecount"] or player["usedown"]),
                "Lift departure needs a live grounded aperture")
        world = tables.world
        seen = clear_things(world, raw, plan["corridor_fx16"], THING_CELLS)
        source_cell = str(plan["block_cells"][0])
        require(1 in seen and WITNESS in seen and raw["block_heads"].get(source_cell) == 1
                and actor["bnext"] == WITNESS and raw["thinkers"][str(WITNESS)]["state"]["bnext"] == 0,
                "Lift departure source head or witness changed")
        projected = raw | {"player": player | {"bonuscount": 0}, "block_heads": {source_cell: 1}}
        ingress_plan = plan | {"corridor_fx16": tuple(value * unit for value in INGRESS_BOUNDS)}
        with (patch.multiple(base, SECTOR=sector, COLLIDER=WITNESS), patch.object(base.probe, "MF_SPECIAL", 0),
              patch.object(demo, "player_inputs", actual_inputs), combat_discharge_player_stock.motion_ingress(cpu)):
            entry = inherited(wire, projected, tables, ingress_plan, frozen)
        atlas = zip(("atlas_min_x", "atlas_max_x", "atlas_min_y", "atlas_max_y"), plan["corridor_fx16"], strict=True)
        for field, value in (*atlas, ("sector", SECTOR), ("sector_floor", floor)):
            at = 4 * wire["movement_entry_word_order"].index(field)
            entry.update(zip(wire["movement_entry_lanes"][at:at + 4], cpu.port.thrust.word_limbs(value), strict=True))
        return entry

    with (patch.object(relink, "operand", operand),
          patch.object(legacy, "operand", operand) if legacy is not None else nullcontext(), lift.signed_view_packets(cpu)):
        yield


def handoff(service, ingress, cut, effects, plan):
    chase = import_module("chase_callback")
    display = ingress["epoch"]
    require(display in DISPLAYS and cut["epoch"] == display, "Stale lift departure player terminal")
    raw = deepcopy(ingress)
    actors = chase.actors_from(raw)
    terrain = chase.read_world(raw, service.door.lumps, actors)
    before = actors[1]
    actor = cut["thinkers"]["1"]["state"].copy()
    x, y, radius = (actor[key] for key in ("x", "y", "radius"))
    thing_cells = [(column, row) for bit, column in enumerate((12, 13)) if effects["thing_x_mask"] & (1 << bit)
                   for row in (11, 12) if effects["thing_y_mask"] & (1 << (row - 7))]
    require(effects["line_cell_mask"] == 1 and effects["thing_x_mask"] == 3 and effects["thing_y_mask"] in (16, 48)
            and list(terrain.cells(x, y, radius)) == list(LINE_CELLS)
            and thing_cells == list(terrain.cells(x, y, radius + 32 * 65536)), "Lift departure stock scan mask differs")
    leaf = terrain.locate(x, y)
    line = terrain.lines[lift.USE_LINE]
    front, back = terrain.sectors[line[6]], terrain.sectors[line[7]]
    aperture = max(front[0], back[0]), min(front[1], back[1]), min(front[0], back[0])
    require(terrain.leaf_sectors[leaf] == SECTOR and leaf == actor["subsector"] == LEAF
            and effects[east.NORTH_CONTACT] == 1 and box_crosses_line(x, y, radius, line[:4])
            and service.door.special(raw, lift.USE_LINE) == 62 and not cut["demo"]["command"]["buttons"]
            and tuple(actor[key] for key in carry.HEIGHTS) == aperture, "Lift departure line contact or aperture differs")
    ordered = clear_things(terrain, raw, plan["corridor_fx16"], thing_cells)
    lines = list(plan["effects"]["line_addresses"][0])
    trial = {"reason": "accepted", "x": x, "y": y, "sector": SECTOR, "subsector": LEAF, "lines": lines,
             "contacts": [lift.USE_LINE], "line_cells": list(LINE_CELLS), "thing_cells": thing_cells,
             "things": ordered, "floatok": True, **{key: actor[key] for key in carry.HEIGHTS}}
    chase.stamp_attempts(raw, before, [trial], terrain)
    chase.relink(raw, actors, actor, before, terrain, trial)
    scratch = cut["scratch"] | {"map": cut["scratch"]["map"] | {"blockline": lift.USE_LINE, "floorline": lift.USE_LINE}}
    require(all(raw[key] == cut[key] for key in ("validcount", "line_stamps", "block_heads")) and raw["scratch"] == scratch
            and actor["bnext"] == effects["player_next"], "Lift departure stock packet differs from ordered relink")
    player = cut["player"].copy()
    for field in ("bonuscount", "jump_tics"):
        player[field] = max(0, player[field] - 1)
    raw["thinkers"]["1"]["state"] = actor
    output = cut | {"player": player, "thinkers": raw["thinkers"], "scratch": scratch,
                    "demo": {key: cut["demo"][key] for key in ("lump", "offset", "command")}}
    return output, trial, [], False


SECOND_DROP = 1119
SOUTH_TURN = 1127
COAST = range(SOUTH_TURN + 1, 1136)
FLIGHT_DISPLAYS = range(SECOND_DROP, COAST.stop)
LATE_SWEEP = COAST.stop
STEP_LINE = 441
LOWER_LINE = 465
SOUTH_COMMAND = bytes.fromhex("00008000")
VERTICAL_BLOCKS = ((13, 11), (13, 12))
UPPER_BLOCKS = ((12, 12), (13, 12))
COAST_BLOCKS = ((12, 12), (12, 13))
COAST_CONTACTS = (463, 466)
EARLY_LINES = THING_CELLS


class FlightLayout(NamedTuple):
    displays: range
    trial_box: tuple
    ingress_box: tuple
    blocks: tuple
    lines: tuple
    leaves: tuple
    witness: int
    floor: int


FLIGHT_LAYOUTS = (
    FlightLayout(range(1119, 1120), (-724, -721, -696, -694), (-724, -717, -708, -694),
                 VERTICAL_BLOCKS, VERTICAL_BLOCKS, (525,), 59, -256),
    FlightLayout(range(1120, 1124), (-741, -726, -685, -648), (-741, -722, -696, -648),
                 VERTICAL_BLOCKS, EARLY_LINES, (525,), 59, -256),
    FlightLayout(range(1124, 1127), (-755, -744, -638, -612), (-755, -740, -650, -612),
                 UPPER_BLOCKS, UPPER_BLOCKS, (525, 524), 59, -192),
    FlightLayout(range(1127, 1128), (-760, -757, -603, -601), (-760, -753, -614, -601),
                 UPPER_BLOCKS, UPPER_BLOCKS, (524,), 58, -192),
    FlightLayout(range(1128, 1130), (-768, -762, -590, -577), (-768, -758, -602, -577),
                 COAST_BLOCKS, COAST_BLOCKS[:1], (524,), 29, -192),
    FlightLayout(range(1130, 1132), (-777, -771, -567, -554), (-777, -767, -579, -554),
                 COAST_BLOCKS, COAST_BLOCKS, (524, 537), 29, -192),
    FlightLayout(range(1132, 1136), (-795, -780, -543, -507), (-795, -776, -555, -507),
                 COAST_BLOCKS, COAST_BLOCKS, (537,), 29, -256),
)
SWEEP_LAYOUT = FlightLayout(range(LATE_SWEEP, LATE_SWEEP + 1), (-800, -798, -496, -495), (-800, -794, -508, -495),
                            COAST_BLOCKS, COAST_BLOCKS[1:], (537,), 29, -256)


def flight_layout(display):
    if display == LATE_SWEEP:
        return SWEEP_LAYOUT
    require(display in FLIGHT_DISPLAYS, "Player is outside the second lift descent")
    return next(layout for layout in FLIGHT_LAYOUTS if display in layout.displays)


def flight_command(display):
    if display >= COAST.start:
        return bytes(4)
    return SOUTH_COMMAND if display == SOUTH_TURN else COMMAND


def flight_contacts(layout):
    if len(layout.leaves) == 1:
        return ()
    return COAST_CONTACTS if layout.displays.start in COAST else (LOWER_LINE,)


def flight_reference(cpu, ingress, command, tables):
    actor = ingress["thinkers"]["1"]["state"]
    airborne = ingress["epoch"] != SECOND_DROP
    source = cpu.source_move(ingress, bytes(2) + command[2:] if airborne else command, tables)
    source["command"] = cpu.command_fields(command)
    source["friction_momentum"] = source["thrusts"][-1]
    if airborne:
        source["camera"]["viewz"] = actor["z"] + ingress["player"]["viewheight"]
    return source


def verify_flight(cpu, player, ingress, movement, command):
    cpu.exact(movement["emitted"], flight_reference(cpu, ingress, command, player.tables))
    from_state = ingress["thinkers"]["1"]["state"]
    z, momz = from_state["z"], from_state["momz"]
    packet = movement["emitted"]["packets"]["movement"]
    require((packet["z"], packet["momz"]) == (z + momz, momz - cpu.UNIT if momz else -2 * cpu.UNIT),
            "Second descent stock gravity differs from source")


def flight_certificate(cpu, tables, layout, box):
    world, unit = tables.world, cpu.UNIT
    west, east_edge, south, north = box
    corners = tuple(product((west, east_edge), (south, north)))
    radius = 16 * unit
    require({world.cell({"x": x, "y": y}) for x, y in corners} <= set(layout.blocks)
            and {cell for x, y in corners for cell in world.cells(x, y, radius)} == set(layout.lines),
            "Second descent changed its blockmap footprint")
    split = (-560 if layout.displays.start in COAST else -624) * unit
    vertical = ((south, split), (split + 1, north)) if len(layout.leaves) == 2 else ((south, north),)
    for leaf, edges in zip(layout.leaves, vertical, strict=True):
        for index, side in cpu.port.base.leaf_path(world, leaf):
            x, y, dx, dy, *_ = world.nodes[index]
            require({cpu.port.base.probe.point_side(px, py, x, y, dx, dy, bsp=True)
                     for px, py in product((west, east_edge), edges)} == {side},
                    "Second descent crosses a BSP partition")
    for identity in {i for cell in layout.lines for i in cpu.extended.cell_lines(world, cell) if i}:
        x, y, end_x, end_y, flags, special, front, back = world.lines[identity]
        if identity == STEP_LINE and layout == SWEEP_LAYOUT:
            require((x, y, end_x, end_y, flags, special, front, back) == (-736 * unit, -480 * unit,
                    -928 * unit, -480 * unit, 4, 0, 55, 34) and north + radius > y,
                    "Late slide sweep lost its step portal")
        elif identity in COAST_CONTACTS and identity in flight_contacts(layout):
            require((flags, special, front, back) == (4, 0, 61, 34)
                    and all(box_crosses_line(a, b, radius, (x, y, end_x, end_y)) for a, b in corners),
                    "South coast lost its two-sided aperture")
        elif identity == LOWER_LINE and identity in flight_contacts(layout):
            require((x, y, end_x, end_y, flags, special, front, back) == (-720 * unit, split, -784 * unit, split,
                    4, 0, 61, 34) and west - radius > end_x and east_edge + radius < x
                    and north - radius < split < south + radius, "Second descent line465 aperture changed")
        else:
            require(west - radius >= max(x, end_x) or east_edge + radius <= min(x, end_x)
                    or south - radius >= max(y, end_y) or north + radius <= min(y, end_y),
                    "Second descent contacts a new line")
    if layout == SWEEP_LAYOUT:
        # The narrow prefix keeps the inherited separate collider witness in
        # row 12. The slide dispatcher owns the actual blocked row-13 sweep.
        return COAST_BLOCKS
    return tuple(sorted({cell for x, y in corners for cell in world.cells(x, y, radius + 32 * unit)}))


def flight_relink(cpu, inherited, program, tables, layout):
    inherited(program, tables)
    relink, bind = cpu.relink, cpu.bind
    vertical = layout.blocks[0][0] == layout.blocks[1][0]
    axis = "y" if vertical else "x"
    old, new = relink.OLD_EAST, relink.NEW_EAST
    for phase, lane in (("mv_path", old), ("mv_clearance", new)):
        require(bind.a.clear_rows(program, lambda label, row: label == phase and set(row[2]) == {program.raw[lane]}) == 2,
                "Second descent relink selector changed")
    _, _, lo, hi = cpu.port.movement.word("move_in", axis)
    edge = tables.world.origin[vertical] // cpu.UNIT + 128 * layout.blocks[1][vertical]
    program.step("mv_path", {lo: 1, hi: 256}, 65536 + edge, {old: 1})
    program.step("mv_clearance", {f"unit_trial_{axis}": 1}, edge, {new: 1})
    addresses = [cpu.port.thrust.word_limbs(x + y * tables.world.width, 2) for x, y in layout.blocks]
    cpu.uncapped.remove_destinations(program, "mv_decide", relink.ADDRESSES)
    for index, pair in enumerate((relink.ADDRESSES[:2], relink.ADDRESSES[2:])):
        for lane, low, high in zip(pair, *addresses, strict=True):
            program.linear("mv_decide", {(old, new)[index]: high - low}, {lane: 1}, low)

    phase, mask = "mv_clearance", cpu.extended.SCAN
    cpu.uncapped.remove_destinations(program, phase, (mask,))
    if layout.displays.start >= COAST.start:
        last = layout.displays.start == 1132
        program.linear(phase, {}, {mask: 1}, 2 if last else (1 << len(layout.lines)) - 1)
        if last:
            program.step(phase, {"unit_trial_y": -1}, 537, {mask: 1})
        return
    if layout.lines != EARLY_LINES:
        program.linear(phase, {}, {mask: 1}, 3)
        return
    selector = "flight_extent"
    packed = copy(program)
    packed.rows, packed.labels, packed.shared = program.rows.copy(), program.labels.copy(), program.shared.copy()
    bind.ticker_chase.relocate(packed)
    matrices = bind.weights(packed)
    attention = tuple(matrices["attn_" + name] for name in ("q", "k", "v", "output"))
    pair = next(pair for pair in bind.quiet_pairs(program, attention, bind.EARLY)
                if pair[0] not in program.relink_lanes)
    bind.name_pair(program, selector, pair)
    program.relink_lanes += (pair[0],)
    program.step(phase, {"unit_trial_x": -1}, 729, {selector: 1})
    program.step(phase, {"unit_trial_y": 1}, -664, {selector: 2})
    program.linear("mv_decide", {}, {mask: 1}, 12)
    for threshold, delta in enumerate((3, -7, 2), 1):
        program.step("mv_decide", {selector: 1}, threshold, {mask: delta})


@contextmanager
def flight_profile(cpu, ingress):
    from runtime import combat_route_first_actor as route

    display = ingress["epoch"]
    layout = flight_layout(display)
    coast = display >= COAST.start
    command = flight_command(display)
    airborne = display != SECOND_DROP
    clocks = range(layout.displays.start - 1, layout.displays.stop - 1)
    tables = cpu.port.base.source_tables()
    tables.states.update(cpu.port.source_program()[1])
    box = tuple(value * cpu.UNIT for value in layout.trial_box)
    source = flight_reference(cpu, ingress, command, tables)
    with route.capped_movement(cpu, route.FAR_ITEM_RELINK_DISPLAY):
        select, scan = cpu.leaf_selection, cpu.scan

        def select_leaf(program):
            select(program)
            phase = "mv_clearance"
            replace = cpu.port.base.replace_step
            west = layout.trial_box[0]
            for old in (554, 704):
                replace(program, phase, {"unit_trial_x": -1, "fraction_x": -1}, old, 1 - west, "mv_bad")
            for old in (585, 617):
                replace(program, phase, {"unit_trial_x": -1, "unit_radius": 1}, old, 17 - west, "mv_bad")
            replace(program, phase, {"unit_thing_x": -1}, 617, 49 - west, "mv_bad")
            program.linear(phase, {}, {cpu.SOUTH_LEAF: 1}, east.LEAF - layout.leaves[0])
            if coast and len(layout.leaves) == 2:
                program.step(phase, {"unit_trial_y": 1, "fraction_y": 1}, -559, {cpu.SOUTH_LEAF: 524 - 537})
            elif len(layout.leaves) == 2:
                program.step(phase, {"unit_trial_y": 1, "fraction_y": 1}, -623, {cpu.SOUTH_LEAF: 1})
            scan_x, scan_y = cpu.relink.THING_X, cpu.relink.THING_Y
            cpu.uncapped.remove_destinations(program, phase, (scan_x, scan_y))
            if coast:
                program.linear(phase, {}, {scan_x: 1, scan_y: 64 if display == LATE_SWEEP else 96}, 1)
                program.step(phase, {"unit_trial_x": 1}, -792, {scan_x: 2})
            else:
                program.linear(phase, {}, {scan_x: 3, scan_y: 48 if layout.blocks == VERTICAL_BLOCKS else 32}, 1)
            if not coast and len(layout.leaves) == 2:
                program.step(phase, {"unit_trial_y": -1}, 633, {scan_y: 16})
            for index, byte in enumerate(command):
                cpu.bind.guard_outside(program, "entry", {f"in_demo{index}": 1}, byte, byte, "bad")

        original_fall, original_contact = east.fall_arithmetic, east.north_contact_port

        def contact(cpu, program, wire, plan):
            original_contact(cpu, program, wire, plan)
            phase, lane = "mv_clearance", east.NORTH_CONTACT
            cpu.uncapped.remove_destinations(program, phase, (lane,))
            if flight_contacts(layout):
                program.linear(phase, {}, {lane: 1}, 1)
            plan["effects"]["thing_columns"] = (12, 13)

        def gravity(cpu, program, *, airborne):
            original_fall(cpu, program, airborne=airborne)
            movement = cpu.port.movement
            if not airborne:
                z = movement.word("scan", "z")[2]
                program.linear("mv_guard", {z: 1}, {cpu.uncapped.VIEW[2]: 1}, -256)
            lift.signed_view(cpu, program)
            if flight_contacts(layout):
                out = movement.word("out", "dropoffz")
                cpu.uncapped.remove_destinations(program, "mv_finish", out)
                program.linear("mv_finish", {}, {out[3]: 1}, 255)

        sectors = tuple(dict.fromkeys(tables.world.leaf_sectors[leaf] for leaf in layout.leaves))
        with (patch.object(cpu.port.base, "COLLIDER", layout.witness),
              patch.multiple(cpu, BOX=box, CELLS=layout.blocks, leaf_selection=select_leaf,
                             scan=lambda p, t: flight_relink(cpu, scan, p, t, layout),
                             certificate=lambda t: flight_certificate(cpu, t, layout, box)),
              route.capped_camera(cpu, ingress, tables, clocks), east.fall_projection(cpu),
              patch.multiple(east, fall_sector_guard=partial(aperture_guard, sectors=sectors),
                             fall_arithmetic=gravity, north_contact_port=contact),
              east.saturated_bob(cpu, clocks, layout.lines, momentum=((-5, -5), (11, 11)), north=True,
                                 falling=True, airborne=airborne)):
            yield {"clock": display - 1, "compiler_anchors": None, "source_trial": source["trial"],
                   "donor": layout.displays.start}


@contextmanager
def flight_ingress_scope(cpu, legacy=None):
    base, relink, demo = cpu.port.base, cpu.relink, cpu.bind.player_demo
    inherited, player_inputs = relink.operand, demo.player_inputs

    def actual_inputs(raw, command):
        player, record = raw["player"], raw["thinkers"]["1"]
        actor = record["state"]
        checked = raw | {"thinkers": raw["thinkers"] | {"1": record | {"state": actor | {"floorz": actor["z"]}}}}
        player_inputs(checked, command | {"command": cpu.command_fields(flight_command(raw["epoch"]))})
        return player, actor

    def operand(wire, raw, tables, plan, frozen=None):
        player, records = raw["player"], raw["thinkers"]
        actor, unit = records["1"]["state"], cpu.UNIT
        display = raw["epoch"]
        layout = flight_layout(display)
        coast = display >= COAST.start
        floor = layout.floor * unit
        z, momz, from_floor = (actor[key] for key in ("z", "momz", "floorz"))
        low_z, low_momz = (-220, -18) if display == LATE_SWEEP else (-203, -17) if coast else (-103, -9)
        require(low_z * unit <= z <= -68 * unit and low_momz * unit <= momz <= 0
                and not (z % unit or momz % unit)
                and floor < z + momz and player["viewheight"] == 41 * unit and not player["jump_tics"]
                and 0 <= player["bonuscount"] <= 6 and not (player["damagecount"] or player["usedown"])
                and actor["angle"] == (0xc0000000 if coast else 0x40000000)
                and actor["sector"] == (61 if SOUTH_TURN <= display <= 1131 else SECTOR)
                and ((z == from_floor and momz == 0) if display == SECOND_DROP else (z > from_floor and momz < 0))
                and [(raw["sectors"][room]["floorheight"], raw["sectors"][room]["ceilingheight"]) for room in ("34", "61")]
                == [(-256 * unit, 160 * unit), (-192 * unit, 160 * unit)], "Player left the second lift free-fall branch")
        world = tables.world
        sweep = flight_reference(cpu, raw, flight_command(display), tables)["trial"]
        x, y = sweep
        bounds = (x, x, y, y) if coast else plan["corridor_fx16"]
        seen = clear_things(world, raw, bounds, tuple(map(tuple, plan["thing_cells"])))
        witness_id = str(layout.witness)
        witness = records[witness_id]["state"]
        source, item_cell = [str(x + y * world.width) for x, y in (world.cell(actor), world.cell(witness))]
        require(1 in seen and layout.witness in seen and source in set(map(str, plan["block_cells"]))
                and raw["block_heads"].get(source) == 1
                and (witness["type"] == 11 if coast else witness["flags"] & base.probe.MF_SPECIAL),
                "Second descent requires its live source head and separated witness")
        heads = {item_cell: layout.witness, source: 1}
        mover = records["1"] | {"state": actor | {"bnext": layout.witness if source == item_cell else 0}}
        item = records[witness_id] | {"state": witness | {"bnext": 0}}
        projected = raw | {"player": player | {"bonuscount": 0}, "block_heads": heads,
                           "thinkers": records | {"1": mover, witness_id: item}}
        source_plan = plan | {"corridor_fx16": tuple(value * unit for value in layout.ingress_box)}
        destination_sector = world.leaf_sectors[world.locate(*sweep)]
        flags = {"MF_SPECIAL": 0}
        if coast:
            flags |= dict.fromkeys(("MF_SOLID", "MF_SHOOTABLE", "MF_TOUCHY"), 0)
        with (patch.multiple(base, SECTOR=actor["sector"], COLLIDER=layout.witness), patch.multiple(base.probe, **flags),
              patch.object(demo, "player_inputs", actual_inputs), combat_discharge_player_stock.motion_ingress(cpu)):
            entry = inherited(wire, projected, tables, source_plan, frozen)
        atlas = zip(("atlas_min_x", "atlas_max_x", "atlas_min_y", "atlas_max_y"), plan["corridor_fx16"], strict=True)
        for field, value in (*atlas, ("sector", destination_sector), ("sector_floor", floor)):
            at = 4 * wire["movement_entry_word_order"].index(field)
            entry.update(zip(wire["movement_entry_lanes"][at:at + 4], cpu.port.thrust.word_limbs(value), strict=True))
        lanes = [plan["block_ingress_lanes"][name] for name in relink.HEADS]
        heads = [raw["block_heads"].get(str(block), 0) for block in plan["block_cells"]]
        require(all(0 <= who <= 255 for who in (*heads, actor["bnext"])), "Second descent block head exceeds its stock byte")
        entry.update(zip(lanes, (*heads, actor["bnext"]), strict=True))
        return entry

    with (patch.object(relink, "operand", operand), patch.object(legacy, "operand", operand) if legacy is not None else nullcontext(),
          lift.signed_view_packets(cpu)):
        yield


def flight_handoff(service, ingress, cut, effects, plan):
    chase = import_module("chase_callback")
    display = ingress["epoch"]
    layout = flight_layout(display)
    coast = display in COAST
    require(display in FLIGHT_DISPLAYS and cut["epoch"] == display, "Stale or provisional second descent player terminal")
    raw = deepcopy(ingress)
    actors = chase.actors_from(raw)
    terrain = chase.read_world(raw, service.door.lumps, actors)
    before = actors[1]
    actor = cut["thinkers"]["1"]["state"].copy()
    x, y, radius = (actor[key] for key in ("x", "y", "radius"))
    line_mask = effects["line_cell_mask"]
    line_cells = [cell for bit, cell in enumerate(layout.lines) if line_mask & (1 << bit)]
    thing_cells = [(column, row) for bit, column in enumerate((12, 13)) if effects["thing_x_mask"] & (1 << bit)
                   for row in (11, 12, 13) if effects["thing_y_mask"] & (1 << (row - 7))]
    require(0 < line_mask < 1 << len(layout.lines) and effects["thing_x_mask"] in ((1, 3) if coast else (3,))
            and effects["thing_y_mask"] in ((96,) if coast else (32, 48))
            and line_cells == list(terrain.cells(x, y, radius))
            and thing_cells == list(terrain.cells(x, y, radius + 32 * 65536)), "Second descent stock scan mask differs")
    leaf = terrain.locate(x, y)
    sector = terrain.leaf_sectors[leaf]
    lines = list(dict.fromkeys(identity for cell, addresses in zip(layout.lines, plan["effects"]["line_addresses"], strict=True)
                              if cell in line_cells for identity in addresses))
    contacts = [i for i in lines if i and box_crosses_line(x, y, radius, terrain.lines[i][:4])]
    expected = list(flight_contacts(layout))
    require(contacts == expected and effects[east.NORTH_CONTACT] == bool(contacts)
            and leaf == actor["subsector"] and leaf in layout.leaves, "Second descent accepted unexpected line contact or leaf")
    floor, ceiling = terrain.sectors[sector]
    dropoff = floor
    floorline = -1
    for identity in contacts:
        line = terrain.lines[identity]
        front, back = terrain.sectors[line[6]], terrain.sectors[line[7]]
        raised = max(front[0], back[0])
        if raised > floor:
            floor, floorline = raised, identity
        ceiling, dropoff = min(ceiling, front[1], back[1]), min(dropoff, front[0], back[0])
    require(tuple(actor[k] for k in carry.HEIGHTS) == (floor, ceiling, dropoff), "Second descent stock aperture differs")
    ordered = clear_things(terrain, raw, (x, x, y, y) if coast else plan["corridor_fx16"], thing_cells)
    trial = {"reason": "accepted", "x": x, "y": y, "sector": sector, "subsector": leaf, "lines": lines,
             "contacts": contacts, "line_cells": line_cells, "thing_cells": thing_cells, "things": ordered,
             "floatok": True, **{key: actor[key] for key in carry.HEIGHTS}}
    chase.stamp_attempts(raw, before, [trial], terrain)
    chase.relink(raw, actors, actor, before, terrain, trial)
    scratch = cut["scratch"]
    if floorline >= 0:
        scratch = scratch | {"map": scratch["map"] | {"blockline": floorline, "floorline": floorline}}
    require(all(raw[key] == cut[key] for key in ("validcount", "line_stamps", "block_heads")) and raw["scratch"] == scratch
            and actor["bnext"] == effects["player_next"], "Second descent stock packet differs from ordered relink")
    player = cut["player"] | {"bonuscount": max(0, cut["player"]["bonuscount"] - 1)}
    raw["thinkers"]["1"]["state"] = actor
    output = cut | {"player": player, "thinkers": raw["thinkers"], "scratch": scratch,
                    "demo": {key: cut["demo"][key] for key in ("lump", "offset", "command")}}
    return output, trial, [], True
