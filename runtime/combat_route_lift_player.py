"""Stock player continuation below the E1M4 lift threshold."""

from contextlib import contextmanager, nullcontext
from copy import copy, deepcopy
from importlib import import_module
from itertools import product
from unittest.mock import patch

from runtime import combat_discharge_player_stock, combat_route_carry as carry, combat_route_east_player as east
from runtime.combat_discharge_world import box_crosses_line
from runtime.stock_session import require


FALL = range(1107, 1110)
LAND = 1110
GROUND = range(1111, 1116)
DISPLAYS = range(FALL.start, GROUND.stop)
BLOCK_CELLS = ((13, 11), (14, 11))
THING_CELLS = ((13, 10), (13, 11), (14, 10), (14, 11))
LINE_CELLS = ((13, 11), (14, 11))
BOUNDS = (-662, -621, -795, -777)
MIN_TRIAL_Y = -792
GROUND_BOUNDS = (-703, -660, -778, -738)
USE_LINE = 326
WITNESS = 56


def certificate(cpu, tables, box, line_cells, *, grounded):
    world = tables.world
    west, east_edge, south, north = box
    corners = tuple(product((west, east_edge), (south, north)))
    require({world.locate(x, y) for x, y in corners} == {east.NORTH_LEAF}
            and world.leaf_sectors[east.NORTH_LEAF] == 33
            and {world.cell({"x": x, "y": y}) for x, y in corners} == {BLOCK_CELLS[0]}
            and {cell for x, y in corners for cell in world.cells(x, y, 16 * cpu.UNIT)} == set(line_cells),
            "Post-armor movement left the lift's leaf or blockmap footprint")
    for node, side in cpu.port.base.leaf_path(world, east.NORTH_LEAF):
        x, y, dx, dy, *_ = world.nodes[node]
        require({cpu.port.base.probe.point_side(px, py, x, y, dx, dy, bsp=True) for px, py in corners} == {side},
                "Post-armor movement crosses the lift BSP leaf")
    for identity in {i for cell in line_cells for i in cpu.extended.cell_lines(world, cell)}:
        x, y, xx, yy, *_ = world.lines[identity]
        radius = 16 * cpu.UNIT
        if grounded and identity == USE_LINE:
            require(world.lines[identity] == (-704 * cpu.UNIT, -576 * cpu.UNIT, -704 * cpu.UNIT, -832 * cpu.UNIT,
                                               4, 62, 34, 33)
                    and west > x and x < east_edge + radius and y > north + radius and yy < south - radius,
                    "Post-landing use line differs from its same-side extent")
            continue
        require(west - radius >= max(x, xx) or east_edge + radius <= min(x, xx)
                or south - radius >= max(y, yy) or north + radius <= min(y, yy),
                "Post-armor movement touches an unadmitted line")
    return THING_CELLS


def signed_view(cpu, program):
    """Publish signed view height through the existing four camera bytes."""
    bind = cpu.bind
    packed = program
    if len(program.rows) > cpu.port.stock.FFN:
        # Attention needs packed physical rows. Leave the live builder's row
        # order intact so the final relocation and graph hash stay unchanged.
        packed = copy(program)
        packed.rows, packed.labels, packed.shared = program.rows.copy(), program.labels.copy(), program.shared.copy()
        bind.ticker_chase.relocate(packed)
    matrices = bind.weights(packed)
    attention = tuple(matrices["attn_" + key] for key in ("q", "k", "v", "output"))
    reserved = set(program.relink_lanes) | {raw for name, raw in program.raw.items() if name.startswith("lf_")}
    raw, work = next(pair for pair in bind.quiet_pairs(program, attention, bind.EARLY) if pair[0] not in reserved)
    _, _, high, sign = bind.lanes("camera", "viewz", 4)
    require(program.work[sign] == program.work["lf_zero"], "Stock camera sign channel changed")
    program.raw[sign], program.work[sign] = raw, work
    program.relink_lanes += (raw,)
    program.step("mv_publish", {high: -1}, 1, {high: 256, sign: 255})


@contextmanager
def signed_view_packets(cpu):
    decoder = import_module(cpu.packet_words.__module__)
    with patch.object(decoder, "SIGNED", decoder.SIGNED | {"viewz"}):
        yield


def ground_arithmetic(cpu, program):
    movement, bind = cpu.port.movement, cpu.bind
    scan_z = movement.word("scan", "z")
    scan_momz = movement.word("scan", "momz")
    guard = {program.work[name]: 1 for name in (*scan_z, *scan_momz)}
    require(bind.a.clear_rows(program, lambda phase, row: phase == "mv_guard" and row[1] == guard
                             and program.raw["mv_bad"] in row[2]) == 1, "Inherited grounded Z check changed")
    program.linear("mv_guard", dict.fromkeys((*scan_z[:2], *scan_momz), 1), {"mv_bad": 1})
    program.linear("mv_guard", {scan_z[2]: 1}, {cpu.uncapped.VIEW[2]: 1}, -256)
    signed_view(cpu, program)

    phase = "mv_finish"
    out_z = movement.word("out", "z")
    dropoff = movement.word("out", "dropoffz")
    cpu.uncapped.remove_destinations(program, phase, (*out_z, *dropoff))
    for source, dest in zip(movement.word("move_in", "z"), out_z, strict=True):
        program.linear(phase, {source: 1}, {dest: 1})
    contact = east.NORTH_CONTACT
    for source, dest in zip(movement.word("move_in", "sector_floor"), dropoff, strict=True):
        bind.tail.emit_if(program, phase, contact, False, {source: 1}, {dest: 1})
    # The contacted neighbor starts at -256 units. The ingress checks it live.
    program.step(phase, {contact: 1}, 1, {dropoff[3]: 255})
    for field in ("z", "floorz", "dropoffz"):
        limbs = movement.word("out", field)[2:]
        bind.copy_many(program, limbs, ("mv_snap", "mv_snap_mid", "mv_snap_next"))
        for limb in limbs:
            program.linear("mv_publish", {limb: 1}, {"pub_" + limb: 1})


@contextmanager
def profile(cpu, ingress):
    """Build the post-armor stock movement graph for the carried height phase."""
    from runtime import combat_route_first_actor as route

    display = ingress["epoch"]
    require(display in DISPLAYS, "Post-armor player is outside the admitted lift")
    grounded = display in GROUND
    window = GROUND if grounded else FALL
    clocks = range(window.start - 1, window.stop - 1)
    if display == LAND:
        clocks = range(display - 1, display)
    tables = cpu.port.base.source_tables()
    bounds = GROUND_BOUNDS if grounded else BOUNDS
    box = tuple(value * cpu.UNIT for value in bounds)
    south = bounds[2] if grounded else MIN_TRIAL_Y
    line_cells = LINE_CELLS[:1] if grounded else LINE_CELLS
    with route.capped_movement(cpu, route.FAR_ITEM_RELINK_DISPLAY):
        select, scan = cpu.leaf_selection, cpu.scan

        def select_leaf(program):
            select(program)
            phase = "mv_clearance"
            base = cpu.port.base
            base.replace_step(program, phase, {"unit_trial_x": -1, "fraction_x": -1}, 554, 1 - bounds[0], "mv_bad")
            program.step(phase, {"unit_trial_y": -1, "fraction_y": -1}, 1 - south, {"mv_bad": 1})
            for prior in (585, 617):
                base.replace_step(program, phase, {"unit_trial_x": -1, "unit_radius": 1}, prior, 1 - bounds[0] + 16, "mv_bad")
            base.replace_step(program, phase, {"unit_thing_x": -1}, 617, 1 - bounds[0] + 48, "mv_bad")
            program.linear(phase, {}, {cpu.SOUTH_LEAF: 1}, east.LEAF - east.NORTH_LEAF)
            masks = (2, 16) if grounded else (3, 24)
            for name, mask in zip((cpu.relink.THING_X, cpu.relink.THING_Y), masks, strict=True):
                cpu.uncapped.remove_destinations(program, phase, (name,))
                program.linear(phase, {}, {name: 1}, mask)
            if grounded:
                origin_x, origin_y = (axis // cpu.UNIT for axis in tables.world.origin)
                program.step(phase, {"unit_trial_x": -1}, 1 - (origin_x + 13 * 128 + 48), {cpu.relink.THING_X: 1})
                program.step(phase, {"unit_trial_x": 1}, origin_x + 14 * 128 - 48, {cpu.relink.THING_X: 4})
                program.step(phase, {"unit_trial_y": -1}, 1 - (origin_y + 11 * 128 + 48), {cpu.relink.THING_Y: 8})
            for index, byte in enumerate(east.FORWARD_COMMAND):
                cpu.bind.guard_outside(program, "entry", {f"in_demo{index}": 1}, byte, byte, "bad")

        def scan_cells(program, tables):
            east.scan_east(cpu, scan, program, tables, line_cells, block_cells=BLOCK_CELLS)
            phase, mask = "mv_clearance", cpu.extended.SCAN
            cpu.uncapped.remove_destinations(program, phase, (mask,))
            program.linear(phase, {}, {mask: 1}, 1)
            edge = tables.world.origin[0] // cpu.UNIT + 128 * BLOCK_CELLS[1][0]
            if not grounded:
                program.step(phase, {"unit_trial_x": 1}, edge - 16, {mask: 2})

        original_fall = east.fall_arithmetic
        contact_port = east.north_contact_port

        def lower_contact(cpu, program, wire, plan):
            # Use the same movement packet channel for line 326's contact.
            contact_port(cpu, program, wire, plan)
            phase, field = "mv_clearance", east.NORTH_CONTACT
            cpu.uncapped.remove_destinations(program, phase, (field,))
            program.step(phase, {"unit_trial_x": -1}, 689, {field: 1})
            plan["effects"]["thing_columns"] = (12, 13, 14)

        def fall(cpu, program, *, airborne):
            if grounded:
                return ground_arithmetic(cpu, program)
            original_fall(cpu, program, airborne=airborne)
            if display == LAND:
                phase, movement = "mv_finish", cpu.port.movement
                for field in ("z", "momz"):
                    cpu.uncapped.remove_destinations(program, phase, movement.word("out", field))
                for source, dest in zip(movement.word("move_in", "sector_floor"), movement.word("out", "z"), strict=True):
                    program.linear(phase, {source: 1}, {dest: 1})

        trial_box = box[:2] + (south * cpu.UNIT, box[3])
        momentum = ((-10, -7), (5, 9)) if grounded else east.FALL_MOMENTUM
        with (patch.multiple(cpu, BOX=box, CELLS=BLOCK_CELLS, leaf_selection=select_leaf, scan=scan_cells,
                             certificate=lambda tables: certificate(cpu, tables, trial_box, line_cells, grounded=grounded)),
              route.capped_camera(cpu, ingress, tables, clocks),
              patch.multiple(east, fall_arithmetic=fall, north_contact_port=lower_contact),
              east.fall_projection(cpu),
              east.saturated_bob(cpu, clocks, line_cells, momentum=momentum, north=grounded, falling=True, airborne=not grounded)):
            yield {"clock": display - 1, "compiler_anchors": None}


@contextmanager
def ingress_scope(cpu, legacy=None):
    """Pack the ordered live relink heads with the inherited one-witness ABI."""
    base, relink, demo = cpu.port.base, cpu.relink, cpu.bind.player_demo
    inherited, actor_inputs = relink.operand, demo.player_inputs

    def actual_inputs(raw, command):
        player, actor = raw["player"], raw["thinkers"]["1"]["state"]
        checked = raw | {"player": player | {"jump_tics": 0},
            "thinkers": raw["thinkers"] | {"1": raw["thinkers"]["1"] | {"state": actor | {"floorz": actor["z"]}}}}
        actor_inputs(checked, command)
        return player, actor

    def operand(wire, raw, tables, plan, frozen=None):
        actor, player = raw["thinkers"]["1"]["state"], raw["player"]
        display, unit = raw["epoch"], cpu.UNIT
        floor = raw["sectors"]["33"]["floorheight"]
        z, momz = actor["z"], actor["momz"]
        grounded = display in GROUND
        require(display in DISPLAYS and actor["sector"] == 33 and actor["subsector"] == east.NORTH_LEAF
                and floor == actor["floorz"] and not (z % unit or momz % unit or floor % unit)
                and 0 <= player["bonuscount"] <= 7 and not player["damagecount"] and not player["usedown"]
                and player["viewheight"] == 41 * unit and (actor["radius"], actor["height"]) == (16 * unit, 56 * unit),
                "Unsupported post-armor vertical phase or player counters")
        if grounded:
            require(-52 * unit <= floor == z <= -36 * unit and momz == 0 and 0 <= player["jump_tics"] <= 7
                    and raw["sectors"]["34"]["floorheight"] == -256 * unit, "Post-landing floor or cooldown changed")
            thrust = [actor["mom" + axis] + (50 * tables.movefactor * component >> 16)
                      for axis, component in zip("xy", cpu.trig(tables.rom, actor["angle"] >> 19), strict=True)]
            require(sum(value ** 2 >> 16 for value in thrust) >= 64 * unit, "Post-landing momentum needs an uncapped bob")
        else:
            require(-32 * unit <= floor <= -20 * unit and floor < z < 0
                    and -8 * unit <= momz <= -5 * unit and player["jump_tics"] == 0
                    and ((z + momz <= floor) == (display == LAND)), "Post-armor player left its flight or landing branch")
        heads = [raw["block_heads"].get(str(cell), 0) for cell in plan["block_cells"]]
        require(heads == [1, WITNESS] and actor["bnext"] == 59, "Post-armor flight block heads changed")
        witness = raw["thinkers"][str(WITNESS)]
        item = witness["state"]
        x0, x1, y0, y1 = plan["corridor_fx16"]
        require(witness["kind"] == "mobj" and item["flags"] & base.probe.MF_SPECIAL
                and max(x0 - item["x"], item["x"] - x1, y0 - item["y"], item["y"] - y1) >= actor["radius"] + item["radius"],
                "Post-armor legacy witness is inside the flight extent")
        # Validate the independent legacy witness, then restore the live
        # block successor in the actual relink operand.
        projected = raw | {"player": player | {"bonuscount": 0}, "thinkers": raw["thinkers"] | {
            "1": raw["thinkers"]["1"] | {"state": actor | {"bnext": 0}}}}
        with patch.object(demo, "player_inputs", actual_inputs), patch.object(base.probe, "MF_SPECIAL", 0):
            entry = inherited(wire, projected, tables, plan, frozen)
        entry[plan["block_ingress_lanes"][relink.HEADS[2]]] = actor["bnext"]
        return entry

    with (patch.multiple(base, SECTOR=33, COLLIDER=WITNESS), combat_discharge_player_stock.motion_ingress(cpu),
          signed_view_packets(cpu),
          patch.object(relink, "operand", operand),
          patch.object(legacy, "operand", operand) if legacy is not None else nullcontext()):
        yield


def handoff(service, ingress, cut, effects, plan):
    """Commit the packet's accepted move, ordered thing contacts, and player counters."""
    chase = import_module("chase_callback")
    display = ingress["epoch"]
    require(display in DISPLAYS and cut["epoch"] == display, "Stale post-armor player handoff")
    raw = deepcopy(ingress)
    actors = chase.actors_from(raw)
    terrain = chase.read_world(raw, service.door.lumps, actors)
    mover = actors[1]
    actor = cut["thinkers"]["1"]["state"].copy()
    x, y, radius = (actor[key] for key in ("x", "y", "radius"))
    cells = plan["effects"]["line_cells"]
    line_cells = [tuple(cell) for bit, cell in enumerate(cells) if effects["line_cell_mask"] & (1 << bit)]
    columns = plan["effects"].get("thing_columns", (13, 14))
    thing_cells = [(column, row) for bit, column in enumerate(columns) if effects["thing_x_mask"] & (1 << bit)
                   for row in (10, 11) if effects["thing_y_mask"] & (1 << (row - 7))]
    require(line_cells == list(terrain.cells(x, y, radius)) and thing_cells == list(terrain.cells(x, y, radius + 32 * 65536)),
            "Post-armor stock scan masks differ from the live trial")
    leaf = terrain.locate(x, y)
    sector = terrain.leaf_sectors[leaf]
    floor, ceiling = terrain.sectors[sector]
    lines = list(dict.fromkeys(identity for cell, addresses in zip(cells, plan["effects"]["line_addresses"], strict=True)
                              if tuple(cell) in line_cells for identity in addresses))
    contacts = []
    dropoff = floor
    for identity in lines:
        *segment, flags, special, front, back = terrain.lines[identity]
        if not box_crosses_line(x, y, radius, segment):
            continue
        require(identity == USE_LINE and special == 62 and back is not None and not flags & chase.probe.ML_BLOCKING,
                "Post-armor stock trial encountered a new line contact")
        divline = service.door.level.lines[identity].divline
        side = service.door.source.side_of
        require(side(mover["x"], mover["y"], divline) == side(x, y, divline), "Post-armor trial crossed special 62")
        dropoff = min(dropoff, terrain.sectors[front][0], terrain.sectors[back][0])
        contacts.append(identity)
    require(bool(effects.get(east.NORTH_CONTACT, 0)) == bool(contacts)
            and leaf == actor["subsector"] == east.NORTH_LEAF and sector == actor["sector"] == 33
            and (floor, ceiling, dropoff) == tuple(actor[key] for key in carry.HEIGHTS),
            "Post-armor stock aperture differs from the live trial")

    player = cut["player"].copy()
    player["bonuscount"] = max(0, player["bonuscount"] - 1)
    player["jump_tics"] = 7 if display == LAND else max(0, player["jump_tics"] - 1)
    raw["player"] = player
    ordered = [other for cell in thing_cells for other in terrain.blocks[cell]]
    pickups = []
    for other in ordered:
        who = other["id"]
        if who == 1 or max(abs(other["x"] - x), abs(other["y"] - y)) >= radius + other["radius"]:
            continue
        flags = other["flags"]
        if flags & carry.SPECIAL:
            event = service.touch(raw, terrain, mover, other, x, y, "player-xy")
            pickups.append(event)
            if event["status"] == "collected":
                del actors[who]
        else:
            require(not flags & (chase.probe.MF_SOLID | chase.probe.MF_TOUCHY), "Post-armor trial touches a solid or touchy thing")
    actor["health"] = mover["health"]
    trial = {"reason": "accepted", "x": x, "y": y, "sector": sector, "subsector": leaf, "lines": lines,
             "contacts": contacts, "line_cells": line_cells, "thing_cells": thing_cells,
             "things": [other["id"] for other in ordered], "floatok": True, **{key: actor[key] for key in carry.HEIGHTS}}
    chase.stamp_attempts(raw, mover, [trial], terrain)
    z_movement = mover["z"] != floor or mover["momz"] != 0
    chase.relink(raw, actors, actor, mover, terrain, trial)
    require(all(raw[key] == cut[key] for key in ("validcount", "line_stamps", "scratch", "block_heads"))
            and actor["bnext"] == effects["player_next"], "Post-armor stock terminal differs from ordered relink")
    raw["thinkers"]["1"]["state"] = actor
    output = cut | {key: raw[key] for key in ("player", "thinkers", "tail_entry")}
    return output | {"demo": {key: cut["demo"][key] for key in ("lump", "offset", "command")}}, trial, pickups, z_movement
