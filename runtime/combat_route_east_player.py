"""Compile the stock player through the east corridor and west return."""

from contextlib import contextmanager, nullcontext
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
EXTRA_ITEM = 329
EXTRA_ITEM_OVERLAP = "East item overlaps the certified player movement box"
BOUNDS = (-554, -544, -816, -815)
LEAF = 562
LATE_LEAVES = ((563, -400, 569), (567, -384, 558))
EAST_MOMENTUM = ((8, 14), (0, 0))
WEST_MOMENTUM = ((-15, -9), (-1, -1))


def command_for(display):
    require(TURN <= display <= NORTH_TURN, "Display is outside the east player profile")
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


def certificate(cpu, tables, box, center_cells, line_cells, thing_cells, *, leaf_edges=()):
    world, unit = tables.world, cpu.UNIT
    west, east, south, north = box
    corners = tuple(product((west, east), (south, north)))
    require({world.cell({"x": x, "y": y}) for x, y in corners} == set(center_cells)
            and {cell for x, y in corners for cell in world.cells(x, y, 16 * unit)} == set(line_cells)
            and {cell for x, y in corners for cell in world.cells(x, y, 48 * unit)} == set(thing_cells),
            "East corridor blockmap footprint changed")
    regions = []
    left, leaf = west, LEAF
    for index, edge, following in leaf_edges:
        x, _, dx, dy, *_ = world.nodes[index]
        require(x == edge * unit and dx == 0 and dy, "East corridor BSP divider changed")
        if left <= min(east, x):
            regions.append((left, min(east, x), leaf))
        left, leaf = max(left, x + 1), following
    if left <= east:
        regions.append((left, east, leaf))
    for left, right, leaf in regions:
        require(world.leaf_sectors[leaf] == cpu.port.base.SECTOR, "East corridor sector changed")
        for index, side in cpu.port.base.leaf_path(world, leaf):
            x, y, dx, dy, *_ = world.nodes[index]
            require(not (dx and dy and (left <= x <= right or south <= y <= north))
                    and {cpu.port.base.probe.point_side(px, py, x, y, dx, dy, bsp=True)
                         for px, py in product((left, right), (south, north))} == {side},
                    "East corridor crosses a BSP partition")
    radius = 16 * unit
    for line in {identity for cell in line_cells for identity in cpu.extended.cell_lines(world, cell)}:
        x, y, end_x, end_y, *_ = world.lines[line]
        require(west - radius >= max(x, end_x) or east + radius <= min(x, end_x)
                or south - radius >= max(y, end_y) or north + radius <= min(y, end_y),
                "East corridor contacts a map line")
    return thing_cells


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
    if line_cells[0] == block_cells[0]:
        program.step(phase, {"unit_trial_x": 1}, divider - 16, {scan: 12})
        program.step(phase, {"unit_trial_x": 1}, divider + 16, {scan: -3})
    elif line_cells[-1] == LAST_CELLS[-1]:
        program.step(phase, {"unit_trial_x": 1}, divider + 128 - 16, {scan: 12})


def with_line_effects(cpu, tables, plan, line_cells):
    return plan | {"effects": plan["effects"] | {"line_cells": line_cells,
                   "line_addresses": [cpu.extended.cell_lines(tables.world, cell) for cell in line_cells]}}


@contextmanager
def saturated_bob(cpu, clocks, line_cells, *, use=False, momentum=EAST_MOMENTUM):
    inherited = cpu.compile_player

    def compile_player(clock, anchors=None, *, coasting=True):
        require(clock in clocks and anchors is None and coasting, "East saturated camera requires its admitted clock and packet layout")
        with patch.object(cpu, "restrict_clock", lambda *_: None):
            program, wire, tables, plan = inherited(clocks.start)
        with patch.object(cpu.bind, "guard_outside", lambda *_: None):
            cpu.uncapped.admit(program)
        allow_uncapped_momentum(cpu, program)
        if use:
            admit_use_buttons(cpu, program)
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
    source = cpu.source_move(ingress, command, tables)
    anchors = tuple(value & ~255 for value in source["thrusts"][-1])
    horizontal = display >= SATURATED_DISPLAYS.start
    east_saturated = horizontal and display <= WEST_TURN
    west_saturated = display in WEST_SATURATED or display in WEST_EXIT or display == NORTH_TURN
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
            for _, edge, following in leaf_edges:
                program.step("mv_clearance", {"unit_trial_x": 1, "fraction_x": 1}, edge + 1,
                             {cpu.SOUTH_LEAF: leaf - following})
                leaf = following
            for index, expected in enumerate(command):
                cpu.bind.guard_outside(program, "entry", {f"in_demo{index}": 1}, expected, expected, "bad")

        def scan(program, tables):
            return scan_east(cpu, inherited_scan, program, tables, line_cells, block_cells=block_cells)

        with (patch.multiple(cpu, BOX=box, leaf_selection=east_leaf,
                             certificate=lambda tables: certificate(cpu, tables, box, center_cells, line_cells, thing_cells,
                                                                    leaf_edges=leaf_edges)),
              south.capped_camera(cpu, ingress, tables, clocks)):
            proof = {"momentum_cell_anchors": anchors, "source_trial": source["trial"], "clock": clock}
            with (patch.multiple(cpu, CELLS=block_cells, scan=scan) if horizontal else nullcontext(),
                  use_plan(cpu) if use else nullcontext()):
                if east_saturated or west_saturated:
                    momentum = WEST_MOMENTUM if west_saturated else EAST_MOMENTUM
                    with saturated_bob(cpu, clocks, line_cells, use=use, momentum=momentum):
                        yield proof | {"compiler_anchors": None, "bob_clock_range": [clocks.start, clocks.stop - 1]}
                else:
                    with uncapped_bob(cpu, clock, anchors, line_cells if horizontal else None):
                        yield proof | {"compiler_anchors": anchors}
