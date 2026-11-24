"""Stock hard landing and stationary camera recovery on the E1M4 route."""

from contextlib import contextmanager, nullcontext
from copy import copy, deepcopy
from functools import partial
from importlib import import_module
from unittest.mock import patch

from runtime import combat_collision_stock as collision, combat_discharge_player_stock, combat_route_carry as carry
from runtime import combat_route_east_player as east, combat_route_lift_departure as departure
from runtime import combat_route_lift_player as lift
from runtime.stock_session import require


LAND = 1137
STOP = 1138
STILL = 1139
FIRE = 1140
IMPACT_SLIDE = 1145
IMPACT_MOVE = 1146
IMPACT_STOP = 1147
PAIN = 1148
STAND = 1152
TAIL = range(PAIN + 1, 1173)
IMPACT_MOMENTUM = ((7366, 73357), (4485, 0), (4064, 0), (0, 0))
IMPACT_DISPLAYS = range(IMPACT_SLIDE, PAIN + 1)
WEAPON_DISPLAYS = range(FIRE, TAIL.stop)
STATIONARY = (*range(STILL, IMPACT_SLIDE), PAIN, *TAIL)
DISPLAYS = range(LAND, TAIL.stop)
COMMAND = bytes(4)
FIRE_COMMAND = bytes((0, 0, 0, 1))
BOX = (-800, -798, -497, -496)
BLOCKS = departure.COAST_BLOCKS
LINES = BLOCKS[1:]
LAYOUT = departure.FlightLayout(DISPLAYS, BOX, BOX, BLOCKS, LINES, (537,), 29, -256)
HEIGHT, DELTA, JUMPS = ("recovery_height", "recovery_delta", "recovery_jump_tics")
DAMAGE = "recovery_damagecount"
CLAMP = "recovery_upper_clamp"
EIGHTH = 8192
HEIGHT_BIAS = 160
DELTA_BIAS = 32
STANDING_HEIGHT = 41 * 8 - HEIGHT_BIAS


def command_for(display):
    require(display in DISPLAYS, "Command is outside the hard landing and recovery route")
    return FIRE_COMMAND if display == FIRE else COMMAND


def donor_for(display):
    require(display in DISPLAYS, "Player donor is outside the hard landing and recovery route")
    if display in TAIL:
        return TAIL.start
    return display if display in IMPACT_DISPLAYS else min(display, FIRE + 1)


def tail_actor_clock(display):
    return (157, STAND + 1 - display) if display <= STAND else (149, -1)


@contextmanager
def fire_plan(cpu):
    component = cpu.port.component_plan

    def plan(*args, **kwargs):
        compiled = component(*args, **kwargs)
        return compiled | {"command": compiled["command"] | {"admitted_buttons_mask": FIRE_COMMAND[-1]}}

    with patch.object(cpu.port, "component_plan", plan):
        yield


def recovery_rows(cpu, program, wire, plan, *, clock, bob, landing, damage=False, stationary_tail=False):
    """Pack exact eighth-unit camera height, kick and cooldown in the live row."""
    bind, movement = cpu.bind, cpu.port.movement
    packed = copy(program)
    packed.rows, packed.labels, packed.shared = program.rows.copy(), program.labels.copy(), program.shared.copy()
    bind.ticker_chase.relocate(packed)
    matrices = bind.weights(packed)
    attention = tuple(matrices["attn_" + key] for key in ("q", "k", "v", "output"))
    reserved = set(program.relink_lanes) | {lane for name, lane in program.raw.items() if name.startswith("lf_")}
    free = (pair for pair in bind.quiet_pairs(program, attention, bind.EARLY) if pair[0] not in reserved)
    fields = (HEIGHT, DELTA, JUMPS, DAMAGE) if damage else (HEIGHT, DELTA, JUMPS)
    for name in fields:
        pair = next(free)
        bind.name_pair(program, name, pair)
        program.relink_lanes += (pair[0],)
        program.linear("entry", {name: 1}, {name: 1})
    if stationary_tail:
        bind.name_pair(program, CLAMP, next(free))
    bob_bytes = bind.lanes("camera", "bob", 2 if damage else 1)
    for byte in bob_bytes:
        raw, work = next(free)
        require(program.work[byte] == program.work["lf_zero"], "Small stock bob needs its original empty byte")
        program.raw[byte], program.work[byte] = raw, work
        program.relink_lanes += (raw,)
    boot = tuple(phase for phase in program.routes if phase.startswith(bind.EARLY)
                 and phase != "entry" and not phase.startswith("mv_"))
    copies = (*boot, "mv_read", *bind.S_OK[2:])
    if stationary_tail:
        carry_fields = (HEIGHT, DELTA)
        bind.copy_many(program, carry_fields, tuple(phase for phase in copies if phase != "mv_move0"))
        bind.copy_many(program, (JUMPS, DAMAGE), copies)
    else:
        bind.copy_many(program, fields, copies)
    plan["recovery_raw_lanes"] = {name: program.raw[name] for name in fields}
    packet = plan["effects"]["packet"]
    group = wire["movement_commit_physical_group"]
    used = set(program.b4_outputs.values())
    used.update(channel for spec in wire["live_frame_state"].values()
                if isinstance(spec, dict) and spec.get("group") == group for channel in spec["channels"])
    channels = (channel for channel in range(135, 224)
                if channel not in used and not attention[2][group * cpu.port.stock.HEAD + channel].any())
    for field in fields:
        channel = next(channels)
        program.b4_outputs[field] = channel
        packet["fields"].append((field, 1))
        packet["channels"].append(channel)

    guard = "mv_guard"
    low, mid, high = cpu.uncapped.VIEW
    cpu.uncapped.remove_destinations(program, guard, (low, mid, high))
    tables = cpu.port.base.source_tables()
    if landing:
        z = movement.word("scan", "z")[2]
        momentum = movement.word("scan", "momz")[2]
        program.linear(guard, {z: 1}, {high: 1}, 41 - 256)
        program.linear(guard, {momentum: 1}, {DELTA: 1}, DELTA_BIAS - 256)
        program.linear(guard, {HEIGHT: 1}, {HEIGHT: 1})
        program.linear(guard, {}, {JUMPS: 1}, 7)
    elif stationary_tail:
        # Grounded, stationary P_CalcHeight. The upper clamp replaces the
        # candidate height and clears the kick before forming the view word.
        total = {HEIGHT: 1, DELTA: 1}
        program.linear(guard, total, {HEIGHT: 1}, -DELTA_BIAS)
        program.step(guard, total, DELTA_BIAS + STANDING_HEIGHT + 1, {CLAMP: 1})
        program.linear(guard, {DELTA: 1}, {DELTA: 1})
        program.step(guard, {DELTA: 1}, DELTA_BIAS + 1, {DELTA: 2})
        for counter in (JUMPS, DAMAGE):
            program.linear(guard, {counter: 1}, {counter: 1})
            program.step(guard, {counter: 1}, 1, {counter: -1})
        for field, value in ((HEIGHT, STANDING_HEIGHT), (DELTA, DELTA_BIAS)):
            bind.tail.emit_if(program, "mv_move0", CLAMP, False, {field: 1}, {field: 1})
            program.step("mv_move0", {CLAMP: 1}, 1, {field: value})
        phase = "mv_move1"
        cpu.uncapped.remove_destinations(program, phase, (low, mid, high))
        program.linear(phase, {HEIGHT: 32}, {mid: 1})
        program.linear(phase, {}, {high: 1}, HEIGHT_BIAS // 8 - 256)
        for boundary in range(8, STANDING_HEIGHT + 1, 8):
            program.step(phase, {HEIGHT: 1}, boundary, {mid: -256, high: 1})
    else:
        total = {HEIGHT: 1, DELTA: 1}
        bob_z = (bob // 2 * cpu.trig(tables.rom, 409 * clock & 8191)[1]) >> 16
        program.linear(guard, total, {HEIGHT: 1}, -DELTA_BIAS)
        program.linear(guard, {DELTA: 1}, {DELTA: 1}, 2)
        program.linear(guard, {JUMPS: 1}, {JUMPS: 1}, 0 if damage else -1)
        if damage:
            program.step(guard, {JUMPS: 1}, 1, {JUMPS: -1})
            program.linear(guard, {DAMAGE: 1}, {DAMAGE: 1}, -1)
        program.linear(guard, {}, {low: 1}, bob_z & 255)
        program.linear(guard, {key: 32 for key in total}, {mid: 1}, (bob_z >> 8) - 32 * DELTA_BIAS)
        program.linear(guard, {}, {high: 1}, HEIGHT_BIAS // 8 - 256)
        for boundary in range(8, 169, 8):
            program.step(guard, total, DELTA_BIAS + boundary, {mid: -256, high: 1})
        program.step("mv_move0", {mid: -1}, 1, {mid: 256, high: -1})
        if damage:
            program.step("mv_move0", {mid: 1}, 256, {mid: -256, high: 1})

    phase = "mv_publish"
    cpu.uncapped.remove_destinations(program, phase, ("lf_bob_upper",))
    for index, byte in enumerate(bob_bytes):
        digit = (bob >> (8 * index)) & 255
        if digit:
            program.linear(phase, {}, {byte: 1}, digit)
    lift.signed_view(cpu, program)


@contextmanager
def profile(cpu, ingress):
    from runtime import combat_route_first_actor as route

    display = ingress["epoch"]
    require(display in DISPLAYS, "Player is outside the hard landing profile")
    landing, stationary = display == LAND, display in STATIONARY
    impact = display in IMPACT_DISPLAYS
    tail = display in TAIL
    retains_actor_timer = display > FIRE
    deferred = display in WEAPON_DISPLAYS
    clock = display - 1
    clocks = range(FIRE, IMPACT_SLIDE - 1) if FIRE < display < IMPACT_SLIDE else range(clock, clock + 1)
    if tail:
        clocks = range(TAIL.start - 1, TAIL.stop - 1)
    command = command_for(display)
    tables = cpu.port.base.source_tables()
    box = tuple(value * cpu.UNIT for value in (BOX if display != IMPACT_SLIDE else (*BOX[:3], -495)))
    actor = ingress["thinkers"]["1"]["state"]
    motion_input = (actor["momx"], actor["momy"])
    if impact:
        require(motion_input == IMPACT_MOMENTUM[display - IMPACT_SLIDE] and actor["friction"] == collision.FRICTION,
                "Post-impact player left the certified fixed-point motion scope")
    bob = sum(value ** 2 >> 16 for value in motion_input) >> 2 if impact else (0 if stationary else 15)

    def coordinates(tables, tic, top):
        angle = 128 * tic & 8191
        return (cpu.UNIT + (bob * cpu.trig(tables.rom, angle)[0] >> 16),
                top * cpu.UNIT + (bob * cpu.trig(tables.rom, angle & 4095)[1] >> 16))

    def certificate(tables):
        if display == IMPACT_SLIDE:
            require(departure.flight_certificate(cpu, tables, departure.SWEEP_LAYOUT, box) == BLOCKS,
                    "Impact sweep left the staged step portal")
        else:
            require(departure.flight_certificate(cpu, tables, LAYOUT, box) == LINES, "Landing trial scan differs")
        return BLOCKS

    with route.capped_movement(cpu, route.FAR_ITEM_RELINK_DISPLAY):
        select, scan = cpu.leaf_selection, cpu.scan

        def select_leaf(program):
            select(program)
            phase = "mv_clearance"
            replace = cpu.port.base.replace_step
            for prior in (554, 704):
                replace(program, phase, {"unit_trial_x": -1, "fraction_x": -1}, prior, 801, "mv_bad")
            for prior in (585, 617):
                replace(program, phase, {"unit_trial_x": -1, "unit_radius": 1}, prior, 817, "mv_bad")
            replace(program, phase, {"unit_thing_x": -1}, 617, 849, "mv_bad")
            program.linear(phase, {}, {cpu.SOUTH_LEAF: 1}, east.LEAF - 537)
            for name, value in ((cpu.relink.THING_X, 1), (cpu.relink.THING_Y, 64), (cpu.extended.SCAN, 1)):
                cpu.uncapped.remove_destinations(program, phase, (name,))
                if not stationary:
                    program.linear(phase, {}, {name: 1}, value)
            for index, byte in enumerate(command):
                cpu.bind.guard_outside(program, "entry", {f"in_demo{index}": 1}, byte, byte, "bad")

        original_fall = east.fall_arithmetic

        def recovery(cpu, program, wire, plan):
            original_fall(cpu, program, airborne=True)
            recovery_rows(cpu, program, wire, plan, clock=clock, bob=bob, landing=landing, damage=impact or tail,
                          stationary_tail=tail)
            if impact:
                for axis, value in zip("xy", motion_input, strict=True):
                    for index in range(4):
                        digit = (value >> (index * 8)) & 255
                        cpu.bind.guard_outside(program, "mv_guard", {f"m{axis}{index}": 1}, digit, digit, "mv_bad")
            if deferred:
                cpu.uncapped.remove_destinations(program, "mv_guard", (cpu.extended.READY,))
                plan["weapon_deferred"] = True
            if not landing:
                source = import_module("admit_1003").source_inputs()[0]
                names = ("S_PLAY_PAIN", "S_PLAY_PAIN2") if impact else (
                    ("S_PLAY", "S_PLAY_ATK1", "S_PLAY_ATK2") if deferred else ("S_PLAY",))
                if tail:
                    names = ("S_PLAY_PAIN2", "S_PLAY")
                for name in names:
                    state = source.state_ids[name]
                    sprite, frame, *_ = source.state(state)
                    plan["effects"]["running_states"][str(state)] = {"sprite": sprite, "frame": frame}

        def motion(cpu, program, *, airborne):
            require(airborne, "Landing packet needs the unfrictioned XY displacement")
            movement = cpu.port.movement
            phase = "mv_finish"
            for name in ("z", "momz"):
                cpu.uncapped.remove_destinations(program, phase, movement.word("out", name))
            for source, dest in zip(movement.word("move_in", "sector_floor"), movement.word("out", "z"), strict=True):
                program.linear(phase, {source: 1}, {dest: 1})
            if not landing:
                stopped = tuple("pub_" + limb for axis in "xy" for limb in movement.word("out", "mom" + axis))
                if display != IMPACT_SLIDE:
                    cpu.uncapped.remove_destinations(program, "mv_publish", stopped)
                if display == IMPACT_MOVE:
                    # All source momentum bytes are guarded. Fold the stock
                    # FixedMul with the live, checked friction coefficient.
                    for lane, value in zip(stopped[:4], cpu.port.thrust.word_limbs(motion_input[0] * actor["friction"] >> 16),
                                           strict=True):
                        if value:
                            program.linear("mv_publish", {}, {lane: 1}, value)
                for field, value in (("state", 149), ("tics", -1)):
                    limbs = movement.word("out", field)
                    cpu.uncapped.remove_destinations(program, phase, limbs)
                    if retains_actor_timer:
                        for lane, original in zip(limbs[:1], movement.word("move_in", field)[:1], strict=True):
                            program.linear(phase, {original: 1}, {lane: 1})
                    else:
                        for lane, word in zip(limbs, cpu.port.thrust.word_limbs(value), strict=True):
                            if word:
                                program.linear(phase, {}, {lane: 1}, word)
                    if field == "tics" and (not retains_actor_timer or tail):
                        if tail:
                            clock_byte = movement.word("move_in", "tics")[0]
                            program.step(phase, {clock_byte: 1}, 255, dict.fromkeys(limbs[1:], 255))
                        cpu.bind.copy_many(program, limbs[1:], ("mv_snap", "mv_snap_mid", "mv_snap_next"))
                        for lane in limbs[1:]:
                            program.linear("mv_publish", {lane: 1}, {"pub_" + lane: 1})
            if stationary:
                program.linear("mv_guard", {}, {"mv_bad": -1}, 1)
                valid = cpu.bind.VALID[0]
                for stage in ("mv_path", "mv_finish"):
                    cpu.uncapped.remove_destinations(program, stage, (valid,))
                    program.linear(stage, {valid: 1}, {valid: 1})
            if tail:
                # Static actor tics use the inherited packed -1. Only the
                # finite pain timer has an ordinary countdown downstream.
                scan_tics = movement.word("scan", "tics")
                bad_clock = {program.work[name]: 1 for name in scan_tics[1:]}
                require(cpu.bind.a.clear_rows(program, lambda label, row: label == "mv_guard" and row[1] == bad_clock
                                             and program.raw["mv_bad"] in row[2]) == 1, "Inherited finite actor timer changed")
            if display == PAIN or tail:
                tics, state = (movement.word("move_in", field)[0] for field in ("tics", "state"))
                cpu.port.base.replace_step(program, "mv_path", {tics: -512, state: 1},
                                           -512 + 154, -512 + (158 if tail else 157), "mv_bad")

        momentum = ((0, 0), (0, 0)) if stationary else ((-1, -1), (0, 0))
        if impact:
            momentum = tuple((value >> 16, value >> 16) for value in motion_input)
        with (patch.object(cpu.port.base, "COLLIDER", LAYOUT.witness),
              patch.multiple(cpu, BOX=box, CELLS=BLOCKS, leaf_selection=select_leaf, certificate=certificate,
                             scan=lambda p, t: departure.flight_relink(cpu, scan, p, t, LAYOUT)),
              patch.object(cpu.extended, "coordinates", coordinates),
              route.capped_camera(cpu, ingress, tables, clocks),
              east.fall_projection(cpu),
              fire_plan(cpu) if display == FIRE else nullcontext(),
              patch.multiple(east, fall_sector_guard=partial(departure.aperture_guard, sectors=(34,)),
                             fall_arithmetic=motion, north_contact_port=recovery),
              east.saturated_bob(cpu, clocks, LINES, momentum=momentum, use=display == FIRE,
                                 north=True, falling=True, airborne=True)):
            yield {"clock": clock, "compiler_anchors": None, "donor": donor_for(display)}


@contextmanager
def ingress_scope(cpu, legacy=None):
    base, relink, demo = cpu.port.base, cpu.relink, cpu.bind.player_demo
    inherited, inputs, make_command = relink.operand, demo.player_inputs, cpu.make_command
    scatter = relink.scatter

    def actual_inputs(raw, command):
        player, actor = raw["player"], raw["thinkers"]["1"]["state"]
        checked = raw | {"player": player | {"jump_tics": 0, "deltaviewheight": 0},
                         "thinkers": raw["thinkers"] | {"1": raw["thinkers"]["1"] | {"state": actor | {"floorz": actor["z"]}}}}
        if raw["epoch"] in TAIL:
            # The legacy helper checks the original DEMO1 button byte. Keep
            # its WAD check and validate the separately packed neutral input.
            command = command | {"command": dict.fromkeys(("forwardmove", "sidemove", "angleturn", "buttons"), 0)}
        inputs(checked, command)
        return player, actor

    def operand(wire, raw, tables, plan, frozen=None):
        display, player, records = raw["epoch"], raw["player"], raw["thinkers"]
        actor = records["1"]["state"]
        unit = cpu.UNIT
        height, delta = (player[key] for key in ("viewheight", "deltaviewheight"))
        z, momz = actor["z"], actor["momz"]
        floor = -256 * unit
        impact = display in IMPACT_DISPLAYS
        tail = display in TAIL
        momentum = IMPACT_MOMENTUM[display - IMPACT_SLIDE] if impact else (0 if display in STATIONARY else -1985, 0)
        require(display in DISPLAYS and actor["sector"] == 34 and actor["subsector"] == 537
                and actor["angle"] == 0xc0000000 and actor["floorz"] == floor
                and not (player["bonuscount"] or player["usedown"])
                and (0 < player["damagecount"] <= 100 if impact else 0 <= player["damagecount"] <= (100 if tail else 0))
                and (actor["momx"], actor["momy"]) == momentum
                and (not impact or actor["friction"] == collision.FRICTION)
                and not (height % EIGHTH or delta % EIGHTH or z % unit or momz % unit),
                "Player left the admitted landing corridor or small-momentum branch")
        if display == LAND:
            require(floor < z and z + momz <= floor and -24 * unit <= momz < -8 * unit
                    and height == 41 * unit and not (delta or player["jump_tics"]), "Hard landing phase changed")
        elif impact:
            require(z == floor and momz == 0 and player["jump_tics"] == 0
                    and -24 <= delta // EIGHTH <= 24 and delta // EIGHTH not in (-2, 0)
                    and 21 * unit <= height <= 41 * unit and 21 * unit < height + delta < 41 * unit,
                    "Player left the unclipped impact camera recovery branch")
        elif tail:
            require(z == floor and momz == 0 and player["jump_tics"] == 0
                    and 21 * unit <= height <= 41 * unit and 0 <= delta <= 24 * EIGHTH,
                    "Player left the grounded stationary camera recovery branch")
        else:
            require(z == floor and momz == 0 and 0 < player["jump_tics"] <= 7
                    and -24 * EIGHTH <= delta < -2 * EIGHTH and 21 * unit <= height + delta <= height <= 41 * unit,
                    "Player left the unclipped camera recovery branch")
        world = tables.world
        x, y = (actor[axis] + actor["mom" + axis] for axis in "xy")
        require(departure.clear_things(world, raw, (x, x, y, y), LINES) == [1],
                "Landing trial thing cell changed")
        witness = records[str(LAYOUT.witness)]["state"]
        require(world.cell(witness) == BLOCKS[0] and witness["type"] == 11
                and world.cell(actor) == BLOCKS[1] and actor["bnext"] == 0, "Landing legacy witness or block head changed")
        require(raw["sectors"]["34"]["floorheight"] == floor and raw["sectors"]["34"]["ceilingheight"] == 160 * unit,
                "Landing floor aperture changed")
        mover = records["1"]
        if display in (STILL, FIRE):
            require((actor["state"], actor["tics"]) == (149, -1), "Stationary recovery requires the standing state")
            mover = mover | {"state": actor | {"state": 151, "tics": 2}}
        elif impact:
            require((actor["state"], actor["tics"]) == (156, PAIN + 1 - display),
                    "Impact recovery requires the live pain state and clock")
        elif tail:
            require((actor["state"], actor["tics"]) == tail_actor_clock(display),
                    "Stationary recovery requires the carried pain or standing clock")
        elif display > FIRE:
            require(actor["state"] in (154, 155) and 2 <= actor["tics"] <= 12,
                    "Stationary weapon phase needs the ordinary attack actor state")
        heads = {str(x + y * world.width): who for (x, y), who in zip(BLOCKS, (LAYOUT.witness, 1), strict=True)}
        projected = raw | {"thinkers": records | {"1": mover, str(LAYOUT.witness): records[str(LAYOUT.witness)] |
                                                   {"state": witness | {"bnext": 0}}}, "block_heads": heads}
        if display in WEAPON_DISPLAYS:
            ready = plan["effects"]["weapon_ready"]
            projected["player"] = player | {"weapon_state": ready["state"], "weapon_tics": ready["tics"],
                                             "flash_state": -1, "flash_tics": 0}
            if impact or tail:
                projected["player"]["damagecount"] = 0
        flags = dict.fromkeys(("MF_SPECIAL", "MF_SOLID", "MF_SHOOTABLE", "MF_TOUCHY"), 0)
        with (patch.multiple(base, SECTOR=34, COLLIDER=LAYOUT.witness), patch.multiple(base.probe, **flags),
              patch.object(demo, "player_inputs", actual_inputs), combat_discharge_player_stock.motion_ingress(cpu)):
            entry = inherited(wire, projected, tables, plan, frozen)
        lanes = plan["recovery_raw_lanes"]
        entry.update({lanes[HEIGHT]: height // EIGHTH - HEIGHT_BIAS, lanes[DELTA]: delta // EIGHTH + DELTA_BIAS,
                      lanes[JUMPS]: player["jump_tics"]})
        if impact or tail:
            entry[lanes[DAMAGE]] = player["damagecount"]
        actual = [raw["block_heads"].get(str(cell), 0) for cell in plan["block_cells"]]
        entry.update({plan["block_ingress_lanes"][lane]: value for lane, value in zip(relink.HEADS[:2], actual, strict=True)})
        return entry

    def publish(raw, emitted, effects, plan):
        if raw["epoch"] not in STATIONARY:
            return scatter(raw, emitted, effects, plan)
        packets = emitted["packets"]
        require(packets["movement_validcount"]["validcount"] == raw["validcount"] and effects["line_cell_mask"] == 0,
                "Stationary stock recovery advanced movement scratch")
        # The older scatter requires a move-count delta, even with empty scans.
        checked = emitted | {"packets": packets | {"movement_validcount": {"validcount": raw["validcount"] + 2}}}
        cut = scatter(raw, checked, effects, plan)
        return cut | {key: raw[key] for key in ("validcount", "line_stamps", "scratch")}

    def artifact(state, graph, command, limit):
        if state["epoch"] == FIRE and command == FIRE_COMMAND:
            return {"schema": cpu.SCHEMA, "epoch": FIRE, "state_sha256": cpu.state_digest(state),
                    "graph_sha256": graph, "effective_hex": command.hex()}
        return make_command(state, graph, command, limit)

    with (patch.multiple(relink, operand=operand, scatter=publish), patch.object(cpu, "make_command", artifact),
          lift.signed_view_packets(cpu),
          patch.multiple(legacy, operand=operand, scatter=publish) if legacy is not None else nullcontext()):
        yield


def handoff(service, ingress, cut, effects, plan):
    """Apply the camera terminal and the admitted physical movement continuation."""
    display = ingress["epoch"]
    require(display in DISPLAYS and cut["epoch"] == display, "Stale hard-landing terminal")
    prior = ingress["player"]
    old = ingress["thinkers"]["1"]["state"]
    landing = display == LAND
    impact = display in IMPACT_DISPLAYS
    tail = display in TAIL
    height = (effects[HEIGHT] + HEIGHT_BIAS) * EIGHTH
    delta = (effects[DELTA] - DELTA_BIAS) * EIGHTH
    jumps = effects[JUMPS]
    source_height = prior["viewheight"] + prior["deltaviewheight"]
    source_delta = prior["deltaviewheight"] + carry.UNIT // 4
    if tail:
        if source_height > 41 * carry.UNIT:
            source_height, source_delta = 41 * carry.UNIT, 0
        elif prior["deltaviewheight"] == 0:
            source_delta = 0
    require((height, delta, jumps) == ((prior["viewheight"], old["momz"] >> 3, 7) if landing else
            (source_height, source_delta, max(0, prior["jump_tics"] - 1))),
            "Stock recovery counters differ from their source branch")
    player = cut["player"] | {"viewheight": height, "deltaviewheight": delta, "jump_tics": jumps}
    output = cut | {"player": player, "demo": {key: cut["demo"][key] for key in ("lump", "offset", "command")}}
    actor = cut["thinkers"]["1"]["state"].copy()
    if impact or tail:
        require(effects[DAMAGE] == max(0, prior["damagecount"] - 1) and player["health"] == prior["health"]
                and not effects["clear_attackdown"] and (actor["state"], actor["tics"]) == (old["state"], old["tics"]),
                "Impact player terminal changed the carried damage, health, or actor clock")
        player.update({key: prior[key] for key in combat_discharge_player_stock.PSPRITE_FIELDS})
        player["damagecount"] = effects[DAMAGE]
        if display == IMPACT_SLIDE:
            # This prefix reaches the full blocked sweep. The slide owns all
            # actual collision stamps, relinks and final motion.
            return output, None, False
    if display in STATIONARY:
        require((effects["line_cell_mask"], effects["thing_x_mask"], effects["thing_y_mask"]) == (0, 0, 0)
                and (actor["x"], actor["y"], actor["z"]) == (old["x"], old["y"], old["z"])
                and not (actor["momx"] or actor["momy"] or actor["momz"])
                and all(cut[key] == ingress[key] for key in ("validcount", "line_stamps", "scratch", "block_heads")),
                "Stationary recovery published a movement callback")
        if display in WEAPON_DISPLAYS:
            require(not effects["clear_attackdown"] and (actor["state"], actor["tics"]) == (old["state"], old["tics"]),
                    "World prefix changed the deferred weapon or actor phase")
            player.update({key: prior[key] for key in combat_discharge_player_stock.PSPRITE_FIELDS})
        return output, None, False

    chase = import_module("chase_callback")
    raw = deepcopy(ingress)
    actors = chase.actors_from(raw)
    terrain = chase.read_world(raw, service.door.lumps, actors)
    before = actors[1]
    x, y, radius = (actor[key] for key in ("x", "y", "radius"))
    lines, = plan["effects"]["line_addresses"]
    require((effects["line_cell_mask"], effects["thing_x_mask"], effects["thing_y_mask"]) == (1, 1, 64)
            and tuple(terrain.cells(x, y, radius)) == tuple(terrain.cells(x, y, radius + 32 * carry.UNIT)) == LINES
            and [actor["id"] for actor in terrain.blocks[LINES[0]]] == [1]
            and terrain.locate(x, y) == actor["subsector"] == 537
            and (x, y) == (before["x"] + before["momx"], before["y"] + before["momy"]),
            "Stock landing scan differs from its accepted XY trial")
    require((actor["floorz"], actor["ceilingz"]) == terrain.sectors[34]
            and actor["z"] == actor["floorz"] == actor["dropoffz"] and actor["momz"] == 0,
            "Stock landing did not reach the live floor")
    if impact:
        momentum = old["momx"] * old["friction"] >> 16 if display == IMPACT_MOVE else 0
        require((actor["momx"], actor["momy"]) == (momentum, 0), "Impact accepted move published the wrong friction or stop")
    trial = {"reason": "accepted", "x": x, "y": y, "sector": 34, "subsector": actor["subsector"],
             "line_cells": list(LINES), "thing_cells": list(LINES), "things": [1], "lines": list(lines),
             "contacts": [], "floatok": True, **{key: actor[key] for key in carry.HEIGHTS}}
    chase.stamp_attempts(raw, before, [trial], terrain)
    chase.relink(raw, actors, actor, before, terrain, trial)
    require(all(raw[key] == cut[key] for key in ("validcount", "line_stamps", "scratch", "block_heads")),
            "Stock landing terminal differs from the ordered relink")
    raw["thinkers"]["1"]["state"] = actor
    return output | {"thinkers": raw["thinkers"]}, trial, landing


def complete_weapon_player(cut):
    """Advance the mobj timer after the separate weapon phase."""
    actors = cut["thinkers"]
    record = actors["1"]
    actor = record["state"]
    tics = actor["tics"]
    display = cut["epoch"]
    impact = display in IMPACT_DISPLAYS
    expected_clock = (156, PAIN + 1 - display) if impact else tail_actor_clock(display)
    require(display in WEAPON_DISPLAYS and cut["state_version"] == "frame-post-player-v1"
            and actor["z"] == actor["floorz"] and not actor["momz"]
            and (impact or not (actor["momx"] or actor["momy"]))
            and ((actor["state"], tics) == expected_clock if impact or display in TAIL else (tics == -1 or tics > 1)),
            "Deferred weapon phase left the admitted actor timer")
    after = actor.copy() if impact and display != PAIN else actor | {"prev_" + axis: actor[axis] for axis in "xyz"}
    if display in (PAIN, STAND):
        tables = import_module("admit_1003").source_inputs()[0]
        state = tables.state(actor["state"])[4]
        sprite, frame, count, action, _ = tables.state(state)
        expected = (157, "A_Pain", 4) if display == PAIN else (149, "NULL", -1)
        require((state, action, count) == expected, "Impact recovery needs a new actor state action")
        after.update(state=state, sprite=sprite, frame=frame, tics=count)
    elif tics > 0:
        after["tics"] = tics - 1
    return cut | {"thinkers": actors | {"1": record | {"state": after}}}
