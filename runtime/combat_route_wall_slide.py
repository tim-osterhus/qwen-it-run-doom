"""Continue the first blocked E1M4 player move using live stock arithmetic."""

from copy import deepcopy
from dataclasses import asdict, dataclass
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from runtime import combat_collision_stock as collision, combat_intercept_order_stock as order
from runtime import combat_ray_fraction_stock as division, combat_ray_stock as ray
from runtime import combat_discharge_stock, combat_route_ancestry as ancestry, combat_route_carry as carry
from runtime import interactive_ticker, stock_launcher
from runtime.stock_session import digest, encode, read, require, save_exact


DISPLAY = 1050
SHORT_DISPLAY = 1051
DISPLAYS = (DISPLAY, SHORT_DISPLAY)
WALL = 1834
UNIT = 65536
HOST_SCOPE = (
    "BSP and blockmap walks, corner-ray DDA, aperture and intercept scheduling",
    "signed FixedMul for approach and tangent, axis clip, and linked-record scatter",
)


@dataclass(frozen=True)
class BlockedMove:
    x: int
    y: int
    momx: int
    momy: int
    blocker: int
    validcount: int
    scratch: dict


class Trials:
    def __init__(self, ingress, study, invoke):
        interaction, _, probe, lumps = carry.source_inputs(study)
        self.interaction = interaction
        self.level = interaction.Level.load()
        self.chase = import_module("chase_callback")
        self.cut = deepcopy(ingress)
        self.actors = self.chase.actors_from(self.cut)
        self.terrain = self.chase.read_world(self.cut, lumps, self.actors)
        self.actor = self.actors[1]
        self.position = collision.position(invoke, SimpleNamespace(**probe), grounded_player=True)
        self.attempts, self.epochs, self.relinks = [], [], []
        self.pending = None

    def stamp(self, phase, lines):
        self.cut["validcount"] += 1
        self.epochs.append({"phase": phase, "lines": list(lines)})
        for who in lines:
            self.cut["line_stamps"][who] = self.cut["validcount"]

    def try_move(self, phase, x, y):
        require(self.pending is None and len(self.attempts) < 3
                and ("sweep", "approach", "tangent")[len(self.attempts)] == phase,
                "Stale or reordered player movement trial")
        if phase == "tangent":
            require(len(self.relinks) == 1 and self.relinks[0]["after"] == self.link_state(self.actor)
                    and self.relinks[0]["relink_validcount"] == self.cut["validcount"],
                    "Player tangent requires the applied approach relink")
        before = self.actor.copy()
        trial = {"phase": phase, "x": x, "y": y}
        accepted = self.position(self.terrain, self.actor, x, y, trial, player=True)
        trial["ok"] = accepted
        self.attempts.append(trial)
        self.chase.stamp_attempts(self.cut, self.actor, [trial], self.terrain)
        self.epochs.append({"phase": "check-position", "lines": trial["lines"]})
        if phase == "sweep":
            require(not accepted and trial["reason"] == "blocking line" and trial["blocker"] == WALL
                    and self.actor == before, "Initial trial did not produce the supported blocked move")
            self.pending = BlockedMove(*(before[key] for key in ("x", "y", "momx", "momy")), trial["blocker"],
                                       self.cut["validcount"], self.cut["scratch"]["map"].copy())
            return self.pending
        require(accepted and not trial["contacts"] and self.actor["z"] == trial["floorz"],
                f"Player {phase} trial left the admitted grounded clearance")
        self.relink(phase, before, trial)
        return None

    def relink(self, phase, before, trial):
        before_links = self.link_state(before)
        self.chase.relink(self.cut, self.actors, self.actor, before, self.terrain, trial)
        after_links = self.link_state(self.actor)
        require(after_links["block_head"] == after_links["sector_head"] == self.actor["id"],
                f"Player {phase} did not enter both live link heads")
        self.epochs.append({"phase": "relink-sector-nodes", "lines": trial["relink_line_ids"]})
        self.relinks.append({"phase": phase, "before": before_links, "after": after_links,
                             "position_validcount": trial["position_validcount"],
                             "relink_validcount": trial["relink_validcount"]})

    def link_state(self, actor):
        bx, by = self.terrain.cell(actor)
        block = bx + by * self.terrain.width
        return {key: actor[key] for key in ("x", "y", "sector", "subsector", "bnext", "snext", "touching_sectors")} | {
            "block": block, "block_head": self.cut["block_heads"].get(str(block), 0),
            "sector_head": self.chase.sector_chain(self.actors, actor["sector"])[0],
        }

    def resume(self, blocked):
        require(blocked is self.pending and blocked is not None and blocked.validcount == self.cut["validcount"]
                and blocked.blocker == WALL and blocked.scratch == self.cut["scratch"]["map"]
                and (blocked.x, blocked.y, blocked.momx, blocked.momy)
                == tuple(self.actor[key] for key in ("x", "y", "momx", "momy")),
                "Stale or reordered blocked player continuation")
        self.pending = None


def short_crossings(requests, rays, level, invoke):
    comparisons = []
    for _, who, (x, y, dx, dy) in requests:
        lx, ly, ldx, ldy = level.lines[who].divline
        require(bool(ldx) ^ bool(ldy), "Short player rays need axis-aligned linedefs")
        if ldx:
            comparisons.append((((ly, y - 1), (ly, y + dy - 1), (1, 0), (1, 0)), ldx < 0))
        else:
            comparisons.append((((lx, x - 1), (lx, x + dx - 1), (1, 0), (1, 0)), ldy > 0))
    hits = []
    for start in range(0, len(comparisons), collision.BATCH):
        group = comparisons[start:start + collision.BATCH]
        masks = collision.comparisons(lambda name, words: list(invoke(name, words).values()), [edges for edges, _ in group])
        for request, mask, (_, positive) in zip(requests[start:start + collision.BATCH], masks, group, strict=True):
            corner, who, _ = request
            a, b = int(bool(mask & 1) == positive), int(bool(mask & 2) == positive)
            rays[corner]["short_sides"].append((who, a, b))
            if a != b:
                hits.append(request)
    return hits


def find_wall(trials, blocked, invoke):
    x, y, dx, dy = (blocked.x, blocked.y, blocked.momx, blocked.momy)
    level, interaction = trials.level, trials.interaction
    radius = trials.actor["radius"]
    lx, ly = (radius if direction > 0 else -radius for direction in (dx, dy))
    corners = ((x + lx, y + ly), (x - lx, y + ly), (x + lx, y - ly))
    rays, requests = [], []
    short = max(abs(dx), abs(dy)) <= 16 * UNIT
    for corner, (cx, cy) in enumerate(corners):
        ex, ey = cx + dx, cy + dy
        sx = cx + UNIT if (cx - level.origin_x) % interaction.BLOCK == 0 else cx
        sy = cy + UNIT if (cy - level.origin_y) % interaction.BLOCK == 0 else cy
        cast = (sx, sy, ex - sx, ey - sy)
        require((max(abs(cast[2]), abs(cast[3])) <= 16 * UNIT) == short,
                "Slide ray nudge changed the source side predicate")
        cells = list(interaction.path_cells(level, sx, sy, ex, ey))
        ids = list(dict.fromkeys(who for cell in cells for who in level.cell_lines(*cell, True)))
        rays.append({"ray": cast, "cells": cells, "candidate_lines": ids, "intercepts": [], "observed": []})
        if short:
            rays[-1]["short_sides"] = []
        trials.stamp("slide-corner-ray", ids)
        requests.extend((corner, who, cast) for who in ids)

    if short:
        requests = short_crossings(requests, rays, level, invoke)
    crossings = []
    for start in range(0, len(requests), ray.BATCH):
        group = requests[start:start + ray.BATCH]
        inputs = {}
        for seat, (_, who, cast) in enumerate(group):
            sx, sy, ldx, ldy = level.lines[who].divline
            inputs.update(ray.operands(seat, cast, (sx, sy, sx + ldx, sy + ldy), short_sides_checked=short))
        decoded = invoke("ray_determinants", inputs)
        for (corner, who, _), (_, _, crosses, den, num) in zip(group, ray.results(decoded, len(group)), strict=True):
            if (short or crosses) and den and (not num or (num < 0) == (den < 0)) and abs(num) <= abs(den):
                crossings.append((corner, who, den, num))
    for start in range(0, len(crossings), division.BATCH):
        group = crossings[start:start + division.BATCH]
        decoded = invoke("ray_fractions", division.entries([(num, den) for _, _, den, num in group]))
        for fraction, (corner, who, _, _) in zip(division.fractions(decoded, len(group)), group, strict=True):
            rays[corner]["intercepts"].append((fraction, "line", who))

    best = None
    for record in rays:
        if not record["intercepts"]:
            continue
        for fraction, _, who in order.ordered(record["intercepts"], lambda words: invoke("ray_order", words)):
            line = level.lines[who]
            if line.back is None:
                solid = interaction.side_of(x, y, line.divline) == 0
            else:
                front, back = (trials.terrain.sectors[key] for key in (line.front, line.back))
                floor, ceiling = max(front[0], back[0]), min(front[1], back[1])
                z, height = (trials.actor[key] for key in ("z", "height"))
                masks = collision.comparisons(lambda name, words: list(invoke(name, words).values()),
                                               [((ceiling, floor + height - 1), (ceiling, z + height - 1),
                                                 (z + 24 * UNIT, floor - 1), (1, 0))])
                solid = masks[0] != 15
            record["observed"].append((fraction, who, solid))
            if solid:
                if best is None or fraction < best[0]:
                    best = fraction, who
                break
    require(best is not None, "No admissible wall for blocked player continuation")
    return best, rays


def evaluate(ingress, prefix_cut, emitted, study, invoke):
    """Produce an ordered physical player cut from the consumed terminal packets."""
    trialer = Trials(ingress, study, lambda name, words: list(invoke(name, words).values()))
    actor, cut, interaction = trialer.actor, trialer.cut, trialer.interaction
    packets = emitted["packets"]
    command = packets["commands"]
    require(ingress["epoch"] in DISPLAYS and ingress["boundary"]["compatibility_level"] == 3
            and command == stock_launcher.command_fields("32000000")
            and actor["z"] == actor["floorz"] and not actor["momz"] and actor["friction"] == collision.FRICTION,
            "Player slide left the admitted grounded compatibility-3 cut")
    require(not actor["flags"] & (carry.NOSECTOR | (1 << 4) | (1 << 12) | (1 << 15)),
            "Player slide needs the ordinary blocking and relinking flags")
    actor.update({"prev_" + axis: actor[axis] for axis in "xyz"})
    actor["angle"] = packets["camera"]["angle"]
    actor["momx"], actor["momy"] = emitted["thrusts"][-1]
    x, y, dx, dy = (actor[key] for key in ("x", "y", "momx", "momy"))
    require(-30 * UNIT <= dx < 0 and -30 * UNIT <= dy < 0
            and (x + dx, y + dy) == tuple(packets["movement"][key] for key in "xy"),
            "Physical thrust and provisional full sweep disagree")
    first = {key: actor[key] for key in carry.MOTION}
    blocked = trialer.try_move("sweep", x + dx, y + dy)
    require(isinstance(blocked, BlockedMove), "Player sweep did not suspend")
    trialer.resume(blocked)
    (fraction, line), rays = find_wall(trialer, blocked, invoke)
    near, remainder = fraction - 0x800, UNIT - fraction
    _, _, line_dx, line_dy = trialer.level.lines[line].divline
    require(0 < near < fraction < UNIT and (bool(line_dx) ^ bool(line_dy)),
            "Player slide needs an axis-aligned wall and two continuation moves")
    mul = interaction.fixed_mul
    trialer.try_move("approach", blocked.x + mul(dx, near), blocked.y + mul(dy, near))
    actor["momx"] = mul(dx, remainder) if line_dx else 0
    actor["momy"] = mul(dy, remainder) if line_dy else 0
    tangent = actor.copy()
    trialer.try_move("tangent", tangent["x"] + tangent["momx"], tangent["y"] + tangent["momy"])
    terminal = collision.barrel_motion(tangent, lambda name, words: list(invoke(name, words).values()))
    require(all(terminal[key] == actor[key] for key in "xy"), "Stock terminal disagrees with the accepted tangent endpoint")
    actor.update(terminal)
    prefix_actor = prefix_cut["thinkers"]["1"]["state"]
    actor.update({key: prefix_actor[key] for key in ("pitch", "state", "tics", "sprite", "frame")})
    cut.update({key: prefix_cut[key] for key in ("state_version", "boundary", "demo", "renderer_setup")})
    cut["player"] = prefix_cut["player"] | {key: actor[key] for key in prefix_cut["player"].keys() & actor.keys()}
    movement = {key: actor[key] for key in packets["movement"]}
    journal = {"initial": first, "blocked": {"terminal": "blocked", **asdict(blocked)}, "trials": trialer.attempts,
               "rays": rays, "winning_line": line, "fraction": fraction, "biased_fraction": near,
               "tangent_fraction": remainder, "epochs": trialer.epochs, "relinks": trialer.relinks,
               "pre_friction_momentum": [tangent["momx"], tangent["momy"]], "movement": movement,
               "host_scope": HOST_SCOPE}
    return cut, journal


def build(study, closure):
    determinants = ray.RayGraph(study)
    fraction = division.FractionGraph(determinants.port)
    ordering = order.InterceptOrderGraph(study)
    geometries = (("ray_determinants", determinants, ray.OUTPUTS),
                  ("ray_fractions", fraction, division.OUTPUTS),
                  ("ray_order", ordering, order.OUTPUTS))
    parts = [(name, graph.circuit, ((name, graph.stages, fields),)) for name, graph, fields in geometries]
    parts.extend(collision.kernels(determinants.port))
    bundle, packing = (import_module(name) for name in ("chase_bundle", "ticker_bundle"))

    class SlideProgram(bundle.ChaseBundle):
        def __init__(self):
            self.circuit, self.ports, self.outputs = packing.combine(parts)
            final = self.ports["barrel_motion"].stages[-1]
            actions = tuple(name for name in self.circuit.actions if name != final) + (final,)
            self.wire = closure.base.STOCK.wire(self.circuit, actions, self.outputs)

    return SlideProgram(), fraction


def calls_for(study, ingress, prefix_cut, emitted, program, fraction, backend, *, evaluate_step=evaluate):
    calls = []

    def invoke(role, operands):
        words = fraction.inputs(operands) if role == "ray_fractions" else operands
        terminal = backend(role, words)
        calls.append({"role": role, "operands": operands, "terminal": terminal,
                      "positions": len(program.ports[role].stages)})
        return terminal

    cut, journal = evaluate_step(ingress, prefix_cut, emitted, study, invoke)
    return cut, journal, calls


def export_model(program, path, shared_language):
    api = import_module("stock_dispatch")
    base, shared = combat_discharge_stock.pinned_model(api)
    models = import_module("stock_models")
    with patch.object(models, "SHARED", shared if shared_language is None else shared_language):
        program.export(base, path)
    manifest = path.with_suffix(".shards.json")
    require(read(manifest)["shared_sha256"] == combat_discharge_stock.transport.SHARED_SHA,
            "Player slide export changed shared language")
    return digest(manifest.read_bytes())


def physical(closure, study, ingress, prefix_cut, emitted, prefix_row, output, binding, expected, *, evaluate_step=evaluate):
    program, fraction = build(study, closure)
    model_path = Path(binding["model"])
    shards_path = model_path.with_suffix(".shards.json")
    require(digest(shards_path.read_bytes()) == binding["shards_sha256"]
            and digest(encode(program.wire)) == binding["wire_sha256"],
            "Packed player slide model changed after qualification")
    shards = read(shards_path)
    base = closure.base.STOCK
    model = base.stock_models.resolve(model_path, shards["original_monolith_sha256"])
    require(shards["verified_base_sha256"] == stock_launcher.BASE_CHECKPOINT_SHA256
            and shards["shared_sha256"] == combat_discharge_stock.transport.SHARED_SHA,
            "Slide service changed the pinned stock base or shared language")
    dispatch = base.dispatch
    executable, _, capacity = interactive_ticker.compact_transport(closure, binding["charged_positions"])
    prefix = output / "slide-stock"
    with (dispatch.range_run.hardware_lock(), patch.object(dispatch, "BUS", executable),
          dispatch.bus(model, program.circuit, prefix, wave_size=8) as engine):

        def backend(role, words):
            require(engine.positions + len(program.ports[role].stages) <= binding["charged_positions"],
                    "Live player slide exceeded its prepared position charge")
            packet, = program.physical(role, [words], engine)
            return packet

        cut, journal, calls = calls_for(study, ingress, prefix_cut, emitted, program, fraction, backend,
                                        evaluate_step=evaluate_step)
        snapshot, charge = engine.snapshot(), engine.positions
    meta, keys, values = dispatch.physical.read_snapshot(snapshot)
    positions, terminal_actions = [], []
    cursor = 0
    for call in calls:
        cursor += call["positions"]
        positions.append(cursor - 1)
        terminal_actions.append(program.circuit.actions[program.ports[call["role"]].stages[-1]])
    require(meta[:, 0].tolist() == positions and meta[:, 4].tolist() == terminal_actions,
            "Stock slide snapshot does not retain the consumed terminals in order")
    restore_row = import_module("qualify_player").row_bytes(keys[-1], values[-1])
    bus_path = prefix.with_suffix(".bus.json")
    bus = dispatch.receipt(bus_path)
    require(charge == cursor == binding["charged_positions"] == bus["complete"]["charged_positions"] <= capacity
            and bus["complete"]["parked_text_unchanged"]
            and b"using device CUDA0 (NVIDIA GeForce GTX 1080)" in prefix.with_suffix(".stderr.log").read_bytes(),
            "Live slide ledger, GPU or parked text differs")
    stem = output / "player-slide.stock.json"
    snapshot_path, calls_path = prefix.with_suffix(".f16.bin"), output / "slide-ports.stock.json"
    journal_path = output / "slide-journal.stock.json"
    save_exact(snapshot_path, snapshot)
    save_exact(calls_path, encode(calls))
    save_exact(journal_path, encode(journal))
    require(encode(calls) == expected["slide-ports.cpu.json"] and encode(journal) == expected["slide-journal.cpu.json"],
            "Live stock slide terminals or ordered relinks differ from qualification")
    save_exact(stem, encode({"schema": "e1m4-live-player-wall-slide-stock-v1", "stock_execution_verified": True,
        "bus": bus_path.name, "bus_sha256": digest(bus_path.read_bytes()), "snapshot": snapshot_path.name,
        "snapshot_sha256": digest(snapshot), "calls": calls_path.name, "calls_sha256": digest(encode(calls)),
        "journal": journal_path.name, "journal_sha256": digest(encode(journal)), "charged_positions": charge,
        "input_state_sha256": digest((output / "pre.json").read_bytes()), "prefix_row_sha256": digest(prefix_row),
        "post_player_state_sha256": digest(closure.continuation.encode(cut)),
        "physical_kv_row_sha256": digest(restore_row), "runtime_revision": stock_launcher.REVISION}))
    actor = cut["thinkers"]["1"]["state"]
    movement = {key: actor[key] for key in emitted["packets"]["movement"]}
    return cut, movement, restore_row, {"receipt": stem.name,
        "receipt_sha256": digest(stem.read_bytes()), "charged_positions": charge}


def controls(study, ingress, prefix_cut, emitted, program, fraction, reference, reference_journal):
    def run(backend):
        return calls_for(study, ingress, prefix_cut, emitted, program, fraction, backend)

    def changed(role, words):
        terminal = program.cpu(role, words)
        if role == "ray_fractions":
            for seat in range(division.BATCH):
                if not words[f"{seat}_numerator"]:
                    continue
                terminal[f"{seat}_fraction0"] += 1
        return terminal

    cut, journal, _ = run(changed)
    require(cut != reference and journal["trials"][1]["y"] != reference["thinkers"]["1"]["state"]["y"],
            "Changed physical fraction did not reach the player cut")

    resume, try_move, relink = Trials.resume, Trials.try_move, Trials.relink

    def stale(trials, token):
        return resume(trials, BlockedMove(**asdict(token)))

    def reordered(trials, phase, x, y):
        return try_move(trials, "tangent" if phase == "approach" else phase, x, y)

    def skipped(trials, phase, before, trial):
        if phase != "approach":
            relink(trials, phase, before, trial)

    failures = {}
    cases = (("resume", stale, "continuation", "Stale or reordered blocked player continuation"),
             ("try_move", reordered, "trial", "Stale or reordered player movement trial"),
             ("relink", skipped, "approach_relink", "Player tangent requires the applied approach relink"))
    for name, handler, label, expected in cases:
        with patch.object(Trials, name, handler):
            try:
                run(program.cpu)
            except ValueError as error:
                require(str(error) == expected, "Slide control failed at the wrong guard")
                failures[label] = str(error)
            else:
                raise ValueError(f"Slide scheduler admitted a stale or reordered {label}")
    malformed = reference_journal | {"blocked": {"terminal": "fault", "blocker": -1, "validcount": 0, "scratch": {}}}
    try:
        check_blocked(ingress, malformed)
    except ValueError as error:
        require(str(error) == "Player blocked token differs from the first trial", "Malformed slide token reached the wrong guard")
    else:
        raise ValueError("Player slide accepts a malformed blocked token")
    return failures | {"physical_fraction_plus_one_changes_endpoint": True, "malformed_blocked_token": "rejected",
                       "perturbed_link_control": link_control(study, ingress, prefix_cut, emitted, program, fraction)}


def link_control(study, ingress, prefix_cut, emitted, program, fraction):
    # Put the existing nonoverlapping item ahead of the player in its block.
    # The replay still starts from the same player/thrust pose, but the first
    # accepted relink has an independently observable predecessor write.
    staging = Trials(ingress, study, program.cpu)
    item = staging.actors[56]
    before = item.copy()
    player = staging.actor
    x, y = player["x"] - 48 * UNIT, player["y"]
    leaf = staging.terrain.locate(x, y)
    sector = staging.terrain.leaf_sectors[leaf]
    floor, ceiling = staging.terrain.heights(sector)
    item.update(x=x, y=y, z=floor, subsector=leaf, floorz=floor, dropoffz=floor, ceilingz=ceiling)
    require(staging.terrain.cell(item) == staging.terrain.cell(player), "Control item is outside the player block")
    base_relink = staging.chase.relink
    base_relink(staging.cut, staging.actors, item, before, staging.terrain, {"sector": sector, "contacts": []})
    require(item["bnext"] == 1 and staging.link_state(player)["block_head"] == item["id"],
            "Control actor did not precede the player")

    def run():
        return calls_for(study, staging.cut, prefix_cut, emitted, program, fraction, program.cpu)

    cut, journal, _ = run()
    approach, tangent = journal["relinks"]
    require(approach["before"]["block_head"] == item["id"]
            and approach["after"]["block_head"] == tangent["before"]["block_head"] == 1
            and cut["thinkers"]["1"]["state"]["bnext"] == item["id"] and not cut["thinkers"][str(item["id"])]["state"]["bnext"],
            "Approach relink did not rehead the perturbed live block before the tangent")

    # The first link call in the player run is the accepted approach.
    with patch.object(staging.chase, "relink", return_value=None):
        try:
            run()
        except ValueError as error:
            require(str(error) == "Player approach did not enter both live link heads",
                    "Suppressed approach relink failed at the wrong guard")
        else:
            raise ValueError("Suppressed approach relink accepted a stale block head")
    return {"item": item["id"], "approach_heads": [item["id"], 1], "tangent_opening_head": 1,
            "suppressed_approach_rejected": True}


def check_blocked(ingress, journal):
    first = journal["trials"][0]
    initial = journal["initial"]
    actor = ingress["thinkers"]["1"]["state"]
    radius = actor["radius"]
    x, y = first["x"], first["y"]
    validcount = ingress["validcount"] + 1
    scratch = {"actor": 1, "flags": actor["flags"], "x": x, "y": y, "top": y + radius, "bottom": y - radius,
               "left": x - radius, "right": x + radius, **{key: first[key] for key in carry.HEIGHTS},
               "floatok": 0, "felldown": 0, "blockline": WALL, "floorline": -1, "ceilingline": -1,
               "numspechit": 0, "sector_list_active": 0}
    require(not first["ok"] and first["blocker"] == WALL and first["position_validcount"] == validcount
            and (initial["x"], initial["y"]) == (actor["x"], actor["y"])
            and (x, y) == (initial["x"] + initial["momx"], initial["y"] + initial["momy"])
            and journal["blocked"] == {"terminal": "blocked", "blocker": WALL, "validcount": validcount,
                                      **{key: initial[key] for key in ("x", "y", "momx", "momy")}, "scratch": scratch},
            "Player blocked token differs from the first trial")


def compare(reference, ingress, cut, journal):
    check_blocked(ingress, journal)
    pin = read(carry.FIXTURE)["continuous_capture"]["logs"]["trace"]["sha256"]
    require(digest(reference.read_bytes()) == pin, "Native player-slide trace changed")
    display = ingress["epoch"]
    native = next(rows for frame, rows in ancestry.trace_blocks(reference, display) if frame == display)
    actor = cut["thinkers"]["1"]["state"]
    for point, expected in (("tick-before", ingress["thinkers"]["1"]["state"]),
                            ("callback-before", journal["initial"]), ("callback-after", actor), ("tick-after", actor)):
        require(carry.native_motion(native, point) == tuple(expected[key] for key in carry.MOTION),
                f"Player slide differs at {point}")
    after = carry.one(native, "TT_MOBJ", "callback-after", 1)
    require(tuple(after[1:4]) == tuple(actor["prev_" + axis] for axis in "xyz")
            and tuple(after[11:14]) == tuple(actor[key] for key in ("sector", "bnext", "snext"))
            and list(after[14:]) == actor["touching_sectors"], "Native interpolation or player links differ")
    require(carry.one(native, "FS_PLAYER", "tick-after", 1)[10:12]
            == (cut["player"]["bob_momx"], cut["player"]["bob_momy"]), "Native player bob momentum differs")

    start, stop = (native.index(["FS_CALL", point, "1", "mobj"]) for point in ("before", "after"))
    rows = native[start + 1:stop]
    observed = [row for row in rows if row[0] in ("TT_MOVE", "TT_THING", "TT_CELL", "TT_LINE", "TT_EVENT")]
    expected = [["TT_EVENT", "P_XYMovement"]]
    for trial in journal["trials"]:
        accepted = int(trial["ok"])
        expected.extend((["TT_MOVE", "before", 1, 0, trial["x"], trial["y"], 1],
                         ["TT_EVENT", "P_CheckPosition"], ["TT_EVENT", "R_PointInSubsector"]))
        for cell, who in zip(trial["thing_cells"], trial["things"], strict=True):
            expected.extend((["TT_CELL", "thing", *cell], ["TT_THING", who]))
        first, *rest = trial["line_cells"]
        expected.extend((["TT_CELL", "line", *first], *[["TT_LINE", who] for who in trial["lines"]]))
        if accepted:
            expected.extend([["TT_CELL", "line", *cell] for cell in rest])
            expected.extend((["TT_EVENT", "R_PointInSubsector"], ["TT_CELL", "line", *first]))
            expected.extend([["TT_EVENT", "PIT_GetSectors"] for _ in trial["relink_line_ids"]])
            expected.extend([["TT_CELL", "line", *cell] for cell in rest])
        expected.append(["TT_MOVE", "after", accepted, *(trial[key] for key in carry.HEIGHTS), -accepted, int(trial["floatok"])])
        if not accepted:
            expected.extend([["TT_CELL", "line", *cell] for cast in journal["rays"] for cell in cast["cells"]])
    require(observed == [list(map(str, row)) for row in expected], "Native ordered player queries and relinks differ")
    first, second = journal["relinks"]
    require(first["after"] == second["before"]
            and [first["phase"], second["phase"]] == ["approach", "tangent"]
            and first["relink_validcount"] == second["position_validcount"] - 1,
            "Tangent did not consume the first accepted relink")
    before = carry.one(native, "LF_STAMPS", "tick-before")
    after = carry.one(native, "LF_STAMPS", "actor1-after")
    require(before == (ingress["validcount"], *ingress["line_stamps"])
            and after == (cut["validcount"], *cut["line_stamps"]), "Player slide validity epochs or line stamps differ")
    fields = ("actor", "x", "y", "flags", "top", "bottom", "left", "right", *carry.HEIGHTS, "floatok", "felldown",
              "blockline", "floorline", "ceilingline", "numspechit", "sector_list_active")
    require(carry.one(native, "LF_MAP", "actor1-after") == tuple(cut["scratch"]["map"][key] for key in fields),
            "Native map scratch differs")
    require(carry.one(rows, "N4_FRICTION", "legacy-stored")
            == (actor["x"], actor["y"], *journal["pre_friction_momentum"], actor["friction"], cut["validcount"]),
            "Native final friction operands differ")
    return {"exact_ordered_callback_rows": len(expected), "accepted_relinks": 2, "winning_line": journal["winning_line"],
            "fraction_fx16": journal["fraction"], "validcount_delta": cut["validcount"] - ingress["validcount"],
            "line_stamp_writes": [index for index, (a, b) in enumerate(zip(before[1:], after[1:], strict=True)) if a != b],
            "endpoint_fx16": [actor["x"], actor["y"]], "momentum_fx16": [actor["momx"], actor["momy"]]}
