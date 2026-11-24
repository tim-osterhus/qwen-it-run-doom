"""Continue the live airborne and post-impact step-up slides on E1M4."""

from dataclasses import asdict, dataclass
from importlib import import_module
from unittest.mock import patch

from runtime import combat_collision_stock as collision, combat_route_ancestry as ancestry, combat_route_carry as carry
from runtime import combat_route_projectile as actor_trace, combat_route_wall_slide as wall
from runtime import stock_launcher
from runtime.stock_session import digest, encode, read, require


DISPLAY = 1136
IMPACT = 1145
DISPLAYS = (DISPLAY, IMPACT)
LINE = 441
UNIT = wall.UNIT
COMMAND = bytes(4)


@dataclass(frozen=True)
class BlockedStep(wall.BlockedMove):
    aperture: tuple


class Trials(wall.Trials):
    def aperture(self):
        line = self.level.lines[LINE]
        require((line.front, line.back) == (55, 34) and line.divline[2] and not line.divline[3],
                "Late slide needs the horizontal two-sided step")
        live = tuple(self.terrain.sectors[key] for key in (line.front, line.back))
        carried = tuple(tuple(self.cut["sectors"][str(key)][field] for field in ("floorheight", "ceilingheight"))
                        for key in (line.front, line.back))
        require(live == carried, "Late slide line aperture escaped the carried sector state")
        return live

    def try_move(self, phase, x, y):
        require(self.pending is None and len(self.attempts) < 3
                and ("sweep", "approach", "tangent")[len(self.attempts)] == phase,
                "Stale or reordered late slide trial")
        if phase == "tangent":
            require(len(self.relinks) == 1 and self.relinks[0]["after"] == self.link_state(self.actor)
                    and self.relinks[0]["relink_validcount"] == self.cut["validcount"],
                    "Late slide tangent needs the applied approach relink")
        before = self.actor.copy()
        trial = {"phase": phase, "x": x, "y": y}
        # The original position packer admits grounded callers. Its aperture
        # uses live Z, while floorz and momz serve only that ingress guard.
        operand = self.actor | {"floorz": self.actor["z"], "momz": 0}
        accepted = self.position(self.terrain, operand, x, y, trial, player=True)
        trial["ok"] = accepted
        self.attempts.append(trial)
        self.chase.stamp_attempts(self.cut, self.actor, [trial], self.terrain)
        self.epochs.append({"phase": "check-position", "lines": trial["lines"]})
        if phase == "sweep":
            aperture = self.aperture()
            require(not accepted and trial["reason"] == "step up" and trial["contacts"] == [LINE]
                    and max(sector[0] for sector in aperture) == trial["floorz"]
                    and self.cut["scratch"]["map"]["floorline"] == LINE,
                    "Initial sweep did not reject the live step aperture")
            self.pending = BlockedStep(*(before[key] for key in ("x", "y", "momx", "momy")), LINE,
                                       self.cut["validcount"], self.cut["scratch"]["map"].copy(), aperture)
            return self.pending
        require(accepted and not trial["contacts"] and trial["floorz"] == before["floorz"]
                and trial["sector"] == before["sector"], f"Late slide {phase} left the admitted sector")
        self.actor.update({key: operand[key] for key in ("x", "y", "subsector", *carry.HEIGHTS)})
        self.relink(phase, before, trial)
        return None

    def resume(self, blocked):
        require(blocked is self.pending and isinstance(blocked, BlockedStep)
                and blocked.validcount == self.cut["validcount"] and blocked.blocker == LINE
                and blocked.scratch == self.cut["scratch"]["map"]
                and blocked.aperture == self.aperture()
                and (blocked.x, blocked.y, blocked.momx, blocked.momy)
                == tuple(self.actor[key] for key in ("x", "y", "momx", "momy")),
                "Stale late slide sweep or step aperture")
        self.pending = None


def evaluate(ingress, prefix, emitted, study, invoke):
    """Consume the command prefix and the existing wall-slide terminals."""
    def terminal(role, words):
        return list(invoke(role, words).values())

    trials = Trials(ingress, study, terminal)
    actor, cut = trials.actor, trials.cut
    display = ingress["epoch"]
    grounded = display == IMPACT
    packets = emitted["packets"]
    command = stock_launcher.command_fields(COMMAND.hex())
    next_boundary = ingress["boundary"] | {"demo_curr_tic": ingress["boundary"]["demo_curr_tic"] + 1}
    require(display in DISPLAYS and display == prefix["epoch"] and ingress["boundary"]["compatibility_level"] == 3
            and prefix["boundary"] == next_boundary and prefix["state_version"] == "frame-post-player-v1"
            and prefix["demo"] == {"lump": "DEMO1", "offset": ingress["demo"]["offset"] + 4, "command": command}
            and packets["commands"] == command
            and packets["camera"]["angle"] == actor["angle"]
            and actor["sector"] == 34 and ((actor["z"] == actor["floorz"] and actor["momz"] == 0) if grounded
                                           else (actor["z"] > actor["floorz"] and actor["momz"] < 0))
            and (actor["radius"], actor["height"], actor["friction"]) == (16 * UNIT, 56 * UNIT, collision.FRICTION)
            and not actor["flags"] & (carry.NOSECTOR | (1 << 4) | (1 << 12) | (1 << 15)),
            "Late slide left the admitted compatibility-3 prefix")
    actor.update({"prev_" + axis: actor[axis] for axis in "xyz"})
    x, y, dx, dy = (actor[key] for key in ("x", "y", "momx", "momy"))
    require((0 < dx <= 16 * UNIT if grounded else -16 * UNIT <= dx < 0) and 0 < dy <= 16 * UNIT
            and (dx, dy) == tuple(emitted["thrusts"][-1])
            and (x + dx, y + dy) == tuple(packets["movement"][key] for key in "xy"),
            "Live momentum and the provisional sweep disagree")
    initial = {key: actor[key] for key in carry.MOTION}
    blocked = trials.try_move("sweep", x + dx, y + dy)
    trials.resume(blocked)
    (fraction, line), rays = wall.find_wall(trials, blocked, invoke)
    near, remainder = fraction - 0x800, UNIT - fraction
    require(line == LINE and 0 < near < fraction < UNIT, "Late slide did not select the live horizontal step")
    mul = trials.interaction.fixed_mul
    trials.try_move("approach", x + mul(dx, near), y + mul(dy, near))
    actor.update(momx=mul(dx, remainder), momy=0)
    tangent = actor.copy()
    trials.try_move("tangent", tangent["x"] + tangent["momx"], tangent["y"])
    endpoint = collision.barrel_motion(tangent, terminal)
    require((endpoint["x"], endpoint["y"]) == (actor["x"], actor["y"]),
            "Stock endpoint differs from the accepted late slide tangent")
    if grounded:
        actor.update(endpoint)
    else:
        # Airborne XY skips friction. Apply gravity after both relinks.
        z = actor["z"] + actor["momz"]
        require(actor["floorz"] < z < actor["ceilingz"] - actor["height"], "Late slide needs a Z clip or hard landing")
        actor.update(z=z, momz=actor["momz"] - UNIT)
    presentation = prefix["thinkers"]["1"]["state"]
    require(actor["tics"] > 1 and presentation["tics"] == actor["tics"] - int(not grounded)
            and all(presentation[key] == actor[key] for key in ("pitch", "state", "sprite", "frame")),
            "Late slide prefix needs an ordinary actor timer")
    node = trials.terrain.nodes[-1]
    side = trials.chase.probe.point_side(actor["x"], actor["y"], *node[:4], bsp=True)
    setup = prefix["renderer_setup"]
    require((setup["bsp_root_side"], setup["bsp_front_child"]) == (side, node[4 + side]),
            "Late slide crossed the renderer prefix's BSP side")
    actor.update({key: presentation[key] for key in ("pitch", "state", "tics", "sprite", "frame")})
    cut.update({key: prefix[key] for key in ("state_version", "boundary", "demo", "renderer_setup")})
    cut["player"] = prefix["player"] | {key: actor[key] for key in prefix["player"].keys() & actor.keys()}
    journal = {"initial": initial, "blocked": asdict(blocked), "trials": trials.attempts, "relinks": trials.relinks,
               "rays": rays, "epochs": trials.epochs, "winning_line": line, "fraction": fraction, "biased_fraction": near,
               "tangent_fraction": remainder, "z_movement": not grounded,
               "movement": {key: actor[key] for key in carry.MOTION}}
    journal["pre_friction_momentum" if grounded else "airborne_motion"] = [tangent["momx"], 0]
    return cut, journal


def compare(reference, ingress, cut, journal):
    """Match the live slide to its native player slot and ordered relinks."""
    pin = read(carry.FIXTURE)["continuous_capture"]["logs"]["trace"]["sha256"]
    display = ingress["epoch"]
    grounded = display == IMPACT
    require(display in DISPLAYS and display == cut["epoch"] and digest(reference.read_bytes()) == pin,
            "Late slide comparison needs its pinned native display")
    rows = next(rows for frame, rows in ancestry.trace_blocks(reference, display) if frame == display)
    before, after = ingress["thinkers"]["1"]["state"], cut["thinkers"]["1"]["state"]
    for point, actor in (("tick-before", before), ("callback-before", journal["initial"]), ("callback-after", after)):
        require(carry.native_motion(rows, point) == tuple(actor[key] for key in carry.MOTION),
                f"Late slide motion differs at {point}")
    observed = actor_trace.actor(rows, "callback-after", 1)
    if grounded:
        # The grounded slide publishes before the separately carried weapon timer.
        require(observed["tics"] == before["tics"] - 1, "Native impact slide changed actor timer branch")
        observed["tics"] = before["tics"]
    require(all(encode(after[key]) == encode(value) for key, value in observed.items()),
            "Late slide actor fields, interpolation or links differ")
    native = import_module("step4a.state.verify_native_state")
    expected = native.oracle.numeric("PLAYER", native.oracle.one(rows, "FS_PLAYER", "tick-after"))
    cheats, jumps, height, angle, pitch, *powers = carry.one(rows, "TT_PLAYER", "tick-after")
    expected.update(cheats=cheats, jump_tics=jumps, prev_viewz=height, prev_viewangle=angle, prev_viewpitch=pitch, powers=powers)
    if grounded:
        from runtime.combat_discharge_player_stock import PSPRITE_FIELDS

        expected.update({key: ingress["player"][key] for key in PSPRITE_FIELDS})
    require(all(cut["player"][key] == value for key, value in expected.items()), "Late slide player or camera differs")
    native.compare_demo(cut, rows, "tick-after", display)
    native.compare_view(cut, rows)

    start, stop = actor_trace.callback_bounds(rows, 1)
    tags = {"TT_MOVE", "TT_THING", "TT_CELL", "TT_LINE", "TT_EVENT"}
    seen = [row for row in rows[start + 1:stop] if row[0] in tags]
    queries = [["TT_EVENT", "P_XYMovement"]]
    trials = journal["trials"]
    require([trial["phase"] for trial in trials] == ["sweep", "approach", "tangent"]
            and [trial["ok"] for trial in trials] == [False, True, True]
            and (journal["winning_line"], journal["fraction"]) == (LINE, 21498 if grounded else 65093),
            "Late slide requires the native blocked sweep and two accepted relinks")
    blocked = journal["blocked"]
    aperture = [[ingress["sectors"][key][field] for field in ("floorheight", "ceilingheight")] for key in ("55", "34")]
    require(encode(blocked["aperture"]) == encode(aperture) and blocked["blocker"] == LINE
            and blocked["validcount"] == ingress["validcount"] + 1
            and blocked["scratch"]["floorline"] == LINE and trials[0]["contacts"] == [LINE]
            and trials[0]["reason"] == "step up", "Late slide token differs from its carried aperture")
    for trial in trials:
        accepted = int(trial["ok"])
        line_cell, = trial["line_cells"]
        thing_cell, = trial["thing_cells"]
        thing, = trial["things"]
        queries.extend((["TT_MOVE", "before", 1, 0, trial["x"], trial["y"], 1],
                        ["TT_EVENT", "P_CheckPosition"], ["TT_EVENT", "R_PointInSubsector"],
                        ["TT_CELL", "thing", *thing_cell], ["TT_THING", thing],
                        ["TT_CELL", "line", *line_cell], *[["TT_LINE", who] for who in trial["lines"]]))
        if accepted:
            queries.extend((["TT_EVENT", "R_PointInSubsector"], ["TT_CELL", "line", *line_cell],
                            *([["TT_EVENT", "PIT_GetSectors"]] * len(trial["relink_line_ids"]))))
        queries.append(["TT_MOVE", "after", accepted, *(trial[key] for key in carry.HEIGHTS), -accepted, int(trial["floatok"])])
        if not accepted:
            queries.extend(["TT_CELL", "line", *cell] for ray in journal["rays"] for cell in ray["cells"])
    if grounded:
        require(carry.one(rows[start + 1:stop], "N4_FRICTION", "legacy-stored") ==
                (after["x"], after["y"], *journal["pre_friction_momentum"], after["friction"], cut["validcount"]),
                "Impact slide friction differs from the grounded source path")
    else:
        queries.append(["TT_EVENT", "P_ZMovement"])
    require(seen == [list(map(str, row)) for row in queries], "Late slide ordered native queries, relinks or Z callback differ")
    first, last = journal["relinks"]
    require(first["after"] == last["before"] and first["relink_validcount"] + 1 == last["position_validcount"],
            "Late tangent did not consume the approach relink")
    stamps_before = carry.one(rows, "LF_STAMPS", "tick-before")
    stamps_after = carry.one(rows, "LF_STAMPS", "actor1-after")
    require(stamps_before == (ingress["validcount"], *ingress["line_stamps"])
            and stamps_after == (cut["validcount"], *cut["line_stamps"]), "Late slide validity epochs or line stamps differ")
    require(tuple(cut["scratch"]["map"][key] for key in native.MAP_FIELDS) == carry.one(rows, "LF_MAP", "actor1-after"),
            "Late slide map scratch differs")
    return {"trace_sha256": pin, "exact_ordered_callback_rows": len(queries), "accepted_relinks": 2,
            "line_stamp_writes": [index for index, (a, b) in enumerate(zip(stamps_before[1:], stamps_after[1:], strict=True)) if a != b],
            "validcount_delta": stamps_after[0] - stamps_before[0]}


def controls(study, ingress, prefix_cut, emitted, program, fraction, reference_cut, reference_journal):
    """Reject a stale live aperture and detect a changed fraction terminal."""
    args = (study, ingress, prefix_cut, emitted, program, fraction)
    resume = Trials.resume

    def stale(trials, blocked):
        floor, ceiling = trials.terrain.sectors[55]
        trials.terrain.sectors[55] = (floor - UNIT, ceiling)
        trials.cut["sectors"]["55"]["floorheight"] = floor - UNIT
        return resume(trials, blocked)

    with patch.object(Trials, "resume", stale):
        try:
            wall.calls_for(*args, program.cpu, evaluate_step=evaluate)
        except ValueError as error:
            require(str(error) == "Stale late slide sweep or step aperture", "Late slide control failed at the wrong guard")
        else:
            raise ValueError("Late slide resumed after its opening changed")

    def changed(role, words):
        terminal = program.cpu(role, words)
        if role == "ray_fractions":
            for seat in range(wall.division.BATCH):
                if words[f"{seat}_numerator"]:
                    terminal[f"{seat}_fraction0"] += 1
        return terminal

    cut, journal, _ = wall.calls_for(*args, changed, evaluate_step=evaluate)
    require(cut != reference_cut and journal["fraction"] == reference_journal["fraction"] + 1,
            "Changed late slide fraction did not reach its next move")
    return {"stale_aperture": "rejected", "physical_fraction_plus_one_changes_endpoint": True}
