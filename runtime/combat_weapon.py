"""Stock-layout shotgun psprite transitions; discharge remains a requested service.

This stage runs at P_MovePsprites, before the player's mobj thinker. It does not
advance movement, pellets, puffs, noise propagation, or the rest of the ticker.
Shells and extra light are explicit inputs because the current carry omits them.
"""

import argparse
import gzip
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import re
import sys
import tarfile

from runtime import stock_launcher
from runtime.build_forward_turn import require


STAGES = ("entry", "select", "pack", "terminal")
INPUTS = ("buttons", "readyweapon", "pendingweapon", "health", "shells", "extralight", "attackdown",
          "weapon_state", "weapon_tics", "flash_state_plus_1", "flash_tics", "actor_state", "actor_tics")
OUTPUTS = ("fault", "attackdown", "weapon_state", "weapon_tics", "flash_state_plus_1", "flash_tics",
           "actor_state", "actor_tics", "shells", "extralight", "noise_alert", "discharge", "ready_bob")
PS_FIELDS = ("buttons", "readyweapon", "pendingweapon", "attackdown", "weapon_state", "weapon_tics",
             "weapon_x", "weapon_y", "flash_state", "flash_tics", "flash_x", "flash_y")
PLAYER_FIELDS = ("shells", "extralight", "state", "tics", "x", "y", "z", "height", "angle", "rndindex",
                 "prndindex", "validcount", "momx", "momy", "health")
WEAPON_CARRY = ("attackdown", "weapon_state", "weapon_tics", "flash_state_plus_1", "flash_tics", "shells", "extralight")
SOURCE_SHA256 = "10969fb3796eab6c440388904853ea184ebf4871a45fda9ce42c0054652ca0d2"
ACTOR_STATIC_TICS = 255  # F16 Requests packets carry byte limbs.


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def source_states(source):
    require(digest(source) == SOURCE_SHA256, "Shotgun stage requires the pinned PrBoom+ source")
    with tarfile.open(source) as archive:
        def read(name):
            member, = (item for item in archive if item.name.endswith(f"/prboom2/src/{name}"))
            return archive.extractfile(member).read().decode("latin1")

        header, info = read("info.h"), read("info.c")
    names = re.findall(r"^\s*(S_\w+)\s*[,\n]", header, re.M)
    pattern = r"\{SPR_\w+,\s*-?\d+,\s*(-?\d+),\s*(\w+),\s*(S_\w+),[^}]+\},\s*// (S_\w+)"
    rows = {name: {"id": names.index(name), "tics": int(tics), "action": action, "next": following}
            for tics, action, following, name in re.findall(pattern, info) if name in names}
    wanted = ("S_SGUN", "S_SGUN1", "S_SGUN2", "S_SGUNFLASH1", "S_SGUNFLASH2", "S_LIGHTDONE", "S_NULL",
              "S_PLAY", "S_PLAY_RUN1", "S_PLAY_RUN2", "S_PLAY_RUN3", "S_PLAY_RUN4", "S_PLAY_ATK1", "S_PLAY_ATK2",
              "S_PLAY_PAIN", "S_PLAY_PAIN2")
    result = {name: rows[name] for name in wanted}
    for name, tics, action in (("S_SGUN", 1, "A_WeaponReady"), ("S_SGUN1", 3, "NULL"),
                               ("S_SGUN2", 7, "A_FireShotgun"), ("S_SGUNFLASH1", 4, "A_Light1"),
                               ("S_SGUNFLASH2", 3, "A_Light2"), ("S_LIGHTDONE", 0, "A_Light0"),
                               ("S_PLAY", -1, "NULL"), ("S_PLAY_ATK1", 12, "NULL"), ("S_PLAY_ATK2", 6, "NULL")):
        require((rows[name]["tics"], rows[name]["action"]) == (tics, action), f"Changed source state {name}")
    require(all(rows[name]["next"] == following for name, following in
                (("S_SGUN1", "S_SGUN2"), ("S_SGUNFLASH1", "S_SGUNFLASH2"),
                 ("S_SGUNFLASH2", "S_LIGHTDONE"), ("S_LIGHTDONE", "S_NULL"))), "Changed shotgun state chain")
    return result


class WeaponGraph:
    def __init__(self, study):
        from stock_draw.qualify import bind_sources

        study = Path(study).resolve(strict=True)
        bind_sources(study)
        self.port = import_module("plane_requests")
        expected = study.parent / "opaque3a/final/planes/plane_requests.py"
        require(Path(self.port.__file__).resolve() == expected, "Wrong stock Requests compiler")
        self.source = study.parent.parent / "frame1000-live-frame/compile/pins/prboom-plus-source.tgz"
        self.states = source_states(self.source)
        self.circuit = self.build()

    def build(self):
        c = self.port.Requests()
        for phase, following in zip(STAGES, STAGES[1:]):
            c.route(phase, following)
        c.route("terminal", "terminal")
        state = self.states

        def identify(field, value, out):
            c.step("entry", {field: 1}, value, {out: 1})
            c.step("entry", {field: 1}, value + 1, {out: -1})

        def bound(terms, lo, hi, gate):
            c.step("select", {key: -value for key, value in terms.items()}, 1 - lo, {"fault": 1}, selected=gate)
            c.step("select", terms, hi + 1, {"fault": 1}, selected=gate)

        ready, windup, cooldown = (state[name] for name in ("S_SGUN", "S_SGUN1", "S_SGUN2"))
        flash1, flash2 = (state[name] for name in ("S_SGUNFLASH1", "S_SGUNFLASH2"))
        stand, atk1, atk2 = (state[name] for name in ("S_PLAY", "S_PLAY_ATK1", "S_PLAY_ATK2"))
        for field, lo, hi in (("buttons", 0, 1), ("readyweapon", 2, 2), ("pendingweapon", 10, 10),
                              ("health", 1, 100), ("extralight", 0, 2), ("attackdown", 0, 1),
                              ("weapon_tics", 1, cooldown["tics"]), ("flash_tics", 0, flash1["tics"] - 1),
                              ("actor_state", stand["id"], state["S_PLAY_PAIN2"]["id"]),
                              ("actor_tics", 1, ACTOR_STATIC_TICS)):
            c.invariant("entry", {field: 1}, lo, hi, failure="entry_fault")
        for name, row in (("ready", ready), ("windup", windup), ("cooldown", cooldown)):
            identify("weapon_state", row["id"], name)
        for name, row in (("flash1", flash1), ("flash2", flash2)):
            identify("flash_state_plus_1", row["id"] + 1, name)
        for name, row in (("stand", stand), ("atk1", atk1), ("atk2", atk2)):
            identify("actor_state", row["id"], name)
        identify("weapon_tics", 1, "one_tic")
        identify("flash_tics", 1, "one_flash_tic")
        c.linear("select", {"entry_fault": 1, "ready": -1, "windup": -1, "cooldown": -1}, {"fault": 1}, 1)
        bound({"actor_tics": 1}, ACTOR_STATIC_TICS, ACTOR_STATIC_TICS, "stand")
        c.step("select", {"actor_tics": 1, "stand": -ACTOR_STATIC_TICS,
                          "atk1": 4 - atk1["tics"], "atk2": 4 - atk2["tics"]}, 5, {"fault": 1})
        bound({"weapon_tics": 1}, 1, ready["tics"], "ready")
        bound({"weapon_tics": 1}, 1, windup["tics"], "windup")
        bound({"weapon_tics": 1}, 2, cooldown["tics"], "cooldown")
        c.step("select", {"actor_state": 1}, state["S_PLAY_RUN4"]["id"] + 1, {"fault": 1}, selected="ready")
        bound({"actor_state": 1}, atk1["id"], atk1["id"], "windup")
        for gate, attack in (("ready", 0), ("windup", 1), ("cooldown", 1)):
            bound({"attackdown": 1}, attack, attack, gate)
        for gate in ("ready", "windup"):
            c.step("select", {"flash_state_plus_1": 1, "flash_tics": 1, "extralight": 1}, 1, {"fault": 1}, selected=gate)
            c.step("select", {"shells": -1}, 0, {"fault": 1}, selected=gate)
        c.step("select", {"flash1": -1, "flash2": -1}, 0, {"fault": 1}, selected="cooldown")
        c.step("select", {"flash_tics": -1}, 0, {"fault": 1}, selected="cooldown")
        # S_SGUN2 starts at seven tics. Its two three-tic flash stages begin
        # at weapon tics seven and four respectively.
        for gate, difference, light in (("flash1", cooldown["tics"] - flash1["tics"] + 1, 1),
                                        ("flash2", cooldown["tics"] - flash1["tics"] + 1 - flash2["tics"], 2)):
            bound({"weapon_tics": 1, "flash_tics": -1}, difference, difference, gate)
            bound({"extralight": 1}, light, light, gate)
            c.step("select", {"cooldown": 1, gate: 1}, 2, {gate + "_active": 1})
        c.step("select", {"cooldown": 1, "flash1": 1, "one_flash_tic": 1}, 3, {"flash_advance": 1})
        c.step("select", {"cooldown": 1, "flash2": 1, "one_flash_tic": 1}, 3, {"flash_end": 1})
        # Keep invalid inputs representable as a fault packet even when a
        # countdown, shell subtraction, or ready latch would overflow a byte.
        c.step("select", {"windup": 256, "cooldown": 256, "weapon_tics": 1}, 257, {"tick_weapon": 1})
        c.step("select", {"cooldown": 256, "flash_tics": 1}, 257, {"tick_flash": 1})
        c.step("select", {"ready": 256, "one_tic": 256, "buttons": 1, "attackdown": -256}, 513, {"trigger": 1})
        c.step("select", {"ready": 1, "buttons": -1}, 1, {"idle": 1})
        c.step("select", {"windup": 256, "one_tic": 256, "shells": 1}, 513, {"fire": 1})
        c.linear("select", {"cooldown": 1}, {"cooldown_pack": 1})
        c.linear("pack", {"attackdown": 1, "trigger": 1}, {"attackdown_out": 1})
        c.linear("pack", {"weapon_state": 1, "trigger": windup["id"] - ready["id"],
                          "fire": cooldown["id"] - windup["id"]}, {"weapon_state_out": 1})
        c.linear("pack", {"weapon_tics": 1, "tick_weapon": -1,
                          "trigger": windup["tics"] - 1, "fire": cooldown["tics"]}, {"weapon_tics_out": 1})
        c.linear("pack", {"flash_state_plus_1": 1}, {"flash_state_plus_1_out": 1}, when="cooldown_pack")
        c.linear("pack", {"fire": flash1["id"] + 1,
                          "flash_advance": flash2["id"] - flash1["id"],
                          "flash_end": -flash2["id"] - 1}, {"flash_state_plus_1_out": 1})
        # The flash is entered by the weapon callback and decremented again in
        # the same P_MovePsprites pass, after the weapon slot.
        c.linear("pack", {"flash_tics": 1}, {"flash_tics_out": 1}, when="cooldown_pack")
        c.linear("pack", {"tick_flash": -1, "fire": flash1["tics"] - 1,
                          "flash_advance": flash2["tics"]}, {"flash_tics_out": 1})
        c.linear("pack", {"actor_state": 1}, {"actor_state_out": 1})
        for gate, row in (("trigger", atk1), ("fire", atk2)):
            c.linear("pack", {"actor_state": -1}, {"actor_state_out": 1}, row["id"], when=gate)
        c.linear("pack", {"actor_tics": 1}, {"actor_tics_out": 1})
        for gate, name in (("trigger", "S_PLAY_ATK1"), ("fire", "S_PLAY_ATK2")):
            c.linear("pack", {"actor_tics": -1}, {"actor_tics_out": 1}, state[name]["tics"], when=gate)
        c.linear("pack", {"shells": 1, "fire": -1}, {"shells_out": 1})
        c.linear("pack", {"fire": 1, "flash1_active": 1, "flash2_active": 2,
                          "flash_advance": 1, "flash_end": -2}, {"extralight_out": 1})
        for out, gate in (("noise_alert", "trigger"), ("discharge", "fire"), ("ready_bob", "idle")):
            c.linear("pack", {gate: 1}, {out + "_out": 1})
        self.output_lanes = tuple("fault" if name == "fault" else name + "_out" for name in OUTPUTS)
        c.seal(STAGES, INPUTS, self.output_lanes)
        return c

    def abi(self):
        c, p = self.circuit, self.port
        return {"schema": "doom-shotgun-weapon-stock-v1", "runtime": stock_launcher.RUNTIME,
                "source_sha256": SOURCE_SHA256, "width": p.stock.WIDTH, "ffn_capacity": p.stock.FFN,
                "ffn_rows": len(c.rows), "row_sha256": p.row_fingerprint(c), "phase_ids": c.actions,
                "routes": c.next, "draft_count": len(c.actions), "entry_action": c.actions["entry"],
                "terminal_action": c.actions["terminal"], "entry_fields": INPUTS,
                "entry_lanes": [c.lane(k)[0] for k in INPUTS], "anchor_lanes": [0, 1],
                "anchor_values": [p.stock.FEEDBACK, 3 * p.stock.FEEDBACK], "raw_gain": p.STATE_GAIN,
                "actor_tics_sentinel": {"logical": -1, "byte": ACTOR_STATIC_TICS},
                "positions": len(STAGES), "score_lanes": list(range(p.stock.SCORE, p.stock.SCORE + 7)),
                "request": {"group": 3, "gain": 256, "action": c.actions["terminal"],
                            "channels": list(range(len(OUTPUTS))), "tag_channel": len(OUTPUTS), "tag": 1,
                            "fields": [(name, 1) for name in OUTPUTS]}}

    def weights(self):
        """Use the existing stock split writer with this stage's physical ABI."""
        return self.port.packet_weights(self.circuit, self.abi(), self.output_lanes)

    def encode_operands(self, inputs):
        require(set(inputs) == set(INPUTS) and all(type(v) is int and 0 <= v <= 255
                for key, v in inputs.items() if key != "actor_tics")
                and type(inputs["actor_tics"]) is int and -1 <= inputs["actor_tics"] < ACTOR_STATIC_TICS,
                "Weapon inputs must contain the declared byte fields")
        return inputs | {"actor_tics": ACTOR_STATIC_TICS} if inputs["actor_tics"] == -1 else inputs

    def encode_feedback(self, inputs):
        return self.port.encode_feedback(self.abi(), self.encode_operands(inputs))

    def packet(self, inputs, *, reverse=False, full=True):
        return self.port.evaluate_packet(self.circuit, STAGES, self.output_lanes,
                                         self.encode_operands(inputs), reverse, full=full)

    def decode(self, packet):
        import numpy as np

        require(packet.shape == (self.port.stock.HEAD,) and packet.dtype == np.dtype("<f2")
                and packet[len(OUTPUTS)] == 1 and not packet[len(OUTPUTS) + 1:].any(), "Malformed weapon terminal")
        values = packet[:len(OUTPUTS)].astype(np.float32) * 256
        require(np.all((0 <= values) & (values <= 255) & (values == np.floor(values))), "Non-byte weapon terminal")
        result = dict(zip(OUTPUTS, map(int, values), strict=True))
        require(result["fault"] == 0, "Weapon input is outside the admitted shotgun branch")
        if result["actor_tics"] == ACTOR_STATIC_TICS:
            result["actor_tics"] = -1
        return result

    def events(self, result):
        ready, windup, fire, flash = (self.states[name]["id"] for name in ("S_SGUN", "S_SGUN1", "S_SGUN2", "S_SGUNFLASH1"))

        def entry(slot, state):
            return ["B4_PSPRITE_ENTRY", 1, slot, state]

        def action(slot, state):
            return ["B4_PSPRITE_ACTION", 1, slot, state]

        if result["noise_alert"]:
            return [entry(0, ready), action(0, ready), entry(0, windup)]
        if result["discharge"]:
            return [entry(0, fire), action(0, fire), entry(1, flash), action(1, flash)]
        flash2 = self.states["S_SGUNFLASH2"]
        if result["flash_state_plus_1"] == flash2["id"] + 1 and result["flash_tics"] == flash2["tics"]:
            return [entry(1, flash2["id"]), action(1, flash2["id"])]
        if result["weapon_state"] == fire and result["weapon_tics"] == 1:
            lightdone, null = (self.states[name]["id"] for name in ("S_LIGHTDONE", "S_NULL"))
            return [entry(1, lightdone), action(1, lightdone), entry(1, null)]
        return [entry(0, ready), action(0, ready)] if result["ready_bob"] else []


def operands(player, actor, buttons, *, shells, extralight):
    return {"buttons": buttons, **{key: player[key] for key in
            ("readyweapon", "pendingweapon", "health", "attackdown", "weapon_state", "weapon_tics", "flash_tics")},
            "flash_state_plus_1": player["flash_state"] + 1, "shells": shells, "extralight": extralight,
            "actor_state": actor["state"], "actor_tics": actor["tics"]}


def carried_operands(carry, command, *, shells, extralight):
    require(len(command) == 4 and carry["player"]["id"] == 1, "Expected one live short command and player 1")
    return operands(carry["player"], carry["thinkers"]["1"]["state"], command[3], shells=shells, extralight=extralight)


def native_rows(directory):
    manifest = json.loads((directory / "native-build.json").read_bytes())
    require(manifest["pinned_sha256"]["prboom-plus-source.tgz"] == SOURCE_SHA256, "Native source differs")
    path = directory / "trace.native.log.gz"
    require(digest(path) == manifest["trace_sha256"], "Native shotgun trace changed")
    return trace_rows(path, range(1021, 1025)), manifest["trace_sha256"]


def trace_rows(path, tics):
    rows, tic = {}, None
    with gzip.open(path, "rt", encoding="latin1") as stream:
        for line in stream:
            row = line.split()
            if row and row[0] == "N4_TIC":
                tic = int(row[1])
            if tic in tics and row and row[0] in {"N4_TAIL_PSPRITES", "FP_PLAYER", "FS_CMD", "B4_PSPRITE_ENTRY", "B4_PSPRITE_ACTION"}:
                rows.setdefault(tic, []).append(row)
    return rows


def native_observation(current, cut):
    def observed(tag, fields):
        row, = (r[2:] for r in current if r[:2] == [tag, cut])
        return dict(zip(fields, map(int, row), strict=True))

    return observed("N4_TAIL_PSPRITES", PS_FIELDS), observed("FP_PLAYER", PLAYER_FIELDS)


def compare_native(graph, current, raw, tic):
    pre, actor0 = native_observation(current, "before")
    post, actor1 = native_observation(current, "after")
    command, = (list(map(int, row[1:])) for row in current if row[0] == "FS_CMD")
    require(command[3] == pre["buttons"], f"Native weapon commands disagree at tic {tic}")
    expected_inputs = operands(pre | {"health": actor0["health"]}, actor0, command[3],
                               shells=actor0["shells"], extralight=actor0["extralight"])
    require(raw == expected_inputs, f"Weapon input differs from the native cut at tic {tic}")
    a, b = graph.packet(raw), graph.packet(raw, reverse=True)
    require(a.tobytes() == b.tobytes(), "Weapon F16 terminal depends on FFN accumulation order")
    result = graph.decode(a)
    expected = {key: post[key] for key in ("attackdown", "weapon_state", "weapon_tics", "flash_tics")}
    expected |= {"flash_state_plus_1": post["flash_state"] + 1, "actor_state": actor1["state"],
                 "actor_tics": actor1["tics"], "shells": actor1["shells"], "extralight": actor1["extralight"]}
    events = [[r[0], *map(int, r[1:])] for r in current if r[0].startswith("B4_PSPRITE_")]
    ready, windup, fire = (graph.states[name]["id"] for name in ("S_SGUN", "S_SGUN1", "S_SGUN2"))
    expected["noise_alert"] = int(["B4_PSPRITE_ENTRY", 1, 0, windup] in events)
    expected["discharge"] = int(["B4_PSPRITE_ACTION", 1, 0, fire] in events)
    expected["ready_bob"] = int(["B4_PSPRITE_ACTION", 1, 0, ready] in events and not expected["noise_alert"])
    require(result == expected | {"fault": 0}, f"Native weapon transition differs at tic {tic}")
    require(graph.events(result) == events, f"Native ordered psprite callbacks differ at tic {tic}")
    if not expected["ready_bob"]:
        require(all(pre[key] == post[key] for key in ("weapon_x", "weapon_y", "flash_x", "flash_y")),
                f"Admitted attack unexpectedly changed psprite origin at tic {tic}")
    return {"tic": tic, "output": result, "packet_sha256": sha256(a.tobytes()).hexdigest(), "ordered_events": events}


def compare_diagnostic(graph, trace, trace_sha, entry, ticker_inputs):
    """Compare a typed imp-route diagnostic and carry only weapon-owned state."""
    first, last = 1140, 1149
    require(digest(trace) == trace_sha, "Imp-route native trace changed")
    require(len(ticker_inputs) == last - first and entry["buttons"] == 1,
            "Expected one typed trigger and nine typed ticker cuts")
    rows = trace_rows(trace, range(first - 1, last + 1))
    previous = None
    frames = []
    for tic, external in enumerate((None, *ticker_inputs), first):
        raw = entry
        if external is not None:
            require(set(external) == {"actor_state", "actor_tics", "health"}, "Unexpected external ticker fields")
            raw = entry | {key: previous[key] for key in WEAPON_CARRY} | external | {"buttons": 0}
        frame = compare_native(graph, rows[tic], raw, tic)
        frames.append(frame | {"operands": raw, "external": external})
        previous = frame["output"]
    control = entry | {"buttons": 0}
    idle = compare_native(graph, rows[first - 1], control, first - 1)
    return frames, idle | {"operands": control, "external": None}


def qualify(graph, carry, directory):
    rows, pin = native_rows(directory)
    frames, last = [], None
    for tic in range(1021, 1025):
        current = rows[tic]
        pre, actor0 = native_observation(current, "before")
        require(pre["buttons"] == int(tic == 1021), "Native command differs from the one-trigger branch")
        if tic == 1021:
            raw = carried_operands(carry, bytes((0, 0, 0, pre["buttons"])), shells=actor0["shells"], extralight=actor0["extralight"])
        else:
            # Reuse the circuit's previous terminal, never the native psprite
            # output, to form the next weapon input. The thinker owns actor tics.
            raw = operands(pre | {"health": actor0["health"]}, actor0, pre["buttons"],
                           shells=last["shells"], extralight=last["extralight"])
            for name in ("attackdown", "weapon_state", "weapon_tics", "flash_tics"):
                raw[name] = last[name]
            raw["flash_state_plus_1"] = last["flash_state_plus_1"]
        frame = compare_native(graph, current, raw, tic)
        frames.append(frame)
        last = frame["output"]
    return {"native_trace_sha256": pin, "ffn_accumulation_orders": 2, "frames": frames}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--study", type=Path, required=True)
    cli.add_argument("--carry", type=Path, default=stock_launcher.ROOT / stock_launcher.CARRY)
    cli.add_argument("--native", type=Path, nargs="+", required=True)
    args = cli.parse_args()
    from stock_draw.qualify import cpu_only

    # NumPy asks Windows for interpreter/platform metadata during import.
    # Initialize it before forbidding subprocesses in the actual qualifier.
    import_module("numpy")
    sys.addaudithook(cpu_only)
    require(digest(args.carry) == stock_launcher.ANCHOR_PINS[stock_launcher.CARRY], "Expected the accepted tic-1020 carry")
    graph = WeaponGraph(args.study)
    carry = json.loads(args.carry.read_bytes())
    print(json.dumps({"abi": graph.abi(), "scope": "CPU stock-layout weapon transitions; services requested, not integrated",
                      "cases": [qualify(graph, carry, directory) for directory in args.native]}, indent=2))


if __name__ == "__main__":
    main()
