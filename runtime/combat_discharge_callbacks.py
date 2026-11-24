"""Stock numeric callback ports for the admitted terminal discharge tic."""


STAGES = ("entry", "publish", "terminal")
PUFF_Z = tuple(f"z{index}" for index in range(4))
LOOK_OUTPUT = ("threshold", "pursuecount", "lastlook", "target", "sound_sight", "player_sight")
LOOK_INPUT = ("target", "soundtarget", "lastlook", "bearing_high", "bearing_tail", "distance_high", "distance_tail")
PORTS = ("puff_z", "idle_look", "chase_rng")


def puff_z_kernel(stock):
    circuit = stock.Requests()
    for current, following in zip(STAGES, (*STAGES[1:], STAGES[-1]), strict=True):
        circuit.route(current, following)
    # The admitted P_ZMovement step has positive whole-unit momentum.
    # Both fractional bytes survive, including on negative fixed-point Z.
    low = {"z2": 1, "momentum": 1}
    circuit.step("entry", low, 256, {"carry": 1})
    circuit.step("entry", low | {"z3": 256}, 65536, {"wrap": 1})
    circuit.linear("publish", low | {"carry": -256}, {"z2": 1})
    circuit.linear("publish", {"z3": 1, "carry": 1, "wrap": -256}, {"z3": 1})
    circuit.seal(STAGES, (*PUFF_Z, "momentum"), PUFF_Z)
    return circuit


def look_kernel(stock):
    circuit = stock.Requests()
    for current, following in zip(STAGES, (*STAGES[1:], STAGES[-1]), strict=True):
        circuit.route(current, following)
    circuit.step("entry", {"soundtarget": 1}, 1, {"sound_sight": 1})
    # The admitted single-player scan stops before checking player 0 when lastlook is 1.
    circuit.linear("entry", {}, {"due": 1}, 1)
    circuit.step("entry", {"lastlook": 1}, 1, {"due": -1})
    circuit.step("entry", {"lastlook": 1}, 2, {"due": 1})
    circuit.step("entry", {"bearing_high": 2, "bearing_tail": 1}, 129, {"past_90": 1})
    circuit.step("entry", {"bearing_high": -1}, -191, {"before_270": 1})
    circuit.step("entry", {"distance_high": 2, "distance_tail": 1}, 129, {"beyond_64": 1})
    circuit.linear("publish", {"due": 1}, {"player_sight": 1})
    circuit.step("publish", dict.fromkeys(("due", "past_90", "before_270", "beyond_64"), 1), 4,
                 {"player_sight": -1})
    circuit.linear("publish", {"target": 1}, {"target": 1})
    circuit.linear("publish", {"soundtarget": 1, "target": -1}, {"target": 1}, when="sound_sight")
    circuit.linear("publish", {}, dict.fromkeys(("threshold", "pursuecount", "lastlook"), 1))
    circuit.seal(STAGES, LOOK_INPUT, LOOK_OUTPUT)
    return circuit


def pack_puff_z(actor):
    return dict(zip(PUFF_Z, actor["z"].to_bytes(4, "little", signed=True), strict=True)) | {
        "momentum": actor["momz"] >> 16,
    }


def pack_look(actor, soundtarget, bearing, distance):
    return {"target": actor["target"], "soundtarget": soundtarget, "lastlook": actor["lastlook"],
            "bearing_high": bearing >> 24, "bearing_tail": int(bool(bearing & 0xffffff)),
            "distance_high": distance >> 16, "distance_tail": int(bool(distance & 0xffff))}


def chase_rng(logged_rng, adapter, invoke):
    class StockChaseRng(logged_rng):
        def request(self, name):
            requested = self.source.rng_classes[name]
            banks = adapter.input_state(self.state | {"seeds": self.state["seed"]})
            draw = adapter.decode(invoke("chase_rng", banks | {"requested": requested}))
            bank = draw["effective"]
            old = self.state["seed"][bank]
            self.state["seed"][bank] = draw["seed"]
            self.state["prndindex" if bank == 48 else "rndindex"] = draw["index"]
            self.requests.append([requested, bank, draw["index"], old, draw["seed"], draw["value"]])
            self.events.append(["rng", requested])
            return draw["value"]

    return StockChaseRng
