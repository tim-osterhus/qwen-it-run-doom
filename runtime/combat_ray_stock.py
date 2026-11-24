"""Qualify batched stock arithmetic for carried long-ray segment intersections."""

import argparse
from importlib import import_module
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np

from runtime import combat_carry, combat_discharge_stock as transport, combat_discharge_world as world
from runtime import stock_launcher
from runtime.combat_hitscan import limbs, word
from runtime.stock_session import digest, encode, read, require
from stock_draw.qualify import bind_sources


BATCH = 4
STAGES = ("entry", "product_floor", "product_carry", "combine", "word_floor", "word_carry",
          "carry1", "carry2", "carry3", "pack", "side", "cross", "terminal")
WIDTHS = {"dx": 4, "dy": 4, "tx": 3, "ty": 3, "ax": 3, "ay": 3, "bx": 3, "by": 3,
          "lx": 4, "ly": 4, "sx": 3, "sy": 3, "ny": 3}
DELTAS = ("ax", "ay", "bx", "by")
WORDS = {"a": ("ay", "tx", "ax", "ty", -1), "b": ("by", "tx", "bx", "ty", -1),
         "den": ("sy", "dx", "sx", "dy", -1), "num": ("ax", "ly", "ny", "lx", 1)}
DETERMINANTS = ("den", "num")
UNIT = 1 << 16
WAVE = 8


def field(slot, name):
    return f"{slot}_{name}"


def digit_name(base, i):
    return f"{base}{i}"


def slot_inputs(slot):
    return tuple(field(slot, digit_name(name, i)) for name, size in WIDTHS.items() for i in range(size)) + tuple(
        field(slot, f"{name}_lo") for name in DELTAS)


def slot_outputs(slot):
    return tuple(field(slot, name) for name in ("side_a", "side_b", "crosses")) + tuple(
        field(slot, digit_name(name, i)) for name in DETERMINANTS for i in range(4))


INPUTS = tuple(name for slot in range(BATCH) for name in slot_inputs(slot))
OUTPUTS = tuple(name for slot in range(BATCH) for name in slot_outputs(slot))


def operands(slot, ray, segment, *, short_sides_checked=False):
    x, y, dx, dy = ray
    ax, ay, bx, by = segment
    lx, ly = bx - ax, by - ay
    deltas = (ax - x, ay - y, bx - x, by - y)
    require(max(abs(dx), abs(dy)) > 16 * UNIT or short_sides_checked,
            "Stock segment service requires a long ray or separate short-ray side checks")
    require(all(-(1 << 31) <= value < 1 << 31 for value in (dx, dy, lx, ly, -deltas[1], *deltas)),
            "Stock segment service requires signed 32-bit ray and segment deltas")
    values = (dx, dy, dx >> 8, dy >> 8, *(value >> 8 for value in deltas),
              lx, ly, lx >> 8, ly >> 8, -deltas[1] >> 8)
    result = {}
    for (name, size), value in zip(WIDTHS.items(), values, strict=True):
        result.update(limbs(field(slot, name), value, size, signed=True))
    result.update({field(slot, f"{name}_lo"): value & 255 for name, value in zip(DELTAS, deltas, strict=True)})
    return result


def scalar(combat, ray, segment):
    x, y, dx, dy = ray
    ax, ay, bx, by = segment
    lx, ly = bx - ax, by - ay
    mul, signed, side = (combat[name] for name in ("fixed_mul", "signed32", "divline_side"))
    a, b = int(side(ax, ay, ray)), int(side(bx, by, ray))
    return (a, b, a ^ b, signed(mul(ly >> 8, dx) - mul(lx >> 8, dy)),
            signed(mul((ax - x) >> 8, ly) + mul((y - ay) >> 8, lx)))


def fraction(combat, fields):
    _, _, crosses, den, num = fields
    if not crosses:
        return -1
    return combat["fixed_div"](num, den) if den else 0


class RayGraph:
    stages = STAGES

    def __init__(self, study):
        study = study.resolve(strict=True)
        bind_sources(study)
        self.port = import_module("plane_requests")
        require(Path(self.port.__file__).resolve() == study.parent / "opaque3a/final/planes/plane_requests.py",
                "Wrong stock Requests compiler")
        self.combat = world.load_combat(study)
        circuit = self.port.Requests()
        for stage in STAGES:
            circuit.phase(stage)
        for start, next_stage in zip(STAGES, (*STAGES[1:], STAGES[-1]), strict=True):
            circuit.route(start, next_stage)
        for slot in range(BATCH):
            self.words(circuit, slot)
            self.sides(circuit, slot)
        circuit.seal(STAGES, INPUTS, OUTPUTS)
        self.circuit = circuit
        self.row_sha = self.port.row_fingerprint(circuit)

    def words(self, c, slot):
        prefix = f"{slot}_"
        floor = self.port.floor_power_two
        for kind, (left, right, other_left, other_right, sign) in WORDS.items():
            stem = f"{prefix}{kind}_"
            joined = stem + "joined"
            terms = [{}, {}, {}, {}]
            for index, (a, b, coeff) in enumerate(((left, right, 1), (other_left, other_right, sign))):
                diagonal = f"{stem}product{index}_"
                for i in range(WIDTHS[a]):
                    for j in range(WIDTHS[b]):
                        c.multiply_bytes("entry", digit_name(prefix + a, i), digit_name(prefix + b, j),
                                         digit_name(diagonal, i + j))
                for k in range(2):
                    name = f"{diagonal}q{k}"
                    floor(c, "product_floor", {digit_name(diagonal, k): 1}, 256, name + "_bias")
                    c.linear("product_carry", {name + "_bias": 1}, {name: 1}, -self.port.BIAS)
                q0, q1 = f"{diagonal}q0", f"{diagonal}q1"
                # The low half of each product is truncated before the products
                # are combined. Carry the low diagonal into its successor first.
                terms[0][q1] = coeff
                c.step("combine", {digit_name(diagonal, 1): 1, q1: -256, q0: 1}, 256, {joined + "0": coeff})
                for k in range(WIDTHS[a] + WIDTHS[b] - 3):
                    terms[k][digit_name(diagonal, k + 2)] = coeff

            size = 4 if kind in DETERMINANTS else 3
            for k in range(size):
                name, wide = digit_name(joined, k), f"{stem}wide{k}"
                c.linear("combine", terms[k], {name: 1})
                floor(c, "word_floor", {name: 1}, 256, wide + "_bias")
                c.linear("word_carry", {wide + "_bias": 1}, {wide: 1}, -self.port.BIAS)
                packing = {name: 1, wide: -256}
                if k:
                    packing[f"{stem}wide{k-1}"] = 1
                    if k > 1:
                        packing[f"{stem}extra{k-1}"] = 1
                    extra = f"{stem}extra{k}"
                    # Each coordinate contributes at most four byte products per diagonal.
                    c.quotient(f"carry{k}", packing, extra, 256, -2048, 2303)
                    packing[extra] = -256
                if kind in DETERMINANTS:
                    c.linear("pack", packing, {digit_name(prefix + kind, k): 1})
            if kind not in DETERMINANTS:
                c.step("pack", {f"{stem}wide2": 1, f"{stem}extra2": 1}, 0, {stem + "ge": 1})

    @staticmethod
    def sides(c, slot):
        prefix = f"{slot}_"
        for key in ("dx", "dy", *DELTAS):
            name = prefix + key
            highest = digit_name(name, WIDTHS[key] - 1)
            lower = {digit_name(name, i): 1 for i in range(WIDTHS[key] - 1)}
            if key in DELTAS:
                lower[name + "_lo"] = 1
            c.step("entry", {highest: -1}, 1, {name + "_neg": 1})
            c.step("entry", lower | {highest: 1024}, 1, {name + "_pos": 1})
        dxn, dxp, dyn, dyp = (prefix + key for key in ("dx_neg", "dx_pos", "dy_neg", "dy_pos"))
        for label in ("a", "b"):
            negleft, negright = (prefix + label + suffix for suffix in ("_negleft", "_negright"))
            for coord, axis, dest in (("y", dxn, negleft), ("x", dyn, negright)):
                signs = {prefix + label + coord + "_neg": 1, axis: 1}
                c.step("product_floor", signs, 1, {dest: 1})
                c.step("product_floor", signs, 2, {dest: -1})
            side = prefix + "side_" + label
            normal = {dxn: 8, dxp: 8, dyn: 8, dyp: 8,
                      prefix + label + "_ge": 1, negleft: 2, negright: 4}
            # Without the source's opposite-sign shortcut, products rounded to
            # zero can change a side comparison near an axis.
            for threshold, gain in ((17, 1), (18, -1), (20, 1), (22, -1), (23, 1)):
                c.step("side", normal, threshold, {side: gain})
            vertical = {dxn: -4, dxp: -4, dyn: 5, dyp: 4, prefix + label + "x_pos": 1}
            horizontal = {dxn: 5, dxp: 4, dyn: -4, dyp: -4, prefix + label + "y_pos": 1}
            for threshold, gain in ((4, 1), (5, -1), (6, 1)):
                c.step("side", vertical, threshold, {side: gain})
            for threshold, gain in ((5, 1), (6, -1)):
                c.step("side", horizontal, threshold, {side: gain})
        ab = {prefix + "side_a": 1, prefix + "side_b": 1}
        c.step("cross", ab, 1, {prefix + "crosses": 1})
        c.step("cross", ab, 2, {prefix + "crosses": -1})

    def abi(self):
        c, p = self.circuit, self.port
        return {"schema": "stock-long-ray-segment-v1", "runtime": stock_launcher.RUNTIME,
                "width": p.stock.WIDTH, "ffn_capacity": p.stock.FFN, "ffn_rows": len(c.rows),
                "row_sha256": self.row_sha, "phase_ids": c.actions, "routes": c.next,
                "draft_count": len(c.actions), "entry_action": c.actions["entry"], "terminal_action": c.actions["terminal"],
                "entry_fields": INPUTS, "entry_lanes": [c.lane(name)[0] for name in INPUTS],
                "anchor_lanes": [0, 1], "anchor_values": [p.stock.FEEDBACK, 3 * p.stock.FEEDBACK],
                "raw_gain": p.STATE_GAIN, "positions": len(STAGES), "batch": BATCH,
                "score_lanes": list(range(p.stock.SCORE, p.stock.SCORE + 7)),
                "request": {"group": 3, "gain": 256, "action": c.actions["terminal"],
                            "channels": list(range(len(OUTPUTS))), "tag_channel": len(OUTPUTS), "tag": 1,
                            "fields": [(name, 1) for name in OUTPUTS]}}

    def weights(self):
        return self.port.packet_weights(self.circuit, self.abi(), OUTPUTS)

    def inputs(self, values):
        require(set(values) <= set(INPUTS) and all(type(value) is int for value in values.values()),
                "Unexpected stock ray operands")
        return dict.fromkeys(INPUTS, 0) | values

    def encode_feedback(self, values):
        return self.port.encode_feedback(self.abi(), self.inputs(values))

    def packet(self, values, *, reverse=False, full=True):
        return self.port.evaluate_packet(self.circuit, STAGES, OUTPUTS, self.inputs(values), reverse, full=full)

    def decode(self, packet):
        tag = len(OUTPUTS)
        require(packet.shape == (self.port.stock.HEAD,) and packet.dtype == np.dtype("<f2")
                and packet[tag] == 1 and not packet[tag + 1:].any(), "Malformed stock ray terminal")
        values = packet[:tag].astype(np.float32) * 256
        require(np.all((0 <= values) & (values <= 255) & (values == np.floor(values))), "Invalid stock ray word")
        return dict(zip(OUTPUTS, map(int, values), strict=True))


def results(row, size):
    records = []
    for slot in range(size):
        bits = tuple(row[field(slot, name)] for name in ("side_a", "side_b", "crosses"))
        require(all(0 <= bit <= 1 for bit in bits) and bits[2] == bits[0] ^ bits[1], "Inconsistent stock ray sides")
        records.append(bits + tuple(word(row, field(slot, name), signed=True) for name in DETERMINANTS))
    return records


def trace_world(factory, intersect, *, order=None):
    trace = factory.trace

    class RayWorld(factory):
        def trace(self, source, angle, distance):
            segments = []

            def collect(ray, *segment):
                segments.append((ray, segment))
                return -1

            stamp_epoch, stamps = self.validcount, self.stamps.copy()
            # The shared trace is scalar. Gather its candidates, then replay
            # that same walk with the packet fractions and publish its stamps.
            with patch.dict(trace.__globals__, {"fraction": collect}):
                ray, _ = trace(self, source, angle, distance)
            self.validcount, self.stamps = stamp_epoch, stamps
            self.paths.pop()
            fractions = iter(zip(segments, intersect(ray, segments), strict=True))

            def resolve(current, *segment):
                (expected_ray, expected_segment), result = next(fractions)
                require((current, segment) == (expected_ray, expected_segment), "Ray traversal order changed on replay")
                return result

            ports = {"fraction": resolve}
            if order is not None:
                def ordered(candidates, *, key):
                    return order(ray, candidates)

                ports["sorted"] = ordered
            with patch.dict(trace.__globals__, ports):
                result = trace(self, source, angle, distance)
            require(next(fractions, None) is None, "Ray traversal omitted a segment on replay")
            return result

    return RayWorld


def discharge(pre, combat, intersect, *, order=None):
    source_discharge = combat["discharge"]

    def evaluate(state, factory):
        with patch.dict(source_discharge.__globals__, {"ShotWorld": trace_world(factory, intersect, order=order)}):
            return source_discharge(state, combat["source"])

    return world.apply_discharge(pre, combat, evaluate=evaluate)


def batches(ray, segments):
    for begin in range(0, len(segments), BATCH):
        chunk = segments[begin:begin + BATCH]
        require(all(current == ray for current, _ in chunk), "Ray batch contains a stale trace")
        yield ({key: value for slot, (_, segment) in enumerate(chunk)
                for key, value in operands(slot, ray, segment).items()}, chunk)


def expected_case(graph, pre, reference, pre_pin):
    cut, evidence = world.apply_discharge(pre, graph.combat)
    candidate = read(reference / "candidate.json")
    events = (reference / "events.json").read_bytes()
    require(candidate["pre_sha256"] == pre_pin
            and candidate["outputs_sha256"]["events"] == digest(events) and events == encode(evidence),
            "Ordered source discharge differs from the checked branch")
    return cut, evidence


def publish_case(output, result):
    output.mkdir()
    cut, evidence = result
    paths = {"combat-cut.json": cut, "combat-evidence.json": evidence}
    for name, payload in paths.items():
        (output / name).write_bytes(encode(payload))
    return {"combat_cut_sha256": digest(encode(cut)), "events_sha256": digest(encode(evidence)),
            "hit_ids": evidence["hit_ids"]}


def preflight(graph, carry, reference, output):
    output.mkdir(parents=True, exist_ok=False)
    cases, spent = {}, perf_counter()
    for label, command in combat_carry.ROUTES.items():
        pre, pre_pin = transport.load_carry(carry / label, command)
        expected = expected_case(graph, pre, reference / label, pre_pin)
        calls, terminal_rows = [], []

        def intersect(ray, segments):
            fractions = []
            for data, chunk in batches(ray, segments):
                forward = graph.packet(data)
                reverse = graph.packet(data, reverse=True)
                require(forward.tobytes() == reverse.tobytes(), f"Stock ray FFN order changed for {label}")
                fields = results(graph.decode(forward), len(chunk))
                require(fields == [scalar(graph.combat, current, segment) for current, segment in chunk],
                        f"Stock ray side or determinant differs from source for {label}")
                observed = [fraction(graph.combat, result) for result in fields]
                require(observed == [graph.combat["fraction"](current, *segment) for current, segment in chunk],
                        f"Stock ray-selected fraction differs from source for {label}")
                fractions.extend(observed)
                terminal_rows.append(forward.tobytes())
                calls.append({"ray": ray, "segments": [segment for _, segment in chunk], "operands": data,
                              "fractions": observed, "crossings": sum(record[2] for record in fields)})
            return fractions

        result = discharge(pre, graph.combat, intersect)
        require(result == expected and calls, f"Ordered stock-layout discharge differs for {label}")
        pins = publish_case(output / label, result)
        call_bytes, packets = encode(calls), b"".join(terminal_rows)
        (output / label / "ray.calls.json").write_bytes(call_bytes)
        (output / label / "ray.expected.f16.bin").write_bytes(packets)
        cases[label] = pins | {"pre_sha256": pre_pin, "batches": len(calls), "positions": len(calls) * len(STAGES),
                               "segments": sum(len(call["segments"]) for call in calls),
                               "crossings": sum(call["crossings"] for call in calls),
                               "calls_sha256": digest(call_bytes), "expected_f16_sha256": digest(packets)}
        require(cases[label]["positions"] < stock_launcher.FRAME_TARGET["positions"],
                "Stock ray preflight exceeds the whole-frame target")
    attack, yaw = (cases[label] for label in combat_carry.ROUTES)
    require(attack["pre_sha256"] != yaw["pre_sha256"] and attack["hit_ids"] != yaw["hit_ids"]
            and attack["calls_sha256"] != yaw["calls_sha256"], "Carried yaw failed to change the ray discharge")
    report = {"schema": "stock-long-ray-segment-preflight-v1", "abi": graph.abi(), "cases": cases,
              "both_full_ffn_orders_exact": True, "wall_seconds": perf_counter() - spent}
    (output / "ray.preflight.json").write_bytes(encode(report))
    return report


def physical(graph, carry, reference, output, preflight_dir):
    abi = graph.abi()
    preflight_path = preflight_dir / "ray.preflight.json"
    seal = read(preflight_path)
    require(seal["schema"] == "stock-long-ray-segment-preflight-v1" and seal["both_full_ffn_orders_exact"]
            and encode(seal["abi"]) == encode(abi), "Ray preflight used a different stock program")
    api, models = (import_module(name) for name in ("stock_dispatch", "stock_models"))
    base, shared = transport.pinned_model(api)
    library_pins = api.range_run.library_pins()
    env = api.environment()
    env.pop("QWENPU_RENDER_DEFER_LANGUAGE", None)
    output.mkdir(parents=True)
    control = output / "untouched.bus.json"
    group, abi_terminal = abi["request"]["group"], abi["terminal_action"]
    all_cases, started = {}, perf_counter()

    with TemporaryDirectory(prefix="discharge-ray-", dir=shared.parent) as temp:
        logical = Path(temp) / "ray.gguf"
        with patch.object(models, "SHARED", shared):
            shard = models.build_split(logical, graph.weights(), original=base, draft_count=abi["draft_count"])
        primary = models.resolve(logical, shard["original_monolith_sha256"])
        require(shard["verified_base_sha256"] == stock_launcher.BASE_CHECKPOINT_SHA256
                and shard["shared_sha256"] == transport.transport.SHARED_SHA
                and Path(shard["language"]["path"]).samefile(shared), "Stock ray changed pinned Bonsai language")
        (output / "split-model.json").write_bytes(encode(shard))
        exported = perf_counter()

        prefix = output / "ray"
        with api.range_run.hardware_lock(), patch.object(api, "environment", return_value=env):
            with api.bus(primary, graph.circuit, prefix, wave_size=WAVE) as engine:
                ready = perf_counter()
                terminals, consumed = [], []
                for label, command in combat_carry.ROUTES.items():
                    opening, before = engine.positions, perf_counter()
                    pre, pre_pin = transport.load_carry(carry / label, command)
                    pins = seal["cases"][label]
                    call_path = preflight_dir / label / "ray.calls.json"
                    packet_path = preflight_dir / label / "ray.expected.f16.bin"
                    packets = packet_path.read_bytes()
                    require(pre_pin == pins["pre_sha256"] and digest(call_path.read_bytes()) == pins["calls_sha256"]
                            and digest(packets) == pins["expected_f16_sha256"], f"{label} ray proof differs from preflight")
                    expected_calls = iter(read(call_path))
                    expected_packets = iter(np.frombuffer(packets, dtype="<f2").reshape(-1, api.stock.HEAD))
                    expected = expected_case(graph, pre, reference / label, pre_pin)
                    used_rows = []

                    def intersect(ray, segments):
                        batch = list(batches(ray, segments))
                        for data, chunk in batch:
                            call = next(expected_calls, None)
                            require(call is not None and list(ray) == call["ray"] and data == call["operands"]
                                    and [list(segment) for _, segment in chunk] == call["segments"],
                                    f"{label} stock ray ingress differs from the ordered preflight")
                        batch_terminals = []
                        for begin in range(0, len(batch), WAVE):
                            feedback = [graph.encode_feedback(data) for data, _ in batch[begin:begin + WAVE]]
                            for phase, successor in zip(STAGES, (*STAGES[1:], STAGES[-1]), strict=True):
                                replies = engine.wave([(phase, row, phase == STAGES[-1]) for row in feedback])
                                require(all(winner == successor and np.isfinite(row).all() for winner, row in replies),
                                        f"{label} stock ray feedback left {phase} at position {engine.positions}")
                                feedback = [row for _, row in replies]
                            batch_terminals.extend(range(engine.positions - len(feedback), engine.positions))
                        if not batch_terminals:
                            return []
                        terminals.extend(batch_terminals)
                        _, meta, values = transport.transport.retained(api, engine)
                        size = len(batch_terminals)
                        require(meta[-size:, 0].tolist() == batch_terminals and np.all(meta[-size:, 4] == abi_terminal),
                                f"{label} stock ray terminal is stale or out of order")
                        consumed.append(values[-size:].tobytes())
                        fractions = []
                        for actual, (_, chunk) in zip(values[-size:], batch, strict=True):
                            exact = np.zeros_like(actual)
                            exact[group] = next(expected_packets)
                            require(actual.tobytes() == exact.tobytes(), f"{label} stock ray F16 differs from CPU")
                            used_rows.append(actual[group].tobytes())
                            fields = results(graph.decode(actual[group]), len(chunk))
                            fractions.extend(fraction(graph.combat, result) for result in fields)
                        return fractions

                    result = discharge(pre, graph.combat, intersect)
                    require(result == expected and next(expected_calls, None) is None and next(expected_packets, None) is None
                            and engine.positions - opening == pins["positions"],
                            f"{label} stock ray publication or position ledger differs from preflight")
                    published = publish_case(output / label, result)
                    packet_bytes = b"".join(used_rows)
                    (output / label / "ray.stock.f16.bin").write_bytes(packet_bytes)
                    require(all(pins[key] == value for key, value in published.items())
                            and digest(packet_bytes) == pins["expected_f16_sha256"],
                            f"{label} stock ray publication differs from the checked world")
                    all_cases[label] = pins | {"stock_f16_sha256": digest(packet_bytes),
                                               "wall_seconds": perf_counter() - before, "first_position": opening}
                snapshot, meta, values = transport.transport.retained(api, engine)
                require(meta[:, 0].tolist() == terminals and np.all(meta[:, 4] == abi_terminal)
                        and values.tobytes() == b"".join(consumed),
                        "Stock ray snapshot does not retain the ordered terminal positions")
                positions, decode_calls = engine.positions, engine.decode_calls
            finished = perf_counter()
            with (output / "untouched.stderr.log").open("wb") as log:
                subprocess.run((api.BUS, "--reference", api.NATIVE.RUNTIME, base, control), check=True,
                               env=env, timeout=45, stdout=subprocess.DEVNULL, stderr=log,
                               creationflags=subprocess.CREATE_NO_WINDOW)

        observed, untouched = map(api.receipt, (prefix.with_suffix(".bus.json"), control))
        done = observed["complete"]
        require(positions == done["charged_positions"] == sum(case["positions"] for case in all_cases.values())
                and done["parked_text_unchanged"] and not done["deferred_language_handoff"]
                and observed["parked"]["text"] == untouched["parked"]["text"]
                and observed["handoff"] == untouched["handoff"], "Stock ray position ledger or Bonsai control differs")
        for log in (prefix.with_suffix(".stderr.log"), output / "untouched.stderr.log"):
            require(f"using device CUDA0 ({transport.GPU})".encode() in log.read_bytes(), "Stock ray missed the GTX 1080")

    (output / "ray.final.bin").write_bytes(snapshot)
    report = {"schema": "stock-long-ray-segment-physical-v1", "abi": abi, "cases": all_cases,
              "stock_execution_verified": True, "runtime": stock_launcher.RUNTIME,
              "runtime_revision": stock_launcher.REVISION, "gpu": transport.GPU, "prism_libraries": library_pins,
              "stock_bus_sha256": transport.transport.BUS_SHA,
              "base_checkpoint_sha256": stock_launcher.BASE_CHECKPOINT_SHA256,
              "shared_language_sha256": transport.transport.SHARED_SHA,
              "model_sha256": shard["original_monolith_sha256"], "primary_shard_sha256": shard["primary"]["sha256"],
              "preflight_sha256": digest(preflight_path.read_bytes()), "stock_f16_sha256": digest(values.tobytes()),
              "snapshot_sha256": digest(snapshot), "positions": positions, "decode_calls": decode_calls,
              "stock_bus_receipt_sha256": digest(prefix.with_suffix(".bus.json").read_bytes()),
              "untouched_bus_receipt_sha256": digest(control.read_bytes()),
              "untouched_bonsai_same_history": True, "export_seconds": exported - started,
              "bus_ready_seconds": ready - exported, "stock_wall_seconds": finished - ready,
              "wall_seconds": perf_counter() - started}
    (output / "ray.verified.json").write_bytes(encode(report))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "carry", "reference", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--physical-from", type=Path, help="Use the existing both-orders CPU preflight on stock Prism")
    args = parser.parse_args()
    graph = RayGraph(args.study)
    if args.physical_from is None:
        report = preflight(graph, args.carry, args.reference, args.output)
    else:
        report = physical(graph, args.carry, args.reference, args.output, args.physical_from)
    print({label: {name: case[name] for name in ("segments", "crossings", "positions", "hit_ids")}
           for label, case in report["cases"].items()})


if __name__ == "__main__":
    main()
