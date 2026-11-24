"""Qualify a bounded stock FixedDiv quotient from physical ray determinants."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from runtime import combat_carry, combat_discharge_stock as transport, combat_ray_stock as geometry
from runtime import stock_launcher
from runtime.combat_hitscan import word
from runtime.stock_session import digest, encode, read, require


BATCH = 16
DOMAIN = 1 << 24
DIVIDE = tuple(f"{phase}{bit}" for bit in range(16) for phase in ("test", "subtract"))
STAGES = ("entry", "initialize", *DIVIDE, "sign", "floor", "unbias", "pack", "terminal")
INPUTS = tuple(f"{slot}_{name}" for slot in range(BATCH) for name in ("numerator", "denominator", "half", "negative"))
OUTPUTS = tuple(f"{slot}_fraction{i}" for slot in range(BATCH) for i in range(3))
CONTROLS = ((0, 1), (1, 1), (-1, 1), (1, -3), (-1, -3), (1, DOMAIN - 1),
            (DOMAIN - 2, DOMAIN - 1), (-(1 << 31), -(1 << 31)), (1, 65536), (1, 65537),
            (32768, -65535), (DOMAIN - 3, -(DOMAIN - 2)))
OUTSIDE = {"zero_denominator": (1, 0), "ratio_above_one": (3, 2), "ratio_below_minus_one": (-3, 2),
           "denominator_over_precision": (1, DOMAIN + 1), "outside_signed_word": (1 << 31, 1 << 31)}


def operands(slot, numerator, denominator):
    require(all(type(value) is int and -(1 << 31) <= value < 1 << 31 for value in (numerator, denominator)),
            "Stock fraction requires signed 32-bit determinants")
    n, d = abs(numerator), abs(denominator)
    require(0 < d and n <= d, "Stock fraction requires a nonzero denominator and a ratio in [-1, 1]")
    bits = n | d
    shift = (bits & -bits).bit_length() - 1
    n, d = n >> shift, d >> shift
    require(d < DOMAIN, "Stock fraction requires a reduced denominator below 2^24")
    return {f"{slot}_numerator": n, f"{slot}_denominator": d, f"{slot}_half": (d + 1) >> 1,
            f"{slot}_negative": int((numerator ^ denominator) < 0)}


def entries(fractions):
    require(0 < len(fractions) <= BATCH, "Stock fraction batch is outside the packet capacity")
    return {key: value for slot, (num, den) in enumerate(fractions) for key, value in operands(slot, num, den).items()}


class FractionGraph:
    stages = STAGES

    def __init__(self, port):
        self.port = port
        c = port.Requests()
        for phase in STAGES:
            c.phase(phase)
        for phase, following in zip(STAGES, (*STAGES[1:], STAGES[-1]), strict=True):
            c.route(phase, following)
        for slot in range(BATCH):
            self.divide(c, slot)
        c.seal(STAGES, INPUTS, OUTPUTS)
        self.circuit = c
        self.row_sha = port.row_fingerprint(c)

    def divide(self, c, slot):
        prefix = f"{slot}_"
        n, d, half, neg, rem, q, take = (prefix + name for name in (
            "numerator", "denominator", "half", "negative", "remainder", "quotient", "take"))
        # The admitted integer part is one exactly when |num| equals |den|.
        c.step("entry", {n: 1, d: -1}, 0, {take: 1})
        c.linear("initialize", {n: 1}, {rem: 1})
        c.linear("initialize", {d: -1}, {rem: 1}, when=take)
        c.linear("initialize", {take: 1}, {q: 1})
        for test, subtract in zip(DIVIDE[::2], DIVIDE[1::2], strict=True):
            # Compare before doubling. 2*remainder is exact as an even FP32
            # integer, and the restored remainder always fits below 2^24.
            c.step(test, {rem: 1, half: -1}, 0, {take: 1})
            c.linear(subtract, {rem: 2}, {rem: 1})
            c.linear(subtract, {d: -1}, {rem: 1}, when=take)
            c.linear(subtract, {q: 2, take: 1}, {q: 1})
        signed, low, high = (prefix + name for name in ("signed", "low", "high"))
        c.linear("sign", {q: 1}, {signed: 1})
        c.linear("sign", {q: -2}, {signed: 1}, when=neg)
        for name, divisor in ((low, 256), (high, 65536)):
            self.port.floor_power_two(c, "floor", {signed: 1}, divisor, name + "_bias")
            c.linear("unbias", {name + "_bias": 1}, {name: 1}, -self.port.BIAS)
        fields = tuple(prefix + f"fraction{i}" for i in range(3))
        c.linear("pack", {signed: 1, low: -256}, {fields[0]: 1})
        c.linear("pack", {low: 1, high: -256}, {fields[1]: 1})
        c.linear("pack", {high: 1}, {fields[2]: 1})
        c.step("pack", {high: -1}, 1, {fields[2]: 256})

    def abi(self):
        c, p = self.circuit, self.port
        return {"schema": "stock-bounded-fixeddiv-v1", "runtime": stock_launcher.RUNTIME,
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
                "Unexpected stock fraction operands")
        # Unused seats divide zero by one.
        return (dict.fromkeys(INPUTS, 0)
                | {f"{slot}_{name}": 1 for slot in range(BATCH) for name in ("denominator", "half")} | values)

    def encode_feedback(self, values):
        return self.port.encode_feedback(self.abi(), self.inputs(values))

    def packet(self, values, *, reverse=False, full=True):
        return self.port.evaluate_packet(self.circuit, STAGES, OUTPUTS, self.inputs(values), reverse, full=full)

    def decode(self, packet):
        tag = len(OUTPUTS)
        require(packet.shape == (self.port.stock.HEAD,) and packet.dtype == np.dtype("<f2")
                and packet[tag] == 1 and not packet[tag + 1:].any(), "Malformed stock fraction terminal")
        fields = packet[:tag].astype(np.float32) * 256
        require(np.all((0 <= fields) & (fields <= 255) & (fields == np.floor(fields))),
                "Invalid stock fraction digits")
        return dict(zip(OUTPUTS, map(int, fields), strict=True))


def fractions(row, count):
    values = [word(row, f"{slot}_fraction", 3, signed=True) for slot in range(count)]
    require(all(-geometry.UNIT <= value <= geometry.UNIT for value in values), "Stock fraction escaped its interval")
    return values


def validate_controls(graph, fixed_div, invoke):
    for label, pair in OUTSIDE.items():
        try:
            entries([pair])
        except ValueError:
            continue
        raise ValueError(f"Stock fraction accepted out-of-domain {label}")
    expected = [fixed_div(num, den) for num, den in CONTROLS]
    observed = fractions(invoke(entries(CONTROLS)), len(CONTROLS))
    require(observed == expected, "Stock fraction signed and endpoint controls differ from the source")
    return {"operands": CONTROLS, "fractions": observed, "outside_rejected": OUTSIDE, "positions": len(graph.stages)}


def bound_geometry(graph, preflight, physical, label, pre_pin, receipt):
    pins = receipt["cases"][label]
    call_bytes = (preflight / label / "ray.calls.json").read_bytes()
    packet_bytes = (physical / label / "ray.stock.f16.bin").read_bytes()
    require(pins["pre_sha256"] == pre_pin and digest(call_bytes) == pins["calls_sha256"]
            and digest(packet_bytes) == pins["stock_f16_sha256"] == pins["expected_f16_sha256"],
            "FixedDiv ingress is detached from its carried geometry branch")
    calls = json.loads(call_bytes)
    packets = np.frombuffer(packet_bytes, dtype="<f2").reshape(-1, graph.port.stock.HEAD)
    require(len(calls) == len(packets) == pins["batches"], "FixedDiv ingress omitted a geometry terminal")
    return pins, iter(zip(calls, packets, strict=True))


def ordered_intersector(ray_graph, pre_pin, geometry_paths, receipt, label, invoke, *, source_oracle=False):
    cpu_geometry, physical_geometry = geometry_paths
    pins, retained = bound_geometry(ray_graph, cpu_geometry, physical_geometry, label, pre_pin, receipt)
    journal, calls = [], 0

    def intersect(ray, segments):
        nonlocal calls
        observed, crossings = [], []
        for data, chunk in geometry.batches(ray, segments):
            sealed = next(retained, None)
            require(sealed is not None, "FixedDiv issued an unsealed geometry request")
            record, packet = sealed
            require(list(ray) == record["ray"] and data == record["operands"]
                    and [list(segment) for _, segment in chunk] == record["segments"],
                    "FixedDiv geometry ingress differs from its retained trace order")
            for _, _, crossed, den, num in geometry.results(ray_graph.decode(packet), len(chunk)):
                if crossed:
                    crossings.append((len(observed), (num, den)))
                observed.append(-1)
        for offset in range(0, len(crossings), BATCH):
            batch = crossings[offset:offset + BATCH]
            data = entries([pair for _, pair in batch])
            terminal = fractions(invoke(data), len(batch))
            for (index, (num, den)), value in zip(batch, terminal, strict=True):
                observed[index] = value
                journal.append([list(ray), index, num, den, value])
            calls += 1
        if source_oracle:
            expected = [ray_graph.combat["fraction"](current, *segment) for current, segment in segments]
            require(observed == expected, "FixedDiv changed the ordered source fractions")
        return observed

    def finish():
        require(next(retained, None) is None and pins["crossings"] == len(journal),
                "FixedDiv did not consume all retained crossings")
        return journal, {"crossings": len(journal), "batches": calls, "positions": calls * len(STAGES),
                         "max_reduced_denominator": max(operands(0, num, den)["0_denominator"]
                                                        for _, _, num, den, _ in journal),
                         "fraction_order_sha256": digest(encode(journal))}

    return intersect, finish


def evaluate(ray_graph, pre, pre_pin, geometry_paths, receipt, label, invoke):
    intersect, finish = ordered_intersector(
        ray_graph, pre_pin, geometry_paths, receipt, label, invoke, source_oracle=True)
    result = geometry.discharge(pre, ray_graph.combat, intersect)
    journal, ledger = finish()
    pins = receipt["cases"][label]
    cut, evidence = (encode(part) for part in result)
    require(digest(cut) == pins["combat_cut_sha256"] and digest(evidence) == pins["events_sha256"],
            "FixedDiv changed the checked typed discharge cut or ordered events")
    return result, journal, ledger | {"combat_cut_sha256": digest(cut), "events_sha256": digest(evidence)}


def read_geometry_receipt(ray_graph, preflight, physical):
    receipt_bytes = (physical / "ray.verified.json").read_bytes()
    geometry_receipt = json.loads(receipt_bytes)
    require(geometry_receipt["schema"] == "stock-long-ray-segment-physical-v1"
            and geometry_receipt["stock_execution_verified"] and geometry_receipt["untouched_bonsai_same_history"]
            and geometry_receipt["runtime_revision"] == stock_launcher.REVISION
            and geometry_receipt["base_checkpoint_sha256"] == stock_launcher.BASE_CHECKPOINT_SHA256
            and geometry_receipt["preflight_sha256"] == digest((preflight / "ray.preflight.json").read_bytes())
            and encode(geometry_receipt["abi"]) == encode(ray_graph.abi()), "FixedDiv requires the pinned physical ray proof")
    return geometry_receipt, digest(receipt_bytes)


def retained_intersector(study, geometry_preflight, geometry_stock, fraction_stock):
    """Bind ordered physical intersection and division packets to a carried branch."""
    ray_graph = geometry.RayGraph(study)
    graph = FractionGraph(ray_graph.port)
    paths = geometry_preflight, geometry_stock
    ray_receipt, ray_pin = read_geometry_receipt(ray_graph, *paths)
    qualification = read(fraction_stock / "fraction.verified.json")
    receipt_bytes = (fraction_stock / "discharge.verified.json").read_bytes()
    physical = json.loads(receipt_bytes)
    require(qualification["schema"] == "stock-ray-fixeddiv-qualification-v1"
            and qualification["stock_execution_verified"] and qualification["geometry_receipt_sha256"] == ray_pin
            and qualification["physical_receipt_sha256"] == digest(receipt_bytes)
            and physical["stock_execution_verified"] and physical["untouched_bonsai_same_history"]
            and physical["runtime_revision"] == stock_launcher.REVISION
            and physical["base_checkpoint_sha256"] == stock_launcher.BASE_CHECKPOINT_SHA256
            and encode(graph.abi()) == encode(physical["abi"]) == encode(qualification["abi"]),
            "FixedDiv replay requires the matching physical geometry and division proofs")
    call_bytes = (fraction_stock / "discharge.calls.json").read_bytes()
    packet_bytes = (fraction_stock / "discharge.f16.bin").read_bytes()
    require(digest(call_bytes) == physical["calls_sha256"]
            and digest(packet_bytes) == physical["stock_f16_sha256"] == physical["expected_all_groups_f16_sha256"],
            "Retained FixedDiv calls or packets changed")
    stock, group = graph.port.stock, graph.abi()["request"]["group"]
    packets = np.frombuffer(packet_bytes, dtype="<f2").reshape(-1, stock.GROUPS, stock.HEAD)
    calls = list(zip(json.loads(call_bytes), packets, strict=True))

    def bind(label, pre_sha256):
        pins = qualification["cases"][label]
        require(pre_sha256 == pins["pre_sha256"] and pins["positions"] == physical["cases"][label]["positions"],
                "FixedDiv replay belongs to a different carried branch")
        ordered = iter((call, packet) for call, packet in calls if call["case"] == label)

        def invoke(operands):
            retained = next(ordered, None)
            require(retained is not None, "FixedDiv replay issued an unexpected terminal request")
            call, packet = retained
            require(operands == call["operands"] and digest(packet.tobytes()) == call["f16_sha256"],
                    "FixedDiv quotient ingress differs from its retained packet")
            return graph.decode(packet[group])

        intersect, check = ordered_intersector(ray_graph, pre_sha256, paths, ray_receipt, label, invoke)

        def finish():
            _, ledger = check()
            require(next(ordered, None) is None and all(pins[name] == value for name, value in ledger.items()),
                    "FixedDiv replay did not consume the ordered physical proof")
            return ledger

        return intersect, finish

    return bind


def run(args):
    ray_graph = geometry.RayGraph(args.study)
    graph = FractionGraph(ray_graph.port)
    geometry_paths = args.geometry_preflight, args.geometry_stock
    geometry_receipt, geometry_pin = read_geometry_receipt(ray_graph, *geometry_paths)
    case_inputs = {label: transport.load_carry(args.carry / label, command)
                   for label, command in combat_carry.ROUTES.items()}
    fixed_div = ray_graph.combat["fixed_div"]
    started = perf_counter()

    def produce(run_case):
        results = {}
        controls = run_case("arithmetic-controls", lambda invoke: validate_controls(graph, fixed_div, invoke))
        for label, (pre, pin) in case_inputs.items():
            results[label] = run_case(label, lambda invoke: evaluate(
                ray_graph, pre, pin, geometry_paths, geometry_receipt, label, invoke))
        return controls, results

    if args.physical_from is None:
        def cpu(label, candidate):
            def invoke(data):
                forward, reverse = graph.packet(data), graph.packet(data, reverse=True)
                require(forward.tobytes() == reverse.tobytes(), f"Stock fraction order changed for {label}")
                return graph.decode(forward)
            return candidate(invoke)

        args.output.mkdir(parents=True)
        controls, results = produce(cpu)
        preflight_sha = physical_sha = None
    else:
        preflight_path = args.physical_from / "fraction.verified.json"
        preflight = read(preflight_path)
        require(preflight["stock_execution_verified"] is False and preflight["both_full_ffn_orders_exact"]
                and preflight["geometry_receipt_sha256"] == geometry_pin
                and encode(preflight["abi"]) == encode(graph.abi()), "Stock fraction preflight binding changed")
        pos = sum(case["positions"] for case in preflight["cases"].values()) + preflight["controls"]["positions"]
        with transport.stock_runs(graph, args.output, position_cap=pos) as stock_run:
            controls, results = produce(stock_run)
        preflight_sha = digest(preflight_path.read_bytes())
        physical_sha = digest((args.output / "discharge.verified.json").read_bytes())

    cases = {}
    for label, (result, journal, ledger) in results.items():
        pre, pin = case_inputs[label]
        cut, evidence = result
        native = transport.compare_native(pre, cut, evidence, args.native_root / combat_carry.NATIVE_DIRECTORIES[label])
        directory = args.output / label
        geometry.publish_case(directory, result)
        (directory / "fraction.order.json").write_bytes(encode(journal))
        cases[label] = ledger | {"pre_sha256": pin, "native": native}
    require(sum(case["crossings"] for case in cases.values()) == sum(
        case["crossings"] for case in geometry_receipt["cases"].values()), "FixedDiv crossing ledger differs from stock")
    if preflight_sha is not None:
        require(encode(cases) == encode(preflight["cases"]) and encode(controls) == encode(preflight["controls"]),
                "Physical FixedDiv differs from full-order preflight or native order")
    report = {"schema": "stock-ray-fixeddiv-qualification-v1", "abi": graph.abi(),
              "geometry_receipt_sha256": geometry_pin, "cases": cases, "controls": controls,
              "both_full_ffn_orders_exact": True, "stock_execution_verified": physical_sha is not None,
              "preflight_sha256": preflight_sha, "physical_receipt_sha256": physical_sha,
              "wall_seconds": perf_counter() - started}
    (args.output / "fraction.verified.json").write_bytes(encode(report))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "carry", "native-root", "geometry-preflight", "geometry-stock", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--physical-from", type=Path)
    report = run(parser.parse_args())
    print({name: {key: case[key] for key in ("crossings", "positions", "max_reduced_denominator")}
           for name, case in report["cases"].items()})


if __name__ == "__main__":
    main()
