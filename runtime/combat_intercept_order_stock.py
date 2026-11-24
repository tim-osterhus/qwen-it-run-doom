"""Qualify the stock stable intercept order for the two carried E1M4 discharges."""

import argparse
from importlib import import_module
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from runtime import combat_carry, combat_discharge_stock as transport, combat_discharge_world as world
from runtime import combat_ray_fraction_stock as division, combat_ray_stock as ray, stock_launcher
from runtime.stock_session import digest, encode, read, require
from stock_draw.qualify import bind_sources


SEATS = 16
STAGES = ("entry", "pack", "terminal")
INPUTS = tuple(f"fraction_{slot}" for slot in range(SEATS))
OUTPUTS = tuple(f"slot_{rank}" for rank in range(SEATS))
PAD = ray.UNIT + 1
CONTROLS = (
    (ray.UNIT, "line", 100), (32768, "thing", 7), (0, "line", 222), (32768, "line", 11),
    (1, "thing", 8), (ray.UNIT - 1, "line", 19), (32767, "thing", 9), (ray.UNIT, "thing", 10),
)


class InterceptOrderGraph:
    stages = STAGES

    def __init__(self, study):
        study = study.resolve(strict=True)
        bind_sources(study)
        self.port = import_module("plane_requests")
        require(Path(self.port.__file__).resolve() == study.parent / "opaque3a/final/planes/plane_requests.py",
                "Wrong stock Requests compiler")
        c = self.port.Requests()
        for phase, following in zip(STAGES, (*STAGES[1:], STAGES[-1]), strict=True):
            c.route(phase, following)
        ranks = tuple(f"rank_{slot}" for slot in range(SEATS))
        for slot, rank in enumerate(ranks):
            if slot:
                c.linear("entry", {}, {rank: 1}, slot)
            for later in range(slot + 1, SEATS):
                # Earlier slots precede later ones until a strictly smaller fraction displaces them.
                c.step("entry", {INPUTS[slot]: 1, INPUTS[later]: -1}, 1, {rank: 1, ranks[later]: -1})
        for position, output in enumerate(OUTPUTS):
            for slot, rank in enumerate(ranks, 1):
                c.step("pack", {rank: 1}, position, {output: slot})
                c.step("pack", {rank: 1}, position + 1, {output: -slot})
        c.seal(STAGES, INPUTS, OUTPUTS)
        self.circuit = c
        self.row_sha = self.port.row_fingerprint(c)

    def abi(self):
        c, p = self.circuit, self.port
        return {"schema": "stock-stable-intercept-order-v1", "runtime": stock_launcher.RUNTIME,
                "width": p.stock.WIDTH, "ffn_capacity": p.stock.FFN, "ffn_rows": len(c.rows),
                "row_sha256": self.row_sha, "phase_ids": c.actions, "routes": c.next,
                "draft_count": len(c.actions), "entry_action": c.actions["entry"],
                "terminal_action": c.actions["terminal"], "entry_fields": INPUTS,
                "entry_lanes": [c.lane(name)[0] for name in INPUTS],
                "anchor_lanes": [0, 1], "anchor_values": [p.stock.FEEDBACK, 3 * p.stock.FEEDBACK],
                "raw_gain": p.STATE_GAIN, "positions": len(STAGES), "seats": SEATS,
                "score_lanes": list(range(p.stock.SCORE, p.stock.SCORE + 7)),
                "request": {"group": 3, "gain": 256, "action": c.actions["terminal"],
                            "channels": list(range(SEATS)), "tag_channel": SEATS, "tag": 1,
                            "fields": [(name, 1) for name in OUTPUTS]}}

    def weights(self):
        return self.port.packet_weights(self.circuit, self.abi(), OUTPUTS)

    def encode_feedback(self, values):
        return self.port.encode_feedback(self.abi(), values)

    def packet(self, values, *, reverse=False, full=True):
        return self.port.evaluate_packet(self.circuit, STAGES, OUTPUTS, values, reverse, full=full)

    def decode(self, packet):
        require(packet.shape == (self.port.stock.HEAD,) and packet.dtype == np.dtype("<f2")
                and packet[SEATS] == 1 and not packet[SEATS + 1:].any(), "Malformed stock intercept terminal")
        positions = packet[:SEATS].astype(np.float32) * 256
        require(set(positions) == set(range(1, SEATS + 1)), "Stock intercept terminal is not a permutation")
        return dict(zip(OUTPUTS, map(int, positions), strict=True))


def operands(candidates):
    values = [frac for frac, _, _ in candidates]
    require(len(values) <= SEATS and all(type(frac) is int and 0 <= frac <= ray.UNIT for frac in values),
            "Stock intercept order requires at most 16 in-range live fractions")
    return dict(zip(INPUTS, values + [PAD] * (SEATS - len(values)), strict=True))


def ordered(candidates, invoke):
    terminal = invoke(operands(candidates))
    permutation = [terminal[name] - 1 for name in OUTPUTS]
    count = len(candidates)
    require(permutation[count:] == list(range(count, SEATS)), "Stock intercept order moved a padding slot")
    return [candidates[slot] for slot in permutation[:count]]


def reference(pre, combat):
    rays = []
    source_discharge = combat["discharge"]

    def evaluate(state, factory):
        class SourceWorld(factory):
            def trace(self, source, angle, distance):
                result = super().trace(source, angle, distance)
                rays.append(result)
                return result

        with patch.dict(source_discharge.__globals__, {"ShotWorld": SourceWorld}):
            return source_discharge(state, combat["source"])

    result = world.apply_discharge(pre, combat, evaluate=evaluate)
    return result, rays


def evaluate(pre, pin, combat, bind, label, invoke):
    expected_result, source_rays = reference(pre, combat)
    intersect, finish = bind(label, pin)
    journal = []

    def order(current, candidates):
        hits = ordered(candidates, invoke)
        index = len(journal)
        require(index < len(source_rays) and (current, hits) == source_rays[index],
                f"Stock intercept order differs from source on {label} ray {index}")
        journal.append({"ray": current, "dda_candidates": candidates, "ordered": hits})
        return hits

    result = ray.discharge(pre, combat, intersect, order=order)
    retained = finish()
    require(len(journal) == len(source_rays) and result == expected_result,
            f"Stock ordering changed the typed cut, ordered events, or ray count for {label}")
    cut, evidence = (digest(encode(part)) for part in result)
    return journal, {"pre_sha256": pin, "rays": len(journal), "positions": len(journal) * len(STAGES),
                     "max_candidates": max(len(entry["ordered"]) for entry in journal),
                     "rays_with_exact_ties": sum(len(entry["ordered"]) != len({hit[0] for hit in entry["ordered"]})
                                                 for entry in journal),
                     "intercept_order_sha256": digest(encode(journal)),
                     "fraction_order_sha256": retained["fraction_order_sha256"],
                     "combat_cut_sha256": cut, "events_sha256": evidence}


def controls(invoke, bind, cases):
    try:
        bind("yaw-attack", cases["attack"][1])
    except ValueError as exc:
        require(str(exc) == "FixedDiv replay belongs to a different carried branch",
                "Stale control failed before the branch binding check")
    else:
        raise ValueError("Stock intercept order accepted the stale straight-branch ingress")

    original = ordered(CONTROLS, invoke)
    swapped = list(CONTROLS)
    swapped[0], swapped[3] = swapped[3], swapped[0]
    changed = ordered(swapped, invoke)
    require(original == sorted(CONTROLS, key=lambda hit: hit[0])
            and changed == sorted(swapped, key=lambda hit: hit[0])
            and changed != original, "Stock intercept order missed the swapped exact-tie control")
    return {"wrong_branch_rejected": True, "ordered": original, "swapped_ordered": changed,
            "positions": 2 * len(STAGES)}


def ingress_pins(paths):
    return {name: digest((path / receipt).read_bytes()) for name, path, receipt in zip(
        ("geometry_preflight", "geometry_stock", "fraction_stock"), paths,
        ("ray.preflight.json", "ray.verified.json", "fraction.verified.json"), strict=True)}


def retained_orderer(study, physical, *ray_receipts):
    """Bind each live DDA candidate list to its physical intercept terminal."""
    graph = InterceptOrderGraph(study)
    qualification = read(physical / "intercept-order.verified.json")
    receipt_bytes = (physical / "discharge.verified.json").read_bytes()
    receipt = json.loads(receipt_bytes)
    require(qualification["schema"] == "stock-ray-intercept-order-qualification-v1"
            and qualification["stock_execution_verified"] and qualification["both_full_ffn_orders_exact"]
            and qualification["ingress_sha256"] == ingress_pins(ray_receipts)
            and qualification["physical_receipt_sha256"] == digest(receipt_bytes)
            and receipt["stock_execution_verified"] and receipt["untouched_bonsai_same_history"]
            and receipt["runtime_revision"] == stock_launcher.REVISION
            and receipt["base_checkpoint_sha256"] == stock_launcher.BASE_CHECKPOINT_SHA256
            and encode(graph.abi()) == encode(receipt["abi"]) == encode(qualification["abi"]),
            "Intercept replay requires the matching physical order, geometry, and fraction proofs")
    call_bytes = (physical / "discharge.calls.json").read_bytes()
    packet_bytes = (physical / "discharge.f16.bin").read_bytes()
    require(digest(call_bytes) == receipt["calls_sha256"]
            and digest(packet_bytes) == receipt["stock_f16_sha256"] == receipt["expected_all_groups_f16_sha256"],
            "Retained intercept order calls or packets changed")
    stock, group = graph.port.stock, graph.abi()["request"]["group"]
    packets = np.frombuffer(packet_bytes, dtype="<f2").reshape(-1, stock.GROUPS, stock.HEAD)
    calls = list(zip(json.loads(call_bytes), packets, strict=True))

    def bind(label, pre_sha256):
        pins = qualification["cases"][label]
        require(pre_sha256 == pins["pre_sha256"] and pins["positions"] == receipt["cases"][label]["positions"],
                "Intercept order replay belongs to a different carried branch")
        raw = (physical / f"{label}.intercept-order.json").read_bytes()
        require(digest(raw) == pins["intercept_order_sha256"], "Retained intercept journal changed")
        case_calls = [(call, packet) for call, packet in calls if call["case"] == label]
        journal = json.loads(raw)
        require(len(case_calls) == len(journal) == pins["rays"], "Retained intercept order omitted a ray")
        replay = iter(zip(case_calls, journal, strict=True))

        def order(current, candidates):
            retained = next(replay, None)
            require(retained is not None, "Intercept replay issued an unexpected order request")
            (call, packet), record = retained
            require(list(current) == record["ray"] and [list(hit) for hit in candidates] == record["dda_candidates"]
                    and digest(packet.tobytes()) == call["f16_sha256"],
                    "Intercept replay differs from its retained DDA candidate order")

            def invoke(values):
                require(values == call["operands"], "Intercept replay differs from its retained fractions")
                return graph.decode(packet[group])

            hits = ordered(candidates, invoke)
            require([list(hit) for hit in hits] == record["ordered"], "Retained intercept terminal changed")
            return hits

        def finish():
            require(next(replay, None) is None, "Intercept replay did not consume all retained terminals")
            return pins

        return order, finish

    return bind


def run(args):
    graph = InterceptOrderGraph(args.study)
    combat = world.load_combat(args.study)
    paths = args.geometry_preflight, args.geometry_stock, args.fraction_stock
    bind = division.retained_intersector(args.study, *paths)
    ingress = ingress_pins(paths)
    cases = {label: transport.load_carry(args.carry / label, command) for label, command in combat_carry.ROUTES.items()}
    started = perf_counter()

    def produce(run_case):
        control = run_case("controls", lambda invoke: controls(invoke, bind, cases))
        results = {}
        for label, (pre, pin) in cases.items():
            results[label] = run_case(label, lambda invoke: evaluate(pre, pin, combat, bind, label, invoke))
        return control, results

    if args.physical_from is None:
        def cpu(_, candidate):
            def invoke(data):
                forward, reverse = graph.packet(data), graph.packet(data, reverse=True)
                require(forward.tobytes() == reverse.tobytes(), "Stock intercept order changed with FFN row order")
                return graph.decode(forward)

            return candidate(invoke)

        args.output.mkdir(parents=True)
        control, results = produce(cpu)
        preflight_sha = physical_sha = None
    else:
        preflight_path = args.physical_from / "intercept-order.verified.json"
        preflight = read(preflight_path)
        require(preflight["stock_execution_verified"] is False and preflight["both_full_ffn_orders_exact"]
                and preflight["ingress_sha256"] == ingress and encode(preflight["abi"]) == encode(graph.abi()),
                "Stock intercept order preflight binding changed")
        positions = sum(case["positions"] for case in preflight["cases"].values()) + preflight["controls"]["positions"]
        with transport.stock_runs(graph, args.output, position_cap=positions) as stock:
            control, results = produce(stock)
        preflight_sha = digest(preflight_path.read_bytes())
        physical_sha = digest((args.output / "discharge.verified.json").read_bytes())

    reports = {label: report for label, (_, report) in results.items()}
    if physical_sha is not None:
        require(encode(reports) == encode(preflight["cases"]) and encode(control) == encode(preflight["controls"]),
                "Physical intercept order differs from full-order preflight")
    for label, (journal, _) in results.items():
        (args.output / f"{label}.intercept-order.json").write_bytes(encode(journal))
    report = {"schema": "stock-ray-intercept-order-qualification-v1", "abi": graph.abi(),
              "ingress_sha256": ingress, "cases": reports, "controls": control,
              "both_full_ffn_orders_exact": True, "stock_execution_verified": physical_sha is not None,
              "preflight_sha256": preflight_sha, "physical_receipt_sha256": physical_sha,
              "wall_seconds": perf_counter() - started}
    (args.output / "intercept-order.verified.json").write_bytes(encode(report))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "carry", "geometry-preflight", "geometry-stock", "fraction-stock", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--physical-from", type=Path)
    report = run(parser.parse_args())
    print({label: {key: case[key] for key in ("rays", "max_candidates", "rays_with_exact_ties", "positions")}
           for label, case in report["cases"].items()})


if __name__ == "__main__":
    main()
