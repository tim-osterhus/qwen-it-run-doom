"""Qualify shorter stock hitscan paths against the retained display 1024 packets."""

import argparse
from collections import Counter
from hashlib import sha256
from importlib import import_module
from pathlib import Path
import struct

from runtime import combat_carry, combat_linked_shot_stock as shot, combat_publish_stock, combat_weapon
from runtime.clip_feedback_transport import STUDY
from runtime.combat_discharge_stock import load_carry
from runtime.combat_hitscan import AXES, OUTPUTS, SLOPES, STAGES, HitscanGraph
from runtime.stock_session import digest, encode, read, require, save_exact
from stock_draw.qualify import cpu_only


COORDINATES = ("impact", "thing", "puff", *(f"factor{i}" for i in range(3)),
               *(f"{axis}_base{i}" for axis in AXES for i in range(4)))
SLOPE_DEFAULTS = ("lower_out2", "upper_out2", "middle_out2")
SCALAR_PATH = (*STAGES[:STAGES.index("rng_emit") + 1], "terminal")
AIM_PATH = (*STAGES[:STAGES.index("carry5") + 1], "terminal")
LEDGER = Path(__file__).resolve().parents[1] / "evidence/stock-hardware/e1m4-discharge-linked.json"


class ShortHitscanGraph(HitscanGraph):
    """Skip the coordinate tail only when its actual ingress contributes zero."""

    @staticmethod
    def path(operands):
        if any(operands.get(field, 0) for field in COORDINATES):
            return STAGES
        if any(operands.get(field, 0) for field in SLOPES):
            return AIM_PATH
        return SCALAR_PATH

    def packet(self, operands, *, reverse=False, full=True):
        return self.port.evaluate_packet(self.circuit, self.path(operands), OUTPUTS,
                                         self.inputs(operands), reverse, full=full)

    def seal(self, circuit):
        for field in COORDINATES:
            changed = {"coordinate_payload": 1, "scalar_payload": 1}
            for sign in (-1, 1):
                circuit.step("entry", {field: sign}, 1, changed)
        for field in SLOPES:
            for sign in (-1, 1):
                circuit.step("entry", {field: sign}, 1, {"scalar_payload": 1})

        # The wire biases all signed slopes by 65536. Zero slopes have only
        # their high byte set. False coordinate conditions keep all XYZ bytes zero.
        circuit.step("rng_emit", {"scalar_payload": -1}, 0, dict.fromkeys(SLOPE_DEFAULTS, 1))
        for phase, following, selector in (("rng_emit", "carry3", "scalar_payload"),
                                           ("carry5", "carry6", "coordinate_payload")):
            score = self.port.stock.SCORE
            routes = [row for row in circuit.phases[phase] if row[2] and min(row[2]) >= score]
            require(circuit.next[phase] == (following,) and len(routes) == 1,
                    f"Original hitscan route changed at {phase}")
            original, = routes
            circuit.phases[phase].remove(original)
            circuit.rows.remove(original)
            circuit.route(phase, "terminal", following, selector)
        super().seal(circuit)


def bound_reference(folder, baseline):
    ledger = read(LEDGER)
    pins = ledger["receipt_sha256"]
    linked_path = folder / "linked.verified.json"
    transport_path = folder / "transport.verified.json"
    linked, transport = read(linked_path), read(transport_path)
    require(digest(linked_path.read_bytes()) == pins["linked_shot"]
            and digest(transport_path.read_bytes()) == linked["transport_receipt_sha256"] == pins["linked_device"]
            and linked["stock_execution_verified"] and transport["stock_execution_verified"]
            and encode(linked["abi"]) == encode(baseline.abi()), "Unexpected retained linked stock qualification")
    snapshot = (folder / "linked.final.bin").read_bytes()
    require(digest(snapshot) == transport["snapshot_sha256"], "Retained linked packet snapshot changed")
    meta, _, values = import_module("stock_dispatch").range_run.read_snapshot(snapshot)
    return ledger, linked["cases"], transport, meta, values


def bind_publication(continuation, ledger, label, events_pin):
    ticker_root = continuation / "ticker/1024-linked-weapon"
    render_root = continuation / "stock-render-publication-linked-weapon"
    pinned = ledger["receipt_sha256"]
    ticker = combat_publish_stock.pinned(ticker_root / "ticker.verified.json", pinned["ticker"])["cases"][label]
    render = combat_publish_stock.pinned(render_root / "publication.verified.json",
                                         pinned["publication"])["cases"][label]
    linked = ticker["inputs_sha256"]
    frame = ledger["cases"][label]
    require(linked["hits_receipt_sha256"] == pinned["linked_shot"] and linked["events_sha256"] == events_pin
            and ticker["poststate_sha256"] == render["poststate_sha256"] == frame["poststate_sha256"]
            and digest((ticker_root / label / "post-ticker.stock.json").read_bytes()) == frame["poststate_sha256"],
            f"The {label} retained ticker does not bind the discharge and render")
    indexed, stores = ((render_root / label / name).read_bytes() for name in ("frame.indexed", "frame.stores.bin"))
    earlier = continuation / "terminal-ticker-render-link" / label
    require(digest(indexed) == render["indexed_sha256"] == frame["indexed_sha256"]
            and digest(stores) == render["stores_sha256"] and indexed == (earlier / "full.indexed").read_bytes()
            and stores == (earlier / "full.stores.bin").read_bytes(),
            f"The {label} retained indexed bytes or ordered stores changed")
    native = combat_publish_stock.compare_native(continuation / "native-detailed" / label, ledger["frame"],
                                                 indexed, stores, struct.Struct("<HHB"))
    require(native == render["native"], f"The {label} ordered store witness differs from native")
    return {"indexed_sha256": digest(indexed), "stores_sha256": digest(stores), "native": native}


def controls(baseline, short, operands, original):
    require(short.path("hit", operands)[-2] == "hit:rng_emit", "Control requires a scalar-only packet")
    variants = {"signed_coordinate": ({"x_base3": -1}, "hit:pack"),
                "signed_slope": ({"top": -1}, "hit:carry5")}
    report = {}
    for name, (edit, previous) in variants.items():
        mutant = operands | edit
        expected = baseline.cpu("hit", mutant, False, all_rows=True).tobytes()
        require(expected != original and short.path("hit", mutant)[-2] == previous,
                f"The {name} mutation did not invalidate the scalar identity")
        for reverse in (False, True):
            require(short.cpu("hit", mutant, reverse, all_rows=True).tobytes() == expected,
                    f"The {name} mutation failed the longer F16 publication")
        report[name] = {"edit": edit, "route_positions": len(short.path("hit", mutant)),
                        "changed_terminal_f16_sha256": digest(expected)}
    return report


def qualify(study, carry, folder):
    baseline, short = (shot.LinkedShot(study, short_hit=enabled) for enabled in (False, True))
    ledger, old_cases, transport, meta, values = bound_reference(folder, baseline)
    results = {}
    cursor = opening = 0
    mutation = None
    for label, command in combat_carry.ROUTES.items():
        old, frame = old_cases[label], ledger["cases"][label]
        pre, pin = load_carry(carry / label, command)
        player = pre["player"]
        operands = combat_weapon.carried_operands(pre, combat_carry.COAST, shells=player["shells"],
                                                   extralight=player["extralight"])
        require(pin == old["pre_sha256"], f"{label} ingress differs from physical qualification")
        actual_paths, packets, journal = Counter(), sha256(), sha256()

        def invoke(name, requests):
            nonlocal cursor, opening, mutation
            graph = short.roles[name]
            group = baseline.specs[name]["request"]["group"]
            phases = baseline.stages(name)
            role_positions = len(phases)
            for start in range(0, len(requests), shot.WAVE_WIDTH):
                count = min(shot.WAVE_WIDTH, len(requests) - start)
                terminals = list(range(opening + (role_positions - 1) * count, opening + role_positions * count))
                require(meta[cursor + start:cursor + start + count, 0].tolist() == terminals,
                        f"The retained {name} position order changed")
                opening += role_positions * count
            outputs = []
            for request in requests:
                action = baseline.circuit.actions[phases[-1]]
                require(meta[cursor, 4] == action and not values[cursor, :group].any(),
                        f"Unexpected retained {name} terminal")
                expected = values[cursor, group].tobytes()
                for reverse in (False, True):
                    packet = short.cpu(name, request, reverse, all_rows=(name == "hit"))
                    require(packet.tobytes() == expected,
                            f"{label} {name} terminal {cursor} differs from the retained stock F16 packet")
                if name == "hit":
                    path = short.path(name, request)
                    actual_paths[len(path)] += 1
                    if mutation is None and len(path) == len(SCALAR_PATH):
                        mutation = controls(baseline, short, request, expected)
                packets.update(values[cursor].tobytes())
                outputs.append(graph.decode(packet))
                cursor += 1
            journal.update(encode([name, requests, outputs]))
            return outputs

        cut, events, weapon, positions, memo = shot.discharge(short, pre, operands, invoke)
        cut_raw, events_raw = encode(cut), encode(events)
        require(cut_raw == (folder / f"{label}.cut.json").read_bytes()
                and events_raw == (folder / f"{label}.events.json").read_bytes()
                and digest(cut_raw) == frame["combat_cut_sha256"] == old["cut_sha256"]
                and digest(events_raw) == old["events_sha256"] and weapon == old["weapon_terminal"]
                and journal.hexdigest() == old["ordered_packet_journal_sha256"] and memo == old["memo_hits"],
                f"The {label} discharge changed its cut, event order, or ordered packet journal")
        require(positions | {"hit": old["positions"]["hit"]} == old["positions"]
                and sum(old["positions"].values()) == frame["discharge_positions"]
                and sum(count * length for length, count in actual_paths.items()) == positions["hit"],
                f"The {label} short hitscan ledger differs from the retained position charges")
        saved = old["positions"]["hit"] - positions["hit"]
        results[label] = {"post_cut_sha256": digest(cut_raw), "events_sha256": digest(events_raw),
                          "ordered_packet_journal_sha256": journal.hexdigest(),
                          "terminal_f16_sha256": packets.hexdigest(), "hit_calls_by_path_length": dict(actual_paths),
                          "positions_before": frame["discharge_positions"], "positions_by_role": positions,
                          "discharge_positions": sum(positions.values()), "positions_saved": saved,
                          "frame_position_subtotal": frame["separately_measured_stage_positions"] - saved,
                          "retained_render": bind_publication(folder.parent, ledger, label, digest(events_raw))}
        print(label, results[label], flush=True)

    require(cursor == len(meta) and opening == transport["position_total_both_branches"] and mutation is not None,
            "Short hitscan verification omitted retained packets or a live control")
    return {"schema": "e1m4-short-hitscan-cpu-v1", "abi": short.abi(), "cases": results, "mutations": mutation,
            "reference_snapshot_sha256": transport["snapshot_sha256"], "stock_execution_verified": False,
            "scope": "CPU checked full retained F16 packets in both FFN accumulation orders. "
                     "The logical discharge cut and ordered events are byte-identical. "
                     "Map and actor routing and unsupported callbacks remain on the host."}


def qualify_stock(study, carry, folder, cpu_path, output):
    baseline, short = (shot.LinkedShot(study, short_hit=enabled) for enabled in (False, True))
    ledger, old_cases, transport, expected_meta, expected_values = bound_reference(folder, baseline)
    cpu_raw = cpu_path.read_bytes()
    cpu = read(cpu_path)
    require(cpu["schema"] == "e1m4-short-hitscan-cpu-v1" and not cpu["stock_execution_verified"]
            and cpu["reference_snapshot_sha256"] == transport["snapshot_sha256"]
            and encode(cpu["abi"]) == encode(short.abi()), "Short stock hitscan requires its matching CPU proof")
    counts = Counter()

    def play(invoke):
        for label, command in combat_carry.ROUTES.items():
            pre, pin = load_carry(carry / label, command)
            old, candidate = old_cases[label], cpu["cases"][label]
            require(pin == old["pre_sha256"], f"The {label} stock carry differs from the pinned ingress")
            player = pre["player"]
            operands = combat_weapon.carried_operands(pre, combat_carry.COAST, shells=player["shells"],
                                                       extralight=player["extralight"])
            journal = sha256()

            def record(name, requests):
                packets = invoke(name, requests)
                counts[label] += len(packets)
                journal.update(encode([name, requests, packets]))
                return packets

            cut, events, weapon, positions, memo = shot.discharge(short, pre, operands, record)
            cut_raw, events_raw = encode(cut), encode(events)
            require(cut_raw == (folder / f"{label}.cut.json").read_bytes()
                    and events_raw == (folder / f"{label}.events.json").read_bytes()
                    and digest(cut_raw) == candidate["post_cut_sha256"] == old["cut_sha256"]
                    and digest(events_raw) == candidate["events_sha256"] == old["events_sha256"]
                    and journal.hexdigest() == candidate["ordered_packet_journal_sha256"]
                    and weapon == old["weapon_terminal"] and memo == old["memo_hits"]
                    and positions == candidate["positions_by_role"],
                    f"The {label} short stock discharge changed the qualified cut or route")
            save_exact(output / f"{label}.cut.json", cut_raw)
            save_exact(output / f"{label}.events.json", events_raw)
            candidate["retained_render"] = bind_publication(folder.parent, ledger, label, digest(events_raw))

    output.mkdir(parents=True, exist_ok=False)
    shot.hardware(short, output, play)
    meta, _, values = import_module("stock_dispatch").range_run.read_snapshot((output / "linked.final.bin").read_bytes())
    observed = read(output / "transport.verified.json")
    require(meta[:, 4].tolist() == expected_meta[:, 4].tolist() and values.tobytes() == expected_values.tobytes(),
            "Short stock hitscan changed retained F16 packets")
    cursor = opening = 0
    for label in combat_carry.ROUTES:
        cursor += counts[label]
        closing = int(meta[cursor - 1, 0]) + 1
        row = cpu["cases"][label]
        require(closing - opening == row["discharge_positions"], f"The {label} physical charge differs from CPU")
        row["physical_positions"] = closing - opening
        opening = closing
    require(cursor == len(meta) and observed["position_total_both_branches"] == opening,
            "Short stock hitscan changed the physical position total")
    cpu.update(schema="e1m4-short-hitscan-stock-v1", stock_execution_verified=True, transport=observed,
               cpu_receipt_sha256=digest(cpu_raw),
               scope="Physical short hitscan reproduced the prior F16 packets, discharge cut, and ordered events. "
                     "Downstream ticker and store witnesses come from the earlier linked execution. "
                     "Map and actor routing and unsupported callbacks remain on the host.")
    save_exact(output / "short-hitscan.verified.json", encode(cpu))
    print("Verified", observed["position_total_both_branches"], "physical positions across both discharges", flush=True)


if __name__ == "__main__":
    import sys

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=STUDY)
    for key in ("carry", "reference", "output"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    parser.add_argument("--physical-from", type=Path, help="Run on the GTX 1080 using this CPU qualification receipt")
    args = parser.parse_args()
    if args.physical_from:
        qualify_stock(args.study, args.carry, args.reference, args.physical_from, args.output)
    else:
        sys.addaudithook(cpu_only)
        save_exact(args.output, encode(qualify(args.study, args.carry, args.reference)))
