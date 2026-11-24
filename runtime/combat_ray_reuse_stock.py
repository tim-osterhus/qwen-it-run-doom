"""Qualify command-local reuse of identical E1M4 determinant and FixedDiv packets."""

import argparse
from contextlib import contextmanager
from itertools import count
from pathlib import Path

import numpy as np

from runtime import combat_carry, combat_discharge_stock as stock, combat_discharge_world as world
from runtime import combat_ray_fraction_stock as division, combat_ray_stock as geometry, stock_launcher
from runtime.stock_session import digest, encode, read, require, save_exact


SCHEMA = "e1m4-command-local-ray-packet-reuse-v1"


class PacketMemo:
    """Keep only this graph's current command. Each hit names an earlier physical request."""

    def __init__(self, graph, invoke):
        self.graph, self.invoke = graph, invoke
        self.fields = tuple(graph.abi()["entry_fields"])
        self.indices, self.outputs, self.order = {}, [], []

    def key(self, operands):
        normalized = self.graph.inputs(operands)
        return tuple(normalized[name] for name in self.fields)

    def request(self, operands):
        key = self.key(operands)
        index = self.indices.get(key)
        if index is None:
            output = self.invoke(operands)
            index = len(self.outputs)
            self.outputs.append(output)
            self.indices[key] = index
        self.order.append(index)
        return self.outputs[index]

    def retained(self):
        order = iter(self.order)

        def request(operands):
            index = next(order, None)
            require(index is not None and self.indices.get(self.key(operands)) == index,
                    "Current ray does not match its retained determinant operands and request order")
            return self.outputs[index]

        def finish():
            require(next(order, None) is None, "Division did not consume every determinant request")

        return request, finish

    def verify(self, rows, directory, stage):
        require(len(rows) == len(self.outputs), "Unaccounted terminal or missed stock request")
        for row, decoded in zip(rows, self.outputs, strict=True):
            require(self.graph.decode(row) == decoded, "Retained F16 differs from the terminal consumed live")
        keys = [digest(encode(key)) for key in self.indices]
        ledger = encode({"entry_fields": self.fields, "unique_operand_sha256": keys, "request_to_unique": self.order})
        save_exact(directory / f"{stage}.requests.json", ledger)
        expanded = b"".join(rows[index].tobytes() for index in self.order)
        save_exact(directory / f"{stage}.f16.bin", expanded)
        hits = len(self.order) - len(rows)
        return {"requests": len(self.order), "unique": len(rows), "hits": hits,
                "positions": len(rows) * len(self.graph.stages), "positions_saved": hits * len(self.graph.stages),
                "requests_sha256": digest(ledger), "ordered_f16_sha256": digest(expanded)}

    def check_key(self):
        words = dict(zip(self.fields, next(iter(self.indices)), strict=True))
        tickets = count()
        control = PacketMemo(self.graph, lambda _: next(tickets))
        require(control.request(words) == control.request(dict(reversed(words.items()))) == 0,
                "Equivalent operand dictionaries missed the same-command cache")
        for ticket, name in enumerate(self.fields, 1):
            require(control.request(words | {name: words[name] ^ 1}) == ticket,
                    f"Changing {name} incorrectly reused the preceding packet")
        require(control.request(words) == 0, "An intervening miss invalidated the original packet")
        consume, _ = control.retained()
        try:
            consume(words | {self.fields[-1]: words[self.fields[-1]] ^ 1})
        except ValueError:
            return {"one_word_misses": len(self.fields), "changed_replay_operand_rejected": True}
        raise ValueError("Retained replay admitted a changed operand")


def discharge(graph, pre, determinant, divide=None):
    """Walk the current world on each call, including the repeated ray's stamps and ordered effects."""
    journal = []

    def intersect(ray, segments):
        records = []
        for operands, chunk in geometry.batches(ray, segments):
            records.extend(geometry.results(determinant(operands), len(chunk)))
        if divide is None:
            return [geometry.fraction(graph.combat, row) for row in records]
        crossings = [(i, (num, den)) for i, (_, _, crossed, den, num) in enumerate(records) if crossed]
        fractions = [-1] * len(records)
        for offset in range(0, len(crossings), division.BATCH):
            batch = crossings[offset:offset + division.BATCH]
            packet = divide(division.entries([pair for _, pair in batch]))
            for (index, (num, den)), value in zip(batch, division.fractions(packet, len(batch)), strict=True):
                fractions[index] = value
                journal.append([list(ray), index, num, den, value])
        return fractions

    return geometry.discharge(pre, graph.combat, intersect), journal


@contextmanager
def run_cases(graph, directory, cap, cpu_rows):
    if cap is not None:
        with stock.stock_runs(graph, directory, position_cap=cap) as run:
            yield run
        return

    def cpu(label, candidate):
        def invoke(operands):
            packet = graph.packet(operands)
            require(packet.tobytes() == graph.packet(operands, reverse=True).tobytes(),
                    f"Stock-layout F16 accumulation orders disagree for {label}")
            cpu_rows.append(packet)
            return graph.decode(packet)

        return candidate(invoke)

    yield cpu


def qualify_role(name, graph, cases, output, preflight, candidate):
    cpu_rows, memos, products = [], {}, {}
    worker = output / name
    cap = sum(case[name]["positions"] for case in preflight["cases"].values()) if preflight else None
    with run_cases(graph, worker, cap, cpu_rows) as run:
        for label, (pre, _) in cases.items():
            def evaluate(invoke):
                memo = memos[label] = PacketMemo(graph, invoke)
                return candidate(label, pre, memo.request)

            products[label] = run(label, evaluate)

    proof = None
    if preflight:
        proof = read(worker / "discharge.verified.json")
        raw = (worker / "discharge.f16.bin").read_bytes()
        require(proof["stock_execution_verified"] and proof["untouched_bonsai_same_history"]
                and proof["positions"] == cap and digest(raw) == proof["stock_f16_sha256"],
                f"{name} worker did not publish the preflight charge and physical terminals")
        stock_layout = graph.port.stock
        rows = np.frombuffer(raw, dtype="<f2").reshape(-1, stock_layout.GROUPS, stock_layout.HEAD)
        packets = rows[:, graph.abi()["request"]["group"]]
    else:
        packets = cpu_rows
    ledgers, first = {}, 0
    for label, memo in memos.items():
        end = first + len(memo.outputs)
        ledgers[label] = memo.verify(packets[first:end], output / label, name)
        if proof:
            require(proof["cases"][label]["positions"] == ledgers[label]["positions"],
                    f"{name} physical positions differ for {label}")
        first = end
    require(first == len(packets), f"{name} retained an extra terminal")
    return memos, products, ledgers


def compare_uncached(root, cases, pins):
    ray = root / "ray-geometry-stock/ray.verified.json"
    fraction_root = root / "ray-fraction-stock"
    fraction = fraction_root / "fraction.verified.json"
    worker = fraction_root / "discharge.verified.json"
    calls = fraction_root / "discharge.calls.json"
    raw = (fraction_root / "discharge.f16.bin").read_bytes()
    require(digest(ray.read_bytes()) == pins["ray_geometry"] and digest(fraction.read_bytes()) == pins["ray_fraction"],
            "Uncached reference publication differs from the checked-in device receipts")
    rays, fractions, proof = read(ray), read(fraction), read(worker)
    require(digest(worker.read_bytes()) == fractions["physical_receipt_sha256"]
            and digest(raw) == proof["stock_f16_sha256"] and digest(calls.read_bytes()) == proof["calls_sha256"],
            "Uncached division files differ from their device receipt")
    calls = read(calls)
    group = proof["abi"]["request"]["group"]
    rows = np.frombuffer(raw, dtype="<f2").reshape(len(calls), -1, 256)[:, group]
    for label, record in cases.items():
        quotient = b"".join(row.tobytes() for row, call in zip(rows, calls, strict=True) if call["case"] == label)
        require(record["determinants"]["ordered_f16_sha256"] == rays["cases"][label]["stock_f16_sha256"]
                and record["fixeddiv"]["ordered_f16_sha256"] == digest(quotient)
                and all(record[key] == fractions["cases"][label][key] for key in
                        ("combat_cut_sha256", "events_sha256", "fraction_order_sha256", "pre_sha256")),
                f"{label} expanded packet order, cut, events, or fractions differ from the uncached device run")
    return {"ray_sha256": pins["ray_geometry"], "fixeddiv_sha256": pins["ray_fraction"], "ordered_f16_exact": True}


def run(args):
    ray = geometry.RayGraph(args.study)
    quotient = division.FractionGraph(ray.port)
    cases = {label: stock.load_carry(args.carry / label, command) for label, command in combat_carry.ROUTES.items()}
    programs = {name: graph.row_sha for name, graph in (("determinants", ray), ("fixeddiv", quotient))}
    preflight = None
    filename = "reuse.verified.json"
    if args.physical_from:
        preflight = read(args.physical_from / filename)
        require(preflight["schema"] == SCHEMA and preflight["stock_execution_verified"] is False
                and preflight["program_sha256"] == programs and preflight["both_full_ffn_orders_exact"]
                and all(case["pre_sha256"] == cases[label][1] for label, case in preflight["cases"].items())
                and preflight["cases"].keys() == cases.keys(), "Expected the CPU preflight for these carries and graphs")
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    for label in cases:
        (output / label).mkdir()
    rays, gathered, ray_ledger = qualify_role(
        "determinants", ray, cases, output, preflight, lambda _, pre, invoke: discharge(ray, pre, invoke))

    def use_rays(label, pre, invoke):
        consume, finish = rays[label].retained()
        result = discharge(ray, pre, consume, invoke)
        finish()
        return result

    divisions, divided, div_ledger = qualify_role("fixeddiv", quotient, cases, output, preflight, use_rays)
    results = {}
    for label, ((cut, evidence), journal) in divided.items():
        require((cut, evidence) == gathered[label][0], "Stock FixedDiv changed the determinant-stage discharge")
        directory = output / label
        cut_bytes, evidence_bytes, order = encode(cut), encode(evidence), encode(journal)
        publications = (("combat-cut.json", cut_bytes), ("combat-evidence.json", evidence_bytes),
                        ("fraction.order.json", order))
        for name, raw in publications:
            save_exact(directory / name, raw)
        results[label] = {"pre_sha256": cases[label][1], "combat_cut_sha256": digest(cut_bytes),
                          "events_sha256": digest(evidence_bytes), "fraction_order_sha256": digest(order),
                          "crossings": len(journal), "hit_ids": evidence["hit_ids"],
                          "determinants": ray_ledger[label], "fixeddiv": div_ledger[label]}

    prior = read(stock_launcher.ROOT / "evidence/stock-hardware/e1m4-discharge-stock-producers.json")
    for label, record in results.items():
        pre, _ = cases[label]
        (cut, evidence), _ = divided[label]
        require((cut, evidence) == world.apply_discharge(pre, ray.combat), "Memoized cut or events differ from source")
        record["native"] = stock.compare_native(pre, cut, evidence, args.native_root / combat_carry.NATIVE_DIRECTORIES[label])
        for stage, former in (("determinants", "ray_determinants"), ("fixeddiv", "ray_fixeddiv")):
            ledger = record[stage]
            original = prior["cases"][label]["measured_positions_by_role"][former]
            require(ledger["positions"] + ledger["positions_saved"] == original,
                    f"{label} {stage} did not account for every original request")
    if preflight:
        require(results == preflight["cases"], "Stock memoization changed the CPU terminals, requests, or native comparison")
    receipt = {"schema": SCHEMA, "runtime_revision": stock_launcher.REVISION, "program_sha256": programs,
               "scope": ("Host exact-input memoization within each command and numeric graph. Fresh determinant "
                         "terminals feed FixedDiv. Host block traversal, intercept order, and discharge callbacks."),
               "stock_execution_verified": bool(preflight), "whole_frame_stock_verified": False,
               "both_full_ffn_orders_exact": True, "cases": results}
    receipt["key_controls"] = {"determinants": rays["yaw-attack"].check_key(),
                               "fixeddiv": divisions["yaw-attack"].check_key()}
    if args.uncached:
        receipt["uncached_comparison"] = compare_uncached(args.uncached, results, prior["receipt_sha256"])
    if preflight:
        receipt["preflight_sha256"] = digest((args.physical_from / filename).read_bytes())
        receipt["stock_receipt_sha256"] = {
            name: digest((output / name / "discharge.verified.json").read_bytes()) for name in programs}
    save_exact(output / filename, encode(receipt))
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "carry", "native-root", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--physical-from", type=Path, help="CPU reuse preflight to reproduce on stock Prism")
    parser.add_argument("--uncached", type=Path, help="Compare every logical packet against the pinned uncached stock jobs")
    result = run(parser.parse_args())
    for branch, case in result["cases"].items():
        print(branch, {name: case[name]["positions"] for name in result["program_sha256"]})
