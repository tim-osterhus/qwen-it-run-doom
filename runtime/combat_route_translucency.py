"""Resolve the live route's translucent sprite stores before indexed publication."""

import json
from pathlib import Path
from time import perf_counter_ns

from runtime import combat_discharge_render, combat_palette_stock as palette
from runtime.combat_discharge_sampler_stock import TRANMAP_SHA
from runtime.combat_discharge_stock import stock_runs
from runtime.stock_session import digest, encode, read, require, save_exact


def checked_table(table):
    require(len(table) == 256**2 and digest(table) == TRANMAP_SHA, "The route translucency ROM changed")
    return table


def palette_table(catalog):
    """Bind the mounted IWAD's PrBoom+ translucency table."""
    return checked_table(combat_discharge_render.tranmap(catalog))


def marked_draws(draws):
    marked = {draw_id for draw_id, row in enumerate(draws, 1) if row.get("translucent")}
    require(all(draws[key - 1]["path"] == "world-sprite" and draws[key - 1]["kind"] == "column" for key in marked),
            "The route compositor requires translucent sprite columns")
    return marked


def compose(invoke, table, raw_stores, draws):
    """Resolve current-frame destination reads and reuse identical palette operands."""
    marked = marked_draws(draws)
    require(marked and len(table) == 256**2, "The route compositor needs sprite stores and a full palette ROM")
    expected = sum(draws[key - 1]["length"] for key in marked)
    covered = set()
    count = 0
    for draw, address, _ in palette.STORE.iter_unpack(raw_stores):
        require(1 <= draw <= len(draws) and address < combat_discharge_render.PIXELS, "Invalid raw sampler store")
        if draw in marked:
            require(address in covered, "A translucent sprite store has no current-frame destination shade")
            count += 1
        covered.add(address)
    require(len(covered) == combat_discharge_render.PIXELS and count == expected > 0,
            "The raw sampler did not cover the frame or every marked write")

    cache = {}

    def lookup(operands):
        key = bytes(operands[field] for field in palette.INPUTS)
        if key not in cache:
            cache[key] = invoke(operands)["shade"]
        return {"shade": cache[key]}

    indexed, ordered, groups = palette.composition(lookup, table, raw_stores, marked)
    waves = list(map(len, groups))
    require(sum(waves) == count and len(ordered) == len(raw_stores), "The palette service lost a sampler store")
    calls = len(cache)
    return indexed, ordered, {"marked_draws": sorted(marked), "marked_writes": count, "dependency_waves": waves,
                              "lookup_calls": calls, "cache_hits": count - calls,
                              "positions": calls * len(palette.STAGES)}


def publish(lookup, table, staged, raw_prefix, final_prefix, raw_audit, *, position_cap,
            reference=None, libraries=None):
    """Publish composed indexed bytes from the audited stock indexed-only sampler."""
    checked_table(table)
    raw_prefix, final_prefix = Path(raw_prefix).resolve(), Path(final_prefix).resolve()
    require(raw_prefix != final_prefix, "The raw and resolved indexed publications need distinct prefixes")
    draw_raw = (staged / "draws.json").read_bytes()
    draw_pin = digest(draw_raw)
    require(draw_pin == read(staged / "ingress.json")["draws_sha256"], "The audited sampler draw descriptors changed")
    draws = json.loads(draw_raw)
    marked = marked_draws(draws)
    raw = raw_prefix.with_suffix(".stores.bin").read_bytes()
    raw_indexed = raw_prefix.with_suffix(".indexed").read_bytes()
    require(len(raw_indexed) == combat_discharge_render.PIXELS and digest(raw_indexed) == raw_audit["frame_sha256"]
            and len(raw) == raw_audit["published_writes"] * palette.STORE.size
            and digest(raw) == raw_audit["ordered_stores_sha256"], "The audited raw sampler artifacts changed")
    graph, checkpoint = lookup
    require(checkpoint is not None and tuple(graph.stages) == palette.STAGES,
            "Prepare the route palette checkpoint before releasing the command")
    max_positions = sum(draws[key - 1]["length"] for key in marked) * len(graph.stages)
    cap = min(position_cap, max_positions)
    require(cap >= len(graph.stages), "The route frame has no remaining palette positions")
    working = final_prefix.parent / "palette"
    with stock_runs(graph, working, position_cap=cap, checkpoint=checkpoint,
                    reference=reference, libraries=libraries) as run:
        indexed, ordered, report = run("composite", lambda invoke: compose(invoke, table, raw, draws))
        save_exact(final_prefix.with_suffix(".indexed"), indexed)
        save_exact(final_prefix.with_suffix(".stores.bin"), ordered)
        indexed_ns = perf_counter_ns()
        require(raw_audit["publication_ns"] <= indexed_ns, "Resolved publication precedes the raw sampler")

    proof = working / "discharge.verified.json"
    proof_bytes = proof.read_bytes()
    audit = json.loads(proof_bytes)
    require(audit["stock_execution_verified"] is True and audit["parked_text_unchanged"] is True
            and audit["invocations"] == report["lookup_calls"] and audit["positions"] == report["positions"] <= cap,
            "Palette service positions differ from the resolved writes")
    report |= {"raw_prefix": str(raw_prefix), "raw_indexed_sha256": raw_audit["frame_sha256"],
               "raw_stores_sha256": raw_audit["ordered_stores_sha256"], "raw_indexed_ns": raw_audit["publication_ns"],
               "prefix": str(final_prefix), "indexed_sha256": digest(indexed), "stores_sha256": digest(ordered),
               "indexed_ns": indexed_ns, "draws_sha256": draw_pin, "tranmap_sha256": TRANMAP_SHA,
               "palette_receipt": str(proof), "palette_receipt_sha256": digest(proof_bytes),
               "palette_bus_sha256": audit["stock_bus_receipt_sha256"]}
    save_exact(final_prefix.with_suffix(".translucency.json"), encode(report))
    return report
