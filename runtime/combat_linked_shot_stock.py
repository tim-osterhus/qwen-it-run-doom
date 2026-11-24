"""Run both live shotgun discharges through one stock arithmetic checkpoint."""

import argparse
from collections import Counter
from contextlib import nullcontext
from hashlib import sha256
from importlib import import_module
from itertools import groupby
from pathlib import Path
import subprocess
from time import perf_counter
from unittest.mock import patch

import numpy as np

from runtime import combat_blockmap_stock as blockmap, combat_carry, combat_discharge_stock as transport
from runtime import combat_discharge_world as world, combat_intercept_order_stock as order, combat_weapon, stock_launcher
from runtime import combat_ray_fraction_stock as fraction, combat_ray_stock as ray
from runtime.combat_hitscan import HitscanGraph
from runtime.stock_session import digest, encode, read, require, save_exact


WAVE_WIDTH = 32
OFFSETS = {"fraction": 0, "ray": 48, "hit": 64, "walk": 80, "order": 88, "weapon": 92}


class LinkedShot:
    def __init__(self, study, *, short_hit=False):
        geometry = ray.RayGraph(study)
        hit = HitscanGraph
        if short_hit:
            from runtime.combat_hitscan_short_stock import ShortHitscanGraph

            hit = ShortHitscanGraph
        self.port = geometry.port
        self.roles = {"fraction": fraction.FractionGraph(self.port), "ray": geometry, "hit": hit(study),
                      "walk": blockmap.BlockmapGraph(study, share_prefix_rows=True),
                      "order": order.InterceptOrderGraph(study), "weapon": combat_weapon.WeaponGraph(study)}
        self.short_hit = short_hit
        self.specs = {name: graph.abi() for name, graph in self.roles.items()}
        self.circuit = self.port.Requests()
        self.registers = {}
        shared = max(spec["request"]["tag_channel"] for spec in self.specs.values())
        self.results = tuple(f"result_{i}" for i in range(shared))
        for register in self.results:
            self.circuit.lane(register)

        # Selected arithmetic can read a work lane outside its usual phase.
        # Keep those registers private. Reuse the rest across roles whose
        # phase-gated calculations and terminal output never run together.
        protected = {name: self.protected(graph.circuit) for name, graph in self.roles.items()}
        for name, names in protected.items():
            for register in sorted(names):
                self.circuit.lane(f"{name}:{register}")
        for name, graph in self.roles.items():
            outputs = [field for field, _ in self.specs[name]["request"]["fields"]]
            if name == "weapon":
                outputs = graph.output_lanes
            require(set(outputs).isdisjoint(protected[name]), "Linked output requires a private work lane")
            mapping = dict(zip(outputs, self.results[:len(outputs)], strict=True))
            mapping.update({register: f"{name}:{register}" for register in protected[name]})
            scratch = (register for register in graph.circuit.lanes if register not in mapping)
            mapping.update({register: f"scratch_{i}" for i, register in enumerate(scratch)})
            self.registers[name] = mapping
            self.link(name, graph.circuit, mapping)
        require(len(self.circuit.rows) <= self.port.stock.FFN, "Linked shotgun exceeds stock FFN capacity")

    @staticmethod
    def protected(circuit):
        work = {circuit.lane(name)[1]: name for name in circuit.lanes}
        private = set()
        for gate, up, _ in circuit.rows:
            if gate.keys().isdisjoint(work) and gate.get(0, 0) <= 0:
                continue
            private.update(work[lane] for lane in up.keys() & work.keys())
            if up.get(0, 0):
                require(gate.get(0, 0) <= 0, "Linked row can activate with no phase or inputs")
                private.update(work[lane] for lane in gate.keys() & work.keys())
        return private

    def link(self, name, source, registers):
        c, stock, offset = self.circuit, self.port.stock, OFFSETS[name]
        require(len(c.actions) <= offset and (not offset or offset % (1 << (len(source.actions) - 1).bit_length()) == 0),
                "Linked action range overlaps or changes a low score bit")
        while len(c.actions) < offset:
            c.phase(f"pad_{len(c.actions)}")
        coords = {stock.ACT + old: c.phase(f"{name}:{phase}") for phase, old in source.actions.items()}
        for old, new in registers.items():
            coords.update(zip(source.lane(old), c.lane(new), strict=True))
        flipped = {stock.SCORE + bit for bit in range(7) if offset & (1 << bit)}
        translated = {}
        for original in source.rows:
            gate, up, down = original
            row = ({coords.get(lane, lane): weight for lane, weight in gate.items()},
                   {coords.get(lane, lane): weight for lane, weight in up.items()},
                   {coords.get(lane, lane): -weight if lane in flipped else weight for lane, weight in down.items()})
            translated[id(original)] = row
            c.rows.append(row)
        for phase, rows in source.phases.items():
            c.phases[f"{name}:{phase}"].extend(translated[id(row)] for row in rows)

    def abi(self):
        c, stock = self.circuit, self.port.stock
        return {"draft_count": len(c.actions), "ffn_rows": len(c.rows), "ffn_capacity": stock.FFN,
                "register_pairs": len(c.lanes), "row_sha256": self.port.row_fingerprint(c),
                "phase_ids": c.actions, "score_lanes": list(range(stock.SCORE, stock.SCORE + 7))}

    def weights(self):
        stock, c = self.port.stock, self.circuit
        first = self.specs["fraction"]["request"]
        wire = self.abi() | {"request": first | {"action": c.actions["fraction:terminal"]},
                             "terminal_action": c.actions["fraction:terminal"]}
        weights = self.port.packet_weights(c, wire, self.results)
        values = weights["attn_v"]
        for name, spec in self.specs.items():
            req = spec["request"]
            require(req["gain"] == first["gain"] and req["group"] == first["group"]
                    and req["tag_channel"] == len(req["fields"]), "Linked roles use incompatible packet values")
            values[req["group"] * stock.HEAD + req["tag_channel"], c.phase(f"{name}:terminal")] = 1
        return weights

    def stages(self, name):
        return tuple(f"{name}:{phase}" for phase in self.specs[name]["phase_ids"])

    def path(self, name, operands):
        if name == "hit" and self.short_hit:
            return tuple(f"{name}:{phase}" for phase in self.roles[name].path(operands))
        return self.stages(name)

    def entry(self, name, data):
        spec = self.specs[name]
        raw = self.roles[name].encode_feedback(data)
        shared = np.zeros_like(raw)
        shared[:2] = raw[:2]
        for key, lane in zip(spec["entry_fields"], spec["entry_lanes"], strict=True):
            shared[self.circuit.lane(self.registers[name][key])[0]] = raw[lane]
        return shared

    def cpu(self, name, operands, reverse, *, all_rows):
        c = self.circuit
        stages = self.path(name, operands)
        raw = self.entry(name, operands)
        data = {key: int(raw[c.lane(key)[0]] / self.port.STATE_GAIN) for key in self.registers[name].values()
                if raw[c.lane(key)[0]]}
        for phase, following in zip(stages, (*stages[1:], stages[-1]), strict=True):
            winner, output = c.ffn(phase, data, reverse, full=all_rows)
            require(winner == following, f"Linked {phase} selected {winner}")
            if phase != stages[-1]:
                data = output
        request = self.specs[name]["request"]
        used = request["tag_channel"]
        require(not any(data.get(key, 0) for key in self.results[used:]), "Linked role leaked a foreign output")
        packet = np.zeros(self.port.stock.HEAD, dtype="<f2")
        packet[:used] = [data.get(key, 0) / request["gain"] for key in self.results[:used]]
        packet[used] = 1
        return packet


def discharge(linked, pre, operands, invoke):
    graph = linked.roles["hit"]
    combat = graph.combat | {"source": graph.source}
    positions, memo, reused = Counter(), {}, Counter()

    def use(name, requests):
        keys = [(name, tuple(sorted(data.items()))) for data in requests]
        missing = {}
        for key, data in zip(keys, requests, strict=True):
            if key in memo or key in missing:
                reused[name] += 1
            elif name in ("ray", "fraction"):
                missing[key] = data
        if name not in ("ray", "fraction"):
            positions[name] += sum(len(linked.path(name, data)) for data in requests)
            return invoke(name, requests)
        if missing:
            rows = invoke(name, list(missing.values()))
            memo.update(zip(missing, rows, strict=True))
            positions[name] += len(missing) * len(linked.stages(name))
        return [memo[key] for key in keys]

    def one(name, data):
        return use(name, [data])[0]

    weapon = one("weapon", operands)
    require(weapon["discharge"] == 1 and weapon["shells"] == pre["player"]["shells"] - 1,
            "Live stock weapon did not admit the linked shot")

    def walk(current, endx, endy, origin):
        data = blockmap.ingress(combat, current, endx, endy, origin)
        return blockmap.cells(one("walk", data), data)

    def intersect(current, segments):
        batches = list(ray.batches(current, segments))
        roots = use("ray", [data for data, _ in batches])
        crossings, values = [], [-1] * len(segments)
        start = 0
        for record, (_, batch) in zip(roots, batches, strict=True):
            for i, (_, _, crosses, den, num) in enumerate(ray.results(record, len(batch)), start):
                if crosses:
                    crossings.append((i, (num, den)))
            start += len(batch)
        typed = [crossings[i:i + fraction.BATCH] for i in range(0, len(crossings), fraction.BATCH)]
        for group, terminal in zip(typed, use("fraction", [fraction.entries([pair for _, pair in x]) for x in typed]),
                                   strict=True):
            for (i, _), value in zip(group, fraction.fractions(terminal, len(group)), strict=True):
                values[i] = value
        return values

    def evaluate(live, factory):
        guest = blockmap.trace_world(factory, combat, walk, intersect=intersect,
                                     order=lambda _, candidates: order.ordered(candidates, lambda x: one("order", x)))
        return graph.discharge(live, lambda x: one("hit", x), world_factory=guest)

    cut, journal = world.apply_discharge(pre, combat, evaluate=evaluate)
    return cut, journal, weapon, dict(positions), dict(reused)


def run(args):
    linked = LinkedShot(args.study)
    graph = linked.roles["hit"]
    combat = graph.combat | {"source": graph.source}
    args.output.mkdir(parents=True, exist_ok=False)
    cases = {}
    pins = {name: transport.load_carry(args.carry / name, command) for name, command in combat_carry.ROUTES.items()}

    def play(invoke):
        for label, (pre, pin) in pins.items():
            player = pre["player"]
            operands = combat_weapon.carried_operands(pre, combat_carry.COAST, shells=player["shells"],
                                                       extralight=player["extralight"])
            journal_hash = sha256()

            def recorded(name, requests):
                results = invoke(name, requests)
                journal_hash.update(encode([name, requests, results]))
                return results

            start = perf_counter()
            cut, journal, terminal, positions, reused = discharge(linked, pre, operands, recorded)
            elapsed = perf_counter() - start
            require(operands == read(args.carry / label / f"{pre['epoch']}-weapon-input.json")
                    and terminal == read(args.carry / label / f"{pre['epoch']}-weapon-terminal.json"),
                    "Stock weapon terminal differs from the carried branch")
            require((cut, journal) == world.apply_discharge(pre, combat), f"Linked gameplay differs at {label}")
            native = transport.compare_native(pre, cut, journal, args.native_root / combat_carry.NATIVE_DIRECTORIES[label])
            cases[label] = {"pre_sha256": pin, "cut_sha256": digest(encode(cut)), "events_sha256": digest(encode(journal)),
                            "positions": positions, "memo_hits": reused, "guest_discharge_seconds": elapsed,
                            "weapon_terminal": terminal,
                            "ordered_packet_journal_sha256": journal_hash.hexdigest(),
                            "spawned_puffs": journal["puff_ids"], "native": native}
            for key, value in (("cut", cut), ("events", journal)):
                save_exact(args.output / f"{label}.{key}.json", encode(value))

    audited_roles = set()
    old_walk = blockmap.BlockmapGraph(args.study) if args.physical_from is None else None

    def cpu(name, requests):
        results = []
        for data in requests:
            role = linked.roles[name]
            full = name not in audited_roles
            expected = (old_walk if name == "walk" else role).packet(data, full=full)
            forward, reverse = (linked.cpu(name, data, order, all_rows=full) for order in (False, True))
            require(forward.tobytes() == reverse.tobytes() == expected.tobytes(), f"Linked {name} differs in F16")
            results.append(role.decode(forward))
            audited_roles.add(name)
        return results

    physical = args.physical_from is not None
    transport_pin = None
    if physical:
        sealed = read(args.physical_from / "linked.verified.json")
        require(not sealed["stock_execution_verified"] and encode(sealed["abi"]) == encode(linked.abi()),
                "Linked stock checkpoint differs from its CPU qualification")
        hardware(linked, args.output, play)
        physical_receipt = args.output / "transport.verified.json"
        transport_pin = digest(physical_receipt.read_bytes())
        require(sum(sum(case["positions"].values()) for case in cases.values())
                == read(physical_receipt)["position_total_both_branches"], "Role ledger omits charged positions")
        for label, result in cases.items():
            expected = sealed["cases"][label]
            require(all(result[key] == expected[key] for key in ("pre_sha256", "cut_sha256", "events_sha256", "weapon_terminal",
                                                                "positions", "memo_hits", "ordered_packet_journal_sha256")),
                    "Linked stock release changed")
    else:
        play(cpu)
    save_exact(args.output / "linked.verified.json", encode({
        "schema": "stock-linked-shotgun-v1", "stock_execution_verified": physical,
        "scope": "Six roles in one checkpoint, from live weapon transition through discharge cut",
        "cpu_audit": "Both FFN orders on all calls with full row banks on the first request per role",
        "whole_frame_stock_verified": False, "runtime_revision": stock_launcher.REVISION,
        "transport_receipt_sha256": transport_pin,
        "abi": linked.abi(), "cases": cases}))


def reference_language(api, base, output, env):
    log_path = output.with_suffix("").with_suffix(".stderr.log")
    with log_path.open("xb") as log:
        subprocess.run((api.BUS, "--reference", api.NATIVE.RUNTIME, base, output), check=True,
                       env=env, timeout=45, stdout=subprocess.DEVNULL, stderr=log,
                       creationflags=subprocess.CREATE_NO_WINDOW)
    require(f"using device CUDA0 ({transport.GPU})".encode() in log_path.read_bytes(),
            "Untouched language control missed the GTX 1080")
    return output, digest(output.read_bytes())


def prepare_language_control(output):
    api = import_module("stock_dispatch")
    base, _ = transport.pinned_model(api)
    env = api.environment()
    env.pop("QWENPU_RENDER_DEFER_LANGUAGE", None)
    with api.range_run.hardware_lock():
        return reference_language(api, base, output, env)


def hardware(linked, output, play, *, checkpoint=None, control=None, defer_language=False, bus=None):
    api = import_module("stock_dispatch")
    group = linked.specs["ray"]["request"]["group"]
    env = api.environment()
    env.pop("QWENPU_RENDER_DEFER_LANGUAGE", None)
    if defer_language:
        env["QWENPU_RENDER_DEFER_LANGUAGE"] = "1"
    prefix = output / "linked"
    if control is None:
        base, _ = transport.pinned_model(api)
    with (transport.stock_checkpoint(linked) if checkpoint is None else nullcontext(checkpoint)) as prepared:
        owner, model, shard, export_seconds = prepared
        require(owner is linked and model.is_file(), "Prepared discharge program changed before release")
        save_exact(output / "split-model.json", encode(shard))
        with api.range_run.hardware_lock(), patch.object(api, "environment", return_value=env):
            started = perf_counter()
            with (api.bus if bus is None else bus)(model, linked.circuit, prefix, wave_size=WAVE_WIDTH) as engine:
                load_seconds = perf_counter() - started
                positions, packets = [], []

                def invoke(name, requests):
                    landed = []
                    for stages, work in groupby(requests, key=lambda row: linked.path(name, row)):
                        same_path = list(work)
                        for start in range(0, len(same_path), WAVE_WIDTH):
                            raw = [linked.entry(name, data) for data in same_path[start:start + WAVE_WIDTH]]
                            first = engine.positions
                            for phase, following in zip(stages, (*stages[1:], stages[-1]), strict=True):
                                replies = engine.wave([(phase, row, phase == stages[-1]) for row in raw])
                                require(all(winner == following and np.isfinite(row).all() for winner, row in replies),
                                        f"Linked physical {phase} selected an unexpected action")
                                raw = [row for _, row in replies]
                            retained = list(range(first + (len(stages) - 1) * len(raw), engine.positions))
                            _, meta, values = transport.transport.retained(api, engine)
                            n = len(retained)
                            fresh = values[-n:]
                            require(meta[-n:, 0].tolist() == retained
                                    and np.all(meta[-n:, 4] == linked.circuit.actions[stages[-1]])
                                    and not fresh[:, :group].any(), "Linked physical output used stale or extra packets")
                            for packet in fresh[:, group]:
                                landed.append(linked.roles[name].decode(packet))
                            positions.extend(retained)
                            packets.append(fresh.tobytes())
                    return landed

                play(invoke)
                snapshot, meta, values = transport.transport.retained(api, engine)
                require(meta[:, 0].tolist() == positions and values.tobytes() == b"".join(packets),
                        "Linked cache differs from consumed live packets")
                charged, calls = engine.positions, engine.decode_calls
            if control is None:
                control = reference_language(api, base, output / "untouched.bus.json", env)

        stock_events = api.receipt(prefix.with_suffix(".bus.json"))
        untouched, control_pin = control
        require(digest(untouched.read_bytes()) == control_pin, "Independent discharge control changed before comparison")
        reference_events = api.receipt(untouched)
        receipt = stock_events["complete"]
        require(receipt["charged_positions"] == charged and receipt["parked_text_unchanged"]
                and receipt["deferred_language_handoff"] == defer_language
                and stock_events["parked"]["text"] == reference_events["parked"]["text"]
                and (defer_language or stock_events["handoff"] == reference_events["handoff"])
                and f"using device CUDA0 ({transport.GPU})".encode() in prefix.with_suffix(".stderr.log").read_bytes(),
                "Linked physical device, position, or language check failed")
    save_exact(prefix.with_suffix(".final.bin"), snapshot)
    save_exact(output / "transport.verified.json", encode({
        "runtime_revision": stock_launcher.REVISION, "gpu": transport.GPU, "stock_execution_verified": True,
        "base_checkpoint_sha256": stock_launcher.BASE_CHECKPOINT_SHA256,
        "position_total_both_branches": charged, "decode_calls": calls, "export_seconds": export_seconds,
        "bus_ready_seconds": load_seconds, "snapshot_sha256": digest(snapshot), "parked_text_unchanged": True,
        "untouched_bonsai_same_history": True, "untouched_bus_sha256": control_pin,
        "deferred_language_handoff": defer_language,
        "stock_bus_receipt_sha256": digest(prefix.with_suffix(".bus.json").read_bytes()),
        "model_sha256": shard["original_monolith_sha256"], "primary_shard_sha256": shard["primary"]["sha256"],
    }))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("study", "carry", "native-root", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--physical-from", type=Path)
    run(parser.parse_args())
