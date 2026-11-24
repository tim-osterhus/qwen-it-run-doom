"""CPU-evaluate the stock visplane directory and sweep from retained clip tiles."""

from itertools import groupby
import json
from pathlib import Path
import sys

import numpy as np

from runtime.build_forward_turn import digest, require, save_json, sparse_rows


class PlaneSweep:
    def __init__(self, plane_sources):
        live_output = Path(plane_sources).resolve() / "live_output"
        sys.path.insert(0, str(live_output))
        import journal

        require(Path(journal.__file__).resolve().parent == live_output, "Wrong plane journal compiler")
        self.journal = journal
        self.directory = journal.fused
        self.sweep = self.directory.d.sweep
        self.dir_circuit = self.directory.build()
        self.dir_wire = self.directory.abi(self.dir_circuit)
        self.sweep_circuit = self.sweep.build()
        self.sweep_wire = self.sweep.abi(self.sweep_circuit)

    def fragments(self, tiles):
        """Collect each checked interval and its valid F16 plane marks."""
        width, height = self.sweep.WIDTH, self.sweep.HEIGHT
        for expected_id, (fragment, group) in enumerate(groupby(tiles, key=lambda tile: tile["fragment"]), 1):
            group = list(group)
            first_tile = group[0]
            seg, first, end = (first_tile[key] for key in ("segment", "first", "end"))
            checks = first_tile["plane_checks"]
            require(fragment == expected_id and 0 <= first < end <= width, "Invalid clip fragment interval")
            require(set(checks) == set(self.directory.SIDES) and all(flag in (0, 1) for flag in checks.values()),
                    f"Invalid live plane check flags for fragment {fragment}")
            patches = {side: {} for side in self.directory.SIDES}
            starts = range(first // 8 * 8, end, 8)
            for column, tile in zip(starts, group, strict=True):
                require((seg, first, end, column, checks) == tuple(tile[key] for key in
                        ("segment", "first", "end", "tile_first", "plane_checks")),
                        f"Clip tile geometry or checks disagree in fragment {fragment}")
                selected = [int(first <= column + lane < end) for lane in range(8)]
                done = column + 8 >= end
                require(tile["selected"] == selected and tile["fragment_done"] == int(done)
                        and (done or tile["next_tile"] == column + 8), f"Invalid clip tile route at x={column}")
                words = np.asarray(tile["output"], dtype=np.float32)
                require(words.shape == (104,) and np.all((0 <= words) & (words <= height + 1))
                        and np.array_equal(words, words.astype(np.uint8)), f"Invalid clip lanes at x={column}")
                edges = words.astype(np.uint8).reshape(13, 8)
                for side, offset in (("ceiling", 9), ("floor", 11)):
                    for lane, (lo, hi) in enumerate(edges[offset:offset + 2].T.tolist()):
                        if lo <= hi:
                            require(checks[side] and selected[lane] and 1 <= lo <= hi <= height,
                                    f"Invalid {side} plane mark at x={column + lane}")
                            patches[side][column + lane] = (lo - 1, hi - 1)
                        else:
                            require((lo, hi) == (height + 1, 0), f"Invalid empty {side} mark at x={column + lane}")
            yield self.journal.Fragment(fragment, seg, first, end, checks, patches)

    def directory_packets(self, events, reverse):
        fused = self.directory
        memory, patches = {}, {}
        entries, tape, packets, ledger, planes = [], [], [], [], []
        positions = 0

        def dispatch(port, fields, **binding):
            nonlocal memory, positions
            actual, memory, route = fused.run(self.dir_circuit, memory, port, fields, reverse=reverse, full=True)
            require(actual is not None, f"Plane directory rejected {port} after {memory.get('count', 0)} allocations")
            packet = fused.publication_bytes(actual)
            result = fused.decode_publication(np.frombuffer(packet, dtype="<f2"))
            if port != "flush":
                entries.append(fused.raw_entry(self.dir_wire, port, fields))
                tape.append(self.dir_circuit.actions[port])
            positions += len(route)
            packets.append(packet)
            ledger.append({"port": port, "route": route, "terminal_position": positions - 1,
                           "publication": result, "state_sha256": digest(json.dumps(memory, sort_keys=True).encode()),
                           **binding})
            return result

        for event in events:
            result = dispatch(event.port, event.operands, leaf=event.leaf, fragment=event.fragment)
            require(result["selected"] == 1, f"Plane directory did not accept leaf or fragment {event.fragment}")
            for side in fused.SIDES:
                if event.leaf is not None:
                    require(bool(result[f"leaf_{side}"]) == bool(event.operands[f"{side}_find"]),
                            f"Plane lookup differs for leaf {event.leaf}, {side}")
                if event.fragment is not None:
                    require(bool(result[f"range_{side}"]) == bool(event.operands[f"{side}_check"]),
                            f"Plane check differs for fragment {event.fragment}, {side}")
            fused.bind_marks(patches, result, event.patches)

        for _ in range(fused.d.SLOTS + 1):
            result = dispatch("flush", {})
            plane = fused.flush_entry(patches, result)
            if plane is None:
                break
            planes.append(plane)
        else:
            raise ValueError("Plane directory did not complete its flush")

        ids = [plane[0] for plane in planes]
        require(len(ids) == len(set(ids)) and set(ids) == patches.keys(), "Plane flush did not cover exactly the marked slots")
        incoming_marks = sum(len(bounds) for event in events for bounds in event.patches.values())
        require(sum(map(len, patches.values())) == incoming_marks, "Plane directory did not consume every clip mark")
        for identifier, bounds in patches.items():
            require(fused.d.mask_for(memory, identifier) == sum(1 << column for column in bounds),
                    f"Plane {identifier} directory occupancy differs from its bound clip marks")
        return planes, entries, bytes(tape), packets, ledger, positions

    def sweep_packets(self, scene, planes):
        sky_texture = scene.map.texture_names.index("SKY1")
        entries, packets, ledger, commands = [], [], [], []
        positions = 0
        for identifier, key, operands in planes:
            first, route, columns = self.sweep.run(self.sweep_circuit, operands, full=True)
            second, reverse_route, reverse_columns = self.sweep.run(self.sweep_circuit, operands, reverse=True, full=True)
            require(first is not None and second is not None, f"Sweep rejected plane {identifier}")
            require((route, columns) == (reverse_route, reverse_columns) and first.tobytes() == second.tobytes(),
                    f"Sweep terminal differs by accumulation order for plane {identifier}")
            height, picture, light, _ = key
            sky = picture == self.directory.d.SKYFLAT
            metadata = (None, sky_texture, 0) if sky else (height, picture, light)
            bounds = [(operands[f"top_{x}"], operands[f"bottom_{x}"]) for x in range(self.sweep.COLUMNS)]
            require(bounds[-1] == self.sweep.EMPTY, f"Invalid sentinel for plane {identifier}")
            if sky:
                expected_columns = [x for x, bound in enumerate(bounds) if bound != self.sweep.EMPTY]
            else:
                previous = [self.sweep.EMPTY, *bounds[:-1]]
                expected_columns = [x for x, (before, after) in enumerate(zip(previous, bounds, strict=True))
                                    if before != after]
            require(columns == expected_columns, f"Unexpected sweep column sequence for plane {identifier}")
            triples = self.sweep.commands(first)
            entries.append(self.journal.p.encode_feedback(self.sweep_wire, operands).tobytes())
            packets.append(first.tobytes())
            ledger.append({"plane_id": identifier, "key": key, "sky": sky, "columns": columns,
                           "route": route, "positions": len(route), "terminal_position": positions + len(route) - 1,
                           "first_command": len(commands), "commands": len(triples)})
            positions += len(route)
            commands.extend((*triple, *metadata) for triple in triples)
        return commands, entries, packets, ledger, positions

    def run(self, scene, leaf_events, tiles, output):
        require(scene.map.skyflat == self.directory.d.SKYFLAT, "Wrong WAD sky flat for the plane directory")
        fragments = list(self.fragments(tiles))
        report = {"leaf_events": leaf_events, "range_count": len(fragments)}
        events = list(self.journal.directory_events(scene, report, fragments, production=True))
        directory = self.directory_packets(events, False)
        require(directory == self.directory_packets(events, True), "Plane directory differs by accumulation order")
        planes, dir_entries, tape, dir_packets, dir_ledger, dir_positions = directory
        commands, sweep_entries, sweep_packets, sweep_ledger, sweep_positions = self.sweep_packets(scene, planes)

        stages = {}
        for name, circuit, wire, entries, packets, ledger, positions in (
            ("directory", self.dir_circuit, self.dir_wire, dir_entries, dir_packets, dir_ledger, dir_positions),
            ("sweep", self.sweep_circuit, self.sweep_wire, sweep_entries, sweep_packets, sweep_ledger, sweep_positions),
        ):
            save_json(output / f"{name}.abi.json", wire)
            sparse_rows(output / f"{name}.rows.json", circuit, wire, compact_abi=True)
            (output / f"{name}.inputs.f32").write_bytes(b"".join(entries))
            terminal = b"".join(packets)
            (output / f"{name}.cpu-outputs.f16").write_bytes(terminal)
            save_json(output / f"{name}.ledger.json", ledger)
            stages[name] = {"ffn_rows": wire["ffn_rows"], "row_sha256": wire["row_sha256"],
                            "batches": len(entries), "positions": positions, "retained_packets": len(packets),
                            "terminal_f16_sha256": digest(terminal)}
        (output / "directory.event-actions.bin").write_bytes(tape)
        save_json(output / "sweep.commands.json", commands)
        return commands, stages, {
            "leaves": len(leaf_events), "fragments": len(fragments), "clip_tiles": len(tiles),
            "allocations": dir_ledger[-1]["publication"]["count"],
            "marked_columns": sum(len(patch) for fragment in fragments for patch in fragment.patches.values()),
            "checks_without_marks": sum(fragment.checks[side] and not fragment.patches[side]
                                        for fragment in fragments for side in self.directory.SIDES),
            "flush_order": [identifier for identifier, _, _ in planes], "flush_keys": [key for _, key, _ in planes],
            "sentinel_planes": [row["plane_id"] for row in sweep_ledger if self.sweep.WIDTH in row["columns"]],
            "sweep_commands_sha256": digest((output / "sweep.commands.json").read_bytes()),
        }
