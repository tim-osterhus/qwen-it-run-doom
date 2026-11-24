"""Recover the missing E1M4 queue from a separate original-DEMO1 removal trace."""

import argparse
import gzip
import json
from pathlib import Path
import struct

from runtime import stock_launcher
from runtime.stock_session import digest, encode, read, require, save_exact


FRAME = 1020
DEMO_HEADER, COMMAND_WIDTH = 13, 4
CAPACITY = 128
MF_SPECIAL, MF_DROPPED = 1, 0x20000
EXCLUDED_TYPES = (56, 58)  # MT_INV, MT_INS in the pinned info.h
SPAWN_FIELDS = ("x", "y", "angle", "type", "options")
ITEM_FIELDS = ("slot", *SPAWN_FIELDS, "leveltime")
QUEUE_FIELDS = ("deathmatch", "head", "tail", "capacity", "queued", "oldest_queued_leveltime")
SCHEMA = "e1m4-respawn-prefix-carry-v1"
INPUT_PINS = {
    "iwad": "84c3a912f2973892a8025d09d65f5053b1ee2304968a5a172526d683a185b885",
    "demo1": "c82f7b398198e081b0157ce18ad954f2ccbbc73d444b321314ce7631bbf9f380",
    "demo1_through_1020": "33af43d41174b05de4e0cd829dc558d0c386a3f8224226d0c406e481222551f5",
    "e1m4_things": "2ed497e0b6a0e3de4207174ab2526fd6cd739ff845cd2d957e6898e72fbd6a53",
    "prefix_observation": "5c6b32425f12eff9ec43577f2785ae9d9ca029a89a531f0ea5ddd2fa01d7b0d8",
    "prefix_observer_exe": "500b51d3d98e2ce93fcdaff1a9a5739d9b6a9e0ef1d6bf2d6fb44e1c9eff57da",
    "prefix_observer_p_mobj.c": "4ae33d0e4ec9c5ad03a79b775dea8d2a39c520910f567d3b7a9af58e3ce1ab17",
    "prefix_observer_hook": "40e430877df0ab4d0065d6849efc5ddb78c07f0cffce1343011c7923b819a0a9",
    "p_mobj.c": "f563bcbd5b745615870f5677c3e159160bc617a481b8ac15888246ad79a93cb6",
    "p_mobj.h": "026f6c919e3bde6aca43e8b7860fc030bcc54f5e8a4963db278c6c7b58e2d518",
    "p_setup.c": "753cd533362a1ab25b4d5aac65d1550822ec4e6950abcda4fae7c5c8e13c144e",
    "info.h": "71e1e3468bf3782c64a7da62e0b48e6a9d733eeaf87d76fa4fbf54cee17ea1ff",
    "doomdata.h": "0de9cd1b14cb69a0b3c91bd1fe37f97382da34bfa7ee5f727438e5b5f0aefb2f",
    "g_game.c": "d9295b2ddf711dfce36e442adac187399c5bfd8cd04f26a00523085871335e01",
    "d_main.c": "30b58856944a048386172d8c88e1966fcffab385e5709689177c8b3aeda16d95",
    "p_tick.c": "dd41390bf531910ccd50f223dc8a01cb45299790c8ce9ef4f9adc6fa223dcd3f",
}
NATIVE_TRACE_SHA256 = "b26598fced9bdce006a7d8730997dabe4c9d5eb2c5e6182a10a771eceaf31c59"


def source_lumps(iwad):
    require(digest(iwad) == INPUT_PINS["iwad"], "Original IWAD pin differs")
    kind, count, directory = struct.unpack_from("<4sii", iwad)
    require(kind == b"IWAD", "Expected an IWAD directory")
    entries = list(struct.iter_unpack("<ii8s", iwad[directory:directory + 16 * count]))
    names = [entry[2].rstrip(b"\0") for entry in entries]
    things = names.index(b"E1M4") + 1
    require(names[things] == b"THINGS", "Missing E1M4 THINGS lump")
    payloads = []
    for index, pin in ((names.index(b"DEMO1"), "demo1"), (things, "e1m4_things")):
        offset, length, _ = entries[index]
        raw = iwad[offset:offset + length]
        require(digest(raw) == INPUT_PINS[pin], f"IWAD lump differs at {pin}")
        payloads.append(raw)
    demo, things = payloads
    return demo, list(struct.iter_unpack("<5h", things))


def packet_cursor(display):
    return DEMO_HEADER + (display - 1) * COMMAND_WIDTH


def verify_command(demo, display, command):
    offset = packet_cursor(display)
    require(command == [str(display), str(offset), str(COMMAND_WIDTH), demo[offset:offset + COMMAND_WIDTH].hex()],
            f"Original DEMO1 command offset or packet differs at display {display}")


def one(rows, tag):
    matching = [row[1:] for row in rows if row[0] == tag]
    require(len(matching) == 1, f"Expected one {tag} row")
    return matching[0]


def eligible(actor_type, flags):
    return bool(flags & MF_SPECIAL) and not flags & MF_DROPPED and actor_type not in EXCLUDED_TYPES


def empty_queue():
    return {"head": 0, "tail": 0, "capacity": CAPACITY, "queued": 0, "oldest_queued_leveltime": -1, "items": []}


def append_item(queue, spawn, leveltime):
    """Return the queue after the source P_RemoveMobj guarded write."""
    capacity, slot, tail = queue["capacity"], queue["head"], queue["tail"]
    head = (slot + 1) & (capacity - 1)
    item = {"slot": slot, **dict(zip(SPAWN_FIELDS, spawn, strict=True)), "leveltime": leveltime}
    items = [*queue["items"], item]
    if head == tail:
        tail = (tail + 1) & (capacity - 1)
        items.pop(0)
    return {"head": head, "tail": tail, "capacity": capacity, "queued": len(items),
            "oldest_queued_leveltime": items[0]["leveltime"], "items": items}


def derive(iwad, prefix, root=stock_launcher.ROOT):
    """Compute the supplement from removals and static spawn data before comparison."""
    anchor = json.loads(stock_launcher.read_pinned(root, stock_launcher.CARRY))
    require(anchor["epoch"] == FRAME + 1 and anchor["boundary"]["leveltime"] == FRAME
            and "item_respawn" not in anchor["tail_entry"], "Expected the accepted carry with the omitted queue")
    demo, things = source_lumps(iwad)
    require(digest(prefix) == INPUT_PINS["prefix_observation"], "Prefix removal observation pin differs")
    rows = [line.split() for line in prefix.decode("ascii").splitlines()]
    require(all(row[0] in ("B4_LOADED_DEMO", "N4_TIC", "FS_DEMO", "RF_END", "RF_HASH", "M3_PREFIX_REMOVE")
                for row in rows), "Prefix input must contain only removal observations and cut bindings")
    require(one(rows, "B4_LOADED_DEMO") == ["1", str(len(demo)), demo.hex()], "Observer loaded another demo")
    require([int(row[1]) for row in rows if row[0] == "N4_TIC"] == [FRAME, FRAME + 1], "Unexpected prefix cut")
    commands = [row[1:] for row in rows if row[0] == "FS_DEMO"]
    for display, command in zip((FRAME, FRAME + 1), commands, strict=True):
        verify_command(demo, display, command)
    cut = packet_cursor(FRAME + 1)
    require(cut == anchor["demo"]["offset"] and digest(demo[:cut]) == INPUT_PINS["demo1_through_1020"],
            "Original DEMO1 prefix does not reach the accepted carry cursor")
    display, indexed = one(rows, "RF_END")
    require(int(display) == FRAME and bytes.fromhex(indexed) == stock_launcher.read_pinned(root, stock_launcher.INDEXED),
            "Original-DEMO1 prefix does not reproduce the accepted indexed display")
    # In this fixture the game never drains the ring. Removal still writes it.
    require(demo[4] == anchor["tail_entry"]["deathmatch"] == 0, "Expected single-player queue semantics")
    queue = empty_queue()
    previous = -1
    removals, drops, indices = 0, 0, []
    for row in rows:
        if row[0] != "M3_PREFIX_REMOVE":
            continue
        leveltime, actor_type, flags, index, x, y, doomednum = map(int, row[1:])
        require(0 <= leveltime < FRAME and leveltime >= previous, "Prefix removal time is outside event order")
        previous = leveltime
        removals += 1
        drops += bool(flags & MF_SPECIAL and flags & MF_DROPPED)
        if eligible(actor_type, flags):
            require(0 <= index < len(things), "Eligible removal lacks its E1M4 THINGS index")
            spawn = things[index]
            require((spawn[0], spawn[1], spawn[3]) == (x, y, doomednum),
                    "E1M4 THINGS entry differs from the removed object's spawn identity")
            queue = append_item(queue, spawn, leveltime)
            indices.append(index)

    return {"schema": SCHEMA, "frame": FRAME, "ingress_display": FRAME + 1, "deathmatch": 0,
            "authority": "separate-native-prefix-removal-observer", "queue": queue,
            "source_sha256": INPUT_PINS | {"stock_carry": stock_launcher.ANCHOR_PINS[stock_launcher.CARRY],
                                          "stock_indexed": stock_launcher.ANCHOR_PINS[stock_launcher.INDEXED]},
            "last_executed_offset": packet_cursor(FRAME), "next_command_offset": cut,
            "removals_observed": removals, "dropped_special_removals_excluded": drops, "things_indices": indices}


def observed_cuts(trace, recipient):
    points = {(recipient - 1, "tick-after"), (recipient, "tick-before")}
    queues = {key: {} for key in points}
    items = {key: [] for key in points}
    display = None
    with gzip.open(trace, "rt", encoding="ascii") as source:
        for line in source:
            tag, *fields = line.split()
            if tag == "N4_TIC":
                display = int(fields[0])
                if display > recipient:
                    break
            elif tag == "B4_LOADED_DEMO":
                from_iwad, size, encoded = fields
                demo = bytes.fromhex(encoded)
                require(from_iwad == "1" and int(size) == len(demo)
                        and digest(demo[:packet_cursor(recipient)]) == INPUT_PINS["demo1_through_1020"],
                        "Comparison run uses another DEMO1 prefix")
            elif tag in ("N4_TAIL_RESPAWN", "B4_RESPAWN_ITEM") and (key := (display, fields[0])) in points:
                if tag == "N4_TAIL_RESPAWN":
                    require(not queues[key], f"Duplicate queue metadata at {key}")
                    queues[key] = dict(zip(QUEUE_FIELDS, map(int, fields[1:]), strict=True))
                else:
                    items[key].append(dict(zip(ITEM_FIELDS, map(int, fields[1:]), strict=True)))
    return {key: queue | {"items": items[key]} for key, queue in queues.items()}


def compare(publication, trace):
    """Compare an already published supplement to two adjacent native cuts."""
    receipt = read(publication)
    pin = digest(trace.read_bytes())
    require(receipt["schema"] == SCHEMA and receipt["ingress_display"] == FRAME + 1
            and receipt["source_sha256"]["prefix_observation"] == INPUT_PINS["prefix_observation"],
            "Unexpected queue publication")
    require(pin == NATIVE_TRACE_SHA256, "Native comparison trace pin differs")
    proposed = receipt["queue"] | {"deathmatch": receipt["deathmatch"]}
    cuts = observed_cuts(trace, FRAME + 1)
    require(all(queue == proposed for queue in cuts.values()), "Published queue differs at the native carry cuts")
    items = [item | {"leveltime": item["leveltime"] + 1} for item in proposed["items"]]
    shifted = proposed | {"items": items, "oldest_queued_leveltime": items[0]["leveltime"]}
    require(all(queue != shifted for queue in cuts.values()), "Queue comparison admitted display-number timestamps")
    return {"schema": "e1m4-respawn-prefix-comparison-v1", "publication_sha256": digest(publication.read_bytes()),
            "native_trace_sha256": pin, "exact_cuts": [list(key) for key in sorted(cuts)],
            "display_number_instead_of_leveltime_rejected": True}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    command = cli.add_subparsers(dest="action", required=True)
    derive_cli = command.add_parser("derive")
    compare_cli = command.add_parser("compare")
    for name in ("iwad", "prefix", "output"):
        derive_cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("publication", "trace", "output"):
        compare_cli.add_argument(f"--{name}", type=Path, required=True)
    args = cli.parse_args()
    result = (derive(args.iwad.read_bytes(), args.prefix.read_bytes()) if args.action == "derive"
              else compare(args.publication, args.trace))
    save_exact(args.output, encode(result))


if __name__ == "__main__":
    main()
