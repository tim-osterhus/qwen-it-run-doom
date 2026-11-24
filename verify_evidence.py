"""Verify the captured CPU continuation and the independent PrBoom+ trace."""

from collections import defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import struct

EVIDENCE = Path(__file__).resolve().parent / "evidence"
PIXELS = 80 * 50
STORE = struct.Struct("<HHB")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pinned(path, expected_sha):
    data = path.read_bytes()
    require(sha256(data).hexdigest() == expected_sha, f"Digest differs for {path.name}")
    return data


def native_tics(trace):
    tics = {}
    rows = None
    for line in gzip.decompress(trace).decode("latin-1").splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "N4_TIC":
            rows = tics.setdefault(int(fields[1]), [])
        elif rows is not None:
            rows.append(fields)
    return tics


def one(rows, tag):
    fields, = [row[1:] for row in rows if row[0] == tag]
    return fields


def store_order(stores):
    order = defaultdict(list)
    for draw, address, color in stores:
        require(0 <= address < PIXELS, f"Store out of range at {address}")
        order[address].append((draw, color))
    return order


def verify_tic(root, receipt, rows, parent):
    tic = receipt["frame"]
    pre = json.loads(pinned(root / f"{tic}-pre.cpu.json", receipt["prestate_sha256"]))
    post = json.loads(pinned(root / f"{tic}-post.cpu.json", receipt["poststate_sha256"]))
    require(pre["epoch"] == tic == post["epoch"], f"Tic {tic} state epoch differs")
    if parent is not None:
        require(pre["provenance"]["source_sha256"]["cpu_poststate"] == parent["poststate_sha256"],
                f"Tic {tic} used a stale parent")
    require(one(rows, "FS_DEMO") == [str(tic), str(receipt["command_offset"]), "4", receipt["command_hex"]],
            f"Tic {tic} native input differs")
    command = post["demo"]["command"]
    require(command["angleturn"] % 256 == 0, f"Tic {tic} turn is outside the short-tic format")
    packet = struct.pack("<bbbB", command["forwardmove"], command["sidemove"], command["angleturn"] // 256,
                         command["buttons"])
    require(packet.hex() == receipt["command_hex"] and post["demo"]["offset"] == receipt["command_offset"] + 4,
            f"Tic {tic} CPU input differs")

    cpu = json.loads((root / f"{tic}-ticker.cpu.json").read_bytes())["trace"]
    dispatch = [[int(row[2]), row[3]] for row in rows if row[:2] == ["FS_CALL", "before"]]
    require(dispatch == cpu["dispatch_order"] and len(dispatch) == receipt["thinker_dispatches"],
            f"Tic {tic} dispatch order differs")
    for tag, key in (("TT_ENTER_STATE", "state_entries"), ("B4_PSPRITE_ENTRY", "psprite_entries")):
        events = [list(map(int, row[1:])) for row in rows if row[0] == tag]
        require(events == cpu[key], f"Tic {tic} {key} differs")
    tick_end = rows.index(next(row for row in rows if row[:2] == ["FS_RNG", "tick-after"]))
    rng = [list(map(int, (*row[1:4], row[-1]))) for row in rows[:tick_end] if row[0] == "FS_RAND"]
    require(rng == cpu["rng_events"] and len(rng) == receipt["rng_draws"], f"Tic {tic} RNG order differs")

    render = receipt["render"]
    draws = json.loads(pinned(root / f"{tic}-draws.json", render["draws_sha256"]))
    require(len(draws) == render["draws"], f"Tic {tic} draw count differs")
    raw_stores = pinned(root / f"{tic}-stores.bin", render["stores_sha256"])
    stores = list(STORE.iter_unpack(raw_stores))
    native = [(int(row[1]), int(row[3]), int(row[4])) for row in rows if row[0] == "RF_W" and row[5] == "-1"]
    order = store_order(stores)
    require(len(stores) == render["stores"] and order == store_order(native) and len(order) == PIXELS,
            f"Tic {tic} framebuffer store order differs")
    frame = bytearray(PIXELS)
    for _, address, color in stores:
        frame[address] = color
    output = pinned(root / f"{tic}.indexed", render["indexed_sha256"])
    epoch, indexed = one(rows, "RF_END")
    require(int(epoch) == tic and frame == output == bytes.fromhex(indexed), f"Tic {tic} framebuffer differs")
    return output


def verify(root=EVIDENCE):
    evidence = json.loads((root / "two-command.json").read_bytes())
    tics = native_tics(pinned(root / "trace.native.log.gz", evidence["native_trace_sha256"]))
    parent = None
    frames = []
    for receipt in evidence["frames"]:
        tic = receipt["frame"]
        frames.append((tic, verify_tic(root, receipt, tics[tic], parent)))
        parent = receipt
    require([tic for tic, _ in frames] == [1021, 1022], "Expected two consecutive input tics")
    for name, control in evidence["branch_controls"].items():
        alternate = (root / f"{name}-1022.indexed").read_bytes()
        difference = sum(a != b for a, b in zip(frames[-1][1], alternate, strict=True))
        require(difference == control["frame_1022_different_pixels"] and difference > 0,
                f"Unexpected control difference for {name}")
    return [tic for tic, _ in frames]


if __name__ == "__main__":
    for tic in verify():
        print(f"Tic {tic}: verified CPU carry, thinker and RNG order, and {PIXELS} indexed pixels")
