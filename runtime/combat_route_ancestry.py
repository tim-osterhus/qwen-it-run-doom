"""Replay the E1M4 route in a fresh PrBoom+ CPU shadow and bind its stock anchor."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import os
from pathlib import Path
import shutil
import struct
import subprocess
from tempfile import TemporaryDirectory

from runtime import combat_queue_carry, combat_route_carry, navigation_native, stock_launcher
from runtime.stock_session import digest, encode, read, require, save_exact


ANCHOR = 1020
FIRST = ANCHOR + 1
LAST = 1148
PROJECTILE_DISPLAY = 1136
IMP = 29
ENGINE_PINS = {
    "prboom-plus.exe": (
        "358ab7fb851180b75fae11ad14de0ec28374c8cc9e5d6f4e8cda86e7daea4b57",
        "8d3bca24c97261473f673b3bb43e3b7368936c46b9f56c365309287b04973058",  # Buffered observer stdout.
        "e64214368cf3770055cf571a77c88cd3f0b476a48a5646cdd951eb450ff85ba6",  # Observer through display 1172.
    ),
    "prboom-plus.wad": ("29e6e18023cf39319f9984107f5f0f796b2593b1c3a55fc79adf3ae12498a6ce",),
    "SDL2.dll": ("58f0a2af6653445b48e58ace6890fbe237bf76452c9743e800358d6b935ded64",),
}
CONFIG = "screenblocks 11\nuncapped_framerate 0\nrender_wipescreen 0\n"
TAGS = (b"N4_", b"FS_", b"TT_", b"LF_", b"RF_", b"RJ_", b"OR_", b"B4_", b"FP_", b"M3_")


def patched_iwad(iwad, commands):
    original, _ = combat_queue_carry.source_lumps(iwad)
    _, count, directory = struct.unpack_from("<4sii", iwad)
    (offset,) = (offset for offset, _, name in struct.iter_unpack("<ii8s", iwad[directory:directory + 16 * count])
                 if name.rstrip(b"\0") == b"DEMO1")
    cut = combat_queue_carry.packet_cursor(FIRST)
    require(digest(original[:cut]) == combat_queue_carry.INPUT_PINS["demo1_through_1020"],
            "Source IWAD does not contain the accepted command prefix")
    require(isinstance(commands, list) and 1 <= len(commands) <= LAST - ANCHOR,
            "Supply a JSON list of one to 128 commands beginning at display 1021")
    for command in commands:
        stock_launcher.command_fields(command)
    replacement = bytes.fromhex("".join(commands))
    demo = original[:cut] + replacement + bytes(len(original) - cut - len(replacement) - 1) + b"\x80"
    return iwad[:offset] + demo + iwad[offset + len(original):], original, demo


def run_engine(engine, iwad, output, last):
    """Start one bounded CPU timedemo in an isolated directory."""
    require(engine.name == "prboom-plus.exe", "Expected the pinned PrBoom+ observer executable")
    with TemporaryDirectory(prefix="e1m4-cpu-shadow-") as scratch:
        scratch = Path(scratch)
        pins = {}
        for name, expected in ENGINE_PINS.items():
            source = engine.parent / name
            staged = scratch / name
            shutil.copyfile(source, staged)
            pin = digest(staged.read_bytes())
            require(pin in expected, f"PrBoom+ shadow input differs at {name}")
            pins[name] = pin
        config, wad = scratch / "shadow.cfg", scratch / "shadow.wad"
        config.write_text(CONFIG, encoding="ascii")
        wad.write_bytes(iwad)
        env = {k: v for k, v in os.environ.items() if not k.startswith(("STRIP8_", "TT_", "LF_", "OR_", "SDL_"))}
        env.update(SDL_VIDEODRIVER="dummy", SDL_RENDER_DRIVER="software", STRIP8_FRAME=str(ANCHOR), STRIP8_STATE="1")
        argv = [str(scratch / engine.name), "-config", str(config), "-iwad", str(wad), "-geom", "80x50w",
                "-vidmode", "8bit", "-timedemo", "demo1", "-nosound", "-nomouse", "-nojoy", "-noautoload", "-nolauncher"]
        raw = scratch / "engine.log"
        with raw.open("wb") as file:
            result = subprocess.run(argv, cwd=scratch, env=env, stdout=file, stderr=subprocess.STDOUT, timeout=600,
                                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        require(result.returncode == 0, f"PrBoom+ shadow exited with status {result.returncode}")
        require(raw.stat().st_size <= 512 * 1024**2, "PrBoom+ shadow log exceeds 512 MiB")
        trace = scratch / "shadow.log.gz"
        with raw.open("rb") as source, trace.open("wb") as file:
            with gzip.GzipFile(filename="", mode="wb", fileobj=file, compresslevel=1, mtime=0) as target:
                for row in source:
                    if row.startswith(b"N4_TIC ") and int(row.split()[1]) > last:
                        break
                    if row.startswith(TAGS):
                        target.write(row.rstrip(b"\r\n") + b"\n")
        with output.open("xb") as target, trace.open("rb") as source:
            shutil.copyfileobj(source, target)
    return pins


def trace_blocks(path, last):
    display, rows = None, []
    with gzip.open(path, "rt", encoding="ascii") as source:
        for line in source:
            if line.startswith("N4_TIC "):
                yield display, rows
                display, rows = int(line.split()[1]), []
                if display > last:
                    return
            rows.append(line.split())
    yield display, rows


def anchor_binding(check, stock, previous, current, demo, queue, weapon):
    anchor, _ = stock_launcher.read_anchor(stock)
    native, window = check.native, check.window
    root_pins = stock_launcher.ANCHOR_PINS
    indexed = window.frame_bytes(previous, "RF_END", ANCHOR)
    require(indexed == stock_launcher.read_pinned(stock, stock_launcher.INDEXED), "CPU shadow differs at accepted frame 1020")
    check.validate_links(anchor)
    tables = native.oracle.TIC["parse_tables"](current, window.load_rom())
    native.compare_snapshot(anchor, current, "tick-before", tables)
    native.compare_source_carry(anchor, current)
    native.compare_view(anchor, previous)
    native.compare_scratch_and_tail(anchor, previous, "display-after")
    native.compare_animation(anchor, current, "tick-before")
    offset = combat_queue_carry.packet_cursor(FIRST)
    command = demo[offset:offset + 4].hex()
    effective = {"bytes": command, "command": stock_launcher.command_fields(command)}
    native.compare_demo(anchor | {"demo": anchor["demo"] | effective}, current, "tick-before", FIRST)
    priority, last_attackdown, *_ = native.integers(current, "N4_TAIL_FACE", "before")
    require(anchor["tail_entry"]["face"] == {"priority": priority, "last_attackdown": last_attackdown},
            "CPU shadow face state differs at accepted ingress")
    require(queue["schema"] == combat_queue_carry.SCHEMA and queue["frame"] == ANCHOR
            and queue["source_sha256"]["stock_carry"] == root_pins[stock_launcher.CARRY]
            and combat_route_carry.native_queue(current, "tick-before") == queue["queue"] | {"deathmatch": queue["deathmatch"]},
            "CPU shadow respawn queue differs from the independently recovered complement")
    player = native.integers(current, "FP_PLAYER", "before")
    require(weapon["source_sha256"]["stock_carry"] == root_pins[stock_launcher.CARRY]
            and player[:2] == [weapon["weapon"]["shells"], weapon["weapon"]["extralight"]],
            "CPU shadow shells or light differ from the independently recovered complement")
    return anchor


def normalized_rows(rows):
    for row in rows:
        if row[0] == "FS_RNG":
            yield row[:4]
        elif row[0] == "FS_RAND":
            yield [*row[:4], row[-1]]
        else:
            yield row


def fingerprint(rows):
    sha = sha256()
    for row in normalized_rows(rows):
        sha.update((" ".join(row) + "\n").encode("ascii"))
    return sha.hexdigest()


def carried_rng(rows, accepted_rng, *, check_words=False):
    """Rebase compatibility draw journals onto the accepted seed words."""
    live = accepted_rng | {"seeds": accepted_rng["seeds"].copy()}
    events = []
    ticker_exit = None
    for row in rows:
        if row[:2] == ["FS_RNG", "tick-after"]:
            require([live["rndindex"], live["prndindex"]] == list(map(int, row[2:4])), "Carried indices differ at ticker exit")
            if check_words:
                require(live["seeds"] == list(map(int, row[4:])), "Process-local seeds differ at ticker exit")
            ticker_exit = live | {"seeds": live["seeds"].copy()}
        elif row[0] == "FS_RAND":
            requested, bank, index, native_old, native_new, value = map(int, row[1:])
            field = "prndindex" if requested == 48 else "rndindex"
            require(bank == (48 if requested == 48 else 49) and index == (live[field] + 1) & 255,
                    "Source draw does not continue the accepted compatibility index")
            old = live["seeds"][bank]
            new = (old * 1664525 + 221297 + bank * 2) & 0xffffffff
            if check_words:
                require((old, new) == (native_old, native_new), "Process-local seed recurrence differs")
            live["seeds"][bank], live[field] = new, index
            events.append([requested, bank, index, old, new, value])
    require(ticker_exit is not None, "Missing source ticker RNG boundary")
    return live, ticker_exit, events


def imp_state(check, rows):
    raw = next((row[2:] for row in rows if row[:3] == ["FS_ACTOR", "tick-after", str(IMP)]), None)
    return check.native.oracle.numeric("ACTOR", raw) if raw else None


def focus_cut(check, rows, tables, accepted_rng, point):
    native = check.native
    values = combat_route_carry.values
    select = combat_route_carry.rows
    actors = native.oracle.TIC["actor"](rows, point, tables["mobj_info"])
    metadata = {int(who): dict(zip(("prev", "next", "references"), values(fields), strict=True))
                for who, *fields in select(rows, "TT_LINK", point)}
    kinds = {who: "mobj" for who in actors}
    kinds.update({int(row[0]): "strobe" for row in select(rows, "FS_STROBE", point)})
    kinds.update({int(who): "delayed-remove" if int(removed) else "other"
                  for who, removed in select(rows, "FS_OTHER", point)})
    require(kinds.keys() == metadata.keys(), "CPU shadow cut does not cover the thinker list")
    return {
        "actors": actors,
        "thinker_links": {who: metadata[who] | {"kind": kinds[who]} for who in metadata},
        "sentinel": dict(zip(("prev", "next"), combat_route_carry.one(rows, "TT_CAP", point), strict=True)),
        "block_heads": {int(cell): int(head) for cell, head in select(rows, "TT_BLOCK", point)},
        "sectors": {int(row[0]): native.oracle.numeric("SECTOR", row) for row in select(rows, "FS_SECTOR", point)},
        "rng": accepted_rng,
        "queue": combat_route_carry.native_queue(rows, point),
    }


def inspect_shadow(study, trace, original, demo, queue, weapon, last, stock=stock_launcher.ROOT):
    """Derive a receipt and terminal actor cut from the fresh process, before reference comparison."""
    check = navigation_native._oracle(study)
    window = check.window
    rom = window.load_rom()
    frames = trace_blocks(trace, last)
    no_frame, preamble = next(frames)
    from_iwad, size, encoded = window.one(preamble, "B4_LOADED_DEMO")
    require(no_frame is None and from_iwad == "1" and int(size) == len(demo) and bytes.fromhex(encoded) == demo,
            "Fresh PrBoom+ process played a different IWAD command stream")
    display, previous = next(frames)
    require(display == ANCHOR, "CPU shadow did not retain the stock anchor display")
    window.observe_command(previous, original, demo, display)
    local_rng, _ = window.rng(previous, rom, display, None)
    window.state(previous, display)
    image = window.frame_bytes(previous, "RF_END", display)
    summaries = {display: {"trace_sha256": fingerprint(previous), "indexed_sha256": digest(image),
                           "imp": imp_state(check, previous)}}
    links = combat_route_carry.thinker_links(previous, "tick-after")
    high_id = max(links)
    retired = set()
    totals = Counter()
    focus = {}
    journal = {}
    for expected, (display, rows) in zip(range(FIRST, last + 1), frames, strict=True):
        require(display == expected, f"Missing consecutive CPU shadow display {expected}")
        if display == FIRST:
            anchor = anchor_binding(check, stock, previous, rows, demo, queue, weapon)
            accepted_rng = anchor["rng"]
        window.observe_command(rows, original, demo, display)
        local_rng, rng_info = window.rng(rows, rom, display, local_rng)
        before_rng = accepted_rng
        accepted_rng, ticker_rng, events = carried_rng(rows, before_rng)
        require(rng_info["entry_indices"] == [before_rng["rndindex"], before_rng["prndindex"]],
                f"Accepted compatibility indices fail to carry into {display}")
        state = window.state(rows, display)
        totals.update(state["dispatches_by_kind"])
        require(combat_route_carry.thinker_links(rows, "tick-before") == links,
                f"Thinker links failed to carry into {display}")
        links_after = combat_route_carry.thinker_links(rows, "tick-after")
        new_retirements = {int(row[1]) for row in rows if row[0] == "B4_THINKER_FREE"}
        new_ids = sorted(links_after.keys() - links.keys())
        require(not (links_after.keys() & (retired | new_retirements)) and all(who > high_id for who in new_ids),
                f"Thinker ID reused on display {display}")
        high_id = max([high_id, *new_ids, *new_retirements])
        links = links_after
        retired.update(new_retirements)
        require(window.frame_bytes(rows, "RF_BEGIN", display) == image, f"Indexed carry differs before {display}")
        image = window.frame_bytes(rows, "RF_END", display)
        require(window.one(rows, "RF_HASH") == [str(display), window.fnv64(image)], f"Indexed bytes differ at {display}")
        summaries[display] = {"trace_sha256": fingerprint(rows), "indexed_sha256": digest(image),
                              "thinkers": state["thinkers"], "dispatches_by_kind": state["dispatches_by_kind"],
                              "rng_draws": len(events), "allocated": new_ids, "retired": sorted(new_retirements),
                              "imp": imp_state(check, rows)}
        journal[display] = events
        if display == min(last, PROJECTILE_DISPLAY):
            tic = check.native.oracle.TIC
            tables = tic["parse_tables"](rows, rom)
            start = rows.index(["FS_CALL", "before", str(IMP), "mobj"])
            end = rows.index(["FS_CALL", "after", str(IMP), "mobj"])
            first_draw = sum(row[0] == "FS_RAND" for row in rows[:start])
            last_draw = first_draw + sum(row[0] == "FS_RAND" for row in rows[start:end])
            before_callback, after_callback = (tic["actor"](rows, point, tables["mobj_info"])
                                               for point in ("callback-before", "callback-after"))
            focus = {"display": display,
                     "tick_before": focus_cut(check, rows, tables, before_rng, "tick-before"),
                     "tick_after": focus_cut(check, rows, tables, ticker_rng, "tick-after"),
                     "imp_callback_before": before_callback[IMP], "imp_callback_after": after_callback[IMP],
                     "imp_callback_rng_events": events[first_draw:last_draw],
                     "player_callback_after": after_callback[1],
                     "display_rng": accepted_rng, "indexed_sha256": digest(image),
                     "ordered_dispatch_rows": [row for row in rows if row[0] in ("FS_CALL", "B4_DISPATCH_RETIRED")]}
    return {
        "schema": "doom-e1m4-source-shadow-v1",
        "authority": "PrBoom+ CPU shadow from original DEMO1 plus supplied commands",
        "stock_anchor_sha256": stock_launcher.ANCHOR_PINS[stock_launcher.CARRY],
        "stock_indexed_anchor_sha256": stock_launcher.ANCHOR_PINS[stock_launcher.INDEXED],
        "stock_source_projection_matched": True,
        "stock_gameplay_continuation_verified": False,
        "trace_sha256": digest(trace.read_bytes()),
        "source_prefix_sha256": combat_queue_carry.INPUT_PINS["demo1_through_1020"],
        "played_demo_sha256": digest(demo),
        "rng_scope": "The source selects compatibility bytes. The publication advances the accepted RNG seed words through the verified draw order.",
        "frames": summaries,
        "dispatch_totals": dict(totals),
        "retired_actor_ids": sorted(retired),
    }, focus | {"rng_journal": journal}


def replay(study, engine, iwad, commands, queue, weapon, output):
    """Generate a fresh process trace and typed cut using only command and source inputs."""
    command_data = read(commands)
    prepared, original, demo = patched_iwad(iwad.read_bytes(), command_data)
    last = ANCHOR + len(command_data)
    output.mkdir(parents=True, exist_ok=False)
    trace = output / "shadow.log.gz"
    pins = run_engine(engine, prepared, trace, last)
    receipt, cut = inspect_shadow(study, trace, original, demo, read(queue), read(weapon), last)
    save_exact(output / "cut.json", encode(cut))
    save_exact(output / "replay.json", encode(receipt | {
        "engine_pins": pins,
        "cut_sha256": digest((output / "cut.json").read_bytes()), "commands_sha256": digest(commands.read_bytes()),
        "prefix_queue_sha256": digest(queue.read_bytes()), "prefix_weapon_sha256": digest(weapon.read_bytes()),
    }))


def compare(publication, native, output):
    """Compare the already published shadow to the retained reference."""
    published = read(publication)
    require(published["schema"] == "doom-e1m4-source-shadow-v1"
            and published["stock_source_projection_matched"] is True
            and published["stock_anchor_sha256"] == stock_launcher.ANCHOR_PINS[stock_launcher.CARRY]
            and digest(publication.with_name("shadow.log.gz").read_bytes()) == published["trace_sha256"]
            and digest(publication.with_name("cut.json").read_bytes()) == published["cut_sha256"],
            "The fresh CPU shadow publication is incomplete or has changed")
    fixture = read(combat_route_carry.FIXTURE)
    expected = fixture["continuous_capture"]["logs"]["trace"]["sha256"]
    require(digest(native.read_bytes()) == expected, "Retained route reference differs from its pin")
    expected_frames = published["frames"]
    last = max(map(int, expected_frames))
    frames = trace_blocks(native, last)
    next(frames)
    compared = []
    local_rng = None
    for target, (display, rows) in zip(range(ANCHOR, last + 1), frames, strict=True):
        require(display == target and fingerprint(rows) == expected_frames[str(display)]["trace_sha256"],
                f"Fresh CPU shadow's ordered source state or compatibility journal differs at display {target}")
        rndindex, prndindex, *seeds = combat_route_carry.one(rows, "FS_RNG", "tick-before")
        before = {"rndindex": rndindex, "prndindex": prndindex, "seeds": seeds}
        require(local_rng is None or local_rng == before, f"Process-local reference RNG does not carry into display {target}")
        local_rng, _, _ = carried_rng(rows, before, check_words=True)
        compared.append(display)
    save_exact(output, encode({"schema": "doom-e1m4-source-shadow-comparison-v1", "reference_sha256": expected,
                               "replay_sha256": digest(publication.read_bytes()), "matched_displays": compared,
                               "raw_rng_seed_words_have_process_local_origin": True}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    capture = modes.add_parser("replay")
    for name in ("study", "engine", "iwad", "commands", "queue", "weapon", "output"):
        capture.add_argument(f"--{name}", type=Path, required=True)
    verify = modes.add_parser("compare")
    for name in ("publication", "native", "output"):
        verify.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    inputs = vars(args).copy()
    mode = inputs.pop("mode")
    if mode == "replay":
        replay(**inputs)
    else:
        compare(**inputs)


if __name__ == "__main__":
    main()
