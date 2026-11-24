"""Qualify the shotgun's sound alert on carried E1M4 sector state."""

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import runpy

from runtime.stock_session import encode, require, save_exact


TWO_SIDED = 4
SOUND_BLOCK = 64
NO_TARGET = 8


def sound_visits(lines, heights, origin):
    """Visit open portals in map order with at most one sound-blocking crossing."""
    neighbors = defaultdict(list)
    for _, _, _, _, flags, _, front, back in lines:
        if not flags & TWO_SIDED or front == back:
            continue
        require(back in heights, "Sound portal has no live back sector")
        front_floor, front_ceiling = heights[front]
        back_floor, back_ceiling = heights[back]
        if max(front_floor, back_floor) >= min(front_ceiling, back_ceiling):
            continue
        blocked = int(bool(flags & SOUND_BLOCK))
        neighbors[front].append((back, blocked))
        neighbors[back].append((front, blocked))

    pending = [(origin, 0)]
    seen = {}
    visits = []
    while pending:
        sector, blocks = pending.pop()
        if seen.get(sector, 2) <= blocks:
            continue
        seen[sector] = blocks
        visits.append((sector, blocks))
        pending.extend((other, blocks + extra) for other, extra in reversed(neighbors[sector])
                       if blocks + extra <= 1)
    return visits


def apply_noise(state, lines):
    """Project the scheduled sound alert before ordered thinker dispatch."""
    player = state["player"]
    if player["cheats"] & NO_TARGET:
        return state, []
    target = player["id"]
    require(target > 0 and str(target) in state["thinkers"], "The live player has no thinker")
    emitter = state["thinkers"][str(target)]["state"]
    heights = {int(key): (row["floorheight"], row["ceilingheight"]) for key, row in state["sectors"].items()}
    visits = sound_visits(lines, heights, emitter["sector"])
    extras = state["sector_extra"].copy()
    thinkers = state["thinkers"].copy()
    references = Counter()
    for sector, _ in visits:
        key = str(sector)
        old = extras[key]["soundtarget"]
        if old != target:
            extras[key] = extras[key] | {"soundtarget": target}
            references[target] += 1
            if old:
                references[old] -= 1
    for actor, delta in references.items():
        key = str(actor)
        count = thinkers[key]["references"] + delta
        require(count >= 0, f"Sound alert underflowed references for actor {actor}")
        thinkers[key] = thinkers[key] | {"references": count}
    return state | {"sector_extra": extras, "thinkers": thinkers, "validcount": state["validcount"] + 1}, visits


def observed_window(trace, frame):
    rows = []
    with gzip.open(trace, "rt", encoding="ascii") as source:
        active = False
        for line in source:
            row = line.split()
            if not row:
                continue
            if row[0] == "N4_TIC":
                if active:
                    break
                active = int(row[1]) == frame
            if active and row[0] in {"TT_SECTOR", "B4_SECTOR_AFTER", "FP_PLAYER"}:
                rows.append(row)
    return rows


def qualify(combat, carry, trace, footprint):
    combat = runpy.run_path(str(combat))
    carried = carry.read_bytes()
    state = json.loads(carried)
    rows = observed_window(trace, state["epoch"])
    sectors = {tag: {ident: dict(zip(("tag", "heightsec", "soundtarget"), map(int, values), strict=True))
                     for key, ident, *values in rows if key == tag}
               for tag in ("TT_SECTOR", "B4_SECTOR_AFTER")}
    require(sectors["TT_SECTOR"] == state["sector_extra"], "Native pre-tic sectors differ from the stock carry")
    boundaries = {row[1]: int(row[13]) for row in rows if row[0] == "FP_PLAYER"}
    require(boundaries["before"] == state["validcount"], "Native ready callback uses a different validcount")
    lines = combat["ShotWorld"](state).world.lines
    result, visits = apply_noise(state, lines)
    require(result["sector_extra"] == sectors["B4_SECTOR_AFTER"] and result["validcount"] == boundaries["after"],
            "Shotgun sound alert state disagrees with the native trace")
    observation = footprint.read_bytes()
    observed = json.loads(observation)
    require(observed["schema"] == "m3-native-noise-observation-v1"
            and observed["fields"] == ["leveltime", "sector", "soundblocks", "validcount"]
            and observed["rows"] == [[state["boundary"]["leveltime"], sector, blocks, result["validcount"]]
                                     for sector, blocks in visits], "Ordered sound visits disagree with PrBoom+")

    player_key = str(state["player"]["id"])
    toggled = str(visits[0][0])
    require(state["sector_extra"][toggled]["soundtarget"] == int(player_key), "Unexpected target in the emitter sector")
    thinker = state["thinkers"][player_key]
    cleared = state | {
        "sector_extra": state["sector_extra"] | {toggled: state["sector_extra"][toggled] | {"soundtarget": 0}},
        "thinkers": state["thinkers"] | {player_key: thinker | {"references": thinker["references"] - 1}},
    }
    refreshed, _ = apply_noise(cleared, lines)
    require(refreshed == result, "Sound alert did not republish a missing target and its reference")
    silent = cleared | {"player": cleared["player"] | {"cheats": cleared["player"]["cheats"] | NO_TARGET}}
    require(apply_noise(silent, lines) == (silent, []), "No-target player changed the sound state")

    door = state["sectors"]["263"]
    require(door["floorheight"] == door["ceilingheight"], "The anchor door should be closed")
    open_state = state | {"sectors": state["sectors"] | {"263": door | {"ceilingheight": 140 << 16}}}
    _, open_visits = apply_noise(open_state, lines)
    require(263 not in dict(visits) and dict(open_visits)[263] == 1, "Live ceiling did not open the sound-blocking portal")

    return {"schema": "e1m4-combat-noise-cpu-v1", "frame": state["epoch"], "cpu_only": True,
            "carry_sha256": sha256(carried).hexdigest(), "native_trace_sha256": sha256(trace.read_bytes()).hexdigest(),
            "validcount": [state["validcount"], result["validcount"]], "sector_count": len(result["sector_extra"]),
            "ordered_sound_visits": visits, "native_sound_observation_sha256": sha256(observation).hexdigest(),
            "target_changes": sum(state["sector_extra"][key] != row for key, row in result["sector_extra"].items()),
            "native_observation": "ordered sound visits, sector targets after the tic and callback validcount",
            "controls": ["missing emitter-sector target and reference", "no-target player", "opened door ceiling"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("combat", "carry", "trace", "footprint", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    save_exact(args.output, encode(qualify(args.combat, args.carry, args.trace, args.footprint)))


if __name__ == "__main__":
    main()
