"""Recover shotgun ammo and light from the original DEMO1 prefix."""

import argparse
import gzip
import json
from pathlib import Path
import re
import tarfile

from runtime import combat_queue_carry as prefix, stock_launcher
from runtime.combat_weapon import SOURCE_SHA256
from runtime.stock_session import digest, encode, read, require, save_exact


SCHEMA = "e1m4-weapon-prefix-carry-v1"


def source_rules(path):
    require(digest(path.read_bytes()) == SOURCE_SHA256, "PrBoom+ source archive pin differs")
    names = ("info.c", "info.h", "p_inter.c", "p_pspr.c", "d_event.h")
    with tarfile.open(path) as archive:
        sources = {member.name.rsplit("/", 1)[-1]: archive.extractfile(member).read().decode("latin1")
                   for member in archive if member.name.split("/")[-3:-1] == ["prboom2", "src"]
                   and member.name.rsplit("/", 1)[-1] in names}
    pattern = r"\{SPR_\w+,\s*\d+,\s*(\d+),\s*(\w+),\s*(S_\w+),[^}]+\},\s*// (S_\w+)"
    states = {name: (int(tics), action, following)
              for tics, action, following, name in re.findall(pattern, sources["info.c"])}
    ready = "S_SGUN"
    chain = [f"S_SGUN{index}" for index in range(1, 10)]
    require(states[ready] == (1, "A_WeaponReady", ready) and states[chain[1]][1] == "A_FireShotgun"
            and states[chain[-1]][1] == "A_ReFire"
            and [states[name][2] for name in chain] == [*chain[1:], ready], "Unexpected shotgun state chain")
    flash = ["S_SGUNFLASH1", "S_SGUNFLASH2", "S_LIGHTDONE"]
    require([states[name][1:] for name in flash] == [
        ("A_Light1", flash[1]), ("A_Light2", flash[2]), ("A_Light0", "S_NULL")], "Unexpected flash state chain")
    info = sources["info.c"]
    require(all(re.search(rf"\b{number},\s*// doomednum\s*S_{spawn},\s*// spawnstate", info)
                for number, spawn in ((2001, "SHOT"), (2008, "SHEL"), (2007, "CLIP"), (2011, "STIM"))),
            "Unexpected pickup spawn types")
    events, inter, psprite = (sources[name] for name in ("d_event.h", "p_inter.c", "p_pspr.c"))
    attack, change, special = (int(re.search(rf"\bBT_{name}\s*=\s*(\d+)", events)[1])
                               for name in ("ATTACK", "CHANGE", "SPECIAL"))
    shell_clip, shell_limit = (int(re.search(rf"\b{name}\[NUMAMMO\]\s*=\s*\{{\s*\d+,\s*(\d+)", inter)[1])
                               for name in ("clipammo", "maxammo"))
    lower, raise_, bottom, top = (int(re.search(rf"#define {name}\s+\(FRACUNIT\*(\d+)\)", psprite)[1])
                                  for name in ("LOWERSPEED", "RAISESPEED", "WEAPONBOTTOM", "WEAPONTOP"))
    ready_id = re.findall(r"^\s*(S_\w+)\s*[,\n]", sources["info.h"], re.M).index(ready)
    return {"attack": attack, "change": change, "special": special, "shell_clip": shell_clip,
            "shell_limit": shell_limit, "ready_state": ready_id, "windup": states[chain[0]][0],
            "refire_after": sum(states[name][0] for name in chain[:-1]),
            "return_to_ready": states[chain[-1]][0],
            "flash_duration": sum(states[name][0] for name in flash) - 1,
            "switch_bound": sum((bottom - top + step - 1) // step for step in (lower, raise_)) + 2}


def trigger_times(buttons, rules):
    time = 0
    triggers = []
    attack = rules["attack"]
    while time < len(buttons):
        if not buttons[time] & attack:
            time += 1
            continue
        triggers.append(time)
        time += rules["refire_after"]
        # A_ReFire is evaluated on entry. A released trigger waits for S_SGUN9 to expire.
        if time < len(buttons) and not buttons[time] & attack:
            time += rules["return_to_ready"]
    return triggers


def derive(iwad, observation, source, root=stock_launcher.ROOT):
    require(digest(observation) == prefix.INPUT_PINS["prefix_observation"], "Original prefix observation pin differs")
    demo, things = prefix.source_lumps(iwad)
    cut = prefix.packet_cursor(prefix.FRAME + 1)
    require(digest(demo[:cut]) == prefix.INPUT_PINS["demo1_through_1020"] and demo[1] not in (0, 4),
            "Expected the original prefix without doubled ammo")
    buttons = demo[prefix.DEMO_HEADER + 3:cut:prefix.COMMAND_WIDTH]
    rules = source_rules(source)
    require(len(buttons) == prefix.FRAME and not any(value & (rules["change"] | rules["special"]) for value in buttons),
            "Prefix contains an explicit weapon switch or demo event")
    rows = (line.split() for line in observation.decode("ascii").splitlines() if line.startswith("M3_PREFIX_REMOVE "))
    credits = []
    for _, leveltime, _, flags, index, x, y, doomednum in rows:
        leveltime, flags, index, x, y, doomednum = map(int, (leveltime, flags, index, x, y, doomednum))
        if not flags & prefix.MF_SPECIAL:
            continue
        require(doomednum in (2001, 2008, 2007, 2011), "Prefix contains an unaccounted special removal")
        if doomednum in (2001, 2008):
            dropped = bool(flags & prefix.MF_DROPPED)
            if dropped:
                require(doomednum == 2001 and index == -1, "Unexpected dropped shell credit")
            else:
                require(0 <= index < len(things) and (*things[index][:2], things[index][3]) == (x, y, doomednum),
                        "Shell credit differs from its E1M4 THINGS record")
            clips = 2 if doomednum == 2001 and not dropped else 1
            credits.append({"leveltime": leveltime, "type": doomednum, "things_index": index,
                            "dropped": dropped, "shells": rules["shell_clip"] * clips})

    acquired = next(row["leveltime"] for row in credits if row["type"] == 2001 and not row["dropped"])
    triggers = trigger_times(buttons, rules)
    require(triggers[0] >= acquired + rules["switch_bound"], "Shooting overlaps the weapon acquisition transition")
    fired = [time + rules["windup"] for time in triggers]
    fires, attempted = set(fired), set(triggers)
    ammo = 0  # G_PlayerReborn zeroes the player state and initializes only am_clip.
    earned = {row["leveltime"]: row["shells"] for row in credits}
    for time in range(prefix.FRAME):
        if time in attempted or time in fires:
            require(ammo > 0, "Prefix would force a low-ammo weapon transition")
        ammo -= time in fires
        ammo += earned.get(time, 0)
        require(ammo <= rules["shell_limit"] and (time < acquired or ammo > 0),
                "Prefix would require ammo cap handling or a low-ammo weapon transition")

    expiry = fired[-1] + rules["flash_duration"]
    require(expiry < prefix.FRAME and len(earned) == len(credits), "Expected settled light and one pickup per tic")
    anchor = json.loads(stock_launcher.read_pinned(root, stock_launcher.CARRY))
    player = anchor["player"]
    require(anchor["epoch"] == prefix.FRAME + 1 and player["weapon_state"] == rules["ready_state"]
            and player["flash_state"] == -1 and player["health"] > 0
            and not {"shells", "extralight"} & player.keys(), "Unexpected accepted weapon boundary")

    changed = bytearray(buttons)
    last_refire = triggers[-1]
    require(last_refire - triggers[-2] == rules["refire_after"], "Expected a final held refire")
    changed[last_refire] &= ~rules["attack"]
    control = trigger_times(changed, rules)
    require(control == [*triggers[:-1], last_refire + rules["return_to_ready"]], "Refire timing control failed")
    return {"schema": SCHEMA, "authority": "pinned-demo1-and-separate-prefix-removal-observer",
            "ingress_display": prefix.FRAME + 1, "weapon": {"shells": ammo, "extralight": 0},
            "credits": credits, "triggers_leveltime": triggers, "discharges_leveltime": fired,
            "last_flash_expiry_leveltime": expiry, "rules": rules,
            "control": {"cleared_attack_leveltime": last_refire, "last_discharge_before": fired[-1],
                        "last_discharge_after": control[-1] + rules["windup"]},
            "source_sha256": {key: prefix.INPUT_PINS[key] for key in ("iwad", "demo1_through_1020", "prefix_observation")}
            | {"source_archive": SOURCE_SHA256, "stock_carry": stock_launcher.ANCHOR_PINS[stock_launcher.CARRY]}}


def compare(publication, trace):
    receipt = read(publication)
    frame = prefix.FRAME + 1
    require(receipt["schema"] == SCHEMA and receipt["ingress_display"] == frame, "Unexpected weapon publication")
    pin = digest(trace.read_bytes())
    require(pin == prefix.NATIVE_TRACE_SHA256, "Comparison trace pin differs")
    rows = []
    display = None
    with gzip.open(trace, "rt", encoding="ascii") as stream:
        for line in stream:
            if line.startswith("N4_TIC "):
                display = int(line.split()[1])
                if display > frame:
                    break
            if display == frame and line.startswith("FP_PLAYER before "):
                rows.append(dict(zip(("shells", "extralight"), map(int, line.split()[2:4]), strict=True)))
    require(rows == [receipt["weapon"]], "Carried weapon differs at the native before-psprite cut")
    return {"schema": "e1m4-weapon-prefix-comparison-v1", "display": frame, "cut": "before-psprite",
            "publication_sha256": digest(publication.read_bytes()), "native_trace_sha256": pin, "exact": True}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    for action, inputs in (("derive", ("iwad", "prefix", "source")), ("compare", ("publication", "trace"))):
        command = commands.add_parser(action)
        for name in (*inputs, "output"):
            command.add_argument(f"--{name}", type=Path, required=True)
    args = cli.parse_args()
    result = (derive(args.iwad.read_bytes(), args.prefix.read_bytes(), args.source) if args.action == "derive"
              else compare(args.publication, args.trace))
    save_exact(args.output, encode(result))


if __name__ == "__main__":
    main()
