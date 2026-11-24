"""Qualify the carried E1M4 discharge views with the CPU stock sampler."""

import argparse
from collections import Counter
from hashlib import sha256
from importlib import import_module
import json
import os
from pathlib import Path
import platform
import sys
from unittest.mock import patch

from runtime import combat_weapon, navigation_native, stock_launcher
from runtime.combat_attack_tic import native_window
from runtime.stock_session import encode, require, save_exact
from stock_draw.qualify import cpu_only, sample


WIDGET = stock_launcher.ROOT / "runtime/anchor/hud.widget.json"
FRAMES = range(1021, 1025)
COMMANDS = {"straight": "00000001", "yaw-minus-19": "0000ed01"}
CARRY_ROUTES = {"straight": "attack", "yaw-minus-19": "yaw-attack"}
MF_TRANSLUCENT = 0x40000000
PIXELS = 80 * 50


def load_draw(study):
    path = (study / "freeplay-cpu/renderer/draw_cpu.py").resolve(strict=True)
    if "draw_cpu" not in sys.modules:
        sys.path.insert(0, str(path.parent))
        for name in ("probe", "qualify", "verify"):
            sys.modules.pop(name, None)
    draw = import_module("draw_cpu")
    require(Path(draw.__file__).resolve() == path, "Wrong CPU draw producer")
    return draw


def source_draws(draw, state, widget):
    frontend = import_module(draw.generate.__module__)

    class DischargeLayers(frontend.LayerRenderer):
        def draw_vis(self, phase, sprite, *args, **kwargs):
            first = len(self.runs)
            super().draw_vis(phase, sprite, *args, **kwargs)
            if phase == "world-sprite" and state["thinkers"][str(sprite.actor)]["state"]["flags"] & MF_TRANSLUCENT:
                for row in self.runs[first:]:
                    row["translucent"] = True

    adapter = draw.adapter
    with patch.object(frontend, "LayerRenderer", DischargeLayers):
        return draw.generate(adapter.SOURCE, adapter.WAD, adapter.SUPPORT, state, widget)


def tranmap(catalog):
    """Generate the PrBoom+ R_InitTranMap ROM from the mounted PLAYPAL."""
    import numpy as np

    if "TRANMAP" in catalog.lump_ids:
        return catalog.lump("TRANMAP")
    palette = np.frombuffer(catalog.lump("PLAYPAL")[:768], dtype=np.uint8).astype(np.int32).reshape(256, 3)
    weight = (66 << 12) // 100
    # PrBoom visits palette entries in descending order and retains the first tie.
    candidates = palette[::-1].T
    norm = (palette[::-1] ** 2).sum(axis=1) << 11
    result = bytearray()
    for destination in palette:
        target = palette * weight + destination * (4096 - weight)
        result.extend((255 - np.argmin(norm - target @ candidates, axis=1)).astype(np.uint8).tobytes())
    return bytes(result)


def blend_stores(store, raw, translucent, table):
    """Apply destination-dependent translucency in the sampler's public store order."""
    require(len(table) == 65536, "The PrBoom+ translucency table must span every pair of indexed colors")
    indexed = bytearray(PIXELS)
    ordered = bytearray()
    depths = [-1] * len(indexed)
    groups = {}
    for draw_id, address, source in store.iter_unpack(raw):
        shade = source
        if draw_id in translucent:
            require(depths[address] >= 0, "A translucent store has no preceding destination shade")
            previous = indexed[address]
            shade = table[previous * 256 + source]
            depths[address] += 1
            groups.setdefault(depths[address], []).append([draw_id, address, previous, source, shade])
        else:
            depths[address] = 0
        indexed[address] = shade
        ordered.extend(store.pack(draw_id, address, shade))
    return bytes(indexed), bytes(ordered), [groups[key] for key in sorted(groups)]


def draw_requests(draw, post, widget_path):
    """Generate fresh descriptors from a live ticker world on the host."""
    adapter = draw.adapter
    tail = post["tail_entry"]
    player = post["player"]
    # The reference timedemo uses screenblocks 11 with hud_displayed defaulting to zero.
    ammo = {"shells": player["shells"], "readyweapon": player["readyweapon"], "visible": False}
    widget = adapter.read_json(widget_path) | {"visible": bool(tail["hud"][1]), "ready_ammo": ammo,
                                               "gametic": post["boundary"]["gametic"],
                                               "message_counter": tail["hud"][0] + 1}
    state = post | {"tail": {"status": tail["status"], "hud_counter": tail["hud"][0],
                            "animations": [(kind, index, value) for kind, _, _, _, index, value in tail["animations"]]}}
    render = source_draws(draw, state, widget)
    opaque = [row for row in render.runs if row["path"] not in adapter.PHASES]
    overlays = [row for row in render.runs if row["path"] in adapter.PHASES]
    require(render.runs == opaque + overlays, "CPU draw stream crosses the opaque/overlay boundary")
    return render, opaque, overlays, state, widget


def render_candidate(study, post, output, *, widget_path=WIDGET):
    """Consume carried post-ticker state and produce one indexed frame and stock sampler input."""
    draw = load_draw(study)
    sampler = import_module("qualify_overlay_lazy")
    adapter = draw.adapter
    render, opaque, overlays, state, widget = draw_requests(draw, post, widget_path)
    translucent = {key for key, row in enumerate(render.runs, start=1) if row.get("translucent")}
    ammo = widget["ready_ammo"]
    player = post["player"]
    catalog, atlas = adapter.bind_ingress()
    output.mkdir()
    report = sample(adapter, sampler, draw, catalog, atlas, opaque, overlays, state, output)
    indexed_path = output / "full.indexed"
    stores_path = output / "full.stores.bin"
    blend = None
    if translucent:
        table = tranmap(catalog)
        indexed, stores, groups = blend_stores(adapter.STORE, stores_path.read_bytes(), translucent, table)
        raw_indexed = indexed_path.rename(output / "sampler.indexed").read_bytes()
        stores_path.rename(output / "sampler.stores.bin")
        save_exact(indexed_path, indexed)
        save_exact(stores_path, stores)
        save_exact(output / "tranmap.bin", table)
        blend = {"draw_ids": sorted(translucent), "tranmap_sha256": sha256(table).hexdigest(),
                 "sampler_indexed_sha256": sha256(raw_indexed).hexdigest(),
                 "changed_indexed_pixels": sum(a != b for a, b in zip(raw_indexed, indexed, strict=True)),
                 "store_groups": groups, "scope": "CPU PrBoom+ palette lookup in ordered sampler stores"}
        save_exact(output / "translucency.json", encode(blend))
    widget_bytes = encode(widget)
    save_exact(output / "hud.widget.json", widget_bytes)
    actor_draws = []
    for actor_id, count in sorted(render.source_actor_requests.items()):
        actor = post["thinkers"][str(actor_id)]["state"]
        actor_draws.append({"id": actor_id, "sprite": catalog.sprites[actor["sprite"]],
                            "frame": actor["frame"], "draws": count})
    puffs = {actor["id"]: render.source_actor_requests[actor["id"]] for row in post["thinkers"].values()
             if row["kind"] == "mobj" and catalog.sprites[(actor := row["state"])["sprite"]] == "PUFF"}
    return report | {
        "scope": "Source-derived CPU draw generation and stock sampler row replay",
        "frame": post["frame"], "poststate_sha256": sha256(encode(post)).hexdigest(),
        "draws_sha256": sha256((output / "sampler-input/draws.json").read_bytes()).hexdigest(),
        "indexed_sha256": sha256(indexed_path.read_bytes()).hexdigest(),
        "stores_sha256": sha256(stores_path.read_bytes()).hexdigest(),
        "hud_widget_sha256": sha256(widget_bytes).hexdigest(),
        "draws_by_path": dict(Counter(row["path"] for row in render.runs)),
        "world_actor_draws": actor_draws, "puff_actor_draws": puffs, "translucency": blend,
        "weapon_patch_draws": dict(Counter(row["asset"] for row in overlays if row["path"] == "weapon")),
        "extralight": player["extralight"], "ready_ammo": ammo,
    }


def observed_state(check, rows, frame):
    """Load independently observed renderer inputs for fixture qualification."""
    native, window = check.native, check.window
    tables = native.oracle.TIC["parse_tables"](rows, window.load_rom())
    world = json.loads(encode(native.oracle.TIC["snapshot"](rows, "tick-after", tables)))
    shells, extralight, *_ = native.integers(rows, "FP_PLAYER", "after")
    # The native snapshot gives psprites and camera after the thinker pass.
    fields = dict(zip(combat_weapon.PS_FIELDS, native.integers(rows, "N4_TAIL_PSPRITES", "after"), strict=True))
    fields.pop("buttons")
    require(all(world["player"][key] == value for key, value in fields.items()), "Native psprite snapshots differ")
    return world | {
        "frame": frame, "epoch": frame,
        "player": world["player"] | {"shells": shells, "extralight": extralight},
        "tail_entry": {
            "status": dict(zip(native.STATUS_FIELDS, native.integers(rows, "LF_STATUS", "tick-after"), strict=True)),
            "hud": native.integers(rows, "LF_HUD", "tick-after"),
            "animations": [[*map(int, row[1:6]), int(row[-1])] for row in rows if row[0] == "TT_ANIM"],
        },
    }


def compare_frame(check, output, rows, report):
    frame = report["frame"]
    actual = (output / "full.indexed").read_bytes()
    expected = check.window.frame_bytes(rows, "RF_END", frame)
    different = sum(left != right for left, right in zip(actual, expected, strict=True))
    require(len(actual) == PIXELS and not different, f"Frame {frame} differs from native in {different} pixels")
    return report | {"exact_indexed_bytes": len(actual)}


def qualify(study, native_dirs, output):
    check = navigation_native._oracle(study)
    manifests = [json.loads((directory / "native-build.json").read_bytes()) for directory in native_dirs]
    require(len({manifest["exe_sha256"] for manifest in manifests}) == 1, "Native comparison needs the same executable")
    output.mkdir(parents=True)
    branches = {}
    for branch, directory, manifest in zip(COMMANDS, native_dirs, manifests, strict=True):
        require(manifest["command"]["replacement_hex"] == COMMANDS[branch]
                and "screenblocks 11" in manifest["config"], f"Native fixture config differs for {branch}")
        for frame in FRAMES:
            frames, pin = native_window(directory, frame)
            rows = frames[frame]
            state = observed_state(check, [row for row in rows if not row[0].startswith("RF_")], frame)
            trial = output / f"{branch}-{frame}"
            report = render_candidate(study, state, trial)
            save_exact(trial / "observed-poststate.json", encode(state))
            report = compare_frame(check, trial, rows, report) | {
                "native_trace_sha256": pin, "input_provenance": "independently observed native post-ticker state",
            }
            save_exact(trial / "comparison.json", encode(report))
            branches.setdefault(branch, []).append(report)
            print(branch, frame, report["indexed_sha256"], flush=True)
    result = {"schema": "e1m4-discharge-render-fixture-v1", "runtime_target": stock_launcher.RUNTIME,
              "stock_execution_verified": False, "shared_anchor_indexed_sha256": stock_launcher.ANCHOR_PINS[stock_launcher.INDEXED],
              "native_executable_sha256": manifests[0]["exe_sha256"], "branches": branches}
    save_exact(output / "comparison.json", encode(result))
    return result


def qualify_carried(study, carry, native_dirs, output):
    """Render every sealed windup poststate before opening either native trace."""
    check = navigation_native._oracle(study)
    seal_bytes = (carry / "comparison.json").read_bytes()
    seal = json.loads(seal_bytes)
    require(seal["schema"] == "doom-first-shot-carry-cpu-v1"
            and seal["anchor_sha256"] == stock_launcher.ANCHOR_PINS[stock_launcher.CARRY], "Wrong combat carry seal")
    output.mkdir(parents=True)
    pending = []
    for branch, directory in zip(COMMANDS, native_dirs, strict=True):
        label = CARRY_ROUTES[branch]
        sealed = seal["cases"][label]["frames"]
        require([row["frame"] for row in sealed] == list(FRAMES)[:-1]
                and sealed[0]["command_hex"] == COMMANDS[branch], "Wrong carried windup route")
        for row in sealed:
            frame = row["frame"]
            post = carry / label / f"{frame}-post.cpu.json"
            raw = post.read_bytes()
            require(sha256(raw).hexdigest() == row["poststate_sha256"], f"Wrong carried poststate at {branch} {frame}")
            trial = output / f"{branch}-{frame}"
            report = render_candidate(study, json.loads(raw), trial)
            require(report["frame"] == frame and report["poststate_sha256"] == row["poststate_sha256"],
                    f"Render ingress frame or hash differs at {branch} {frame}")
            pending.append((branch, directory, trial, report))
    branches = {}
    for branch, directory, trial, report in pending:
        frame = report["frame"]
        frames, pin = native_window(directory, frame)
        report = compare_frame(check, trial, frames[frame], report) | {
            "native_trace_sha256": pin, "input_provenance": "sealed emitted CPU post-ticker state",
        }
        save_exact(trial / "comparison.json", encode(report))
        branches.setdefault(branch, []).append(report)
        print(branch, frame, report["indexed_sha256"], flush=True)
    result = {"schema": "e1m4-discharge-render-carry-v1", "runtime_target": stock_launcher.RUNTIME,
              "stock_execution_verified": False, "carry_seal_sha256": sha256(seal_bytes).hexdigest(),
              "shared_anchor_indexed_sha256": stock_launcher.ANCHOR_PINS[stock_launcher.INDEXED], "branches": branches}
    save_exact(output / "comparison.json", encode(result))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("study", "native-straight", "native-yaw", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--carry", type=Path, help="Use the sealed emitted CPU windup posts instead of observed fixtures")
    args = parser.parse_args()
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    import_module("numpy")
    platform.uname()
    sys.addaudithook(cpu_only)
    native = (args.native_straight, args.native_yaw)
    if args.carry is None:
        qualify(args.study, native, args.output)
    else:
        qualify_carried(args.study, args.carry, native, args.output)


if __name__ == "__main__":
    main()
