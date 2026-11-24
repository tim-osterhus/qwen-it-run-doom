"""Assemble and compare both E1M4 discharge frames from their carried states."""

import argparse
from importlib import import_module
import os
from pathlib import Path
import platform
import sys
from time import perf_counter

from runtime import combat_attack_tic, combat_carry, combat_discharge_player_stock as player_stock
from runtime import combat_discharge_render, combat_discharge_world, combat_weapon, interactive_player, interactive_ticker
from runtime import navigation_native, stock_launcher
from runtime.stock_session import digest, encode, read, require, save_exact
from stock_draw.qualify import cpu_only


FRAME = combat_carry.DISCHARGE_FRAME


def publish(path, value):
    payload = encode(value)
    save_exact(path, payload)
    return digest(payload)


def weapon_cut(cut, terminal, source):
    require(terminal["discharge"] == 1 and terminal["noise_alert"] == terminal["ready_bob"] == 0,
            "The carried weapon did not discharge on this tic")
    actor = cut["thinkers"]["1"]
    state = terminal["actor_state"]
    sprite, frame, _, _, _ = source.state(state)
    actor = actor | {"state": actor["state"] | {"state": state, "tics": terminal["actor_tics"],
                                               "sprite": sprite, "frame": frame}}
    player = cut["player"]
    fields = ("attackdown", "weapon_state", "weapon_tics", "flash_tics", "shells", "extralight")
    player = player | {key: terminal[key] for key in fields} | {"flash_state": terminal["flash_state_plus_1"] - 1,
                                                              "flash_x": player["weapon_x"], "flash_y": player["weapon_y"]}
    return cut | {"player": player, "thinkers": cut["thinkers"] | {"1": actor}}


def compile_movement(closure, source, pre, terminal):
    cpu = closure.player
    anchors = tuple(pre["player"][key] & ~255 for key in ("momx", "momy"))
    require(anchors == player_stock.momentum_profile(FRAME), "Discharge motion is outside the shared momentum profile")
    with player_stock.movement_scope(cpu, FRAME):
        movement = cpu.Player(pre["boundary"]["leveltime"], anchors, coasting=True)
    require(movement.plan["graph_sha256"] == player_stock.GRAPH_PINS[FRAME], "Discharge uses a different movement graph")
    state = terminal["actor_state"]
    sprite, frame, *_ = source.state(state)
    movement.plan["effects"]["running_states"][str(state)] = {"sprite": sprite, "frame": frame}
    return movement


def cpu_move(closure, phase, movement):
    motion = player_stock.motion_state(phase, movement.plan)
    command = combat_carry.COAST
    with player_stock.motion_ingress(closure.player):
        result = movement.evaluate(motion, command)
    require(result["emitted"]["terminal"] == "tic_start", "The shared movement graph rejected the discharge phase")
    movement.verify(motion, command, result)
    cut = player_stock.project_motion(result["post"], phase, command)
    return cut, {"movement_positions": result["emitted"]["charged_prefix_cold"],
                 "movement_graph_sha256": movement.plan["graph_sha256"],
                 "movement_row_sha256": result["physical_row_sha256"]}


def pinned(path, expected):
    require(digest(path.read_bytes()) == expected, f"Recorded stock input changed at {path.name}")
    return read(path)


def read_stock_hits(root, carry):
    isolation = read(root / "isolation.json")
    proof = pinned(root / "discharge.verified.json", isolation["physical_receipt_sha256"])
    require(proof["stock_execution_verified"] and proof["runtime_revision"] == stock_launcher.REVISION
            and proof["base_checkpoint_sha256"] == stock_launcher.BASE_CHECKPOINT_SHA256
            and proof["untouched_bonsai_same_history"], "Shot packets lack the pinned stock and language proof")

    def evaluate(label, pre, _combat):
        case = isolation["cases"][combat_carry.ROUTES[label]]
        require(case["source_comparison_exact"] and pre == pinned(carry / label / f"{FRAME}-pre.cpu.json", case["pre_sha256"]),
                "Shot input must be the same branch's carried state")
        return (pinned(root / label / "combat-cut.json", case["stock_world_sha256"]),
                pinned(root / label / "combat-evidence.json", case["stock_events_sha256"]))

    return evaluate


def read_stock_motion(root, carry):
    first, second = (read(root / label / "stock-player.json") for label in combat_carry.ROUTES)
    require(first["player_plan_sha256"] == second["player_plan_sha256"], "Discharge branches used different movement plans")

    def move(label, pre, phase, movement):
        folder = root / label
        report = read(folder / "stock-player.json")
        require(report["frame"] == FRAME and report["effective_command"] == combat_carry.COAST.hex()
                and report["prestate_sha256"] == digest((carry / label / f"{FRAME}-pre.cpu.json").read_bytes())
                and report["prestate_sha256"] == digest(encode(pre)) and report["weapon_phase_sha256"] == digest(encode(phase))
                and report["movement_graph_sha256"] == movement.plan["graph_sha256"]
                and report["parked_text_unchanged"] and report["cpu_both_orders_match"], "Motion packet belongs to a different discharge")
        return pinned(folder / "post-player.json", report["post_player_sha256"]), {
            "movement_positions": report["charged_positions"], "movement_graph_sha256": report["movement_graph_sha256"],
            "movement_row_sha256": report["cpu_stock_numeric_row_sha256"],
        }

    return move


def generate(study, archive, carry, output, *, evaluate=None, move=None):
    """Create and seal both candidates before opening native comparison inputs."""
    interactive_player.load_research(study, archive, compiler=True)
    closure = interactive_ticker.research(study, archive)
    weapon = combat_weapon.WeaponGraph(study)
    combat = combat_discharge_world.load_combat(study)
    source, _, _ = import_module("admit_1003").source_inputs()
    candidates = {}
    for label in combat_carry.ROUTES:
        started = perf_counter()
        directory = output / label
        directory.mkdir(parents=True, exist_ok=False)
        pre_path = carry / label / f"{FRAME}-pre.cpu.json"
        pre = read(pre_path)
        parent = read(carry / label / f"{FRAME - 1}-post.cpu.json")
        prior = read(carry / label / f"{FRAME - 1}-pre.cpu.json")
        require(pre == closure.next_state(prior, parent), f"Discharge did not consume its own {label} carry")
        operands, terminal, packet_sha = combat_carry.weapon_phase(pre, combat_carry.COAST, weapon)
        require(operands == read(carry / label / f"{FRAME}-weapon-input.json")
                and terminal == read(carry / label / f"{FRAME}-weapon-terminal.json"), "Carried weapon request changed")
        phase, events = (combat_discharge_world.apply_discharge(pre, combat) if evaluate is None
                         else evaluate(label, pre, combat))
        phase = weapon_cut(phase, terminal, source)
        movement = compile_movement(closure, source, pre, terminal)
        publish(directory / "weapon-cut.json", phase)
        cut, evidence = (cpu_move(closure, phase, movement) if move is None
                         else move(label, pre, phase, movement))
        evidence |= {"weapon_terminal": terminal, "weapon_packet_sha256": packet_sha,
                     "weapon_phase_events": weapon.events(terminal)}
        post, ticker = combat_discharge_world.ticker_cut(closure, pre, cut, evidence, events)
        pins = {key: publish(directory / f"{key}.json", value) for key, value in (
            ("player-cut", cut), ("post", post), ("ticker", ticker), ("movement", evidence), ("events", events))}
        summary = {"pre_sha256": digest(pre_path.read_bytes()), "outputs_sha256": pins,
                   "composition_seconds": perf_counter() - started, "stock_hits": evaluate is not None,
                   "stock_motion": move is not None, "whole_frame_stock_verified": False}
        publish(directory / "candidate.json", summary)
        candidates[label] = (pre, cut, post, ticker, evidence, events)
    return candidates


def verify(study, archive, output, native_root, candidates, *, render):
    # Resolve the comparison library before the legacy renderer loads its own
    # module with the same short name. Open the traces after both renders.
    check = navigation_native._oracle(study)
    rendered = {}
    if render:
        for label, (_, _, post, _, _, _) in candidates.items():
            target = output / label / "render"
            rendered[label] = combat_discharge_render.render_candidate(
                study, post, target, widget_path=archive / "hud.widget.json")
    records = {}
    for label, (pre, cut, post, ticker, evidence, events) in candidates.items():
        native = native_root / combat_carry.NATIVE_DIRECTORIES[label]
        records[label] = combat_discharge_world.compare_native(
            study, pre, cut, post, ticker, events, native, weapon_evidence=evidence)
    if rendered:
        for label, result in rendered.items():
            native = native_root / combat_carry.NATIVE_DIRECTORIES[label]
            rows, _ = combat_attack_tic.native_window(native, FRAME)
            actual = (output / label / "render/full.indexed").read_bytes()
            expected = check.window.frame_bytes(rows[FRAME], "RF_END", FRAME)
            require(len(actual) == 4000 and actual == expected, f"Indexed discharge image differs for {label}")
            records[label]["render"] = result | {"native_indexed_exact": True, "indexed_sha256": digest(actual)}
    publish(output / "comparison.json", records)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("study", "archive", "carry", "output", "native-root"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--stock-hits", type=Path)
    parser.add_argument("--stock-motion", type=Path)
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    platform.uname()
    sys.addaudithook(cpu_only)
    inputs = args.study, args.archive
    evaluate = read_stock_hits(args.stock_hits, args.carry) if args.stock_hits else None
    move = read_stock_motion(args.stock_motion, args.carry) if args.stock_motion else None
    candidates = generate(*inputs, args.carry, args.output, evaluate=evaluate, move=move)
    verify(*inputs, args.output, args.native_root, candidates, render=args.render)


if __name__ == "__main__":
    main()
