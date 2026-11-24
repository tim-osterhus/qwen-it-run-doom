"""Qualify the stock backward move and the turn from its resulting carry."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import platform
import sys

from runtime import interactive_player, interactive_ticker, navigation_native, stock_launcher, stock_session


BACKWARD = "backward"
FRAMES = (1021, 1022)


def qualify_frame(closure, pre, basis):
    frame = pre["epoch"]
    command = bytes.fromhex(stock_launcher.route_command(frame, BACKWARD))
    anchors, coasting = interactive_player.profile(closure.player, frame, BACKWARD)
    player = closure.player.Player(frame - 1, anchors, coasting=coasting)
    interactive_player.check_graph(player.plan, frame, BACKWARD)
    result = closure.player.run(player, pre, command)
    cut = deepcopy(result["post"])
    cut["demo"] = {key: cut["demo"][key] for key in ("lump", "offset", "command")}
    actor = cut["thinkers"]["1"]["state"]
    completed = closure.CompletedPlayerThinker(frame, pre["thinkers"]["1"]["state"]["state"],
                                                 actor["state"], actor["tics"], result["physical_row_sha256"])
    cell = interactive_ticker.player_cell(cut)
    with interactive_ticker.ticker_scope(closure, frame, cell) as base:
        program = interactive_ticker.candidate(closure, basis, pre, cell, frame, BACKWARD)

        def evaluate(reverse):
            post, ordered, used, journal = program.execute(
                pre, deepcopy(cut), completed, lambda name, batch: [program.cpu(name, row, reverse=reverse) for row in batch],
                source_check=True, effective_command=stock_launcher.command_fields(command.hex()),
            )
            callbacks, trace = base.trace_packet(program, pre, post, ordered, journal)
            trace["psprite_entries"] = ([[pre["player"]["id"], 0, result["emitted"]["packets"]["camera"]["weapon_state"]]]
                                         if result["effects"]["clear_attackdown"] else [])
            return post, {"callbacks": callbacks, "trace": trace, "positions": dict(used),
                          "total_positions": used.total(), "ffn_rows": len(program.circuit.rows)}

        post, ticker = evaluate(False)
        stock_session.require((post, ticker) == evaluate(True), "Backward ticker differs by CPU accumulation order")
    return post, ticker, program, cell, player, result


def run(study, baseline, output, only=None, exports=None):
    interactive_player.load_research(study, baseline, compiler=True)
    closure = interactive_ticker.research(study, baseline)
    reference = navigation_native.load_route(study, "backward-turn")
    pre = closure.player.anchor()
    pre_bytes = closure.continuation.encode(pre)
    basis, pin, _ = interactive_ticker.physical_parent(pre, pre_bytes, baseline / "frame-1020-integrated-reciprocal", closure)
    output.mkdir(parents=True, exist_ok=True)
    if only == 1022:
        navigation_native.compare_cpu_tic(study, reference, output, 1021)
        basis_bytes = (output / "1021-post.cpu.json").read_bytes()
        basis, pin = json.loads(basis_bytes), stock_session.digest(basis_bytes)
        pre = closure.next_state(pre, basis)
    for frame in FRAMES if only is None else (only,):
        post, ticker, program, cell, player, result = qualify_frame(closure, pre, basis)
        closure.player.verify_native(closure.player.ORACLE, (("backward-turn", pre, result),))
        pins = {}
        for name, row in (("pre", pre), ("post", post), ("ticker", ticker)):
            data = closure.continuation.encode(row)
            stock_session.save_exact(output / f"{frame}-{name}.cpu.json", data)
            pins[name] = stock_session.digest(data)
        native = navigation_native.compare_cpu_tic(study, reference, output, frame)
        emitted = result["emitted"]
        ffn_capacity = closure.player.port.stock.FFN
        stock_session.require(max(player.plan["ffn_rows"], ticker["ffn_rows"]) <= ffn_capacity,
                              "The backward player or ticker exceeds the stock FFN capacity")
        receipt = {"schema": "doom-backward-simulation-cpu-v1", "branch": BACKWARD, "frame": frame,
                   "command_hex": native["command_hex"], "camera_cell": cell, "ffn_capacity": ffn_capacity,
                   "prestate_sha256": pins["pre"], "poststate_sha256": pins["post"],
                   "player": {"graph_sha256": player.plan["graph_sha256"], "ffn_rows": player.plan["ffn_rows"],
                              "actions": emitted["actions_charged"], "rom_positions": emitted["rom_seed_positions"],
                              "positions": emitted["charged_prefix_cold"]},
                   "ticker": {"row_sha256": program.wire["row_sha256"], "ffn_rows": ticker["ffn_rows"],
                              "positions": ticker["total_positions"], "cpu_sha256": pins["ticker"]},
                   "native_trace_sha256": reference.trace_sha256}
        stock_session.save_exact(output / f"{frame}-simulation.json", stock_session.encode(receipt))
        print(json.dumps(receipt), flush=True)
        if exports is not None:
            qualified = (program, cell, pin, pins["ticker"], ticker["total_positions"])
            interactive_ticker.export_qualified(closure, frame, exports / str(frame) / "ticker", qualified, branch=BACKWARD)
        if frame == 1021:
            pre, basis, pin = closure.next_state(pre, post), post, pins["post"]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--study", type=Path, required=True)
    cli.add_argument("--archive", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--frame", type=int, choices=FRAMES)
    cli.add_argument("--export-ticker", type=Path, metavar="DIR")
    args = cli.parse_args()
    platform.uname()
    sys.addaudithook(interactive_player.block_external)
    run(args.study, args.archive, args.output, args.frame, args.export_ticker)


if __name__ == "__main__":
    main()
