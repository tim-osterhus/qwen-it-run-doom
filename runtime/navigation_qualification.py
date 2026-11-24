"""Seal the CPU navigation result and action ledger against the native route."""

import argparse
from pathlib import Path
import platform
import sys

from runtime import navigation_native, navigation_worker as worker, stock_session as stock


def qualify(study, simulation, renderer, exports):
    reference = navigation_native.load_route(study, "backward-turn")
    render = stock.read(renderer / "render-report.json")
    stock.require(render["branch"] == "backward" and render["native_trace_sha256"] == reference.trace_sha256
                  and all(worker.sha(renderer / name) == sha for name, sha in render["files_sha256"].items()),
                  "Backward renderer evidence changed before qualification")
    export = stock.read(exports / "renderer-export.json")
    stock.require(export["branch"] == "backward"
                  and export["cpu_report_sha256"] == worker.sha(renderer / "render-report.json")
                  and all(worker.sha(exports / name) == sha for name, sha in export["files_sha256"].items()),
                  "Backward renderer export does not bind the qualified CPU report")
    result = {"branch": "backward", "complete": True, "stock_gpu_run": False,
              "native_trace_sha256": reference.trace_sha256,
              "cpu_render_report_sha256": worker.sha(renderer / "render-report.json"), "frames": []}
    draws = stock.read(renderer / "draws/report.json")["frames"]
    for frame, rendered in zip((1021, 1022), render["frames"], strict=True):
        output = renderer / "draws" / str(frame)
        compare = navigation_native.compare_cpu_tic(study, reference, simulation, frame, render=output)
        sim = stock.read(simulation / f"{frame}-simulation.json")
        tile_dir = exports / str(frame) / "renderer"
        tile = stock.read(tile_dir / "stock-tile.json")
        player = stock.read(exports / str(frame) / "player/player-plan.json")
        ticker = stock.read(exports / str(frame) / f"ticker/ticker-{frame}.manifest.json")
        clip = stock.read(exports / str(frame) / "clip-fused/core-fused.temporary.manifest.json")
        stock.require(all(row["branch"] == "backward" for row in (sim, tile, player, ticker))
                      and sim["frame"] == rendered["frame"] == tile["live"]["frame"] == frame
                      and compare["command_hex"] == sim["command_hex"] == rendered["command_hex"]
                      and compare["prestate_sha256"] == sim["prestate_sha256"] == rendered["prestate_sha256"]
                      and compare["poststate_sha256"] == sim["poststate_sha256"] == rendered["poststate_sha256"]
                      and all(compare["render"][key] == value for key, value in rendered["native"].items())
                      and sim["player"]["graph_sha256"] == player["graph_sha256"]
                      and sim["ticker"]["row_sha256"] == ticker["model"]["row_sha256"]
                      and sim["ticker"]["cpu_sha256"] == compare["ticker_sha256"]
                      and tile["domain"] == rendered["camera_domain"] and tile["program_sha256"] == clip["program_sha256"]
                      and clip["ffn_rows"] == rendered["fused_clip_ffn_rows"],
                      "Backward simulation, native render or exported circuit belongs to another cut")
        player_positions = sim["player"]["positions"]
        ticker_positions = sim["ticker"]["positions"]
        renderer_positions = rendered["renderer_positions"]
        stock.require(player_positions == sim["player"]["actions"] + sim["player"]["rom_positions"]
                      and ticker_positions == compare["ticker_positions"]
                      and renderer_positions == sum(rendered["positions"].values()),
                      "Backward CPU action ledger is inconsistent")
        ffns = {"player": player["ffn_rows"], "ticker": sim["ticker"]["ffn_rows"], "fused_clip": clip["ffn_rows"]}
        stock.require(ffns["player"] == sim["player"]["ffn_rows"] and max(ffns.values()) <= sim["ffn_capacity"] == 9216,
                      "Backward circuit exceeds the stock feed-forward row limit")
        reciprocal = tile_dir / ".models/wall-reciprocal.temporary.layout.json"
        layout = stock.read(reciprocal)
        draw, = (row for row in draws if row["frame"] == frame)
        cpu_seeds = draw["stages"]["walls"]["emitter"]["seed_rows"]
        stock_seeds = layout["wire"]["seed"]["full_pages"]
        stock.require(worker.sha(reciprocal) == tile["pins"]["reciprocal"] and stock_seeds >= cpu_seeds,
                      "Wall position forecast does not bind the exported reciprocal ROM")
        extra_seed_positions = stock_seeds - cpu_seeds
        stock.require(rendered["wall_reciprocal_seed_rows"] == stock_seeds
                      and rendered["cpu_wall_reciprocal_seed_rows"] == cpu_seeds
                      and rendered["cpu_renderer_positions"] + extra_seed_positions == renderer_positions,
                      "Stock wall seed adjustment is inconsistent with the CPU renderer ledger")
        cpu_positions = player_positions + ticker_positions + rendered["cpu_renderer_positions"]
        result["frames"].append(compare | rendered["native"] | {
            "native_exact": True, "cpu_positions": cpu_positions,
            "positions": cpu_positions + extra_seed_positions,
            "position_source": "CPU guest route plus the exported wide wall reciprocal ROM seed difference",
            "stock_wall_rom_extra_positions": extra_seed_positions,
            "player_positions": player_positions, "renderer_positions": renderer_positions,
            "renderer_position_ledger": rendered["positions"], "ffn_rows": ffns,
            "camera_domain": rendered["camera_domain"],
        })
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "simulation", "renderer", "exports", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    platform.uname()
    sys.addaudithook(worker.cpu_preflight)
    receipt = qualify(args.study.resolve(strict=True), args.simulation, args.renderer, args.exports)
    worker.route_qualification_data(receipt, "backward")
    stock.save_exact(args.output, stock.encode(receipt))


if __name__ == "__main__":
    main()
