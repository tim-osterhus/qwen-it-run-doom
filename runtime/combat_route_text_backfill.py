"""Build consecutive stock text snapshots from the four verified opening ticker outputs."""

import argparse
from pathlib import Path

from runtime import combat_route_ancestry, combat_route_live_render, combat_route_segment, stock_launcher
from runtime.stock_session import digest, encode, read, require, save_exact


def backfill(study, archive, simulation_dirs, draw_reference, output):
    require(len(simulation_dirs) == 4, "Expected physical simulations for displays 1021 through 1024")
    output.mkdir(parents=True, exist_ok=False)
    renderer = combat_route_live_render.prepare(study, archive, output / "transport")
    previous_frames = list(renderer.prior)
    previous_world = stock_launcher.ANCHOR_PINS[stock_launcher.CARRY]
    frames = []
    for display, simulation in enumerate(simulation_dirs, 1021):
        post, proof, pin = combat_route_live_render.published_ticker(simulation, display, previous_world)
        destination = output / str(display)
        rendered = combat_route_live_render.publish(
            renderer, post, destination, previous_frames, poststate_path=simulation / "post-ticker.stock.json",
        )
        trace = read(draw_reference.with_name("verified.json"))
        require(trace["all_indexed_hashes_match_reference"] and trace["trace_sha256"] == digest(draw_reference.read_bytes()),
                "PrBoom+ detailed draw reference changed")
        native_rows = next(rows for frame, rows in combat_route_ancestry.trace_blocks(draw_reference, display)
                           if frame == display)
        comparison = combat_route_live_render.compare_frame(
            display, Path(rendered["indexed_path"]).read_bytes(), Path(rendered["stores_path"]).read_bytes(),
            renderer.adapter.STORE, native_rows,
        )
        require(comparison["native_store_oracle_available"], "Backfill has no independent store comparison")
        if display == 1024:
            accepted = combat_route_segment.physical_release(simulation, display)
            require(accepted["render"]["indexed_sha256"] == rendered["indexed_sha256"],
                    "Backfill image differs from the measured opening release")
        frames = combat_route_segment.verify_text(renderer, {"display": display}, frames, rendered, proof, simulation)
        previous_frames.append([display, Path(rendered["prefix"])])
        save_exact(destination / "text-route.verified.json", encode({
            "display": display, "stock_ticker_sha256": pin, "predecessor_stock_ticker_sha256": previous_world,
            "rendered": rendered, "native_render": comparison, "text_snapshot_sha256": frames[-1]["snapshot_sha256"],
            "untouched_history_sha256": frames[-1]["untouched_history_sha256"],
        }))
        previous_world = pin
    result = {"schema": combat_route_segment.HISTORY_SCHEMA, "frames": frames, "combined_release_measured": False}
    save_exact(output / "history.verified.json", encode(result))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "archive", "draw-reference", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--simulations", type=Path, nargs=4, metavar="DIRECTORY", required=True)
    args = parser.parse_args()
    result = backfill(args.study, args.archive, [path.resolve(strict=True) for path in args.simulations],
                      args.draw_reference, args.output.resolve())
    print(f"Verified continuing Bonsai text for {len(result['frames'])} rendered ticker outputs")


if __name__ == "__main__":
    main()
