"""Run an admitted range from its last accepted physical E1M4 release."""

import argparse
from contextlib import nullcontext
from pathlib import Path
import subprocess
import sys

from runtime.combat_route_segment import load_research, measure, physical_release
from runtime.combat_discharge_stock import stock_checkpoint
from runtime.combat_palette_stock import PageLookup
from runtime.stock_session import digest, encode, read, require, save_exact


def resume(args):
    parent = args.from_run.resolve(strict=True)
    output = args.output.resolve()
    first = read(parent / "release.verified.json")["frame"] + 1
    require(first <= args.through, "The named range must end after its accepted parent")
    physical_release(parent / "simulation", first - 1)
    output.mkdir(parents=True, exist_ok=False)
    research = load_research(args.study, args.archive)
    palette = stock_checkpoint(PageLookup(args.study)) if args.translucency else nullcontext()
    with palette as checkpoint:
        lookup = (checkpoint[0], checkpoint) if checkpoint is not None else None
        return run_range(args, parent, output, first, research, lookup)


def run_range(args, parent, output, first, research, palette_lookup):
    accepted = []
    snapshot_cache = {}
    common = ["--study", str(args.study), "--archive", str(args.archive)]
    for display in range(first, args.through + 1):
        work = output / str(display)
        prepared = work.with_name(f"{display}-prepared")
        shared_ticker = ["--shared-ticker", str(args.shared_ticker)] if display == first and args.shared_ticker else []
        subprocess.run([
            sys.executable, "-B", "-m", "runtime.combat_route_first_actor", *common,
            "--reference", str(args.state_reference), "--prepare-capped", str(parent / "simulation"),
            "--models", str(args.models), "--shared-language", str(args.shared_language), "--output", str(prepared),
            *shared_ticker,
        ], check=True)
        measure(args.study, args.archive, prepared / "prepared.json", args.state_reference, args.draw_reference,
                work.with_name(f"{display}-transport"), work, render_history=parent / "history.verified.json",
                south_planes_manifest=args.south_planes_manifest, extended_text=True, research=research,
                snapshot_cache=snapshot_cache, palette_lookup=palette_lookup)
        result = physical_release(work / "simulation", display)
        accepted.append({"frame": display, "positions": result["charged_positions"],
                         "seconds_to_indexed": result["release_to_indexed_seconds"],
                         "release_sha256": digest((work / "release.verified.json").read_bytes())})
        print(f"Display {display} used {result['charged_positions']} positions in "
              f"{result['release_to_indexed_seconds']:.2f} s", flush=True)
        parent = work.resolve(strict=True)
    receipt = {"schema": "e1m4-stock-route-checkpoint-v1", "first": first, "last": args.through,
               "frames": accepted, "accepted_head": str(parent)}
    save_exact(output / "checkpoint.json", encode(receipt))
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "archive", "from-run", "models", "shared-language", "state-reference", "draw-reference",
                 "south-planes-manifest", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--through", type=int, required=True)
    parser.add_argument("--shared-ticker", type=Path)
    parser.add_argument("--translucency", action="store_true", help="Reuse one prepared palette service across the range")
    args = parser.parse_args()
    result = resume(args)
    print(f"Accepted displays {result['first']}–{result['last']} at {result['accepted_head']}")


if __name__ == "__main__":
    main()
