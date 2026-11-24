"""Run an admitted range from its last accepted physical E1M4 release."""

import argparse
from pathlib import Path
import subprocess
import sys

from runtime.combat_route_segment import physical_release
from runtime.stock_session import digest, encode, read, require, save_exact


def resume(args):
    parent = args.from_run.resolve(strict=True)
    output = args.output.resolve()
    first = read(parent / "release.verified.json")["frame"] + 1
    require(first <= args.through, "The named range must end after its accepted parent")
    physical_release(parent / "simulation", first - 1)
    output.mkdir(parents=True, exist_ok=False)
    accepted = []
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
        subprocess.run([
            sys.executable, "-B", "-m", "runtime.combat_route_segment", *common,
            "--prepared", str(prepared / "prepared.json"), "--state-reference", str(args.state_reference),
            "--draw-reference", str(args.draw_reference), "--renderer-work", str(work.with_name(f"{display}-transport")),
            "--output", str(work), "--render-history", str(parent / "history.verified.json"),
            "--south-planes-manifest", str(args.south_planes_manifest), "--extended-text",
        ], check=True)
        result = physical_release(work / "simulation", display)
        accepted.append({"frame": display, "positions": result["charged_positions"],
                         "seconds_to_indexed": result["release_to_indexed_seconds"],
                         "release_sha256": digest((work / "release.verified.json").read_bytes())})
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
    args = parser.parse_args()
    result = resume(args)
    print(f"Accepted displays {result['first']}–{result['last']} at {result['accepted_head']}")


if __name__ == "__main__":
    main()
