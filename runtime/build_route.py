"""Run the forward-then-turn CPU build and write the stock launch preflight."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from runtime.build_forward_turn import ROOT, save_json
from runtime.stock_launcher import freeze


def build_route(study, output):
    study = study.resolve(strict=True)
    output = output.resolve()
    output.mkdir()
    env = os.environ | {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}

    def run(module, name, *extra):
        subprocess.run([sys.executable, "-B", "-m", module, "--study", str(study),
                        "--output", str(output / name), *extra], cwd=ROOT, env=env, check=True)

    run("runtime.build_projection", "projection")
    run("runtime.build_forward_turn", "geometry")
    projection = json.loads((output / "projection/build.json").read_bytes())["frames"]
    geometry = json.loads((output / "geometry/build.json").read_bytes())["frames"]
    for left, right in zip(projection, geometry, strict=True):
        keys = ("frame", "command_hex", "cpu_poststate_sha256")
        if any(left[key] != right[key] for key in keys) or (
            left["files_sha256"]["wad-program.bin"] != right["files_sha256"]["wad-program.bin"]
        ):
            raise ValueError("Projection and geometry stages disagree on their branch or WAD program")
    run("runtime.build_planes", "planes")
    run("stock_draw.qualify", "draws", "--widget", str(ROOT / "runtime/anchor/hud.widget.json"),
        "--geometry", str(output / "geometry"), "--planes", str(output / "planes"))
    save_json(output / "launch-plan.json", freeze(build=output / "geometry/build.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Fresh directory for all CPU build outputs")
    args = parser.parse_args()
    build_route(args.study, args.output)
