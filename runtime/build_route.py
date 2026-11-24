"""Run the forward-then-turn CPU build and write the stock launch preflight."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from runtime.build_forward_turn import ROOT, digest, save_json
from runtime.stock_launcher import freeze


def rehearse_tics(study, output, env):
    """Rebuild both CPU tics from the archive and check every cut used by the render build."""
    guarded = """
import platform
import runpy
import sys
from pathlib import Path
from stock_draw.qualify import cpu_only

platform.uname()
sys.addaudithook(cpu_only)
sys.argv.pop(0)
sys.path.insert(0, str(Path(sys.argv[0]).parent))
runpy.run_path(sys.argv[0], run_name="__main__")
"""
    subprocess.run([sys.executable, "-B", "-c", guarded, str(study / "freeplay-cpu/ticker/closure.py"), str(output)],
                   cwd=ROOT, env=env, check=True)
    route = json.loads((ROOT / "evidence/two-command.json").read_bytes())
    for receipt in route["frames"]:
        frame = receipt["frame"]
        for cut in ("pre", "post"):
            path = output / f"{frame}-{cut}.cpu.json"
            if digest(path.read_bytes()) != receipt[f"{cut}state_sha256"]:
                raise ValueError(f"CPU rehearsal differs from the admitted frame {frame} {cut}-tic state")


def build_route(study, output, *, replay=False):
    study = study.resolve(strict=True)
    output = output.resolve()
    output.mkdir()
    env = os.environ | {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    if replay:
        rehearse_tics(study, output / "cpu-tics", env)

    def run(module, name, *extra):
        subprocess.run([sys.executable, "-B", "-m", module, "--study", str(study),
                        "--output", str(output / name), *extra], cwd=ROOT, env=env, check=True)

    run("runtime.build_projection", "projection")
    run("runtime.build_forward_turn", "geometry")
    run("runtime.build_topology", "topology", "--projection", str(output / "projection"),
        "--geometry", str(output / "geometry"))
    run("runtime.build_planes", "planes", "--topology", str(output / "topology"))
    run("stock_draw.qualify", "draws", "--widget", str(ROOT / "runtime/anchor/hud.widget.json"),
        "--geometry", str(output / "geometry"), "--planes", str(output / "planes"),
        "--topology", str(output / "topology"))
    save_json(output / "launch-plan.json", freeze(qualification=output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Fresh directory for all CPU build outputs")
    parser.add_argument("--replay-tics", action="store_true", help="Rehearse the player and ticker from frame 1020 first")
    args = parser.parse_args()
    build_route(args.study, args.output, replay=args.replay_tics)
