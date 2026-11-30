"""Run the physically verified E1M4 door sequence one console input at a time."""

import argparse
from hashlib import file_digest, sha256
import json
import logging
from pathlib import Path
import subprocess
import sys
import threading
from time import perf_counter_ns
from types import SimpleNamespace
from uuid import uuid4

from runtime import combat_route_east_player as route, stock_launcher
from runtime.combat_route_segment import HISTORY_SCHEMA, physical_release

from .runner import INDEXED_BYTES, ROOT, Action, Frame, RunnerError


ANCHOR = route.RETURN_TURN
ACTIONS = {
    1072: Action("use", "Use", route.USE_COMMAND),
    1073: Action("turn", "Turn right", route.RETURN_COMMAND),
    1074: Action("forward", "Forward", route.FORWARD_COMMAND),
}
WORKER = "runtime.combat_route_resume"
TURN_TIMEOUT = 1800
EVIDENCE = "evidence/stock-hardware/e1m4-route-opening.json"
EVIDENCE_SHA256 = "6770dcf5073be39c9a4006d1603a2699415480c10cc766b9b2a7443e0ea3ab72"
DIRECTORIES = ("from_run", "study", "archive", "models")
INPUTS = ("shared_language", "state_reference", "draw_reference")
PLANE_YAWS = {"south_planes_manifest": 6144, "west_planes_manifest": 4096}
FILES = (*INPUTS, *PLANE_YAWS)
LOGGER = logging.getLogger(__name__)


def _hash(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _read(path):
    return json.loads(path.read_bytes())


def _evidence():
    data = (ROOT / EVIDENCE).read_bytes()
    _require(sha256(data).hexdigest() == EVIDENCE_SHA256, "Repository route evidence changed")
    return {row["frame"]: row for row in json.loads(data)["combined_releases"]}


def _config(path):
    path = Path(path).resolve(strict=True)
    value = _read(path)
    _require(set(value) == set(DIRECTORIES + FILES), "Route config has missing or unknown keys")
    paths = {key: (path.parent / value[key]).resolve(strict=True) for key in DIRECTORIES + FILES}
    for key in DIRECTORIES:
        _require(paths[key].is_dir(), f"{key} must name a directory")
    for key in FILES:
        _require(paths[key].is_file(), f"{key} must name a file")
    _require(paths["shared_language"].name == "language-shared.gguf"
             and paths["models"].is_relative_to(paths["shared_language"].parent),
             "Model directory must be under the shared language shard's directory")
    for key, yaw in PLANE_YAWS.items():
        domain = _read(paths[key])["domain"]
        _require(domain["YAW_LO"] <= yaw <= domain["YAW_HI"], f"{key} does not cover the route's yaw")
    return paths


def _bound_frame(run, tic, proof, evidence, *, captured):
    render = proof["render"]
    indexed = Path(render["indexed_path"]).resolve(strict=True)
    prefix = Path(render["prefix"]).resolve()
    simulation = run / "simulation"
    history_file = run / "history.verified.json"
    _require(indexed == prefix.with_suffix(".indexed") and indexed.is_relative_to(run / "render"),
             "Indexed publication escaped the asserted run")
    image = indexed.read_bytes()
    digest = sha256(image).hexdigest()
    native = proof["native_render"]
    _require(proof["frame"] == tic and proof["command"] == evidence["command"]
             and proof["poststate_sha256"] == evidence["poststate_sha256"]
             and proof["native_draw_trace_sha256"] == evidence["native_draw_trace_sha256"]
             and native == evidence["native_render"]
             and render["stores_sha256"] == evidence["stores_sha256"]
             and len(image) == INDEXED_BYTES and digest == render["indexed_sha256"] == evidence["indexed_sha256"]
             and render["preceding_text_restored"] is True,
             "Release differs from the independent route observation")
    _require(_hash(history_file) == proof["text_history_sha256"], "Route history seal changed")
    history = _read(history_file)
    row = history["frames"][-1]
    _require(history["schema"] == HISTORY_SCHEMA and row["display"] == tic
             and Path(row["prefix"]).resolve() == prefix and Path(row["simulation"]).resolve() == simulation
             and row["ticker_publication_sha256"] == proof["poststate_sha256"]
             and row["simulation_receipt_sha256"] == proof["simulation_receipt_sha256"]
             and _hash(prefix.with_suffix(".text-state.bin")) == row["snapshot_sha256"],
             "Route history did not retain the accepted text and ticker state")
    return Frame(tic, proof["poststate_sha256"], image, {
        "label": "Stock capture" if captured else "Stock Prism verified",
        "detail": "E1M4 door sequence compared with PrBoom+",
        "metrics": {
            "command_hex": proof["command"],
            "indexed_sha256": digest,
            "exact_ordered_stores": native["exact_ordered_stores"],
            "charged_positions": proof["charged_positions"],
            "wall_seconds": round(proof["release_to_indexed_seconds"], 2),
            "within_limits": proof["within_measured_envelope"],
            "release_sha256": _hash(run / "release.verified.json"),
        },
    })


def _check_inputs(paths):
    """Validate the local captured start and the independently pinned native inputs."""
    from runtime.combat_route_carry import FIXTURE, canonical_command

    evidence = _evidence()
    anchor_evidence = evidence[ANCHOR]
    run = paths["from_run"]
    _require(_hash(run / "release.verified.json") == anchor_evidence["receipt_sha256"],
             "Start release does not match the published anchor")
    proof = physical_release(run / "simulation", ANCHOR)
    anchor = _bound_frame(run, ANCHOR, proof, anchor_evidence, captured=True)
    state_pin = _read(FIXTURE)["continuous_capture"]["logs"]["trace"]["sha256"]
    draw = paths["draw_reference"]
    native = _read(draw.with_name("verified.json"))
    _require(_hash(paths["state_reference"]) == state_pin and _hash(draw) == native["trace_sha256"]
             == anchor_evidence["native_draw_trace_sha256"]
             and native["schema"] == "e1m4-route-independent-native-draws-v1"
             and native["all_indexed_hashes_match_reference"] is True,
             "Native route references do not match the published evidence")
    previous_world = anchor.state_id
    for tic, action in ACTIONS.items():
        row = evidence[tic]
        _require(action.packet.hex() == route.command_for(tic).hex() == canonical_command(tic) == row["command"]
                 and row["predecessor_world_sha256"] == previous_world
                 and row["preceding_text_restored"] is True
                 and row["native_draw_trace_sha256"] == native["trace_sha256"],
                 "Published route evidence lost a canonical command or its predecessor")
        previous_world = row["poststate_sha256"]
    return anchor, evidence


class StockRouteRunner:
    """Console runner backed by new stock publications from the accepted head."""

    source = f"{stock_launcher.RUNTIME} live (E1M4 door sequence)"

    def __init__(self, config, workspace, *, turn_timeout=TURN_TIMEOUT):
        try:
            self._paths = _config(config)
            self._anchor, self._evidence = _check_inputs(self._paths)
            self._workspace = Path(workspace).resolve()
            self._workspace.mkdir(parents=True, exist_ok=True)
        except (KeyError, TypeError, ValueError, OSError) as error:
            raise RunnerError("Stock route startup check failed") from error
        self._timeout = turn_timeout
        self._lock = threading.Lock()
        self._head = self._anchor, self._paths["from_run"]

    def initial(self):
        return self._anchor

    def reset(self):
        with self._lock:
            self._head = self._anchor, self._paths["from_run"]
        return self._anchor

    def allowed(self, frame):
        if self._head[0] != frame:
            raise RunnerError("Frame is not the accepted stock route head")
        action = ACTIONS.get(frame.tic + 1)
        return {action.id: action} if action else {}

    def scripted(self, frame):
        allowed = self.allowed(frame)
        if not allowed:
            raise RunnerError("The stock route has ended")
        return next(iter(allowed))

    def _run(self, parent, tic, job):
        output = job / "run"
        command = [sys.executable, "-B", "-m", WORKER, "--from-run", str(parent),
                   "--through", str(tic), "--output", str(output)]
        for name in ("study", "archive", "models", *INPUTS):
            command.extend(("--" + name.replace("_", "-"), str(self._paths[name])))
        planes = "south_planes_manifest" if tic == route.USE_DISPLAY else "west_planes_manifest"
        command.extend(("--south-planes-manifest", str(self._paths[planes])))
        with (job / "worker.log").open("xb") as log:
            subprocess.run(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                           check=True, timeout=self._timeout, shell=False)
        return output

    def _accept(self, output, tic, parent, started):
        run = (output / str(tic)).resolve(strict=True)
        _require(run.is_relative_to(output), "Published head escaped the stock job")
        release_hash = _hash(run / "release.verified.json")
        checkpoint = _read(output / "checkpoint.json")
        (entry,) = checkpoint["frames"]
        proof = physical_release(run / "simulation", tic)
        _require(checkpoint["schema"] == "e1m4-stock-route-checkpoint-v1"
                 and checkpoint["first"] == checkpoint["last"] == entry["frame"] == tic
                 and Path(checkpoint["accepted_head"]).resolve() == run
                 and entry["release_sha256"] == release_hash
                 and entry["positions"] == proof["charged_positions"]
                 and entry["seconds_to_indexed"] == proof["release_to_indexed_seconds"]
                 and started <= proof["release_ns"] <= proof["indexed_ns"] <= perf_counter_ns()
                 and proof["predecessor_world_sha256"] == parent.state_id
                 and proof["poststate_sha256"] != parent.state_id,
                 "Checkpoint does not describe a new accepted physical successor")
        frame = _bound_frame(run, tic, proof, self._evidence[tic], captured=False)
        return frame, run

    def submit(self, parent_state_id, packet):
        with self._lock:
            parent, parent_run = self._head
            if parent_state_id != parent.state_id:
                raise RunnerError("Parent is not the accepted stock route head")
            tic = parent.tic + 1
            action = ACTIONS.get(tic)
            if action is None or packet != action.packet:
                raise RunnerError("Command is not admitted from this stock route head")
            job = self._workspace / f"{tic}-{uuid4().hex}"
            try:
                job.mkdir()
                started = perf_counter_ns()
                output = self._run(parent_run, tic, job)
                successor = self._accept(output, tic, parent, started)
            except (subprocess.SubprocessError, KeyError, TypeError, ValueError, OSError) as error:
                LOGGER.warning("Stock route job %s failed: %s", job, error)
                raise RunnerError("Stock route did not publish a verified successor") from error
            self._head = successor
            return successor[0]


def main():
    from runtime import combat_discharge_render, combat_discharge_sampler_stock, combat_route_south_planes
    from runtime.combat_route_segment import bind_history, load_research

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", type=Path, required=True, help="Path to the local stock route config")
    args = parser.parse_args()
    paths = _config(args.check)
    anchor, evidence = _check_inputs(paths)
    study, archive = paths["study"], paths["archive"]
    load_research(study, archive)
    combat_discharge_render.load_draw(study)
    overlay, _, _, prior = combat_discharge_sampler_stock.bind(study, archive)
    for planes in PLANE_YAWS:
        combat_route_south_planes.prepare(study, paths[planes])
    parent = paths["from_run"]
    history, _ = bind_history(SimpleNamespace(overlay=overlay, prior=prior),
                              {"display": ANCHOR + 1, "parent": str(parent / "simulation")},
                              parent / "history.verified.json", {})
    print(json.dumps({"stock_gpu_run": False, "anchor": anchor.tic, "state_sha256": anchor.state_id,
                      "verified_history_frames": len(history),
                      "successors": [{"frame": tic, "action": action.id, "command_hex": action.packet.hex(),
                                      "indexed_sha256": evidence[tic]["indexed_sha256"]}
                                     for tic, action in ACTIONS.items()]}, indent=2))


if __name__ == "__main__":
    main()
