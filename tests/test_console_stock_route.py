"""Check the console's acceptance boundary without launching Prism."""

from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import perf_counter_ns

try:
    import pytest
except ImportError:
    import unittest

    raise unittest.SkipTest("continuous stock adapter's optional tests use pytest")

from console import stock_route_runner as route
from console.runner import Frame, RunnerError


def write_json(path, value):
    data = json.dumps(value).encode()
    path.write_bytes(data)
    return sha256(data).hexdigest()


@pytest.fixture
def configured_runner(tmp_path, monkeypatch):
    paths = {key: tmp_path / key for key in route.DIRECTORIES + route.FILES}
    paths["shared_language"] = tmp_path / "language-shared.gguf"
    for key in route.DIRECTORIES:
        paths[key].mkdir()
    for key in route.FILES:
        paths[key].touch()
    for key, yaw in route.PLANE_YAWS.items():
        write_json(paths[key], {"domain": {"YAW_LO": yaw, "YAW_HI": yaw}})
    config = tmp_path / "route.json"
    write_json(config, {key: path.name for key, path in paths.items()})

    imagery = {tic: bytes([tic % 256]) * 4000 for tic in range(1071, 1075)}
    native = {"native_store_oracle_available": True, "exact_indexed_bytes": 4000, "exact_ordered_stores": 4012}
    evidence = {tic: {
        "command": action.packet.hex(),
        "poststate_sha256": f"world-{tic}",
        "native_draw_trace_sha256": "draw-pin",
        "native_render": native,
        "indexed_sha256": sha256(imagery[tic]).hexdigest(),
        "stores_sha256": f"stores-{tic}",
    } for tic, action in route.ACTIONS.items()}
    anchor = Frame(1071, "world-1071", imagery[1071])
    monkeypatch.setattr(route, "_check_inputs", lambda inputs: (anchor, evidence))
    monkeypatch.setattr(route, "physical_release",
                        lambda simulation, tic: route._read(simulation.parent / "release.verified.json"))
    runner = route.StockRouteRunner(config, tmp_path / "jobs")

    def publish(argv, *, cwd, stdin, stdout, stderr, check, timeout, shell, defect=None):
        assert argv[1:4] == ["-B", "-m", "runtime.combat_route_resume"]
        assert cwd == route.ROOT and check and shell is False
        assert stdin == subprocess.DEVNULL and stderr == subprocess.STDOUT and timeout == route.TURN_TIMEOUT
        assert not stdout.closed
        options = dict(zip(argv[4::2], argv[5::2], strict=True))
        parent = Path(options["--from-run"])
        tic = int(options["--through"])
        output = Path(options["--output"])
        run = output / str(tic)
        assert parent == paths["from_run"] if tic == 1072 else parent.name == str(tic - 1)
        manifest = "south_planes_manifest" if tic == 1072 else "west_planes_manifest"
        assert Path(options["--south-planes-manifest"]) == paths[manifest]
        if defect == "worker":
            raise subprocess.CalledProcessError(1, argv)

        render = run / "render"
        render.mkdir(parents=True)
        prefix = render / "full"
        indexed = prefix.with_suffix(".indexed")
        indexed.write_bytes(imagery[tic])
        text = b"physical stock text"
        prefix.with_suffix(".text-state.bin").write_bytes(b"wrong" if defect == "text" else text)
        world = "other-successor" if defect == "world" else f"world-{tic}"
        history = write_json(run / "history.verified.json", {"schema": route.HISTORY_SCHEMA, "frames": [{
            "display": tic, "prefix": str(prefix), "simulation": str(run / "simulation"),
            "ticker_publication_sha256": world, "simulation_receipt_sha256": f"simulation-{tic}",
            "snapshot_sha256": sha256(text).hexdigest(),
        }]})
        row = evidence[tic]
        stamp = 1 if defect == "stale" else perf_counter_ns()
        seal = write_json(run / "release.verified.json", {
            "frame": tic, "command": "32000000" if defect == "command" else row["command"],
            "poststate_sha256": world, "predecessor_world_sha256": (
                "other-world" if defect == "parent" else f"world-{tic - 1}"),
            "simulation_receipt_sha256": f"simulation-{tic}", "text_history_sha256": history,
            "charged_positions": 3000, "release_to_indexed_seconds": 15, "release_ns": stamp, "indexed_ns": stamp,
            "native_draw_trace_sha256": row["native_draw_trace_sha256"], "native_render": native,
            "within_measured_envelope": True,
            "render": {"indexed_path": str(indexed), "prefix": str(prefix), "preceding_text_restored": True,
                       "indexed_sha256": row["indexed_sha256"], "stores_sha256": row["stores_sha256"]},
        })
        write_json(output / "checkpoint.json", {
            "schema": "e1m4-stock-route-checkpoint-v1", "first": tic, "last": tic, "accepted_head": str(run),
            "frames": [{"frame": tic, "release_sha256": seal, "positions": 3000, "seconds_to_indexed": 15}],
        })
        if defect == "image":
            indexed.write_bytes(imagery[tic - 1])

    return runner, publish


def test_three_distinct_stock_commands_publish_in_order(configured_runner, monkeypatch):
    runner, publish = configured_runner
    monkeypatch.setattr(route.subprocess, "run", publish)
    anchor = head = runner.initial()
    for tic, identifier, packet in ((1072, "use", "00000002"), (1073, "turn", "0000c000"),
                                    (1074, "forward", "32000000")):
        action, = runner.allowed(head).values()
        assert action.id == identifier == runner.scripted(head)
        assert action.packet.hex() == packet
        successor = runner.submit(head.state_id, action.packet)
        assert successor.tic == tic and successor.state_id != head.state_id and successor.image != head.image
        assert successor.verification["metrics"]["command_hex"] == packet
        with pytest.raises(RunnerError, match="Parent is not"):
            runner.submit(head.state_id, action.packet)
        head = successor
    assert runner.allowed(head) == {}
    assert runner.reset() == anchor
    assert list(runner.allowed(anchor)) == ["use"]


@pytest.mark.parametrize("defect", ["worker", "text", "stale", "command", "parent", "world", "image"])
def test_failed_job_keeps_parent_and_allows_retry(configured_runner, monkeypatch, defect):
    runner, publish = configured_runner
    monkeypatch.setattr(route.subprocess, "run", lambda *args, **kwargs: publish(*args, **kwargs, defect=defect))
    anchor = runner.initial()
    with pytest.raises(RunnerError, match="Command is not admitted"):
        runner.submit(anchor.state_id, bytes.fromhex("32000000"))
    with pytest.raises(RunnerError, match="did not publish"):
        runner.submit(anchor.state_id, route.ACTIONS[1072].packet)
    assert list(runner.allowed(anchor)) == ["use"]
    monkeypatch.setattr(route.subprocess, "run", publish)
    assert runner.submit(anchor.state_id, route.ACTIONS[1072].packet).tic == 1072
