import base64
from contextlib import redirect_stderr
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from console.__main__ import main
from console.runner import RunnerError
from console.stock_runner import StockRunner
from runtime import navigation_worker as worker, stock_launcher as plan


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def digest(data):
    return sha256(data).hexdigest()


def pixels(branch, frame):
    return bytes([frame % 256 + (branch == "backward")]) * 4000


class StubWorker:
    """Exercise the worker CLI contract without a device or research bundle."""

    def __init__(self, bundle):
        self.bundle = bundle
        self.startup = []
        self.jobs = []
        self.failure = None

    def run(self, argv, **kwargs):
        argv = list(map(str, argv))
        module = argv.index("-m")
        assert argv[module + 1] == "runtime.navigation_worker"

        def option(name):
            return argv[argv.index(name) + 1]

        def finish(value=None, code=0):
            stdout = "" if value is None else json.dumps(value) + "\n"
            if value is not None and value.get("type") == "result":
                stdout = '{"type":"progress","message":"Stub worker"}\n' + stdout
            stderr = "fixture failure with a private path" if code else ""
            if not (kwargs.get("text") or kwargs.get("encoding") or kwargs.get("universal_newlines")):
                stdout, stderr = stdout.encode(), stderr.encode()
            if code and kwargs.get("check"):
                raise subprocess.CalledProcessError(code, argv, output=stdout, stderr=stderr)
            return subprocess.CompletedProcess(argv, code, stdout, stderr)

        if "--make-anchor" in argv:
            self.startup.append("anchor")
            write(Path(option("--make-anchor")), worker.anchor())
            return finish()

        assert Path(option("--bundle")) == self.bundle
        if "--check" in argv:
            self.startup.append("check")
            routes = {
                branch: [{"frame": frame, "command_hex": plan.route_command(frame, branch),
                          "native_exact": True, "indexed_bytes": 4000, "positions": 123,
                          "indexed_sha256": digest(pixels(branch, frame))} for frame in (1021, 1022)]
                for branch in plan.ROUTE_COMMANDS
            }
            return finish({"runtime": plan.RUNTIME, "target": plan.FRAME_TARGET,
                           "anchor": 1020, "stock_gpu_run": False, "routes": routes})

        job, head_path = (Path(option(arg)) for arg in ("--output", "--head"))
        choice = option("--command")
        head = read(head_path)
        branch = head["branch"] if choice == "turn" else choice
        self.jobs.append((job, head_path, head["state_sha256"], choice))
        job.mkdir()
        if self.failure == "process":
            return finish(code=1)

        frame = head["frame"] + 1
        indexed = pixels(branch, frame)
        indexed_sha = digest(indexed)
        positions = plan.FRAME_TARGET["positions"] + 1 if self.failure == "positions" else 123
        wall_seconds = 1.25
        run = job / "run"
        (run / "render").mkdir(parents=True)
        (run / "render/full.indexed").write_bytes(indexed)
        proof = run / "frame-live.json"
        write(proof, {"frame": frame, "prestate_sha256": head["state_sha256"],
                      "indexed_sha256": indexed_sha, "charged_positions": positions,
                      "wall_seconds": wall_seconds, "within_limits": True})
        prior_sha = head["state_sha256"]
        command_hex = plan.route_command(frame, branch)
        comparison = job / "accepted" / f"{frame}-attempt-1" / "native-comparison.json"
        comparison.parent.mkdir(parents=True)
        write(comparison, {"frame": frame, "prestate_sha256": prior_sha, "command_hex": command_hex,
                           "native_trace_sha256": worker.TRACE_PINS[branch], "stock_frame_sha256": digest(proof.read_bytes()),
                           "positions": positions, "wall_seconds": wall_seconds,
                           "render": {"indexed_sha256": indexed_sha, "indexed_bytes": 4000}})
        carry = comparison.with_name(f"pre-tic-{frame + 1}.json")
        write(carry, {"frame": frame + 1, "branch": branch, "job": job.name})
        write(job / "publication.json", {
            name: {"path": file.as_posix(), "sha256": digest(file.read_bytes())}
            for name, file in (("proof", proof), ("comparison", comparison), ("carry", carry))
        })
        binding = {"job_id": job.name, "command": choice, "parent_state_sha256": prior_sha}
        write(job / "request.json", binding | {"branch": branch})
        result = binding | {"frame": frame, "indexed_b64": base64.b64encode(indexed).decode("ascii"),
                            "state_sha256": digest(carry.read_bytes()), "positions": positions,
                            "wall_seconds": wall_seconds}
        if self.failure == "state":
            result["state_sha256"] = "f" * 64
        write(job / "accepted-head.json", result | {"branch": branch, "actions": worker.ACTIONS[frame]})
        if self.failure == "parent":
            result["parent_state_sha256"] = "0" * 64
        if self.failure == "carry":
            carry.write_bytes(b"tampered after publication")
        return finish({"type": "result", "head": "accepted-head.json", **result})


class StockRunnerTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name).resolve()
        self.bundle, self.workspace = root / "bundle.json", root / "jobs"
        write(self.bundle, {"schema": worker.SCHEMA, "anchor_sha256": worker.anchor()["state_sha256"],
                            "runtime": plan.RUNTIME, "runtime_revision": plan.REVISION, "target": plan.FRAME_TARGET})
        native_pins = patch.dict(worker.NATIVE_INDEXED, {
            branch: tuple(digest(pixels(branch, frame)) for frame in (1021, 1022))
            for branch in plan.ROUTE_COMMANDS
        })
        native_pins.start()
        self.addCleanup(native_pins.stop)
        self.stub = StubWorker(self.bundle)
        subprocess_run = patch("console.stock_runner.subprocess.run", side_effect=self.stub.run)
        subprocess_run.start()
        self.addCleanup(subprocess_run.stop)
        self.runner = StockRunner(self.bundle, self.workspace)

    def submit(self, frame, action):
        return self.runner.submit(frame.state_id, self.runner.allowed(frame)[action].packet)

    def test_forward_turn_and_reset_to_backward_turn_use_their_accepted_heads(self):
        anchor = self.runner.initial()
        self.assertCountEqual(self.stub.startup, ["check", "anchor"])
        self.assertEqual((anchor.tic, anchor.state_id), (1020, worker.anchor()["state_sha256"]))
        self.assertEqual({name: action.packet.hex() for name, action in self.runner.allowed(anchor).items()},
                         {"forward": "32000000", "backward": "ce000000"})

        forward = self.submit(anchor, "forward")
        self.assertEqual(self.runner.allowed(forward)["turn"].packet, bytes.fromhex("00000500"))
        forward_turn = self.submit(forward, "turn")
        self.assertEqual((forward.tic, forward_turn.tic), (1021, 1022))
        self.assertEqual(forward.image, pixels("forward", 1021))
        self.assertEqual(forward_turn.image, pixels("forward", 1022))
        self.assertEqual(self.runner.allowed(forward_turn), {})

        self.assertEqual(self.runner.reset(), anchor)
        with self.assertRaises(RunnerError):
            self.runner.submit(forward.state_id, bytes.fromhex("00000500"))
        backward = self.submit(anchor, "backward")
        backward_turn = self.submit(backward, "turn")
        self.assertEqual((backward_turn.tic, backward_turn.image), (1022, pixels("backward", 1022)))

        first, second, third, fourth = self.stub.jobs
        self.assertEqual([(parent, action) for _, _, parent, action in self.stub.jobs],
                         [(anchor.state_id, "forward"), (forward.state_id, "turn"),
                          (anchor.state_id, "backward"), (backward.state_id, "turn")])
        self.assertEqual(second[1], first[0] / "accepted-head.json")
        self.assertEqual(fourth[1], third[0] / "accepted-head.json")
        self.assertEqual(len({job for job, *_ in self.stub.jobs}), 4)
        for job, *_ in self.stub.jobs:
            self.assertTrue(job.is_relative_to(self.workspace))
            self.assertRegex(job.name, r"^[0-9a-f]{32}$")

    def test_stale_state_and_wrong_packet_do_not_launch_a_worker(self):
        anchor = self.runner.initial()
        forward = self.submit(anchor, "forward")
        for state_id, packet in ((anchor.state_id, bytes.fromhex("32000000")),
                                 (forward.state_id, bytes.fromhex("00000501"))):
            with self.subTest(state_id=state_id), self.assertRaises(RunnerError):
                self.runner.submit(state_id, packet)
        self.assertEqual(len(self.stub.jobs), 1)

    def test_rejected_attempts_do_not_displace_the_accepted_parent(self):
        forward = self.submit(self.runner.initial(), "forward")
        for failure in ("process", "parent", "carry", "state", "positions"):
            with self.subTest(failure=failure):
                self.stub.failure = failure
                with self.assertRaises(RunnerError) as raised:
                    self.submit(forward, "turn")
                self.assertNotIn("private path", raised.exception.public_message)
        self.stub.failure = None
        self.assertEqual(self.submit(forward, "turn").tic, 1022)

        first, *attempts = self.stub.jobs
        self.assertEqual(len(attempts), 6)
        self.assertEqual(len({job for job, *_ in attempts}), 6)
        self.assertTrue(all(head == first[0] / "accepted-head.json" and state == forward.state_id
                            for _, head, state, _ in attempts))


class StockConsoleCliTest(unittest.TestCase):
    def test_live_flags_pass_the_stock_runner_to_the_server(self):
        with tempfile.TemporaryDirectory() as root:
            bundle, workspace = Path(root) / "bundle.json", Path(root) / "jobs"
            with patch("console.stock_runner.StockRunner") as stock, patch("console.server.build_server") as serve:
                self.assertEqual(main(["--port", "8765", "--stock-bundle", str(bundle),
                                       "--stock-workspace", str(workspace)]), 0)
            self.assertEqual(tuple(map(Path, stock.call_args.args)), (bundle, workspace))
            self.assertIs(serve.call_args.kwargs["runner"], stock.return_value)
            self.assertEqual(serve.call_args.kwargs["port"], 8765)

    def test_both_live_flags_are_required(self):
        with tempfile.TemporaryDirectory() as root:
            for option in ("--stock-bundle", "--stock-workspace"):
                with self.subTest(option=option), redirect_stderr(StringIO()), self.assertRaises(SystemExit) as raised:
                    main([option, root])
                self.assertEqual(raised.exception.code, 2)
