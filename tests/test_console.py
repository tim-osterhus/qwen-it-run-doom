import base64
from hashlib import sha256
import http.client
import json
import threading
import unittest

from console.runner import Action, Frame, RecordedRunner, RunnerError, load_recorded_route
from console.server import build_server
from console.session import Session

PALETTE = bytes(range(256)) * 3
A = Action("forward", "Forward", bytes.fromhex("32000000"))
B = Action("turn_right", "Turn right", bytes.fromhex("00000500"))


def frame(tic):
    return Frame(tic, f"s{tic}", bytes([tic % 256]) * 4000, {"label": "test", "metrics": {"n": tic}} if tic != 3 else {"label": "x", "metrics": {"bad": [1]}})


class ScriptRunner(RecordedRunner):
    """Recorded-style runner whose submit can be gated or made to fail."""

    source = "test"

    def __init__(self):
        super().__init__([frame(1), frame(2), frame(3)], [A, B])
        self.gate = None
        self.entered = threading.Event()
        self.fail = None
        self.calls = []

    def submit(self, parent, packet):
        self.calls.append((parent, packet))
        self.entered.set()
        if self.gate is not None:
            self.gate.wait(5)
        if self.fail is not None:
            error, self.fail = self.fail, None
            raise error
        return super().submit(parent, packet)


class ConsoleApiTest(unittest.TestCase):
    def setUp(self):
        self.runner = ScriptRunner()
        self.server = build_server(port=0, runner=self.runner, palette=PALETTE, quiet=True)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def request(self, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        sent = {"Host": f"127.0.0.1:{self.port}"}
        data = None
        if body is not None:
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            sent["Content-Type"] = "application/json"
            sent["Origin"] = f"http://127.0.0.1:{self.port}"
        sent.update(headers or {})
        conn.request(method, path, body=data, headers=sent)
        response = conn.getresponse()
        raw = response.read()
        conn.close()
        return response.status, (json.loads(raw) if response.getheader("Content-Type") == "application/json" else raw)

    def head(self):
        status, snap = self.request("GET", "/api/session")
        self.assertEqual(status, 200)
        return snap

    def test_initial_snapshot_shape(self):
        snap = self.head()
        self.assertEqual(snap["source"], "test")
        self.assertEqual(base64.b64decode(snap["palette_b64"]), PALETTE)
        self.assertEqual(snap["frame"]["tic"], 1)
        self.assertEqual(len(base64.b64decode(snap["frame"]["indexed_b64"])), 4000)
        self.assertEqual(snap["allowed"], [{"id": "forward", "label": "Forward"}])
        self.assertEqual(len(snap["history"]), 1)
        self.assertIsNone(snap["history"][0]["action"])

    def test_scripted_route_then_end(self):
        snap = self.request("POST", "/api/turn", {"parent_id": self.head()["frame"]["state_id"], "scripted": True})[1]
        self.assertEqual(snap["frame"]["tic"], 2)
        self.assertEqual(snap["history"][-1]["action"], {"id": "forward", "label": "Forward"})
        self.assertEqual(snap["frame"]["verification"], {"label": "test", "metrics": {"n": 2}})
        status, snap = self.request("POST", "/api/turn", {"parent_id": snap["frame"]["state_id"], "action": "turn_right"})
        self.assertEqual((status, snap["frame"]["tic"], snap["allowed"]), (200, 3, []))
        self.assertIsNone(snap["frame"]["verification"])  # malformed metadata is dropped
        self.assertEqual(self.runner.calls, [("s1", A.packet), ("s2", B.packet)])
        status, body = self.request("POST", "/api/turn", {"parent_id": snap["frame"]["state_id"], "scripted": True})
        self.assertEqual(status, 409)

    def test_stale_duplicate_and_disallowed(self):
        parent = self.head()["frame"]["state_id"]
        self.assertEqual(self.request("POST", "/api/turn", {"parent_id": parent, "action": "turn_right"})[0], 409)
        self.assertEqual(self.request("POST", "/api/turn", {"parent_id": parent, "action": "forward"})[0], 200)
        status, body = self.request("POST", "/api/turn", {"parent_id": parent, "action": "forward"})
        self.assertEqual((status, body), (409, {"error": "Parent is not the accepted head"}))
        self.assertEqual(len(self.runner.calls), 1)

    def test_reset_invalidates_old_generation_ids(self):
        old = self.head()["frame"]["state_id"]
        self.assertEqual(self.request("POST", "/api/reset", {})[0], 200)
        fresh = self.head()["frame"]["state_id"]
        self.assertNotEqual(old, fresh)
        self.assertEqual(self.request("POST", "/api/turn", {"parent_id": old, "scripted": True})[0], 409)
        self.assertEqual(self.request("POST", "/api/turn", {"parent_id": fresh, "scripted": True})[0], 200)
        self.assertEqual(self.runner.calls, [("s1", A.packet)])

    def test_bad_input(self):
        parent = self.head()["frame"]["state_id"]
        for body in ({"parent_id": parent}, {"parent_id": parent, "action": "forward", "scripted": True},
                     {"parent_id": parent, "scripted": False}, {"parent_id": 3, "action": "forward"}, [], "x"):
            self.assertEqual(self.request("POST", "/api/turn", body)[0], 400, body)
        self.assertEqual(self.request("POST", "/api/turn", b"{not json")[0], 400)
        self.assertEqual(self.request("POST", "/api/reset", {"x": 1})[0], 400)
        self.assertEqual(self.request("POST", "/api/turn", {"parent_id": parent, "action": "forward"},
                                      {"Content-Type": "text/plain"})[0], 415)
        self.assertEqual(self.request("POST", "/api/turn", {"parent_id": parent, "action": "forward"},
                                      {"Origin": "http://evil.example"})[0], 403)
        self.assertEqual(self.request("GET", "/api/session", headers={"Host": "evil.example"})[0], 421)
        self.assertEqual(self.request("GET", "/api/turn")[0], 405)
        self.assertEqual(self.request("GET", "/../controller.py")[0], 404)
        self.assertEqual(self.request("GET", "/runner.py")[0], 404)
        self.assertEqual(self.runner.calls, [])

    def test_failure_keeps_head_and_retry_succeeds(self):
        before = self.head()
        parent = before["frame"]["state_id"]
        self.runner.fail = OSError(r"C:\secret\path exploded")
        status, body = self.request("POST", "/api/turn", {"parent_id": parent, "action": "forward"})
        self.assertEqual(status, 502)
        self.assertNotIn("secret", body["error"])
        self.assertEqual(self.head(), before)
        self.runner.fail = RunnerError("Stock run exceeded its limits")
        self.assertEqual(self.request("POST", "/api/turn", {"parent_id": parent, "action": "forward"}),
                         (502, {"error": "Stock run exceeded its limits"}))
        self.assertEqual(self.head(), before)
        self.assertEqual(self.request("POST", "/api/turn", {"parent_id": parent, "action": "forward"})[0], 200)

    def test_pending_turn_blocks_reentry_and_reset_but_not_snapshot(self):
        parent = self.head()["frame"]["state_id"]
        self.runner.gate = threading.Event()
        result = {}
        worker = threading.Thread(target=lambda: result.update(
            r=self.request("POST", "/api/turn", {"parent_id": parent, "action": "forward"})))
        worker.start()
        self.assertTrue(self.runner.entered.wait(5))
        snap = self.head()
        self.assertEqual((snap["frame"]["tic"], snap["allowed"], snap["pending"]), (1, [], True))
        self.assertEqual(self.request("POST", "/api/turn", {"parent_id": parent, "action": "forward"})[0], 409)
        self.assertEqual(self.request("POST", "/api/reset", {})[0], 409)
        self.runner.gate.set()
        worker.join(5)
        self.assertEqual(result["r"][0], 200)
        self.assertEqual(self.head()["frame"]["tic"], 2)
        self.assertEqual(len(self.runner.calls), 1)

    def test_replay_does_not_mutate(self):
        status, replay = self.request("GET", "/api/replay")
        self.assertEqual(status, 200)
        self.assertEqual([row["tic"] for row in replay["history"]], [1, 2, 3])
        self.assertEqual([row["action"] for row in replay["history"]],
                         [None, {"id": "forward", "label": "Forward"}, {"id": "turn_right", "label": "Turn right"}])
        self.assertEqual((replay["frame"]["tic"], replay["allowed"]), (1, []))
        self.assertEqual(len(self.head()["history"]), 1)
        rid = replay["frame"]["state_id"]
        self.assertEqual(self.request("POST", "/api/turn", {"parent_id": rid, "scripted": True})[0], 409)

    def test_colab_recordings_are_complete_and_browse_only(self):
        before = self.head()
        for name, total, last in (("route-a", 225, 764), ("route-b", 136, 479)):
            status, replay = self.request("GET", f"/api/replay?recording={name}")
            self.assertEqual(status, 200)
            self.assertEqual((replay["frame"]["tic"], len(replay["history"]), replay["history"][-1]["tic"]),
                             (1, total, last))
            self.assertEqual(replay["allowed"], [])
        self.assertEqual(self.request("GET", "/api/replay?recording=unknown")[0], 404)
        self.assertEqual(self.head(), before)


class JournalIntegrationTest(unittest.TestCase):
    def test_restart_uses_runner_reset_for_a_stateful_journal(self):
        class JournalRunner(ScriptRunner):
            journal_head = "s1"

            def submit(self, parent, packet):
                if parent != self.journal_head:
                    raise RunnerError("Parent differs from the journal head")
                successor = super().submit(parent, packet)
                self.journal_head = successor.state_id
                return successor

            def reset(self):
                self.journal_head = "s1"
                return self.initial()

        runner = JournalRunner()
        session = Session(runner, PALETTE)
        first = session.snapshot()["frame"]["state_id"]
        session.turn(first, action="forward")
        self.assertEqual(runner.journal_head, "s2")
        restored = session.reset()["frame"]["state_id"]
        self.assertEqual(runner.journal_head, "s1")
        self.assertNotEqual(restored, first)
        self.assertEqual(session.turn(restored, action="forward")["frame"]["tic"], 2)


class PolicyIntegrationTest(unittest.TestCase):
    def test_accepted_head_remains_readable_while_policy_chooses(self):
        runner = ScriptRunner()
        choosing = threading.Event()
        release = threading.Event()
        observations = []

        def policy(frame, labels):
            observations.append((frame.tic, frame.image, labels))
            choosing.set()
            if not release.wait(5):
                raise TimeoutError("Policy test did not release")
            return labels[0]

        session = Session(runner, PALETTE, policy=policy)
        parent = session.snapshot()["frame"]["state_id"]
        worker = threading.Thread(target=session.turn, args=(parent,), kwargs={"scripted": True})
        worker.start()
        try:
            self.assertTrue(choosing.wait(2))
            reading = threading.Event()

            def read():
                snap = session.snapshot()
                observations.append((snap["frame"]["tic"], snap["allowed"]))
                reading.set()

            reader = threading.Thread(target=read)
            reader.start()
            self.assertTrue(reading.wait(2))
            reader.join()
            self.assertEqual(observations, [(1, frame(1).image, ("forward",)), (1, [])])
        finally:
            release.set()
            worker.join(5)
        self.assertEqual(session.snapshot()["frame"]["tic"], 2)
        self.assertEqual(runner.calls, [("s1", A.packet)])


class RecordedEvidenceTest(unittest.TestCase):
    def test_bundled_palette_matches_pin(self):
        with build_server(port=0) as server:
            palette = base64.b64decode(server.session.snapshot()["palette_b64"])
        self.assertEqual(len(palette), 768)
        self.assertEqual(sha256(palette).hexdigest(),
                         "fd895921b5d0a394612bb29852ed003d44d69f76dec31c0dc6b5d5fc7d63f7bb")

    def test_repository_route_is_pinned(self):
        frames, actions = load_recorded_route()
        self.assertEqual([f.tic for f in frames], [1020, 1021, 1022])
        self.assertEqual([a.packet.hex() for a in actions], ["32000000", "00000500"])
        self.assertEqual(frames[0].verification["label"], "Stock capture")
        self.assertEqual({f.verification["label"] for f in frames[1:]}, {"CPU-verified recorded evidence"})
        runner = RecordedRunner(frames, actions)
        self.assertEqual(list(runner.allowed(frames[0])), ["forward"])
        self.assertEqual(list(runner.allowed(frames[1])), ["turn"])
        self.assertEqual(runner.allowed(frames[2]), {})
        with self.assertRaises(RunnerError):
            runner.submit(frames[0].state_id, actions[1].packet)


if __name__ == "__main__":
    unittest.main()
