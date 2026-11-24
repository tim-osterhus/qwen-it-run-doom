from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from runtime import stock_launcher as plan
from runtime import stock_session as stock
from runtime.interactive_run import performance_target


def worker_plan(head, frame, command):
    return {
        "schema": "step4b-interactive-plan-v1", "runtime": plan.RUNTIME,
        "runtime_revision": plan.REVISION, "base_checkpoint_sha256": plan.BASE_CHECKPOINT_SHA256,
        "frame": frame, "prestate_sha256": head["carry_sha256"], "interactive_command_domain": [command],
        "player_plan_sha256": "0" * 64,
        "components": {"player-plan.json": "0" * 64, f"ticker-{frame}.manifest.json": "1" * 64,
                       "stock-tile.json": "2" * 64},
    }


class StockSessionTest(unittest.TestCase):
    def test_acceptance_budget_uses_the_extended_ceiling(self):
        stock.check_frame_budget({"charged_positions": 20_000, "wall_seconds": 90})
        for positions, seconds in ((20_001, 90), (20_000, 90.001)):
            with self.subTest(positions=positions, seconds=seconds), self.assertRaisesRegex(ValueError, "20,000-position"):
                stock.check_frame_budget({"charged_positions": positions, "wall_seconds": seconds})

    def test_measured_supervisor_requires_both_performance_targets(self):
        self.assertTrue(performance_target({"charged_positions": 17_000, "wall_seconds": 90}))
        self.assertFalse(performance_target({"charged_positions": 17_001, "wall_seconds": 89}))
        self.assertFalse(performance_target({"charged_positions": 16_999, "wall_seconds": 90.001}))

    def test_fused_clip_requires_one_physical_ledger_for_both_routes(self):
        with TemporaryDirectory() as scratch:
            root = Path(scratch)
            path = root / "core.bus.json"
            raw = (b'{"event":"context","n_ctx":4096}\n'
                   b'{"event":"complete","charged_positions":2139,"parked_text_unchanged":true}\n')
            path.write_bytes(raw)
            binding = {"context": 4096, "model_sha256": "a" * 64}
            positions = {"dispatch_positions": 672, "clip_positions": 1467}
            core = positions | {"fused_feedback": binding | {"bus_sha256": stock.digest(raw), "executed_positions": 2139}}
            stock.verify_fused_clip(root, core, binding, positions)
            with self.assertRaisesRegex(ValueError, "both routes"):
                stock.verify_fused_clip(root, core | {"dispatch_positions": 673, "clip_positions": 1466}, binding, positions)
            with self.assertRaisesRegex(ValueError, "both routes"):
                stock.verify_fused_clip(root, core, binding | {"model_sha256": "b" * 64}, positions)
            (root / "core-clip.bus.json").write_bytes(raw)
            with self.assertRaisesRegex(ValueError, "both routes"):
                stock.verify_fused_clip(root, core, binding, positions)

    def setUp(self):
        self.db = Mock()
        self.journal = SimpleNamespace(Session=Mock(return_value=self.db), compare=SimpleNamespace(pinned_path=Mock()))
        self.route = stock.Route(self.journal, Path("unused"))
        self.head = stock.starting_head(stock.ROOT)
        self.db.head.return_value = self.head

    def write_plan(self, path, head, frame, command):
        spec = worker_plan(head, frame, command)
        manifests = {
            "player-plan.json": {"stock_model_sha256": "a" * 64},
            f"ticker-{frame}.manifest.json": {"model": {"virtual_sha256": "b" * 64}},
            "stock-tile.json": {"schema": "step4b-stock-renderer-tile-v2", "program_sha256": "c" * 64,
                                "pins": {"admission": "d" * 64}},
        }
        for name, doc in manifests.items():
            raw = stock.encode(doc)
            (path.parent / name).write_bytes(raw)
            spec["components"][name] = stock.digest(raw)
        spec["player_plan_sha256"] = spec["components"]["player-plan.json"]
        self.journal.compare.pinned_path.side_effect = lambda name, **_: path.parent / name
        data = stock.encode(spec)
        path.write_bytes(data)
        return data

    def test_releases_forward_ticket_with_explicit_command(self):
        with TemporaryDirectory() as scratch:
            path = Path(scratch) / "stock-plan.json"
            data = self.write_plan(path, self.head, 1021, "32000000")
            self.db.submit.return_value = {"released": True, "ticket_sha256": "a" * 64, "input": {
                "frame": 1021, "parent": self.head["carry_sha256"], "runtime_plan_sha256": stock.digest(data),
                "command_offset": 4093, "command_hex": "32000000",
            }}
            release = self.route.issue(path)
            artifact = release["command_artifact"]
            self.db.submit.assert_called_once_with("forward-turn-1021", self.head["carry_sha256"], "32000000", path)
            self.assertEqual((artifact["original_hex"], artifact["replacement_hex"]), ("00000000", "32000000"))
            self.assertEqual(artifact["interactive_ticket_sha256"], "a" * 64)
            self.assertEqual(release["command_artifact_sha256"], stock.digest(stock.encode(artifact)))
            pre = Path(self.head["carry_path"]).read_bytes()
            raw = stock.encode(artifact)
            branch = stock.bind_worker_command(pre, data, raw, stock.digest(raw))
            self.assertEqual(branch["bytes"], bytes.fromhex("32000000"))
            with self.assertRaisesRegex(ValueError, "outside the issued"):
                stock.bind_worker_command(pre + b" ", data, raw, stock.digest(raw))

    def test_backward_artifact_is_bound_to_the_backward_plan(self):
        pre = Path(self.head["carry_path"]).read_bytes()
        spec = worker_plan(self.head, 1021, "ce000000") | {"branch": "backward"}
        data = stock.encode(spec)
        request = {"frame": 1021, "parent": self.head["carry_sha256"], "runtime_plan_sha256": stock.digest(data),
                   "command_offset": 4093, "command_hex": "ce000000"}
        binding = stock.command_binding({"ticket_sha256": "a" * 64, "input": request}, stock.read(Path(self.head["carry_path"])))
        raw = stock.encode(binding["command_artifact"])
        self.assertEqual(stock.bind_worker_command(pre, data, raw, stock.digest(raw))["bytes"], bytes.fromhex("ce000000"))
        self.assertEqual(binding["command"]["command"]["forwardmove"], -50)
        sibling = stock.encode(spec | {"branch": "forward"})
        with self.assertRaisesRegex(ValueError, "outside the issued"):
            stock.bind_worker_command(pre, sibling, raw, stock.digest(raw))

    def test_cpu_plan_and_turn_on_stock_anchor_do_not_release(self):
        with TemporaryDirectory() as scratch:
            path = Path(scratch) / "stock-plan.json"
            for bad in (plan.freeze(), worker_plan(self.head, 1022, "00000500")):
                path.write_bytes(stock.encode(bad))
                with self.assertRaisesRegex(ValueError, "Worker plan"):
                    self.route.issue(path)
        self.db.submit.assert_not_called()

    def test_modified_manifests_do_not_release(self):
        with TemporaryDirectory() as scratch:
            path = Path(scratch) / "stock-plan.json"
            self.write_plan(path, self.head, 1021, "32000000")
            (path.parent / "stock-tile.json").write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "renderer manifest differs"):
                self.route.issue(path)
        self.db.submit.assert_not_called()

    def test_cpu_successor_cannot_be_used_as_the_physical_turn_parent(self):
        path = stock.ROOT / "evidence/1022-pre.cpu.json"
        self.db.head.return_value = self.head | {"frame": 1021, "carry_path": str(path),
                                                "carry_sha256": stock.digest(path.read_bytes())}
        with self.assertRaisesRegex(ValueError, "physical forward publication"):
            self.route.issue(Path("unused"))
        self.db.submit.assert_not_called()

    def test_turn_uses_the_journals_accepted_parent_and_cursor(self):
        pre = stock.read(stock.ROOT / "evidence/1022-pre.cpu.json")
        stock_frame, indexed = "a" * 64, "b" * 64
        # Simulate the journal's accepted physical result. Real acceptance
        # independently derives these provenance fields from the publications.
        pre["provenance"]["source_sha256"] |= {"frame_run": stock_frame, "renderer_indexed": indexed}
        with TemporaryDirectory() as scratch:
            root = Path(scratch)
            carry = root / "pre-tic-1022.json"
            payload = stock.encode(pre)
            carry.write_bytes(payload)
            head = self.head | {"frame": 1021, "carry_path": str(carry), "carry_sha256": stock.digest(payload),
                                "stock_frame_sha256": stock_frame, "history": self.head["history"] + [[1021, indexed]]}
            self.db.head.return_value = head
            worker = root / "stock-plan.json"
            data = self.write_plan(worker, head, 1022, "00000500")
            self.db.submit.return_value = {"released": True, "ticket_sha256": "c" * 64, "input": {
                "frame": 1022, "parent": head["carry_sha256"], "runtime_plan_sha256": stock.digest(data),
                "command_offset": 4097, "command_hex": "00000500",
            }}
            release = self.route.issue(worker)
            self.db.submit.assert_called_once_with("forward-turn-1022", head["carry_sha256"], "00000500", worker)
            self.assertEqual(release["command"]["offset"], 4097)
            self.assertEqual(release["command"]["command"]["angleturn"], 1280)

    def test_wrong_ticket_cannot_reach_physical_comparison(self):
        with TemporaryDirectory() as scratch:
            run = Path(scratch)
            data = stock.encode(worker_plan(self.head, 1021, "32000000"))
            pending = {"ticket_sha256": "a" * 64, "input": {
                "frame": 1021, "parent": self.head["carry_sha256"], "runtime_plan_sha256": stock.digest(data),
                "command_offset": 4093, "command_hex": "32000000",
            }}
            self.db.status.return_value = {"head": self.head, "pending": pending}
            pre_path = Path(self.head["carry_path"])
            binding = stock.command_binding(pending, stock.read(pre_path))
            (run / "pre-tic.json").write_bytes(pre_path.read_bytes())
            (run / "stock-plan.json").write_bytes(data)
            (run / "command.json").write_bytes(stock.encode(binding["command_artifact"]))
            (run / "start.json").write_bytes(stock.encode({
                "artifact_sha256": binding["command_artifact_sha256"], "interactive_ticket_sha256": "b" * 64,
                "command": {"offset": 4093, "bytes": "32000000"},
            }))
            (run / "frame-live.json").write_bytes(stock.encode({
                "interactive_ticket_sha256": "a" * 64, "previous_frames": self.head["history"],
            }))
            with self.assertRaisesRegex(ValueError, "ticket"):
                self.route.accept(run, run / "forbidden")
            self.assertFalse((run / "forbidden").exists())
        self.db.accept.assert_not_called()
