from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from runtime import stock_launcher as stock


class StockPreflightTest(unittest.TestCase):
    def test_plan_binds_forward_and_leaves_turn_awaiting_physical_carry(self):
        plan = stock.freeze()
        self.assertEqual(plan["runtime"], "stock Prism b12128")
        self.assertEqual(plan["runtime_revision"], "d7b28968306207fd176e7ff10796ccb6be607865")
        self.assertEqual(plan["base_checkpoint_sha256"], "d406b1e912c0d2a4c124ad10bf38a76ae662fdc4d24b176451403dc7b7f30409")
        proof = json.loads((stock.ROOT / stock.PROOF).read_bytes())
        self.assertNotEqual(plan["base_checkpoint_sha256"], proof["player_language"]["original_sha256"])
        self.assertFalse(plan["launch_ready"])
        self.assertEqual(plan["frame_target"], {"positions": 17_000, "seconds": 90})
        self.assertEqual(plan["frame_limits"], {"positions": 20_000, "seconds": 90})
        forward, turn = plan["commands"]
        self.assertEqual((forward["frame"], forward["parent_frame"], forward["command_offset"]), (1021, 1020, 4093))
        self.assertEqual(forward["command_hex"], "32000000")
        self.assertEqual(forward["command"]["forwardmove"], 50)
        self.assertEqual(forward["prestate_sha256"], plan["anchor"]["carry_sha256"])
        self.assertEqual((turn["frame"], turn["parent_frame"], turn["command_offset"]), (1022, 1021, 4097))
        self.assertEqual(turn["command_hex"], "00000500")
        self.assertEqual(turn["command"]["angleturn"], 1280)
        self.assertIsNone(turn["prestate_sha256"])
        self.assertNotEqual(forward["cpu_player_graph_sha256"], turn["cpu_player_graph_sha256"])
        self.assertEqual([tic for tic, _ in plan["anchor"]["history"]], list(range(1000, 1021)))
        digest = plan.pop("plan_sha256")
        canonical = json.dumps(plan, sort_keys=True, separators=(",", ":")).encode("ascii")
        self.assertEqual(digest, sha256(canonical).hexdigest())

    def test_rejects_illegal_commands_before_reading_the_anchor(self):
        cases = (
            (("32000000", "80000500"), "terminator"),
            (("32000000", "00000500\n"), "hexadecimal"),
            (("0X320000", "00000500"), "hexadecimal"),
            (("32000000", "00000501"), "requires forward"),
            (("32000000", "00000000"), "requires forward"),
            (("ce000000", "00000500"), "requires forward"),
            (("00000500", "32000000"), "requires forward"),
        )
        with patch.object(stock, "read_anchor") as reader:
            for commands, message in cases:
                with self.subTest(commands=commands), self.assertRaisesRegex(ValueError, message):
                    stock.freeze(commands)
            reader.assert_not_called()

    def test_start_rejects_stale_or_cpu_successor_and_changed_physical_evidence(self):
        data = {name: (stock.ROOT / name).read_bytes() for name in stock.ANCHOR_PINS}
        cpu_successor = (stock.ROOT / "evidence/1022-pre.cpu.json").read_bytes()
        stale = json.loads(data[stock.CARRY])
        stale["demo"]["offset"] -= 4
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for name, payload in data.items():
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(payload)
            for name, replacement in (
                (stock.CARRY, cpu_successor),
                (stock.CARRY, json.dumps(stale).encode("ascii")),
                (stock.PROOF, data[stock.PROOF] + b"\n"),
                (stock.COMPARISON, data[stock.COMPARISON] + b"\n"),
                (stock.INDEXED, bytes([data[stock.INDEXED][0] ^ 1]) + data[stock.INDEXED][1:]),
            ):
                with self.subTest(name=name):
                    path = root / name
                    path.write_bytes(replacement)
                    with self.assertRaisesRegex(ValueError, "Pinned starting artifact differs"):
                        stock.freeze(root=root)
                    path.write_bytes(data[name])

    def test_preflight_reads_only_pinned_starting_artifacts(self):
        read_bytes = Path.read_bytes
        paths = []

        def read(path):
            paths.append(path.relative_to(stock.ROOT).as_posix())
            return read_bytes(path)

        with patch.object(Path, "read_bytes", read):
            stock.freeze()
        self.assertCountEqual(paths, stock.ANCHOR_PINS.keys())

    def test_cpu_build_manifest_does_not_enable_launch(self):
        report = {
            "schema": "qwen-it-run-doom.cpu-geometry-build.v1",
            "runtime_target": stock.RUNTIME,
            "stock_execution_verified": False,
            "frames": [{"frame": 1021, "command_hex": "32000000"}, {"frame": 1022, "command_hex": "00000500"}],
        }
        with TemporaryDirectory() as temp:
            path = Path(temp) / "build.json"
            payload = json.dumps(report).encode("ascii")
            path.write_bytes(payload)
            plan = stock.freeze(build=path)
            self.assertEqual(plan["cpu_geometry_build"]["manifest_sha256"], sha256(payload).hexdigest())
            self.assertEqual(plan["cpu_geometry_build"]["verification"], "manifest reference only")
            self.assertFalse(plan["launch_ready"])
            self.assertIsNone(plan["commands"][1]["prestate_sha256"])
            path.write_text(json.dumps(report | {"frames": report["frames"][::-1]}), encoding="ascii")
            with self.assertRaisesRegex(ValueError, "admitted command"):
                stock.freeze(build=path)
            path.write_text(json.dumps(report | {"stock_execution_verified": True}), encoding="ascii")
            with self.assertRaisesRegex(ValueError, "CPU geometry build manifest"):
                stock.freeze(build=path)


if __name__ == "__main__":
    unittest.main()
