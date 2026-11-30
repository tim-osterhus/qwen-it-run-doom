"""Exercise the L4 console adapter's checks without a CUDA device."""

from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from console import opening_runner as opening
from console.session import ApiError, Session


class OpeningFixtureTest(unittest.TestCase):
    def test_seals_inputs_and_only_publishes_after_result_check(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            choice = root / "prepared"
            choice.mkdir()
            image = bytes(4000)
            pixels = sha256(image).hexdigest()
            fixtures = {
                "accepted.indexed": image,
                "opening.verified.json": json.dumps({
                    "display": 1, "world_sha256": "saved-world", "indexed_sha256": pixels,
                }).encode(),
                "verify_release.py": b"# mock verifier",
                "opening_choice_l4.py": b"# mock worker",
            }
            for name, data in fixtures.items():
                (choice / name).write_bytes(data)
            manifest = root / "manifest.json"
            manifest_bytes = json.dumps({
                "fixture_files": {name: {"bytes": len(data), "sha256": sha256(data).hexdigest()}
                                  for name, data in fixtures.items()},
                "release_ggufs": [], "upstream_policy": [],
            }).encode()
            manifest.write_bytes(manifest_bytes)
            with patch.object(opening, "MANIFEST_SHA256", sha256(manifest_bytes).hexdigest()):
                runner = opening.OpeningRunner(choice, manifest, root / "jobs")
                (choice / "opening_choice_l4.py").write_bytes(b"modified")
                with self.assertRaises(opening.RunnerError):
                    opening.OpeningRunner(choice, manifest, root / "jobs")
                (choice / "opening_choice_l4.py").write_bytes(fixtures["opening_choice_l4.py"])

            session = Session(runner, bytes(768))
            head = session.snapshot()["frame"]["state_id"]
            calls = []
            fail_result = True

            def run(argv, *, cwd, **kwargs):
                calls.append(tuple(argv[2:]))
                if argv[2] == "opening_choice_l4.py":
                    (cwd / "results").mkdir()
                    (cwd / "results/full.indexed").write_bytes(image)
                    (cwd / "results/choice.json").write_text(json.dumps({
                        "choice": "turn_right", "frame_sha256": pixels, "frame_positions": 1291,
                    }))
                if argv[-1] == "--result" and fail_result:
                    raise subprocess.CalledProcessError(1, argv)

            with patch.object(Path, "symlink_to", Path.hardlink_to):
                with patch.object(opening.subprocess, "run", side_effect=run):
                    with self.assertRaises(ApiError):
                        session.turn(head, scripted=True)
                    self.assertEqual(session.snapshot()["frame"]["state_id"], head)
                    fail_result = False
                    successor = session.turn(head, scripted=True)
            self.assertEqual(successor["frame"]["tic"], 2)
            self.assertEqual(successor["frame"]["verification"]["metrics"]["model_choice"], "Turn right")
            self.assertEqual(successor["allowed"], [])
            self.assertEqual([args[-1] for args in calls], ["--inputs", ".", "--result"] * 2)
            self.assertEqual(len(list((root / "jobs").iterdir())), 2)


if __name__ == "__main__":
    unittest.main()
