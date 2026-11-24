import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from runtime.combat_route_live_render import published_ticker
from runtime.stock_launcher import command_fields
from runtime.stock_session import digest, encode
from verify_evidence import EVIDENCE, native_tics, verify_draws


class DrawEvidenceTest(unittest.TestCase):
    def test_resume_accepts_the_neutral_ticker_past_the_captured_command_window(self):
        frame = 1149
        parent = "a" * 64
        with TemporaryDirectory() as scratch:
            root = Path(scratch)
            post = encode({"frame": frame, "epoch": frame, "demo": {"command": command_fields("00000000")}})
            journal = encode({})
            (root / "post-ticker.stock.json").write_bytes(post)
            (root / "ticker.stock.json").write_bytes(journal)
            proof = {"stock_execution_verified": True, "command": "00000000",
                     "poststate_sha256": digest(post), "ticker_sha256": digest(journal),
                     "prior_physical_ticker_sha256": parent}
            receipt = root / "stock.verified.json"
            receipt.write_bytes(encode(proof))
            self.assertEqual(published_ticker(root, frame, parent)[2], digest(post))
            receipt.write_bytes(encode(proof | {"command": "00000001"}))
            with self.assertRaisesRegex(ValueError, "Missing verified physical ticker publication"):
                published_ticker(root, frame, parent)

    def test_fractional_operand_is_checked_even_with_same_address(self):
        draws = json.loads((EVIDENCE / "1021-draws.json").read_bytes())
        rows = native_tics((EVIDENCE / "trace.native.log.gz").read_bytes())[1021]
        verify_draws(draws, rows, 1021)
        draws[0]["fraction"][0] += 1
        with self.assertRaisesRegex(ValueError, r"Tic 1021 native draw 1 differs"):
            verify_draws(draws, rows, 1021)

    def test_equal_values_with_wrong_abi_types_are_rejected(self):
        draws = json.loads((EVIDENCE / "1021-draws.json").read_bytes())
        rows = native_tics((EVIDENCE / "trace.native.log.gz").read_bytes())[1021]
        for key, substitute in (("flags", True), ("step_y", 0.0)):
            changed = [draws[0] | {key: substitute}, *draws[1:]]
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, f"Draw {key} must be an integer"):
                verify_draws(changed, rows, 1021)
