import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from runtime.combat_route_live_render import published_ticker, sampler_overlay_run
from runtime.stock_launcher import command_fields
from runtime.stock_session import digest, encode
from verify_evidence import EVIDENCE, native_tics, verify_draws


class DrawEvidenceTest(unittest.TestCase):
    def test_tall_patch_uses_linear_sampler_only_inside_the_wrap_interval(self):
        frac = 65536
        draw = {"kind": "column", "asset_kind": "P", "texheight": 129, "length": 23,
                "fraction": [0, 0], "step_x": 4 * frac, "step_y": 0}
        self.assertEqual(sampler_overlay_run(draw, 8, frac), draw | {"texheight": 0})
        reverse = draw | {"fraction": [92 * frac, 0], "step_x": -4 * frac}
        self.assertEqual(sampler_overlay_run(reverse, 8, frac), reverse | {"texheight": 0})
        for fields in ({"fraction": [37 * frac, 0]}, {"fraction": [-1, 0]}, {"asset_kind": "T"},
                       {"texheight": 128}, {"texheight": 225}, {"step_y": frac}):
            with self.subTest(fields=fields):
                wrapped = draw | fields
                self.assertIs(sampler_overlay_run(wrapped, 8, frac), wrapped)
        fill = {"kind": "fill", "color": 4}
        self.assertIs(sampler_overlay_run(fill, 8, frac), fill)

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
