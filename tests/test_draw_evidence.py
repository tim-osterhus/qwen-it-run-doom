import json
import unittest

from verify_evidence import EVIDENCE, native_tics, verify_draws


class DrawEvidenceTest(unittest.TestCase):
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
