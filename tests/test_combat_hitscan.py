from pathlib import Path
import unittest

from runtime import combat_hitscan as hitscan


STUDY = (Path(__file__).resolve().parents[2]
         / "qwenpu-bonsai/work/stock-speed-study/stage5-portability/native4b"
         / "frontier/rethink/frame1000-stock-render/step4b")


@unittest.skipUnless(STUDY.is_dir(), "Requires the existing Step 4B stock circuit source")
class HitscanTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph = hitscan.HitscanGraph(STUDY)

    def packet(self, operands):
        forward = self.graph.packet(operands)
        reverse = self.graph.packet(operands, reverse=True)
        self.assertEqual(forward.tobytes(), reverse.tobytes())
        return self.graph.decode(forward)

    def test_rng_wrap_and_signed_spread_use_live_operands(self):
        seed = 0xFEDCBA98
        operands = {"rng_index": 255, **hitscan.limbs("rng_seed", seed),
                    "gun_byte": 254, "misfire1": 0, "misfire2": 255}
        result = self.packet(operands)
        source = self.graph.source
        next_seed = (seed * source.rng_mul + source.rng_add + 2 * hitscan.GAME_BANK) & hitscan.MASK32
        self.assertEqual((result["rng_index"], result["rng_draw"], hitscan.word(result, "rng_seed")),
                         (0, source.rng_table[0], next_seed))
        angle_high = result["angle2_out"] + 256 * result["angle3_out"]
        self.assertEqual(angle_high, (-255 << 2) & 65535)
        self.assertEqual(result["damage"], 15)

    def test_exact_intercept_boundaries_and_negative_midpoint(self):
        candidates = {"lower": -25, "upper": 0, "bottom": -22, "top": -5, "slope": -22, "eligible": 1}
        thing = self.packet(candidates)
        self.assertEqual((thing["aim_take"], thing["aim_stop"], thing["impact_take"]), (1, 0, 1))
        self.assertEqual(hitscan.word(thing, "middle_out", 3) - hitscan.SLOPE_LIMIT, -13)
        line = self.packet(candidates | {"is_line": 1})
        self.assertEqual((line["aim_take"], line["aim_stop"], line["impact_take"]), (0, 0, 0))
        self.assertEqual(self.packet(candidates | {"is_line": 1, "top": -22})["aim_stop"], 1)
        self.assertEqual(self.packet(candidates | {"is_line": 1, "slope": -23})["impact_take"], 1)
        self.assertEqual(self.packet(candidates | {"eligible": 0})["impact_take"], 0)

    def test_signed_fixed_projection_and_barrel_death(self):
        origin = (-125432123, 225352272, -6318355)
        coeff = (-3450123, 100020696, 1125771)
        frac = 75
        operands = hitscan.coordinates(origin, coeff) | hitscan.limbs("factor", frac, 3)
        result = self.packet(operands | {"impact": 1, "thing": 1, "is_hit": 1,
                                         "health_bias": 133, "damage_in": 10, "death_tics": 2, "duration": 254})
        expected = [base + (value * (frac - 320) >> 16) for base, value in zip(origin, coeff, strict=True)]
        self.assertEqual(hitscan.projected(result), expected)
        self.assertEqual((result["health_out"] - 128, result["killed"], result["kill_tics"]), (-5, 1, 1))

    def test_live_puff_jitter_lastlook_and_duration(self):
        spot = (-234, 345, -1234567)
        operands = hitscan.coordinates(spot) | {"puff": 1, "jitter1": 18, "jitter2": 229,
                                                "look_byte": 255, "duration": 146}
        result = self.packet(operands)
        self.assertEqual(hitscan.projected(result), [spot[0], spot[1], spot[2] + ((18 - 229) << 10)])
        self.assertEqual((result["lastlook"], result["duration_out"]), (3, 2))


if __name__ == "__main__":
    unittest.main()
