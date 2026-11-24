from pathlib import Path
import unittest

from runtime import combat_door as door


STUDY = (Path(__file__).resolve().parents[2]
         / "qwenpu-bonsai/work/stock-speed-study/stage5-portability/native4b"
         / "frontier/rethink/frame1000-stock-render/step4b")
F = door.FRACUNIT


@unittest.skipUnless(STUDY.is_dir(), "Requires the existing Step 4B stock circuit source")
class CombatDoorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph = door.DoorGraph(STUDY)

    def check_step(self, operands, expected):
        forward = self.graph.packet(operands)
        reverse = self.graph.packet(operands, reverse=True)
        self.assertEqual(forward.tobytes(), reverse.tobytes())
        self.assertEqual(self.graph.decode(forward), expected)

    def test_live_odd_height_overshoot_and_variable_wait(self):
        operands = {"floorheight": 7 * F, "ceilingheight": 250 * F, "topheight": 253 * F,
                    "direction": 1, "topwait": 171, "topcountdown": 0, "active": 1}
        moved = {"ceilingheight": 252 * F, "direction": 1, "topcountdown": 0, "active": 1}
        self.check_step(operands, moved)
        self.check_step(operands | moved, moved | {"ceilingheight": 253 * F, "direction": 0, "topcountdown": 171})

    def test_inactive_door_keeps_stale_motion_and_timer(self):
        operands = {"floorheight": 7 * F, "ceilingheight": 7 * F, "topheight": 253 * F,
                    "direction": 0, "topwait": 171, "topcountdown": 1, "active": 0}
        self.check_step(operands, {field: operands[field] for field in door.OUTPUTS})
        with self.assertRaisesRegex(ValueError, "whole map-unit"):
            self.graph.packet(operands | {"ceilingheight": 7 * F + 1})


if __name__ == "__main__":
    unittest.main()
