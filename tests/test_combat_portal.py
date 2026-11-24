from itertools import product
from pathlib import Path
import unittest

from runtime import combat_portal as portal


STUDY = (Path(__file__).resolve().parents[2]
         / "qwenpu-bonsai/work/stock-speed-study/stage5-portability/native4b"
         / "frontier/rethink/frame1000-stock-render/step4b")


@unittest.skipUnless(STUDY.is_dir(), "Requires the existing Step 4B stock circuit source")
class CombatPortalTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph = portal.PortalGraph(STUDY)

    def test_signed_overlap_and_all_flag_combinations(self):
        for heights in (
            (portal.HEIGHT_MIN, portal.HEIGHT_MAX, -1, 0),
            (portal.HEIGHT_MIN, 0, 0, portal.HEIGHT_MAX),
            (0, portal.HEIGHT_MAX, portal.HEIGHT_MIN, 0),
            (-2, -2, -3, 0),
            (-3, 0, -2, -2),
        ):
            edges = [heights + bits for bits in product((0, 1), repeat=3)]
            forward = self.graph.packet(edges)
            reverse = self.graph.packet(edges, reverse=True)
            with self.subTest(heights=heights):
                self.assertEqual(forward.tobytes(), reverse.tobytes())
                portal.check_edges(zip(edges, self.graph.decode(forward, len(edges)), strict=True))

    def test_rejects_fractional_heights_and_invalid_terminal(self):
        self.assertEqual(portal.whole_units(-portal.FRACUNIT), -1)
        with self.assertRaisesRegex(ValueError, "whole map-unit"):
            portal.whole_units(-portal.FRACUNIT + 1)
        with self.assertRaisesRegex(ValueError, "outside the admitted"):
            self.graph.packet([(0, portal.HEIGHT_MAX + 1, 0, 1, 1, 0, 0)])
        terminal = self.graph.packet([(0, 1, 0, 1, 1, 0, 0)])
        terminal[2] = 1 / 256
        with self.assertRaisesRegex(ValueError, "Malformed portal terminal"):
            self.graph.decode(terminal, 1)
