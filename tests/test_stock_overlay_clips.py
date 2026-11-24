from types import SimpleNamespace
import unittest

from stock_draw.qualify import digest, encode
from stock_draw.world import checked_clip_input


KERNEL = SimpleNamespace(
    LANES=2,
    HEIGHT=50,
    STATE=("top_clip_plus_1", "bottom_clip_plus_1", "solid_occupancy"),
    OUTPUTS=("top_clip_plus_1", "bottom_clip_plus_1", "solid_occupancy"),
)
CAMERA = {"x": 1, "y": 2, "viewz": 3, "angle": 4}


class OverlayClipTest(unittest.TestCase):
    def setUp(self):
        self.scene = SimpleNamespace(x=1, y=2, z=3, angle=4, solid=2,
                                     top_clip=[-1, 24, -1, -1], bottom_clip=[50, 25, 50, 50])
        self.inputs = {"camera": CAMERA, "walls": [{
            "fragment": 1, "seg": 10, "first": 1, "end": 2, "scale1": 256,
            "scale_step": 0, "flags": [0], "columns": [(1, 49, 3, 0, 0)],
        }]}
        self.tiles = [{
            "fragment": 1, "segment": 10, "first": 1, "end": 2,
            "tile_first": 0, "next_tile": 2, "fragment_done": 1, "terminal_position": 5,
            "scale": 256, "scale_step": 0, "wall_flags": [0], "selected": [0, 1],
            "output": [0, 25, 51, 26, 0, 1],
        }]
        self.receipt = self.clip_receipt()

    def clip_receipt(self):
        return {"tiles": 1, "fragments": 1, "terminal_fields_sha256": digest(encode(self.tiles))}

    def bind(self, receipt=None, camera=CAMERA):
        inputs = checked_clip_input(self.scene, self.inputs, self.tiles, receipt or self.receipt, KERNEL, 4, camera)
        return inputs["walls"][0]["columns"]

    def test_world_columns_come_from_stock_clip_terminal(self):
        self.assertEqual(self.bind(), [(1, 24, 25, 0, 1)])
        self.tiles[0]["output"][3] = 25
        self.scene.bottom_clip[1] = 24
        self.assertEqual(self.bind(self.clip_receipt()), [(1, 24, 24, 0, 1)])

    def test_rejects_changed_and_stale_clip_terminals(self):
        self.tiles[0]["output"][3] = 25
        with self.assertRaisesRegex(ValueError, "terminal receipt differs"):
            self.bind()
        with self.assertRaisesRegex(ValueError, "belong to a different camera"):
            self.bind(self.clip_receipt(), CAMERA | {"angle": 5})
        with self.assertRaisesRegex(ValueError, "differs from the recurrent carry"):
            self.bind(self.clip_receipt())
        self.tiles[0]["fragment"] = 2
        with self.assertRaisesRegex(ValueError, "Unexpected stock clip terminal"):
            self.bind(self.clip_receipt())


if __name__ == "__main__":
    unittest.main()
