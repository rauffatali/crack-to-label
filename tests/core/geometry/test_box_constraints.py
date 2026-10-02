from __future__ import annotations

import unittest

from core.editors.box_editor import Box


class BoxConstraintsTests(unittest.TestCase):
    def test_move_clamps_box_to_left_and_top_bounds(self):
        box = Box(50, 50, 150, 150, "crack")

        box.move_by(-100, -200, bounds=(0, 0, 200, 200))

        self.assertEqual((box.x1, box.y1, box.x2, box.y2), (0, 0, 100, 100))

    def test_move_clamps_box_to_right_and_bottom_bounds(self):
        box = Box(50, 50, 150, 150, "crack")

        box.move_by(200, 200, bounds=(0, 0, 200, 200))

        self.assertEqual((box.x1, box.y1, box.x2, box.y2), (100, 100, 200, 200))

    def test_resize_clamps_southeast_handle_to_bounds(self):
        box = Box(50, 50, 150, 150, "crack")

        box.resize_by("se", 100, 100, bounds=(0, 0, 200, 200))

        self.assertEqual((box.x1, box.y1, box.x2, box.y2), (50, 50, 200, 200))

    def test_resize_clamps_northwest_handle_to_bounds(self):
        box = Box(50, 50, 150, 150, "crack")

        box.resize_by("nw", -100, -100, bounds=(0, 0, 200, 200))

        self.assertEqual((box.x1, box.y1, box.x2, box.y2), (0, 0, 150, 150))

    def test_resize_rejects_dimensions_below_minimum(self):
        box = Box(50, 50, 60, 60, "crack")

        box.resize_by("se", -5, -5, min_size=10, bounds=(0, 0, 200, 200))

        self.assertEqual((box.x1, box.y1, box.x2, box.y2), (50, 50, 60, 60))


if __name__ == "__main__":
    unittest.main()
