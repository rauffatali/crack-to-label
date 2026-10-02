from __future__ import annotations

import unittest
from unittest.mock import Mock

from gui.ctk.annotation_window import SegmentationAnnotator


class RepresentativeRuntimeLifecycleTests(unittest.TestCase):
    def test_ctk_close_cancels_pending_callbacks_before_destroy(self):
        events = []
        root = Mock()
        root.after_cancel.side_effect = lambda callback_id: events.append(
            ("cancel", callback_id)
        )
        root.destroy.side_effect = lambda: events.append(("destroy", None))
        window = SegmentationAnnotator.__new__(SegmentationAnnotator)
        window.root = root
        window._save_session_state = Mock()
        window._render_after_id = "after#zoom"
        window._ui_refresh_after_id = "after#ui"
        window._box_list_after_id = None
        window._poly_list_after_id = None
        window._tool_btn_after_id = None
        window._canvas_render_after_id = None

        SegmentationAnnotator._on_app_close(window)

        self.assertEqual(
            events,
            [
                ("cancel", "after#zoom"),
                ("cancel", "after#ui"),
                ("destroy", None),
            ],
        )
        window._save_session_state.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
