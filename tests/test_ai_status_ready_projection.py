from __future__ import annotations

from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
DISPATCH = ROOT / "gui" / "web" / "backend" / "api" / "ai_status_dispatch.py"
MAIN = ROOT / "gui" / "web" / "backend" / "main.py"


class AIStatusReadyProjectionTests(unittest.TestCase):
    def test_loaded_non_loading_state_overrides_stale_message(self) -> None:
        source = DISPATCH.read_text(encoding="utf-8")
        self.assertIn("if bool(status.loaded) and not bool(status.loading):", source)
        self.assertIn('"message": "Ready"', source)
        self.assertIn('"progress": 1.0', source)
        self.assertIn("status.model_copy", source)

    def test_authoritative_status_route_precedes_legacy_ai_router(self) -> None:
        source = MAIN.read_text(encoding="utf-8")
        authoritative = source.index("app.include_router(ai_status_dispatch.router)")
        legacy = source.index("app.include_router(ai.router)")
        self.assertLess(authoritative, legacy)


if __name__ == "__main__":
    unittest.main()
