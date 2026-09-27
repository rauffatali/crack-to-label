"""Regression contract for reactive Trainer results navigation."""

from __future__ import annotations

from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "gui" / "web" / "frontend" / "src" / "pages" / "TrainerPageV2Scrollable.tsx"
RESULTS = ROOT / "gui" / "web" / "frontend" / "src" / "components" / "TrainingResultsWorkspace.tsx"


class TrainerResultsNavigationTests(unittest.TestCase):
    def test_direct_run_identity_tracks_router_location_instead_of_initial_state(self) -> None:
        source = PAGE.read_text(encoding="utf-8")
        self.assertIn("useLocation", source)
        self.assertIn("const location = useLocation()", source)
        self.assertIn(
            "const directRunId = useMemo(() => directRunIdFromSearch(location.search), [location.search])",
            source,
        )
        self.assertNotIn("const [directRunId] = useState(() => readDirectRunId())", source)
        self.assertIn("onClose={() => navigate('/trainer')}", source)

    def test_results_button_calls_owner_close_handler(self) -> None:
        source = RESULTS.read_text(encoding="utf-8")
        self.assertIn("onClick={onClose}>← Back to models</button>", source)


if __name__ == "__main__":
    unittest.main()
