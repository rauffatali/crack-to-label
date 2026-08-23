from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
POLICY = ROOT / "gui" / "web" / "frontend" / "src" / "api" / "installTrainerHttpPolicy.ts"
APP = ROOT / "gui" / "web" / "frontend" / "src" / "App.tsx"


class TrainerBackendLivenessPolicyTests(unittest.TestCase):
    def test_recent_real_api_success_can_cover_delayed_health_probe(self):
        text = POLICY.read_text(encoding="utf-8")
        self.assertIn("BACKEND_API_ACTIVITY_GRACE_MS", text)
        self.assertIn("lastSuccessfulApiAt = Date.now()", text)
        self.assertIn("lastVerifiedHealthResponse", text)
        self.assertIn("recordBackendSuccess(response)", text)
        self.assertIn("recentApiActivityHealthFallback(error)", text)
        self.assertIn("candidate?.config?.url !== '/health'", text)
        self.assertIn("backendRecentlyResponsive", text)
        self.assertIn("if (!backendRecentlyResponsive()) return null", text)

    def test_successful_api_traffic_clears_global_offline_state(self):
        policy = POLICY.read_text(encoding="utf-8")
        app = APP.read_text(encoding="utf-8")
        self.assertIn("BACKEND_API_SUCCESS_EVENT", policy)
        self.assertIn("dispatchBackendSuccess", policy)
        self.assertIn("BACKEND_API_SUCCESS_EVENT", app)
        self.assertIn("markResponsiveFromApiTraffic", app)
        self.assertIn("setConnection('connected')", app)
        self.assertIn("backendRecentlyResponsive()", app)

    def test_trainer_poll_reads_are_single_flight_and_duplicates_do_not_signal_outage(self):
        policy = POLICY.read_text(encoding="utf-8")
        self.assertIn("trainerReadsInFlight", policy)
        self.assertIn("beginSingleFlightTrainerRead", policy)
        self.assertIn("trainerReadsInFlight.has(key)", policy)
        self.assertIn("Duplicate Trainer poll suppressed", policy)
        self.assertIn("trainerReadsInFlight.add(key)", policy)
        self.assertIn("ERR_CANCELED", policy)
        self.assertNotIn("previous.abort()", policy)

    def test_cached_health_does_not_replace_real_outage_detection(self):
        policy = POLICY.read_text(encoding="utf-8")
        app = APP.read_text(encoding="utf-8")
        self.assertIn("if (fallback) return fallback", policy)
        self.assertIn("return Promise.reject(error)", policy)
        self.assertIn("BACKEND_OUTAGE_WARNING_DELAY_MS", app)
        self.assertIn("Lost connection to backend", app)
        self.assertIn("Backend busy…", app)


if __name__ == "__main__":
    unittest.main()
