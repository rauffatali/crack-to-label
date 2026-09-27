from __future__ import annotations

import unittest
from pathlib import Path


class SnapshotExecutionRouteOrderTests(unittest.TestCase):
    def test_snapshot_execution_dispatch_is_mounted_before_other_trainer_routes(self) -> None:
        source = (
            Path(__file__).resolve().parents[1]
            / "gui"
            / "web"
            / "backend"
            / "main.py"
        ).read_text(encoding="utf-8")

        snapshot_dispatch = source.index(
            "app.include_router(trainer_snapshot_execution_dispatch.router)"
        )
        task_dispatch = source.index("app.include_router(trainer_task_dispatch.router)")
        legacy = source.index("app.include_router(trainer.router)")

        self.assertLess(snapshot_dispatch, task_dispatch)
        self.assertLess(snapshot_dispatch, legacy)


if __name__ == "__main__":
    unittest.main()
