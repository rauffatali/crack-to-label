from __future__ import annotations

import argparse
import unittest
from unittest.mock import MagicMock, patch

from miirag.cli import cmd_start


class MiiragStartTests(unittest.TestCase):
    def _args(self) -> argparse.Namespace:
        return argparse.Namespace(
            port=7878,
            backend_only=True,
            no_browser=False,
        )

    @patch("miirag.cli.webbrowser.open")
    @patch("miirag.cli.time.sleep", return_value=None)
    @patch("miirag.cli.subprocess.Popen")
    @patch("miirag.cli.resolve_project_config")
    def test_start_without_dataset_opens_setup(
        self,
        resolve_project_config,
        popen,
        _sleep,
        browser_open,
    ) -> None:
        resolve_project_config.return_value = {"dataset": {"path": ""}}
        process = MagicMock()
        process.poll.return_value = 0
        process.returncode = 0
        popen.return_value = process

        result = cmd_start(self._args())

        self.assertEqual(result, 0)
        popen.assert_called_once()
        browser_open.assert_called_once_with("http://127.0.0.1:7878/setup")

    @patch("miirag.cli.webbrowser.open")
    @patch("miirag.cli.time.sleep", return_value=None)
    @patch("miirag.cli.subprocess.Popen")
    @patch("miirag.cli.resolve_project_config")
    def test_start_with_configured_dataset_opens_miirag(
        self,
        resolve_project_config,
        popen,
        _sleep,
        browser_open,
    ) -> None:
        resolve_project_config.return_value = {"dataset": {"path": "C:/dataset"}}
        process = MagicMock()
        process.poll.return_value = 0
        process.returncode = 0
        popen.return_value = process

        result = cmd_start(self._args())

        self.assertEqual(result, 0)
        browser_open.assert_called_once_with("http://127.0.0.1:7878/miirag")


if __name__ == "__main__":
    unittest.main()
