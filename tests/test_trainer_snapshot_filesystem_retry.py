from pathlib import Path
import os

import pytest

from core.trainer import snapshot_materialization as materialization
from gui.web.backend.api import trainer_snapshot_fast_io as fast_io


def test_replace_retries_transient_permission_errors_without_user_resume():
    attempts = []
    sleeps = []

    def flaky_replace(source, destination):
        attempts.append((source, destination))
        if len(attempts) < 4:
            raise PermissionError(13, "sharing violation")

    fast_io._replace_with_retry(
        Path("source.tmp"),
        Path("destination.json"),
        replace_fn=flaky_replace,
        sleep_fn=sleeps.append,
    )

    assert len(attempts) == 4
    assert len(sleeps) == 3
    assert all(delay > 0 for delay in sleeps)


def test_replace_does_not_retry_missing_source_or_unrelated_failure():
    attempts = []

    def missing_replace(source, destination):
        attempts.append((source, destination))
        raise FileNotFoundError(2, "source disappeared")

    with pytest.raises(FileNotFoundError):
        fast_io._replace_with_retry(
            Path("missing.tmp"),
            Path("destination.json"),
            replace_fn=missing_replace,
            sleep_fn=lambda _delay: None,
        )

    assert len(attempts) == 1


def test_install_hardens_materializer_os_without_monkeypatching_stdlib():
    stdlib_replace = os.replace

    fast_io.install_snapshot_fast_io()

    assert isinstance(materialization.os, fast_io._RetryingOS)
    assert os.replace is stdlib_replace


def test_retry_budget_remains_bounded_when_lock_never_clears(monkeypatch):
    monkeypatch.setattr(fast_io, "_REPLACE_RETRIES", 3)
    attempts = []

    def permanently_locked(source, destination):
        attempts.append((source, destination))
        raise PermissionError(13, "still locked")

    with pytest.raises(PermissionError):
        fast_io._replace_with_retry(
            Path("source.tmp"),
            Path("destination.json"),
            replace_fn=permanently_locked,
            sleep_fn=lambda _delay: None,
        )

    assert len(attempts) == 3
