import os
from pathlib import Path

import pytest
from fastapi import HTTPException

from gui.web.backend.api import miirag_review_session as review_api


def test_review_start_rejects_mismatched_setup_dataset_before_mutation(tmp_path, monkeypatch):
    loaded = tmp_path / "feedback-dataset"
    expected = tmp_path / "setup-dataset"
    loaded.mkdir()
    expected.mkdir()

    sentinel_service = object()
    sentinel_store = object()
    monkeypatch.setattr(
        review_api,
        "_context",
        lambda: (loaded, ("crack",), sentinel_service, sentinel_store),
    )

    # The guard must fire before code touches service/store lifecycle methods;
    # the object sentinels intentionally implement none of them.
    with pytest.raises(HTTPException) as caught:
        review_api.start_current_review_session(
            review_api.StartReviewSessionRequest(expected_dataset_path=str(expected))
        )

    assert caught.value.status_code == 409
    assert "does not match the dataset selected in Setup" in str(caught.value.detail)


def test_review_dataset_guard_accepts_equivalent_paths(tmp_path):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    assert review_api._same_dataset(dataset, Path(str(dataset)))
    assert review_api._same_dataset(str(dataset) + "/", str(dataset))


def test_review_dataset_guard_normalizes_windows_style_case():
    assert review_api._same_dataset(
        "C:\\Users\\Nassim\\Dataset",
        "c:\\users\\nassim\\dataset\\",
    )


def test_review_dataset_guard_preserves_posix_case_sensitivity(tmp_path):
    if os.name == "nt":
        pytest.skip("Windows dataset identity is intentionally case-insensitive.")
    upper = tmp_path / "Dataset"
    lower = tmp_path / "dataset"
    upper.mkdir()
    lower.mkdir()
    assert not review_api._same_dataset(upper, lower)
