"""Verify deterministic annotation export with the active Web API.

Run from the repository root: python -m gui.golden.golden_export_proof
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

IMAGE = "images/tiny.png"
FORMATS = ["yolo_bbox", "yolo_seg", "coco"]
LABEL = "crack"
BOX = [2, 2, 10, 10]
POLYGON = [[2, 2], [10, 2], [10, 10], [2, 10]]


def make_dataset(root: Path) -> Path:
    dataset = root / "dataset"
    (dataset / "images").mkdir(parents=True)
    Image.new("RGB", (16, 16), "gray").save(dataset / IMAGE)
    return dataset


def export_artifacts(dataset: Path) -> dict:
    output = dataset / "output"
    paths = ("bbox/yolo/tiny.txt", "mask/yolo/tiny.txt", "bbox/coco/_annotations.coco.json")
    bbox, polygon, coco = [output / name for name in paths]
    box_row = [float(value) for value in bbox.read_text(encoding="utf-8").split()]
    polygon_row = [float(value) for value in polygon.read_text(encoding="utf-8").split()]
    assert box_row == [0, 0.375, 0.375, 0.5, 0.5], box_row
    assert polygon_row == [0, 0.125, 0.125, 0.625, 0.125, 0.625, 0.625, 0.125, 0.625], polygon_row

    coco_payload = json.loads(coco.read_text(encoding="utf-8"))
    assert [item["name"] for item in coco_payload["categories"]] == [LABEL], coco_payload
    assert [item["bbox"] for item in coco_payload["annotations"]] == [[2, 2, 8, 8]], coco_payload
    info = coco_payload.get("info", {})
    for key in ("date_created", "created_at", "date"):
        info.pop(key, None)
    return dict(zip(paths, (box_row, polygon_row, coco_payload)))


def web_export(root: Path) -> dict:
    dataset = make_dataset(root)
    environment = {
        "CRACK_TO_LABEL_APP_ROOT": str(root / "application"),
        "YOLO_CONFIG_DIR": str(root / "ultralytics"),
        "PYTHON_DOTENV_DISABLED": "1",
    }
    with patch.dict(os.environ, environment):
        from gui.backend.main import app

        with TestClient(app, base_url="http://127.0.0.1") as client:
            loaded = client.post("/api/dataset/load", json={"path": str(dataset)})
            loaded.raise_for_status()
            image_id = loaded.json()["images"][0]["id"]
            client.put("/api/dataset/labels", json={"labels": [LABEL]}).raise_for_status()
            client.put("/api/settings", json={"mask": {"polygon_detail": 0.7, "polygon_min_area": 0}}).raise_for_status()

            url = f"/api/images/{image_id}/annotations"
            saved = client.put(url, json={
                "boxes": [BOX], "box_labels": [LABEL], "box_instance_ids": [1],
                "polygons": [POLYGON], "polygon_labels": [LABEL], "polygon_instance_ids": [1],
                "export_formats": FORMATS,
            })
            saved.raise_for_status()
            reopened = client.get(url)
            reopened.raise_for_status()
            assert reopened.json()["boxes"] == [BOX], reopened.json()
            assert reopened.json()["polygons"] == [POLYGON], reopened.json()

            export = client.post("/api/export/sync", json={"formats": FORMATS})
            export.raise_for_status()
            job_id = export.json()["job_id"]
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline:
                status = client.get(f"/api/export/status/{job_id}")
                status.raise_for_status()
                result = status.json()
                if result.get("done"):
                    if result.get("error"):
                        raise RuntimeError(result["error"])
                    return export_artifacts(dataset)
                time.sleep(0.05)
            raise TimeoutError("The golden export job did not complete.")


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="ctl-golden-export-") as name:
        root = Path(name)
        first = web_export(root / "first")
        second = web_export(root / "second")
    assert first == second, [path for path in first if first[path] != second[path]]
    print(f"Deterministic Web annotation and export verified for {len(first)} artifacts.")


if __name__ == "__main__":
    main()
