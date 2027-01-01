"""Compare core and Web annotation exports on the same synthetic dataset.

Run from the repository root: python -m gui.golden.golden_core_vs_web_export
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from unittest.mock import patch

from gui.golden.golden_export_proof import (
    BOX, IMAGE, LABEL, POLYGON, export_artifacts, make_dataset, web_export,
)


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="ctl-golden-core-web-") as name:
        root = Path(name)
        dataset = make_dataset(root / "core")
        with patch.dict(os.environ, {"CRACK_TO_LABEL_APP_ROOT": str(root / "core-app")}):
            from core.io.export import sync_dataset_exports

            results = sync_dataset_exports(
                dataset_path=str(dataset),
                image_files=[IMAGE],
                class_labels=[LABEL],
                labels_from_dataset=True,
                in_memory_annotations={str(dataset / IMAGE): {
                    "boxes": [BOX], "labels": [LABEL], "box_instance_ids": [1],
                    "polygons": [POLYGON], "polygon_labels": [LABEL], "polygon_instance_ids": [1],
                }},
                export_yolo=True,
                export_coco=True,
                export_voc=False,
                export_mask_binary=False,
                export_mask_multiclass=False,
                export_mask_instance=False,
                export_mask_instance_rgb=False,
            )
        assert results and all(ok for _, ok, _ in results), results
        core = export_artifacts(dataset)
        web = web_export(root / "web")

    assert core == web, [path for path in core if core[path] != web[path]]
    print(f"Core and Web annotation export parity verified for {len(core)} artifacts.")


if __name__ == "__main__":
    main()
