"""
Golden-proof: Core/CTk export vs Web backend export equivalence.

This compares the *artifacts on disk* produced by:
  A) calling `core.io.export.sync_dataset_exports` directly (core path)
  B) calling the web backend endpoints (`/api/dataset/load`, `/api/export/sync`) (web path)

We normalize known non-deterministic metadata (COCO timestamps) and then compare
all files under `output/` for equivalence.

Run (from repo root):
    python gui/web/golden/golden_core_vs_web_export.py
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Tuple


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


# Ensure repo root is on sys.path so `import core.*` works when run from anywhere.
_ROOT = _repo_root()
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _resolve_venv_python() -> str:
    root = _repo_root()
    if sys.platform.startswith("win"):
        p = root / ".venv" / "Scripts" / "python.exe"
        if p.exists():
            return str(p)
    else:
        p = root / ".venv" / "bin" / "python"
        if p.exists():
            return str(p)
    return sys.executable


# If core deps (e.g. numpy) aren't available in the current interpreter, re-run using repo venv python.
try:
    import numpy as _np  # noqa: F401
except Exception:
    vpy = _resolve_venv_python()
    if vpy != sys.executable:
        raise SystemExit(subprocess.call([vpy, str(Path(__file__).resolve())]))


def _fixture_png() -> Path:
    return _repo_root() / "gui" / "web" / "frontend" / "e2e" / "fixtures" / "tiny.png"


def _make_dataset(dst_root: Path) -> Path:
    ds = dst_root / "dataset"
    (ds / "images").mkdir(parents=True, exist_ok=True)
    (ds / "masks").mkdir(parents=True, exist_ok=True)

    png = _fixture_png()
    if not png.exists():
        raise FileNotFoundError(f"Missing fixture image at: {png}")

    shutil.copy2(png, ds / "images" / "tiny.png")
    shutil.copy2(png, ds / "masks" / "tiny_mask.png")
    return ds


def _normalize_coco(obj: Dict[str, Any]) -> Dict[str, Any]:
    info = obj.get("info")
    if isinstance(info, dict):
        info.pop("date_created", None)
        info.pop("year", None)
        obj["info"] = info
    return obj


def _fingerprints(dataset_dir: Path) -> Dict[str, Tuple[str, Any]]:
    out_root = dataset_dir / "output"
    if not out_root.exists():
        raise RuntimeError(f"No export output directory found at {out_root}")

    fp: Dict[str, Tuple[str, Any]] = {}
    for p in sorted(out_root.rglob("*")):
        if p.is_dir():
            continue
        rel = p.relative_to(dataset_dir).as_posix()
        if p.suffix.lower() == ".json":
            obj = json.loads(p.read_text(encoding="utf-8"))
            fp[rel] = ("json", _normalize_coco(obj))
        else:
            fp[rel] = ("text", p.read_text(encoding="utf-8"))
    return fp


def _resolve_venv_python() -> str:
    root = _repo_root()
    if sys.platform.startswith("win"):
        p = root / ".venv" / "Scripts" / "python.exe"
        if p.exists():
            return str(p)
    else:
        p = root / ".venv" / "bin" / "python"
        if p.exists():
            return str(p)
    return sys.executable


def _wait_http_ok(url: str, timeout_s: float = 30.0) -> None:
    import urllib.request

    t0 = time.time()
    last: Exception | None = None
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if 200 <= int(resp.status) < 500:
                    return
        except Exception as e:
            last = e
            time.sleep(0.2)
    raise RuntimeError(f"Timed out waiting for {url}. Last error: {last}")


def _start_backend(base: str) -> subprocess.Popen:
    from urllib.parse import urlparse

    u = urlparse(base)
    host = u.hostname or "127.0.0.1"
    port = str(u.port or 7878)

    py = _resolve_venv_python()
    cmd = [
        py,
        "-m",
        "uvicorn",
        "gui.web.backend.main:app",
        "--host",
        host,
        "--port",
        port,
    ]
    return subprocess.Popen(
        cmd,
        cwd=str(_repo_root()),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )


def _http_client(base: str):
    import urllib.request
    import urllib.error

    base = base.rstrip("/")

    class C:
        def _req(self, method: str, path: str, body: dict | None = None) -> dict:
            data = None
            headers = {"Content-Type": "application/json"}
            if body is not None:
                data = json.dumps(body).encode("utf-8")
            req = urllib.request.Request(base + path, data=data, headers=headers, method=method)
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8"))

        def post(self, path: str, json_body: dict) -> dict:
            return self._req("POST", path, json_body)

        def put(self, path: str, json_body: dict) -> dict:
            return self._req("PUT", path, json_body)

        def get(self, path: str) -> dict:
            return self._req("GET", path, None)

    return C()


def _run_core_export(dataset_dir: Path) -> Dict[str, Tuple[str, Any]]:
    from core.io.export import sync_dataset_exports

    image_files = ["images/tiny.png"]
    class_labels = ["crack"]
    # in_memory_annotations keys can be absolute paths; sync_dataset_exports normalizes them.
    in_mem = {
        str(dataset_dir / "images" / "tiny.png"): {
            "boxes": [[0, 0, 1, 1]],
            "labels": ["crack"],
            "polygons": [[[0, 0], [1, 0], [1, 1], [0, 1]]],
            "polygon_labels": ["crack"],
        }
    }

    # Keep export parameters aligned with web defaults we set below.
    min_area = 0
    simplify_factor = 0.0007

    sync_dataset_exports(
        dataset_path=str(dataset_dir),
        image_files=image_files,
        class_labels=class_labels,
        labels_from_dataset=True,
        in_memory_annotations=in_mem,
        export_yolo=True,
        export_coco=True,
        export_voc=False,
        export_mask_binary=False,
        export_mask_multiclass=False,
        export_mask_instance=False,
        export_mask_instance_rgb=False,
        min_area=min_area,
        simplify_factor=simplify_factor,
    )

    return _fingerprints(dataset_dir)


def _run_web_export(dataset_dir: Path, base: str) -> Dict[str, Tuple[str, Any]]:
    c = _http_client(base)

    r = c.post("/api/dataset/load", {"path": str(dataset_dir)})
    assert r.get("success") is True, r
    images = r.get("images") or []
    assert images, r
    img_id = images[0]["id"]

    # Ensure label list contains our test label so exporters don't drop it.
    c.put("/api/dataset/labels", {"labels": ["crack"]})

    # Align settings used by export: simplify_factor = polygon_detail/1000, min_area from ai settings.
    c.put(
        "/api/settings",
        {
            "mask": {
                "polygon_detail": 0.7,
                "polygon_min_area": 0,
                "use_connected_components": False,
                "connectivity": 8,
                "min_area_px": 0,
                "gap_closing": 0,
            },
            "ai": {
                "min_area": 0,
                "confidence": 0.25,
                "iou_threshold": 0.45,
                "model_params": {},
            },
        },
    )

    ann = {
        "boxes": [[0, 0, 1, 1]],
        "box_labels": ["crack"],
        "polygons": [[[0, 0], [1, 0], [1, 1], [0, 1]]],
        "polygon_labels": ["crack"],
    }
    c.put(f"/api/images/{img_id}/annotations", ann)

    job = c.post("/api/export/sync", {"formats": ["yolo_bbox", "yolo_seg", "coco"]})
    job_id = job["job_id"]

    for _ in range(400):
        st = c.get(f"/api/export/status/{job_id}")
        if st.get("done"):
            if st.get("error"):
                raise RuntimeError(f"Export failed: {st}")
            break
        time.sleep(0.1)
    else:
        raise TimeoutError("Export did not finish in time")

    return _fingerprints(dataset_dir)


def main() -> None:
    import os

    base = os.environ.get("GOLDEN_BACKEND_BASE", "http://127.0.0.1:7878").rstrip("/")
    health = base + "/api/health"

    proc = _start_backend(base)
    try:
        _wait_http_ok(health, timeout_s=40.0)

        with tempfile.TemporaryDirectory(prefix="crack-to-label-coreweb-") as td:
            root = Path(td)
            ds_core = _make_dataset(root / "core")
            ds_web = _make_dataset(root / "web")

            core_fp = _run_core_export(ds_core)
            web_fp = _run_web_export(ds_web, base)

            if core_fp != web_fp:
                only_core = sorted(set(core_fp) - set(web_fp))
                only_web = sorted(set(web_fp) - set(core_fp))
                common = sorted(set(core_fp) & set(web_fp))
                changed = [k for k in common if core_fp[k] != web_fp[k]]
                raise SystemExit(
                    "Core vs Web export proof failed.\n"
                    f"- only in core: {only_core[:20]}\n"
                    f"- only in web: {only_web[:20]}\n"
                    f"- changed: {changed[:20]}\n"
                )

            print(f"OK: core export == web export ({len(core_fp)} files compared).")
    finally:
        try:
            proc.terminate()
        except Exception:
            pass
        try:
            proc.wait(timeout=10)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass


if __name__ == "__main__":
    main()

