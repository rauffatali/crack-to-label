"""
Golden-proof: CTk annotation load precedence matches web backend.

This constructs a tiny synthetic dataset that contains multiple annotation formats
for the same image(s) (YOLO, VOC, COCO, masks) and verifies that:

- CTk precedence (as implemented in `gui/ctk/annotation_window.py`) yields the
  same loaded annotations as the web endpoint `GET /api/images/{id}/annotations`.

Run:
  python gui/web/golden/annotation_precedence_ctk_vs_web.py
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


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


def _wait_http_ok(url: str, timeout_s: float = 30.0) -> None:
    import urllib.request

    t0 = time.time()
    while True:
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if 200 <= int(getattr(r, "status", 200)) < 500:
                    return
        except Exception:
            pass
        if time.time() - t0 > timeout_s:
            raise TimeoutError(f"Timed out waiting for {url}")
        time.sleep(0.2)


def _http(method: str, url: str, body: Dict[str, Any] | None = None) -> Dict[str, Any]:
    import urllib.request

    data = None
    headers = {}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:  # type: ignore[attr-defined]
        try:
            payload = e.read().decode("utf-8")
        except Exception:
            payload = ""
        raise RuntimeError(f"HTTP {e.code} for {url}: {payload}") from e


def _fixture_png() -> Path:
    return _ROOT / "gui" / "web" / "frontend" / "e2e" / "fixtures" / "tiny.png"


def _write_voc_xml(xml_path: Path, filename: str, w: int, h: int, bbox: Tuple[int, int, int, int]) -> None:
    x1, y1, x2, y2 = bbox
    xml = f"""<annotation>
  <folder>images</folder>
  <filename>{filename}</filename>
  <size><width>{w}</width><height>{h}</height><depth>3</depth></size>
  <segmented>1</segmented>
  <object>
    <name>cls0</name>
    <bndbox><xmin>{x1}</xmin><ymin>{y1}</ymin><xmax>{x2}</xmax><ymax>{y2}</ymax></bndbox>
  </object>
</annotation>
"""
    xml_path.write_text(xml, encoding="utf-8")


def _write_coco_json(coco_path: Path, image_file: str, w: int, h: int, bbox_xywh: Tuple[int, int, int, int], poly: List[float]) -> None:
    x, y, bw, bh = bbox_xywh
    obj = {
        "images": [{"id": 1, "file_name": image_file, "width": w, "height": h}],
        "categories": [{"id": 1, "name": "cls0"}],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "bbox": [x, y, bw, bh],
                "segmentation": [poly],
                "area": float(max(1, bw * bh)),
                "iscrowd": 0,
            }
        ],
    }
    coco_path.write_text(json.dumps(obj), encoding="utf-8")


def _write_yolo_txt(yolo_path: Path, w: int, h: int, bbox_xyxy: Tuple[int, int, int, int], poly_xy: List[Tuple[int, int]]) -> None:
    # YOLO bbox line: cls cx cy bw bh (normalized)
    x1, y1, x2, y2 = bbox_xyxy
    cx = ((x1 + x2) / 2.0) / w
    cy = ((y1 + y2) / 2.0) / h
    bw = abs(x2 - x1) / w
    bh = abs(y2 - y1) / h
    bbox_line = f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"

    # YOLO seg line: cls x1 y1 x2 y2 ... (normalized pairs)
    pts = []
    for x, y in poly_xy:
        pts.append(f"{x / w:.6f}")
        pts.append(f"{y / h:.6f}")
    seg_line = "0 " + " ".join(pts)
    yolo_path.write_text(bbox_line + "\n" + seg_line + "\n", encoding="utf-8")


def _make_mask_png(mask_path: Path, w: int, h: int, rect_xyxy: Tuple[int, int, int, int]) -> None:
    from PIL import Image

    x1, y1, x2, y2 = rect_xyxy
    img = Image.new("L", (w, h), 0)
    px = img.load()
    for y in range(max(0, y1), min(h, y2)):
        for x in range(max(0, x1), min(w, x2)):
            px[x, y] = 255
    img.save(mask_path)


def _ctk_load_precedence(dataset_path: str, rel_path: str, w: int, h: int, class_labels: List[str]) -> Dict[str, Any]:
    """
    Implement the exact precedence logic visible in CTk:
    - Boxes: YOLO_BBOX > VOC > COCO
    - Polys: YOLO_SEG > VOC_SEG > COCO_SEG > IMAGE_MASK
    """
    import numpy as np
    from PIL import Image

    from core.io.data_loader import (
        find_annotation_files,
        load_and_binarize_mask,
        load_coco_annotations,
        load_voc_annotations,
        load_yolo_annotations,
    )
    from core.services.mask import polygons_from_mask
    from core.services.polygon import normalize_polygons

    ann_files = find_annotation_files(rel_path, dataset_path)

    boxes: List[List[int]] = []
    box_labels: List[str] = []
    polys: List[List[Tuple[int, int]]] = []
    poly_labels: List[str] = []

    if "YOLO_BBOX" in ann_files:
        p = ann_files["YOLO_BBOX"][0]
        b, bl, _, _ = load_yolo_annotations(p, w, h, class_labels, labels_from_dataset=bool(class_labels))
        boxes, box_labels = b, bl
    if not boxes and "VOC" in ann_files:
        p = ann_files["VOC"][0]
        b, bl, _, _ = load_voc_annotations(p)
        boxes, box_labels = b, bl
    if not boxes and "COCO" in ann_files:
        p = ann_files["COCO"][0]
        b, bl, _, _ = load_coco_annotations(p, rel_path)
        boxes, box_labels = b, bl

    if "YOLO_SEG" in ann_files:
        p = ann_files["YOLO_SEG"][0]
        _, _, plys, pls = load_yolo_annotations(p, w, h, class_labels, labels_from_dataset=bool(class_labels))
        polys, poly_labels = plys, pls
    if not polys and "VOC_SEG" in ann_files:
        xml_path = ann_files.get("VOC", ("", ""))[0]
        mask_path = ann_files["VOC_SEG"][0]
        _, _, plys, pls = load_voc_annotations(xml_path, mask_path)
        polys, poly_labels = plys, pls
    if not polys and "COCO_SEG" in ann_files:
        p = ann_files["COCO_SEG"][0]
        _, _, plys, pls = load_coco_annotations(p, rel_path)
        polys, poly_labels = plys, pls
    if not polys and "IMAGE_MASK" in ann_files:
        mask_path = ann_files["IMAGE_MASK"][0]
        mask_img = load_and_binarize_mask(mask_path, orientation=1, target_size=(w, h))
        if mask_img:
            if isinstance(mask_img, Image.Image) and mask_img.size != (w, h):
                mask_img = mask_img.resize((w, h), Image.Resampling.NEAREST)
            arr = np.array(mask_img)
            raw = polygons_from_mask(mask_array=arr, min_area=0, simplify_factor=0.0007)
            if raw:
                polys = normalize_polygons(raw)
                poly_labels = ["" for _ in polys]

    # Serialize to web shape
    out = {
        "boxes": [[float(v) for v in b] for b in boxes],
        "box_labels": [str(x) for x in box_labels[: len(boxes)]],
        "polygons": [[[int(x), int(y)] for (x, y) in poly] for poly in polys],
        "polygon_labels": [str(x) for x in poly_labels[: len(polys)]],
    }
    return out


def main() -> int:
    vpy = _resolve_venv_python()
    if vpy != sys.executable:
        # Ensure Pillow/numpy/etc are available by executing in repo venv.
        raise SystemExit(subprocess.call([vpy, str(Path(__file__).resolve())]))

    tiny = _fixture_png()
    if not tiny.exists():
        raise FileNotFoundError(f"Missing fixture: {tiny}")

    import socket

    def _free_port() -> int:
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])
        s.close()
        return port

    port = _free_port()

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        ds = Path(td) / "dataset"
        (ds / "images").mkdir(parents=True, exist_ok=True)
        (ds / "labels").mkdir(parents=True, exist_ok=True)
        (ds / "Annotations").mkdir(parents=True, exist_ok=True)
        (ds / "annotations").mkdir(parents=True, exist_ok=True)
        (ds / "masks").mkdir(parents=True, exist_ok=True)

        # Two images: one with YOLO+VOC+COCO, one without YOLO (VOC vs COCO order check)
        shutil.copy2(tiny, ds / "images" / "a.png")
        shutil.copy2(tiny, ds / "images" / "b.png")

        # a.png: provide everything
        w = h = 10  # tiny fixture is 1x1 in tests, but loaders read actual file; keep these for normalization math only.
        try:
            from PIL import Image

            im = Image.open(ds / "images" / "a.png")
            w, h = im.size
        except Exception:
            pass

        _write_yolo_txt(ds / "labels" / "a.txt", w, h, (0, 0, max(1, w // 2), max(1, h // 2)), [(0, 0), (max(1, w // 2), 0), (0, max(1, h // 2))])
        _write_voc_xml(ds / "Annotations" / "a.xml", "a.png", w, h, (max(1, w // 2), max(1, h // 2), w - 1, h - 1))
        _make_mask_png(ds / "masks" / "a.png", w, h, (0, 0, max(1, w // 3), max(1, h // 3)))
        _write_coco_json(
            ds / "annotations" / "_annotations.coco.json",
            "images/a.png",
            w,
            h,
            (max(1, w // 3), max(1, h // 3), max(1, w // 3), max(1, h // 3)),
            [0.0, 0.0, float(w - 1), 0.0, float(w - 1), float(h - 1)],
        )

        # b.png: no YOLO; has VOC and COCO
        _write_voc_xml(ds / "Annotations" / "b.xml", "b.png", w, h, (1, 1, max(2, w // 2), max(2, h // 2)))
        # COCO file already covers only a.png via file_name; for b.png we create a second coco json in root (different name)
        _write_coco_json(
            ds / "coco.json",
            "images/b.png",
            w,
            h,
            (max(1, w // 2), max(1, h // 2), 1, 1),
            [1.0, 1.0, float(w - 1), 1.0, float(w - 1), float(h - 1)],
        )
        _make_mask_png(ds / "masks" / "b.png", w, h, (max(1, w // 2), 0, w - 1, max(1, h // 2)))

        # Start backend
        env = {**os.environ, "PYTHONUNBUFFERED": "1"}
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "gui.web.backend.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
            ],
            cwd=str(_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        try:
            base = f"http://127.0.0.1:{port}"
            _wait_http_ok(f"{base}/api/health", timeout_s=60.0)

            # Load dataset into session
            load = _http("POST", f"{base}/api/dataset/load", {"path": str(ds), "labels": ["cls0"]})
            if not load.get("success"):
                raise RuntimeError(load)
            images = load.get("images") or []
            by_name: Dict[str, int] = {}
            for x in images:
                rel = str(x.get("rel_path") or "")
                if not rel:
                    continue
                by_name[Path(rel).as_posix()] = int(x["id"])
                by_name[Path(rel).name] = int(x["id"])
            if ("images/a.png" not in by_name and "a.png" not in by_name) or (
                "images/b.png" not in by_name and "b.png" not in by_name
            ):
                raise RuntimeError(f"Unexpected images: {by_name}")

            for rel in ["images/a.png", "images/b.png"]:
                expected = _ctk_load_precedence(str(ds), rel, w, h, ["cls0"])
                img_id = by_name.get(rel) or by_name.get(Path(rel).name)
                if img_id is None:
                    raise RuntimeError(f"Missing id for {rel}: {by_name}")
                got = _http("GET", f"{base}/api/images/{img_id}/annotations")
                if expected != got:
                    print("FAIL:", rel)
                    print("expected:", expected)
                    print("got     :", got)
                    return 2

            print("OK: CTk precedence == web annotations load precedence (2 images).")
            return 0
        finally:
            try:
                proc.terminate()
            except Exception:
                pass
            try:
                proc.wait(timeout=5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass


if __name__ == "__main__":
    raise SystemExit(main())

