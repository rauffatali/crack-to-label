"""
Golden-proof: ensure web backend export is deterministic.

This script runs the same in-memory annotation + export sequence twice on two
temporary copies of a tiny dataset and asserts the written export artifacts are
equivalent (after normalizing known non-deterministic metadata like COCO timestamps).

Run (from repo root):
    python gui/web/golden/golden_export_proof.py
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
    # gui/web/golden/golden_export_proof.py -> repo root
    return Path(__file__).resolve().parents[3]


def _fixture_png() -> Path:
    # Reuse the Playwright fixture image already in-repo
    return _repo_root() / "gui" / "web" / "frontend" / "e2e" / "fixtures" / "tiny.png"


def _make_dataset_copy(dst_root: Path) -> Path:
    ds = dst_root / "dataset"
    (ds / "images").mkdir(parents=True, exist_ok=True)
    (ds / "masks").mkdir(parents=True, exist_ok=True)

    png = _fixture_png()
    if not png.exists():
        raise FileNotFoundError(f"Missing fixture image at: {png}")

    # 1×1 PNG is fine for exercising IO pipelines
    shutil.copy2(png, ds / "images" / "tiny.png")
    # Mask presence should be detected by the dataset index (mask stats parity)
    shutil.copy2(png, ds / "masks" / "tiny_mask.png")
    return ds


def _normalize_coco(obj: Dict[str, Any]) -> Dict[str, Any]:
    info = obj.get("info")
    if isinstance(info, dict):
        # Non-deterministic fields
        info.pop("date_created", None)
        info.pop("year", None)
        obj["info"] = info
    return obj


def _wait_http_ok(url: str, timeout_s: float = 30.0) -> None:
    import urllib.request
    import urllib.error

    t0 = time.time()
    last_err: Exception | None = None
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                # any non-5xx response counts as "up enough"
                if 200 <= int(resp.status) < 500:
                    return
        except Exception as e:
            last_err = e
            time.sleep(0.2)
    raise RuntimeError(f"Timed out waiting for {url}. Last error: {last_err}")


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


def _start_backend(base: str) -> subprocess.Popen | None:
    """
    Start uvicorn in a subprocess unless GOLDEN_SKIP_START=1.
    Returns the Popen handle (caller must terminate), or None if skipped.
    """
    import os

    if os.environ.get("GOLDEN_SKIP_START", "0") == "1":
        return None

    # Extract host/port from base like http://127.0.0.1:7878
    from urllib.parse import urlparse

    u = urlparse(base)
    host = u.hostname or "127.0.0.1"
    port = str(u.port or 7878)

    py = os.environ.get("CTL_PYTHON") or _resolve_venv_python()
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

    proc = subprocess.Popen(
        cmd,
        cwd=str(_repo_root()),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    return proc


def _drain_startup_output(proc: subprocess.Popen, timeout_s: float = 10.0) -> str:
    """
    Read some backend stdout to help diagnose startup failures (e.g. missing deps).
    Best-effort: returns collected text.
    """
    if not proc.stdout:
        return ""
    t0 = time.time()
    out = []
    while time.time() - t0 < timeout_s:
        line = proc.stdout.readline()
        if not line:
            # process may have exited
            if proc.poll() is not None:
                break
            time.sleep(0.1)
            continue
        out.append(line)
        # Stop once uvicorn reports it is running
        if "Uvicorn running on" in line or "Application startup complete" in line:
            break
    return "".join(out)


def _collect_output_fingerprints(dataset_dir: Path) -> Dict[str, Tuple[str, Any]]:
    """
    Return a map of relative path -> (kind, payload) where:
      - kind == "text": payload is str
      - kind == "json": payload is normalized JSON object
    """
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


def _run_once() -> Dict[str, Tuple[str, Any]]:
    with tempfile.TemporaryDirectory(prefix="crack-to-label-golden-") as td:
        root = Path(td)
        dataset_dir = _make_dataset_copy(root)

        # Prefer in-process TestClient if fastapi is installed; otherwise call a running backend.
        try:
            from fastapi.testclient import TestClient  # type: ignore
            from gui.web.backend.main import app  # noqa: WPS433

            class C:
                def __init__(self):
                    self._c = TestClient(app)

                def post(self, path: str, json_body: dict) -> dict:
                    r = self._c.post(path, json=json_body)
                    r.raise_for_status()
                    return r.json()

                def put(self, path: str, json_body: dict) -> dict:
                    r = self._c.put(path, json=json_body)
                    r.raise_for_status()
                    return r.json()

                def get(self, path: str) -> dict:
                    r = self._c.get(path)
                    r.raise_for_status()
                    return r.json()

            c = C()
        except Exception:
            import urllib.request
            import urllib.error
            import os

            base = os.environ.get("GOLDEN_BACKEND_BASE", "http://127.0.0.1:7878").rstrip("/")

            class C:
                def _req(self, method: str, path: str, body: dict | None = None) -> dict:
                    data = None
                    headers = {"Content-Type": "application/json"}
                    if body is not None:
                        data = json.dumps(body).encode("utf-8")
                    req = urllib.request.Request(base + path, data=data, headers=headers, method=method)
                    try:
                        with urllib.request.urlopen(req, timeout=30) as resp:
                            return json.loads(resp.read().decode("utf-8"))
                    except urllib.error.HTTPError as e:
                        raise RuntimeError(f"{method} {path} failed: {e.code} {e.read().decode('utf-8', 'ignore')}")
                    except urllib.error.URLError as e:
                        raise RuntimeError(
                            f"Cannot reach backend at {base}. Start it first (uvicorn on 7878), "
                            f"or set GOLDEN_BACKEND_BASE. Underlying error: {e}"
                        )

                def post(self, path: str, json_body: dict) -> dict:
                    return self._req("POST", path, json_body)

                def put(self, path: str, json_body: dict) -> dict:
                    return self._req("PUT", path, json_body)

                def get(self, path: str) -> dict:
                    return self._req("GET", path, None)

            c = C()

        # Load dataset
        payload = c.post("/api/dataset/load", {"path": str(dataset_dir)})
        assert payload.get("success") is True, payload
        images = payload.get("images") or []
        assert images, payload
        img_id = images[0]["id"]

        # Write a tiny annotation set (both box + polygon) so export writes multiple formats
        ann = {
            "boxes": [[0, 0, 1, 1]],
            "box_labels": ["crack"],
            "polygons": [[[0, 0], [1, 0], [1, 1], [0, 1]]],
            "polygon_labels": ["crack"],
        }
        c.put(f"/api/images/{img_id}/annotations", ann)

        # Export
        r = c.post("/api/export/sync", {"formats": ["yolo_bbox", "yolo_seg", "coco"]})
        job_id = r["job_id"]

        # Poll until done
        for _ in range(400):  # ~40s worst case
            s = c.get(f"/api/export/status/{job_id}")
            if s.get("done"):
                if s.get("error"):
                    raise RuntimeError(f"Export failed: {s}")
                break
        else:
            raise TimeoutError("Export did not finish in time")

        return _collect_output_fingerprints(dataset_dir)


def main() -> None:
    import os

    base = os.environ.get("GOLDEN_BACKEND_BASE", "http://127.0.0.1:7878").rstrip("/")
    health = base + "/api/health"

    proc = _start_backend(base)
    try:
        if proc is not None:
            startup = _drain_startup_output(proc, timeout_s=12.0)
        else:
            startup = ""
        try:
            _wait_http_ok(health, timeout_s=40.0)
        except Exception as e:
            if proc is not None:
                code = proc.poll()
                more = ""
                try:
                    more = _drain_startup_output(proc, timeout_s=2.0)
                except Exception:
                    pass
                raise RuntimeError(
                    "Backend did not become ready.\n"
                    f"- health: {health}\n"
                    f"- exit_code: {code}\n"
                    f"- startup_output:\n{startup}{more}\n"
                    f"- error: {e}\n"
                    "Tip: ensure your repo `.venv` has backend deps installed (uvicorn/fastapi), "
                    "or set CTL_PYTHON to a python that has them."
                ) from e
            raise
        a = _run_once()
        b = _run_once()
    finally:
        if proc is not None:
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

    if a != b:
        # Provide a compact diff hint
        only_a = sorted(set(a) - set(b))
        only_b = sorted(set(b) - set(a))
        common = sorted(set(a) & set(b))
        changed = [k for k in common if a[k] != b[k]]
        raise SystemExit(
            "Golden export proof failed (non-deterministic outputs).\n"
            f"- only in run A: {only_a[:10]}\n"
            f"- only in run B: {only_b[:10]}\n"
            f"- changed: {changed[:10]}\n"
        )
    print(f"OK: export artifacts deterministic ({len(a)} files compared).")


if __name__ == "__main__":
    main()

