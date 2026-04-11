"""
Golden-proof: CTk YOLO autosave == Web PUT(/annotations) disk output.

This compares artifacts under `output/` produced by:
  A) CTk/core `AnnotationSession.auto_save_yolo()`
  B) Web backend `PUT /api/images/{id}/annotations` (best-effort disk write)

Run:
  python gui/web/golden/golden_ctk_autosave_vs_web_put.py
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
from typing import Any, Dict, Tuple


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
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:  # type: ignore[attr-defined]
        try:
            payload = e.read().decode("utf-8")
        except Exception:
            payload = ""
        raise RuntimeError(f"HTTP {e.code} for {url}: {payload}") from e


def _fixture_png() -> Path:
    return _ROOT / "gui" / "web" / "frontend" / "e2e" / "fixtures" / "tiny.png"


def _fingerprints(dataset_dir: Path) -> Dict[str, str]:
    out_root = dataset_dir / "output"
    fp: Dict[str, str] = {}
    for p in sorted(out_root.rglob("*")):
        if p.is_dir():
            continue
        rel = p.relative_to(dataset_dir).as_posix()
        fp[rel] = p.read_text(encoding="utf-8")
    return fp


def main() -> int:
    vpy = _resolve_venv_python()
    if vpy != sys.executable:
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

    with tempfile.TemporaryDirectory() as td:
        ds = Path(td) / "dataset"
        (ds / "images").mkdir(parents=True, exist_ok=True)
        shutil.copy2(tiny, ds / "images" / "tiny.png")

        # ---- CTk/core autosave -------------------------------------------
        from core.controllers.annotation import AnnotationController
        from core.session.annotator import AnnotationSession
        from core.state.app import AppState

        state = AppState()
        ctrl = AnnotationController(state)
        sess = AnnotationSession(state, ctrl)
        sess.set_dataset(str(ds), ["images/tiny.png"], ["cls0"])

        # Put some geometry into the controller (image coords).
        ctrl.set_boxes_for_current([[0, 0, 1, 1]], ["cls0"])
        ctrl.set_polygons_for_current([[(0, 0), (1, 0), (0, 1)]], ["cls0"])
        ok = sess.auto_save_yolo()
        if not ok:
            raise RuntimeError("CTk auto_save_yolo returned False")

        fp_ctk = _fingerprints(ds)

        # Clear output and redo via web PUT
        shutil.rmtree(ds / "output", ignore_errors=True)

        # ---- Web backend PUT ---------------------------------------------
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
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            base = f"http://127.0.0.1:{port}"
            _wait_http_ok(f"{base}/api/health", timeout_s=60.0)
            load = _http("POST", f"{base}/api/dataset/load", {"path": str(ds)})
            if not load.get("success"):
                raise RuntimeError(load)
            img_id = int((load.get("images") or [])[0]["id"])

            # Set labels explicitly so exports don't filter them out.
            upd = _http("PUT", f"{base}/api/dataset/labels", {"labels": ["cls0"]})
            if not upd.get("success"):
                raise RuntimeError(upd)

            put = _http(
                "PUT",
                f"{base}/api/images/{img_id}/annotations",
                {
                    "boxes": [[0, 0, 1, 1]],
                    "box_labels": ["cls0"],
                    "polygons": [[[0, 0], [1, 0], [0, 1]]],
                    "polygon_labels": ["cls0"],
                },
            )
            if not put.get("success"):
                raise RuntimeError(put)
            if "memory only" in str(put.get("message", "")).lower():
                raise RuntimeError(f"Web PUT reported disk write skipped: {put}")
            # Helpful diagnostics if export unexpectedly produces no files.
            print("Web PUT message:", put.get("message"))

            if not (ds / "output").exists():
                raise RuntimeError(f"Web PUT did not create output/: {put}")
            fp_web = _fingerprints(ds)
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

        if fp_ctk != fp_web:
            print("FAIL: disk outputs differ")
            print("CTk files:", sorted(fp_ctk.keys()))
            print("Web files:", sorted(fp_web.keys()))
            print("Dataset tree (up to 50 files):")
            shown = 0
            for root, _dirs, files in os.walk(str(ds)):
                for fn in files:
                    rel = Path(root, fn).relative_to(ds).as_posix()
                    print("-", rel)
                    shown += 1
                    if shown >= 50:
                        break
                if shown >= 50:
                    break
            only_ctk = sorted(set(fp_ctk) - set(fp_web))
            only_web = sorted(set(fp_web) - set(fp_ctk))
            if only_ctk:
                print("Only CTk:", only_ctk)
            if only_web:
                print("Only Web:", only_web)
            for k in sorted(set(fp_ctk) & set(fp_web)):
                if fp_ctk[k] != fp_web[k]:
                    print("Diff:", k)
                    print("CTk:", fp_ctk[k])
                    print("Web:", fp_web[k])
            return 2

        print(f"OK: CTk autosave == web PUT disk output ({len(fp_ctk)} files).")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())

