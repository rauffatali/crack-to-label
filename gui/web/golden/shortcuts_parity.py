"""
Golden-proof: CTk shortcut bindings are present in the web shortcuts dataset.

Rule:
- Every (group, keys, description) tuple from CTk must exist in web shortcuts
  with identical strings.
- Web may define extra shortcuts (navigation, etc.).

Run:
  python gui/web/golden/shortcuts_parity.py
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


_ROOT = _repo_root()
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _ctk_rows() -> set[tuple[str, str, str]]:
    """
    Parse `SegmentationAnnotator.SHORTCUT_BINDINGS` without importing CTk modules.

    Importing `gui.ctk.annotation_window` requires `customtkinter` to be installed,
    which isn't necessary for this proof.
    """
    p = _ROOT / "gui" / "ctk" / "annotation_window.py"
    mod = ast.parse(p.read_text(encoding="utf-8"))

    value_node = None
    for node in ast.walk(mod):
        if isinstance(node, ast.ClassDef) and node.name == "SegmentationAnnotator":
            for stmt in node.body:
                if isinstance(stmt, ast.Assign):
                    for t in stmt.targets:
                        if isinstance(t, ast.Name) and t.id == "SHORTCUT_BINDINGS":
                            value_node = stmt.value
                            break
    if value_node is None:
        raise RuntimeError("Could not locate SegmentationAnnotator.SHORTCUT_BINDINGS")

    try:
        bindings = ast.literal_eval(value_node)
    except ValueError:
        # Platform-aware CTk labels use f-strings. Evaluate only this isolated
        # expression with the canonical Ctrl label used by shortcuts.json.
        bindings = eval(  # noqa: S307 - expression comes from this repository
            compile(ast.Expression(value_node), str(p), "eval"),
            {"__builtins__": {}, "SHORTCUT_LABEL_PREFIX": "Ctrl"},
        )
    rows: set[tuple[str, str, str]] = set()
    for group, items in bindings:
        for keys, desc in items:
            rows.add((str(group), str(keys), str(desc)))
    return rows


def _web_rows() -> set[tuple[str, str, str]]:
    p = _ROOT / "gui" / "web" / "frontend" / "src" / "shortcuts.json"
    data = json.loads(p.read_text(encoding="utf-8"))
    rows: set[tuple[str, str, str]] = set()
    for row in data:
        rows.add((row["group"], row["keys"], row["description"]))
    return rows


def main() -> int:
    ctk = _ctk_rows()
    web = _web_rows()
    missing = sorted(ctk - web)
    if missing:
        print("FAIL: missing CTk shortcuts in web shortcuts.json:")
        for g, k, d in missing:
            print(f"- [{g}] {k} :: {d}")
        return 2
    print(f"OK: web shortcuts include all CTk bindings ({len(ctk)} rows).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

