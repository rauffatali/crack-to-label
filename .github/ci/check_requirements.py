from __future__ import annotations

import hashlib
from pathlib import Path
import re
import sys
import tomllib


ROOT = Path(__file__).resolve().parents[2]
EXPECTED_DEPENDENCIES = {
    "fastapi",
    "numpy",
    "opencv-python",
    "pillow",
    "scipy",
}
LOCK_INPUT_DIGEST_PREFIX = "# ci-input-sha256: "


def _name(value: str) -> str:
    return re.sub(r"[-_.]+", "-", value).lower()


def _requirements(lines: list[str]) -> dict[str, set[str]]:
    result: dict[str, set[str]] = {}
    for line in lines:
        raw = line.split("#", 1)[0].strip().strip('"\' ,')
        if not raw or raw.startswith(("-", ".")):
            continue
        match = re.match(r"^([A-Za-z0-9_.-]+)(.*)$", raw)
        if match is None:
            raise ValueError(f"Unsupported requirement entry: {line!r}")
        name, specifiers = match.groups()
        specifiers = specifiers.split(";", 1)[0].strip()
        result.setdefault(_name(name), set()).update(
            item.strip() for item in specifiers.split(",") if item.strip()
        )
    return result


def main() -> int:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    manifests = {
        "pyproject.toml": _requirements(project["project"]["dependencies"]),
        "requirements.txt": _requirements(
            (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        ),
        "gui/web/backend/requirements.txt": _requirements(
            (ROOT / "gui/web/backend/requirements.txt")
            .read_text(encoding="utf-8")
            .splitlines()
        ),
    }
    ci = _requirements(
        (ROOT / ".github/ci/requirements.in").read_text(encoding="utf-8").splitlines()
    )
    lock_lines = (ROOT / ".github/ci/requirements.lock").read_text(
        encoding="utf-8"
    ).splitlines()
    input_digest = hashlib.sha256(
        (ROOT / ".github/ci/requirements.in")
        .read_text(encoding="utf-8")
        .encode("utf-8")
    ).hexdigest()

    if not lock_lines or lock_lines[0] != f"{LOCK_INPUT_DIGEST_PREFIX}{input_digest}":
        print(
            "CI dependency lock is stale: update requirements.lock after changing "
            "requirements.in.",
            file=sys.stderr,
        )
        return 1

    if set(ci) != EXPECTED_DEPENDENCIES:
        print(
            f"Unexpected CI dependency set: {sorted(ci)}; "
            f"expected {sorted(EXPECTED_DEPENDENCIES)}",
            file=sys.stderr,
        )
        return 1

    errors: list[str] = []
    for package, ci_specifiers in ci.items():
        for manifest_name, manifest in manifests.items():
            if package not in manifest:
                continue
            if not manifest[package].issubset(ci_specifiers):
                errors.append(
                    f"{package} in {manifest_name} declares "
                    f"{sorted(manifest[package])}, CI declares {sorted(ci_specifiers)}"
                )

    if errors:
        print("CI dependency profile is out of sync:", file=sys.stderr)
        for error in errors:
            print(f"- {error}", file=sys.stderr)
        return 1

    print("CI direct dependency constraints match the application manifests.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
