"""Simple MIIRAG CLI for setup, configuration, diagnostics and local startup."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import webbrowser
from typing import Any

from core.miirag.project_config import (
    DEFAULT_LOCAL_CONFIG,
    DEFAULT_PROJECT_CONFIG,
    REPO_ROOT,
    available_dataset_profiles,
    resolve_project_config,
    update_local_config,
)
from core.miirag.project_training import train_configured_baseline
from core.miirag.project_workflow import prepare_configured_dataset


def _friendly_config(config: dict[str, Any]) -> dict[str, Any]:
    result = dict(config)
    profile = result.get("dataset_profile")
    if isinstance(profile, dict):
        result["dataset_profile"] = dict(profile)
    return result


def _prompt(label: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    value = input(f"{label}{suffix}: ").strip()
    return value or default


def cmd_setup(args: argparse.Namespace) -> int:
    profiles = available_dataset_profiles()
    if not profiles:
        print("No MIIRAG dataset profiles are installed.", file=sys.stderr)
        return 2

    try:
        current = resolve_project_config()
    except Exception:
        current = {
            "dataset": {"profile": profiles[0], "path": ""},
            "human_loop": {"threshold": 50},
            "adaptation": {"device": "cpu"},
        }

    print("MIIRAG setup")
    print("============")
    print("Available dataset profiles:")
    for index, name in enumerate(profiles, start=1):
        print(f"  {index}. {name}")

    current_profile = str((current.get("dataset") or {}).get("profile") or profiles[0])
    selected = _prompt("Dataset profile", current_profile)
    if selected.isdigit() and 1 <= int(selected) <= len(profiles):
        selected = profiles[int(selected) - 1]
    if selected not in profiles:
        print(f"Unknown dataset profile: {selected}", file=sys.stderr)
        return 2

    current_path = str((current.get("dataset") or {}).get("path") or "")
    dataset_path = _prompt("Dataset path", current_path)
    threshold_default = str((current.get("human_loop") or {}).get("threshold", 50))
    threshold_text = _prompt("Human Loop threshold", threshold_default)
    device_default = str((current.get("adaptation") or {}).get("device", "cpu"))
    device = _prompt("Training device (cpu, 0, mps...)", device_default)

    try:
        threshold = int(threshold_text)
        if threshold <= 0:
            raise ValueError
    except ValueError:
        print("Threshold must be a positive integer.", file=sys.stderr)
        return 2

    patch = {
        "dataset": {"profile": selected, "path": dataset_path},
        "human_loop": {"threshold": threshold},
        "adaptation": {"device": device},
        "baseline_training": {"device": device},
    }
    update_local_config(patch)
    print(f"\nSaved machine-local configuration: {DEFAULT_LOCAL_CONFIG}")
    print("This file is gitignored and can differ for every teammate.")
    return cmd_doctor(argparse.Namespace(json=False, quiet=False))


def cmd_show(args: argparse.Namespace) -> int:
    config = resolve_project_config()
    print(json.dumps(_friendly_config(config), indent=2, sort_keys=True))
    return 0


def cmd_set(args: argparse.Namespace) -> int:
    patch: dict[str, Any]
    key = args.key
    value = args.value
    if key == "dataset.path":
        patch = {"dataset": {"path": value}}
    elif key == "dataset.profile":
        patch = {"dataset": {"profile": value}}
    elif key == "human_loop.threshold":
        patch = {"human_loop": {"threshold": int(value)}}
    elif key == "human_loop.minimum_corrected":
        patch = {"human_loop": {"minimum_corrected": int(value)}}
    elif key == "adaptation.device":
        patch = {"adaptation": {"device": value}}
    elif key == "adaptation.epochs":
        patch = {"adaptation": {"epochs": int(value)}}
    elif key == "adaptation.batch_size":
        patch = {"adaptation": {"batch_size": int(value)}}
    elif key == "adaptation.image_size":
        patch = {"adaptation": {"image_size": int(value)}}
    elif key == "baseline_training.device":
        patch = {"baseline_training": {"device": value}}
    elif key == "baseline_training.epochs":
        patch = {"baseline_training": {"epochs": int(value)}}
    elif key == "baseline_training.batch_size":
        patch = {"baseline_training": {"batch_size": int(value)}}
    elif key == "model.pretrained":
        patch = {"model": {"pretrained": value}}
    elif key == "baseline_split.train_fraction":
        patch = {"baseline_split": {"train_fraction": float(value)}}
    elif key == "baseline_split.validation_fraction":
        patch = {"baseline_split": {"validation_fraction": float(value)}}
    elif key == "baseline_split.test_fraction":
        patch = {"baseline_split": {"test_fraction": float(value)}}
    elif key == "baseline_split.seed":
        patch = {"baseline_split": {"seed": int(value)}}
    else:
        raise ValueError(f"Unsupported setting: {key}")
    update_local_config(patch)
    resolve_project_config()
    print(f"Updated {key} in {DEFAULT_LOCAL_CONFIG}")
    return 0


def _doctor_report() -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    add("Python", sys.version_info[:2] == (3, 12), sys.version.split()[0])
    add("Shared config", DEFAULT_PROJECT_CONFIG.is_file(), str(DEFAULT_PROJECT_CONFIG))
    add("Local config", DEFAULT_LOCAL_CONFIG.is_file(), str(DEFAULT_LOCAL_CONFIG))
    add("npm", shutil.which("npm") is not None, shutil.which("npm") or "not found")

    try:
        config = resolve_project_config()
        add("Configuration", True, "valid")
        profile = config.get("dataset_profile") or {}
        add("Dataset profile", bool(profile), str(profile.get("id") or "missing"))
        dataset_path = str((config.get("dataset") or {}).get("path") or "").strip()
        if dataset_path:
            root = Path(dataset_path).expanduser()
            add("Dataset path", root.is_dir(), str(root))
            image_dir = root / str((profile.get("images") or {}).get("directory", "images"))
            mask_dir = root / str((profile.get("masks") or {}).get("directory", "masks"))
            add("Image directory", image_dir.is_dir(), str(image_dir))
            if str(profile.get("task")) == "binary-mask-segmentation":
                add("Mask directory", mask_dir.is_dir(), str(mask_dir))
            prepared = root / "output" / "miirag" / "v0_yolo_seg" / "data.yaml"
            add("Prepared baseline data", prepared.is_file(), str(prepared))
            registry = root / "output" / "miirag" / "models" / "model_registry.json"
            add("Model registry", registry.is_file(), str(registry))
        else:
            add("Dataset path", False, "not configured")
    except Exception as exc:
        add("Configuration", False, f"{type(exc).__name__}: {exc}")

    required_names = {
        "Python",
        "Shared config",
        "Configuration",
        "Dataset profile",
        "Dataset path",
        "Image directory",
        "Mask directory",
    }
    ok = all(item["ok"] for item in checks if item["name"] in required_names)
    return {"ok": ok, "checks": checks}


def cmd_doctor(args: argparse.Namespace) -> int:
    report = _doctor_report()
    if getattr(args, "json", False):
        print(json.dumps(report, indent=2))
    elif not getattr(args, "quiet", False):
        print("MIIRAG doctor")
        print("=============")
        for item in report["checks"]:
            icon = "OK" if item["ok"] else "--"
            print(f"[{icon}] {item['name']}: {item['detail']}")
        print("\nReady." if report["ok"] else "\nSome setup items still need attention.")
    return 0 if report["ok"] else 1


def cmd_prepare(args: argparse.Namespace) -> int:
    print("MIIRAG dataset preparation")
    print("==========================")
    result = prepare_configured_dataset(
        verify_files=args.verify_files,
        rebuild_yolo=args.rebuild_yolo,
        replace_local_split=args.replace_split,
    )
    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
        return 0
    print(f"Profile:        {result.profile_id}")
    print(f"Dataset:        {result.dataset_path}")
    print(f"Split:          {result.train_count} train / {result.validation_count} validation / {result.test_count} test")
    print(f"Split digest:   {result.source_digest}")
    print(f"Audit:          {result.audit_report}")
    print(f"Split manifest: {result.split_manifest}")
    print(f"Mask semantics: {result.mask_semantics}")
    print(f"YOLO data:      {result.data_config}")
    print("YOLO view:      " + ("reused" if result.reused_yolo_view else "prepared"))
    print("\nDataset preparation is complete.")
    return 0


def cmd_train_v0(args: argparse.Namespace) -> int:
    print("MIIRAG V0 baseline training")
    print("===========================")
    result = train_configured_baseline(version_id=args.version)
    if args.json:
        print(json.dumps(result.to_dict(), indent=2, sort_keys=True))
        return 0
    print(f"Version:      {result.version_id}")
    print(f"Checkpoint:   {result.checkpoint_path}")
    print(f"Report:       {result.report_path}")
    print("V0 is now registered active for its model family.")
    return 0


def _terminate(process: subprocess.Popen[Any] | None) -> None:
    if process is None or process.poll() is not None:
        return
    try:
        process.terminate()
        process.wait(timeout=5)
    except Exception:
        try:
            process.kill()
        except Exception:
            pass


def cmd_start(args: argparse.Namespace) -> int:
    config = resolve_project_config()
    dataset_path = str((config.get("dataset") or {}).get("path") or "").strip()

    backend_cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "gui.web.backend.main:app",
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
    ]
    frontend_dir = REPO_ROOT / "gui" / "web" / "frontend"
    npm = shutil.which("npm")
    frontend_cmd = None if args.backend_only else [npm or "npm", "run", "dev", "--", "--host", "127.0.0.1"]

    print("Starting MIIRAG...")
    if not dataset_path:
        print("No dataset is configured yet; opening Setup so one can be selected in the browser.")
    print("Backend:", " ".join(backend_cmd))
    backend: subprocess.Popen[Any] | None = None
    frontend: subprocess.Popen[Any] | None = None
    try:
        backend = subprocess.Popen(backend_cmd, cwd=REPO_ROOT)
        if frontend_cmd is not None:
            if npm is None:
                raise RuntimeError("npm was not found. Install Node.js or use --backend-only.")
            print("Frontend:", " ".join(frontend_cmd))
            frontend = subprocess.Popen(frontend_cmd, cwd=frontend_dir)
        route = "/miirag" if dataset_path else "/setup"
        url = f"http://127.0.0.1:{5173 if frontend is not None else args.port}{route}"
        if not args.no_browser:
            time.sleep(1.5)
            webbrowser.open(url)
        print(f"MIIRAG is starting at {url}")
        print("Press Ctrl+C to stop.")
        while True:
            if backend.poll() is not None:
                return int(backend.returncode or 0)
            if frontend is not None and frontend.poll() is not None:
                return int(frontend.returncode or 0)
            time.sleep(0.5)
    except KeyboardInterrupt:
        return 0
    finally:
        _terminate(frontend)
        _terminate(backend)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m miirag",
        description="Configure and run the MIIRAG Human Loop without editing Python files.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    setup = sub.add_parser("setup", help="Interactive first-time machine setup")
    setup.set_defaults(func=cmd_setup)

    show = sub.add_parser("show", help="Print the fully resolved configuration")
    show.set_defaults(func=cmd_show)

    doctor = sub.add_parser("doctor", help="Check configuration and local prerequisites")
    doctor.add_argument("--json", action="store_true")
    doctor.set_defaults(func=cmd_doctor)

    set_cmd = sub.add_parser("set", help="Set a common machine-local option")
    set_cmd.add_argument(
        "key",
        choices=[
            "dataset.path",
            "dataset.profile",
            "human_loop.threshold",
            "human_loop.minimum_corrected",
            "adaptation.device",
            "adaptation.epochs",
            "adaptation.batch_size",
            "adaptation.image_size",
            "baseline_training.device",
            "baseline_training.epochs",
            "baseline_training.batch_size",
            "model.pretrained",
            "baseline_split.train_fraction",
            "baseline_split.validation_fraction",
            "baseline_split.test_fraction",
            "baseline_split.seed",
        ],
    )
    set_cmd.add_argument("value")
    set_cmd.set_defaults(func=cmd_set)

    prepare = sub.add_parser(
        "prepare",
        help="Audit the configured dataset and prepare a frozen YOLO baseline view",
    )
    prepare.add_argument("--verify-files", action="store_true", help="Run Pillow integrity verification")
    prepare.add_argument("--rebuild-yolo", action="store_true", help="Rebuild the generated YOLO view")
    prepare.add_argument(
        "--replace-split",
        action="store_true",
        help="Replace a local (non-pinned) split only when no model registry exists",
    )
    prepare.add_argument("--json", action="store_true")
    prepare.set_defaults(func=cmd_prepare)

    train_v0 = sub.add_parser("train-v0", help="Train/evaluate/register V0 from project configuration")
    train_v0.add_argument("--version", default=None, help="Optional explicit V0 version identifier")
    train_v0.add_argument("--json", action="store_true")
    train_v0.set_defaults(func=cmd_train_v0)

    start = sub.add_parser("start", help="Start backend and frontend with one command")
    start.add_argument("--port", type=int, default=7878)
    start.add_argument("--backend-only", action="store_true")
    start.add_argument("--no-browser", action="store_true")
    start.set_defaults(func=cmd_start)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (ValueError, FileNotFoundError, NotADirectoryError) as exc:
        parser.error(str(exc))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
