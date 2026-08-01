"""Disposable CPU-only checkpoint-load worker.

This entrypoint is intentionally incapable of training, prediction, validation,
export, registration, or acquisition.  It shares the production load helper
and is used for local diagnostics and acceptance smoke tests.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from core.models.train.ultralytics.model_loading import (
    ModelLoadFailure,
    checkpoint_metadata,
    load_validated_ultralytics_checkpoint,
    private_failure_record,
    public_failure,
)
from core.trainer.checkpoints import resolve_trusted_checkpoint_path
from core.trainer.worker_identity import build_handshake, current_worker_identity


def _atomic_json(path: Path, value: Any) -> None:
    path = Path(path).absolute()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    os.replace(temporary, path)


def execute(
    *,
    weights_root: Path,
    registry_id: str,
    expected_sha256: str,
    config_dir: Path,
    handshake_path: Path,
    heartbeat_path: Path,
    run_id: str,
    attempt_id: str,
    execution_bundle_digest: str,
    worker_token: str,
) -> int:
    # This diagnostic entrypoint is CPU-only by contract and cannot initialize
    # a CUDA device or exercise a training path.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    started_at = __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat()
    identity = current_worker_identity()
    handshake = build_handshake(
        run_id=run_id,
        attempt_id=attempt_id,
        execution_bundle_digest=execution_bundle_digest,
        worker_token=worker_token,
        started_at=started_at,
    )
    _atomic_json(handshake_path, handshake)

    def heartbeat(stage: str) -> None:
        _atomic_json(
            heartbeat_path,
            {
                "schema_version": 1,
                "run_id": run_id,
                "attempt_id": attempt_id,
                "worker_token": worker_token,
                "process_id": identity["pid"],
                "parent_pid": identity["parent_pid"],
                "process_start_identity": identity["start_identity"],
                "executable_identity": identity["executable_identity"],
                "execution_bundle_digest": execution_bundle_digest,
                "timestamp": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
                "current_stage": stage,
                "last_event_sequence": 0,
            },
        )

    heartbeat("CHECKPOINT_RESOLUTION")
    diagnostic_id = None
    try:
        checkpoint = resolve_trusted_checkpoint_path(
            weights_root=Path(weights_root).absolute(),
            registry_id=registry_id,
            expected_sha256=expected_sha256,
        )
        metadata = checkpoint_metadata(checkpoint, expected_sha256)
        heartbeat("BASE_MODEL_LOADING")
        _model, loaded = load_validated_ultralytics_checkpoint(
            checkpoint,
            expected_sha256=expected_sha256,
            config_dir=config_dir,
            task="detect",
        )
        heartbeat("BASE_MODEL_LOADED")
        print(json.dumps({"status": "ok", "checkpoint": metadata, "model": loaded.to_dict()}, sort_keys=True))
        return 0
    except ModelLoadFailure as exc:
        diagnostic_id = f"diagnostic-load-{os.getpid()}"
        diagnostic_dir = Path(heartbeat_path).absolute().parent / "diagnostics"
        _atomic_json(
            diagnostic_dir / f"{diagnostic_id}.json",
            private_failure_record(
                exc,
                diagnostic_id=diagnostic_id,
                checkpoint={},
                process_identity=identity,
                environment=os.environ,
            ),
        )
        heartbeat(exc.stage)
        print(json.dumps({"status": "failed", **public_failure(exc, diagnostic_id=diagnostic_id)}, sort_keys=True))
        return 2
    finally:
        if diagnostic_id is None:
            heartbeat("TERMINAL")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights-root", required=True)
    parser.add_argument("--registry-id", required=True)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--config-dir", required=True)
    parser.add_argument("--handshake", required=True)
    parser.add_argument("--heartbeat", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--attempt-id", required=True)
    parser.add_argument("--bundle-digest", required=True)
    parser.add_argument("--worker-token", required=True)
    args = parser.parse_args()
    return execute(
        weights_root=Path(args.weights_root),
        registry_id=args.registry_id,
        expected_sha256=args.expected_sha256,
        config_dir=Path(args.config_dir),
        handshake_path=Path(args.handshake),
        heartbeat_path=Path(args.heartbeat),
        run_id=args.run_id,
        attempt_id=args.attempt_id,
        execution_bundle_digest=args.bundle_digest,
        worker_token=args.worker_token,
    )


if __name__ == "__main__":
    raise SystemExit(main())
