"""Benchmark Trainer retrieval against an isolated synthetic application.

Run with the worktree's Python:
    python -B scripts/benchmark_trainer_retrieval.py
    python -B scripts/benchmark_trainer_retrieval.py --large --replay --repeats 1

The fixture creates one linked, completed historical run with synthetic
retained files. Additional runs are synthetic event histories, not trained
models. --replay adds failed histories containing 10 or 50 epoch events.
No actual project, checkpoint, or application database is opened.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import statistics
import sys
import time
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.trainer import training_runtime as native, training_workspace as workspace
from core.trainer import training_run as domain, training_submission_store as receipts
from core.trainer.training_run_store import TrainingRunStore, _parts, _append_event, _commit
from tests.backend.api.test_trainer_training_submissions import ApplicationAdmissionTests, association_fixture
from tests.core.trainer.test_training_plan import intent_values, wire_from_values
from tests.core.trainer.test_training_run import NONCE, CONTROLLER, IDENTITY, WORKER


def make_completed(fixture, large):
    body, plan, execution = association_fixture(fixture.scope)
    store = TrainingRunStore.initialize(project=fixture.project_storage)
    receipt, _, _ = receipts.accept(store, kind="training", intent=body)
    receipts.transition(store, body["submission_id"], receipt["revision"], "preparing")
    run = store._create(plan, **execution, submission_id=body["submission_id"])
    run = store._claim_launch(run.run_id, expected_revision=run.revision,
                             nonce=NONCE, controller_id=CONTROLLER)
    identity = {**IDENTITY, "platform": fixture.project_storage.to_dict()["platform"]}
    worker = WORKER if identity["platform"] == "windows" else {
        "platform": "linux", "pid": 17, "start_ticks": "123",
        "boot_id": "11111111-1111-4111-8111-111111111111"}
    run = store._register_runtime(run.run_id, expected_revision=run.revision, nonce=NONCE,
                                  controller_id=CONTROLLER, runtime_identity=identity)
    credentials = dict(nonce=NONCE, controller_id=CONTROLLER, worker_identity=worker)
    run = store._worker_ready(run.run_id, expected_revision=run.revision, **credentials)
    run = store._admit_worker(run.run_id, expected_revision=run.revision, **credentials)
    with native._pin(store._root) as root, root.child("work", create=True) as work, work.child(run.run_id, create=True) as directory:
        wire = run.to_dict()
        owner = domain._canonical({"schema_version": 1, "store_id": wire["store_id"],
            "scope_id": fixture.scope, "run_id": run.run_id, "launch_nonce": NONCE,
            "controller_id": CONTROLLER, "identity": directory.identity,
            "request_sha256": execution["request_sha256"], "charge": workspace.LOCAL_WORKSPACE_BYTES})
        workspace._write(directory, "owner.json", owner)
        with directory.child("inputs", create=True) as inputs:
            for i in range(32):
                workspace._write(inputs, f"{i:04d}.png", bytes((2 << 20) if large else (64 << 10)))
                workspace._write(inputs, f"{i:04d}.txt", b"fixture")
        with directory.child("artifacts", create=True) as artifacts:
            workspace._write(artifacts, "best.pt", bytes((64 if large else 4) << 20))
        rows = workspace.inventory(directory)
        digest = hashlib.sha256(domain._canonical([list(row) for row in rows])).hexdigest()
    print(f"Disposable fixture: {len(rows)} files, {sum(row[1] for row in rows)} bytes; 1 linked run.", flush=True)
    total = run.to_dict()["progress"]["total"]
    run = store._progress(run.run_id, expected_revision=run.revision,
                          progress=domain.ProviderProgress(total, total), **credentials)
    run = store._observe_exit(run.run_id, expected_revision=run.revision, exit_code=0, **credentials)
    run = store._terminal(run.run_id, expected_revision=run.revision, state="SUCCEEDED",
        result={"kind": domain.PROVIDER_KIND, "worker_protocol_version": 2,
                "completed_epochs": total, "request_sha256": execution["request_sha256"],
                "output_sha256": digest}, error=None, **credentials)
    return store, run


def add_histories(store, run, start, target, replay):
    """Populate only the disposable fixture, using canonical domain transitions."""
    base = run.to_dict()
    identity = base["launch"]["runtime_identity"]
    worker = base["launch"]["worker_identity"]
    with store._session(write=True) as connection:
        for i in range(start, target):
            header = {k: base[k] for k in domain.header_fields(base)
                      if k not in ("submission", "submission_admission", "evaluation")}
            header["run_id"] = uuid.uuid4().hex
            header["plan"] = wire_from_values(intent_values(epochs=(1, 10, 50)[i % 3]))
            current = domain._initial(header)
            header_hash = domain._header_hash(header)
            stamp = header["created_at"]
            facts = [{"schema_version": 1, "run_id": header["run_id"], "sequence": 1,
                      "timestamp": stamp, "kind": "created", "payload": {"header_sha256": header_hash}}]
            if replay and i % 3 != 0:
                total = current.to_dict()["progress"]["total"]
                transitions = [
                    ("launch_claimed", {"nonce": uuid.uuid4().hex, "controller_id": CONTROLLER}),
                    ("runtime_registered", {"runtime_identity": identity}),
                    ("worker_ready", {"worker_identity": worker}),
                    ("worker_admitted", {}),
                    *[("progress_updated", {"progress": domain.ProviderProgress(epoch, total).to_dict()})
                      for epoch in range(1, total + 1)],
                    ("process_exit_observed", {"process_exit": {"observed_at": stamp, "exit_code": 1}}),
                    ("execution_terminal", {"state": "FAILED", "result": None,
                                             "error": {"code": "worker_exit_nonzero"}}),
                ]
                for kind, payload in transitions:
                    current = domain._reduce(current, kind, payload, stamp)
                    facts.append({"schema_version": 1, "run_id": header["run_id"], "sequence": len(facts) + 1,
                                  "timestamp": stamp, "kind": kind, "payload": payload})
            _, projection = _parts(current)
            previous = "0" * 64
            for fact in facts:
                previous = domain._event_hash(fact, previous)
            connection.execute("INSERT INTO runs VALUES (?,?,?,?,?,?,?,?)", (
                header["run_id"], domain._canonical(header), header_hash,
                domain._canonical(projection), domain._projection_hash(projection, header_hash, previous),
                current.revision, current.revision, previous))
            previous = "0" * 64
            for fact in facts:
                _append_event(connection, fact, previous)
                previous = domain._event_hash(fact, previous)
        _commit(connection)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--large", action="store_true", help="Use 128 MiB instead of 6 MiB.")
    parser.add_argument("--replay", action="store_true", help="Include per-epoch failed run histories.")
    parser.add_argument("--counts", nargs="+", type=int, default=[1, 10, 50])
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    if not 1 <= args.repeats <= 10 or any(not 1 <= n <= 100 for n in args.counts):
        parser.error("Use 1–100 run records and 1–10 repeats.")
    fixture = ApplicationAdmissionTests("test_completed_run_deletion_preview_and_restart_preserve_commitments")
    try:
        fixture.setUp()
        store, run = make_completed(fixture, args.large)
        params = {"project_scope": fixture.scope}
        headers = {"X-Trainer-Control": fixture.jobs.token(fixture.scope)}

        def measure(label, route, query, repeats=None):
            samples = []
            for _ in range(args.repeats if repeats is None else repeats):
                start = time.perf_counter()
                response = fixture.client.get(route, params=query, headers=headers)
                samples.append((time.perf_counter() - start) * 1000)
                if response.status_code != 200:
                    raise RuntimeError(f"{label}: HTTP {response.status_code}")
            print(f"{label}: samples_ms={[round(ms) for ms in samples]}, mean={round(statistics.mean(samples))}", flush=True)

        library = "/api/trainer/model-library"
        result = "/api/trainer/runs/" + run.run_id + "/result-view"
        history = "/api/trainer/history"
        measure("context", "/api/trainer/context", {})
        measure("combined history", history, params)
        measure("library cold header", library, {**params, "summary": True})
        measure("library backfill", library, {**params, "summary": True, "backfill": True}, 1)
        measure("library indexed", library, {**params, "summary": True})
        measure("result recorded", result, params)
        measure("result full", result, {**params, "full": True})
        measure("capabilities", "/api/trainer/capabilities", {})
        print("Scale: one completed retained workspace plus " +
              ("mixed created and failed epoch histories" if args.replay else "created histories"), flush=True)
        count = 1
        for target in sorted(set(args.counts)):
            if target == 1:
                continue
            add_histories(store, run, count, target, args.replay)
            count = target
            measure(f"history ({target} records, 25/page)", history, params)
            measure(f"history ({target} records, all)", history, {**params, "run_limit": target})
    finally:
        fixture.doCleanups()


if __name__ == "__main__":
    main()
