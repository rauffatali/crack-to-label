"""Bounded experiment history assembled from one authoritative read transaction."""
from core.trainer import training_history_archive as archive, training_run as domain
from core.trainer import training_submission_store as receipts
from core.trainer.training_run_store import TrainingRunStore, _load, _memoized_read
from .training_run_reads import project_run_wire


def read_history(project, scope, owner, *, after_run_id, after_submission_id, run_limit,
                 submission_limit, include_run_id):
    empty = {"project_scope": scope, "runs": [], "submissions": [], "archive": archive._empty(scope),
             "next_after_run_id": None, "next_after_submission_id": None}
    if project is None:
        return empty
    opened = False
    # The archive lock precedes the run-store lock, as in cleanup. A single
    # read transaction validates both lists and resolves reciprocal bindings.
    try:
        with archive._directory(project) as directory:
            with TrainingRunStore._read_transaction(project=project) as (store, connection), _memoized_read(connection):
                opened = True
                state = archive._public(archive._read(project, store, directory))
                removed_runs, removed_receipts = archive.deleted_ids(state)
                records = store._recent_page(connection, after_run_id, run_limit + 1)
                rows, cursor = receipts._list_recent(connection, store, after=after_submission_id,
                                                    limit=submission_limit, history=True)
                wires = {record: record.to_dict() for record in records}
                selected = [wires[record] for record in records[:run_limit]
                            if wires[record]["run_id"] not in removed_runs]
                if (include_run_id and include_run_id not in removed_runs
                        and not any(wire["run_id"] == include_run_id for wire in selected)):
                    try:
                        record = _load(connection, include_run_id, store._marker)
                        if record not in wires:
                            wires[record] = record.to_dict()
                        selected.insert(0, wires[record])
                    except domain.TrainingRunError as error:
                        if error.code != "run_not_found":
                            raise
                rows = [row for row in rows if row[0]["submission_id"] not in removed_receipts
                        and row[0]["run_id"] not in removed_runs]
                for _, record, *_ in rows:
                    if record is not None and record not in wires:
                        wires[record] = record.to_dict()
                # Evaluation jobs are independently paginated, but their
                # exact source is required to present their history lineage.
                # Resolve only parents referenced on this page, using the
                # same read transaction and reciprocal receipt validation.
                source_ids = dict.fromkeys(
                    [wire["evaluation"]["source_run_id"] for wire in selected if (wire.get("evaluation") or {}).get("source_run_id")] +
                    [record["intent"]["source_run_id"] for record, _, _ in rows if record["kind"] == "evaluation" and "source_run_id" in record["intent"]])
                selected_ids = {wire["run_id"] for wire in selected}
                receipt_ids = {record["submission_id"] for record, _, _ in rows}
                roots = {record["submission_id"]: root for record, _, root in rows}
                for source_id in source_ids:
                    if source_id in removed_runs:
                        continue
                    try:
                        source = _load(connection, source_id, store._marker)
                    except domain.TrainingRunError as error:
                        if error.code == "run_not_found":
                            continue
                        raise
                    if source not in wires:
                        wires[source] = source.to_dict()
                    wire = wires[source]
                    if wire.get("evaluation") or wire["execution_kind"] != domain.PROVIDER_KIND:
                        continue
                    commitment = wire.get("submission")
                    if commitment and commitment["submission_id"] in removed_receipts:
                        continue
                    if source_id not in selected_ids:
                        selected.append(wire)
                        selected_ids.add(source_id)
                    if commitment and commitment["submission_id"] not in receipt_ids:
                        receipt = receipts._read(connection, store._marker, commitment["submission_id"])
                        if receipt is None or receipt["run_id"] != source_id:
                            domain._fail("submission_corrupt")
                        root = receipts._history_root(connection, store._marker, receipt, roots)
                        rows.append((receipt, source, root))
                        receipt_ids.add(receipt["submission_id"])
    except domain.TrainingRunError as error:
        if not opened and error.code == "run_store_not_found":
            return empty
        raise
    # Do not acquire the submission-owner lock while holding storage locks.
    projected = owner._project_history(rows, cursor, project, history=True, run_wires=wires)
    return {"project_scope": scope, "runs": [project_run_wire(wire).model_dump(mode="json") for wire in selected],
            "submissions": projected["items"], "archive": state,
            "next_after_run_id": wires[records[run_limit-1]]["run_id"] if len(records) > run_limit else None,
            "next_after_submission_id": cursor}
