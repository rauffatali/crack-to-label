"""Bound the strict Linux framework's aggregate CPU concurrency before import."""

import os
import sys

from . import training_run as domain


def cpu_policy():
    return {"schema_version": 1, "max_logical_cpus": 2, "framework_threads": 1}


def validate(value):
    domain._fields(value, ("schema_version", "max_logical_cpus", "framework_threads"))
    domain._integer(value["schema_version"], 1, 1)
    domain._integer(value["max_logical_cpus"], 2, 2)
    domain._integer(value["framework_threads"], 1, 1)


def constrain(value):
    validate(value)
    if sys.platform != "linux":
        domain._fail("executor_unavailable")
    try:
        allowed = sorted(os.sched_getaffinity(0))
        cores = set(allowed[:value["max_logical_cpus"]])
        if not cores:
            domain._fail("executor_unavailable")
        os.sched_setaffinity(0, cores)
        if os.sched_getaffinity(0) != cores:
            domain._fail("executor_unavailable")
    except OSError:
        domain._fail("executor_unavailable")
    for key in ("NUMEXPR_NUM_THREADS", "OPENCV_FOR_THREADS_NUM"):
        os.environ[key] = str(value["framework_threads"])
    return len(cores)
