"""Derive the validation population from the sealed Ultralytics input format."""

from dataclasses import dataclass
import hashlib
import json

import numpy as np

from core.trainer import training_run as domain
from core.trainer.evaluation import evaluation_members


@dataclass(frozen=True)
class EvaluationPopulation:
    members: tuple[str, ...]
    labels: tuple[str, ...]
    source_counts: tuple[int, ...]
    evaluated_counts: tuple[int, ...]
    digest: str

    def to_dict(self):
        return {"member_ids": list(self.members), "labels": list(self.labels),
                "source_counts": list(self.source_counts), "evaluated_counts": list(self.evaluated_counts),
                "digest": self.digest, "target_contract": "ultralytics-8.4.2-float32-unique-class-xywh"}


def parse_labels(data, *, classes, segmentation):
    """Match the pinned verifier's deduplication key while retaining source polygons."""
    rows = []
    for line in data.decode("ascii").splitlines():
        fields = line.split()
        if not fields or not fields[0].isdecimal():
            domain._fail("provider_output_invalid")
        class_id = int(fields[0])
        domain._integer(class_id, 0, classes - 1)
        if (segmentation and (len(fields) < 7 or len(fields) % 2 != 1)
                or not segmentation and len(fields) != 5):
            domain._fail("provider_output_invalid")
        values = np.asarray([float(value) for value in fields[1:]], dtype=np.float64)
        if not np.all(np.isfinite(values) & (values >= 0) & (values <= 1)):
            domain._fail("provider_output_invalid")
        key = values.astype(np.float32)
        if segmentation:
            polygon = key.reshape(-1, 2)
            left, top = polygon.min(axis=0)
            right, bottom = polygon.max(axis=0)
            key = np.asarray(((left + right) / 2, (top + bottom) / 2, right - left, bottom - top),
                             dtype=np.float32)
        rows.append((class_id, tuple(key), values))
    return rows


def read_population(execution, read_asset, *, segmentation):
    members = (evaluation_members(execution) if "evaluation" in execution else
               tuple(execution["plan"]["split_plan"]["validation_member_ids"]))
    files = {name: digest for name, _, digest in execution["files"]}
    try:
        config = json.loads(read_asset("data.yaml"))
        labels = config.get("names")
        if (config.keys() != {"names", "train", "val"} or config["val"] != "validation.txt"
                or type(labels) is not list or not 1 <= len(labels) <= 1000
                or any(type(label) is not str or not label or len(label) > 256 for label in labels)
                or len(set(labels)) != len(labels)
                or read_asset("validation.txt") != ("\n".join(f"./{member}.png" for member in members) + "\n").encode("ascii")):
            domain._fail("provider_output_invalid")
        counts, expected, commitments = [0] * len(labels), [0] * len(labels), []
        for member in members:
            image, text = f"{member}.png", f"{member}.txt"
            commitments.append([member, files[image], files[text]])
            data = read_asset(text)
            if hashlib.sha256(data).hexdigest() != files[text]:
                domain._fail("provider_output_invalid")
            keys = set()
            for class_id, box, _ in parse_labels(data, classes=len(labels), segmentation=segmentation):
                counts[class_id] += 1
                keys.add((class_id, box))
            for class_id, _ in keys:
                expected[class_id] += 1
        digest = hashlib.sha256(domain._canonical({
            "members": commitments, "classes": labels, "segmentation": segmentation,
        })).hexdigest()
    except (UnicodeError, ValueError, IndexError, KeyError, TypeError, AttributeError):
        domain._fail("provider_output_invalid")
    return EvaluationPopulation(members, tuple(labels), tuple(counts), tuple(expected), digest)
