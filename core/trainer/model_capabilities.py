"""S3 design contract; not wired into the live S1 operational authority.

Immutable operation bindings require trusted backend evidence.
"""

from dataclasses import dataclass

from . import training_run as domain
from .model_lake import MAX_ARTIFACT_BYTES, _digest


def _text(value):
    if type(value) is not str or not 1 <= len(value) <= 256 or value.strip() != value:
        raise ValueError("invalid_model_fact")


@dataclass(frozen=True, slots=True)
class Capability:
    provider: str
    architecture: str
    head: str
    task: str
    classes: tuple[str, ...]
    version: str
    digest: str
    size: int
    profile: str
    runtime: str
    operation: str
    trust: str
    scope: str
    container: str

    def __post_init__(self):
        for value in (self.provider, self.head, self.task, self.profile, self.container):
            _text(value)
        for value in (self.architecture, self.version, self.runtime, self.trust, self.scope):
            domain._sha(value)
        if self.operation not in ("infer", "propose", "evaluate", "adapt", "catalog", "scratch"):
            raise ValueError("unsupported_operation")
        if self.operation == "scratch":
            if self.digest != "" or type(self.size) is not int or self.size != 0:
                raise ValueError("unexpected_weights")
        else:
            domain._sha(self.digest)
            domain._integer(self.size, 1, MAX_ARTIFACT_BYTES)
        if type(self.classes) is not tuple or len(self.classes) > 1000 or (
                not self.classes and self.operation not in ("infer", "propose")):
            raise ValueError("invalid_class_order")
        for value in self.classes:
            _text(value)
        if len(set(self.classes)) != len(self.classes):
            raise ValueError("invalid_class_order")

    @property
    def commitment(self):
        return _digest(["provider-operation-v1", self.scope, self.version, self.provider, self.architecture,
                        self.head, self.task, self.classes, self.digest, self.size, self.container,
                        self.operation, self.profile, self.runtime, self.trust])


def require_operation(requested, verified_commitment, operation):
    domain._sha(verified_commitment)
    if (type(requested) is not Capability or requested.operation != operation
            or requested.commitment != verified_commitment):
        raise ValueError("unverified_model_operation")


@dataclass(frozen=True, slots=True)
class Contribution:
    source: Capability
    proposal: str
    conversion: str
    target: str

    def __post_init__(self):
        if type(self.source) is not Capability:
            raise ValueError("invalid_contributor")
        domain._sha(self.proposal)
        domain._sha(self.conversion)
        _text(self.target)


@dataclass(frozen=True, slots=True)
class Review:
    student: Capability
    checked: tuple[str, ...]
    state: str
    contributions: tuple[Contribution, ...]
    annotation_revision: str

    def __post_init__(self):
        domain._sha(self.annotation_revision)
        _text(self.state)
        if (type(self.student) is not Capability or type(self.checked) is not tuple or len(self.checked) > 1000
                or type(self.contributions) is not tuple or len(self.contributions) > 10000
                or any(type(c) is not Contribution for c in self.contributions)):
            raise ValueError("invalid_review")
        for label in self.checked:
            _text(label)

    @property
    def commitment(self):
        # The review authority must first validate each conversion against the approved geometry.
        return _digest(["training-review-v1", self.annotation_revision, self.student.commitment, self.state,
                        self.checked, [[c.source.commitment, c.proposal, c.conversion, c.target]
                                       for c in self.contributions]])


def review_admissible(review, verified_commitment):
    if (type(review) is not Review or type(verified_commitment) is not str
            or review.student.operation not in ("adapt", "catalog", "scratch")
            or review.checked != review.student.classes or review.commitment != verified_commitment):
        return False
    if not review.contributions:
        return review.state == "reviewed_empty"
    return review.state == "approved" and all(
        item.source.operation == "propose" and item.target in review.checked for item in review.contributions)
