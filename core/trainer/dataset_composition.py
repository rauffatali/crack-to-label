"""Project-scoped composition of approved snapshots and registered replay."""

from collections import defaultdict
from dataclasses import dataclass

from .materialized_snapshot import canonical_json, sha256


class CompositionError(ValueError):
    """The selected population cannot be composed safely."""


@dataclass(frozen=True, order=True)
class SourceMember:
    scope: str
    snapshot_id: str
    member_id: str
    image_sha256: str
    annotation_sha256: str
    role: str
    groups: tuple[str, ...] = ()
    pixel_sha256: str | None = None


def merge_members(members):
    """Verify and coalesce exact duplicates without erasing source identities."""
    by_image = defaultdict(list)
    representatives = {}
    group_roles = {}
    for member in sorted(members):
        representative = representatives.setdefault(member.pixel_sha256 or member.image_sha256, member.image_sha256)
        equivalents = by_image[representative]
        if equivalents:
            first = equivalents[0]
            if first.role != member.role:
                raise CompositionError("An identical image crosses a frozen dataset role.")
            if first.annotation_sha256 != member.annotation_sha256:
                raise CompositionError("Identical images have conflicting annotation evidence.")
        equivalents.append(member)
        for group in member.groups:
            if group_roles.setdefault(group, member.role) != member.role:
                raise CompositionError("A known acquisition group crosses a frozen dataset role.")
    return {digest: tuple(items) for digest, items in by_image.items()}


def select_replay(members, *, count, seed, new_images, new_pixels=()):
    """Rank distinct parent training examples with a stable, versioned hash."""
    if ((count is not None and (type(count) is not int or count < 0)) or type(seed) is not int
            or not 0 <= seed <= 2**32 - 1):
        raise CompositionError("Invalid replay count or seed.")
    available = merge_members(member for member in members if member.role == "train")
    ranked = sorted(
        (sha256(canonical_json(["trainer_replay_v1", seed, digest])), digest)
        for digest, equivalents in available.items()
        if all(sample.image_sha256 not in new_images and sample.pixel_sha256 not in new_pixels for sample in equivalents)
    )
    if count is not None and count > len(ranked):
        raise CompositionError("The requested replay count exceeds eligible parent training examples.")
    return tuple(available[digest][0] for _, digest in ranked[:count])

