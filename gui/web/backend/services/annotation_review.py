"""Ephemeral identities for read-only annotation review."""

from contextlib import contextmanager
from copy import copy
from hashlib import sha256

from fastapi import HTTPException

from ..session import SessionState


def image_token(session: SessionState, image_id: int) -> str:
    if not 0 <= image_id < len(session.images):
        raise HTTPException(status_code=404, detail="Image is no longer available.")
    key = (session.review_generation, session.annotation_mutation_ts, image_id, session.images[image_id])
    return sha256(repr(key).encode()).hexdigest()


def require_current(session: SessionState, snapshot: SessionState) -> None:
    if (session.review_generation != snapshot.review_generation
            or session.annotation_mutation_ts != snapshot.annotation_mutation_ts
            or session.images is not snapshot.images or session.app_state is not snapshot.app_state):
        raise HTTPException(status_code=409, detail="Review data changed. Refresh the image index.")


@contextmanager
def review_image(session: SessionState, image_id: int, token: str):
    # Keep paths and the image list from one session without holding its lock across I/O.
    with session._lock:
        if image_token(session, image_id) != token:
            raise HTTPException(status_code=409, detail="Image changed. Refresh the image index.")
        snapshot = copy(session)
        path = session.dataset_path / session.images[image_id]
    if not path.resolve().is_relative_to(snapshot.dataset_path.resolve()):
        raise HTTPException(status_code=404, detail="Invalid review image.")
    yield snapshot
    with session._lock:
        require_current(session, snapshot)
        if image_token(session, image_id) != token:
            raise HTTPException(status_code=409, detail="Image changed. Refresh the image index.")
