"""Authoritative user-facing MIIRAG workflow state.

The application has several work surfaces (Setup, Annotator, Trainer and Human
Loop), but there must be only one lifecycle interpretation. This module is
pure: callers provide durable facts and receive the state, recommended action
and destination that every UI should render consistently.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping
from urllib.parse import quote


NOT_CONFIGURED = "NOT_CONFIGURED"
NEEDS_BASELINE = "NEEDS_BASELINE"
READY_FOR_REVIEW = "READY_FOR_REVIEW"
REVIEW_IN_PROGRESS = "REVIEW_IN_PROGRESS"
FEEDBACK_READY = "FEEDBACK_READY"
TRAINING_IN_PROGRESS = "TRAINING_IN_PROGRESS"
CANDIDATE_READY = "CANDIDATE_READY"
DECISION_REQUIRED = "DECISION_REQUIRED"

WORKFLOW_STATES = frozenset({
    NOT_CONFIGURED,
    NEEDS_BASELINE,
    READY_FOR_REVIEW,
    REVIEW_IN_PROGRESS,
    FEEDBACK_READY,
    TRAINING_IN_PROGRESS,
    CANDIDATE_READY,
    DECISION_REQUIRED,
})


@dataclass(frozen=True)
class WorkflowDecision:
    state: str
    title: str
    description: str
    action: str
    action_label: str
    destination: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def decide_workflow_state(
    *,
    human_loop_enabled: bool,
    active_model_id: str | None,
    feedback_eligible: int = 0,
    feedback_threshold: int = 0,
    feedback_ready: bool = False,
    review_session_active: bool = False,
    pending_handoff: Mapping[str, Any] | None = None,
    candidate_model_id: str | None = None,
    candidate_evaluated: bool = False,
    candidate_evaluation_passed: bool | None = None,
) -> WorkflowDecision:
    """Return the single recommended Human Loop lifecycle state.

    Candidate/evaluation facts outrank feedback. A persisted Trainer handoff
    outranks feedback-ready because its membership is already frozen. Only an
    active review session keeps the user in REVIEW_IN_PROGRESS. Historical
    feedback may remain on disk after a review is cancelled and must never, by
    itself, make the UI look as though that cancelled review is still active.
    """

    if not human_loop_enabled:
        return WorkflowDecision(
            NOT_CONFIGURED,
            "Set up Human Loop",
            "Human-feedback learning is not enabled for this project yet.",
            "configure_human_loop",
            "Set up Human Loop",
            "/human-loop",
        )

    if not active_model_id:
        return WorkflowDecision(
            NEEDS_BASELINE,
            "Choose or train a baseline model",
            "Human Loop needs one active baseline before feedback review can start.",
            "choose_baseline",
            "Open Trainer",
            "/trainer?purpose=baseline",
        )

    if candidate_model_id and candidate_evaluated:
        passed = candidate_evaluation_passed is True
        return WorkflowDecision(
            DECISION_REQUIRED,
            "Decide what happens to the candidate",
            (
                "Evaluation passed. Review the comparison and decide whether to promote the candidate."
                if passed
                else "Evaluation finished. Review the comparison and decide whether to keep the current model."
            ),
            "decide_candidate",
            "Review candidate",
            "/human-loop",
        )

    if candidate_model_id:
        return WorkflowDecision(
            CANDIDATE_READY,
            "Evaluate the candidate model",
            "Training completed. Compare the candidate against its parent before any promotion decision.",
            "evaluate_candidate",
            "Evaluate candidate",
            "/human-loop",
        )

    if pending_handoff:
        run_status = str(pending_handoff.get("trainer_run_status") or "").upper()
        retryable = run_status in {"FAILED", "CANCELLED", "INTERRUPTED", "ORPHANED"}
        active = run_status in {
            "CREATED", "VALIDATING", "QUEUED", "STARTING", "RUNNING",
            "COLLECTING_ARTIFACTS", "VERIFYING", "CANCELLING",
        }
        if run_status == "COMPLETED":
            return WorkflowDecision(
                TRAINING_IN_PROGRESS,
                "Register the trained candidate",
                "Trainer finished successfully. Return to Human Loop to attach the verified run to this frozen feedback cycle before evaluation.",
                "register_candidate",
                "Return to Human Loop",
                "/human-loop",
            )
        if retryable:
            description = "Candidate training needs attention. The frozen feedback batch and snapshot can be reused."
            label = "Recover training"
        elif active:
            description = "Trainer is creating the candidate model from the frozen feedback batch."
            label = "View training progress"
        else:
            description = "The feedback batch is frozen and ready for Trainer. No review data will be rebuilt."
            label = "Continue in Trainer"
        handoff_id = str(pending_handoff.get("handoff_id") or "").strip()
        destination = f"/trainer?handoff={quote(handoff_id, safe='')}" if handoff_id else "/trainer"
        return WorkflowDecision(
            TRAINING_IN_PROGRESS,
            "Create the next candidate model",
            description,
            "continue_candidate_training",
            label,
            destination,
        )

    if feedback_ready or (feedback_threshold > 0 and feedback_eligible >= feedback_threshold):
        return WorkflowDecision(
            FEEDBACK_READY,
            "Feedback is ready",
            f"{feedback_eligible} eligible reviews are available. Freeze them only when you are ready to create the next candidate.",
            "prepare_adaptation",
            "Prepare next model",
            "/human-loop",
        )

    if review_session_active:
        remaining = max(0, feedback_threshold - feedback_eligible)
        return WorkflowDecision(
            REVIEW_IN_PROGRESS,
            "Continue the review session",
            f"{feedback_eligible} eligible reviews collected; {remaining} more needed for the current target.",
            "continue_review",
            "Continue reviewing",
            "/annotate",
        )

    return WorkflowDecision(
        READY_FOR_REVIEW,
        "Start a feedback review",
        "The active model is ready. Review its predictions in Annotator to begin the next improvement cycle.",
        "start_review",
        "Start reviewing",
        "/annotate",
    )
