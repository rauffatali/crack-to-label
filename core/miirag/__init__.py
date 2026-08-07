"""MIIRAG human-feedback learning components.

The package exposes framework-independent domain objects first.  Persistence,
API integration, training adapters, and model lifecycle services build on these
contracts in later commits.
"""

from .domain import FeedbackOutcome, FeedbackRecord, HumanLoopConfig

__all__ = [
    "FeedbackOutcome",
    "FeedbackRecord",
    "HumanLoopConfig",
]
