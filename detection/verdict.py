"""The Verdict type returned by every detector (SDD 3.3.3)."""

from dataclasses import dataclass
from typing import Literal

Outcome = Literal["alert", "no_alert", "unparsed"]

ALERT: Outcome = "alert"
"""A person should step in."""

NO_ALERT: Outcome = "no_alert"
"""The agent is fine for now."""

UNPARSED: Outcome = "unparsed"
"""The reply did not match the expected format. Never treated as a no-alert."""


Status = Literal["working", "asking", "stuck", "done"]

STATUSES: tuple[Status, ...] = ("working", "asking", "stuck", "done")
"""What the status reply format lets the model say about an agent."""

ATTENTION_STATUSES: frozenset[str] = frozenset({"asking", "stuck"})
"""The statuses that mean a person should step in. Only this split is scored."""


@dataclass(frozen=True)
class Verdict:
    """The outcome of one check of one agent."""

    outcome: Outcome
    reason: str = ""
    """One sentence of context, shown but not scored. May be empty."""
    raw_reply: str = ""
    """The reply as generated; empty for the rule-based detectors."""
    status: str = ""
    """One of STATUSES in the status formats; blocked, report or working in
    stop_score; empty otherwise."""
    score: float | None = None
    """Score formats: how much the model favours a needs-attention status
    over the others (a difference of log probabilities). None otherwise."""
