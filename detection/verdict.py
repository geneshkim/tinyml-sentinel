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


@dataclass(frozen=True)
class Verdict:
    """The outcome of one check of one agent."""

    outcome: Outcome
    reason: str = ""
    """One sentence; empty when unparsed."""
    raw_reply: str = ""
    """The reply as generated; empty for the rule-based detectors."""
