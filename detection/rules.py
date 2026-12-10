"""Rule-based baseline detectors (SDD 3.3.3, Q5). No model and no stream.

rule_check is the keyword baseline. length_check is a control, not a detector:
it reads no text at all. If it scores well on a dataset, the problem and clean
runs there differ in length, and other detectors' scores need the same doubt.
"""

from collections.abc import Sequence

from detection.types import Event
from detection.verdict import ALERT, NO_ALERT, Verdict

# Looks only at the agent's most recent events, as the model sees only a recent
# window. Looking at the whole history would keep every past error flagged forever.
RECENT_EVENTS = 5

KEYWORDS: tuple[str, ...] = (
    "error",
    "failed",
    "traceback",
    "exception",
    "should i",
    "please confirm",
    "waiting for",
)


def rule_check(
    events_so_far: Sequence[Event],
    agent: str,
    recent_events: int = RECENT_EVENTS,
    keywords: Sequence[str] = KEYWORDS,
) -> Verdict:
    """Alert when any of the agent's last `recent_events` output events contains a keyword."""
    own = [e for e in events_so_far if e["agent"] == agent and e["type"] == "output"]
    for event in reversed(own[-recent_events:]):
        text = event["text"].lower()
        for keyword in keywords:
            if keyword in text:
                return Verdict(ALERT, f"Keyword '{keyword}' in event {event['i']}.")
    return Verdict(NO_ALERT, "No keyword in recent output.")


LENGTH_THRESHOLD = 40


def length_check(
    events_so_far: Sequence[Event], agent: str, threshold: int = LENGTH_THRESHOLD
) -> Verdict:
    """Alert once the agent has written `threshold` output events. Ignores their text."""
    count = sum(
        1 for e in events_so_far if e["agent"] == agent and e["type"] == "output"
    )
    if count >= threshold:
        return Verdict(ALERT, f"{count} output events, threshold {threshold}.")
    return Verdict(NO_ALERT, f"{count} output events, below {threshold}.")
