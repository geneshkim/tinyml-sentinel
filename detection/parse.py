"""Turn the model's reply into a Verdict (SDD 3.3.3).

Expected format: a first line of ALERT or OK, then one sentence of reason.
Anything else is unparsed, which is its own outcome and never a no-alert.
"""

import re

from detection.verdict import (
    ALERT,
    ATTENTION_STATUSES,
    NO_ALERT,
    STATUSES,
    UNPARSED,
    Outcome,
    Verdict,
)

# The first line must be the keyword alone ("OK", "ok.", "ALERT!", "**OK.**") or
# the keyword, a colon and the reason ("ALERT: ..."). Anything else is unparsed:
# "OK, the agent is stuck", "OK - wait" and "OK. It needs help" use the word to
# open a sentence, and the sentence may say the opposite. So does an echo of the
# instructions ("ALERT or OK") and a longer word ("OKAY").
#
# The colon form is kept because there the word is a label, not an opener. If
# the reason after it contradicts the label, that is the model's error and is
# scored as one; the parser does not read the reason.
_FIRST_LINE = re.compile(
    r"^[\s*_`\"'#>]*(ALERT|OK)[.!]?[*_`\"']*\s*(?::\s*(.*))?$", re.IGNORECASE
)


def parse_reply(raw_reply: str) -> Verdict:
    """Parse a model reply; anything off-format gives an unparsed Verdict."""
    lines = [line.strip() for line in raw_reply.splitlines() if line.strip()]
    match = _FIRST_LINE.match(lines[0]) if lines else None
    if not match:
        return Verdict(UNPARSED, "", raw_reply)
    outcome: Outcome = ALERT if match.group(1).upper() == "ALERT" else NO_ALERT
    reason = (match.group(2) or "").strip() or (lines[1] if len(lines) > 1 else "")
    return Verdict(outcome, reason.strip("*_` "), raw_reply)


def parse_status(raw_reply: str) -> Verdict:
    """Parse a status reply: the first line must be one status word and nothing else.

    Strict on purpose. A word followed by a sentence ("WORKING. The agent needs
    help") is unparsed, because the sentence may say the opposite of the word.
    Case and one trailing full stop are ignored. Lines after the first are too.
    """
    lines = [line.strip() for line in raw_reply.splitlines() if line.strip()]
    word = lines[0].removesuffix(".").lower() if lines else ""
    if word not in STATUSES:
        return Verdict(UNPARSED, "", raw_reply)
    outcome: Outcome = ALERT if word in ATTENTION_STATUSES else NO_ALERT
    return Verdict(outcome, "", raw_reply, status=word)
