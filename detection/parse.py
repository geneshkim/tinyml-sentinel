"""Turn the model's reply into a Verdict (SDD 3.3.3).

Expected format: a first line of ALERT or OK, then one sentence of reason.
Anything else is unparsed, which is its own outcome and never a no-alert.
"""

import re

from detection.verdict import ALERT, NO_ALERT, UNPARSED, Outcome, Verdict

# Tolerates case, markdown emphasis and a reason on the same line after a
# separator ("ALERT: ..."). A word straight after the keyword ("ALERT or OK",
# "OKAY") does not match, so an echo of the instructions stays unparsed.
_FIRST_LINE = re.compile(
    r"^[\s*_`\"'#>]*(ALERT|OK)[*_`\"']*\s*(?:[:.,;\-–—]+\s*(.*))?$", re.IGNORECASE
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
