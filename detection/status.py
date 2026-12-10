"""Status table: each agent's latest verdict (SDD 3.2.4)."""

from typing import Any

from detection.verdict import ALERT, UNPARSED, Verdict


class StatusTable:
    """Maps each agent to its latest parsed verdict."""

    def __init__(self, sticky: bool = True) -> None:
        """Create an empty table.

        Args:
            sticky: Keep a raised flag raised, because the evidence for it may
                have left the window by the next check. Open decision in SDD 7.1.
        """
        self.sticky = sticky
        self._rows: dict[str, dict[str, Any]] = {}

    def update(self, agent: str, verdict: Verdict, event: int) -> None:
        """Record a check. An unparsed check leaves the previous entry in place."""
        if verdict.outcome == UNPARSED:
            return
        previous = self._rows.get(agent)
        # Sticky: a later OK does not lower a raised flag. The check that says
        # OK may simply no longer see the evidence, which has left the window.
        if (
            self.sticky
            and previous
            and previous["outcome"] == ALERT
            and verdict.outcome != ALERT
        ):
            return
        self._rows[agent] = {
            "outcome": verdict.outcome,
            "reason": verdict.reason,
            "event": event,
        }

    def get(self, agent: str) -> dict[str, Any] | None:
        """Return the agent's entry (outcome, reason, event), or None."""
        return self._rows.get(agent)

    def flagged(self) -> list[tuple[str, str, int]]:
        """Return (agent, reason, event) for every agent currently flagged."""
        return [
            (a, r["reason"], r["event"])
            for a, r in self._rows.items()
            if r["outcome"] == ALERT
        ]
