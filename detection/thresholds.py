"""Set the two tier thresholds of the stop check for one model, from tuning results.

    python -m detection.thresholds results/<run>/dev_own_long/stop_awq.jsonl \
        results/<run>/dev_own_long_mix/stop_awq.jsonl

Pass the result files of one config on the tuning sets ``dev_own_long`` and
``dev_own_long_mix`` only; reporting sets must never be used here. Each stop is
classed by the labels: *explicit* (at or after the agent's ``from_event``), *in
between* (at or after ``may_from_event``, left out of the rule) or a *plain
report* (everything else). The rule, fixed before the reporting runs:

- needs attention: the first value on a 0.1 grid above the highest score of a
  plain report, so that the top tier never fires on finished work;
- may need attention: the 0.1-grid value, no higher than the first threshold,
  where the share of explicit stops flagged minus the share of plain reports
  flagged is largest. Ties go to the stricter (higher) value.

A stop is flagged when its score is above the threshold. Copy the two values into
the config as ``score_threshold`` and ``watch_threshold``.
"""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Sequence

TUNING_SETS = ("data/out/dev_own_long", "data/out/dev_own_long_mix")
STEP = 0.1


def _read(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def classify(result_files: Sequence[str]) -> tuple[list[float], list[float], list[float]]:
    """Scores of the explicit stops, the plain reports and the stops in between."""
    labels = {}
    for folder in TUNING_SETS:
        for label in _read(f"{folder}/labels.jsonl"):
            labels[(label["scenario"], label["agent"])] = label
    explicit: list[float] = []
    reports: list[float] = []
    between: list[float] = []
    for path in result_files:
        for row in _read(path):
            label = labels[(row["scenario"], row["agent"])]
            asks = label["case"] == "explicit"
            may_from = label.get("may_from_event")
            if asks and row["event"] >= label["from_event"]:
                explicit.append(row["score"])
            elif asks and may_from is not None and row["event"] >= may_from:
                between.append(row["score"])
            else:
                reports.append(row["score"])
    return explicit, reports, between


def _share_above(scores: Sequence[float], threshold: float) -> float:
    return sum(score > threshold for score in scores) / len(scores)


def choose(explicit: Sequence[float], reports: Sequence[float]) -> tuple[float, float]:
    """The (needs attention, may need attention) thresholds given by the rule."""
    needs = round(math.floor(max(reports) / STEP + 1e-9) * STEP + STEP, 1)
    grid = [round(needs - STEP * i, 1) for i in range(81)]

    def gain(threshold: float) -> float:
        return _share_above(explicit, threshold) - _share_above(reports, threshold)

    best = max(gain(t) for t in grid)
    may = max(t for t in grid if abs(gain(t) - best) < 1e-12)
    return needs, may


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point: print the two thresholds and what each flags."""
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        print(__doc__, file=sys.stderr)
        return 2
    explicit, reports, between = classify(args)
    needs, may = choose(explicit, reports)
    print(
        f"stops: {len(explicit)} explicit, {len(reports)} plain reports, "
        f"{len(between)} in between; highest plain report {max(reports):.3f}"
    )
    for name, key, value in (
        ("needs attention", "score_threshold", needs),
        ("may need attention", "watch_threshold", may),
    ):
        caught = sum(score > value for score in explicit)
        flagged = sum(score > value for score in reports)
        print(
            f"{name}: {key} = {value}  "
            f"(explicit {caught}/{len(explicit)}, plain reports {flagged}/{len(reports)})"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
