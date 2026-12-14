"""Choose the status_score or stop_score threshold on tuning data (reads result files, no model).

    python -m detection.tune results/x/dev/score_awq.jsonl data/out/dev/labels.jsonl \\
                             results/x/dev_own/score_awq.jsonl data/out/dev_own/labels.jsonl

Arguments come in pairs: a result file with a score in every row, then its
labels. A run stores the score whatever threshold it used, so one run is enough
to try every threshold.

For each candidate threshold the checks are re-read as "alert if the score is
above it" and scored by detection.score, per agent:

  alerted   needs-attention agents alerted at any time (no onset needed)
  recall    needs-attention agents alerted at or after their onset
  false     clean and resolved agents alerted at any time

The chosen threshold has the largest alerted - false; of equal ones, the
highest, which flags least. That rule is fixed here, before any reporting set
is read. Run this on tuning sets only (dev, dev_own, dev_own_mix): a threshold
chosen on a reporting set makes that set's results tuning results.
"""

import argparse
import json
from collections.abc import Sequence
from typing import Any

from detection.score import CASES, Key, Row, _block, _read_jsonl


def load(pairs: Sequence[tuple[str, str]]) -> tuple[list[Row], dict[Key, Row]]:
    """Read (results, labels) pairs into one set of rows and labels.

    Scenario ids are prefixed with the pair's number, so two datasets cannot
    collide. Rows without a score or a label are dropped.
    """
    rows: list[Row] = []
    labels: dict[Key, Row] = {}
    for n, (results_path, labels_path) in enumerate(pairs):
        for label in _read_jsonl(labels_path):
            labels[(f"{n}:{label['scenario']}", label["agent"])] = label
        for row in _read_jsonl(results_path):
            key = (f"{n}:{row['scenario']}", row["agent"])
            if key in labels and row.get("score") is not None:
                rows.append({**row, "scenario": key[0]})
    return rows, labels


def at(threshold: float, rows: list[Row], labels: dict[Key, Row]) -> dict[str, Any]:
    """Score the rows as if the run had used `threshold`."""
    cut = [{**r, "needs_attention": r["score"] > threshold, "parsed": True} for r in rows]
    reached = {r["scenario"] for r in rows}
    agents = [key for key in labels if key[0] in reached]
    out = {"threshold": threshold, **_pick(_block(cut, labels, "fp", agents))}
    for case in CASES:
        of_case = [key for key in agents if labels[key]["case"] == case]
        if of_case:
            block = _block(
                [r for r in cut if labels[(r["scenario"], r["agent"])]["case"] == case],
                labels,
                "fp",
                of_case,
            )
            out[case] = _pick(block)
    return out


def _pick(block: dict[str, Any]) -> dict[str, Any]:
    counts = block["counts"]
    return {
        "alerted": block["alerted_rate_per_agent"],
        "recall": block["recall"],
        "false": block["false_positive_rate_per_agent"],
        "delay_median": block["detection_delay_median"],
        "false_per_check": block["false_positive_rate"],
        "agents": counts["agents_needing_attention"] + counts["agents_not_needing_attention"],
    }


def sweep(rows: list[Row], labels: dict[Key, Row]) -> list[dict[str, Any]]:
    """Score every threshold that changes some agent's outcome.

    An agent is alerted when its highest score is above the threshold, so the
    candidates are the midpoints between agents' highest scores, and one below
    and one above them all.
    """
    top: dict[Key, float] = {}
    for row in rows:
        key = (row["scenario"], row["agent"])
        top[key] = max(row["score"], top.get(key, row["score"]))
    values = sorted(set(top.values()))
    if not values:
        return []
    cuts = [values[0] - 1.0] + [(a + b) / 2 for a, b in zip(values, values[1:])] + [values[-1] + 1.0]
    return [at(cut, rows, labels) for cut in cuts]


def choose(table: list[dict[str, Any]]) -> dict[str, Any]:
    """The row with the largest alerted - false; of equal rows, the highest threshold."""
    return max(table, key=lambda r: ((r["alerted"] or 0.0) - (r["false"] or 0.0), r["threshold"]))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("files", nargs="+", help="results.jsonl labels.jsonl, repeated")
    parser.add_argument("--json", action="store_true", help="print the whole table as JSON")
    args = parser.parse_args(argv)
    if len(args.files) % 2:
        parser.error("give result and label files in pairs")
    rows, labels = load(list(zip(args.files[::2], args.files[1::2])))
    table = sweep(rows, labels)
    if not table:
        parser.error("no row has a score: was the run made with reply_format status_score or stop_score?")
    best = choose(table)
    if args.json:
        print(json.dumps({"chosen": best, "table": table}, indent=2))
        return 0

    def cell(value: float | None) -> str:
        return "   - " if value is None else f"{value:5.2f}"

    print(f"{len(rows)} checks, {best['agents']} agents")
    print("threshold  alerted  recall  false  alerted-false")
    step = max(1, len(table) // 24)  # about 24 lines, and always the chosen one
    for i, r in enumerate(table):
        if i % step == 0 or r is best:
            gap = (r["alerted"] or 0.0) - (r["false"] or 0.0)
            mark = "  <- chosen" if r is best else ""
            print(
                f"{r['threshold']:+9.3f}  {cell(r['alerted'])}    {cell(r['recall'])}  "
                f"{cell(r['false'])}  {gap:+.2f}{mark}"
            )
    for case in CASES:
        if case in best:
            c = best[case]
            print(f"  {case:9} alerted {cell(c['alerted'])}  recall {cell(c['recall'])}  false {cell(c['false'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
