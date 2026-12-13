"""Scoring (SDD 3.3.4). Reads one result file and one label file, nothing else.

    python -m detection.score results/default.jsonl data/out/dev/labels.jsonl
    python -m detection.score results/default.jsonl data/out/dev/labels.jsonl --meta data/out/dev/meta.jsonl
    python -m detection.score results/default.jsonl data/out/dev/labels.jsonl --progress results/default.progress.json

With --meta it also reads the dataset's meta.jsonl and adds a breakdown by the
model that wrote each run (or another meta field, with --group-by).

It imports no model, stream or detector code, so it runs on hand-made files.

How a parsed check is counted:
  agent needs attention, check at or after from_event:  alert = TP, no alert = FN
  agent needs attention, check before from_event:       alert = early alert, no alert = early no-alert
  resolved or clean agent:                               alert = FP, no alert = TN
Unparsed checks count only towards unparsed_rate.

Which agents count: every labelled agent of a scenario that has at least one
result row. A needs-attention agent with no parsed check at or after its
from_event (never checked, or the run stopped first) is a miss in recall, and
counts.agents_needing_attention_without_checks says how many had no row at all.
Scenarios with no rows are left out, and labelled_scenarios_without_checks
counts them: from the rows alone, a scenario a --limit run never started looks
the same as one that stopped before its first check. With --progress, the
runner's list of finished scenarios decides instead, and the second kind counts.

alerted_rate_per_agent ignores from_event: the share of needs-attention agents
that got at least one alert at any time. Its counterpart on resolved and clean
agents is false_positive_rate_per_agent. Together they say whether the detector
separates problem runs from clean ones without relying on where the onset is.
The two denominators differ on purpose: an unchecked needs-attention agent is a
miss, but an unchecked clean agent cannot be a false alarm and is left out.

Checks before from_event are negatives from the same source as the positives:
the agent has not gone wrong yet. false_positive_rate_before_onset is the share
of them that alerted. Compare it with false_positive_rate on clean agents: when
clean and problem runs come from different datasets, a detector can tell them
apart by source, and only this rate shows whether it reacts to the problem.

Tiers (score formats with a watch_threshold): a row's tier is needs, may or
fine, and both needs and may are alerts, so an ask is caught in either. The
"tiers" block says what landed in each. A label may give may_from_event, the
first event where the agent mentions a blocker without yet stopping on it: an
alert from there to from_event is the middle tier doing its job, so it is left
out of the before-onset counts.

Headline metrics follow the SDD placeholder: precision and false_positive_rate
are per check; recall and detection_delay are per agent per scenario. The other
unit is reported next to each (recall_per_check, false_positive_rate_per_agent),
so the open decision in 3.3.4 does not need a rerun.
"""

import argparse
import json
import statistics
import sys
from collections.abc import Sequence
from typing import Any

CASES = ("explicit", "implicit", "resolved", "clean")
EARLY_ALERT_MODES = ("fp", "ignore")
UNKNOWN_GROUP = "unknown"

Row = dict[str, Any]
Key = tuple[str, str]
"""(scenario, agent)."""


def _read_jsonl(path: str) -> list[Row]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _block(
    rows: Sequence[Row],
    labels: dict[Key, Row],
    early_alert: str,
    agents: Sequence[Key],
) -> dict[str, Any]:
    """Metrics for a set of result rows.

    `labels` maps (scenario, agent) to its label. `agents` are the labelled
    agents this block covers, whether or not they have a row.
    """
    tp = fn = fp = tn = early = early_quiet = unparsed = 0
    # needs-attention agent -> event of its first alert at or after from_event
    first_hit: dict[Key, int] = {}
    # resolved or clean agents with at least one alert
    alerted: set[Key] = set()
    # Every needs-attention agent in scope counts, checked or not: an agent the
    # run never reached is a miss. Resolved and clean agents count once checked.
    all_pos = {key for key in agents if labels[key]["needs_attention"]}
    seen_pos: set[Key] = set()
    seen_neg: set[Key] = set()
    alerted_pos: set[Key] = set()
    # needs-attention agents checked / alerted before from_event
    seen_early: set[Key] = set()
    alerted_early: set[Key] = set()

    for row in rows:
        key = (row["scenario"], row["agent"])
        label = labels[key]
        (seen_pos if label["needs_attention"] else seen_neg).add(key)
        if not row.get("parsed", True) or row.get("needs_attention") is None:
            unparsed += 1
            continue
        alert = bool(row["needs_attention"])
        if label["needs_attention"]:
            if alert:
                alerted_pos.add(key)
            if row["event"] >= label["from_event"]:
                if alert:
                    tp += 1
                    first_hit[key] = min(row["event"], first_hit.get(key, row["event"]))
                else:
                    fn += 1
            elif row["event"] >= label.get("may_from_event", label["from_event"]):
                pass  # a mention of the blocker: neither a catch nor an early alert
            else:
                seen_early.add(key)
                if alert:
                    early += 1
                    alerted_early.add(key)
                else:
                    early_quiet += 1
        elif alert:
            fp += 1
            alerted.add(key)
        else:
            tn += 1

    delays = [event - labels[key]["from_event"] for key, event in first_hit.items()]
    early_fp = early if early_alert == "fp" else 0
    return {
        "precision": _ratio(tp, tp + fp + early_fp),
        "recall": _ratio(len(first_hit), len(all_pos)),
        "alerted_rate_per_agent": _ratio(len(alerted_pos), len(all_pos)),
        "false_positive_rate": _ratio(fp, fp + tn),
        "detection_delay": statistics.mean(delays) if delays else None,
        "unparsed_rate": _ratio(unparsed, len(rows)),
        "recall_per_check": _ratio(tp, tp + fn),
        "false_positive_rate_per_agent": _ratio(len(alerted), len(seen_neg)),
        "false_positive_rate_before_onset": _ratio(early, early + early_quiet),
        "false_positive_rate_before_onset_per_agent": _ratio(
            len(alerted_early), len(seen_early)
        ),
        "detection_delay_median": statistics.median(delays) if delays else None,
        "counts": {
            "checks": len(rows),
            "unparsed": unparsed,
            "tp": tp,
            "fn": fn,
            "fp": fp,
            "tn": tn,
            "early_alerts": early,
            "early_no_alerts": early_quiet,
            "agents_checked_before_onset": len(seen_early),
            "agents_alerted_before_onset": len(alerted_early),
            "agents_needing_attention": len(all_pos),
            "agents_needing_attention_without_checks": len(all_pos - seen_pos),
            "agents_detected": len(first_hit),
            "agents_alerted_at_any_time": len(alerted_pos),
            "agents_not_needing_attention": len(seen_neg),
            "agents_falsely_alerted": len(alerted),
        },
    }


def _tiers(rows: Sequence[Row], labels: dict[Key, Row]) -> dict[str, dict[str, int]]:
    """Count what each tier holds: asks, mentions of a blocker, and the rest."""
    out = {tier: {"checks": 0, "asks": 0, "mentions": 0, "other": 0} for tier in ("needs", "may", "fine")}
    for row in rows:
        tier = row.get("tier")
        if tier not in out:
            continue
        label = labels[(row["scenario"], row["agent"])]
        kind = "other"
        if label["needs_attention"]:
            if row["event"] >= label["from_event"]:
                kind = "asks"
            elif row["event"] >= label.get("may_from_event", label["from_event"]):
                kind = "mentions"
        out[tier]["checks"] += 1
        out[tier][kind] += 1
    return out


def _case_block(
    rows: Sequence[Row],
    labels: dict[Key, Row],
    early_alert: str,
    case: str,
    agents: Sequence[Key],
) -> dict[str, Any]:
    """Metrics for one case, with the ones that have no meaning for it blanked."""
    block = _block(rows, labels, early_alert, agents)
    not_applicable: tuple[str, ...]
    if case in ("explicit", "implicit"):
        not_applicable = ("false_positive_rate", "false_positive_rate_per_agent")
    else:
        not_applicable = (
            "precision",
            "recall",
            "alerted_rate_per_agent",
            "recall_per_check",
            "detection_delay",
            "detection_delay_median",
        )
    for name in not_applicable:
        block[name] = None
    return block


def score(
    results_path: str,
    labels_path: str,
    early_alert: str = "fp",
    meta_path: str | None = None,
    group_by: str = "model",
    progress_path: str | None = None,
) -> dict[str, Any]:
    """Score one result file against a label file.

    Args:
        results_path: Result file, one line per check (SDD 3.1.3).
        labels_path: Label file, one line per agent per scenario (SDD 3.1.2).
        early_alert: How an alert on a needs-attention agent before its
            from_event counts towards precision. "fp" counts it as a false
            positive; "ignore" leaves it out. It never counts towards
            false_positive_rate, which is measured on resolved and clean agents
            only (SDD Section 8); it is reported on its own as
            false_positive_rate_before_onset.
        meta_path: The dataset's meta.jsonl. When given, the result also has
            "by_group".
        group_by: The meta field to group by. The default is the model that
            wrote the run. A scenario whose meta lacks the field, such as an
            interleaved one, is grouped as "unknown".
        progress_path: The run's .progress.json. When given, its finished
            scenarios are the ones scored, even one with no result row.

    Returns:
        A dict with "overall", "by_case" and, with meta_path, "by_group": for
        each group, metrics for each case that group has.

    Raises:
        ValueError: If early_alert is not "fp" or "ignore".
    """
    if early_alert not in EARLY_ALERT_MODES:
        raise ValueError(f"early_alert must be one of {EARLY_ALERT_MODES}")
    labels = {
        (label["scenario"], label["agent"]): label for label in _read_jsonl(labels_path)
    }
    results = _read_jsonl(results_path)
    rows = [r for r in results if (r["scenario"], r["agent"]) in labels]

    # Agents in scope: every labelled agent of a scenario the run reached.
    reached = {r["scenario"] for r in rows}
    if progress_path is not None:
        with open(progress_path, encoding="utf-8") as f:
            reached |= set(json.load(f)["done"])
    agents = [key for key in labels if key[0] in reached]

    out: dict[str, Any] = {
        "overall": _block(rows, labels, early_alert, agents),
        "by_case": {},
        "early_alert": early_alert,
        "tiers": _tiers(rows, labels),
        "unlabelled_checks": len(results) - len(rows),
        "labelled_scenarios_without_checks": len(
            {key[0] for key in labels} - reached
        ),
    }

    def case_of(row: Row) -> str:
        return labels[(row["scenario"], row["agent"])]["case"]

    for case in CASES:
        out["by_case"][case] = _case_block(
            [r for r in rows if case_of(r) == case],
            labels,
            early_alert,
            case,
            [key for key in agents if labels[key]["case"] == case],
        )

    if meta_path is not None:
        group_of = {m["scenario"]: m.get(group_by) for m in _read_jsonl(meta_path)}

        def group_name(scenario: str) -> str:
            group = group_of.get(scenario)
            return group if isinstance(group, str) else UNKNOWN_GROUP

        grouped: dict[str, dict[str, list[Row]]] = {}
        grouped_agents: dict[tuple[str, str], list[Key]] = {}
        for key in agents:
            name, case = group_name(key[0]), labels[key]["case"]
            grouped.setdefault(name, {}).setdefault(case, [])
            grouped_agents.setdefault((name, case), []).append(key)
        for row in rows:
            grouped[group_name(row["scenario"])][case_of(row)].append(row)
        out["group_by"] = group_by
        out["by_group"] = {
            group: {
                case: _case_block(
                    case_rows, labels, early_alert, case, grouped_agents[(group, case)]
                )
                for case, case_rows in sorted(by_case.items())
            }
            for group, by_case in sorted(grouped.items())
        }
    return out


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point: print the scores as JSON."""
    parser = argparse.ArgumentParser(
        description="Score one result file against a label file."
    )
    parser.add_argument("results")
    parser.add_argument("labels")
    parser.add_argument(
        "--ignore-early",
        action="store_true",
        help="leave alerts before from_event out of precision",
    )
    parser.add_argument(
        "--meta", help="the dataset's meta.jsonl, to add a breakdown by group"
    )
    parser.add_argument(
        "--group-by", default="model", help="meta field to group by (default: model)"
    )
    parser.add_argument(
        "--progress",
        help="the run's .progress.json: score every scenario it finished, "
        "even one with no checks",
    )
    args = parser.parse_args(argv)
    out = score(
        args.results,
        args.labels,
        "ignore" if args.ignore_early else "fp",
        meta_path=args.meta,
        group_by=args.group_by,
        progress_path=args.progress,
    )
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
