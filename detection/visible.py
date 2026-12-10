"""Labels with the hand-checked visible onset, for the 18 hand-checked dev runs.

    python -m detection.visible data/handcheck/rootse_dev.csv data/out/dev/labels.jsonl \\
        > data/handcheck/labels_visible_dev.jsonl

RootSE's from_event marks where the agent's reasoning first went wrong, often
before anything in the log fails. The hand-check's my_event is the first event
where a person reading the log would step in. Scoring against it asks whether
the detector reacts when a person would.

Runs the hand-check calls invisible (nothing in the log ever fails) have no
such event and are left out, so recall on this file is recall on the runs a
log reader could catch. Score it next to the RootSE numbers, never instead of
them: it covers 12 runs, all tuning data.
"""

import csv
import json
import sys


def visible_labels(handcheck_csv: str, labels_path: str) -> list[dict]:
    with open(labels_path, encoding="utf-8") as f:
        labels = {row["scenario"]: row for row in map(json.loads, f) if row}
    out = []
    with open(handcheck_csv, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["my_event"].strip().lower() == "none":
                continue
            label = labels[row["scenario"]]
            out.append({**label, "from_event": int(row["my_event"]), "rootse_event": label["from_event"]})
    return out


if __name__ == "__main__":
    for label in visible_labels(sys.argv[1], sys.argv[2]):
        print(json.dumps(label))
