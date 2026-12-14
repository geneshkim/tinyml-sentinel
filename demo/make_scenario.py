"""Build demo/scenarios/four_agents.jsonl from the hand-written samples.

    python3 demo/make_scenario.py

Reads data/samples, gives each single-agent sample its own agent letter, and interleaves
them round-robin into one stream. The labels file keeps each agent's case and
the event from which it needs a person, renumbered to the merged stream.
"""

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
# agent letter -> sample scenario, in the order of the poster's status board
SOURCES = {
    "A": "hand_clean_001",
    "B": "hand_explicit_001",
    "C": "hand_implicit_001",
    "D": "hand_resolved_001",
}


def show(path):
    with open(os.path.join(ROOT, path), encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    runs = {a: show(f"data/samples/scenarios/{s}.jsonl") for a, s in SOURCES.items()}
    labels = {row["scenario"]: row for row in show("data/samples/labels.jsonl")}

    merged, new_index = [], {}
    position = dict.fromkeys(runs, 0)
    while any(position[a] < len(runs[a]) for a in runs):
        for agent, events in runs.items():
            if position[agent] < len(events):
                event = events[position[agent]]
                new_index[(agent, event["i"])] = len(merged)
                merged.append(
                    {
                        "i": len(merged),
                        "agent": agent,
                        "type": event["type"],
                        "text": event["text"],
                    }
                )
                position[agent] += 1

    out_labels = []
    for agent, sample in SOURCES.items():
        label = labels[sample]
        row = {
            "agent": agent,
            "source": sample,
            "case": label["case"],
            "needs_attention": label["needs_attention"],
        }
        if "from_event" in label:
            row["from_event"] = new_index[(agent, label["from_event"])]
        out_labels.append(row)

    folder = os.path.join(HERE, "scenarios")
    os.makedirs(folder, exist_ok=True)
    for name, rows in (("four_agents.jsonl", merged), ("four_agents.labels.jsonl", out_labels)):
        with open(os.path.join(folder, name), "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print("wrote", os.path.join("demo/scenarios", name), len(rows), "rows")


if __name__ == "__main__":
    main()
