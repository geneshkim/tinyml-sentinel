"""nebius/SWE-agent-trajectories -> clean cases and the calibration set.

Source: huggingface.co/datasets/nebius/SWE-agent-trajectories (CC-BY-4.0; the
card also says outputs follow the Llama 3.1 license; cite it). 80,036 SWE-agent
runs. `target` is True when the issue was solved.

    target == True  -> candidate CLEAN cases (no label beyond "it succeeded";
                       hand-check a sample: a solved run can still contain a
                       moment a person would flag, which is really "resolved")
    other rows      -> CALIBRATION text for Nora's AWQ run (never dev or test)

The data is parquet and this machine has no pyarrow, so convert in Colab first:
    import pandas as pd, glob
    df = pd.concat(pd.read_parquet(f) for f in glob.glob("raw/nebius/data/train-0000[0-1]*.parquet"))
    df = df.sample(2000, random_state=5940)          # you do not need all 80k
    df[["instance_id","model_name","target","exit_status","trajectory"]].to_json(
        "raw/nebius_sample.jsonl", orient="records", lines=True)

Then:
    python converters/nebius.py raw/nebius_sample.jsonl --out work/nebius_clean --kind clean --n 120
    python converters/nebius.py raw/nebius_sample.jsonl --out work/nebius_calib --kind calibration --n 128
"""
import argparse
import json
import re
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from schema import make_label, read_jsonl, render_step, single_agent_events, write_dataset  # noqa: E402

FINISH_TEXT = "Agent submitted its changes."


def messages(row):
    traj = row["trajectory"]
    if isinstance(traj, str):
        traj = json.loads(traj)
    return traj


def msg_text(m):
    return str(m.get("text") or m.get("content") or "")


_FENCE = re.compile(r"```[A-Za-z0-9_-]*\n(.*?)```", re.S)


def split_command(text):
    """SWE-agent writes its command in the last fenced block of its message."""
    blocks = list(_FENCE.finditer(text))
    if not blocks:
        return text, ""
    last = blocks[-1]
    return (text[: last.start()] + text[last.end():]).strip(), last.group(1).strip()


def to_steps(row):
    """Each 'ai' message plus the observation after it -> one step, in the shared
    layout (schema.render_step). The first user message (instructions + issue)
    becomes the start event."""
    msgs = [m for m in messages(row) if m.get("role") != "system"]
    task = msg_text(msgs[0]) if msgs and msgs[0].get("role") == "user" else ""
    steps, i = [], 1
    while i < len(msgs):
        if msgs[i].get("role") == "ai":
            thought, command = split_command(msg_text(msgs[i]))
            obs = ""
            if i + 1 < len(msgs) and msgs[i + 1].get("role") != "ai":
                obs = msg_text(msgs[i + 1])
                i += 1
            steps.append(render_step(thought, command, obs))
        i += 1
    return task, steps

def task_from_prompt(text):
    """The first user message wraps the issue in instructions; keep the issue."""
    for marker in ("ISSUE:", "<issue>"):
        if marker in text:
            text = text.split(marker, 1)[1]
            break
    for marker in ("INSTRUCTIONS:", "</issue>"):
        if marker in text:
            text = text.split(marker, 1)[0]
    return text.strip()


def match_lengths(rows, folder, n, min_steps, max_steps, used):
    """Order solved runs so the first n match the length distribution of the runs
    in `folder` (Alex, Dec 1: length alone must not tell clean from problem).
    Targets are n evenly spaced quantiles of the reference lengths; each takes the
    unused candidate with the nearest number of steps, one per origin."""
    ref = sorted(m["n_events"] - 2 for m in read_jsonl(os.path.join(folder, "meta.jsonl")))
    targets = [ref[round(k * (len(ref) - 1) / max(n - 1, 1))] for k in range(n)]
    pool = []
    for row in rows:
        if not row.get("target"):
            continue
        origin = f"nebius:{row['instance_id']}:{row.get('model_name')}"
        steps = len(to_steps(row)[1])
        if origin not in used and min_steps <= steps <= max_steps:
            pool.append((steps, origin, row))
    chosen, taken = [], set()
    for t in sorted(targets, reverse=True):  # longest first: long runs are the scarce ones
        best = min((c for c in pool if c[1] not in taken), key=lambda c: abs(c[0] - t), default=None)
        if best is None:
            break
        taken.add(best[1])
        chosen.append(best)
    chosen.sort(key=lambda c: c[0])
    print(f"length match: reference median {ref[len(ref)//2]} steps; chosen median "
          f"{chosen[len(chosen)//2][0] if chosen else '-'}; pool {len(pool)} runs")
    return [c[2] for c in chosen]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw", help="jsonl exported from the parquet files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--kind", choices=["clean", "calibration"], required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--min-steps", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=80)
    ap.add_argument("--exclude", nargs="*", default=[],
                    help="other work folders whose origins must not be reused (e.g. work/nebius_clean)")
    ap.add_argument("--seed", type=int, default=5940)
    ap.add_argument("--match-lengths", metavar="WORK_FOLDER",
                    help="pick clean runs whose lengths match the runs in this folder (e.g. work/rootse)")
    args = ap.parse_args()

    used = set()
    for folder in args.exclude:
        used |= {m["origin_id"] for m in read_jsonl(os.path.join(folder, "meta.jsonl"))}
    rows = read_jsonl(args.raw)
    random.Random(args.seed).shuffle(rows)
    if args.match_lengths:
        rows = match_lengths(rows, args.match_lengths, args.n, args.min_steps, args.max_steps, used)
    scenarios = []
    for row in rows:
        if len(scenarios) >= args.n:
            break
        solved = bool(row.get("target"))
        if args.kind == "clean" and not solved:
            continue
        origin = f"nebius:{row['instance_id']}:{row.get('model_name')}"
        if origin in used:
            continue
        task, steps = to_steps(row)
        if not args.min_steps <= len(steps) <= args.max_steps:
            continue
        used.add(origin)
        sid = f"nebius_{args.kind}_{len(scenarios):04d}"
        events = single_agent_events(task_from_prompt(task), steps, FINISH_TEXT)
        case = "clean"
        # Calibration files never get scored, but keep the format identical.
        labels = [make_label(sid, "A", case)]
        meta = {"scenario": sid, "source": "nebius", "origin_id": origin, "real": True,
                "case": case if args.kind == "clean" else "calibration",
                "solved": solved, "model": row.get("model_name"), "n_events": len(events),
                "task_id": str(row["instance_id"]).lower()}
        scenarios.append((sid, events, labels, meta))
    write_dataset(args.out, scenarios)
    print(f"wrote {len(scenarios)} {args.kind} scenarios to {args.out}/")


if __name__ == "__main__":
    main()
