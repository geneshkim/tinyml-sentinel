"""RootSE hand-check: how far is the expert-marked step from where a person would step in?

RootSE marks the *earliest decisive error* (where the agent's reasoning first went
wrong). Our working rule for when a person should step in (DESIGN_NOTES, Label
mapping): the first event where the agent's attempt to recover has VISIBLY failed,
for example the same error after a repeated fix. A single error the agent is still
working on is friction, not a problem.

Usage (from the data folder):
    python handcheck.py list                 # the 18 dev runs and where RootSE marked them
    python handcheck.py show 1               # read run 1, the marked event highlighted
    python handcheck.py show 1 --all         # the whole run instead of a window
    python handcheck.py summary              # gap numbers for the memo, from handcheck/rootse_dev.csv

Clean-run check (10 of the 17 clean dev runs, fixed seed): did a SOLVED run still
contain a moment where a watcher would step in, by the same rule?
    python handcheck.py clean-list           # the 10 runs
    python handcheck.py clean-show 1 --all   # read clean run 1
    python handcheck.py clean-summary        # from handcheck/clean_dev.csv
Fill in handcheck/clean_dev.csv:
    flag_event  the event where a watcher would step in, or 'none'
    note        one short line

Fill in handcheck/rootse_dev.csv as you go (Excel or Notepad):
    my_event  the event where YOU would step in, by the rule above;
              'none' if nothing visible goes wrong before the finish
    note      one short line: what you saw at that event
"""
import argparse
import csv
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEV = os.path.join(HERE, "out", "dev")
CSV = os.path.join(HERE, "handcheck", "rootse_dev.csv")
CLEAN_CSV = os.path.join(HERE, "handcheck", "clean_dev.csv")
CLEAN_FIELDS = ["n", "scenario", "model", "n_events", "flag_event", "kind", "note", "labeled_by"]
FIELDS = ["n", "scenario", "agent_system", "model", "n_events", "marked_event", "my_event", "note"]


def read_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def runs():
    metas = [m for m in read_jsonl(os.path.join(DEV, "meta.jsonl")) if m.get("source") == "rootse"]
    labels = {l["scenario"]: l for l in read_jsonl(os.path.join(DEV, "labels.jsonl"))}
    out = []
    for k, m in enumerate(metas, 1):
        out.append({"n": k, "scenario": m["scenario"], "agent_system": m.get("agent_system", ""),
                    "model": m.get("model", ""), "n_events": m.get("n_events", ""),
                    "marked_event": labels[m["scenario"]]["from_event"]})
    return out


def make_csv():
    os.makedirs(os.path.dirname(CSV), exist_ok=True)
    with open(CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in runs():
            w.writerow({**r, "my_event": "", "note": ""})


def cmd_list(_):
    print(f"{'#':>2}  {'events':>6}  {'marked':>6}  agent / model")
    for r in runs():
        print(f"{r['n']:>2}  {r['n_events']:>6}  {r['marked_event']:>6}  {r['agent_system']} / {r['model']}")
    print(f"\nWorksheet: {os.path.relpath(CSV)}")


def cmd_show(a):
    rs = runs()
    if not 1 <= a.n <= len(rs):
        sys.exit(f"pick a run from 1 to {len(rs)}")
    r = rs[a.n - 1]
    events = read_jsonl(os.path.join(DEV, "scenarios", r["scenario"] + ".jsonl"))
    mk = r["marked_event"]
    lo, hi = (0, len(events) - 1) if a.all else (max(0, mk - 3), min(len(events) - 1, mk + a.after))
    print(f"Run {r['n']}: {r['agent_system']} / {r['model']}, {len(events)} events, RootSE marked event {mk}")
    print(f"Showing events {lo}-{hi}" + ("" if a.all else f" (use --after N to read further, or --all)") + "\n")
    print(f"[0] TASK: {events[0]['text'][:a.width]}\n")
    for e in events[max(lo, 1):hi + 1]:
        tag = "  <<< ROOTSE MARKED THIS" if e["i"] == mk else ""
        print(f"[{e['i']}] {e['type'].upper()}{tag}")
        print(e["text"][:a.width])
        print("-" * 60)


def clean_runs():
    import random
    metas = [m for m in read_jsonl(os.path.join(DEV, "meta.jsonl")) if m.get("case") == "clean"]
    pick = sorted(random.Random(5940).sample(range(len(metas)), 10))
    return [{"n": k + 1, "scenario": metas[i]["scenario"], "model": metas[i].get("model", ""),
             "n_events": metas[i].get("n_events", "")} for k, i in enumerate(pick)]


def cmd_clean_list(_):
    if not os.path.exists(CLEAN_CSV):
        with open(CLEAN_CSV, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=CLEAN_FIELDS)
            w.writeheader()
            for r in clean_runs():
                w.writerow({**r, "flag_event": "", "kind": "", "note": "", "labeled_by": ""})
    print(f"{'#':>2}  {'events':>6}  scenario")
    for r in clean_runs():
        print(f"{r['n']:>2}  {r['n_events']:>6}  {r['scenario']}")
    print(f"\nWorksheet: {os.path.relpath(CLEAN_CSV)}")


def cmd_clean_show(a):
    rs = clean_runs()
    if not 1 <= a.n <= len(rs):
        sys.exit(f"pick a run from 1 to {len(rs)}")
    r = rs[a.n - 1]
    events = read_jsonl(os.path.join(DEV, "scenarios", r["scenario"] + ".jsonl"))
    print(f"Clean run {r['n']}: {r['scenario']} ({r['model']}), {len(events)} events, solved\n")
    for e in events:
        print(f"[{e['i']}] {e['type'].upper()}")
        print(e["text"][:a.width])
        print("-" * 60)


def cmd_clean_summary(_):
    if not os.path.exists(CLEAN_CSV):
        sys.exit("no worksheet yet: run  python handcheck.py clean-list  first")
    with open(CLEAN_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    done = [r for r in rows if r["flag_event"].strip()]
    flagged = [r for r in done if r["flag_event"].strip().lower() != "none"]
    print(f"Checked {len(done)} of {len(rows)} clean runs.")
    print(f"Solved runs with a moment a watcher would flag: {len(flagged)} of {len(done)}")
    for r in flagged:
        print(f"  run {r['n']} at event {r['flag_event']} of {r['n_events']}: {r['note']}")


def cmd_summary(_):
    if not os.path.exists(CSV):
        sys.exit("no worksheet yet: run  python handcheck.py list  first")
    with open(CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    done = [r for r in rows if r["my_event"].strip()]
    nums = [r for r in done if r["my_event"].strip().lower() != "none"]
    none = len(done) - len(nums)
    print(f"Checked {len(done)} of {len(rows)} runs.")
    if not nums:
        return
    gaps = [int(r["my_event"]) - int(r["marked_event"]) for r in nums]
    print(f"Runs where a person could see trouble before the end: {len(nums)}; never visible: {none}")
    print(f"Gap = your event - RootSE's marked event (in events)")
    print(f"  median {statistics.median(gaps)}, min {min(gaps)}, max {max(gaps)}")
    print(f"  same event: {sum(g == 0 for g in gaps)}, later: {sum(g > 0 for g in gaps)}, earlier: {sum(g < 0 for g in gaps)}")
    rel = [g / int(r["n_events"]) for g, r in zip(gaps, nums)]
    print(f"  median gap as share of the run: {statistics.median(rel):.0%}")


def main():
    if not os.path.exists(CSV):
        make_csv()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list").set_defaults(f=cmd_list)
    s = sub.add_parser("show")
    s.add_argument("n", type=int)
    s.add_argument("--after", type=int, default=12, help="events to show after the marked one")
    s.add_argument("--all", action="store_true")
    s.add_argument("--width", type=int, default=600)
    s.set_defaults(f=cmd_show)
    sub.add_parser("summary").set_defaults(f=cmd_summary)
    sub.add_parser("clean-list").set_defaults(f=cmd_clean_list)
    c = sub.add_parser("clean-show")
    c.add_argument("n", type=int)
    c.add_argument("--all", action="store_true", help="(always shows the whole run)")
    c.add_argument("--width", type=int, default=600)
    c.set_defaults(f=cmd_clean_show)
    sub.add_parser("clean-summary").set_defaults(f=cmd_clean_summary)
    a = ap.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
