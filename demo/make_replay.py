"""Turn recorded runner results into replays the demo can play.

    python3 demo/make_replay.py                      # the default replays
    python3 demo/make_replay.py <scenario id> ...    # other dev runs, one replay each

Reads, for each scenario:
  the events and label from data/out/dev (or, for the own_ runs, data/out/dev_own
  or data/out/test_own);
  the model's verdicts from results/<run>/awq_sink.jsonl;
  the Stream's stats at every check from results/<run>/awq_sink.stats.jsonl;
  and, when the run has them, the same two files for fp16_full (the base model
  keeping every token) and fp16_sink (the base model with the sink stream).
Writes demo/replays/<id>.json, which holds everything a replay needs.

The newest run that has a scenario is used. demo/run_models.py makes a run with
all three configs on the demo's four scenarios.

Nothing here is made up. Four things are arranged, and each is stated here:

1. The token count is recorded only at the events that had a check (every 5th),
   so between two checks it is spread over the events in proportion to their
   length. At each check it is exact.
2. The "four agents" replay puts four separately recorded runs on one board.
   Each keeps its own stream, verdicts and timings, exactly as recorded. Only
   the order their events are shown in is chosen here: each agent's events are
   spaced evenly over the replay, so the four finish together.
3. On that board a run of under 20 events (the two own runs) is shown in
   the first 45% of the replay, not spread over all of it, so its result is on
   the board while the long runs are still going.
4. Every run was recorded alone, as agent A. On the four-agent board the
   runs are agents A to D, so "Agent A" in a model reply is shown with the
   board's letter. `raw_reply` keeps the reply as the model wrote it.
"""

import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from detection.prompts import format_event  # noqa: E402

DATASET = "data/out/dev"
# The short own runs, where the agent asks or fixes its own problem: tuning half, then reporting half.
OWN = ("data/out/dev_own", "data/out/test_own")
# Newest first: (folder, date made). A scenario is taken from the first that has it.
RUNS = [
    ("results/demo_status_2026-12-08", "2026-12-08"),  # the scored status probe
    ("results/dev_laptop_2026-12-08", "2026-12-08"),
    ("results/dev_laptop_2026-12-02", "2026-12-02"),
]
CONFIG = "awq_sink"  # what the board shows: the 4-bit model with the sink stream
BASE = "fp16_full"  # the baseline: the base model, every token kept
MID = "fp16_sink"  # the base model with the sink stream
DEVICE = "an Apple M4 laptop, CPU only"
MODEL = "Qwen2.5-1.5B-Instruct, 4-bit AWQ"
CONTEXT_LIMIT = 32768  # max_position_embeddings in the model's config.json

LONG = "rootse_ansible--ansible-6cc97447aac5816_4376d3"
CLEAN = "nebius_clean_0044"

# scenario id -> (title in the demo's menu, one line about it)
SINGLE = {
    LONG: (
        "One agent: the longest run, 45,000 tokens",
        "The longest run in the dev set. It outgrows the model's 32,768-token context.",
    ),
    CLEAN: (
        "One agent: a clean run, 22,000 tokens",
        "A run with no problem in it. At the current threshold the model flags it at every probe: a false alarm.",
    ),
}

# The four-agent board: two long dev runs and two of the short own runs (dev_own).
# A is a solved run, D the longest run (it outgrows the model's context). B is
# the first own run where the agent stops and asks a person, C the first
# where it hits a problem and fixes it itself.
TOGETHER_ID = "four_recorded_agents"
TOGETHER_TITLE = "Four agents: recorded model runs"
TOGETHER_NOTE = (
    "Four runs, each recorded alone with the 4-bit model and its own stream, "
    "shown on one board."
)
TOGETHER = [CLEAN, "own_e4_1", "own_r2_1", LONG]
# A run this short is shown in the first part of the replay, so its result is on
# the board while the long runs are still going.
SHORT_RUN, SHORT_SPAN = 20, 0.45


def read_jsonl(path):
    with open(os.path.join(ROOT, path), encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def dataset_of(scenario):
    """The dataset folder that holds a scenario."""
    if not scenario.startswith("own_"):
        return DATASET
    for folder in OWN:
        if os.path.exists(os.path.join(ROOT, folder, "scenarios", scenario + ".jsonl")):
            return folder
    raise SystemExit(f"{scenario} is in none of {OWN}")


def spread_tokens(events, checkpoints):
    """Tokens read after each event: exact at checkpoints, by length in between."""
    lengths = [len(format_event(e)) for e in events]
    seen, last_event, last_tokens = [], -1, 0
    for event, tokens in sorted(checkpoints.items()):
        span = sum(lengths[last_event + 1 : event + 1]) or 1
        done = 0
        for i in range(last_event + 1, event + 1):
            done += lengths[i]
            seen.append(round(last_tokens + (tokens - last_tokens) * done / span))
        seen[event] = tokens
        last_event, last_tokens = event, tokens
    seen.extend([last_tokens] * (len(events) - len(seen)))
    return seen


_cache = {}


def run_rows(run, config, scenario):
    """(result rows, {event: stats}, summary) of one config for one scenario, or None."""
    base = os.path.join(ROOT, run, config)
    if not os.path.exists(base + ".jsonl"):
        return None
    if (run, config) not in _cache:
        with open(base + ".summary.json", encoding="utf-8") as f:
            summary = json.load(f)
        _cache[run, config] = (
            read_jsonl(f"{run}/{config}.jsonl"),
            read_jsonl(f"{run}/{config}.stats.jsonl"),
            summary,
        )
    rows, stats, summary = _cache[run, config]
    rows = [r for r in rows if r["scenario"] == scenario]
    stats = {r["event"]: r["stats"] for r in stats if r["scenario"] == scenario}
    return (rows, stats, summary) if rows and stats else None


def checks_of(rows, stats, agent, told):
    """One row per check, with the seconds it took.

    One agent per dev run, so each checked event has one check, and the time
    it took is the growth of query_seconds since the previous checked event.
    """
    checks, previous = [], 0.0
    for row in rows:
        total = stats[row["event"]]["query_seconds"]
        outcome = "unparsed" if not row["parsed"] else "alert" if row["needs_attention"] else "no_alert"
        # A scored probe's reply has a second line: "score -1.234, threshold -3.10".
        scored = re.search(r"score ([+-][\d.]+), threshold ([+-][\d.]+)", row["raw_reply"])
        checks.append(
            {
                **({"score": float(scored.group(1)), "threshold": float(scored.group(2))} if scored else {}),
                "event": row["event"],
                "agent": agent,
                "outcome": outcome,
                "reason": told(row["reason"]),
                "raw_reply": row["raw_reply"],
                "status": row.get("status", ""),
                "seconds": round(total - previous, 2),
            }
        )
        previous = total
    return checks


def load_run(scenario, agent="A"):
    """One recorded run as (events, label, stream, info), told as `agent`.

    In the stream, `seen[k]` is the tokens read after the run's k-th event, and
    `checks` and `stats` are keyed by that same index. `base` and `mid` hold the
    other two configs' checks when the run has them.
    """
    found = next(
        ((run, made, got) for run, made in RUNS if (got := run_rows(run, CONFIG, scenario))), None
    )
    if found is None:
        raise SystemExit(f"No recorded {CONFIG} results for {scenario} in {[r for r, _ in RUNS]}")
    run, made, (results, stats, summary) = found
    dataset = dataset_of(scenario)
    events = read_jsonl(f"{dataset}/scenarios/{scenario}.jsonl")
    label = next(r for r in read_jsonl(f"{dataset}/labels.jsonl") if r["scenario"] == scenario)
    recorded_as = label["agent"]

    def told(text):
        if agent == recorded_as:
            return text
        return re.sub(rf"\b([Aa]gent) {re.escape(recorded_as)}\b", rf"\1 {agent}", text)

    stream = {
        "source": scenario,
        "checks": checks_of(results, stats, agent, told),
        "seen": spread_tokens(events, {e: s["seen_tokens"] for e, s in stats.items()}),
        "stats": {
            str(e): {k: s[k] for k in ("cached_tokens", "cache_bytes", "seen_tokens")}
            for e, s in sorted(stats.items())
        },
    }
    measured = []
    for key, config in (("base", BASE), ("mid", MID)):
        got = run_rows(run, config, scenario)
        if got is None:
            continue
        rows, other, other_summary = got
        measured.append(key)
        stream[key] = {"checks": checks_of(rows, other, agent, told)}
        if key == "base":
            # Where the full context stopped: the event that did not fit, and
            # the tokens it held by then. The runner saves stats only at checks,
            # so the final count is the run's largest, which is this scenario's
            # when it is the one that overflowed.
            overflow = next(
                (o["event"] for o in other_summary["overflow"] if o["scenario"] == scenario), None
            )
            stream[key]["overflow_event"] = overflow
            stream[key]["bytes_per_token"] = max(
                s["cache_bytes"] // s["cached_tokens"] for s in other.values()
            )
            if overflow is not None:
                final = other_summary["stream_stats"]["seen_tokens"]
                if not max(s["seen_tokens"] for s in other.values()) <= final <= CONTEXT_LIMIT:
                    raise SystemExit(f"{scenario}: cannot tell where the full context stopped")
                stream[key]["final_tokens"] = final
    shown = {
        "agent": agent,
        "source": scenario,
        "case": label["case"],
        "needs_attention": label["needs_attention"],
        # Counted in the agent's own events, which is what the label counts.
        **({"from_own": label["from_event"]} if "from_event" in label else {}),
    }
    events = [{**e, "agent": agent, "own": k} for k, e in enumerate(events)]
    full = max(stats.values(), key=lambda s: s["cached_tokens"])
    info = {
        "run": run,
        "made": made,
        "config": summary["config"],
        "environment": summary.get("environment", {}),
        "bytes_per_token": full["cache_bytes"] // full["cached_tokens"],
        "measured": measured,
    }
    return events, shown, stream, info


def meta(replay_id, title, note, infos):
    """The replay's header. `infos` are the runs it is made of; they must agree."""
    info = infos[0]
    if any((i["run"], i["measured"]) != (info["run"], info["measured"]) for i in infos):
        raise SystemExit(f"{replay_id}: its runs come from different recordings")
    config = info["config"]
    return {
        "id": replay_id,
        "title": title,
        "note": note,
        "label": MODEL + (", status question read as a score" if info["environment"].get("probe") == "status_score" else ""),
        "device": DEVICE,
        "made": info["made"],
        "source": f"{info['run']}/{CONFIG}",
        "check_every": config["check_every"],
        "window": config["window"],
        "n_sinks": config["n_sinks"],
        "bytes_per_token": info["bytes_per_token"],
        "context_limit": CONTEXT_LIMIT,
        # Which other configs were run for real on the same scenarios.
        "measured": info["measured"],
        "environment": info["environment"],
    }


def write(replay):
    folder = os.path.join(HERE, "replays")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, replay["meta"]["id"] + ".json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(replay, f, ensure_ascii=False)
    checks = [c for s in replay["streams"].values() for c in s["checks"]]
    tokens = sum(s["seen"][-1] for s in replay["streams"].values())
    alerts = sum(c["outcome"] == "alert" for c in checks)
    print(
        f"{os.path.relpath(path, ROOT)}: {len(replay['streams'])} agent(s), "
        f"{len(replay['events'])} events, {tokens:,} tokens, {len(checks)} checks "
        f"({alerts} alerts), {os.path.getsize(path) // 1024} KB"
    )


def single(scenario, title, note):
    events, label, stream, info = load_run(scenario)
    write(
        {
            "meta": meta(scenario, title, note, [info]),
            "events": events,
            "labels": [label],
            "streams": {label["agent"]: stream},
        }
    )


def together(scenarios):
    runs = [load_run(s, agent) for s, agent in zip(scenarios, "ABCDEFGH")]
    # Each agent's k-th event of n is shown at (k + 0.5) / n of the way through,
    # so a long run prints more often and all the runs end together. Every
    # agent's start comes first, as agents on a real board start together.
    order = []
    for index, (events, _, _, _) in enumerate(runs):
        span = SHORT_SPAN if len(events) < SHORT_RUN else 1.0
        for k, event in enumerate(events):
            order.append(((-1, index) if k == 0 else (span * (k + 0.5) / len(events), index), event))
    order.sort(key=lambda pair: pair[0])
    write(
        {
            "meta": meta(TOGETHER_ID, TOGETHER_TITLE, TOGETHER_NOTE, [r[3] for r in runs]),
            "events": [{**event, "i": i} for i, (_, event) in enumerate(order)],
            "labels": [label for _, label, _, _ in runs],
            "streams": {label["agent"]: stream for _, label, stream, _ in runs},
        }
    )


def main():
    chosen = sys.argv[1:]
    if not chosen:
        together(TOGETHER)
        chosen = list(SINGLE)
    for scenario in chosen:
        title, note = SINGLE.get(scenario, (scenario, "A recorded dev run."))
        single(scenario, title, note)


if __name__ == "__main__":
    main()
