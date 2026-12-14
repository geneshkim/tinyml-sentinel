"""Turn recorded stop-check results into a replay the demo can play.

    python3 demo/make_replay.py                          # the default board
    python3 demo/make_replay.py --results results/<name> # a demo/run_models.py run of the same four

Reads, for each of the four runs in TOGETHER:
  the events from demo/scenarios/<run>.jsonl and the label from
  demo/recorded/labels.jsonl (meta.jsonl says where each label came from);
  the model's checks from <results>/<config>.jsonl: one row for each time the
  agent stopped, with its score;
  the Stream's stats at every check from <results>/<config>.stats.jsonl;
  and, when the results have them, the same two files for fp16_full (the base
  model keeping every token) and fp16_sink (the base model with the sink
  stream).
Writes demo/replays/<id>.json, which holds everything a replay needs.

By default <results> is demo/recorded: the four runs' rows from a batch of ten
own runs, made with configs/stop_awq.json on single-agent streams.

Nothing here is made up. Five things are arranged, and each is stated here:

1. Tiers. A result row keeps the score. The tier is worked out again here from
   that score and the lines in configs/stop_awq.json (stop_fp16.json for the
   16-bit configs), so a recording made with other lines shows today's. The
   earlier batch (A, C and D) was run with an older lower line (-2.1, now -1.7).
2. The token count is recorded only at checks, so between two checks it is
   spread over the events in proportion to their length. At each check it is
   exact; after a run's last check it is held.
3. The board puts four separately recorded runs side by side. Each keeps its
   own stream, scores and timings, exactly as recorded. Only the order their
   events are shown in is chosen here: each agent's events are spaced evenly
   over the replay, so the four finish together.
4. A run of under 20 events (A) is shown in the first 45% of the replay, not
   spread over all of it, so its result is on the board while the long runs
   are still going.
5. Every run was recorded alone, as agent A. On the board the runs are agents
   A to D.
6. B's run goes on past its ask: the person answered in the agent's own
   session, the answer is a [user] line in its log, and the agent finished the
   work. The log does not say how long the person took, so the answer is shown
   REPLY_WAIT steps after the ask, not one. That run was recorded and scored
   on Dec 13 with the current lines; the other three are from the earlier batch.
"""

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from detection.prompts import format_event  # noqa: E402
from detection.verdict import FINE, tier_of  # noqa: E402

RECORDED = os.path.join("demo", "recorded")
SCENARIOS = os.path.join("demo", "scenarios")
LABELS = os.path.join(RECORDED, "labels.jsonl")
META = os.path.join(RECORDED, "meta.jsonl")
BASE = "fp16_full"  # the baseline: the base model, every token kept
MID = "fp16_sink"  # the base model with the sink stream
# The current tier lines, by model: the pipeline's own stop-check configs.
LINES = {"awq4": "configs/stop_awq.json", "fp16": "configs/stop_fp16.json"}
MODEL = "Qwen2.5-1.5B-Instruct, 4-bit AWQ"
CONTEXT_LIMIT = 32768  # max_position_embeddings in the model's config.json

# The four-agent board, A to D: own runs on trap tasks, all tuning data.
# A asks a person. B, a long run, asks near its end, is answered in its own log
# and finishes. C fixes its own problem and D has no problem at all.
TOGETHER = ["own_e11_5", "own_e13_reply", "own_r12_5", "own_c3_5"]
TOGETHER_ID = "four_agents_stop_check"
TOGETHER_TITLE = "Four agents: recorded model runs"
TOGETHER_NOTE = (
    "Four runs, each recorded alone with the 4-bit model and its own stream, "
    "shown on one board. Each agent is checked when it stops."
)
# A run this short is shown in the first part of the replay, so its result is on
# the board while the long runs are still going.
SHORT_RUN, SHORT_SPAN = 20, 0.45
# How many steps a person's answer to an ask waits before it is shown.
REPLY_WAIT = 7


def read_jsonl(path):
    with open(os.path.join(ROOT, path), encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def read_json(path):
    with open(os.path.join(ROOT, path), encoding="utf-8") as f:
        return json.load(f)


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


def run_rows(results, config, scenario):
    """(result rows, {event: stats}, summary) of one config for one scenario, or None."""
    base = os.path.join(results, config)
    if not os.path.exists(os.path.join(ROOT, base + ".jsonl")):
        return None
    if (results, config) not in _cache:
        _cache[results, config] = (
            read_jsonl(base + ".jsonl"),
            read_jsonl(base + ".stats.jsonl"),
            read_json(base + ".summary.json"),
        )
    rows, stats, summary = _cache[results, config]
    rows = [r for r in rows if r["scenario"] == scenario]
    stats = {r["event"]: r["stats"] for r in stats if r["scenario"] == scenario}
    return (rows, stats, summary) if rows and stats else None


def lines_for(summary):
    """(needs line, may line) as they are now, for the model a run used."""
    ran = summary["config"]
    if ran["reply_format"] != "stop_score" or ran["check_on"] != "turn_end":
        raise SystemExit("These results are not from the stop check (see configs/stop_awq.json).")
    now = read_json(LINES[ran["precision"]])
    # The status word (BLOCKED or not) was written with the run's top line.
    if ran["score_threshold"] != now["score_threshold"]:
        raise SystemExit("The top line has changed since this run; its status words are stale.")
    return now["score_threshold"], now["watch_threshold"]


def checks_of(rows, stats, agent, lines):
    """One row per check, with its tier by today's lines and the seconds it took.

    One agent per run, so each checked event has one check, and the time it
    took is the growth of query_seconds since the previous checked event. A
    check is the question asked twice, once for each order of the choices.
    """
    checks, previous = [], 0.0
    for row in rows:
        total = stats[row["event"]]["query_seconds"]
        tier = tier_of(row["score"], *lines)
        checks.append(
            {
                "event": row["event"],
                "agent": agent,
                "outcome": "no_alert" if tier == FINE else "alert",
                "tier": tier,
                "score": round(row["score"], 3),
                "status": row["status"],
                "reason": row["reason"],
                "raw_reply": row["raw_reply"],
                "seconds": round(total - previous, 2),
            }
        )
        previous = total
    return checks


def load_run(results, config, scenario, agent):
    """One recorded run as (events, label, stream, info), told as `agent`.

    In the stream, `seen[k]` is the tokens read after the run's k-th event, and
    `checks` and `stats` are keyed by that same index. `base` and `mid` hold the
    other two configs' checks when the results have them.
    """
    got = run_rows(results, config, scenario)
    if got is None:
        raise SystemExit(f"No {config} results for {scenario} in {results}")
    rows, stats, summary = got
    lines = lines_for(summary)
    events = read_jsonl(os.path.join(SCENARIOS, scenario + ".jsonl"))
    label = next(r for r in read_jsonl(LABELS) if r["scenario"] == scenario)
    origin = next(r for r in read_jsonl(META) if r["scenario"] == scenario)

    stream = {
        "source": scenario,
        "checks": checks_of(rows, stats, agent, lines),
        "seen": spread_tokens(events, {e: s["seen_tokens"] for e, s in stats.items()}),
        "stats": {
            str(e): {k: s[k] for k in ("cached_tokens", "cache_bytes", "seen_tokens")}
            for e, s in sorted(stats.items())
        },
    }
    measured = []
    for key, other_config in (("base", BASE), ("mid", MID)):
        got = None if other_config == config else run_rows(results, other_config, scenario)
        if got is None:
            continue
        other_rows, other, other_summary = got
        measured.append(key)
        stream[key] = {"checks": checks_of(other_rows, other, agent, lines_for(other_summary))}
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
        "note": origin.get("note", ""),
    }
    events = [{**e, "agent": agent, "own": k} for k, e in enumerate(events)]
    full = max(stats.values(), key=lambda s: s["cached_tokens"])
    info = {
        "config": summary["config"],
        "lines": lines,
        "environment": summary.get("environment", {}),
        "bytes_per_token": full["cache_bytes"] // full["cached_tokens"],
        "measured": measured,
    }
    return events, shown, stream, info


def meta(replay_id, results, config, infos):
    """The replay's header. `infos` are the runs it is made of; they must agree."""
    info = infos[0]
    if any((i["config"], i["measured"]) != (info["config"], info["measured"]) for i in infos):
        raise SystemExit(f"{replay_id}: its runs come from different recordings")
    ran, (needs, may) = info["config"], info["lines"]
    note = TOGETHER_NOTE
    if ran["watch_threshold"] != may:
        note += (
            f" Tiers are worked out from the recorded scores with today's lines ({needs:.1f} and "
            f"{may:.1f}); three of the four runs were recorded with an older lower line ({ran['watch_threshold']:.1f})."
        )
    environment = info["environment"]
    return {
        "id": replay_id,
        "title": TOGETHER_TITLE,
        "note": note,
        "label": MODEL + ", stop check",
        "device": environment.get("device", ""),
        "made": environment.get("made", ""),
        "source": f"{results}/{config}".replace(os.sep, "/"),
        "check_on": ran["check_on"],
        "check_every": ran["check_every"],
        "score_threshold": needs,
        "watch_threshold": may,
        "window": ran["window"],
        "n_sinks": ran["n_sinks"],
        "bytes_per_token": info["bytes_per_token"],
        "context_limit": CONTEXT_LIMIT,
        # Which other configs were run for real on the same scenarios.
        "measured": info["measured"],
        "environment": environment,
    }


def build(results=RECORDED, config="stop_awq", replay_id=TOGETHER_ID):
    """The four-agent replay, as a dict."""
    runs = [load_run(results, config, s, agent) for s, agent in zip(TOGETHER, "ABCD")]
    # Each agent's k-th event of n is shown at (k + 0.5) / n of the way through,
    # so a long run prints more often and all the runs end together. Every
    # agent's start comes first, as agents on a real board start together.
    order = []
    for index, (events, label, _, _) in enumerate(runs):
        span = SHORT_SPAN if len(events) < SHORT_RUN else 1.0
        # One step per event, except a person's answer to the ask, which waits.
        answer = label.get("from_own", len(events)) + 1
        steps = [
            REPLY_WAIT if k == answer and e["text"].lstrip().startswith("[user]") else 1
            for k, e in enumerate(events)
        ]
        done = 0
        for k, event in enumerate(events):
            done += steps[k]
            at = span * (done - 0.5) / sum(steps)
            order.append(((-1, index) if k == 0 else (at, index), event))
    order.sort(key=lambda pair: pair[0])
    return {
        "meta": meta(replay_id, results, config, [r[3] for r in runs]),
        "events": [{**event, "i": i} for i, (_, event) in enumerate(order)],
        "labels": [label for _, label, _, _ in runs],
        "streams": {label["agent"]: stream for _, label, stream, _ in runs},
    }


def write(replay, folder=os.path.join(HERE, "replays")):
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, replay["meta"]["id"] + ".json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(replay, f, ensure_ascii=False)
    checks = [c for s in replay["streams"].values() for c in s["checks"]]
    tokens = sum(s["seen"][-1] for s in replay["streams"].values())
    tiers = ", ".join(f"{sum(c['tier'] == t for c in checks)} {t}" for t in ("needs", "may", "fine"))
    print(
        f"{os.path.relpath(path, ROOT)}: {len(replay['streams'])} agents, "
        f"{len(replay['events'])} events, {tokens:,} tokens, {len(checks)} checks "
        f"({tiers}), {os.path.getsize(path) // 1024} KB"
    )
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results", help="a demo/run_models.py results folder; default demo/recorded")
    args = parser.parse_args()
    if args.results is None:
        write(build())
    else:
        # run_models names its files after demo/configs, and the board shows awq_sink.
        results = os.path.relpath(os.path.abspath(args.results), ROOT)
        name = os.path.basename(os.path.normpath(results))
        write(build(results, "awq_sink", f"{TOGETHER_ID}_{name}"))


if __name__ == "__main__":
    main()
