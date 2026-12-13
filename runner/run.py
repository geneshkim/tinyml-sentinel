"""The runner loop (SDD 2.1, 4.2.5).

    python -m runner.run configs/default.json
    python -m runner.run configs/rule_based.json --dataset data/out/dev
    python -m runner.run configs/length_based.json --dataset data/out/dev   # length-only control
    python -m runner.run configs/default.json --fake --limit 3 --show   # dry run, no model

Writes <results_dir>/<config name>.jsonl (one line per check, SDD 3.1.3),
.summary.json, and .progress.json. A --fake run writes <config name>.fake.*
instead, so it is never mistaken for a real run. A model run also writes .stats.jsonl: the
Stream's stats() at every event that had a check, for plotting memory against
stream length (Q1). Results are written after every scenario, and a rerun
resumes after the last scenario finished.
"""

import argparse
import glob
import json
import logging
import os
import sys
import time
from collections.abc import Callable, Sequence
from typing import Any, cast

from detection.check import check
from detection.prompts import format_event, is_turn_end, prompt_fingerprint
from detection.rules import length_check, rule_check
from detection.status import StatusTable
from detection.types import Event, Stream
from detection.verdict import ALERT, UNPARSED
from runner.config import Config, load_config
from runner.errors import ContextOverflow

logger = logging.getLogger(__name__)

StreamFactory = Callable[[], Stream]


def read_jsonl(path: str) -> list[dict[str, Any]]:
    """Read a JSONL file, skipping blank lines."""
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def due_agents(
    event: Event, active: Sequence[str], check_every: int, check_on: str = "interval"
) -> list[str]:
    """Return the agents to check after `event` is fed.

    On the interval, every active agent is due, and an agent is due at its own
    finish event so a closing claim is checked at once. With check_on
    "turn_end", only the agent that has just stopped is due.
    """
    if check_on == "turn_end":
        return [event["agent"]] if is_turn_end(event) else []
    due: list[str] = []
    if event["i"] > 0 and event["i"] % check_every == 0:
        due.extend(active)
    if event["type"] == "finish" and event["agent"] not in due:
        due.append(event["agent"])
    return due


def run_scenario(
    scenario_id: str,
    events: Sequence[Event],
    config: Config,
    stream: Stream | None = None,
) -> tuple[list[dict[str, Any]], StatusTable, int | None, list[dict[str, Any]]]:
    """Feed one scenario and check as scheduled.

    Args:
        scenario_id: Written to each result row.
        events: The scenario's events, in stream order.
        config: The experiment settings.
        stream: A fresh Stream. Needed only when config.detector is "model".

    Returns:
        (rows, status, overflow_event, trace). rows has one result row per
        check (SDD 3.1.3). overflow_event is the index of the event that did
        not fit in full mode, or None. trace has the stream's stats() at each
        event that had a check; it is empty without a stream.
    """
    rows: list[dict[str, Any]] = []
    trace: list[dict[str, Any]] = []
    tasks: dict[str, str] = {}
    active: list[str] = []
    seen: list[Event] = []
    status = StatusTable(sticky=config.sticky_flags)
    for event in events:
        agent = event["agent"]
        if stream is not None:
            try:
                stream.feed(format_event(event))
            except ContextOverflow:
                # Full mode ran out of context. The checks so far are kept and
                # the rest of the scenario is not run; one long run must not
                # end the whole experiment.
                return rows, status, event["i"], trace
        seen.append(event)
        if event["type"] == "start":
            tasks[agent] = event["text"]
            active.append(agent)

        # Checks come after the event is fed, so each one sees it. Every due
        # agent gets its own question about the same shared log.
        due = due_agents(event, active, config.check_every, config.check_on)
        for checked in due:
            if config.detector == "rule":
                verdict = rule_check(seen, checked)
            elif config.detector == "length":
                verdict = length_check(seen, checked, config.length_threshold)
            elif stream is None:
                raise ValueError('detector "model" needs a stream')
            else:
                verdict = check(
                    stream,
                    checked,
                    tasks.get(checked, ""),
                    config.max_new_tokens,
                    config.retry_unparsed,
                    config.reply_format,
                    config.with_context,
                    config.score_threshold,
                    # Only an agent's own event makes it due at a turn end, so
                    # this event is its latest message.
                    event["text"] if checked == agent else "",
                    config.watch_threshold,
                )
            status.update(checked, verdict, event["i"])
            parsed = verdict.outcome != UNPARSED
            rows.append(
                {
                    "scenario": scenario_id,
                    "event": event["i"],
                    "agent": checked,
                    "needs_attention": (verdict.outcome == ALERT) if parsed else None,
                    "reason": verdict.reason,
                    "parsed": parsed,
                    "raw_reply": verdict.raw_reply,
                    "status": verdict.status,
                    "tier": verdict.tier,
                    "score": verdict.score,
                }
            )

        # One stats sample per checked event: enough to plot memory against
        # stream length without a row for every event.
        if due and stream is not None:
            trace.append(
                {"scenario": scenario_id, "event": event["i"], "stats": stream.stats()}
            )
        if event["type"] == "finish" and agent in active:
            active.remove(agent)
    return rows, status, None, trace


def default_stream_factory(config: Config) -> StreamFactory:
    """Load the model once and return a function that makes a fresh Stream per scenario."""
    try:
        from quantization import load_model  # SDD 3.3.1
        from streaming import Stream as RealStream  # SDD 3.3.2
    except ImportError as error:
        raise SystemExit(
            f"Cannot import the Stream ({error}). Until Streaming is merged, "
            "use --fake or a config with detector=rule or detector=length."
        ) from error
    model, tokenizer = load_model(config)
    return lambda: RealStream(model, tokenizer, config)


def _write_json(path: str, value: Any) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(value, f, indent=2)
    os.replace(tmp, path)


def _append_jsonl(path: str, rows: Sequence[dict[str, Any]]) -> None:
    with open(path, "a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _keep_finished(path: str, done: Sequence[str]) -> None:
    """Rewrite a JSONL file with only the rows of finished scenarios.

    A crash while a scenario's rows are being appended can leave part of it
    behind. The rewrite goes through a temporary file, so a crash during it
    cannot lose the finished rows.
    """
    kept = read_jsonl(path) if done and os.path.exists(path) else []
    finished = set(done)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for row in kept:
            if row["scenario"] in finished:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def _merge_stats(total: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    """Keep the largest value seen for each numeric stat (peak memory, cached tokens)."""
    for key, value in new.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            total[key] = max(total.get(key, value), value)
    return total


def run(
    config: Config,
    stream_factory: StreamFactory | None = None,
    limit: int | None = None,
    fresh: bool = False,
    show: bool = False,
    fake: bool = False,
) -> dict[str, Any]:
    """Run every scenario in config.dataset.

    Args:
        config: The experiment settings.
        stream_factory: Called with no arguments, returns a fresh Stream. Used
            only when config.detector is "model"; defaults to the real Stream.
        limit: Run only the first `limit` scenarios.
        fresh: Discard earlier results for this config instead of resuming.
        show: Log the flagged agents after each scenario.
        fake: A dry run. Its files are named ``<config name>.fake.*``, so a
            real run of the same config never resumes from them.

    Returns:
        The run summary, as written to ``<config name>.summary.json``.
    """
    base = os.path.join(config.results_dir, config.name + (".fake" if fake else ""))
    # Only a model run reads the prompts; a rule or length run is unaffected by them.
    prompts = prompt_fingerprint() if config.detector == "model" else None
    results_path, progress_path = base + ".jsonl", base + ".progress.json"
    stats_path = base + ".stats.jsonl"
    os.makedirs(config.results_dir, exist_ok=True)

    progress: dict[str, Any] = {
        "config": config.to_dict(),
        "prompts": prompts,
        "done": [],
        "overflow": [],
        "stats": {},
        "seconds": 0.0,
    }
    if not fresh and os.path.exists(progress_path):
        with open(progress_path, encoding="utf-8") as f:
            saved = json.load(f)
        if saved["config"] != progress["config"]:
            raise SystemExit(
                f"{progress_path} was written with different settings. "
                "Rerun with --fresh to discard those results."
            )
        if saved.get("prompts") != prompts:
            raise SystemExit(
                f"{progress_path} was written with different prompt wording "
                f"({saved.get('prompts')}, now {prompts}). "
                "Rerun with --fresh to discard those results."
            )
        progress = saved
    _keep_finished(results_path, progress["done"])
    if config.detector == "model":
        _keep_finished(stats_path, progress["done"])

    paths = sorted(glob.glob(os.path.join(config.dataset, "scenarios", "*.jsonl")))
    if not paths:
        raise SystemExit(
            f"No scenario files in {os.path.join(config.dataset, 'scenarios')}"
        )
    if limit:
        paths = paths[:limit]
    if config.detector != "model":
        stream_factory = None
    elif stream_factory is None:
        stream_factory = default_stream_factory(config)

    for path in paths:
        scenario_id = os.path.splitext(os.path.basename(path))[0]
        if scenario_id in progress["done"]:
            continue
        started = time.time()
        stream = stream_factory() if stream_factory else None
        events = cast("list[Event]", read_jsonl(path))
        rows, status, overflow_event, trace = run_scenario(
            scenario_id, events, config, stream
        )

        _append_jsonl(results_path, rows)
        if trace:
            _append_jsonl(stats_path, trace)
        if overflow_event is not None:
            progress["overflow"].append(
                {"scenario": scenario_id, "event": overflow_event}
            )
        if stream is not None:
            _merge_stats(progress["stats"], stream.stats())
        progress["done"].append(scenario_id)
        progress["seconds"] += time.time() - started
        _write_json(progress_path, progress)

        note = (
            f" (context overflow at event {overflow_event})"
            if overflow_event is not None
            else ""
        )
        logger.info("%s: %d checks%s", scenario_id, len(rows), note)
        if show:
            for agent, reason, event in status.flagged():
                logger.info("  FLAGGED %s at event %d: %s", agent, event, reason)

    rows = read_jsonl(results_path)
    unparsed = sum(1 for r in rows if not r["parsed"])
    unparsed_rate = unparsed / len(rows) if rows else None
    summary = {
        "config": config.to_dict(),
        "prompts": prompts,
        "scenarios": len(progress["done"]),
        "checks": len(rows),
        "unparsed": unparsed,
        "unparsed_rate": unparsed_rate,
        "invalid": bool(
            config.max_unparsed_rate is not None
            and unparsed_rate is not None
            and unparsed_rate > config.max_unparsed_rate
        ),
        "overflow": progress["overflow"],
        "stream_stats": progress["stats"],
        "seconds": round(progress["seconds"], 2),
    }
    _write_json(base + ".summary.json", summary)
    logger.info(
        "%d checks over %d scenarios, %d unparsed -> %s",
        len(rows),
        summary["scenarios"],
        unparsed,  # each one scores as no answer, so a high count hides misses
        results_path,
    )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Run one Sentinel experiment.")
    parser.add_argument("config")
    parser.add_argument("--dataset", help="override the config's dataset folder")
    parser.add_argument("--results-dir", help="override the config's results folder")
    parser.add_argument(
        "--awq-model", help="override the AWQ checkpoint: Hub id or local folder"
    )
    parser.add_argument("--limit", type=int, help="run only the first N scenarios")
    parser.add_argument(
        "--fresh", action="store_true", help="discard earlier results for this config"
    )
    parser.add_argument(
        "--fake",
        action="store_true",
        help="dry run with a fake Stream that always answers OK",
    )
    parser.add_argument(
        "--show", action="store_true", help="print flagged agents after each scenario"
    )
    args = parser.parse_args(argv)

    # Progress goes to stdout so that `| tail -1` in a notebook cell shows it.
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    config = load_config(
        args.config,
        dataset=args.dataset,
        results_dir=args.results_dir,
        awq_model=args.awq_model,
    )
    factory: StreamFactory | None = None
    if args.fake and config.detector != "model":
        parser.error(f"--fake stands in for the model; detector={config.detector} has none")
    if args.fake:
        from runner.fake_stream import FakeStream

        factory = FakeStream
    run(
        config,
        stream_factory=factory,
        limit=args.limit,
        fresh=args.fresh,
        show=args.show,
        fake=args.fake,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
