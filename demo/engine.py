"""The demo engine: the runner loop (runner.run.run_scenario), one event at a time.

It feeds a scenario at a readable pace, checks agents on the runner's schedule
(runner.run.due_agents), and keeps a status board that a web page can poll. A
person can type a line as any agent, which is fed like any other event and
checked at once, and can clear a flag ("Got it").

The board has three tiers (detection.verdict): needs attention, may need
attention, and fine. A check that carries a tier is made when an agent stops,
so its flag means the agent is waiting on a person. That flag stays up while
the agent is silent and comes down in three ways: the agent sends anything
more (an agent that carries on is not blocked), a person sends it a message (a
[user] line, which is logged under the agent, in the script or typed on the
page), or a person presses "Got it". Its closing finish line does not count.
A flag from a check without a tier (the keyword rules) stays until it is
cleared by hand.

Three brains decide whether an agent needs a person:
  RulesBrain   detection.rules.rule_check: keywords, no model.
  ModelBrain   detection.check.check through a Stream: the real pipeline.
  ReplayBrain  the verdicts and cache sizes of a recorded model run, replayed.

A Show is one thing the demo can play: a scenario with the brain that judges it.
"""

import collections
import json
import os
import re
import threading
import time
from dataclasses import dataclass, field, replace
from typing import Any

from detection.check import check
from detection.prompts import format_event, is_turn_end, quote_tail
from detection.rules import RECENT_EVENTS, rule_check
from detection.verdict import ALERT, FINE, NEEDS, UNPARSED, Verdict
from runner.run import due_agents

MAX_INJECT_CHARS = 2000


class RulesBrain:
    """The keyword baseline. Reads the agent's last few output events."""

    key = "rules"
    label = "Keyword rules"
    detail = (
        f"No model. Flags an agent when one of its last {RECENT_EVENTS} outputs "
        "contains a keyword such as 'error' or 'waiting for'."
    )
    can_inject = True

    def load(self) -> None:
        pass

    def reset(self) -> None:
        pass

    def feed(self, event: dict[str, Any], text: str) -> None:
        pass

    def check(self, seen: list[dict[str, Any]], agent: str, task: str, event: dict[str, Any]) -> Verdict:
        verdict = rule_check(seen, agent)
        if verdict.outcome != ALERT:
            return verdict
        # The verdict is rule_check's. For the board, quote the line that matched.
        match = re.fullmatch(r"Keyword '(.+)' in event (\d+)\.", verdict.reason)
        if not match:
            return verdict
        keyword, index = match.group(1), int(match.group(2))
        text = next((e["text"] for e in seen if e["i"] == index), "")
        line = next((l.strip() for l in text.splitlines() if keyword in l.lower()), "")
        if len(line) > 90:
            line = line[:89].rstrip() + "…"
        return replace(verdict, reason=f"Keyword '{keyword}': {line}")

    def stats(self) -> dict[str, Any]:
        return {}


class ModelBrain:
    """The real pipeline: a Stream holding the log, probed with detection.check."""

    key = "model"
    can_inject = True

    def __init__(
        self,
        stream_factory: Any,
        label: str,
        detail: str,
        config: Any,
        loader: Any = None,
    ) -> None:
        """`config` is a runner Config: it says how to ask, as it does for the runner."""
        self._factory = stream_factory
        self._loader = loader
        self.label = label
        self.detail = detail
        self.config = config
        self.stream: Any = None

    def load(self) -> None:
        """Load the model once. `loader` returns the stream factory."""
        if self._factory is None:
            self._factory = self._loader()

    def reset(self) -> None:
        self.stream = self._factory()

    def feed(self, event: dict[str, Any], text: str) -> None:
        self.stream.feed(text)

    def check(self, seen: list[dict[str, Any]], agent: str, task: str, event: dict[str, Any]) -> Verdict:
        # The same call as runner.run.run_scenario makes.
        config = self.config
        return check(
            self.stream,
            agent,
            task,
            config.max_new_tokens,
            config.retry_unparsed,
            config.reply_format,
            config.with_context,
            config.score_threshold,
            # At a turn end only the agent that stopped is checked, so this
            # event is its latest message.
            event["text"] if agent == event["agent"] else "",
            config.watch_threshold,
        )

    def stats(self) -> dict[str, Any]:
        return dict(self.stream.stats()) if self.stream is not None else {}


class ReplayBrain:
    """Replays recorded model runs. It cannot judge new text.

    A recording holds one or more streams. Each has the model's verdict (with
    its score and tier, in a score format) and time
    for every check, and the Stream's stats (tokens read, tokens cached, cache
    bytes) at those events. A stream named after an agent is that agent's own
    and is indexed by the agent's own events; a stream named "*" is shared by
    all agents and indexed by the event number.
    """

    key = "replay"
    can_inject = False

    def __init__(self, recording: dict[str, Any]) -> None:
        meta = recording["meta"]
        self.label = f"Replay: {meta.get('label', 'a recorded run')}"
        where = f" on {meta['device']}" if meta.get("device") else ""
        self.detail = (
            f"Recorded {meta.get('made') or 'earlier'}{where}. "
            "Verdicts, cache sizes and probe times are the model's own, played back."
        )
        self._streams = recording["streams"]
        self.n_streams = len(self._streams)
        self._checks = {
            name: {(c["event"], c["agent"]): c for c in stream["checks"]}
            for name, stream in self._streams.items()
        }
        # The same checks by the other configs, where the recording has them:
        # "base" keeps every token, "mid" is the base model with the sink stream.
        self._others = {
            key: {
                name: {(c["event"], c["agent"]): c for c in stream[key]["checks"]}
                for name, stream in self._streams.items()
                if key in stream
            }
            for key in ("base", "mid")
        }
        self._index: dict[str, int] = {}
        self.other: dict[str, Any] = {}
        self._capacity = (meta.get("window") or 0) + (meta.get("n_sinks") or 0)
        self._bytes_per_token = meta.get("bytes_per_token") or 0
        self._limit = meta.get("context_limit")
        self._latest: dict[str, dict[str, Any]] = {}
        self.recorded_seconds: float | None = None
        self.pace = 1.0  # set by the engine; a replayed probe waits a little less

    def load(self) -> None:
        pass

    def reset(self) -> None:
        self._latest = {}
        self._index = {}

    def _base_full(self, name: str, index: int) -> bool:
        """Whether the full-context run had stopped by this event of the stream."""
        stopped = self._streams[name].get("base", {}).get("overflow_event")
        return stopped is not None and index >= stopped

    def _where(self, event: dict[str, Any], agent: str) -> tuple[str, int]:
        """The stream that holds `agent`, and this event's index in it."""
        if agent in self._streams:
            return agent, event.get("own", event["i"])
        # A shared stream is indexed by the recorded event number, which a
        # person's reply typed during the replay must not shift.
        return "*", event.get("script", event["i"])

    def feed(self, event: dict[str, Any], text: str) -> None:
        name, index = self._where(event, event["agent"])
        stream = self._streams.get(name)
        if stream is None:
            return
        self._index[name] = index
        measured = stream.get("stats", {}).get(str(index))
        seen = stream.get("seen", [])
        if measured is not None:
            self._latest[name] = dict(measured)
        elif index < len(seen) and self._capacity:
            # Between checks the cache size follows from the policy: everything
            # read so far, up to the sinks plus the window.
            cached = min(seen[index], self._capacity)
            self._latest[name] = {
                "seen_tokens": seen[index],
                "cached_tokens": cached,
                "cache_bytes": cached * self._bytes_per_token,
            }

    def due(self, event: dict[str, Any], active: list[str], check_every: int) -> list[str]:
        """The agents the recording has a check for at this event."""
        agents = dict.fromkeys([*active, event["agent"]])
        return [a for a in agents if self._row(event, a) is not None]

    def _row(self, event: dict[str, Any], agent: str) -> dict[str, Any] | None:
        name, index = self._where(event, agent)
        if name == agent and event["agent"] != agent:
            return None  # an agent's own stream is checked only at its own events
        return self._checks.get(name, {}).get((index, agent))

    def check(self, seen: list[dict[str, Any]], agent: str, task: str, event: dict[str, Any]) -> Verdict:
        row = self._row(event, agent)
        if row is None:
            self.recorded_seconds = None
            return Verdict(UNPARSED, "No recorded check for this point.")
        self.recorded_seconds = row.get("seconds")
        name, index = self._where(event, agent)
        self.other = {}
        for key, checks in self._others.items():
            if name not in checks:
                continue
            same = checks[name].get((index, agent))
            if same is not None:
                self.other[key] = {
                    "outcome": same["outcome"],
                    "seconds": same["seconds"],
                    "tier": same.get("tier", ""),
                    "score": same.get("score"),
                }
            elif key == "base" and self._base_full(name, index):
                self.other[key] = {"full": True}
        time.sleep(min(0.6 * self.pace, row.get("seconds") or 0.0))
        return Verdict(
            row["outcome"],
            row.get("reason", ""),
            row.get("raw_reply", ""),
            row.get("status", ""),
            row.get("tier", ""),
            row.get("score"),
        )

    def stats(self) -> dict[str, Any]:
        """Totals over the streams, and each stream's own numbers."""
        if not self._latest:
            return {}
        total = {
            key: sum(s.get(key, 0) for s in self._latest.values())
            for key in ("seen_tokens", "cached_tokens", "cache_bytes")
        }
        total["streams"] = {name: dict(s) for name, s in self._latest.items()}
        # Where the full-context run was measured, what it held: all it had
        # read, up to the point it stopped.
        for name, numbers in total["streams"].items():
            base = self._streams[name].get("base")
            if base is None:
                continue
            full = self._base_full(name, self._index.get(name, 0))
            numbers["full"] = full
            numbers["kept_tokens"] = base["final_tokens"] if full else numbers["seen_tokens"]
        return total


@dataclass
class Show:
    """A scenario and the brain that judges it."""

    id: str
    title: str
    note: str
    events: list[dict[str, Any]]
    labels: list[dict[str, Any]]
    brain: Any
    check_every: int = 5
    check_on: str = "interval"  # or "turn_end": only the agent that has just stopped
    score_threshold: float | None = None  # score formats: needs attention above this
    watch_threshold: float | None = None  # score formats: may need attention above this
    window: int | None = None
    n_sinks: int | None = None
    context_limit: int | None = None  # where a model that keeps everything must stop
    bytes_per_token: int | None = None  # cache bytes per cached token, if known
    total_tokens: int | None = None  # tokens in the whole scenario, if known
    total_kept: int | None = None  # of those, what a model that drops nothing ends up holding
    measured: list[str] = field(default_factory=list)  # other configs run for real: base, mid
    environment: dict[str, Any] = field(default_factory=dict)  # where the recording was made
    record_meta: dict[str, Any] = field(default_factory=dict)

    def public(self) -> dict[str, Any]:
        return {"id": self.id, "title": self.title, "note": self.note, "brain": self.brain.label}


class Engine:
    """Runs one scenario in a background thread and holds what the page shows."""

    def __init__(self, shows: list[Show], pace: float = 1.5, record_dir: str | None = None) -> None:
        self._shows = {show.id: show for show in shows}
        self._record_dir = record_dir
        self._cv = threading.Condition()
        self._pace = pace
        self._status = "loading"
        self._error = ""
        # Starts from the clock so a page left open notices a restarted server.
        self._run = int(time.time())
        self._closing = False
        self._reset_wanted = False
        self._next_show: str | None = None
        self._injections: collections.deque[dict[str, str]] = collections.deque()
        self._saved_to = ""
        self._use(shows[0])
        self._clear()
        self._thread = threading.Thread(target=self._main, name="engine", daemon=True)
        self._thread.start()

    def _use(self, show: Show) -> None:
        self.show = show
        self.brain = show.brain
        self.check_every = show.check_every
        self._scenario = show.events
        self._labels = {row["agent"]: row for row in show.labels}

    # ---- state, always touched under self._cv -------------------------------

    def _clear(self) -> None:
        self._cursor = 0  # next scenario event
        self._n = 0  # events fed so far, also the next event's index
        self._src = -1  # index in the scenario of the latest scripted event fed
        self._next_at = 0.0
        self._seen: list[dict[str, Any]] = []
        self._tasks: dict[str, str] = {}
        self._active: list[str] = []
        self._rows: dict[str, dict[str, Any]] = {}
        self._items: list[dict[str, Any]] = []
        self._stats: dict[str, Any] = {}
        self._injected = 0
        self._record: list[dict[str, Any]] = []
        self._record_stats: dict[int, dict[str, Any]] = {}
        self._saved_to = ""

    def _add_item(self, item: dict[str, Any]) -> None:
        item["seq"] = len(self._items)
        self._items.append(item)

    # ---- commands from the web server ---------------------------------------

    def control(self, action: str, value: Any = None) -> str:
        """Apply start, pause, resume, reset or pace. Returns "" or an error."""
        with self._cv:
            if action == "pace":
                try:
                    self._pace = min(10.0, max(0.05, float(value)))
                except (TypeError, ValueError):
                    return "pace must be a number of seconds"
                self._next_at = min(self._next_at, time.monotonic() + self._pace)
            elif action in ("start", "resume"):
                if self._status in ("ready", "paused"):
                    self._status = "running"
                    self._next_at = time.monotonic() + 0.3
            elif action == "pause":
                if self._status == "running":
                    self._status = "paused"
            elif action == "reset":
                self._reset_wanted = True
            elif action == "show":
                if value not in self._shows:
                    return f"unknown show {value!r}"
                self._next_show = str(value)
                self._reset_wanted = True
            else:
                return f"unknown action {action!r}"
            self._cv.notify_all()
        return ""

    def inject(self, agent: str, text: str) -> str:
        """Queue a typed line as an output event of `agent`. Returns "" or an error."""
        text = text.strip()[:MAX_INJECT_CHARS]
        with self._cv:
            # A person's reply needs no judging, so a replay takes it too.
            if not self.brain.can_inject and not _is_reply(text):
                return "A replay cannot judge new lines. Run with the rules or the model."
            if self._status in ("loading", "error"):
                return "The engine is not ready."
            if agent not in self._tasks:
                return f"Agent {agent} has not started yet."
            if not text:
                return "Nothing to send."
            self._injections.append({"agent": agent, "text": text})
            self._cv.notify_all()
        return ""

    def ack(self, agent: str) -> str:
        """Clear an agent's flag: a person has seen it."""
        with self._cv:
            row = self._rows.get(agent)
            if row is None or not row["flagged"]:
                return f"Agent {agent} is not flagged."
            self._lower(row)
            row["acked_at"] = self._n
            self._add_item({"kind": "ack", "agent": agent, "at": self._n - 1})
        return ""

    def _needs_now(self, agent: str, row: dict[str, Any]) -> bool:
        """Whether the label says this agent needs a person by now. Called under the lock."""
        label = self._labels.get(agent)
        if label is None or not label["needs_attention"]:
            return False
        # A label counts in the agent's own events (from_own) or in the
        # scenario's events (from_event).
        if "from_own" in label:
            return bool(row["events"] > label["from_own"])
        return bool(self._src >= label.get("from_event", 0))

    @staticmethod
    def _lower(row: dict[str, Any]) -> None:
        """Take an agent's flag down."""
        row["flagged"] = row["waiting"] = False
        row["tier"] = FINE
        row["reason"] = row["quote"] = row["flag_status"] = ""

    def close(self) -> None:
        with self._cv:
            self._closing = True
            self._cv.notify_all()

    def state(self, run: int | None = None, since: int = 0) -> dict[str, Any]:
        """Return what the page needs. Items come from `since` when `run` is current."""
        with self._cv:
            first = since if run == self._run else 0
            agents = []
            for agent, row in self._rows.items():
                label = self._labels.get(agent)
                truth = None
                if label is not None:
                    truth = {
                        "case": label["case"],
                        "needs_attention": label["needs_attention"],
                        "now": self._needs_now(agent, row),
                        "note": label.get("note", ""),  # where the label came from
                    }
                agents.append({"id": agent, **row, "truth": truth})
            return {
                "run": self._run,
                "status": self._status,
                "error": self._error,
                "reset_pending": self._reset_wanted,
                "brain": {
                    "key": self.brain.key,
                    "label": self.brain.label,
                    "detail": self.brain.detail,
                    "can_inject": self.brain.can_inject,
                },
                "show": self.show.id,
                "shows": [show.public() for show in self._shows.values()],
                "note": self.show.note,
                "pace": self._pace,
                "check_every": self.check_every,
                "check_on": self.show.check_on,
                "score_threshold": self.show.score_threshold,
                "watch_threshold": self.show.watch_threshold,
                "window": self.show.window,
                "n_sinks": self.show.n_sinks,
                "context_limit": self.show.context_limit,
                "bytes_per_token": self.show.bytes_per_token,
                "total_tokens": self.show.total_tokens,
                "total_kept": self.show.total_kept,
                "n_streams": getattr(self.brain, "n_streams", 1),
                "measured": self.show.measured,
                "environment": self.show.environment,
                "cursor": self._cursor,
                "total": len(self._scenario),
                "fed": self._n,
                "agents": agents,
                "stats": self._stats,
                "saved_to": self._saved_to,
                "items": self._items[first:],
                "next_seq": len(self._items),
            }

    # ---- the engine thread --------------------------------------------------

    def _main(self) -> None:
        self._start_show()
        while True:
            with self._cv:
                job = None
                while job is None:
                    if self._closing:
                        return
                    if self._reset_wanted:
                        job = ("reset", None)
                    elif self._status in ("loading", "error"):
                        self._cv.wait()
                    elif self._injections:
                        job = ("inject", self._injections.popleft())
                    elif self._status == "running" and self._cursor < len(self._scenario):
                        wait = self._next_at - time.monotonic()
                        if wait <= 0:
                            job = ("event", self._scenario[self._cursor])
                            self._src = self._cursor
                            self._cursor += 1
                        else:
                            self._cv.wait(wait)
                    else:
                        self._cv.wait()
            if job[0] == "reset":
                with self._cv:
                    if self._next_show:
                        self._use(self._shows[self._next_show])
                        self._next_show = None
                    self._clear()
                    self._injections.clear()
                    self._reset_wanted = False
                    self._run += 1
                    self._status = "loading"
                    self._error = ""
                self._start_show()
                continue
            try:
                self._step(job[1], injected=job[0] == "inject")
            except Exception as error:
                self._fail(error)

    def _start_show(self) -> None:
        """Load the current show's brain (the model, the first time) and start fresh."""
        try:
            self.brain.load()
            self.brain.reset()
        except Exception as error:  # shown on the page; the server stays up
            self._fail(error)
            return
        with self._cv:
            self._status = "ready"

    def _fail(self, error: Exception) -> None:
        with self._cv:
            self._status = "error"
            self._error = f"{type(error).__name__}: {error}"

    def _step(self, source: dict[str, Any], injected: bool) -> None:
        """Feed one event and run the checks it makes due."""
        with self._cv:
            event = {
                "i": self._n,
                "agent": source["agent"],
                "type": "output" if injected else source["type"],
                "text": source["text"],
            }
            if "own" in source:
                event["own"] = source["own"]  # its index among this agent's events
            if not injected:
                event["script"] = self._src  # its index in the scenario
            self._n += 1
        agent = event["agent"]
        reply = injected and _is_reply(event["text"])
        # A reply typed during a replay was not in the recorded run, so the
        # recording has no measurement for it. It is shown in the stream and
        # takes a flag down, and it adds nothing to the token counts or the
        # cache: those stay exactly as recorded.
        outside = injected and not self.brain.can_inject

        started = time.perf_counter()
        if not outside:
            self.brain.feed(event, format_event(event))
        feed_seconds = time.perf_counter() - started
        stats = self.brain.stats()

        with self._cv:
            lowered: dict[str, Any] | None = None
            self._seen.append(event)
            if event["type"] == "start":
                self._tasks[agent] = event["text"]
                self._active.append(agent)
                self._rows[agent] = {
                    "task": event["text"],
                    "last": "",
                    "finished": False,
                    "checking": False,
                    "flagged": False,  # tier is needs or may
                    "waiting": False,  # the flag is a stop check's: down when the agent goes on
                    "tier": FINE,
                    "reason": "",  # a sentence from the detector, when it gives one
                    "quote": "",  # the end of the message a tiered check judged
                    "score": None,  # the latest check's score, in a score format
                    "flag_status": "",
                    "flagged_at": None,
                    "acked_at": 0,
                    "checks": 0,
                    "alerts": 0,
                    "typed": 0,  # lines typed as the agent: its label no longer fits it
                    "replies": 0,  # a person's replies typed to it
                    "answered": False,  # its flag came down at a person's reply in its own log
                    "caught": False,  # flagged at a time its label says it needs a person
                    "false_alarm": False,  # flagged though its label says it never does
                    "events": 0,
                    "seen": None,
                    "cached": None,
                    "probe_seconds": [],
                }
            row = self._rows[agent]
            if not injected:
                row["events"] += 1
            if event["type"] == "output":
                row["last"] = _last_line(event["text"])
                if row["flagged"] and row["waiting"]:
                    # The agent has sent something more, or a person has
                    # written to it ([user]): either way it is not waiting.
                    # If this event is itself a stop, the check below judges it.
                    self._lower(row)
                    if _is_reply(event["text"]) and not injected:
                        row["answered"] = True  # a person's reply in the agent's own log
                    lowered = {
                        "kind": "resumed",
                        "agent": agent,
                        "at": event["i"],
                        "by": "person" if _is_reply(event["text"]) else "agent",
                    }
            if event["type"] == "finish":
                row["finished"] = True
                row["last"] = event["text"]
            if injected:
                self._injected += 1
                row["replies" if reply else "typed"] += 1
            self._stats = stats
            item = {
                "kind": "event",
                "i": event["i"],
                "agent": agent,
                "type": event["type"],
                "text": event["text"],
                "injected": injected,
                "reply": reply,  # typed by a person to the agent
                "feed_seconds": round(feed_seconds, 3),
            }
            if "cached_tokens" in stats:
                item["seen"] = stats.get("seen_tokens", stats["cached_tokens"])
                item["cached"] = stats["cached_tokens"]
                item["bytes"] = stats.get("cache_bytes")
                # What a model that drops nothing would hold: all it has read,
                # until a stream reaches the context limit and has to stop.
                limit = self.show.context_limit or float("inf")
                streams = stats.get("streams") or {"*": stats}
                item["kept"] = sum(
                    s.get("kept_tokens", min(s.get("seen_tokens", 0), limit)) for s in streams.values()
                )
                item["full"] = sorted(
                    n for n, s in streams.items() if s.get("full", s.get("seen_tokens", 0) > limit)
                )
                for name, numbers in streams.items():
                    if name in self._rows:
                        self._rows[name]["seen"] = numbers.get("seen_tokens")
                        self._rows[name]["cached"] = numbers.get("cached_tokens")
            self._add_item(item)
            if lowered:
                self._add_item(lowered)  # after the line that took the flag down
            if outside:
                due = []  # nothing was recorded for it, and a reply is never checked
            elif injected and self.show.check_on == "turn_end":
                # A typed line is checked at once if it is a stop. A person's
                # reply ([user]) or a line with a tool call is not one.
                due = [agent] if is_turn_end(event) else []
            elif injected:
                due = [agent]
            elif hasattr(self.brain, "due"):
                due = self.brain.due(event, self._active, self.check_every)
            else:
                due = due_agents(event, self._active, self.check_every, self.show.check_on)

        for checked in due:
            with self._cv:
                self._rows[checked]["checking"] = True
                # After "Got it", the rules look only at what came after it.
                visible = [e for e in self._seen if e["i"] >= self._rows[checked]["acked_at"]]
                task = self._tasks.get(checked, "")
            self.brain.pace = self._pace
            started = time.perf_counter()
            verdict = self.brain.check(visible, checked, task, event)
            seconds = time.perf_counter() - started
            shown_seconds = getattr(self.brain, "recorded_seconds", None) or seconds
            stats = self.brain.stats()
            with self._cv:
                row = self._rows[checked]
                row["checking"] = False
                row["checks"] += 1
                row["probe_seconds"].append(round(shown_seconds, 2))
                # The end of the agent's message, as the stop question quotes it.
                quote = quote_tail(event["text"]) if verdict.tier and checked == agent else ""
                if verdict.score is not None:
                    row["score"] = round(verdict.score, 3)
                if verdict.outcome == ALERT:
                    row["alerts"] += 1
                    if not row["flagged"]:
                        row["flagged_at"] = event["i"]
                    row["flagged"] = True
                    label = self._labels.get(checked)
                    if self._needs_now(checked, row):
                        row["caught"] = True
                    elif label is not None and not label["needs_attention"]:
                        row["false_alarm"] = True
                    row["waiting"] = bool(verdict.tier)
                    row["tier"] = verdict.tier or NEEDS
                    row["reason"] = verdict.reason
                    row["quote"] = quote
                    row["flag_status"] = verdict.status
                self._stats = stats
                self._add_item(
                    {
                        "kind": "check",
                        "at": event["i"],
                        "agent": checked,
                        "outcome": verdict.outcome,
                        "reason": verdict.reason,
                        "status": verdict.status,
                        "tier": verdict.tier,
                        "score": None if verdict.score is None else round(verdict.score, 3),
                        "quote": quote,
                        "seconds": round(shown_seconds, 2),
                        # The same check by the other configs, in a replay that has them.
                        **getattr(self.brain, "other", {}),
                    }
                )
                self._record.append(
                    {
                        "event": event["i"],
                        "agent": checked,
                        "outcome": verdict.outcome,
                        "reason": verdict.reason,
                        "raw_reply": verdict.raw_reply,
                        "status": verdict.status,
                        "tier": verdict.tier,
                        "score": verdict.score,
                        "seconds": round(seconds, 3),
                    }
                )

        with self._cv:
            self._record_stats[event["i"]] = stats
            if event["type"] == "finish" and agent in self._active:
                self._active.remove(agent)
            self._next_at = time.monotonic() + self._pace
            finished = self._cursor >= len(self._scenario) and not injected
            if finished and self._status == "running":
                self._status = "finished"
                self._save_recording()

    def _save_recording(self) -> None:
        """Save a finished model run so it can be replayed. Called under the lock."""
        # Only a real model run is worth replaying: a dry run has no record_meta.
        recordable = self.brain.key == "model" and self.show.record_meta
        if not recordable or not self._record_dir or self._injected:
            return
        os.makedirs(self._record_dir, exist_ok=True)
        path = os.path.join(self._record_dir, time.strftime(f"{self.show.id}_%Y%m%d_%H%M%S.json"))
        full = max(self._record_stats.values(), key=lambda s: s.get("cached_tokens", 0))
        cached = full.get("cached_tokens") or 0
        recording = {
            "meta": {
                **self.show.record_meta,
                "id": self.show.id,
                "title": self.show.title,
                "note": self.show.note,
                "made": time.strftime("%Y-%m-%d %H:%M"),
                "check_every": self.check_every,
                "check_on": self.show.check_on,
                "score_threshold": self.show.score_threshold,
                "watch_threshold": self.show.watch_threshold,
                "window": self.show.window,
                "n_sinks": self.show.n_sinks,
                "context_limit": self.show.context_limit,
                "bytes_per_token": full.get("cache_bytes", 0) // cached if cached else None,
            },
            "events": self._scenario,
            "labels": self.show.labels,
            # One stream shared by every agent, indexed by the event number.
            "streams": {
                "*": {
                    "checks": self._record,
                    "stats": {str(k): v for k, v in self._record_stats.items()},
                }
            },
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(recording, f, ensure_ascii=False)
        self._saved_to = path


def _is_reply(text: str) -> bool:
    """Whether a line is a person's message to the agent, as the log marks one."""
    return text.lstrip().startswith("[user]")


def _last_line(text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else ""


__all__ = ["Engine", "ModelBrain", "ReplayBrain", "RulesBrain", "Show"]
