# Detection and runner (Sentinel)

Owner: Alex Xu. `detection/` asks a small model whether a coding agent needs a person, and scores the answers. `runner/` plays a dataset through it and writes the results. Plain Python 3.10+; only loading a model needs a pip install.

## Design

```
scenario events ──> format_event ──> Stream.feed          (the log the model reads)
                                       │
            on the interval, or when   ▼
            an agent ends a turn:      check ──> Stream.query ──> parse ──> Verdict
                                                                            │
                                              results/<config>.jsonl <──────┘──> score
```

**One shared stream, every line tagged.** All agents write to one log, and each line starts with its agent's tag (`[A]`). The cache evicts by token, so an event can be cut in half; a tail without a tag would read as the previous agent's output.

**A check is a question, not a classifier head.** `check` appends a prompt about one agent and reads the reply. The Stream must leave its cache unchanged afterwards, so checks never affect each other (`tests/stream_contract.py`).

**Two reply formats.** `alert_ok` asks for `ALERT` or `OK` and a reason. Small models often open a sentence with "OK" and then say the agent needs help, so `status` asks for one word from a closed list (WORKING, ASKING, STUCK, DONE) that cannot open a sentence, and asks for a sentence of context only when the word needs attention.

**Checking when an agent stops (`check_on: turn_end`, `reply_format: stop_score`).** A rule decides when to ask and the model decides what the message is. An agent's message with no tool call means it has stopped and handed back, and only then is it checked. The question quotes the end of that message, starting at a sentence, and offers BLOCKED, REPORT or WORKING; the score is how much the model favours BLOCKED. It is asked twice, with the choices in opposite orders, and the two scores are averaged: the model leans towards a choice by its place in the list, and on tuning data the average was steadier across single-agent and shared streams than either order alone. Two findings on tuning data led here: on the interval the model answers from the log as a whole, so every agent in a shared stream gets much the same score, and it cannot tell an ask from a command with error output, though it can tell an ask from a report.

**Three tiers.** With a `watch_threshold` below `score_threshold`, a score lands in one of three tiers: needs attention, may need attention, free to ignore. The model separates blunt asks cleanly and is unsure about soft asks and about reports that mention an open blocker; the middle tier is where those go. Both upper tiers are alerts, so an ask counts as caught in either, and the scorer's `tiers` block says how clean each tier is. A label can carry `may_from_event` for the first mention of a blocker.

**Parsing is strict.** A reply counts only if its first line is the answer and nothing else (`OK`, `**ALERT**`, `ALERT: reason`). "OK, the agent is stuck" is unparsed, not a no-alert: a wrong parse silently changes the numbers, an unparsed reply is counted and reported.

**Scoring reads two files and no model code.** It compares each check with the agent's label (`needs_attention`, `from_event`). What it reports, and why each number is there, is at the top of `detection/score.py`. The main ones:

| Metric | Unit | Notes |
|---|---|---|
| `recall`, `detection_delay` | per agent | An alert at or after `from_event`. A labelled agent that was never checked is a miss. |
| `false_positive_rate` | per check | On clean and resolved agents only. |
| `false_positive_rate_before_onset` | per check | Alerts on a problem agent before it went wrong: negatives from the same source as the positives. |
| `alerted_rate_per_agent` | per agent | Alerted at any time, ignoring the onset. Compare with `false_positive_rate_per_agent`. |

Results are also split by case (explicit, implicit, resolved, clean) and, with `--meta`, by the model that wrote each run, because the clean and the problem runs come from different agents.

**Two controls that read no model.** `rule` is a keyword baseline. `length` alerts after a fixed number of events and reads no text: if it separates problem runs from clean ones, the dataset can be solved without reading it.

**A run cannot quietly mix settings.** A rerun resumes after the last finished scenario, and refuses if the config or the prompt wording changed (`--fresh` starts over). A `--fake` dry run writes `<config>.fake.*`, never the real run's files.

## Run

From the repo root:

```
python -m unittest discover -s tests -t .
python -m runner.run configs/rule_based.json --dataset data/out/dev          # keyword baseline
python -m runner.run configs/stop_awq.json --dataset data/out/dev_own_long --fake --limit 3 --show
python -m runner.run configs/stop_awq.json --dataset data/out/dev_own_long   # Sentinel's check, 4-bit model
python -m detection.score results/stop_awq.jsonl data/out/dev_own_long/labels.jsonl
bash run_all.sh                                                               # every reported experiment
```

A run writes `results/<config>.jsonl` (one line per check), `.summary.json`, `.progress.json` and, for a model run, `.stats.jsonl` (the Stream's stats at every check, for memory against stream length).

## Configs

One JSON file per experiment, holding only what it changes from `configs/default.json`.

| Field | Default | |
|---|---|---|
| `model`, `awq_model`, `precision` | Qwen2.5-1.5B-Instruct, its AWQ checkpoint, `awq4` | `fp16` or `awq4` |
| `cache_mode`, `n_sinks`, `window` | `sink`, 4, 2048 | |
| `check_on` | `interval` | `turn_end` checks only the agent that has just stopped |
| `check_every` | 5 | A 2,048-token window holds about 5 events; a longer interval lets events leave unchecked |
| `detector` | `model` | or `rule`, `length` (`length_threshold`, 40) |
| `reply_format`, `with_context` | `alert_ok`, `true` | `status` for the one-word format; `status_score` and `stop_score` read a score |
| `score_threshold` | 0.0 | Score formats: top tier above this. Pick it with `python -m detection.tune` |
| `watch_threshold` | none | Score formats: middle tier between this and `score_threshold` |
| `max_new_tokens`, `retry_unparsed`, `max_unparsed_rate` | 48, `false`, none | |
| `sticky_flags` | `true` | A raised flag stays up; affects the status table, not scores |
| `dataset`, `results_dir` | `data/out/test_real`, `results` | |

## Limitations of checking at a turn end

For the writeup. Each is a limit of the design, not a bug.

- **It depends on the log format.** A turn end is read from the log: a message with no `[action]` line. A live system would take it from the agent framework instead (a stop reason or a stop hook). In SWE-agent logs every step has an action, so those agents are checked only if they stop without one; the long public runs (RootSE, nebius) are in effect never checked, and so count as quiet by construction, not by the model's judgement.
- **No detection in the middle of a turn.** An agent that asks a question and carries on with a tool call in the same message is missed. So is everything that is not an ask: looping, drifting, or a wrong result reported with confidence (the implicit cases). At work events the same question fires on most messages, so the rule cannot simply be dropped.
- **The streaming context does less of the work.** The decision rests mostly on the quoted message; the log adds context (an earlier wording of the question did worse with no log; the current wording has not been tested that way).
- **A person's reply must be visible.** A `[user]` line is not a turn end, but nothing yet clears a flag when one arrives.
- **Small, draft tuning data.** The two thresholds in `configs/stop_awq.json` (-1.0 and -1.7) come from two batches of staged runs pooled (18 runs, each scored alone and in a shared stream: 22 asks and 74 plain reports). The top line is the round number above every plain report; the lower line is where recall minus false-alarm rate peaks (19 of 22 asks, 7 of 74 reports). The second batch was first scored as a held-out check with the earlier lines (-1.0 and -2.1): all 5 asks caught and a clean top tier, but 7 to 10 of 25 plain reports in the middle tier, which is why the lower line moved. Raising it gives up the softest asks. The runs are all by one agent setup, with labels not yet checked by a person. The 16-bit config has no tuned threshold.

## What the runner needs from the other parts

- `from streaming import Stream`; `Stream(model, tokenizer, config)` with `feed(text)`, `query(prompt, max_new_tokens)` and `stats()`. `query` is greedy and applies the chat template itself. `stats()` must include `cached_tokens`.
- A full-context Stream raises `runner.errors.ContextOverflow` from `feed`; the runner records it and moves on.
- `quantization.load_model(config)`. The AWQ checkpoint needs `llmcompressor==0.15.0 transformers==5.21.0`.

## Status

The reported method is `stop_score` with `check_on: turn_end` (`configs/stop_awq.json`, and `stop_fp16.json` for the 16-bit model). Always pass a config: with none of these keys set, the built-in defaults are the first format, `alert_ok` on an interval, which over-alerts and is kept only so the earlier findings can be reproduced. The configs `default`, `fp16`, `no_sinks`, `window_*`, `status` and `score_*` belong to those earlier formats; the ablations for the reported method are `stop_awq_no_sinks`, `stop_awq_w1024`, `stop_awq_w4096` and `stop_awq_full`.

The keyword baseline finds every problem agent and flags almost every clean one.

The two tier thresholds of a model are set from tuning data only, by a fixed rule: `python -m detection.thresholds <tuning result files>` prints them (see the module's docstring). The report tables come from `python -m detection.report <results folder>`.

Style: ruff and mypy, settings in `pyproject.toml`.
