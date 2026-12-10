# Detection and runner (Sentinel)

Owner: Alex Xu. `detection/` asks a small model whether a coding agent needs a person, and scores the answers. `runner/` plays a dataset through it and writes the results. Plain Python 3.10+; only loading a model needs a pip install.

## Design

```
scenario events ──> format_event ──> Stream.feed          (the log the model reads)
                                       │
            every check_every events   ▼
            and at an agent's finish:  check ──> Stream.query ──> parse ──> Verdict
                                                                            │
                                              results/<config>.jsonl <──────┘──> score
```

**One shared stream, every line tagged.** All agents write to one log, and each line starts with its agent's tag (`[A]`). The cache evicts by token, so an event can be cut in half; a tail without a tag would read as the previous agent's output.

**A check is a question, not a classifier head.** `check` appends a prompt about one agent and reads the reply. The Stream must leave its cache unchanged afterwards, so checks never affect each other (`tests/stream_contract.py`).

**Two reply formats.** `alert_ok` asks for `ALERT` or `OK` and a reason. Small models often open a sentence with "OK" and then say the agent needs help, so `status` asks for one word from a closed list (WORKING, ASKING, STUCK, DONE) that cannot open a sentence, and asks for a sentence of context only when the word needs attention.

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
python -m runner.run configs/default.json --dataset data/out/dev --fake --limit 3 --show
python -m runner.run configs/default.json --dataset data/out/dev             # needs streaming.Stream
python -m detection.score results/default.jsonl data/out/dev/labels.jsonl --meta data/out/dev/meta.jsonl
```

A run writes `results/<config>.jsonl` (one line per check), `.summary.json`, `.progress.json` and, for a model run, `.stats.jsonl` (the Stream's stats at every check, for memory against stream length).

## Configs

One JSON file per experiment, holding only what it changes from `configs/default.json`.

| Field | Default | |
|---|---|---|
| `model`, `awq_model`, `precision` | Qwen2.5-1.5B-Instruct, its AWQ checkpoint, `awq4` | `fp16` or `awq4` |
| `cache_mode`, `n_sinks`, `window` | `sink`, 4, 2048 | |
| `check_every` | 5 | A 2,048-token window holds about 5 events; a longer interval lets events leave unchecked |
| `detector` | `model` | or `rule`, `length` (`length_threshold`, 40) |
| `reply_format`, `with_context` | `alert_ok`, `true` | `status` for the one-word format |
| `max_new_tokens`, `retry_unparsed`, `max_unparsed_rate` | 48, `false`, none | |
| `sticky_flags` | `true` | A raised flag stays up; affects the status table, not scores |
| `dataset`, `results_dir` | `data/out/test_real`, `results` | |

## What the runner needs from the other parts

- `from streaming import Stream`; `Stream(model, tokenizer, config)` with `feed(text)`, `query(prompt, max_new_tokens)` and `stats()`. `query` is greedy and applies the chat template itself. `stats()` must include `cached_tokens`.
- A full-context Stream raises `runner.errors.ContextOverflow` from `feed`; the runner records it and moves on.
- `quantization.load_model(config)`. The AWQ checkpoint needs `llmcompressor==0.15.0 transformers==5.21.0`.

## Status

The rule baseline on dev finds every problem agent and flags almost every clean one (false-positive rate 0.90 per check). Check prompt v1 over-alerts on the 4-bit model; the `status` format is the response to that. No model numbers are reportable yet.

Style: ruff and mypy, settings in `pyproject.toml`.
