# Detection and Runner (Sentinel)

Owner: Alex Xu. Status, **Dec 1**: everything that needs no model works and is tested. A real model run is blocked on the `Stream` class, and check prompt v1 over-alerts and is still being tuned.

This part implements SDD 3.3.3 and 3.3.4 (`detection/`) and the runner loop in SDD 2.1 and 4.2.5 (`runner/`, `configs/`). It is plain Python 3.10+ with no pip install, except for loading a model.

## What's ready for whom

| Who | Use | Where |
|---|---|---|
| **Gene** | The test your sink `Stream` must pass | `tests/stream_contract.py` |
| **Gene, Nora** | What the runner expects from `Stream` and `load_model` | "What I need from you" below |
| **Nora** | `load_model`, written from your memory notebook; please review | `quantization/__init__.py` |
| **Moses** | Scoring on your label files, and the rule-based baseline | `detection/score.py`, `configs/rule_based.json` |
| **Everyone** | Run one experiment in Colab | `notebooks/sentinel_run.ipynb` |

## How to run

Run everything from the repo root.

```
python -m unittest discover -s tests -t .                                   # tests, under a second
python -m runner.run configs/rule_based.json --dataset data/out/dev         # rule-based baseline, no model
python -m runner.run configs/default.json --dataset data/out/dev --fake --limit 3 --show   # dry run, no model
python -m runner.run configs/default.json --dataset data/out/dev            # real run; needs Stream
python -m detection.score results/default.jsonl data/out/dev/labels.jsonl   # metrics, overall and by case
python -m detection.score results/default.jsonl data/out/dev/labels.jsonl --meta data/out/dev/meta.jsonl   # plus a split by agent model
```

A run writes `results/<config>.jsonl` (one line per check, SDD 3.1.3), `<config>.summary.json` and `<config>.progress.json`. A model run also writes `<config>.stats.jsonl`, with the Stream's `stats()` at every event that had a check, so memory can be plotted against stream length (Q1). A rerun resumes after the last finished scenario. After changing any setting or the wording of a prompt, pass `--fresh`; the runner refuses to mix results from different settings, and a model run also stores a fingerprint of the prompt templates (`prompts` in the summary) and refuses a different one. A `--fake` dry run writes `<config>.fake.*`, so a real run never resumes from it.

## Code style

The settings are in `pyproject.toml` and follow two open-source LLM evaluation harnesses, [inspect_ai](https://github.com/UKGovernmentBEIS/inspect_ai) and [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness): ruff for lint and formatting, Google-style docstrings, type hints on every function, and a module-level logger in place of `print`. Before committing:

```
pip install ruff mypy
ruff check . && ruff format .
mypy detection runner quantization
```

## What I need from you

- **`Stream(model, tokenizer, config)`**, importable as `from streaming import Stream`, with `feed`, `query` and `stats` as in SDD 3.3.2. The constructor is not in the SDD; this is what the runner calls. It makes a new `Stream` per scenario and loads the model once.
- **`query` must be deterministic** (greedy decoding) and must apply the chat template itself. `check` passes plain prompt text.
- **`stats()`** returns a dict. The only required key is `cached_tokens`, the number of tokens held in the cache; the contract test compares it and nothing else. Other keys are free-form (for example `peak_memory_bytes`, `tokens_per_second`). The runner writes the whole dict to `<config>.stats.jsonl` at every event that had a check, and the largest value seen for each numeric key to the summary.
- **Full mode** raises `runner.errors.ContextOverflow` from `feed` when the context is full. The runner records the scenario and event in the summary and moves to the next scenario. The SDD says to stop the whole run; I changed this so the 2 over-length RootSE runs do not end a 92-scenario run.
- **Contract test.** Run it on the real `Stream` with `SENTINEL_REAL_STREAM=configs/default.json python -m unittest tests.test_stream_contract -v`.
- **Library versions.** The AWQ checkpoint loads with `llmcompressor==0.15.0 transformers==5.21.0`. With transformers 5.25.0 it fails with a size mismatch on `weight_zero_point`.

## Configs

One JSON file per row of the results table (SDD Section 8). Each file holds only the fields it changes; the rest come from `configs/default.json`.

| Field | Default | Notes |
|---|---|---|
| `model` | `Qwen/Qwen2.5-1.5B-Instruct` | FP16 base model |
| `awq_model` | `Qwen2.5-1.5B-Instruct-AWQ-W4A16` | Local folder or Hub id (`owner/name`); `--awq-model` overrides it. `load_model` stops with the path it looked for when it is neither |
| `precision` | `awq4` | `fp16` or `awq4` |
| `cache_mode` | `sink` | `full`, `sink` or `reread` |
| `n_sinks`, `window` | 4, 2048 | |
| `check_every` | 5 | See open decisions |
| `dataset` | `data/out/test_real` | `--dataset` overrides it |
| `detector` | `model` | `rule` runs the keyword baseline with no model; `length` is the control that alerts at `length_threshold` (40) output events and reads no text |
| `reply_format` | `alert_ok` | `status` asks for one status word (WORKING, ASKING, STUCK, DONE) |
| `with_context` | `true` | With `reply_format: status`, a second query asks for a sentence of context when the status needs attention |
| `max_new_tokens` | 48 | Length limit for the sentence of reason or context |
| `retry_unparsed`, `max_unparsed_rate` | `false`, none | See open decisions |
| `sticky_flags` | `true` | A raised flag stays up until a person clears it |

## Open decisions (SDD 7.1, 7.2) and the defaults in the code

Each one is a setting, so none needs a code change. They should be fixed before the first real run.

| Decision | Default | Where |
|---|---|---|
| Reply format | First line `ALERT` or `OK`, then one sentence. Case, `**bold**`, one trailing full stop and `ALERT: reason` on one line are accepted. Anything else is unparsed, including `OK, ...`, `OK - ...` and `OK. ...`: there the word opens a sentence that may say the opposite. | `detection/parse.py` |
| Scoring unit | Precision and false-positive rate per check; recall and delay per agent. The other unit is reported next to each. Recall counts every labelled needs-attention agent of a scenario the run reached, so an agent that was never checked is a miss. `alerted_rate_per_agent` ignores the onset: the share of needs-attention agents alerted at any time, to compare with `false_positive_rate_per_agent`. | `detection/score.py` |
| Unparsed retry | Off. A retry sends a stricter prompt, because the same query returns the same reply. | `retry_unparsed` |
| Unparsed rate that invalidates a run | None | `max_unparsed_rate` |
| Check interval | 5 events. Events are capped at about 375 tokens, so a 2,048-token window holds about 5; a longer interval lets events leave the window unchecked. | `check_every` |
| Flag persistence | Sticky. Affects only the status table, not scored results. | `sticky_flags` |
| Alert before `from_event` | Counts as a false positive for precision, never for the false-positive rate. | `--ignore-early` on the scorer |

## Split by agent model

30 of the 92 implicit RootSE runs were written by `qwen3-coder-480B`. It is not the model under test, so they stay in, and implicit recall is reported split by the model that wrote each run. `--meta` adds `by_group` to the scorer's output: metrics per case for each value of the `model` field in `meta.jsonl` (`--group-by` picks another field, such as `agent_system` or `source`). Interleaved scenarios have no per-agent `model` in their meta, so they are grouped as `unknown`.

## Scheduling and multi-agent

All agents share one stream. Every line is tagged with its agent, such as `[A]`, because eviction can cut an event in half. An agent is active from its `start` event to its `finish` event. When an event index is a multiple of `check_every`, each active agent gets its own check, with its task line passed in. An agent also gets one check at its own `finish` event.

## Results so far

- **Rule-based baseline on dev** (40 scenarios, 382 checks): recall 1.00 per agent, false-positive rate 0.90 per check. It flags every clean agent.
- **Check prompt v1 on the AWQ model**: answered ALERT on all 6 hand-written sample checks, including the clean and resolved agents. Tuning on dev is in progress; no model numbers are reportable yet.
