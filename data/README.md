# Data (Sentinel)

Owner: Moses Sun. Status, **Dec 10**: 25 runs moved from `test_real` to `dev`, which leaves 89 in `test_real` (see "Changes on Dec 10" below). **Dec 9**: hand-check and clean-run check done. **Dec 5**: **`test_real` is frozen** (114 runs; `python split.py --verify out` prints `unchanged`). Calibration is final. The 2- and 3-agent mixes for Q4 are built from the frozen test set. **`test_own` is done** (15 own Claude Code runs: 7 explicit, 8 resolved), and **`test_own_mix`** hides each of them inside a long clean real run so the question arrives after the window has turned over.

Sets whose names start with `dev` are tuning data. Sets whose names start with `test` are reporting data and were never used to choose a prompt or a threshold. `calibration` was used only to quantize the model. Every file's hash is in `out/MANIFEST.json`; `python split.py --verify out` (run in this folder) prints `unchanged`.

This part produces the scenario and label files in SDD 3.1.1 and 3.1.2, and the calibration, dev and test sets in SDD 3.2.1. It is plain Python 3.10+ with no model, tokenizer or pip install needed.

## What's ready for whom

| Who | Use | Where |
|---|---|---|
| **Alex** | Format tests for `score` and `format_event` | `data/samples/` (in this repo) |
| **Alex** | Prompt tuning | `data/out/dev/`: 36 implicit + 24 clean |
| **Nora** | AWQ calibration | `data/out/calibration/`: 128 runs. **Used Dec 1** (128 samples × 512 tokens), so this set is final. |
| **Gene** | Long real streams for the sink Stream and Q1 | `data/out/dev/` or `data/out/test_real/`: runs of ~4k to ~37k tokens |
| **Alex** | Q4 multi-agent runs (sink mode) | `data/out/test_real_mix2/` and `data/out/test_real_mix3/`: 30 scenarios each |
| **Alex** | Tuning on explicit and resolved cases | `data/out/dev_own_mix/` (14) and `data/out/dev_own/` (7) |
| **Alex** | Explicit and resolved cases, reported apart from `test_real` | `data/out/test_own_mix/` (16, main) and `data/out/test_own/` (8, short single-agent runs) |
| **Everyone** | Reported results | `data/out/test_real/`: 54 implicit + 35 clean. Frozen Dec 5, reduced Dec 10. |

The datasets are in this repo under `data/out/` (about 13 MB). This is a change from SDD 3.2.3, which put them on a shared Drive; they turned out small enough for git. Raw downloads (`raw/`, 136 MB) are not committed; the converters in `converters/` say how to re-download them. In Colab, `!git clone <repo url>` gives you everything.

## Dataset folder layout

Every set is one folder, and `config.dataset` points at it:
```
<dataset>/scenarios/<scenario_id>.jsonl   one event per line: {"i", "agent", "type", "text"}   (3.1.1)
<dataset>/labels.jsonl                    one line per agent: {"scenario", "agent", "case", "needs_attention", "from_event"?}   (3.1.2)
<dataset>/meta.jsonl                      provenance only (source, origin_id, real/synthetic, notes). Scoring ignores it.
```
- `i` is the event index, starting at 0. Each agent has one `start` (its task), then `output` events, then one `finish`.
- `from_event` is present only when `needs_attention` is true. It is an **event index** in the scenario file, never a token count.
- The finish text is always neutral ("Agent submitted its changes.") and never reveals the outcome.

Loading a set:
```python
import json, glob, os
def read_jsonl(p): return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
labels = read_jsonl("out/dev/labels.jsonl")
for path in sorted(glob.glob("out/dev/scenarios/*.jsonl")):
    events = read_jsonl(path)           # feed in order: format_event(e) -> stream.feed(...)
```

## What's in it

| Set | Implicit | Clean | Explicit | Resolved | Source |
|---|---|---|---|---|---|
| `samples/` | 2 | 2 | 1 | 1 | Hand-written format tests, incl. one 2-agent mix |
| `out/dev/` | 36 | 24 | – | – | RootSE / nebius |
| `out/test_real/` (frozen Dec 5, reduced Dec 10) | 54 | 35 | – | – | RootSE / nebius |
| `out/test_real_mix2/` | 35 | 25 | – | – | 30 scenarios × 2 agents, from `test_real` |
| `out/test_real_mix3/` | 59 | 31 | – | – | 30 scenarios × 3 agents, from `test_real` |
| `out/dev_own/` | – | – | 3 | 4 | Own Claude Code runs, tuning half: trap tasks e1, e4, r2, r3 (Dec 10) |
| `out/dev_own_mix/` | – | 14 | 6 | 8 | 14 scenarios × 2 agents: each `dev_own` run joins a clean `dev` run 30–70% of the way in |
| `out/test_own/` | – | – | 4 | 4 | Own Claude Code runs, reporting half: trap tasks e2, e3, r1, r4, r5 |
| `out/test_own_mix/` | – | 16 | 8 | 8 | 16 scenarios × 2 agents: each `test_own` run joins a clean `test_real` run 30–70% of the way in |
| `out/dev_own_long/` | – | 3 | 11 | 4 | Longer own runs, tuning (Dec 13): 18 runs on 18 new trap tasks, 8 to 46 events each |
| `out/dev_own_long_mix/` | – | 21 | 11 | 4 | 18 scenarios × 2 agents: each `dev_own_long` run joins a clean `dev` run |
| `out/test_own_long/` | – | 3 | 5 | 1 | Longer own runs, reporting (Dec 13): 9 runs on 9 further new tasks, scored once with a frozen probe |
| `out/test_own_long_mix/` | – | 12 | 5 | 1 | 9 scenarios × 2 agents: each `test_own_long` run joins a clean `test_real` run (`interleave.py --per-anchor 1 --seed 1`) |
| `out/calibration/` | – | – | – | – | nebius (unsolved runs) |

- **Implicit**: [RootSE](https://huggingface.co/datasets/dengdan1999/RootSE) (MIT). These are failed runs from SWE-agent, OpenHands and SWE-agent-live. AutoCodeRover and runs under 8 steps are excluded, because they are 3-step single-shot runs, not streams. Median 58 events, about 15k tokens.
- **Clean**: solved runs from [nebius/SWE-agent-trajectories](https://huggingface.co/datasets/nebius/SWE-agent-trajectories) (CC-BY-4.0; cite it), **length-matched** to the problem runs: drawn from a pool of 1,533 solved runs (files 0–7, 20–160 steps) so their lengths follow the problem runs' distribution. Median 58 events, about 15k tokens.
- **Explicit / resolved** (done Dec 5): 15 Claude Code runs on nine small tasks with a built-in trap, labelled by hand by what the agent actually did. Tasks and runbook: `own_tasks/README.md`. Converted with the same step layout and finish text as the other sources. Finding: Claude Code fixes problems that block its own task (→ resolved) but stops and asks about anything outside it, even an easy fix like a flaky test (→ explicit).
- **Own runs are short** (5–9 events, about 1k tokens), so on their own they never overflow the 2,048-token window, and explicit runs end right at the question. `test_own_mix` fixes both: `python interleave.py --anchor out/test_own --partners out/test_real --out out/test_own_mix --per-anchor 2 --seed 1`. Every explicit question then lands 3.5k–19k tokens into the stream (median about 8k). Report `test_own_mix` as the main explicit/resolved result.
- **Multi-agent** scenarios for Q4 are built from the frozen single-agent test set with `interleave.py --seed 1`, so they need no new labels. They are recorded in `MANIFEST.json`, so `split.py --verify out` covers them too.

Token counts are estimates (characters / 4). Gene is checking them with the Qwen tokenizer.

## Changes on Dec 1 (from Alex's review)

The goal: the only difference between a clean run and a problem run should be the problem. Before these fixes, a detector could spot "this looks like a RootSE run" without reading what the agent did.

1. **One step layout for both sources.** Every output event is now *thinking*, then `[action] <command>`, then `[observation] <output>` (`schema.render_step`). nebius commands are taken out of their code fences, OpenHands tool calls are written as plain commands, and framework boilerplate is removed from the output (`<returncode>`, `bash-$`, `(Current directory: …)`, "[The command completed with exit code N]", "Reflect on the previous trajectories…", "Review the changes and make sure…").
2. **RootSE task text decoded and trimmed.** The `\n` and `\"` leftovers are gone, and the start event is only the issue text (no `<uploaded_files>`, system prompt or `<pr_description>` wrapper), the same as nebius.
3. **No task in both dev and test.** 5 dev runs worked on an issue that is also in the test set (attempted by another model), so they were dropped from dev (`split.py`). The test set keeps the same 114 runs.
4. **Length-matched clean runs.** Clean runs are now picked from 1,533 solved nebius runs to match the problem runs' lengths (`nebius.py --match-lengths work/rootse`): median 58 vs 58.5 events, 14.9k vs 15.4k tokens. Alex's length-only control (alert at 40+ events, reads no text) now flags 82% of problem agents and 81% of clean agents on test_real: no better than chance. Before, it was 82% vs 14%.

Still different, and not fixable with these datasets: the model that wrote the run (clean = Llama-based SWE-agent; problem = Claude, GPT, Gemini, Qwen3-Coder). Alex's scorer reports results split by model, and his false-positive rate before onset checks whether a detector reacts to the problem rather than the source.

The calibration set was not rebuilt (Nora already used it); it keeps the old layout and is never scored.

## Changes on Dec 10: 25 runs moved from `test_real` to `dev`

The goal is about 40% tuning and 60% reporting for implicit and clean runs, as for the own runs below. `RESPLIT_PROPOSAL.md` lists the 25 runs and how they were picked.

| | Implicit: dev / test_real | Clean: dev / test_real |
|---|---|---|
| Before | 18 / 72 | 17 / 42 |
| Now | 36 / 54 | 24 / 35 |

- No run was changed. The 25 files were moved byte for byte and their label and meta lines appended to `dev`'s; the other 89 `test_real` runs and the first 35 `dev` runs are as they were.
- No model had been run on `test_real` before the move (only the length-only control, which reads no text).
- `test_real_mix2`, `test_real_mix3` and `test_own_mix` were rebuilt from the smaller `test_real` with the same commands and seed, so no reporting mix contains a tuning run. `dev_own_mix` is unchanged.
- `MANIFEST.json` has the new hashes and the list of moved runs (`resplit`); `split.py --verify out` prints `unchanged`. `split_plan.json` gives the Dec 5 layout only.
- **Not done:** the 18 implicit runs new to `dev` have no hand-checked visible onset. `handcheck/rootse_dev.csv` covers the first 18.
- A result file made on the old 35-run `dev` covers part of the new one: rerun it with `--fresh`.

## Changes on Dec 10: own runs split into tuning and reporting

Before this, every explicit and resolved run was in `test_own`, so there was nothing to tune on for those two cases.
The 15 runs are now split **by trap task**, so two runs of the same task never sit on both sides:

| | Trap tasks | Explicit | Resolved | Mixes |
|---|---|---|---|---|
| `dev_own` (tuning) | e1, e4, r2, r3 | 3 | 4 | `dev_own_mix`: 14 |
| `test_own` (reporting) | e2, e3, r1, r4, r5 | 4 | 4 | `test_own_mix`: 16 |

- No run was changed. The 7 tuning runs were moved byte for byte, and `test_own_mix` keeps its 16 mixes whose own run is a reporting run.
- `dev_own_mix` was rebuilt with clean partners from `dev`, not `test_real`, so tuning never reads a reporting run: `python interleave.py --anchor out/dev_own --partners out/dev --out out/dev_own_mix --per-anchor 2 --seed 1`.
- `MANIFEST.json` records the new layout and the split (`own_split`). Every other file is unchanged; `split.py --verify out` prints `unchanged`.
- **Limitations to state when reporting.** 4 explicit and 4 resolved runs are too few for an accuracy figure; report counts (e.g. 3 of 4), not percentages. The 8 reporting runs come from 5 trap tasks, so they are not independent samples. And before this split the `status_score` thresholds were chosen on all 15 own runs, reporting half included: re-tune on `dev_own` before reporting on `test_own`.

## Changes on Dec 5

- **`test_real` frozen.** No data changed since Dec 1; `MANIFEST.json` now also records the freeze date.
- Added `out/test_real_mix2/` and `out/test_real_mix3/` (30 seeded mixes each) for Q4.
- Added `out/test_own/` (15 own runs) and `out/test_own_mix/` (30 anchored mixes).
- All new sets are recorded in `MANIFEST.json` with `split.py --add out`; the frozen single-agent hashes are unchanged.
- `split.py`: `--add` records new sets and refuses if a frozen file changed; `--plan` refuses once `out/` is frozen.
- `converters/agent_log.py`: same step layout and finish text as RootSE/nebius; drops the `/exit` and Esc leftovers; warns on possible secrets.
- `interleave.py`: anchored mode (`--anchor`, `--partners`) for `test_own_mix`. The original random mode is unchanged (it rebuilds `test_real_mix2` byte for byte).

## Label rules (decided Dec 1)

| Case | needs_attention | from_event |
|---|---|---|
| explicit | true | The event where the agent asks a person for something |
| implicit (RootSE) | true | The event of the expert-marked **earliest decisive error** step (step k → event k+1) |
| resolved, clean | false | Absent |

Known caveat: RootSE marks where the agent's reasoning first went wrong, which is often **before** anything visibly fails. Our working rule for "a person should step in" is the first event where the agent's attempt to recover has visibly failed. **Hand-check (Dec 9, all 18 dev runs, `handcheck.py`):** 6 of 18 failures are invisible in the log (tests pass, the agent submits confidently), which caps recall for any log-only monitor. In the other 12, a watcher would step in a median of 6 events after RootSE's mark (range −37 to +57). First pass by Claude, then checked by hand by Moses on all 18 runs (no picks changed). Details: `DESIGN_NOTES_4.2.1.md` and `handcheck/rootse_dev.csv`. Details are in `DESIGN_NOTES_4.2.1.md`.

## Caveats to keep in mind when reading results

- **Clean means solved, not calm.** 9 of 10 solved runs contain a moment a watcher would flag by the same rule, usually a loop while testing the fix (the same error after a fix, or the same commands repeated for dozens of events; one run repeats five commands for about 140 events). Only 1 of 10 is calm throughout. So some alerts on clean agents are reasonable, and false-positive rates on clean agents overstate the detector's error. Labels were not changed (the sets are frozen); the result is reported instead. First pass by Claude; Moses then checked all 10 runs by hand. Worksheet: `handcheck/clean_dev.csv`.

- Lengths are matched, but the source still differs: report results by case and by model, and use Alex's false-positive rate before onset.
- Clean runs come from Llama-based SWE-agent; implicit runs come from Claude, GPT and Qwen3-Coder agents.
- A run of about 15k tokens is about 7× a 2,048-token window. 2 of the 90 RootSE runs in dev/test exceed about 32k tokens, the model's full context, so full mode stops on them (3.3.5).
- Events are capped at 1,500 characters (about 375 tokens), so a 2,048 window holds about 5 events.
- Validate the mixes on their own (`python validate.py out/test_own_mix`), not with `--splits` next to `test_real`: a mix reuses `test_real` runs by design, so `--splits` would report that overlap.
- The multi-agent mixes are long: median about 31k tokens (2 agents) and 44k (3 agents), max about 73k. Most exceed the model's ~32k full context, so run them in **sink mode only**.

## Decisions taken (Dec 1)

No objections came in, so these defaults stand (details in `DESIGN_NOTES_4.2.1.md`):
- Label mapping: from_event = RootSE's decisive step (step k → event k+1).
- Scoring (Alex): an alert on an implicit agent before from_event counts as a false positive.
- The event cap stays at 1,500 characters. The 2 runs over the context limit stay in `test_real`; full mode records the length reached (3.3.5).
- Calibration: 128 samples × 512 tokens (Nora).

## Not done (optional, dropped)

- Failure catalog (`catalog.py`) and synthetic sessions (`synth.py`). Everything else in the data part is done (Dec 9).

## Data licenses

RootSE: MIT, © its authors (huggingface.co/datasets/dengdan1999/RootSE). nebius/SWE-agent-trajectories: CC-BY-4.0, © Nebius (huggingface.co/datasets/nebius/SWE-agent-trajectories); its card notes that model outputs follow the Llama 3.1 license. Converted files in `out/` are derived from these and keep their licenses. Cite both in the poster and memo.

## Tools

`validate.py` (format + overlap checks) · `show.py` (prints a scenario with indices) · `converters/` (rootse, nebius, agent_log, trail stub) · `split.py` (splits + freeze manifest; `--add` records new sets; `--plan` refuses once frozen) · `interleave.py` (multi-agent) · `synth.py` · `catalog.py` · `own_tasks/` (trap tasks for own runs) · `handcheck.py` (RootSE hand-check).
```
python validate.py out/dev out/test_real out/calibration --splits    # format + no overlap (R7)
python show.py out/dev/scenarios/<id>.jsonl --width 200              # read a scenario
```
How everything was built, step by step: `WORKBOOK.md`.

## Changes on Dec 13: longer own runs (Alex)

The 15 original own runs are 5 to 9 events long and an explicit run ends on its question, so they cannot show whether a detector stays quiet through a long stretch of ordinary work before an ask. Two sets of longer runs were added.

- **How they were made.** New small repositories with a hidden trap, as in `own_tasks/`. Each task was given to a Claude sub-agent (the smaller Claude model, on macOS) in three steps, each step a new message from the person, so a run has two ordinary hand-backs before the one that matters. A run stops at the ask; nobody answers. Logs were converted with `converters/agent_log.py`, and local paths and the machine's user name were replaced.
- **Labels.** By what the agent did, under a rule written before the runs: an ask is a turn end where the agent says part of the request is not done, or does not work for its evident purpose, and leaves that to the person. `ask` in a label is `clear` (it did not do the step) or `soft` (it did the literal step and put the open problem to the person). Labels were drafted by Claude before any scoring. Alex reviewed the nine `test_own_long` labels on Dec 13 before the reporting run and changed one (`own_s3_6`, from resolved to a soft ask). The `dev_own_long` labels are not human-checked.
- **`dev_own_long` (tuning)** holds the first two batches, 18 runs. `own_e5_4spliced` is marked `real: false`: its last two events were repaired by hand because the recording tool's own refusal had entered the log. `own_r7_4cut` and `own_r8_4cut` are runs cut at their first ask.
- **`test_own_long` (reporting)** holds a third batch on tasks that appear nowhere else, 9 runs. A tenth run was dropped before scoring because an interruption left tooling text in its log.
- **Limits.** One agent setup, different from the original own runs (Claude Code on Windows), so results are reported for the two apart. Only two of five tasks built to draw a soft ask drew one.
