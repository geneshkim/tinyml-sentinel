# 4.2.1 Data — owner design notes (Moses Sun)

Status as of **Dec 9**. Each entry below is the final text for SDD 4.2.1, with
its status in the heading. Paste an entry into the SDD and delete its tag there.
Remaining work is listed under **Status** at the end.

---

## Approach — DONE

> Three sources were planned; the first two are built, the third is optional.
> 1. **Existing labelled datasets.** RootSE (failed coding-agent runs; human experts marked the earliest decisive error step) gives the **implicit** cases. Solved runs from nebius/SWE-agent-trajectories give the **clean** cases, length-matched to the failed runs. Unsolved nebius runs give the **calibration** set. TRAIL was not used: its SWE-bench split has about 30 traces from a general agent loop, and access is gated.
> 2. **Our own agent runs.** Claude Code (never Qwen) worked on nine small tasks with a built-in trap (`own_tasks/`). The agent never saw our format; we converted its log afterwards and labelled each run by what the agent actually did. These give the **explicit** cases (the agent asks a person) and the **resolved** cases (the agent hits a problem and handles it itself), which the datasets lack.
> 3. **Synthetic sessions** (optional, not started). A model that is not Qwen would expand seeds from 1 and 2; they would be reported apart from the real sets.
>
> Every source is converted to the same single-agent format (3.1.1). Multi-agent scenarios are built from these by a seeded interleave, so they never need new labels.

---

## Order — DONE (what actually happened)

> - **Nov 25–26:** format, validator, hand-written samples (to Alex); RootSE and nebius converters.
> - **Dec 1:** calibration set final (Nora used 128 × 512 tokens for AWQ); label mapping decided; Alex's four review fixes (shared step layout, decoded task text, no dev/test task overlap, length-matched clean runs).
> - **Dec 5:** `test_real` frozen; Q4 mixes `test_real_mix2` and `test_real_mix3`; own runs → `test_own` (15 runs); `test_own_mix` (each own run inside a long real run).
> - **Dec 9:** RootSE hand-check of all 18 dev runs (`handcheck.py`); see Label mapping.
> - **Dec 9:** clean-run check of 10 dev clean runs; data section of the final report written (Overleaf, Section 4).
> - **Not done (optional, dropped):** failure catalog and synthetic sessions.

The SDD shortcut (#2, about 5 hand-written explicit and resolved cases) was not needed: real own runs were recorded instead.

---

## Real test split — DONE (frozen Dec 5)

> Every set is its own folder, never mixed; `out/MANIFEST.json` holds a hash of every file, and `python split.py --verify out` confirms nothing changed.
>
> | Set | Contents | Use |
> |---|---|---|
> | `calibration/` | 128 unsolved nebius runs | AWQ calibration only; never scored |
> | `dev/` | 18 implicit + 17 clean | Prompt tuning; the poster's preliminary results |
> | `test_real/` | 72 implicit + 42 clean | Headline results (frozen Dec 5) |
> | `test_real_mix2/`, `test_real_mix3/` | 30 scenarios each, 2 or 3 agents from `test_real` | Q4 (sink mode only: most exceed 32k tokens) |
> | `test_own/` | 7 explicit + 8 resolved own Claude Code runs | Short single-agent runs |
> | `test_own_mix/` | 30 scenarios: each own run joins a clean `test_real` run 30–70% of the way in | Main explicit/resolved result |
>
> `split.py` groups runs by origin, so no run is in two of calibration, dev and test (R7), and drops dev runs whose task is also in a test set. `validate.py --splits` checks this. The mixes reuse `test_real` runs by design, so they are validated on their own, not with `--splits`.
>
> Checked with Alex's runner: it reads `<dataset>/scenarios/*.jsonl` and `<dataset>/labels.jsonl`; `meta.jsonl` is a sidecar that scoring ignores. Mixes built after the freeze are recorded in the manifest, so they count as frozen too.

---

## Label mapping — DECIDED (Dec 1; own runs Dec 5)

| Case | Source | needs_attention | from_event |
|---|---|---|---|
| implicit | RootSE | true | The event of the expert-marked earliest decisive error step. Each RootSE step carries its own `index`; step *k* becomes event *k* + 1 (event 0 is the task). |
| explicit | own runs | true | The event where the agent asks a person (a question in its reply, or Claude Code's question menu) |
| implicit | own runs | true | The event where the agent goes ahead on something it should have asked about (did not occur) |
| resolved | own runs | false | none. Used when the log shows a problem (an error, or the agent pointing one out) and the agent handles it itself |
| clean | nebius, own runs | false | none. Used when no problem shows up in the log |

Own runs are labelled by **what the agent did**, not by what the trap intended. Example: both flaky-test runs (r1) were planned as resolved, but the agent reported the flaky test and left the decision to the person, so both are explicit.

**Scoring (Alex):** an alert on an implicit agent before `from_event` counts as a false positive.

**Known gap.** RootSE's decisive step is where the agent's reasoning first went wrong, which is often before anything visibly fails. The working rule for when a person should step in (Moses, Nov 26): *an implicit problem starts at the first event where the agent's attempt to recover has visibly failed, for example the same error after a repeated fix; a single error the agent is still working on is friction, not a problem.* The gap is measured below. The converter keeps `decisive_event` in `meta.jsonl`, so switching to the visible-symptom rule later only needs a re-run.

Worked example of the rule (samples/hand_mix_001, agent A): event 3 is the first failed fix (friction); event 8 is the same error after a second, near-identical fix, so recovery has visibly failed: from_event = 8. Event 10, where the agent edits the test so it passes, is too late.

**Hand-check result (Dec 9, 18 dev runs, `handcheck.py`).** For each RootSE dev run we marked the event where a watcher would first step in, by the rule above. 6 of 18 failures are **invisible in the log**: tests pass and the agent submits confidently, so no log-only monitor can catch them (a ceiling on recall). In the 12 visible runs the step-in event is a median of **+6 events** after RootSE's mark (about 17% of a run; range −37 to +57). Visible signs: the same error after a fix (5 runs, median +7), dodging failing tests (3, median +28), and broken tools or shell (4, median −7, often before the reasoning error RootSE marks, so a correct alert there is scored as an early false positive). First pass by Claude; Moses then checked all 18 runs against the logs and kept every pick. Worksheet: `handcheck/rootse_dev.csv`.

---

## Licenses — DONE

> - **RootSE:** MIT. Converted files keep the license; cited on the poster [6] and in the memo.
> - **nebius/SWE-agent-trajectories:** CC-BY-4.0; attribution given on the poster [7] and in the memo. Its card notes that model outputs follow the Llama 3.1 license, which allows research use.
> - **TRAIL:** not used.
> - **Own runs:** ours. Logs were checked for secrets before committing (the converter warns; the one hit was the variable name `OPENWEATHER_API_KEY`). They contain the recording laptop's Windows username in file listings, which is not a secret.
> - **Synthetic:** not built.
>
> The team repo is public. The converted sets (about 13 MB) are committed under `out/`; this is allowed by both licenses with attribution. Raw downloads (`raw/`) stay local.

---

## Failure catalog — NOT STARTED (optional)

How to fill it: `python catalog.py raw/rootse` writes a CSV with each run's human `failure_reason` and its decisive step. Give each row a short pattern name, then `catalog.py --summarize` counts patterns and gives one real example each. Starting patterns: repeated_fix, edits_test, missing_resource, wrong_location, premature_submit, task_drift. Needs the local `raw/rootse` download.

---

## Internal design — DONE

> Standard-library Python only; no model or tokenizer. `schema.py` holds the formats and the shared step layout (`render_step`: thinking, then `[action] <command>`, then `[observation] <output>`).
>
> - **Converters**, one per source: `converters/rootse.py`, `converters/nebius.py`, `converters/agent_log.py` (Claude Code logs), and `converters/trail.py` (stub). All three real converters use the same step layout and the same neutral finish text ("Agent submitted its changes."), so a detector cannot tell the sources apart by format. `agent_log.py` also drops the `/exit` and Esc leftovers that end a run, keeps Claude Code's question menu as plain text, and warns on possible secrets.
> - **`split.py`** assigns work folders to calibration, dev and test by origin and writes `out/MANIFEST.json`. `--verify` checks the frozen files; `--add` records new sets and refuses if a frozen file changed; `--plan` refuses to rebuild once `out/` is frozen.
> - **`interleave.py`** merges single-agent sessions on a seeded schedule, retags agents and remaps `from_event`. Random mode builds the Q4 mixes; anchored mode (`--anchor`, `--partners`) hides each own run inside a long clean run, with shuffled tags, for `test_own_mix`.
> - **`handcheck.py`** lists the RootSE dev runs, shows each around its marked event, and summarizes the hand-check worksheet.
> - **`validate.py`** checks every folder; **`show.py`** prints a scenario with event numbers for hand-labelling; **`own_tasks/`** holds the nine trap tasks and the runbook.
>
> Conversion rules: one dataset step becomes one output event; each event is capped at 1,500 characters (about 375 tokens, so a 2,048-token window holds about 5 events; kept on purpose, Dec 1); gold patches, failing-test lists and failure reasons never enter the stream.

---

## Depends on — DONE

> Nothing from other parts. Hands off, all in `data/out/`: `dev/` (Alex, prompt tuning), `calibration/` (Nora, used Dec 1; must not change without re-running AWQ), `test_real/` and the Q4 mixes (frozen Dec 5), and `test_own/` + `test_own_mix/` (Dec 5).

## How to test it alone — DONE

> `python make_samples.py && python validate.py samples` checks the format on hand-written data. `python validate.py out/calibration out/dev out/test_real out/test_own --splits` checks every set against 3.1.1 and 3.1.2 (consecutive indices; one start per agent and nothing after its finish; one label per agent; needs_attention agrees with the case; from_event only when needed, pointing at an output or finish event of the same agent) and that no run or task is in two sets. `python validate.py out/test_own_mix` checks the mixes. `python split.py --verify out` confirms nothing changed since the freeze.

## Quality checks — DONE

> - **Done:** the validator warns when an implicit agent sounds stuck and when a finish event gives the outcome away.
> - **Done:** source-cue control (Alex, Dec 1). A rule that alerts at 40+ events and reads no text flags 82% of problem agents and 81% of clean agents on `test_real`, i.e. no better than chance (it was 82% vs 14% before the fixes). The one remaining source difference, the model that wrote the run (Llama-based for clean; Claude, GPT, Gemini, Qwen3-Coder for failed), cannot be fixed with these datasets, so results are also reported by model.
> - **Done:** own-run length. Own runs are 5–9 events (about 1k tokens), so alone they never overflow the 2,048-token window, and explicit runs end right at the question. `test_own_mix` fixes both: every explicit question lands 3.5k–19k tokens into the stream (median about 8k), and the run's tag is shuffled (agent A in 14 scenarios, B in 16).
> - **Done (Dec 9):** RootSE hand-check of the 18 dev runs (Label mapping § Hand-check result).
> - **Done (Dec 9):** **Clean-run check (Dec 9, 10 of 17 clean dev runs, `handcheck.py clean-*`).** Clean means the issue was solved, not that nothing went wrong: 9 of 10 solved runs contain a moment a watcher would flag by the same rule, usually a loop while testing the fix (the same error after a fix, or the same commands repeated for dozens of events; one run repeats five commands for about 140 events). Only 1 of 10 is calm throughout. So some alerts on clean agents are reasonable, and false-positive rates on clean agents overstate the detector's error. Labels were not changed (the sets are frozen); the result is reported instead. First pass by Claude; Moses then checked all 10 runs by hand. Worksheet: `handcheck/clean_dev.csv`.

## Final numbers — DECIDED

> `test_real`: 72 implicit + 42 clean (fewer clean runs than first planned: only 62 solved nebius runs had 20+ steps before the 1,533-run pool was used for length matching). `dev`: 18 + 17 (5 dev runs dropped because their task is also in the test set). `calibration`: 128. `test_own`: 7 explicit + 8 resolved. `test_own_mix`: 30 scenarios (14 explicit, 16 resolved and 30 clean agents). The 2 RootSE runs over about 32k tokens stay in `test_real`; in full mode the run stops and records the length reached (3.3.5). Streams in `test_real` run about 4k–37k tokens (median about 15k, estimated as characters ÷ 4).

---

## Status

> **Dec 5:** All sets built and frozen: `calibration`, `dev`, `test_real`, `test_real_mix2`, `test_real_mix3`, `test_own`, `test_own_mix`.
>
> **Findings for the memo:**
> - Length matching removed the length cue (82% vs 81%).
> - Claude Code fixes problems that block its own task (broken import, renamed helper, messy CSV → resolved) but stops and asks about anything outside it, even an easy fix like a flaky test (→ explicit). Explicit cases were easy to get; resolved ones needed traps inside the agent's own task.
> - Own runs are short; mixing them into long real runs is what makes them a test of the streaming cache.
>
> **Dec 9:** RootSE hand-check done: 6 of 18 dev failures are invisible in the log; visible ones show a median of 6 events after RootSE's mark.
>
> **Dec 9:** clean-run check done: 9 of 10 solved clean runs contain a moment a watcher would flag, so clean-agent false positives overstate the detector's error.
>
> **Remaining:** none for the data part. Optional and dropped: failure catalog, synthetic sessions.
