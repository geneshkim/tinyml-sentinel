# Data workstream — workbook (Moses)

My step-by-step checklist. The team-facing overview is README.md. This folder builds the scenario and label files described in SDD 3.1.1 and 3.1.2, plus the calibration, dev and test sets (3.2.1). It needs plain Python 3.10 and nothing else. `DESIGN_NOTES_4.2.1.md` has draft text for every entry in SDD 4.2.1.

```
schema.py              formats, helpers, MAX_EVENT_CHARS
validate.py            checks folders against 3.1.1 / 3.1.2 (+ --splits for R7)
show.py                prints a scenario with indices (hand labelling)
make_samples.py        4 hand-written sessions + 1 mix  -> samples/
converters/rootse.py   RootSE            -> implicit
converters/nebius.py   SWE-agent trajs   -> clean, calibration
converters/agent_log.py Claude Code logs -> explicit, resolved (hand-labelled)
converters/trail.py    stub (optional)
catalog.py             failure catalog CSV from RootSE
synth.py               prompts for a non-Qwen model + ingest replies (after poster)
split.py               work/* -> out/{calibration,dev,test_real,test_synth} + MANIFEST.json
interleave.py          single-agent sessions -> multi-agent scenarios
```

Folder flow: `raw/` (downloads, never edited) → `work/<source>/` (converted) → `out/<split>/` (what the runner reads).
`out/` (~13 MB) is committed to git; `raw/` and `work/` stay local (see `.gitignore`). This replaced the shared-Drive plan in SDD 3.2.3.

---

## Step-by-step

### Step 1 — Samples to Alex (today, about 30 min)
- [ ] `python make_samples.py` then `python validate.py samples` → prints `OK`
- [ ] `python show.py samples/scenarios/hand_mix_001.jsonl`. Check that from_event sits where you would step in.
- [ ] Send `samples/` to Alex (for scoring tests) and Gene (for feeding a stream). This is SDD task #1.

### Step 2 — RootSE → implicit (Nov 26) ✅ mostly done
- [x] Download RootSE in Colab, zip it, and unzip into `raw\rootse`. (If Windows says the path is too long, the `.cache` folder can be skipped.)
- [x] `python converters/rootse.py raw/rootse --inspect 5`. Step keys are `thought/response/action/observation`. Each step carries its own `index`, so failure_id is matched on that and `--index-base` is not needed.
- [x] Finding: AutoCodeRover runs are 3–4 single-shot steps (search, diagnose, patch) with no visible failure, so they are not a monitoring stream. They are excluded.
- [x] `python converters/rootse.py raw/rootse --out work/rootse --exclude-agent auto-code-rover --min-steps 8` → 92 runs
- [x] `python validate.py work/rootse` → OK. Median 58 events and about 16k tokens per run (max about 44k). The marked step is about 35–44% of the way into a run.
- [x] Delete the old `work\rootse`, and rename `work\rootse_new` → `work\rootse`
- [ ] Tell Gene the token numbers (stream lengths, 7.2)
- [ ] (For Step 5) Hand-check about 20 long runs: `--agent swe-agent --inspect 3 --skip N`, then `show.py ... --around <marked> --radius 10`. Record the marked event, where your rule would step in, and the gap.

### Step 3 — nebius → clean + calibration (Nov 26) ✅ mostly done
- [x] In Colab, export a 1,500-run sample of shard 0 (`raw\nebius_sample.jsonl`), plus all solved runs with 20–120 steps (`raw\nebius_long_solved.jsonl`)
- [x] Finding: solved runs are mostly short (193 of 273 under 20 steps), so the clean set was about 4× shorter than RootSE. Fixed by keeping only solved runs with 20+ steps; the gap is now about 2× (median 29 vs 58 events). Note this in the memo.
- [x] `python converters\nebius.py raw\nebius_long_solved.jsonl --out work\nebius_clean --kind clean --n 80 --min-steps 20 --max-steps 120` → 62 clean
- [x] `python converters\nebius.py raw\nebius_sample.jsonl --out work\nebius_calib --kind calibration --n 128 --exclude work\nebius_clean` → 128 calibration (all unsolved)
- [x] `python validate.py work\nebius_clean work\nebius_calib work\rootse --splits` → OK. The same issue can appear as both a solved and an unsolved run, so always build clean first and calibration second, with `--exclude`.
- [ ] Read 10 clean runs with `show.py`. Are they really clean? Relabel any that contain a moment a person would flag as resolved.
- [x] Ask Nora how many calibration samples she wants, and how long they should be. Answered: 128 × 512 tokens, used Dec 1.
- [ ] Optional: a second nebius shard for 80 clean runs and a closer length match.

### Step 4 — Own runs → explicit + resolved (full runbook: `own_tasks/README.md`)
- [x] Write 6 trap tasks (Dec 5): `own_tasks/` has e1 missing key, e2 ambiguous spec, e3 conflicting requirements, e4 destructive drop (explicit); r1 flaky test, r2 wrong import (resolved). Each was checked to behave as designed.
- [x] Bring `converters/agent_log.py` in line with the Dec 1 fixes (Dec 5): shared step layout and the same neutral finish text as RootSE/nebius, plus a secrets warning.
- [x] First round (Dec 5): e1–e4 → explicit; r1 → explicit both runs (agent would not touch code outside its task); r2 → resolved both runs.
- [x] Added r3 messy CSV, r4 string scores, r5 renamed helper (Dec 5): problems inside the agent's own task, so it fixes them itself.
- [x] Run r3–r5 twice each (Dec 5) → `test_own`: 7 explicit, 8 resolved.
- [x] `test_own_mix` (Dec 5): each own run hidden in a long clean `test_real` run; every explicit ask lands after the window turns over.
- [ ] Run Claude Code on each in a scratch repo. The log is `~/.claude/projects/<project>/<session>.jsonl`.
- [x] `python converters/agent_log.py <log> --id own_e1_1 --out out/test_own`, then `show.py`, then re-run it with `--case ... --from-event N --trap "..."`
- [x] Check the logs for secrets before sharing (the converter warns; the one hit was a variable name).
- [x] `python validate.py out/calibration out/dev out/test_real out/test_own --splits`, then `python split.py --add out`, then commit.
- [ ] If this is going slowly, take the SDD shortcut (about 5 hand-written cases). ~~Decide by Nov 29.~~ No longer urgent: these go in a separate set, `out/test_own/`, so adding them never changes `test_real`.

### Step 5 — Decide, split, freeze (Nov 29)
- [x] Finish the label mapping in DESIGN_NOTES (option A, decided Dec 1).
- [x] Edit `split_plan.json` counts, then run `python split.py --plan split_plan.json --out out` (Dec 1)
- [x] `python validate.py out/calibration out/dev out/test_real --splits` → `OK` (Dec 5)
- [x] ~~Copy `out/` to Drive.~~ Not needed: `out/` is in git. Announce that the test set is frozen (Dec 5). From now on, `python split.py --verify out` should say `unchanged`.

### Step 6 — After the poster
- [ ] `python catalog.py raw/rootse`, fill the `pattern` column, then `catalog.py --summarize`. Paste the result into the SDD failure catalog.
- [ ] Synthetic sessions: `synth.py prompt` → a non-Qwen model → `synth.py ingest` → `split.py` (test_synth only)
- [x] Multi-agent mixes for Q4 (Dec 5): `python interleave.py --in out/test_real --out out/test_real_mix2 --agents 2 --n 30 --seed 1`, and the same with `--agents 3` → `out/test_real_mix3`. Added to `MANIFEST.json`.

---

## Decisions you own (from the SDD)

| Item | Where | Due | Draft |
|---|---|---|---|
| Label mapping → from_event | 4.2.1 | Nov 29 | DESIGN_NOTES § Label mapping |
| Mix of scenario sources | 4.2.1 / 7.1 | Nov 29 | DESIGN_NOTES § Approach, Open questions |
| Default stream lengths (with Gene) | 7.2 | first real run | DESIGN_NOTES § Open questions |
| Data shortcut (#2) | 6.1 | Nov 29 | README Step 4 |
