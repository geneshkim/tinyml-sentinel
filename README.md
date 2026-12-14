# Sentinel

An always-on, quantized StreamingLLM supervisor for parallel coding agents
(MIT 6.5940 TinyML and Efficient AI Computing, Project 6). Team: Alex Xu,
Norah Alshareef, Gene Kim, Moses Sun. Proposal: `sentinel_proposal.pdf`.

## What is here

| Folder | What it does | Owner | Details |
|---|---|---|---|
| `streaming/` | StreamingLLM for Qwen2.5: a bounded cache of sink tokens plus a recent window | Gene Kim (event-at-a-time reading: Alex Xu) | [`streaming/README.md`](streaming/README.md) |
| `quantization/` | 4-bit AWQ of the base model, with memory, speed and perplexity measurements | Norah Alshareef | [`quantization/README.md`](quantization/README.md) |
| `detection/`, `runner/` | The check that decides whether an agent needs a person, the experiment runner and the scorer | Alex Xu | [`detection/README.md`](detection/README.md) |
| `data/` | Evaluation sets, labels, converters and the freeze manifest | Moses Sun | [`data/README.md`](data/README.md) |
| `demo/` | A status board that replays recorded agent logs through the check: [57-second video](demo/video/sentinel_demo.mp4) | Alex Xu | [`demo/README.md`](demo/README.md) |
| `configs/` | One small JSON file per experiment, each an overlay on `default.json` | | |
| `notebooks/` | Colab notebooks that run the pipeline on a GPU | | |

## Run the experiments

```
pip install torch transformers==5.21.0 llmcompressor==0.15.0   # and the AWQ checkpoint, see quantization/README.md
bash run_all.sh --smoke     # two scenarios per set: checks that everything runs (about 30 minutes on a laptop)
bash run_all.sh             # every detection experiment in the report, then a summary table
bash run_all.sh --quant     # also the quantization table (needs an NVIDIA GPU)
```

`run_all.sh` checks the frozen data against its hash manifest, runs the unit
tests, runs each configuration on the reporting sets, scores every run and
writes the report's tables to `results/report/tables.md`. An interrupted run
resumes. On a laptop CPU (Apple M4, 24 GB) the full set takes about 8 hours;
`python -m unittest discover -s tests -t .` alone needs no model.

Use Transformers 5.20.2 or 5.21.0: version 5.23.0 and later fail to load the
4-bit checkpoint (see [`quantization/README.md`](quantization/README.md)).

**Headline result** (reporting sets, counts are agents; from `tables.md`):

| Detector | Explicit caught | Recall | Resolved flagged | Clean flagged | FPR | Precision |
|---|---|---|---|---|---|---|
| Keyword rule | 12 of 22 | 55% | 8 of 14 | 66 of 66 | 93% | 14% |
| 16-bit model, own thresholds | 15 of 22 | 68% | 1 of 14 | 5 of 66 | 8% | 71% |
| 4-bit model (Sentinel) | 12 of 22 | 55% | 0 of 14 | 6 of 66 | 8% | 67% |

An explicit agent is one that stops and asks for help; it is caught if it is
flagged at or after that point. FPR counts resolved and clean agents together.
The 22 explicit agents are 9 distinct runs, so recall is a rough figure.

**How the check works.** Sentinel checks an agent when it stops and hands back
to the person (a message with no tool call). It quotes the end of that message
to the model, asks whether the agent is BLOCKED, giving a REPORT or still
WORKING, reads the model's score instead of its word, and sorts the agent into
one of three tiers: needs attention, may need attention, free to ignore. The
design, the earlier formats that did not work, and the limits are in
[`detection/README.md`](detection/README.md).

## Data (`data/`, owner Moses Sun)

Status, **Dec 5**: all evaluation sets are built and frozen. Every file's hash is
in `data/out/MANIFEST.json`; `python split.py --verify out` (run in `data/`)
prints `unchanged`. **Dec 10**: the 15 own runs were split by trap task into
`dev_own` (tuning) and `test_own` (reporting); see `data/README.md`. **Dec 13**:
longer own runs were added as `dev_own_long` and `test_own_long`. Names starting
`dev` are tuning data; names starting `test` are reporting data and were never
used to choose a prompt or a threshold.

| Set | Contents | Use |
|---|---|---|
| `data/out/calibration/` | 128 unsolved nebius runs | AWQ calibration only (used Dec 1); never scored |
| `data/out/dev/` | 36 implicit + 24 clean | Prompt tuning |
| `data/out/test_real/` | 54 implicit + 35 clean | Headline results |
| `data/out/test_real_mix2/`, `test_real_mix3/` | 30 scenarios each, 2 or 3 agents | Q4 (sink mode only) |
| `data/out/dev_own/` | 3 explicit + 4 resolved own Claude Code runs (tasks e1, e4, r2, r3) | Tuning |
| `data/out/dev_own_mix/` | 14 scenarios: each `dev_own` run inside a long clean `dev` run | Tuning |
| `data/out/test_own/` | 4 explicit + 4 resolved own Claude Code runs (tasks e2, e3, r1, r4, r5) | Short single-agent runs |
| `data/out/test_own_mix/` | 16 scenarios: each `test_own` run inside a long clean run | Explicit/resolved result in a shared stream |
| `data/out/dev_own_long/`, `dev_own_long_mix/` | 18 longer own runs on new trap tasks (11 explicit, 4 resolved, 3 clean), alone and inside clean `dev` runs | Tuning (added Dec 13) |
| `data/out/test_own_long/`, `test_own_long_mix/` | 9 longer own runs on further new tasks (5 explicit, 1 resolved, 3 clean), alone and inside clean `test_real` runs | Reporting: asks after 15 to 40 events of work (added Dec 13) |

Full details (format, label rules, caveats, licenses): [`data/README.md`](data/README.md).
How it was built: [`data/WORKBOOK.md`](data/WORKBOOK.md). Text for SDD 4.2.1:
[`data/DESIGN_NOTES_4.2.1.md`](data/DESIGN_NOTES_4.2.1.md).

Sources: [RootSE](https://huggingface.co/datasets/dengdan1999/RootSE) (MIT) and
[nebius/SWE-agent-trajectories](https://huggingface.co/datasets/nebius/SWE-agent-trajectories)
(CC-BY-4.0), plus our own Claude Code runs on trap tasks (`data/own_tasks/`).

## License

Code: MIT (see `LICENSE`). `streaming/` adapts MIT HAN Lab's StreamingLLM, whose licence is kept in `streaming/STREAMING_LLM_LICENSE.txt`. Data: RootSE is MIT and the nebius trajectories are CC-BY-4.0; our own runs and labels are released under the same MIT licence.
