# Sentinel

An always-on, quantized StreamingLLM supervisor for parallel coding agents
(MIT 6.5940 TinyML and Efficient AI Computing, Project 6). Team: Alex Xu,
Nora Alshareef, Gene Kim, Moses Sun. Proposal: `sentinel_proposal.pdf`.

## Data (`data/`, owner Moses Sun)

Status, **Dec 5**: all evaluation sets are built and frozen. Every file's hash is
in `data/out/MANIFEST.json`; `python split.py --verify out` (run in `data/`)
prints `unchanged`. **Dec 10**: the 15 own runs were split by trap task into
`dev_own` (tuning) and `test_own` (reporting); see `data/README.md`.

| Set | Contents | Use |
|---|---|---|
| `data/out/calibration/` | 128 unsolved nebius runs | AWQ calibration only (used Dec 1); never scored |
| `data/out/dev/` | 18 implicit + 17 clean | Prompt tuning |
| `data/out/test_real/` | 72 implicit + 42 clean | Headline results |
| `data/out/test_real_mix2/`, `test_real_mix3/` | 30 scenarios each, 2 or 3 agents | Q4 (sink mode only) |
| `data/out/dev_own/` | 3 explicit + 4 resolved own Claude Code runs (tasks e1, e4, r2, r3) | Tuning |
| `data/out/dev_own_mix/` | 14 scenarios: each `dev_own` run inside a long clean `dev` run | Tuning |
| `data/out/test_own/` | 4 explicit + 4 resolved own Claude Code runs (tasks e2, e3, r1, r4, r5) | Short single-agent runs |
| `data/out/test_own_mix/` | 16 scenarios: each `test_own` run inside a long clean run | Main explicit/resolved result |

Full details (format, label rules, caveats, licenses): [`data/README.md`](data/README.md).
How it was built: [`data/WORKBOOK.md`](data/WORKBOOK.md). Text for SDD 4.2.1:
[`data/DESIGN_NOTES_4.2.1.md`](data/DESIGN_NOTES_4.2.1.md).

Sources: [RootSE](https://huggingface.co/datasets/dengdan1999/RootSE) (MIT) and
[nebius/SWE-agent-trajectories](https://huggingface.co/datasets/nebius/SWE-agent-trajectories)
(CC-BY-4.0), plus our own Claude Code runs on trap tasks (`data/own_tasks/`).
