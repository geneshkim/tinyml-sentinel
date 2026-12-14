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
| `demo/` | A status board that replays recorded agent logs through the check: [57-second video](https://drive.google.com/file/d/1YGlTdY6RUqBL010oXRm6h9Ja87_Aw9um/view?usp=sharing) (also in the repo: [`demo/video/sentinel_demo.mp4`](demo/video/sentinel_demo.mp4)) | Alex Xu | [`demo/README.md`](demo/README.md) |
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

All evaluation sets are in `data/out/` and frozen: every file's hash is in
`data/out/MANIFEST.json`, and `python split.py --verify out` (run in `data/`)
prints `unchanged`. Sets whose names start with `dev` are tuning data; sets
whose names start with `test` are reporting data and were never used to choose
a prompt or a threshold. `calibration` was used only to quantize the model.

The sets, their formats, label rules, caveats and licences are described in
[`data/README.md`](data/README.md).

Sources: [RootSE](https://huggingface.co/datasets/dengdan1999/RootSE) (MIT) and
[nebius/SWE-agent-trajectories](https://huggingface.co/datasets/nebius/SWE-agent-trajectories)
(CC-BY-4.0), plus our own Claude Code runs on trap tasks (`data/own_tasks/`).

## License

Code: MIT (see `LICENSE`). `streaming/` adapts MIT HAN Lab's StreamingLLM, whose licence is kept in `streaming/STREAMING_LLM_LICENSE.txt`. Data: RootSE is MIT and the nebius trajectories are CC-BY-4.0; our own runs and labels are released under the same MIT licence.
