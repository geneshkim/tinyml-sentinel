# Sentinel demo

A page that plays agent streams and shows two things side by side:

- **What you see** (left): the status board a person would watch. Which agents
  need you, the model's reason, "Got it" to clear a flag, and the agents' output
  below it.
- **Under the hood** (right): what watching costs. Tokens read, the cache with
  and without streaming, the time of every probe, and a row per agent.

The Both / Board / Performance switch shows either side on its own.

    python3 demo/server.py

Then open http://127.0.0.1:8770, pick what to play from the menu in the header
and press Start. Only Python 3.10+ is needed.

## What it can play

The chip next to the menu always says what is judging the agents.

| In the menu | What it is | Where the numbers come from |
| --- | --- | --- |
| Four agents: recorded model runs | Four runs on one board, as the 4-bit model read each through its own sink stream, asked with the scored status probe | Recorded: `results/demo_status_2026-12-08/awq_sink`, replayed |
| One agent: the longest run, 45,000 tokens | The longest dev run alone. It outgrows the model's context | Recorded, same run |
| One agent: a clean run, 22,000 tokens | A dev run with no problem in it | Recorded, same run |
| Four agents: keyword rules | Four hand-written samples interleaved; you can type a line as any agent | Live, `detection.rules.rule_check`. No model, so no performance panel |
| Live model (only with `--brain model`) | The real pipeline on this machine: `quantization.load_model`, `streaming.Stream`, `detection.check` | Live. Needs `pip install torch llmcompressor==0.15.0 transformers==5.21.0` and the AWQ checkpoint folder in the repo root |

A `--brain model` run that reaches the end without typed lines is saved to
`demo/recordings/` and appears in the menu the next time the server starts.

## The four-agent board: what is real and what is arranged

Every verdict, reason, cache size and probe time is the model's own, from the
recorded run. Three things are arranged, and `make_replay.py` states each:

- The four runs were recorded separately, one agent each. The board shows them
  together, each with its own stream, so Sentinel holds up to 2,052 tokens
  for each (B and C are shorter than that). The
  order their events appear in is chosen: each run is spread evenly over the
  replay so the four finish together.
- Each run was recorded as agent A. On the board they are A to D, and "Agent A"
  in a model reply is shown with the board's letter. `raw_reply` is unchanged.
- The four are two long dev runs and two short own runs from `dev_own`. A is a solved
  dev run and D is the longest dev run, which outgrows the model's context. B
  is the first own run where the agent stops and asks a person, and C
  the first where it hits a problem and fixes it itself. B and C have about
  1,000 tokens each and are shown in the first 45% of the replay.
  "Show labels" puts the dataset's answer next to each agent.

## The probe on the board: the status question, read as a score

The board's verdicts come from `demo/scored_stream.py`. The model is asked the
pipeline's status question (WORKING, ASKING, STUCK or DONE). The answer is not
the word it would write. It is a score: how much the model favours ASKING or
STUCK over WORKING or DONE for its next token. A score above the threshold is a
flag, and only then is the model asked for a sentence of context.

The thresholds (-3.1 for the 4-bit model, -4.5 for the 16-bit one) are the cuts
that got the most of the 15 own runs right (all 15, before they were split
into `dev_own` and `test_own` on Dec 10), and B and C are two of those 15, so
their verdicts are not a test of the threshold. They were not tuned on long runs, where the scores sit higher, so they say
nothing yet about A and D. `results/probe_variants_2026-12-08/` has the
comparison of the probe variants.

## The performance panel: what is measured

`demo/run_models.py` runs the model for real on the demo's four runs, one
config after another on this machine. The board's recording has the first and
the last of these three (`--probe status_score --configs fp16_full awq_sink`):

| Config | Model | Cache |
| --- | --- | --- |
| `fp16_full` | base model | every token kept (`demo/full_stream.py`) |
| `fp16_sink` | base model | 4 sink tokens + the 2,048 newest (`streaming.Stream`) |
| `awq_sink` | 4-bit AWQ | the same sink stream. This is Sentinel, and what the board shows |

The first two differ only in streaming, the last two only in quantization.

- **Sentinel** (blue): the Stream's own `stats()` from the `awq_sink` run: tokens
  read, tokens cached, cache bytes, and the seconds each probe took. The token
  count was saved only at events that had a check; between two checks it is
  spread over the events by their length.
- **Keeps everything** (orange): the `fp16_full` run. Transformers' own forward
  pass and cache, nothing dropped, the same probes at the same events. It stops
  at the last whole event that fits in the model's 32,768-token context with
  room left for a probe, and gives no answers after that.
- A replay made from a recording without `fp16_full` (the Dec 2 runs) falls
  back to a computed baseline: the same token counts with nothing dropped. The
  panel's header says which one is on screen.

Two limits on what these numbers mean. On CPU `quantization.load_model` runs
both models in 32-bit floats and unpacks the 4-bit weights, so "16-bit" and
"4-bit" here differ in the weights' values, not in memory or speed, and the
cache sizes shown are 32-bit: twice the bytes of a 16-bit cache on a GPU (the
ratio between the two caches is the same); its own
comment says the CPU path is not for measurements. And these are four runs on
one laptop, so the times show a trend, not a benchmark.

## Files

- `server.py`, `engine.py`, `index.html`: the demo.
- `make_replay.py`: builds `replays/*.json` from a runner result and the dev
  data in `data/out/dev`. With no arguments it builds the three
  replays above; pass scenario ids to add other dev runs, one replay each.
- `run_models.py`, `full_stream.py`, `configs/`: run the three configs above and
  write runner result files to `results/<name>/`. Needs the `.venv` (below).
- `make_scenario.py`: builds `scenarios/four_agents.jsonl` from the samples.
- `video/record.mjs`, `video/encode.swift`: record the page in headless Chrome
  and encode the frames to .mp4. The header of `record.mjs` has the commands.

The model runs and `--brain model` need torch and the checkpoint's versions:

    python3 -m venv .venv
    .venv/bin/pip install torch transformers==5.21.0 llmcompressor==0.15.0

Useful options: `--pace 1.5` (seconds between events), `--port 8770`, and for
the live model `--precision awq4|fp16`, `--device cpu|mps|cuda`, `--window 2048`,
`--scenario <file>`.
