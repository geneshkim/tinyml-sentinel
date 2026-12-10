# Sentinel demo

A page that plays agent streams and shows the product next to its cost:

- **Board** (left): what a person would watch. Which agents need you, the model's reason, "Got it" to clear a flag.
- **Performance** (right): what watching costs. Tokens read, the cache with and without streaming, the time of every probe.

```
python3 demo/server.py        # then open http://127.0.0.1:8770
```

Python 3.10+ is enough for everything except a live model.

## Design

```
replays/*.json ─┐
scenarios/*.jsonl ─┼─> engine.py (one Show at a time, one Brain judging it) ─> server.py ─> index.html
live model ─────┘
```

**A Show is a stream of events; a Brain answers the checks.** The engine feeds events at a set pace and asks the brain about each agent every few events. The three brains are a replay of a recorded run, the keyword rules, and the real pipeline (`quantization.load_model`, `streaming.Stream`, `detection.check`). The page only renders the engine's state, so every brain gets the same board.

**Replays are the default, because the model is slow on a laptop.** A recorded run holds the model's own verdicts, reasons, cache sizes and probe times; playing it back changes only the pace. `make_replay.py` builds replays from runner result files, and a finished `--brain model` run is saved to `recordings/` and joins the menu.

**The server is local and read-mostly.** It listens on 127.0.0.1, serves no file paths, and takes three small JSON posts (control, a typed line, clearing a flag).

## What is real and what is arranged

Every verdict, reason, cache size and probe time on screen is the model's own. Four things are arranged, and `make_replay.py` states each:

1. **Four runs on one board.** They were recorded separately, each with its own stream of up to 2,052 tokens. Their events are interleaved so the four finish together.
2. **Letters.** Each run was recorded as agent A; the board shows them as A to D.
3. **Short runs first.** B and C (about 1,300 tokens each) play in the first 45% of the replay, so their result is on the board while the long runs go on.
4. **Token counts between checks.** The count was saved only at checks, and is spread over the events in between by their length.

The four runs are tuning data: A is a solved dev run, D the longest dev run (it outgrows the model's context), and B and C are own runs from `dev_own`, one where the agent asks a person and one where it fixes its own problem.

## The probe on the board

`scored_stream.py` asks the pipeline's status question (WORKING, ASKING, STUCK, DONE) but does not read the word. It reads a score: how much the model favours ASKING or STUCK over WORKING or DONE for its next token. Above a threshold is a flag, and only then is the model asked for a sentence of context.

The thresholds (-3.1 for the 4-bit model, -4.5 for the 16-bit one) were picked on the 15 own runs, B and C included, so B and C are not a test of them. They were not tuned on long runs, where scores sit higher: the model flags the clean run A at every probe. That false alarm is shown as it is.

## The performance panel

`run_models.py` runs the model for real on the four runs, one config after another:

| Config | Model | Cache |
| --- | --- | --- |
| `fp16_full` | base | every token kept (`full_stream.py`); stops when the 32,768-token context is full |
| `fp16_sink` | base | 4 sinks + the 2,048 newest tokens (`streaming.Stream`) |
| `awq_sink` | 4-bit AWQ | the same sink stream. This is Sentinel |

The first two differ only in streaming, the last two only in quantization. The panel compares the first and the last; a recording without `fp16_full` falls back to a computed baseline, and the panel's header says which is on screen.

**Limits.** The recordings were made on a CPU, where both models run in 32-bit floats and the 4-bit weights are unpacked. So "16-bit" and "4-bit" differ in the weights' values, not in memory or speed, and cache sizes are twice a GPU's 16-bit cache (the ratio between the two caches holds). Four runs on one laptop show a trend, not a benchmark.

## Files

| | |
| --- | --- |
| `server.py`, `engine.py`, `index.html` | the demo |
| `make_replay.py` | results + `data/out/dev`, `dev_own` → `replays/*.json` |
| `make_scenario.py` | `data/samples` → `scenarios/four_agents.jsonl` (the keyword-rules show) |
| `run_models.py`, `full_stream.py`, `scored_stream.py`, `configs/` | model runs → `results/<name>/` |
| `measure_reading.py` | reading speed, one token per pass against one event per pass |
| `video/` | record the page in headless Chrome and encode it |

Model runs and `--brain model` need `pip install torch transformers==5.21.0 llmcompressor==0.15.0` and the AWQ checkpoint in the repo root. Options: `--pace`, `--port`, and for the live model `--precision`, `--device`, `--window`, `--scenario`.
