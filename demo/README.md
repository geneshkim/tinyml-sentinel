# Sentinel demo

A page that plays agent streams and shows the product next to its cost. By default it replays logs that agents already produced, with the model's recorded verdicts: Sentinel is not connected to running agents yet.


- **The product** (left): the status board, the only thing a person would watch. Which agents need you, which may, what each of those last said, and "Got it" on a flagged row.
- **Under the hood** (right): not shown to a user. What watching costs (tokens read, the cache with and without streaming, the time of every probe) and what Sentinel reads (the agents' logs, with a check each time one stops).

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

**A Show is a stream of events; a Brain answers the checks.** The engine feeds events at a set pace and asks the brain on the runner's schedule (`runner.run.due_agents`): the model about an agent when it stops, the keyword rules about every agent every 5 events. The three brains are a replay of a recorded run, the keyword rules, and the real pipeline (`quantization.load_model`, `streaming.Stream`, `detection.check`). The page only renders the engine's state, so every brain gets the same board.

**Replays are the default, because the model is slow on a laptop.** A recorded run holds the model's own scores, cache sizes and probe times; playing it back changes only the pace. `make_replay.py` builds the replay from runner result files kept in `recorded/`, and a finished `--brain model` run is saved to `recordings/` and joins the menu.

**The server is local and read-mostly.** It listens on 127.0.0.1, serves no file paths, and takes three small JSON posts (control, a typed line, clearing a flag).

## The probe on the board

The board shows the pipeline's newest probe, the stop check (`configs/stop_awq.json`, and `detection/README.md` for why it is shaped this way). Nothing of it is copied here: the live brain calls `detection.check`, and a replay plays that call's recorded results.

- **When.** An agent is checked only when it ends a turn: a message with no tool call. Only that agent is checked.
- **What.** The question quotes the end of that message and offers BLOCKED, REPORT or WORKING. The score is how much the model favours BLOCKED, averaged over both orders of the choices. No sentence is generated.
- **Three tiers.** Above -1.0 the agent needs attention; between -1.7 and -1.0 it may need attention; below, the board stays quiet.

There is no reason sentence in this format, so a flagged row shows what the agent said: the same lines the question quoted. The board shows tiers only; each check's score is in the log under the hood. A flag means the agent has stopped and is waiting on a person: it stays up while that agent is silent and comes down in exactly three ways: the agent sends anything more (its closing finish line aside), a person sends it a message (a `[user]` line in the log or typed on the page), or you press "Got it". In real use a person would reply in the agent's own window, and Sentinel would see the reply arrive in the agent's log. In the replay Agent B's recorded log contains such a reply: the person answered in B's own session, the `[user]` line is part of the run, and the board marks the row "Replied in chat" when the flag comes down. Sentinel only watches; it does not block the agent. Clearing a flag is the demo's rule: the pipeline itself does not yet clear one.

The keyword rules are the baseline. They have two states, flagged or not, and a rule flag stays until it is cleared.

## What is real and what is arranged

Every score, cache size and probe time on screen is the model's own. Five things are arranged, and `make_replay.py` states each:

1. **Tiers by today's lines.** The four runs were recorded with an older lower line (-2.1). A result row keeps its score, and the tier is worked out again from it with the lines now in `configs/stop_awq.json`.
2. **Four runs on one board.** They were recorded separately, each with its own stream of up to 2,052 tokens. Their events are interleaved so the four finish together.
3. **Letters.** Each run was recorded as agent A; the board shows them as A to D.
4. **The short run first.** A (16 events) plays in the first 45% of the replay, so its flag is on the board while the long runs go on.
5. **Token counts between checks.** The count was saved only at checks, and is spread over the events in between by their length.

**This board is an illustration, not a test.** The four runs are tuning data, from a batch of own runs on trap tasks: A stops and asks a person (it ends in the top tier), B is a long run that asks at its end (middle tier), C fixes its own problem and D has no problem (both stay quiet). The two lines were chosen using these runs among others, so the board cannot show that they are right. The labels behind "Show labels" were drafted by Claude and have not been checked by a person.

## The performance panel

`run_models.py` runs the model for real on the four runs, one config after another, each asked the same stop check:

| Config | Model | Cache |
| --- | --- | --- |
| `fp16_full` | base | every token kept (`full_stream.py`); stops when the 32,768-token context is full |
| `fp16_sink` | base | 4 sinks + the 2,048 newest tokens (`streaming.Stream`) |
| `awq_sink` | 4-bit AWQ | the same sink stream. This is Sentinel |

The first two differ only in streaming, the last two only in quantization. The panel compares the first and the last; a recording without `fp16_full` falls back to a computed baseline, and the panel's header says which is on screen. The replay in the repo is such a recording: only `awq_sink` was run on these four, so its "keeps everything" side is the same token counts with nothing dropped.

**Probe time has one point for each stop.** The four runs stop three times each, so the chart has 12 bars, placed by tokens read and coloured by tier when they raised a flag. A probe is the question read twice, once for each order.

**Limits.** Nothing here watches a running agent: the board is a replay of recorded logs, and connecting Sentinel to live agents is not built yet. The recording keeps its cache in 32-bit floats, as the model runs on a CPU, where the 4-bit weights are also unpacked. So "16-bit" and "4-bit" differ in the weights' values, not in memory or speed, and cache sizes are twice a GPU's 16-bit cache (the ratio between the two caches holds). None of the four runs comes near the model's 32,768-token context, so this board does not show a full context stopping. Four runs on one laptop show a trend, not a benchmark.

## Files

| | |
| --- | --- |
| `server.py`, `engine.py`, `index.html` | the demo |
| `make_replay.py` | `recorded/` + `scenarios/own_*.jsonl` → `replays/four_agents_stop_check.json` |
| `recorded/` | the four runs' result rows, stats, labels and where each came from: the replay's build inputs |
| `scenarios/own_*.jsonl` | the four runs' events |
| `make_scenario.py` | `data/samples` → `scenarios/four_agents.jsonl` (the keyword-rules show) |
| `run_models.py`, `full_stream.py`, `configs/` | model runs → `results/<name>/`, then `make_replay.py --results` |
| `measure_reading.py` | reading speed, one token per pass against one event per pass |
| `video/` | record the page in headless Chrome and encode it |

Model runs and `--brain model` need `pip install torch transformers==5.21.0 llmcompressor==0.15.0` and the AWQ checkpoint in the repo root. Options: `--pace`, `--port`, and for the live model `--precision`, `--device`, `--window`, `--scenario`. `--brain dry` runs the live model's code path with canned scores, for testing.
