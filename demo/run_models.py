"""Run the model on chosen scenarios, once per config, on this machine.

    .venv/bin/python demo/run_models.py --out results/<name> [--configs ...]
    .venv/bin/python demo/run_models.py --out results/<name> --dataset data/out/dev_own \
        [--scenarios <id> <id> ...]

--probe says how the model is asked:
    stop      the pipeline's stop check (default): an agent is checked when it
              ends a turn, and the answer is a score put in one of three tiers.
              The settings are read from configs/stop_awq.json for the 4-bit
              model and configs/stop_fp16.json for the 16-bit one.
    written   the config's own format: the model writes ALERT or OK, every 5 events

For each config in demo/configs it runs runner.run.run over the chosen scenarios
and writes the runner's usual files to --out: <config>.jsonl (one row per
check), <config>.stats.jsonl (the stream's stats at every checked event) and
<config>.summary.json. The configs differ in one setting each:

    fp16_full   the base model, every token kept   (demo/full_stream.FullStream)
    fp16_sink   the base model, sink stream        (streaming.Stream)
    awq_sink    the 4-bit AWQ model, sink stream   (streaming.Stream)

With no --dataset the scenarios are the demo's four runs, read from
demo/scenarios; demo/make_replay.py --results <out> then makes a replay of
them. The configs
run one after another in one process, so their times can be compared. Needs
torch, transformers==5.21.0 and llmcompressor==0.15.0 (see demo/README.md).
"""

import argparse
import json
import logging
import os
import platform
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CONFIGS = ("fp16_full", "fp16_sink", "awq_sink")
# --probe stop: the pipeline's stop-check config for each model, and the
# settings taken from it. Everything else stays as demo/configs has it.
STOP_CONFIGS = {"awq4": "configs/stop_awq.json", "fp16": "configs/stop_fp16.json"}
STOP_FIELDS = ("reply_format", "check_on", "score_threshold", "watch_threshold", "with_context")
# The demo's four runs, the same as make_replay.TOGETHER (a test checks that).
DEMO_RUNS = ("own_e11_5", "own_e13_reply", "own_r12_5", "own_c3_5")
# Where those four are: (scenario folder, labels file). A dataset folder named
# with --dataset holds both, as scenarios/ and labels.jsonl.
DEMO_DATASETS = [("demo/scenarios", "demo/recorded/labels.jsonl")]


def read_text(path: str) -> str:
    with open(os.path.join(ROOT, path), encoding="utf-8") as f:
        return f.read()


def write_dataset(folder: str, sources: list, scenarios: list[str] | None) -> None:
    """Put the chosen scenarios and their labels in `folder`, as the runner reads them.

    `sources` are dataset folders, or (scenario folder, labels file) pairs; a
    scenario is taken from the first that has it. With no `scenarios`, every
    run of every source.
    """
    labels: dict[str, list[dict]] = {}  # scenario -> its label rows
    home: dict[str, str] = {}  # scenario -> the folder its events are in
    for source in sources:
        if isinstance(source, str):
            source = (f"{source}/scenarios", f"{source}/labels.jsonl")
        for line in read_text(source[1]).splitlines():
            if line.strip():
                row = json.loads(line)
                if home.setdefault(row["scenario"], source[0]) == source[0]:
                    labels.setdefault(row["scenario"], []).append(row)
    scenarios = list(labels) if scenarios is None else scenarios
    os.makedirs(os.path.join(folder, "scenarios"))
    with open(os.path.join(folder, "labels.jsonl"), "w", encoding="utf-8") as out:
        for scenario in scenarios:
            if scenario not in home:
                raise SystemExit(f"{scenario} is in none of {sources}")
            path = os.path.join(folder, "scenarios", scenario + ".jsonl")
            with open(path, "w", encoding="utf-8") as f:
                f.write(read_text(f"{home[scenario]}/{scenario}.jsonl"))
            for row in labels[scenario]:
                out.write(json.dumps(row) + "\n")


def demo_config(name: str, probe: str, **overrides):
    """One of demo/configs, asked as `probe` says: the stop check, or as written."""
    from runner.config import load_config

    def load(**more):
        return load_config(
            os.path.join(HERE, "configs", name + ".json"),
            defaults=os.path.join(ROOT, "configs", "default.json"),
            **overrides,
            **more,
        )

    config = load()
    if probe != "stop":
        return config
    stop = json.loads(read_text(STOP_CONFIGS[config.precision]))
    return load(**{field: stop[field] for field in STOP_FIELDS})


def query_reserve(folder: str, tokenizer, config) -> int:
    """The context a check needs: the longest check prompt in the dataset, plus the reply.

    The stop check generates nothing: it needs its question and one position.
    """
    from detection.prompts import build_check_prompt, build_stop_prompt, is_turn_end
    from streaming import _chat_frame

    closing = _chat_frame(tokenizer)[1]
    stop = config.reply_format == "stop_score"
    longest = 0
    for name in sorted(os.listdir(os.path.join(folder, "scenarios"))):
        with open(os.path.join(folder, "scenarios", name), encoding="utf-8") as f:
            events = [json.loads(line) for line in f if line.strip()]
        task = ""
        for event in events:
            prompts = []
            if event["type"] == "start":
                task = event["text"]
                if not stop:
                    prompts = [build_check_prompt(event["agent"], task)]
            elif stop and is_turn_end(event):
                # Both orders of the choices; they can differ by a token or two.
                prompts = [
                    build_stop_prompt(event["agent"], task, event["text"], reverse)
                    for reverse in (False, True)
                ]
            for prompt in prompts:
                ids = tokenizer.encode(prompt + closing, add_special_tokens=False)
                longest = max(longest, len(ids))
    return longest + (1 if stop else config.max_new_tokens)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", required=True, help="results folder")
    parser.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=CONFIGS)
    parser.add_argument("--dataset", nargs="+",
                        help="dataset folders; a scenario is taken from the first that has it. "
                        "Default: the demo's four runs")
    parser.add_argument("--probe", choices=("stop", "written"), default="stop")
    parser.add_argument(
        "--scenarios", nargs="+",
        help="scenario ids; default: every run of --dataset",
    )
    parser.add_argument("--device", help="cpu, mps or cuda; default cuda if present, else cpu")
    args = parser.parse_args()

    sys.path.insert(0, HERE)
    sys.path.insert(0, ROOT)
    import torch
    import transformers
    from full_stream import FullStream
    from quantization import load_model
    from runner.run import run
    from streaming import Stream

    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    scenarios = args.scenarios
    if args.dataset is None:
        # No dataset named: the demo's four runs. An explicit --dataset, the
        # dev set included, means every run of it.
        args.dataset = DEMO_DATASETS
        scenarios = scenarios or list(DEMO_RUNS)
    out = os.path.join(ROOT, args.out) if not os.path.isabs(args.out) else args.out
    os.makedirs(out, exist_ok=True)
    with tempfile.TemporaryDirectory() as dataset:
        write_dataset(dataset, args.dataset, scenarios)
        loaded: dict[str, tuple] = {}  # one model per precision, loaded once
        for name in args.configs:
            config = demo_config(
                name,
                args.probe,
                dataset=dataset,
                results_dir=out,
                awq_model=os.path.join(ROOT, "Qwen2.5-1.5B-Instruct-AWQ-W4A16"),
            )
            if config.precision not in loaded:
                loaded.clear()  # one model in memory at a time
                started = time.time()
                loaded[config.precision] = load_model(config, device=args.device)
                print(f"loaded {config.precision} in {time.time() - started:.0f} s", flush=True)
            model, tokenizer = loaded[config.precision]
            if config.cache_mode == "full":
                reserve = query_reserve(dataset, tokenizer, config)
                print(f"{name}: {reserve} context positions kept for a check", flush=True)
                factory = lambda: FullStream(model, tokenizer, config, reserve)  # noqa: E731
            else:
                factory = lambda: Stream(model, tokenizer, config)  # noqa: E731
            started = time.time()
            summary = run(config, stream_factory=factory, fresh=True, show=True)
            weight = next(model.parameters())
            summary["environment"] = {
                "machine": platform.machine(),
                "processor": platform.processor(),
                "python": platform.python_version(),
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "device": str(weight.device),
                "dtype": str(model.model.embed_tokens.weight.dtype),
                "torch_threads": torch.get_num_threads(),
                "wall_seconds": round(time.time() - started, 1),
                "made": time.strftime("%Y-%m-%d %H:%M"),
                "probe": config.reply_format,
            }
            with open(os.path.join(out, name + ".summary.json"), "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)
            print(f"{name}: {summary['checks']} checks, overflow {summary['overflow']}, "
                  f"{summary['environment']['wall_seconds']} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
