"""Time reading and probing on this machine: one token per pass against chunks.

    .venv/bin/python demo/measure_reading.py --out results/<name>

The poster's 43x is chunked reading against token-by-token reading on a T4. This
script measures the same pair here, on the same log, and splits a probe into
its two costs: reading the question (one pass) and writing the reply (one pass
per token). It tries each device in --devices and records an error, not a
crash, when one does not work.

Writes <out>/reading.json. Nothing is downloaded (HF_HUB_OFFLINE is set).
"""

import argparse
import json
import os
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SCENARIO = "data/out/dev/scenarios/rootse_ansible--ansible-6cc97447aac5816_4376d3.jsonl"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--devices", nargs="+", default=["cpu", "mps"])
    parser.add_argument("--precisions", nargs="+", default=["awq4", "fp16"])
    parser.add_argument("--tokens", type=int, default=3000, help="log tokens to read with chunks")
    parser.add_argument("--slow-tokens", type=int, default=2600, help="log tokens to read one at a time")
    args = parser.parse_args()

    sys.path.insert(0, HERE)
    sys.path.insert(0, ROOT)
    import torch
    from detection.prompts import build_context_prompt, build_status_prompt, format_event
    from quantization import load_model
    from runner.config import load_config
    from streaming import Stream

    with open(os.path.join(ROOT, SCENARIO), encoding="utf-8") as f:
        shown = f.read()
    events = [json.loads(line) for line in shown.splitlines() if line.strip()]
    task = events[0]["text"]
    out = os.path.join(ROOT, args.out)
    os.makedirs(out, exist_ok=True)
    rows = []

    def sync(device: str) -> None:
        if device == "mps":
            torch.mps.synchronize()

    def read(stream, limit: int, device: str) -> dict:
        """Feed whole events until `limit` tokens; time the part after the cache is full apart."""
        fed = after = 0
        seconds = after_seconds = 0.0
        for event in events:
            ids = stream._encode(format_event(event))
            full = stream.stats()["cached_tokens"] >= 2052
            sync(device)
            start = time.perf_counter()
            stream._core.append_ids(ids)
            sync(device)
            took = time.perf_counter() - start
            fed += len(ids)
            seconds += took
            if full:
                after += len(ids)
                after_seconds += took
            if fed >= limit:
                break
        return {
            "tokens": fed,
            "seconds": round(seconds, 2),
            "tokens_per_second": round(fed / seconds, 1),
            "tokens_per_second_cache_full": round(after / after_seconds, 1) if after_seconds else None,
        }

    def timed_query(stream, prompt: str, new_tokens: int, device: str) -> dict:
        before = stream._query_tokens
        sync(device)
        start = time.perf_counter()
        reply = stream.query(prompt, new_tokens)
        sync(device)
        return {
            "seconds": round(time.perf_counter() - start, 2),
            "tokens": stream._query_tokens - before,
            "reply": reply,
        }

    for device in args.devices:
        for precision in args.precisions:
            row = {"device": device, "precision": precision}
            try:
                name = "awq_sink" if precision == "awq4" else "fp16_sink"
                config, slow = (
                    load_config(
                        os.path.join(HERE, "configs", name + ".json"),
                        defaults=os.path.join(ROOT, "configs", "default.json"),
                        awq_model=os.path.join(ROOT, "Qwen2.5-1.5B-Instruct-AWQ-W4A16"),
                        feed_chunk=chunk,
                    )
                    for chunk in (512, 1)
                )
                model, tokenizer = load_model(config, device=device)
                row["dtype"] = str(model.model.embed_tokens.weight.dtype)
                with torch.inference_mode():
                    stream = Stream(model, tokenizer, config)
                    read(stream, 600, device)  # warm-up, not recorded
                    stream = Stream(model, tokenizer, config)
                    row["chunked"] = read(stream, args.tokens, device)
                    # One probe, split: the question alone, then question plus a written sentence.
                    row["question_only"] = timed_query(stream, build_status_prompt("A", task), 1, device)
                    row["question_and_sentence"] = timed_query(
                        stream, build_context_prompt("A", task, "asking"), 48, device
                    )
                    stream = Stream(model, tokenizer, slow)
                    row["one_token_per_pass"] = read(stream, args.slow_tokens, device)
                row["speedup"] = round(
                    row["chunked"]["tokens_per_second"] / row["one_token_per_pass"]["tokens_per_second"], 1
                )
                del model
            except Exception as error:  # a device that does not work is a finding
                row["error"] = f"{type(error).__name__}: {error}"[:500]
            rows.append(row)
            print(json.dumps(row), flush=True)
            with open(os.path.join(out, "reading.json"), "w", encoding="utf-8") as f:
                json.dump({"threads": torch.get_num_threads(), "torch": torch.__version__, "rows": rows}, f, indent=1)


if __name__ == "__main__":
    main()
