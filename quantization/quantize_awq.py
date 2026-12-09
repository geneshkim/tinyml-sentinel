"""Quantize Qwen2.5-1.5B-Instruct to 4-bit AWQ (W4A16, group 128, asymmetric).

Calibration uses one random window per run of the team's calibration set,
rendered in the same tagged stream format Sentinel reads.

    python quantization/quantize_awq.py --data data/out/calibration --out Qwen2.5-1.5B-Instruct-AWQ-W4A16
"""
import argparse
import glob
import json
import os
import random
import time

import torch
from datasets import Dataset
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.modifiers.transform.awq import AWQModifier
from transformers import AutoModelForCausalLM, AutoTokenizer


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def format_event(e):
    return f"[{e['agent']}] {e['type']}: {e['text']}"


def calibration_windows(tok, data_dir, n, length, seed):
    """One random `length`-token window from each run (skips the task header)."""
    rng = random.Random(seed)
    paths = sorted(glob.glob(os.path.join(data_dir, "scenarios", "*.jsonl")))
    rng.shuffle(paths)
    windows = []
    for p in paths:
        text = "\n".join(format_event(e) for e in read_jsonl(p))
        ids = tok(text, add_special_tokens=False)["input_ids"]
        if len(ids) < length // 2:
            continue
        start = rng.randint(0, max(0, len(ids) - length))
        windows.append(ids[start:start + length])
        if len(windows) == n:
            break
    return windows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--data", default="data/out/calibration")
    ap.add_argument("--out", default="Qwen2.5-1.5B-Instruct-AWQ-W4A16")
    ap.add_argument("--n-calib", type=int, default=128)
    ap.add_argument("--calib-len", type=int, default=512)
    ap.add_argument("--seed", type=int, default=5940)
    args = ap.parse_args()

    assert torch.cuda.is_available(), "AWQ calibration needs a GPU (a Colab T4 is enough)."
    tok = AutoTokenizer.from_pretrained(args.model)
    windows = calibration_windows(tok, args.data, args.n_calib, args.calib_len, args.seed)
    print(f"{len(windows)} calibration windows of {args.calib_len} tokens")
    ds = Dataset.from_dict({"input_ids": windows,
                            "attention_mask": [[1] * len(w) for w in windows]})

    recipe = [AWQModifier(),
              QuantizationModifier(ignore=["lm_head"], scheme="W4A16_ASYM", targets=["Linear"])]
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype="auto")  # CPU; layers are moved to GPU one by one
    t0 = time.perf_counter()
    oneshot(model=model, dataset=ds, recipe=recipe,
            max_seq_length=args.calib_len, num_calibration_samples=len(windows))
    minutes = (time.perf_counter() - t0) / 60
    model.save_pretrained(args.out, save_compressed=True)
    tok.save_pretrained(args.out)
    print(f"AWQ took {minutes:.1f} min; saved to {args.out}")


if __name__ == "__main__":
    main()
