"""Measure one model alone: memory, speed and perplexity on Sentinel dev logs.

Run each model in its own process so nothing left over from another model
inflates the numbers:

    python quantization/measure.py Qwen/Qwen2.5-1.5B-Instruct fp16 --data data/out/dev
    python quantization/measure.py nalshareef/Qwen2.5-1.5B-Instruct-AWQ-W4A16 awq --data data/out/dev

Writes results/quantization/<name>.json.
"""
import argparse
import json
import math
import os
import statistics
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from quantize_awq import calibration_windows

MB = 2 ** 20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("name")
    ap.add_argument("--data", default="data/out/dev")
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--n-eval", type=int, default=40)
    ap.add_argument("--eval-len", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=5941)
    ap.add_argument("--out-dir", default="results/quantization")
    args = ap.parse_args()

    assert torch.cuda.is_available(), "Needs a GPU (a Colab T4 is enough)."
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype="auto", device_map="cuda").eval()
    torch.cuda.synchronize()

    q = model.model.layers[0].self_attn.q_proj
    r = {
        "model": args.model, "name": args.name, "gpu": torch.cuda.get_device_name(0),
        "after_load_gpu_mb": round(torch.cuda.memory_allocated() / MB),
        "q_proj_tensors": {n: [str(t.dtype).replace("torch.", ""), list(t.shape)]
                           for n, t in list(q.named_parameters()) + list(q.named_buffers())},
    }

    text = "The agent ran the test suite, read the failing output and edited the parser again.\n" * 600
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids[:, :4096].cuda()
    windows = calibration_windows(tok, args.data, args.n_eval, args.eval_len, args.seed)

    with torch.no_grad():
        model(input_ids=ids[:, :64])  # warm-up; also unpacks AWQ weights
        r["peak_gpu_mb_reading"] = {}
        for n in (512, 2048, 4096):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            out = model(input_ids=ids[:, :n], use_cache=True)
            torch.cuda.synchronize()
            r["peak_gpu_mb_reading"][str(n)] = round(torch.cuda.max_memory_allocated() / MB)
            del out

        pre, gen = [], []
        x, p = ids[:, :1024], ids[:, :256]
        for _ in range(3):
            t = time.perf_counter(); model(input_ids=x); torch.cuda.synchronize()
            pre.append(x.shape[1] / (time.perf_counter() - t))
            t = time.perf_counter()
            y = model.generate(input_ids=p, attention_mask=torch.ones_like(p), do_sample=False,
                               max_new_tokens=128, min_new_tokens=128, pad_token_id=tok.eos_token_id)
            torch.cuda.synchronize()
            gen.append((y.shape[1] - p.shape[1]) / (time.perf_counter() - t))
        r["prefill_tok_per_s"] = round(statistics.median(pre), 1)
        r["generate_tok_per_s"] = round(statistics.median(gen), 1)

        nll, cnt = 0.0, 0
        for w in windows:
            xw = torch.tensor([w], device="cuda")
            nll += model(input_ids=xw, labels=xw).loss.float().item() * (xw.shape[1] - 1)
            cnt += xw.shape[1] - 1
        r["perplexity"] = round(math.exp(nll / cnt), 3)
        r["n_eval_windows"] = len(windows)

    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, f"{args.name}.json")
    with open(path, "w") as f:
        json.dump(r, f, indent=1)
    print(json.dumps(r, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
