"""Make the report's quantization table and figures from the measurement JSON files.

    python quantization/make_figures.py results/quantization/fp16.json results/quantization/awq.json
"""
import argparse
import os

import json
import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt

A, B = "#3B6FB6", "#E0672B"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fp16")
    ap.add_argument("awq")
    ap.add_argument("--out-dir", default="results/quantization")
    a = ap.parse_args()
    f, q = (json.load(open(p)) for p in (a.fp16, a.awq))
    os.makedirs(a.out_dir, exist_ok=True)
    plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False})

    rows = [("Weights after load (MiB)", f["after_load_gpu_mb"], q["after_load_gpu_mb"]),
            ("Perplexity on agent logs", f["perplexity"], q["perplexity"]),
            ("Peak memory, 2,048 tokens (MiB)", f["peak_gpu_mb_reading"]["2048"], q["peak_gpu_mb_reading"]["2048"]),
            ("Generation (tokens/s)", f["generate_tok_per_s"], q["generate_tok_per_s"])]
    fig, ax = plt.subplots(1, 4, figsize=(5.5, 1.95))
    for axis, (title, x, y) in zip(ax, rows):
        bars = axis.bar([0, 1], [x, y], color=[A, B], width=0.62)
        axis.set_xticks([0, 1], ["FP16", "AWQ"]); axis.set_yticks([]); axis.spines["left"].set_visible(False)
        axis.set_title(title.replace(" (", "\n("), fontsize=8); axis.set_ylim(0, max(x, y) * 1.22)
        for b, v in zip(bars, [x, y]):
            axis.text(b.get_x() + b.get_width() / 2, v * 1.02, f"{v:,}", ha="center", va="bottom", fontsize=7.5)
    fig.tight_layout(); fig.savefig(os.path.join(a.out_dir, "quant_metrics.pdf"), bbox_inches="tight")

    xs = [0, 1, 2, 3]
    keys = ["512", "2048", "4096"]
    fig, axis = plt.subplots(figsize=(3.3, 2.2))
    axis.plot(xs, [f["after_load_gpu_mb"]] + [f["peak_gpu_mb_reading"][k] for k in keys], "-o", color=A, label="FP16")
    axis.plot(xs, [q["after_load_gpu_mb"]] + [q["peak_gpu_mb_reading"][k] for k in keys], "-s", color=B, label="AWQ W4A16", mfc="white")
    axis.set_xticks(xs, ["after\nload", "512", "2,048", "4,096"]); axis.set_xlabel("Input length (tokens)")
    axis.set_ylabel("GPU memory (MiB)"); axis.set_ylim(0, None); axis.legend(frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(a.out_dir, "quant_memory.pdf"), bbox_inches="tight")

    with open(os.path.join(a.out_dir, "table.md"), "w") as out:
        out.write("| | FP16 | AWQ W4A16 |\n|---|---|---|\n")
        for title, x, y in rows:
            out.write(f"| {title} | {x:,} | {y:,} |\n")
        out.write(f"| Prefill (tokens/s) | {f['prefill_tok_per_s']} | {q['prefill_tok_per_s']} |\n")
    print("wrote figures and table.md to", a.out_dir)


if __name__ == "__main__":
    main()
