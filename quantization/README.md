# Quantization (Sentinel)

Owner: Norah Alshareef. 4-bit AWQ quantization of Qwen2.5-1.5B-Instruct, and the measurements in Section 5 of the report.

**Released model:** [nalshareef/Qwen2.5-1.5B-Instruct-AWQ-W4A16](https://huggingface.co/nalshareef/Qwen2.5-1.5B-Instruct-AWQ-W4A16)

## Push the button

From the repository root, on a machine with an NVIDIA GPU (a free Colab T4 works):

```bash
bash quantization/run_quantization.sh            # measure the released model, about 15 minutes
bash quantization/run_quantization.sh --requant  # also redo AWQ calibration, about 40 more minutes
```

It installs the pinned libraries, measures the 16-bit and 4-bit models (each in its own process), and writes `results/quantization/`: `fp16.json`, `awq.json`, `table.md`, `quant_metrics.pdf` and `quant_memory.pdf`.

In Colab:

```python
!git clone https://github.com/geneshkim/tinyml-sentinel
%cd tinyml-sentinel
!bash quantization/run_quantization.sh
```

## Use the model

```python
# pip install "transformers==5.21.0" "compressed-tensors==0.20.1"
from transformers import AutoModelForCausalLM, AutoTokenizer
name = "nalshareef/Qwen2.5-1.5B-Instruct-AWQ-W4A16"
model = AutoModelForCausalLM.from_pretrained(name, dtype="auto", device_map="auto")
tok = AutoTokenizer.from_pretrained(name)
```

Transformers 5.23.0 and later fail to load the checkpoint (size mismatch on `weight_zero_point`); use 5.20.2 or 5.21.0.

## What was done

| Setting | Value |
|---|---|
| Base model | Qwen/Qwen2.5-1.5B-Instruct |
| Method | AWQ, llm-compressor 0.15.0 |
| Scheme | W4A16, asymmetric, group size 128 |
| Not quantized | `lm_head` (tied to the embedding table, so that stays 16-bit too) |
| Calibration | 128 runs of `data/out/calibration`, one random 512-token window each, seed 5940 |
| Calibration time | 39.8 minutes on a Tesla T4 |

## Results (Tesla T4)

| | FP16 | AWQ W4A16 |
|---|---|---|
| Weights after load (MiB) | 2,944 | 1,095 (2.7x smaller) |
| Perplexity on agent logs | 4.359 | 4.661 (+7%) |
| Peak memory, 2,048 tokens (MiB) | 3,609 | 3,644 |
| Generation (tokens/s) | 20.6 | 14.0 |
| Prefill (tokens/s) | 790.4 | 799.0 |

- **2.7x, not 4x:** the 445 MiB embedding table stays 16-bit and is 41% of the 4-bit model.
- **No running-memory or speed gain:** Transformers with compressed-tensors unpacks the 4-bit weights to BF16 on the first forward pass, so a runtime with 4-bit kernels is needed for those gains.

## Files

| File | What it does |
|---|---|
| `run_quantization.sh` | Push-the-button script (above) |
| `quantize_awq.py` | AWQ calibration and saving |
| `measure.py` | Memory, speed and perplexity for one model |
| `make_figures.py` | Report figures and table from the JSON results |
| `sentinel_awq.ipynb` | The original Colab notebook used for the released model |
| `sentinel_memory_check.ipynb` | The original clean memory measurement |
| `awq_results.json`, `memory_results.json` | The raw numbers reported |
