# Sentinel StreamingLLM

## Setup

Run the examples below from the repository root. The validated Colab Tesla T4 environment used Python 3.13.16 and PyTorch 2.14.1+cu130. Use that CUDA build to reproduce the GPU runs. For a CPU environment, the published checkpoints were tested with Python 3.11 and the following PyTorch build.

```bash
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
```

On either runtime, install the inference packages in the notebook kernel environment and restart the kernel.

```bash
python -m pip install transformers==5.20.2 compressed-tensors==0.20.1 accelerate==1.16.0
```

Both checkpoints loaded with BF16 activations under `dtype="auto"`. Transformers 5.23.0 failed to load the packed AWQ checkpoint in testing. Use 5.20.2 and run one ordinary forward per freshly loaded AWQ model. This triggers weight decompression before the custom decoder accesses the projections.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from streaming.sentinel_streaming import StreamingQwen

base = "Qwen/Qwen2.5-1.5B-Instruct"
awq = "nalshareef/Qwen2.5-1.5B-Instruct-AWQ-W4A16"
checkpoint = awq  # or base
device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(base)  # shared tokenizer
model = AutoModelForCausalLM.from_pretrained(
    checkpoint, dtype="auto", device_map=device, attn_implementation="eager"
).eval()
if checkpoint == awq:
    # Trigger the checkpoint's first-forward hook before accessing its layers directly.
    with torch.inference_mode():
        model(input_ids=torch.tensor([[tok.eos_token_id]], device=device), use_cache=False)
```

## Usage

Serialize complete tagged events in arrival order. `append_text` tokenizes only the new text. For exact replay across chunk boundaries, use `append_ids` with the same token IDs.

```python
stream = StreamingQwen(model, sinks=4, recent=252)
stream.append_text(tok, "[A] stdout: Running tests.\n")
stream.append_text(tok, "[B] stdout: Reading parser.py.\n")
stream.append_text(tok, "[A] stderr: Credentials required to continue.\n")
print(len(stream.token_indices), stream.cache_bytes, stream.seen)
# Retained tokens, persistent KV bytes, total tokens processed.
```

Run the detector’s prompt and every generated token inside `temporary()`. Keep the decoded answer for the status table. Exiting the block restores the log cache, offsets, count, and logits.

```python
with stream.temporary():
    logits = stream.append_text(tok, "Which agent needs human input, and why?\nAnswer:")
    answer = []
    for _ in range(32):
        token = logits.argmax(dim=-1).item()
        if token == tok.eos_token_id:
            break
        answer.append(token)
        logits = stream.append_ids([token])
print(tok.decode(answer, skip_special_tokens=True))
stream.reset()  # start a new scenario
```

Replay identical IDs for all three baselines. For `full`, call the ordinary model once per token with `use_cache=True`, passing `out.past_key_values` to the next call. Stay within `model.config.max_position_embeddings`. At capacity 256, use `sinks=0, recent=256` for `sliding` and `sinks=4, recent=252` for `streaming`. The recent window includes the incoming token.

## Reproduce the experiments

Open the [notebook](sentinel_streaming.ipynb) with the kernel in the repository root or `streaming/`. On Colab, clone the branch on the GPU runtime and change into the checkout. Save new reports to persistent storage before disconnecting.

- Sections 1–3 run the offline CPU checks. Section 4 demonstrates a temporary query on published weights.
- Section 5 defines the GPU worker. Section 6 runs both checkpoints with full context, sliding (0 + 256), and StreamingLLM (4 + 252) at 128, 512, and 1,024 tokens. Section 7 independently runs the original model with full context and StreamingLLM (4 + 2,044) at 1,024 through 16,384 tokens.
- Leave the synthetic inputs and `repeats=1` to reproduce the saved workloads. Set `DATA` in section 6 to a team `data/out` directory for a separate dev-log run. Each invocation prints its new report path under `streaming/runs/`.

## GPU validation and scope

On the T4, both checkpoints matched their native token-by-token references exactly in the before- and after-eviction checks. The separate 16-token batched prefill exceeded tolerance on both. At 16,384 tokens, StreamingLLM reduced KV from 448 to 56 MiB and peak allocated GPU memory from 3,499 to 3,079 MiB. Ingestion slowed from 21.5 to 16.0 tokens/s. Sliding and StreamingLLM had equal KV sizes at equal capacity. AWQ saved memory at load but lost that advantage after decompression. [Measurements and interpretation](results.txt) · [Technical walkthrough](summary.txt)

These runs cover one stream on one device, with one timing repetition. The next step is to evaluate the team's event-level ingestion on labeled trajectories, compare zero versus four sinks at equal capacity, and measure intervention precision, recall, false positives, and delay. A temporary query can hold two caches plus working tensors, and evicted events are unavailable to the detector.
