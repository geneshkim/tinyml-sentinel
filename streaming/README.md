# Sentinel StreamingLLM

## Setup

Run the examples in order from the repository root. CPU tests used Python 3.11 and PyTorch 2.10.0+cpu. For CUDA, use a runtime with CUDA-enabled PyTorch 2.10+ and skip the CPU install line.

```bash
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install transformers==5.20.2 compressed-tensors==0.20.1 accelerate==1.16.0
```

Both checkpoints loaded with BF16 activations under `dtype="auto"`. Transformers reads the AWQ checkpoint’s packed four-bit weights using its saved quantization config.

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

## Testing results

Both pretrained checkpoints passed on CPU. Across 16 input tokens, logits matched native token-by-token Transformers inference exactly before eviction. Checks verified retained offsets, KV bounds, shifted positions against a native reference, and chunk consistency. Temporary queries restored state after normal and exception exits. The next log token produced identical logits to an unqueried stream.

The full-sequence prefill diagnostic had maximum absolute error 0 for the original and 0.1875 for AWQ (outside tolerance). Native AWQ inference reproduced the discrepancy when switching from one token per call to one 16-token call. This points to numerical differences between computation shapes. [Test details](summary.txt)

## Remaining work and limitations

Colab did not allocate a working GPU through VS Code or the browser, even after purchasing compute units. GPU execution remains unverified.

1. Open the [benchmark notebook](sentinel_streaming.ipynb) on a CUDA runtime. Run the three opening `/content` cells in standalone Colab, or start at section 1 in a repository checkout.
2. Set `DATA` to the team’s `data/out` directory (missing dev logs trigger synthetic timing input). Set `CAPACITY`, `SINKS`, `LENGTHS`, and `REPEATS` (use 3 for median throughput). Run sections 1–8 with the optional demo commented.
3. Save or download `streaming/streaming_results.json`. Inspect both checkpoints’ correctness results, KV bytes, peak allocated GPU memory, and ingestion tokens/s. CPU AWQ weights decompressed on first forward. If an AWQ worker reports a missing `Linear.weight`, run the setup’s native forward in that worker after recording load memory and before `measure()` (use `ids[:, :1]`). Compare GPU memory after load and warm-up before estimating runtime savings.

The stream handles one token per forward on one device. Use the logits loop for generation (`model.generate()` cannot consume this cache). Evicted events are unavailable. At 256 tokens, each persistent BF16 KV cache is expected to use 7 MiB. A temporary query can hold two such caches plus working tensors.

Wire the detector’s query schedule and per-agent status table, then measure precision, recall, false positives, and detection delay on labeled simulated logs.
