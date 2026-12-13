"""Single-stream, inference-only StreamingLLM for Qwen2.5 (batch size one).

Adapted from MIT HAN Lab's StreamingLLM: kv_cache.StartRecentKVCache and
pos_shift.modify_llama (unrotated cached keys, cache-relative RoPE positions).
https://github.com/mit-han-lab/streaming-llm -- see STREAMING_LLM_LICENSE.txt.
Qwen math and pretrained/quantized layers are reused from Transformers.
"""

from contextlib import contextmanager

import torch
from transformers.models.qwen2.modeling_qwen2 import (
    eager_attention_forward,
    rotate_half,
)


def rotate(x, cos, sin):
    """Rotate [1, heads, tokens, head_dim]; cos/sin are [1, tokens, head_dim]."""
    return x * cos.unsqueeze(1) + rotate_half(x) * sin.unsqueeze(1)


def keep_indices(length, sinks, recent):
    """Reserve one recent slot for the incoming token; return old cache indices.

    Adaptation of StreamingLLM's evict_for_space(..., num_coming=1).
    Explicit ranges avoid Python's [-0:] trap when recent == 1.
    """
    if length < sinks + recent:
        return list(range(length))
    return list(range(sinks)) + list(range(length - recent + 1, length))


class StreamingQwen:
    """One shared cache; call append_ids or append_text for each arriving chunk.

    sinks >= 0, recent >= 1. The recent budget includes the incoming token.
    No batching, padding, training, device offload, or HF generate integration.
    Use temporary() for queries/generation that must not enter the log cache.
    """

    def __init__(self, model, sinks=4, recent=508):
        if type(sinks) is not int or type(recent) is not int or sinks < 0 or recent < 1:
            raise ValueError("sinks must be an integer >= 0 and recent an integer >= 1")
        if model.config.model_type != "qwen2":
            raise ValueError("Expected Qwen2.5's Qwen2ForCausalLM architecture")
        if model.model.rotary_emb.rope_type != "default":
            raise ValueError("Only default Qwen2.5 RoPE is supported")
        if any(getattr(layer.self_attn, "sliding_window", None) is not None
               for layer in model.model.layers):
            raise ValueError("Native sliding-attention layers are not supported")
        if sinks + recent > model.config.max_position_embeddings:
            raise ValueError("Cache capacity exceeds the model's position limit")
        devices = {p.device for p in model.parameters()} | {b.device for b in model.buffers()}
        if len(devices) != 1 or next(iter(devices)).type == "meta":
            raise ValueError("Load the entire model onto one CPU or GPU; no offload")
        self.model = model.eval()
        self.sinks, self.recent = sinks, recent
        self.device = model.model.embed_tokens.weight.device
        self.reset()

    def reset(self):
        """Begin a new stream. No text history or discarded KV tensors are retained."""
        self.kv = []                    # per layer: (unrotated K, V), [1, Hkv, T, D]
        self.token_indices = []         # original stream offsets, for inspecting eviction
        self.seen = 0
        self.last_logits = None

    @property
    def cache_bytes(self):
        """Actual persistent K/V tensor bytes, excluding weights and working tensors."""
        return sum(t.numel() * t.element_size() for pair in self.kv for t in pair)

    @torch.inference_mode()
    def _step(self, token):
        """Consume [1, 1] token IDs; return [1, vocabulary] next-token logits.

        This mirrors Qwen2DecoderLayer's two residual blocks. Only the attention
        cache/position handling changes. For AWQ, run an ordinary model forward
        first so compressed-tensors decompresses weights for these projections.
        """
        keep = keep_indices(len(self.token_indices), self.sinks, self.recent)
        h = self.model.model.embed_tokens(token)  # [1, 1, hidden_size]
        positions = torch.arange(len(keep) + 1, device=self.device)[None, :]
        cos, sin = self.model.model.rotary_emb(h, positions)
        new_kv = []
        for i, layer in enumerate(self.model.model.layers):
            a = layer.self_attn
            x = layer.input_layernorm(h)
            # Q has Hq heads; K/V have Hkv heads. Never expand the stored cache.
            q = a.q_proj(x).view(1, 1, -1, a.head_dim).transpose(1, 2)
            k = a.k_proj(x).view(1, 1, -1, a.head_dim).transpose(1, 2)
            v = a.v_proj(x).view(1, 1, -1, a.head_dim).transpose(1, 2)
            if self.kv:
                old_k, old_v = self.kv[i]
                k = torch.cat((old_k[:, :, keep, :], k), dim=2)
                v = torch.cat((old_v[:, :, keep, :], v), dim=2)
            new_kv.append((k, v))        # save BEFORE RoPE; V is never rotated
            q = rotate(q, cos[:, -1:], sin[:, -1:])
            positioned_k = rotate(k, cos, sin)
            # One new query sees only retained past + itself: no future to mask.
            # HF repeats KV heads for GQA and uses float32 softmax internally.
            y, _ = eager_attention_forward(a, q, positioned_k, v, None, scaling=a.scaling)
            h = h + a.o_proj(y.reshape(1, 1, -1))
            h = h + layer.mlp(layer.post_attention_layernorm(h))
        logits = self.model.lm_head(self.model.model.norm(h))[:, -1, :]
        # Commit together after success. All updates replace tensors/lists, which
        # makes temporary() safe without copying the entire cache each query.
        self.kv = new_kv
        self.token_indices = [self.token_indices[j] for j in keep] + [self.seen]
        self.seen += 1
        self.last_logits = logits
        return logits

    def append_ids(self, input_ids):
        """Consume a 1-D list/tensor or [1, N] token tensor; return final logits.

        Token-at-a-time eviction makes results independent of chunk boundaries.
        Only the final [1, vocab] logits are kept, not a stream-sized logits list.
        Empty input leaves state unchanged and returns the previous logits (or None).
        """
        ids = torch.as_tensor(input_ids, dtype=torch.long, device=self.device)
        if ids.ndim == 1:
            ids = ids.unsqueeze(0)
        if ids.ndim != 2 or ids.shape[0] != 1:
            raise ValueError("Expected token IDs shaped [N] or [1, N]")
        for token in ids.split(1, dim=1):
            if token.numel():
                self._step(token)
        return self.last_logits

    def append_text(self, tokenizer, text):
        """Tokenize ONLY new text. Supply agent tags/newlines in the caller's format.

        Separate text chunks may tokenize differently than their concatenation
        (subword merges at boundaries). For exact replay, use the same token IDs.
        Do not repeatedly apply a chat template to the accumulated conversation.
        """
        return self.append_ids(tokenizer.encode(text, add_special_tokens=False))

    @contextmanager
    def temporary(self):
        """Fork by retaining references; restore even if the query raises an error.

        Use append_text/append_ids inside this block. Never mutate kv tensors in
        place. A query may evict its own working cache, but not the saved stream.
        Saved + working KV memory is at most roughly twice the normal capacity.
        """
        saved = self.kv, self.token_indices, self.seen, self.last_logits
        try:
            yield self
        finally:
            self.kv, self.token_indices, self.seen, self.last_logits = saved
