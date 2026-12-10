"""StreamingQwen that reads several tokens per forward pass.

StreamingQwen runs one forward pass per token, so reading a log costs as much
as generating it. This subclass reads up to ``chunk`` tokens in one pass, the
way StreamingLLM's own demo does (``evict_for_space`` with ``num_coming`` set
to the chunk length).

What changes: space for the whole chunk is freed before the chunk is read. The
first token of a chunk therefore sees ``recent - chunk_length`` earlier tokens
plus the sinks, where token-at-a-time reading shows every token ``recent - 1``.
Until the cache first fills up, both give the same result.
"""

from typing import Any

import torch
from transformers.models.qwen2.modeling_qwen2 import eager_attention_forward

from streaming.sentinel_streaming import StreamingQwen, rotate


def keep_indices_for(length: int, sinks: int, recent: int, coming: int) -> list[int]:
    """Return the cache indices to keep so that ``coming`` new tokens fit."""
    if length + coming <= sinks + recent:
        return list(range(length))
    return list(range(sinks)) + list(range(length - (recent - coming), length))


class ChunkedStreamingQwen(StreamingQwen):
    """StreamingQwen whose ``append_ids`` reads ``chunk`` tokens per forward pass."""

    def __init__(self, model: Any, sinks: int = 4, recent: int = 508, chunk: int = 512):
        super().__init__(model, sinks=sinks, recent=recent)
        if chunk < 1:
            raise ValueError("chunk must be at least 1")
        self.chunk = min(chunk, recent)

    @torch.inference_mode()
    def _read(self, tokens: torch.Tensor) -> torch.Tensor:
        """Consume [1, N] token IDs in one pass; return [1, vocabulary] logits."""
        n = tokens.shape[1]
        keep = keep_indices_for(len(self.token_indices), self.sinks, self.recent, n)
        total = len(keep) + n
        h = self.model.model.embed_tokens(tokens)  # [1, N, hidden_size]
        positions = torch.arange(total, device=self.device)[None, :]
        cos, sin = self.model.model.rotary_emb(h, positions)
        # New token i sits at cache position len(keep) + i and sees nothing after it.
        mask = torch.full((n, total), float("-inf"), dtype=h.dtype, device=self.device)
        mask = mask.triu(diagonal=len(keep) + 1)[None, None]
        new_kv = []
        for i, layer in enumerate(self.model.model.layers):
            a = layer.self_attn
            x = layer.input_layernorm(h)
            q = a.q_proj(x).view(1, n, -1, a.head_dim).transpose(1, 2)
            k = a.k_proj(x).view(1, n, -1, a.head_dim).transpose(1, 2)
            v = a.v_proj(x).view(1, n, -1, a.head_dim).transpose(1, 2)
            if self.kv:
                old_k, old_v = self.kv[i]
                k = torch.cat((old_k[:, :, keep, :], k), dim=2)
                v = torch.cat((old_v[:, :, keep, :], v), dim=2)
            new_kv.append((k, v))  # saved before RoPE, as in StreamingQwen
            q = rotate(q, cos[:, -n:], sin[:, -n:])
            y, _ = eager_attention_forward(
                a, q, rotate(k, cos, sin), v, mask, scaling=a.scaling
            )
            h = h + a.o_proj(y.reshape(1, n, -1))
            h = h + layer.mlp(layer.post_attention_layernorm(h))
        logits = self.model.lm_head(self.model.model.norm(h[:, -1:]))[:, -1, :]
        self.kv = new_kv
        self.token_indices = [self.token_indices[j] for j in keep] + list(
            range(self.seen, self.seen + n)
        )
        self.seen += n
        self.last_logits = logits
        return logits

    def append_ids(self, input_ids: Any) -> Any:
        ids = torch.as_tensor(input_ids, dtype=torch.long, device=self.device)
        if ids.ndim == 1:
            ids = ids.unsqueeze(0)
        if ids.ndim != 2 or ids.shape[0] != 1:
            raise ValueError("Expected token IDs shaped [N] or [1, N]")
        for tokens in ids.split(self.chunk, dim=1):
            if tokens.numel():
                self._read(tokens)
        return self.last_logits
