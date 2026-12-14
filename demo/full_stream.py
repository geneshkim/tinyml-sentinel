"""FullStream: the ordinary model with nothing dropped (cache_mode "full").

The baseline that the sink Stream is compared with. It has the same
feed/query/stats interface as streaming.Stream and frames the log in the same
chat turn, but it runs Transformers' own forward pass and keeps every key and
value it has computed. Nothing is evicted, so the cache grows with the log
until the model's context length is reached. Then feed raises ContextOverflow,
which runner.run.run_scenario records before it moves on.
"""

import time
from collections.abc import Sequence
from typing import Any

import torch
from transformers import DynamicCache

from runner.errors import ContextOverflow
from streaming import _chat_frame, _stop_ids


class FullStream:
    """A full-context stream: every token read stays in the cache."""

    def __init__(self, model: Any, tokenizer: Any, config: Any, reserve: int = 0) -> None:
        """Start an empty stream.

        Args:
            model: The loaded causal language model.
            tokenizer: Its tokenizer.
            config: Needs ``feed_chunk``, the tokens read per forward pass.
            reserve: Context positions kept free for a query (its prompt and
                reply). feed refuses text that would leave less than this.
        """
        self._model = model
        self._tokenizer = tokenizer
        self._device = model.model.embed_tokens.weight.device
        self._limit = int(model.config.max_position_embeddings)
        self._chunk = max(1, int(getattr(config, "feed_chunk", 1)))
        self._reserve = reserve
        self._stop = _stop_ids(model, tokenizer)
        opening, self._closing = _chat_frame(tokenizer)
        self._cache = DynamicCache()
        self._seen = 0
        self._fed_tokens = 0
        self._feed_seconds = 0.0
        self._query_tokens = 0
        self._query_seconds = 0.0
        self.feed(opening)

    def _encode(self, text: str) -> list[int]:
        return list(self._tokenizer.encode(text, add_special_tokens=False))

    @torch.inference_mode()
    def _read(self, ids: list[int]) -> Any:
        """Run the model over `ids`, extending the cache; return the last logits."""
        hidden = None
        for start in range(0, len(ids), self._chunk):
            part = torch.tensor([ids[start : start + self._chunk]], device=self._device)
            out = self._model.model(
                input_ids=part, past_key_values=self._cache, use_cache=True
            )
            self._cache = out.past_key_values
            self._seen += part.shape[1]
            hidden = out.last_hidden_state
        # As in the sink Stream, only the last position goes through the output layer.
        return self._model.lm_head(hidden[:, -1:, :])[:, -1, :]

    def feed(self, text: str) -> None:
        ids = self._encode(text)
        if not ids:
            return
        if self._seen + len(ids) + self._reserve > self._limit:
            raise ContextOverflow(
                f"{self._seen} tokens read, {len(ids)} more and {self._reserve} for a "
                f"query do not fit in {self._limit}"
            )
        start = time.perf_counter()
        self._read(ids)
        self._feed_seconds += time.perf_counter() - start
        self._fed_tokens += len(ids)

    def query(self, prompt: str, max_new_tokens: int) -> str:
        ids = self._encode(prompt + self._closing)
        if self._seen + len(ids) + max_new_tokens > self._limit:
            raise ContextOverflow(
                f"{self._seen} tokens read; a query of {len(ids)} tokens and a reply "
                f"of {max_new_tokens} do not fit in {self._limit}"
            )
        kept = self._seen
        reply: list[int] = []
        start = time.perf_counter()
        try:
            logits = self._read(ids)
            for _ in range(max_new_tokens):
                token = int(logits.argmax(dim=-1).item())
                if token in self._stop:
                    break
                reply.append(token)
                logits = self._read([token])
        finally:
            # Nothing from a check stays in the cache.
            # This Transformers version's crop takes minus the tokens to remove.
            self._cache.crop(kept - self._seen)
            self._seen = kept
        self._query_seconds += time.perf_counter() - start
        self._query_tokens += len(ids) + len(reply)
        return str(self._tokenizer.decode(reply, skip_special_tokens=True))

    @torch.inference_mode()
    def word_scores(self, prompt: str, words: Sequence[str]) -> dict[str, float]:
        """Log probability that the reply to `prompt` starts with each word.

        The same answer as streaming.Stream.word_scores gives, for the score
        formats: one pass over the prompt, nothing generated, and the cache
        left as it was.
        """
        first = {w: self._encode(w)[0] for w in words}
        if len(set(first.values())) != len(first):
            # Two words with one first token would share a score.
            raise ValueError(f"{list(words)} must start with different tokens")
        ids = self._encode(prompt + self._closing)
        if self._seen + len(ids) + 1 > self._limit:
            raise ContextOverflow(
                f"{self._seen} tokens read; a question of {len(ids)} tokens does not fit "
                f"in {self._limit}"
            )
        kept = self._seen
        start = time.perf_counter()
        try:
            logp = torch.log_softmax(self._read(ids).reshape(-1).float(), dim=-1)
            scores = {w: float(logp[token]) for w, token in first.items()}
        finally:
            # As in query: nothing from a check stays in the cache.
            self._cache.crop(kept - self._seen)
            self._seen = kept
        self._query_seconds += time.perf_counter() - start
        self._query_tokens += len(ids)
        return scores

    @property
    def cache_bytes(self) -> int:
        """Bytes of the stored keys and values, excluding weights and working tensors."""
        total = 0
        for layer in self._cache.layers:
            for tensor in (layer.keys, layer.values):
                if tensor is not None:
                    total += tensor.numel() * tensor.element_size()
        return total

    def stats(self) -> dict[str, Any]:
        stats: dict[str, Any] = {
            "cached_tokens": self._seen,
            "cache_bytes": self.cache_bytes,
            "seen_tokens": self._seen,
            "feed_seconds": self._feed_seconds,
            "query_seconds": self._query_seconds,
        }
        if self._feed_seconds:
            stats["feed_tokens_per_second"] = self._fed_tokens / self._feed_seconds
        if self._query_seconds:
            stats["query_tokens_per_second"] = self._query_tokens / self._query_seconds
        return stats
