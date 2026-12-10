"""Stream (SDD 3.3.2): the feed/query/stats interface on top of StreamingQwen.

The runner makes one Stream per scenario with ``Stream(model, tokenizer, config)``.
The log sits inside one chat turn: the chat template's opening is fed first, then
the events as they arrive. A query appends the prompt and the template's closing
inside ``StreamingQwen.temporary()``, so nothing from a check stays in the cache.
"""

import time
from typing import Any

import torch

from streaming.chunked import ChunkedStreamingQwen
from streaming.sentinel_streaming import StreamingQwen

_PLACEHOLDER = "\x00LOG\x00"


def _chat_frame(tokenizer: Any) -> tuple[str, str]:
    """Return the chat template's text before and after a user message."""
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": _PLACEHOLDER}],
        tokenize=False,
        add_generation_prompt=True,
    )
    opening, closing = text.split(_PLACEHOLDER)
    return opening, closing


def _stop_ids(model: Any, tokenizer: Any) -> set[int]:
    ids = {tokenizer.eos_token_id}
    configured = getattr(model.generation_config, "eos_token_id", None)
    if isinstance(configured, int):
        ids.add(configured)
    elif configured:
        ids.update(configured)
    return {i for i in ids if i is not None}


def _warm_up(model: Any, tokenizer: Any) -> None:
    """Run one ordinary forward pass, once per model.

    The packed AWQ checkpoint prepares its layers on the first forward pass;
    StreamingQwen calls the layers directly and would skip that step.
    """
    if getattr(model, "_sentinel_warmed_up", False):
        return
    device = model.model.embed_tokens.weight.device
    with torch.inference_mode():
        model(
            input_ids=torch.tensor([[tokenizer.eos_token_id]], device=device),
            use_cache=False,
        )
    model._sentinel_warmed_up = True


class Stream:
    """A sink-mode stream: ``n_sinks`` first tokens plus the ``window`` most recent."""

    def __init__(self, model: Any, tokenizer: Any, config: Any) -> None:
        if config.cache_mode != "sink":
            raise NotImplementedError(
                f"cache_mode {config.cache_mode!r} is not connected yet; only 'sink' is"
            )
        _warm_up(model, tokenizer)
        self._tokenizer = tokenizer
        # feed_chunk 1 is StreamingQwen as written: one forward pass per token.
        chunk = getattr(config, "feed_chunk", 1)
        self._core: StreamingQwen
        if chunk > 1:
            self._core = ChunkedStreamingQwen(
                model, sinks=config.n_sinks, recent=config.window, chunk=chunk
            )
        else:
            self._core = StreamingQwen(
                model, sinks=config.n_sinks, recent=config.window
            )
        self._stop = _stop_ids(model, tokenizer)
        opening, self._closing = _chat_frame(tokenizer)
        self._fed_tokens = 0
        self._feed_seconds = 0.0
        self._query_tokens = 0
        self._query_seconds = 0.0
        self.feed(opening)

    def _encode(self, text: str) -> list[int]:
        return list(self._tokenizer.encode(text, add_special_tokens=False))

    def feed(self, text: str) -> None:
        ids = self._encode(text)
        start = time.perf_counter()
        self._core.append_ids(ids)
        self._feed_seconds += time.perf_counter() - start
        self._fed_tokens += len(ids)

    def query(self, prompt: str, max_new_tokens: int) -> str:
        ids = self._encode(prompt + self._closing)
        reply: list[int] = []
        start = time.perf_counter()
        with self._core.temporary():
            logits = self._core.append_ids(ids)
            for _ in range(max_new_tokens):
                token = int(logits.argmax(dim=-1).item())
                if token in self._stop:
                    break
                reply.append(token)
                logits = self._core.append_ids([token])
        self._query_seconds += time.perf_counter() - start
        self._query_tokens += len(ids) + len(reply)
        return str(self._tokenizer.decode(reply, skip_special_tokens=True))

    def stats(self) -> dict[str, Any]:
        stats: dict[str, Any] = {
            "cached_tokens": len(self._core.token_indices),
            "cache_bytes": self._core.cache_bytes,
            "seen_tokens": self._core.seen,
            "feed_seconds": self._feed_seconds,
            "query_seconds": self._query_seconds,
        }
        if self._feed_seconds:
            stats["feed_tokens_per_second"] = self._fed_tokens / self._feed_seconds
        if self._query_seconds:
            stats["query_tokens_per_second"] = self._query_tokens / self._query_seconds
        return stats
