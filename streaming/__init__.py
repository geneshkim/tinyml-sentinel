"""Stream (SDD 3.3.2): the feed/query/stats interface on top of StreamingQwen.

The runner makes one Stream per scenario with ``Stream(model, tokenizer, config)``.
The log sits inside one chat turn: the chat template's opening is fed first, then
the events as they arrive. A query appends the prompt and the template's closing
inside ``StreamingQwen.temporary()``, so nothing from a check stays in the cache.
"""

import re
import time
from collections.abc import Sequence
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
        self._device = model.model.embed_tokens.weight.device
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
        # Every string the tokenizer maps to one reserved id: the chat-control
        # tokens and the ones not marked "special", such as <tool_call>.
        # Longest first, so a longer string wins over one it contains.
        reserved = sorted(tokenizer.get_added_vocab(), key=len, reverse=True)
        self._reserved = re.compile("|".join(map(re.escape, reserved)) or r"(?!)")
        opening, self._closing = _chat_frame(tokenizer)
        self._fed_tokens = 0
        self._feed_seconds = 0.0
        self._query_tokens = 0
        self._query_seconds = 0.0
        self._read(self._encode(opening, frame=True))

    def _encode(self, text: str, frame: bool = False) -> list[int]:
        """Token ids for `text`.

        Log and prompt text is data: a "<|im_end|>" an agent printed must stay
        plain text, or the log could close the user turn and write its own
        assistant reply. Only the chat frame (`frame=True`) may produce the
        tokenizer's reserved tokens.
        """
        if frame:
            return list(self._tokenizer.encode(text, add_special_tokens=False))

        def plain(piece: str) -> list[int]:
            return list(
                self._tokenizer.encode(
                    piece, add_special_tokens=False, split_special_tokens=True
                )
            )

        # split_special_tokens covers only the tokens marked special. A
        # reserved string is therefore also cut after its first character and
        # the two parts encoded apart, so neither can match it.
        ids: list[int] = []
        end = 0
        for match in self._reserved.finditer(text):
            word = match.group()
            ids += plain(text[end : match.start()]) + plain(word[:1]) + plain(word[1:])
            end = match.end()
        return ids + plain(text[end:])

    def _clock(self) -> float:
        """The time once queued GPU work has finished, so each span covers its own work."""
        if self._device.type == "cuda":
            torch.cuda.synchronize(self._device)
        elif self._device.type == "mps":
            torch.mps.synchronize()
        return time.perf_counter()

    def _read(self, ids: list[int]) -> None:
        start = self._clock()
        self._core.append_ids(ids)
        self._feed_seconds += self._clock() - start
        self._fed_tokens += len(ids)

    def feed(self, text: str) -> None:
        self._read(self._encode(text))

    def query(self, prompt: str, max_new_tokens: int) -> str:
        ids = self._encode(prompt) + self._encode(self._closing, frame=True)
        reply: list[int] = []
        start = self._clock()
        with self._core.temporary():
            logits = self._core.append_ids(ids)
            for step in range(max_new_tokens):
                token = int(logits.argmax(dim=-1).item())
                if token in self._stop:
                    break
                reply.append(token)
                if step + 1 < max_new_tokens:  # the last token needs no next one
                    logits = self._core.append_ids([token])
        self._query_seconds += self._clock() - start
        # Tokens that went through the model: the prompt, and every reply token
        # but a last one cut off by the limit, which is never fed back.
        capped = len(reply) == max_new_tokens
        self._query_tokens += len(ids) + len(reply) - (1 if capped and reply else 0)
        return str(self._tokenizer.decode(reply, skip_special_tokens=True))

    def word_scores(self, prompt: str, words: Sequence[str]) -> dict[str, float]:
        """Log probability that the reply to `prompt` starts with each word.

        One forward pass over the prompt and nothing generated, so it costs
        less than the shortest query. Like a query, it leaves the cache as it was.
        """
        first = {w: self._tokenizer.encode(w, add_special_tokens=False)[0] for w in words}
        if len(set(first.values())) != len(first):
            # Two words with one first token would share a score.
            raise ValueError(f"{list(words)} must start with different tokens")
        ids = self._encode(prompt) + self._encode(self._closing, frame=True)
        start = self._clock()
        with self._core.temporary():
            logits = self._core.append_ids(ids)
            logp = torch.log_softmax(logits.reshape(-1).float(), dim=-1)
            scores = {w: float(logp[token]) for w, token in first.items()}
        self._query_seconds += self._clock() - start
        self._query_tokens += len(ids)
        return scores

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
