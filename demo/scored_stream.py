"""The status question read as a score, for the sink stream and the full one.

The pipeline's status format (reply_format "status") asks the model for one
word: WORKING, ASKING, STUCK or DONE. As written, the model lets the word it
favours most decide. Here the answer is a number instead:

    score = how much the model favours ASKING or STUCK over WORKING or DONE
            for its next token (a difference of log probabilities)

A score above `threshold` is answered as ASKING or STUCK, whichever of the two
the model favours; a score at or below it as WORKING or DONE. The reply is that
one word, so detection.check and the runner work unchanged, and the board still
gets one definite answer. A second line carries the score, which the status
parser ignores and the result files keep.

Only the status question is scored. Every other query (the sentence of context
asked once an agent is flagged) is generated as before.
"""

import time
from typing import Any

import torch

from full_stream import FullStream
from runner.errors import ContextOverflow
from streaming import Stream

# How the status prompt ends (detection.prompts.STATUS_PROMPT).
STATUS_END = "Reply with one word and nothing else: WORKING, ASKING, STUCK or DONE."
NEEDS_A_PERSON = ("ASKING", "STUCK")
DOES_NOT = ("WORKING", "DONE")


class _Scored:
    """query() answers the status question from next-token scores."""

    def _set_up_scoring(self, tokenizer: Any, threshold: float) -> None:
        self._threshold = threshold
        self._first = {
            word: tokenizer.encode(word, add_special_tokens=False)[0]
            for word in NEEDS_A_PERSON + DOES_NOT
        }
        if len(set(self._first.values())) != len(self._first):
            raise ValueError("the status words must start with different tokens")

    def _next_logits(self, ids: list[int]) -> Any:  # one per stream type, below
        raise NotImplementedError

    def query(self, prompt: str, max_new_tokens: int) -> str:
        if not prompt.rstrip().endswith(STATUS_END):
            return super().query(prompt, max_new_tokens)  # type: ignore[misc]
        ids = self._encode(prompt + self._closing)  # type: ignore[attr-defined]
        start = time.perf_counter()
        logits = self._next_logits(ids)
        logp = torch.log_softmax(logits.reshape(-1).float(), dim=-1)
        of = lambda words: torch.logsumexp(  # noqa: E731
            torch.stack([logp[self._first[w]] for w in words]), dim=0
        ).item()
        score = of(NEEDS_A_PERSON) - of(DOES_NOT)
        side = NEEDS_A_PERSON if score > self._threshold else DOES_NOT
        word = max(side, key=lambda w: logp[self._first[w]].item())
        self._query_seconds += time.perf_counter() - start  # type: ignore[attr-defined]
        self._query_tokens += len(ids)  # type: ignore[attr-defined]
        return f"{word}\nscore {score:+.3f}, threshold {self._threshold:+.2f}"


class ScoredStream(_Scored, Stream):
    """The sink stream with the scored status question."""

    def __init__(self, model: Any, tokenizer: Any, config: Any, threshold: float) -> None:
        super().__init__(model, tokenizer, config)
        self._set_up_scoring(tokenizer, threshold)

    @torch.inference_mode()
    def _next_logits(self, ids: list[int]) -> Any:
        with self._core.temporary():
            return self._core.append_ids(ids).clone()


class ScoredFullStream(_Scored, FullStream):
    """The full-context stream with the scored status question."""

    def __init__(
        self, model: Any, tokenizer: Any, config: Any, threshold: float, reserve: int = 0
    ) -> None:
        super().__init__(model, tokenizer, config, reserve)
        self._set_up_scoring(tokenizer, threshold)

    def _next_logits(self, ids: list[int]) -> Any:
        if self._seen + len(ids) + 1 > self._limit:
            raise ContextOverflow(
                f"{self._seen} tokens read; a question of {len(ids)} tokens does not fit "
                f"in {self._limit}"
            )
        kept = self._seen
        try:
            return self._read(ids).clone()
        finally:
            # As in FullStream.query: nothing from a check stays in the cache.
            self._cache.crop(kept - self._seen)
            self._seen = kept
