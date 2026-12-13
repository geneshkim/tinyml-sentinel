"""A stand-in Stream with canned replies, for tests and dry runs without a model."""

from collections.abc import Callable, Sequence
from typing import Any


class FakeStream:
    """Keeps the fed text and answers every query from a fixed reply or a function."""

    def __init__(
        self,
        reply: str = "OK\nNothing to report.",
        reply_fn: Callable[[str, str], str] | None = None,
    ) -> None:
        """Create a fake stream.

        Args:
            reply: The answer to every query.
            reply_fn: If given, called with (context_text, prompt) to make the answer.
        """
        self.reply = reply
        self.reply_fn = reply_fn
        self.text = ""
        self.prompts: list[str] = []

    def feed(self, text: str) -> None:
        self.text += text

    def query(self, prompt: str, max_new_tokens: int) -> str:
        self.prompts.append(prompt)
        return self.reply_fn(self.text, prompt) if self.reply_fn else self.reply

    def word_scores(self, prompt: str, words: Sequence[str]) -> dict[str, float]:
        """Favour the word the canned reply starts with; the others tie well below."""
        reply = self.query(prompt, 1).strip().upper()
        return {w: (-0.1 if reply.startswith(w.upper()) else -5.0) for w in words}

    def stats(self) -> dict[str, Any]:
        return {"cached_tokens": len(self.text) // 4, "peak_memory_bytes": 0}
