"""Shared types for the file formats and interfaces in SDD 3.1 and 3.3."""

from collections.abc import Sequence
from typing import Any, Literal, Protocol, TypedDict


class Event(TypedDict):
    """One scenario event (SDD 3.1.1)."""

    i: int
    agent: str
    type: Literal["start", "output", "finish"]
    text: str


class Stream(Protocol):
    """What detection and the runner need from a Stream (SDD 3.3.2)."""

    def feed(self, text: str) -> None: ...

    def query(self, prompt: str, max_new_tokens: int) -> str: ...

    def stats(self) -> dict[str, Any]: ...


class ScoringStream(Stream, Protocol):
    """A Stream that can also say how likely each of some replies is."""

    def word_scores(self, prompt: str, words: Sequence[str]) -> dict[str, float]:
        """Log probability that the reply to `prompt` starts with each word."""
        ...
