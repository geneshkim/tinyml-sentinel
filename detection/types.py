"""Shared types for the file formats and interfaces in SDD 3.1 and 3.3."""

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
