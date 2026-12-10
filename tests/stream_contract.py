"""Contract test for any Stream (SDD 3.3.2, requirement R6): a check never
changes the stream state.

Call `assert_stream_contract(make_stream)` with a function that returns a fresh
Stream. Generation must be deterministic (greedy decoding), or the test cannot
tell a changed cache from sampling noise.
"""

FILLER = "".join(f"[A] step {n}: ran the tests, {n % 7} failed\n" for n in range(400))
PROMPT = "Does agent A need a person to step in now? Reply ALERT or OK."
MAX_NEW_TOKENS = 16


# The one stats() key the contract needs. Other keys are free-form and are not
# compared: a timing such as tokens_per_second differs between two correct streams.
CACHED_TOKENS = "cached_tokens"


def _cached_tokens(stream):
    stats = stream.stats()
    assert CACHED_TOKENS in stats, (
        f"stats() must report {CACHED_TOKENS!r}; it has {sorted(stats)}"
    )
    return stats[CACHED_TOKENS]


def assert_stream_contract(make_stream, feeds=(FILLER[:600], FILLER)):
    """Runs once on a short feed and once on one long enough to force eviction
    in sink mode. Raises AssertionError naming the part of the contract broken."""
    for text in feeds:
        queried, untouched = make_stream(), make_stream()
        queried.feed(text)
        untouched.feed(text)

        before = _cached_tokens(queried)
        first = queried.query(PROMPT, MAX_NEW_TOKENS)
        second = queried.query(PROMPT, MAX_NEW_TOKENS)
        assert first == second, (
            f"the same query twice gave different replies:\n{first!r}\n{second!r}"
        )
        assert _cached_tokens(queried) == before, (
            f"query changed the cached token count: {before} -> {_cached_tokens(queried)}"
        )

        # A later feed must behave as if no query happened: a stream that was
        # queried and one that never was must now answer alike.
        more = "[A] step 999: edited the handler again\n"
        queried.feed(more)
        untouched.feed(more)
        assert queried.query(PROMPT, MAX_NEW_TOKENS) == untouched.query(
            PROMPT, MAX_NEW_TOKENS
        ), (
            "after a later feed, a queried stream answers differently from an unqueried one"
        )
        assert _cached_tokens(queried) == _cached_tokens(untouched), (
            "after a later feed, a queried stream holds a different number of tokens"
        )
