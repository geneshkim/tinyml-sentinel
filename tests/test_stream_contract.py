import itertools
import os
import unittest

from runner.fake_stream import FakeStream
from tests.stream_contract import assert_stream_contract


def echo_context(context, prompt):
    """A reply that depends on everything in the context, like a real model's."""
    return f"OK\n{len(context)} {hash(context) % 1000}"


class LeakyStream(FakeStream):
    """Breaks the contract: the prompt and reply stay in the context."""

    def query(self, prompt, max_new_tokens):
        reply = super().query(prompt, max_new_tokens)
        self.text += prompt + reply
        return reply


class TimedStream(FakeStream):
    """A correct stream whose stats also carry a value that never repeats."""

    calls = itertools.count()

    def stats(self):
        return {**super().stats(), "tokens_per_second": next(self.calls)}


class NoTokenCountStream(FakeStream):
    def stats(self):
        return {"peak_memory_bytes": 0}


class StreamContractTest(unittest.TestCase):
    def test_fake_stream_passes(self):
        assert_stream_contract(lambda: FakeStream(reply_fn=echo_context))

    def test_stream_that_keeps_check_tokens_fails(self):
        with self.assertRaises(AssertionError):
            assert_stream_contract(lambda: LeakyStream(reply_fn=echo_context))

    def test_other_stats_keys_are_not_compared(self):
        assert_stream_contract(lambda: TimedStream(reply_fn=echo_context))

    def test_missing_cached_tokens_is_reported(self):
        with self.assertRaisesRegex(AssertionError, "cached_tokens"):
            assert_stream_contract(lambda: NoTokenCountStream(reply_fn=echo_context))

    @unittest.skipUnless(
        os.environ.get("SENTINEL_REAL_STREAM"),
        "set SENTINEL_REAL_STREAM=configs/default.json to test the real Stream",
    )
    def test_real_stream(self):
        from runner.config import load_config
        from runner.run import default_stream_factory

        # SENTINEL_AWQ_MODEL: the checkpoint's Hub id or folder, where it is not
        # in the repo root (a fresh Colab).
        config = load_config(
            os.environ["SENTINEL_REAL_STREAM"],
            awq_model=os.environ.get("SENTINEL_AWQ_MODEL"),
        )
        assert_stream_contract(default_stream_factory(config))


if __name__ == "__main__":
    unittest.main()
