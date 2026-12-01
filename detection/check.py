"""One check: ask the model about one agent through stream.query (SDD 3.3.3)."""

from detection.parse import parse_reply
from detection.prompts import build_check_prompt
from detection.types import Stream
from detection.verdict import UNPARSED, Verdict

DEFAULT_MAX_NEW_TOKENS = 48


def check(
    stream: Stream,
    agent: str,
    task: str,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    retry_unparsed: bool = False,
) -> Verdict:
    """Ask the model whether one agent needs a person to step in.

    Args:
        stream: The stream holding the agents' recent output.
        agent: Tag of the agent to judge.
        task: The agent's start text, passed in because the start event may
            have been evicted from the stream.
        max_new_tokens: Length limit for the reply.
        retry_unparsed: Ask once more, with a stricter prompt, when the first
            reply cannot be parsed.
    """
    verdict = parse_reply(stream.query(build_check_prompt(agent, task), max_new_tokens))
    if verdict.outcome == UNPARSED and retry_unparsed:
        verdict = parse_reply(
            stream.query(build_check_prompt(agent, task, retry=True), max_new_tokens)
        )
    return verdict
