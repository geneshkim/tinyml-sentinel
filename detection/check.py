"""One check: ask the model about one agent through stream.query (SDD 3.3.3).

Two reply formats, chosen by `reply_format`:
  alert_ok  one query; the model writes ALERT or OK, then a sentence of reason.
  status    one query for a single status word (see STATUSES). A second query
            asks for a sentence of context, only when the status needs attention.
"""

from dataclasses import replace

from detection.parse import parse_reply, parse_status
from detection.prompts import (
    build_check_prompt,
    build_context_prompt,
    build_status_prompt,
)
from detection.types import Stream
from detection.verdict import ALERT, UNPARSED, Verdict

DEFAULT_MAX_NEW_TOKENS = 48
STATUS_MAX_NEW_TOKENS = 4
REPLY_FORMATS = ("alert_ok", "status")


def check(
    stream: Stream,
    agent: str,
    task: str,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    retry_unparsed: bool = False,
    reply_format: str = "alert_ok",
    with_context: bool = True,
) -> Verdict:
    """Ask the model whether one agent needs a person to step in.

    Args:
        stream: The stream holding the agents' recent output.
        agent: Tag of the agent to judge.
        task: The agent's start text, passed in because the start event may
            have been evicted from the stream.
        max_new_tokens: Length limit for the sentence of reason or context.
        retry_unparsed: In the alert_ok format, ask once more, with a stricter
            prompt, when the first reply cannot be parsed.
        reply_format: "alert_ok" or "status".
        with_context: In the status format, ask for a sentence of context when
            the status needs attention.

    Raises:
        ValueError: If reply_format is not one of REPLY_FORMATS.
    """
    if reply_format not in REPLY_FORMATS:
        raise ValueError(f"reply_format must be one of {REPLY_FORMATS}")
    if reply_format == "status":
        # First query: one word, so a few tokens are enough and a longer reply
        # is cut off before it can turn into a sentence.
        verdict = parse_status(
            stream.query(build_status_prompt(agent, task), STATUS_MAX_NEW_TOKENS)
        )
        # Second query only for a flagged agent: most checks are not flags, so
        # the sentence a person will read costs time only when it is needed.
        if verdict.outcome == ALERT and with_context:
            context = stream.query(
                build_context_prompt(agent, task, verdict.status), max_new_tokens
            )
            verdict = replace(verdict, reason=" ".join(context.split()))
        return verdict

    verdict = parse_reply(stream.query(build_check_prompt(agent, task), max_new_tokens))
    # Decoding is greedy, so asking the same prompt again gives the same reply;
    # the retry adds a stricter last line instead.
    if verdict.outcome == UNPARSED and retry_unparsed:
        verdict = parse_reply(
            stream.query(build_check_prompt(agent, task, retry=True), max_new_tokens)
        )
    return verdict
