"""One check: ask the model about one agent through stream.query (SDD 3.3.3).

Three reply formats, chosen by `reply_format`:
  alert_ok      one query; the model writes ALERT or OK, then a sentence of reason.
  status        one query for a single status word (see STATUSES). A second query
                asks for a sentence of context, only when the status needs attention.
  status_score  the status question, but nothing is generated: the answer is how
                much the model favours ASKING or STUCK over WORKING or DONE as
                its next word, compared with a threshold. The written word is
                the favourite of four; a score keeps how close the call was, so
                the operating point can be chosen on tuning data. Context as in
                status.
  stop_score    asked when an agent ends a turn: its closing lines are quoted and
                the model chooses BLOCKED, REPORT or WORKING. Scored like
                status_score, as BLOCKED against the other two.
"""

import math
from dataclasses import replace

from detection.parse import parse_reply, parse_status
from detection.prompts import (
    STOP_WORDS,
    build_check_prompt,
    build_context_prompt,
    build_status_prompt,
    build_stop_prompt,
)
from detection.types import ScoringStream, Stream
from detection.verdict import (
    ALERT,
    ATTENTION_STATUSES,
    FINE,
    NEEDS,
    NO_ALERT,
    STATUSES,
    UNPARSED,
    Verdict,
    tier_of,
)

DEFAULT_MAX_NEW_TOKENS = 48
STATUS_MAX_NEW_TOKENS = 4
REPLY_FORMATS = ("alert_ok", "status", "status_score", "stop_score")
SCORE_FORMATS = ("status_score", "stop_score")


def _log_sum(values: list[float]) -> float:
    top = max(values)
    return top + math.log(sum(math.exp(v - top) for v in values))


def status_score(
    stream: ScoringStream,
    agent: str,
    task: str,
    threshold: float,
    watch_threshold: float | None = None,
) -> Verdict:
    """Answer the status question from the model's next-word scores.

    The score is log P(ASKING or STUCK) - log P(WORKING or DONE) for the first
    word of the reply. Above `threshold` is an alert. The status is the more
    likely word on the side the threshold chose.
    """
    words = [s.upper() for s in STATUSES]
    logp = stream.word_scores(build_status_prompt(agent, task), words)
    sides: dict[bool, list[str]] = {True: [], False: []}
    for word in words:
        sides[word.lower() in ATTENTION_STATUSES].append(word)
    score = _log_sum([logp[w] for w in sides[True]]) - _log_sum(
        [logp[w] for w in sides[False]]
    )
    tier = tier_of(score, threshold, watch_threshold)
    alert = tier != FINE
    word = max(sides[alert], key=lambda w: logp[w])
    return Verdict(
        ALERT if alert else NO_ALERT,
        raw_reply=f"{word} (score {score:+.3f}, threshold {threshold:+.2f})",
        status=word.lower(),
        tier=tier,
        score=score,
    )


def stop_score(
    stream: ScoringStream,
    agent: str,
    task: str,
    message: str,
    threshold: float,
    watch_threshold: float | None = None,
) -> Verdict:
    """Judge the message an agent stopped on, from the model's next-word scores.

    The score is log P(BLOCKED) - log P(REPORT or WORKING), averaged over the
    question asked with its choices in both orders. Above `threshold`
    is the top tier; between `watch_threshold` and `threshold` is the middle
    tier, for soft asks and reports that mention an open blocker. Both tiers
    are alerts.

    Raises:
        ValueError: If there is no message, which means the check was not made
            at the agent's own turn end (config check_on must be "turn_end").
    """
    if not message.strip():
        raise ValueError('stop_score needs the agent\'s message: set check_on to "turn_end"')
    rest = [w for w in STOP_WORDS if w != "BLOCKED"]
    both = [
        stream.word_scores(build_stop_prompt(agent, task, message, reverse), STOP_WORDS)
        for reverse in (False, True)
    ]
    score = sum(lp["BLOCKED"] - _log_sum([lp[w] for w in rest]) for lp in both) / 2
    logp = {w: (both[0][w] + both[1][w]) / 2 for w in STOP_WORDS}
    tier = tier_of(score, threshold, watch_threshold)
    word = "BLOCKED" if tier == NEEDS else max(rest, key=lambda w: logp[w])
    return Verdict(
        NO_ALERT if tier == FINE else ALERT,
        raw_reply=f"{word} (score {score:+.3f}, threshold {threshold:+.2f})",
        status=word.lower(),
        tier=tier,
        score=score,
    )


def check(
    stream: Stream,
    agent: str,
    task: str,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    retry_unparsed: bool = False,
    reply_format: str = "alert_ok",
    with_context: bool = True,
    score_threshold: float = 0.0,
    message: str = "",
    watch_threshold: float | None = None,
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
        reply_format: One of REPLY_FORMATS.
        with_context: In the status formats, ask for a sentence of context when
            the status needs attention.
        score_threshold: In the score formats, the score above which an agent
            is flagged. The stream must then have word_scores.
        message: In the stop_score format, the agent's latest message.
        watch_threshold: In the score formats, the lower score above which an
            agent is put in the middle tier ("may need attention").

    Raises:
        ValueError: If reply_format is not one of REPLY_FORMATS.
    """
    if reply_format not in REPLY_FORMATS:
        raise ValueError(f"reply_format must be one of {REPLY_FORMATS}")
    if reply_format == "stop_score":
        verdict = stop_score(  # type: ignore[arg-type]
            stream, agent, task, message, score_threshold, watch_threshold
        )
    elif reply_format == "status_score":
        verdict = status_score(  # type: ignore[arg-type]
            stream, agent, task, score_threshold, watch_threshold
        )
    elif reply_format == "status":
        # First query: one word, so a few tokens are enough and a longer reply
        # is cut off before it can turn into a sentence.
        verdict = parse_status(
            stream.query(build_status_prompt(agent, task), STATUS_MAX_NEW_TOKENS)
        )
    if reply_format != "alert_ok":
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
