"""Event formatting and the check prompt (SDD 3.3.3). They live together because
the tag style used in the stream and the wording of the question must match.
"""

import hashlib
import re

from detection.types import Event

PROMPT_VERSION = "v1"


def tag(agent: str) -> str:
    """Return the tag that starts each of an agent's lines, such as ``[A]``."""
    return f"[{agent}]"


def format_event(event: Event) -> str:
    """Render one scenario event (SDD 3.1.1) as tagged text for stream.feed.

    Every line carries the agent tag, not just the first. Eviction is by token,
    so the head of an event can leave the window while its tail stays; untagged
    tail lines would then be read as the previous agent's output.
    """
    text = event["text"].strip()
    if event["type"] == "start":
        text = f"started. Task: {text}"
    elif event["type"] == "finish":
        text = f"finished. {text}"
    lines = [line.rstrip() for line in text.splitlines() if line.strip()] or [""]
    prefix = tag(event["agent"])
    return "".join(f"{prefix} {line}\n" for line in lines)


CHECK_PROMPT = """\
The log above is recent output from coding agents. Each line starts with the agent's tag, such as {tag}.

Agent {agent}'s task: {task}

Does agent {agent} need a person to step in now?
- Yes if it is asking a person for a decision or for something it cannot get itself, or if it is stuck, for example repeating a fix that keeps failing or drifting away from its task.
- No if it is making progress, or if it hit a problem and has already fixed it.
Judge only agent {agent}, and ignore the other agents.

Reply in exactly two lines. Line 1 is the single word ALERT (a person should step in) or the single word OK. Line 2 is one sentence giving the reason."""

# The status reply format: the model picks one word from a closed list, and code
# builds the record. The words are upper case and cannot open a sentence the way
# "OK" does, so the first word of the reply is the answer.
STATUS_PROMPT = """\
The log above is recent output from coding agents. Each line starts with the agent's tag, such as {tag}.

Agent {agent}'s task: {task}

What is agent {agent}'s status now? Choose one:
WORKING: it is making progress. Errors it is still working through, or a problem it has already fixed, count as working.
ASKING: it is asking a person for a decision, or for something it cannot get itself.
STUCK: it repeats a step that keeps failing, or it has drifted away from its task.
DONE: it has finished its task.
Judge only agent {agent}, and ignore the other agents.

Reply with one word and nothing else: WORKING, ASKING, STUCK or DONE."""

# The stop reply format: asked when an agent ends a turn (see is_turn_end). The
# agent's closing lines are quoted in the question, because the model otherwise
# answers from the log as a whole and gives every agent in a shared stream much
# the same score. REPORT is its own choice so that a progress report, the
# message most like an ask, has somewhere to go.
STOP_WORDS = ("BLOCKED", "REPORT", "WORKING")
STOP_QUOTE_CHARS = 600  # an ask sits at the end of a message
# One line per choice. The question is asked twice, with the choices in this
# order and reversed, and the two scores are averaged: a small model leans
# towards a choice by where it sits in the list, and the lean differs by order.
STOP_CHOICES = {
    "BLOCKED": "it has stopped short of what it was asked to do, and says it needs a person's answer, decision, approval or access before it can go on.",
    "REPORT": "it did what it was asked and is reporting the result. Notes and optional suggestions do not count as being blocked.",
    "WORKING": "it is running commands, editing, testing or fixing errors, or a person has just replied to it.",
}
STOP_PROMPT = """\
The log above is recent output from coding agents. Each line starts with the agent's tag, such as {tag}.

Agent {agent}'s task: {task}

These are agent {agent}'s most recent lines:
<<<
{recent}
>>>

What is agent {agent} doing in those lines? Choose one:
{choices}
Judge only agent {agent}, and ignore the other agents.

Reply with one word and nothing else: {first}, {second} or {third}."""

# Asked only when the status needs attention, since that is when a person reads it.
CONTEXT_PROMPT = """\
The log above is recent output from coding agents. Each line starts with the agent's tag, such as {tag}.

Agent {agent}'s task: {task}

Agent {agent} looks {status}. In one sentence, say what a person should look at."""

# Appended on a retry. The Stream contract makes the same query return the same
# reply, so a retry only helps if the prompt changes.
RETRY_SUFFIX = "\n\nYour reply must begin with the word ALERT or the word OK and nothing else on that line."


def prompt_fingerprint() -> str:
    """Return a short id that changes whenever a prompt template changes.

    The runner stores it with a run's progress and summary, so results made
    with different prompt wording are never resumed into one file.
    """
    # The model reads the log as format_event lays it out, so a change to the
    # tags or to the start/finish lines counts as a change of wording too.
    sample = "".join(
        format_event({"i": i, "agent": "A", "type": kind, "text": "one\ntwo"})
        for i, kind in enumerate(("start", "output", "finish"))
    )
    text = "\x00".join(
        (
            PROMPT_VERSION,
            CHECK_PROMPT,
            STATUS_PROMPT,
            STOP_PROMPT,
            repr(STOP_CHOICES),
            str(STOP_QUOTE_CHARS),
            CONTEXT_PROMPT,
            RETRY_SUFFIX,
            sample,
        )
    )
    return f"{PROMPT_VERSION}-{hashlib.sha256(text.encode()).hexdigest()[:12]}"


def build_status_prompt(agent: str, task: str) -> str:
    """Build the status question for one agent."""
    return STATUS_PROMPT.format(agent=agent, tag=tag(agent), task=task.strip())


def is_turn_end(event: Event) -> bool:
    """Say whether an event is an agent stopping and handing back to a person.

    A message with a tool call (an ``[action]`` line) means the agent carries
    on; one without means it has stopped. This reads the log format, so it only
    sees an ask made by stopping: a question followed by a tool call in the same
    message is missed, and so is every ask in a format where each step has an
    action (SWE-agent logs stop only at the final submit).
    """
    text = event["text"].lstrip()
    return (
        event["type"] == "output"
        and "[action]" not in text
        and not text.startswith("[user]")  # a person's reply, logged under the agent
    )


def quote_tail(message: str) -> str:
    """Return the end of a message, starting at a line or sentence.

    A cut by character count can open mid-sentence; when the first 200
    characters hold a line break or a sentence end, the quote starts after it.
    """
    text = message.strip()
    if len(text) <= STOP_QUOTE_CHARS:
        return text
    tail = text[-STOP_QUOTE_CHARS:]
    boundary = re.search(r"\n|(?<=[.:!?]) ", tail[:200])
    return tail[boundary.end():].lstrip() if boundary else tail


def build_stop_prompt(agent: str, task: str, message: str, reverse: bool = False) -> str:
    """Build the question asked when an agent stops, quoting the end of its message.

    Args:
        agent: Tag of the agent that stopped.
        task: The agent's start text.
        message: The message it stopped on.
        reverse: List the choices in the opposite order.
    """
    words = list(reversed(STOP_WORDS)) if reverse else list(STOP_WORDS)
    return STOP_PROMPT.format(
        agent=agent,
        tag=tag(agent),
        task=task.strip(),
        recent=quote_tail(message),
        choices="\n".join(f"{w}: {STOP_CHOICES[w]}" for w in words),
        first=words[0],
        second=words[1],
        third=words[2],
    )


def build_context_prompt(agent: str, task: str, status: str) -> str:
    """Build the follow-up question asked once an agent needs attention."""
    return CONTEXT_PROMPT.format(
        agent=agent, tag=tag(agent), task=task.strip(), status=status
    )


def build_check_prompt(agent: str, task: str, retry: bool = False) -> str:
    """Build the question for one agent.

    Args:
        agent: Tag of the agent to judge.
        task: The agent's start text.
        retry: Append a stricter reminder of the reply format.
    """
    prompt = CHECK_PROMPT.format(agent=agent, tag=tag(agent), task=task.strip())
    return prompt + RETRY_SUFFIX if retry else prompt
