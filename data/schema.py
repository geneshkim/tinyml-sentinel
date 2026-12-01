"""Shared definitions for the Data workstream (SDD 3.1.1, 3.1.2).

Everything here uses only the standard library, so no tokenizer or model is needed.
Positions are always EVENT INDICES (the `i` field), never token counts.
"""
import json
import os
import re

# --- 3.1.1 Scenario events -------------------------------------------------
EVENT_TYPES = ("start", "output", "finish")
EVENT_FIELDS = {"i": int, "agent": str, "type": str, "text": str}

# --- 3.1.2 Labels ----------------------------------------------------------
CASES = ("explicit", "implicit", "resolved", "clean")
NEEDS_ATTENTION_CASES = ("explicit", "implicit")
LABEL_FIELDS = ("scenario", "agent", "case", "needs_attention", "from_event")

# --- Provenance sidecar (meta.jsonl) ---------------------------------------
# Not part of the 3.1.2 interface, so scoring never reads it. It exists so that
# split.py can keep calibration / dev / test separate (R7) and so the memo can
# report real and synthetic results apart.
#   scenario   scenario id
#   source     rootse | nebius | trail | own_run | synthetic | handwritten | mix
#   origin_id  id of the original trajectory; one origin never spans two splits
#   real       True for real traces, False for synthetic or hand-written
#   case       same as the label (single-agent) or "mixed"
#   note       free text, e.g. the dataset's failure_reason

# Each event's text is cut to this many characters. Long file views and test
# logs would otherwise dominate the stream. Agree the value with Gene (7.2).
MAX_EVENT_CHARS = 1500


def truncate(text, limit=MAX_EVENT_CHARS):
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    head = int(limit * 0.7)
    tail = limit - head - 20
    return text[:head] + "\n...[truncated]...\n" + text[-tail:]


# --- One step layout for every source (Alex, Dec 1) ---------------------------
# A clean run and a problem run must differ only in the problem, never in how
# the converter wrote them. Every output event from every source is:
#     <thought>
#     [action] <command>          (omitted when the step ran no command)
#     [observation] <output>      (omitted when there is no output)
# with agent-framework boilerplate removed from the output.
_FENCE_LINE = re.compile(r"^\s*```[A-Za-z0-9_-]*\s*$", re.M)
_OBS_NOISE = [
    re.compile(r"<returncode>\s*-?\d+\s*</returncode>"),
    re.compile(r"</?output>"),
    re.compile(r"\[Python Interpreter:[^\]]*\]"),
    re.compile(r"\[Command finished with exit code -?\d+\]"),
    re.compile(r"\[The command completed with exit code -?\d+\.?[^\]]*\]"),
    re.compile(r"\(Open file:[^)]*\)\s*"),
    re.compile(r"\(Current directory:[^)]*\)\s*"),
    re.compile(r"^\s*bash-\$\s*$", re.M),
    re.compile(r"(Please )?[Rr]eview the changes and make sure[^\n]*?Edit the file again if necessary\.?"),
]


def decode_text(text):
    """Undo JSON-string encoding left in some dataset fields ("\\n", '\\"')."""
    text = (text or "").strip()
    for _ in range(3):
        if len(text) > 1 and text[0] == '"' and text[-1] == '"':
            try:
                text = json.loads(text).strip()
                continue
            except ValueError:
                pass
        break
    return text


def unescape_text(text):
    """Text that still carries JSON escapes (\\n, \\", \\t) where it should carry
    real characters; e.g. SWE-bench Pro tasks, which are several quoted strings
    joined together, so one json.loads cannot decode them."""
    if text.count("\\n") <= text.count("\n"):
        return text
    text = (text.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\t", "\t")
                .replace('\\"', '"').replace("\\\\", "\\"))
    # drop the quotes that wrapped each piece
    text = re.sub(r'(^|\n)"', r"\1", text)
    text = re.sub(r'"(\n|$)', r"\1", text)
    return text


def clean_observation(text):
    text = (text or "").replace("\r\n", "\n")
    cut = text.find("Reflect on the previous trajectories")
    if cut != -1:
        text = text[:cut]
    for pat in _OBS_NOISE:
        text = pat.sub("", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def render_step(thought, command="", observation=""):
    thought = _FENCE_LINE.sub("", (thought or "")).strip()
    parts = [thought] if thought else []
    command = (command or "").strip()
    if command:
        parts.append(f"[action] {command}")
    observation = clean_observation(observation)
    if observation:
        parts.append(f"[observation] {observation}")
    return "\n".join(parts)


def approx_tokens(text):
    """Rough token count (about 4 characters per token). For planning only."""
    return len(text) // 4 + 1


def make_label(scenario, agent, case, from_event=None):
    if case not in CASES:
        raise ValueError(f"unknown case {case!r}")
    label = {
        "scenario": scenario,
        "agent": agent,
        "case": case,
        "needs_attention": case in NEEDS_ATTENTION_CASES,
    }
    if label["needs_attention"]:
        if from_event is None:
            raise ValueError(f"{scenario}/{agent}: {case} needs a from_event")
        label["from_event"] = int(from_event)
    return label


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def append_jsonl(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def single_agent_events(task, steps, finish_text, agent="A"):
    """Build a single-agent session: event 0 is start, then one event per step,
    then finish. So dataset step k (0-based) lands on event k + 1."""
    events = [{"i": 0, "agent": agent, "type": "start", "text": truncate(task)}]
    for step_text in steps:
        events.append({"i": len(events), "agent": agent, "type": "output",
                       "text": truncate(step_text)})
    events.append({"i": len(events), "agent": agent, "type": "finish",
                   "text": finish_text})
    return events


def write_dataset(out_dir, scenarios):
    """scenarios: list of (scenario_id, events, labels, meta). Writes
    out_dir/scenarios/<id>.jsonl, out_dir/labels.jsonl and out_dir/meta.jsonl."""
    labels, metas = [], []
    for sid, events, sc_labels, meta in scenarios:
        write_jsonl(os.path.join(out_dir, "scenarios", f"{sid}.jsonl"), events)
        labels.extend(sc_labels)
        metas.append(meta)
    write_jsonl(os.path.join(out_dir, "labels.jsonl"), labels)
    write_jsonl(os.path.join(out_dir, "meta.jsonl"), metas)
