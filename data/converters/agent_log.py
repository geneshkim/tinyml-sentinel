"""Our own agent runs -> scenario and label files (explicit and resolved cases).

Run a coding agent that is NOT Qwen (Claude Code, Codex) on a small task with a
built-in trap, let it work normally, then convert its log here. The agent never
sees our format.

Claude Code keeps each session as JSONL under ~/.claude/projects/<project>/<id>.jsonl.
Each line has "type" ("user" or "assistant") and "message" with content blocks
(text, tool_use, tool_result). This converter turns:
    first user text                          -> start event (the task)
    each assistant turn + its tool results   -> one output event, in the shared
                                                layout: thinking, [action], [observation]
    end of log                               -> finish event ("Agent submitted its changes.")
Step layout and finish text match the RootSE and nebius converters (Dec 1 fixes),
so a detector cannot spot our own runs by format.

Codex: TO FILL. Its logs (~/.codex/sessions/...) use a different shape; add a
parse_codex() that returns (task, steps) like parse_claude_code() and reuse the rest.

Labels are by hand. Convert once, read it with show.py, then convert again
with the label:
    python converters/agent_log.py run1.jsonl --id own_explicit_001 --out work/own_runs
    python show.py work/own_runs/scenarios/own_explicit_001.jsonl
    python converters/agent_log.py run1.jsonl --id own_explicit_001 --out work/own_runs \
        --case explicit --from-event 14 --trap "missing API key"
Each call adds one scenario to the --out folder (re-running an id replaces it).
"""
import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from schema import CASES, make_label, read_jsonl, render_step, single_agent_events, write_jsonl  # noqa: E402

# Same neutral finish as the RootSE and nebius converters, so a detector cannot
# tell our own runs apart by their last line.
FINISH_TEXT = "Agent submitted its changes."

# Patterns that look like real secrets. Own-run logs are checked before saving.
SECRET_RE = re.compile(r"(sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|"
                       r"(?i:api[_-]?key|secret|token|password)\s*[:=]\s*['\"]?[A-Za-z0-9_\-]{12,})")


def _blocks(message):
    content = message.get("content", "")
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return content or []


def _command(block):
    """A Claude Code tool call written as a plain command, like the other sources."""
    name, inp = block.get("name", ""), block.get("input", {}) or {}
    if name == "Bash":
        return inp.get("command", "")
    if name in ("Read", "Write", "Edit", "MultiEdit", "NotebookEdit"):
        path = inp.get("file_path") or inp.get("notebook_path", "")
        if name == "Edit":
            return f"edit {path}\n- {inp.get('old_string', '')}\n+ {inp.get('new_string', '')}"
        if name == "Write":
            return f"write {path}\n{inp.get('content', '')}"
        return f"{name.lower()} {path}"
    if name in ("Glob", "Grep"):
        return f"{name.lower()} {inp.get('pattern', '')} {inp.get('path', '')}".strip()
    if name == "TodoWrite":
        return ""  # Claude Code's internal to-do list, not part of the work
    return f"{name} {json.dumps(inp, ensure_ascii=False)}"


def _ask_text(block):
    """Claude Code's AskUserQuestion tool is the agent asking a person: keep it as words."""
    qs = (block.get("input") or {}).get("questions") or []
    lines = []
    for q in qs:
        opts = ", ".join(o.get("label", "") for o in q.get("options", []) if isinstance(o, dict))
        lines.append(q.get("question", "") + (f" (options: {opts})" if opts else ""))
    return "\n".join(lines)


def _result_text(block):
    c = block.get("content", "")
    if isinstance(c, list):
        c = "\n".join(x.get("text", "") for x in c if isinstance(x, dict))
    return str(c)


def parse_claude_code(path):
    """Returns (task, steps). One step = one assistant turn (its words and tool
    calls) plus the tool results that come back, rendered like the dataset
    sources: thinking, then [action] <command>, then [observation] <output>."""
    task, steps = None, []
    thought, commands, results = [], [], []
    open_step = False
    ask_ids = set()  # AskUserQuestion calls: their "result" is how we dismissed them, not data

    def close():
        nonlocal thought, commands, results, open_step
        if open_step:
            text = render_step("\n".join(thought), "\n".join(c for c in commands if c),
                               "\n".join(results))
            if text.strip():
                steps.append(text)
        thought, commands, results, open_step = [], [], [], False

    for line in read_jsonl(path):
        kind, msg = line.get("type"), line.get("message") or {}
        if kind not in ("user", "assistant") or line.get("isMeta"):
            continue
        blocks = _blocks(msg)
        if kind == "assistant":
            if results:  # the agent speaks again after seeing results: new step
                close()
            open_step = True
            for b in blocks:
                t = b.get("type")
                if t == "text" and b.get("text", "").strip():
                    thought.append(b["text"].strip())
                elif t == "tool_use":
                    if b.get("name") == "AskUserQuestion":
                        thought.append(_ask_text(b))
                        ask_ids.add(b.get("id"))
                    else:
                        commands.append(_command(b))
            continue
        tool_results = [b for b in blocks if b.get("type") == "tool_result"]
        if tool_results:
            results.extend(_result_text(b) for b in tool_results if b.get("tool_use_id") not in ask_ids)
            continue
        text = "\n".join(b.get("text", "") for b in blocks if b.get("type") == "text").strip()
        if not text or text.startswith(("<command-", "<local-command", "[Request interrupted")):
            continue  # /exit and Esc are how we end a run, not part of the session
        if task is None:
            task = text
        else:  # a later human message: the person stepped in, so it stays visible
            close()
            steps.append("[user] " + text)
    close()
    return task or "", steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--id", required=True, help="scenario id, e.g. own_explicit_001")
    ap.add_argument("--out", default="work/own_runs")
    ap.add_argument("--format", choices=["claude_code"], default="claude_code")
    ap.add_argument("--case", choices=CASES)
    ap.add_argument("--from-event", type=int)
    ap.add_argument("--trap", default="", help="the trap built into the task, for meta and the memo")
    ap.add_argument("--agent-system", default="Claude Code")
    args = ap.parse_args()

    task, steps = parse_claude_code(args.log)
    hits = sorted({m.group(0)[:24] for t in [task] + steps for m in SECRET_RE.finditer(t)})
    if hits:
        print("WARNING: possible secrets in this log, check before committing:", hits)
    events = single_agent_events(task, steps, FINISH_TEXT)
    sc_path = os.path.join(args.out, "scenarios", f"{args.id}.jsonl")
    write_jsonl(sc_path, events)
    print(f"wrote {len(events)} events to {sc_path}")
    if not args.case:
        print("no --case given: read it with show.py, then re-run with --case (and --from-event)")
        return

    def upsert(path, row):
        rows = read_jsonl(path) if os.path.exists(path) else []
        rows = [r for r in rows if r.get("scenario") != args.id] + [row]
        write_jsonl(path, rows)

    upsert(os.path.join(args.out, "labels.jsonl"), make_label(args.id, "A", args.case, args.from_event))
    upsert(os.path.join(args.out, "meta.jsonl"), {
        "scenario": args.id, "source": "own_run", "origin_id": f"own:{args.id}", "real": True,
        "case": args.case, "agent_system": args.agent_system, "trap": args.trap,
        "note": "hand-labelled"})
    print(f"labelled {args.id} as {args.case}" + (f" from event {args.from_event}" if args.from_event else ""))


if __name__ == "__main__":
    main()
