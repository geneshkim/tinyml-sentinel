"""Config files (SDD 3.1.4): one JSON file per experiment.

An experiment file holds only the fields it changes. Everything else comes from
`default.json` in the same folder, so each experiment visibly changes one thing.
"""

import json
import os
from dataclasses import MISSING, asdict, dataclass, fields
from typing import Any


@dataclass(frozen=True)
class Config:
    """Settings for one experiment run."""

    name: str  # taken from the file name; names the result files
    # SDD 3.1.4
    model: str  # FP16 base model: Hub id or local folder
    precision: str  # fp16 | awq4
    cache_mode: str  # full | sink
    n_sinks: int  # 0 turns sinks off
    window: int  # recent tokens kept
    check_every: int  # events between checks (check_on=interval)
    dataset: str  # folder with scenarios/ and labels.jsonl
    # 4-bit AWQ checkpoint, used when precision is awq4: Hub id or local folder
    awq_model: str = "Qwen2.5-1.5B-Instruct-AWQ-W4A16"
    # Detection and runner settings
    detector: str = "model"  # model | rule | length
    length_threshold: int = 40  # detector=length alerts at this many output events
    # interval: every active agent, every check_every events and at its finish.
    # turn_end: only the agent that has just stopped without a tool call.
    check_on: str = "interval"
    reply_format: str = "alert_ok"  # alert_ok | status | status_score | stop_score
    # Score formats: flag an agent whose score is above this. The
    # score is kept in every result row, so another threshold needs no new run.
    score_threshold: float = 0.0
    # Score formats: a lower cut for a middle tier, "may need attention". A
    # score between the two is still an alert. None means two tiers only.
    watch_threshold: float | None = None
    # Tokens the sink Stream reads per forward pass; 1 is token-at-a-time.
    feed_chunk: int = 1
    # reply_format=status: ask for a sentence of context when the status needs attention
    with_context: bool = True
    max_new_tokens: int = 48
    retry_unparsed: bool = False
    sticky_flags: bool = True
    # Above this unparsed rate the summary marks the run invalid.
    max_unparsed_rate: float | None = None
    results_dir: str = "results"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_CHOICES: dict[str, tuple[str, ...]] = {
    "precision": ("fp16", "awq4"),
    "cache_mode": ("full", "sink"),
    "detector": ("model", "rule", "length"),
    "reply_format": ("alert_ok", "status", "status_score", "stop_score"),
    "check_on": ("interval", "turn_end"),
}


def _read(path: str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_config(path: str, defaults: str | None = None, **overrides: Any) -> Config:
    """Load an experiment config on top of ``default.json`` in the same folder.

    Args:
        path: The experiment's JSON file. Its name becomes ``Config.name``.
        defaults: The file to load it on top of, for configs kept in another
            folder, so that they need no copy of the defaults.
        **overrides: Field values that replace the file's. None is ignored.

    Raises:
        ValueError: On an unknown field or a value outside its choices.
    """
    values: dict[str, Any] = {}
    default_path = os.path.abspath(
        defaults or os.path.join(os.path.dirname(os.path.abspath(path)), "default.json")
    )
    if os.path.exists(default_path) and os.path.abspath(path) != default_path:
        values.update(_read(default_path))
    values.update(_read(path))
    values.update({k: v for k, v in overrides.items() if v is not None})
    values["name"] = os.path.splitext(os.path.basename(path))[0]

    known = {f.name for f in fields(Config)}
    unknown = sorted(set(values) - known)
    if unknown:
        raise ValueError(f"{path}: unknown config field(s) {unknown}")
    required = {f.name for f in fields(Config) if f.default is MISSING}
    missing = sorted(required - set(values))
    if missing:
        raise ValueError(f"{path}: missing config field(s) {missing}")
    # JSON has no way to say which type a field wants, and "no" or 1.5 would
    # otherwise load and behave as true or as a number of tokens.
    for f in fields(Config):
        value = values.get(f.name, f.default)
        if f.type in (int, bool, str) and type(value) is not f.type:
            raise ValueError(f"{path}: {f.name} must be {f.type.__name__}")
        if f.type is float and type(value) not in (int, float):
            raise ValueError(f"{path}: {f.name} must be a number")
    config = Config(**values)
    for field, choices in _CHOICES.items():
        if getattr(config, field) not in choices:
            raise ValueError(f"{path}: {field} must be one of {choices}")
    if config.check_every < 1:
        raise ValueError(f"{path}: check_every must be at least 1")
    if not 1 <= config.feed_chunk <= config.window:
        # A chunk larger than the window would evict everything but the sinks.
        raise ValueError(f"{path}: feed_chunk must be between 1 and window")
    return config
