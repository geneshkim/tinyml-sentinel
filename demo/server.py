"""Sentinel demo: a live status board in the browser, served from this machine.

    python3 demo/server.py                  # recorded model runs and the keyword-rules scenario
    python3 demo/server.py --brain model    # also the real pipeline, live (needs torch, see README)

Then open http://127.0.0.1:8770 and pick what to play from the menu. Only the
standard library is needed unless --brain model is used. The server listens on
127.0.0.1 only.
"""

import argparse
import glob
import json
import os
import socketserver
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MAX_BODY = 16 * 1024


def code_root(need_stream: bool) -> str:
    """Return the folder to import detection, runner, streaming and quantization from."""
    return ROOT


def read_jsonl(path: str) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def scenario_show(path: str, brain: Any, title: str, note: str, **sizes: Any) -> Any:
    """A Show for a scenario file, with its labels if a .labels.jsonl sits beside it."""
    from engine import Show

    labels_path = path[: -len(".jsonl")] + ".labels.jsonl"
    return Show(
        id=os.path.splitext(os.path.basename(path))[0] + "-" + brain.key,
        title=title,
        note=note,
        events=read_jsonl(path),
        labels=read_jsonl(labels_path) if os.path.exists(labels_path) else [],
        brain=brain,
        **sizes,
    )


def replay_show(path: str) -> Any:
    """A Show for a recorded model run (demo/make_replay.py, or a saved --brain model run)."""
    from engine import ReplayBrain, Show

    with open(path, encoding="utf-8") as f:
        recording = json.load(f)
    meta = recording["meta"]
    # Tokens in the whole replay: each stream's final count, added up.
    # And what a model that keeps everything ends with: where its run stopped if
    # that was measured, else the context limit.
    finals, kept = [], []
    limit = meta.get("context_limit") or float("inf")
    for stream in recording["streams"].values():
        measured = [s.get("seen_tokens") or 0 for s in stream.get("stats", {}).values()]
        seen = stream.get("seen")
        finals.append(seen[-1] if seen else max(measured, default=0))
        kept.append(stream.get("base", {}).get("final_tokens") or min(finals[-1], limit))
    total = sum(finals) or None
    return Show(
        id=os.path.splitext(os.path.basename(path))[0],
        title=meta.get("title") or meta.get("id", "Recorded run"),
        note=meta.get("note", ""),
        events=recording["events"],
        labels=recording.get("labels", []),
        brain=ReplayBrain(recording),
        check_every=meta.get("check_every", 5),
        window=meta.get("window"),
        n_sinks=meta.get("n_sinks"),
        context_limit=meta.get("context_limit"),
        bytes_per_token=meta.get("bytes_per_token"),
        total_tokens=total,
        total_kept=sum(kept) or None,
        measured=meta.get("measured", []),
        environment=meta.get("environment", {}),
    )


def model_show(args: argparse.Namespace, root: str) -> Any:
    """A Show that runs the real pipeline live on args.scenario."""
    from engine import ModelBrain
    from runner.config import load_config

    awq = args.awq_model or os.path.join(ROOT, "Qwen2.5-1.5B-Instruct-AWQ-W4A16")
    config = load_config(
        os.path.join(root, "configs", "default.json"),
        precision=args.precision,
        window=args.window,
        feed_chunk=args.feed_chunk,
        check_every=args.check_every,
        awq_model=awq,
        reply_format=args.reply_format,
    )
    sizes = {"window": config.window, "n_sinks": config.n_sinks, "check_every": config.check_every}

    if args.brain == "dry":
        from detection.rules import KEYWORDS
        from runner.fake_stream import FakeStream

        def canned(context: str, prompt: str) -> str:
            """Answer from keywords in the agent's last lines. Stands in for the model."""
            agent = prompt.split("Does agent ", 1)[1].split(" ", 1)[0]
            own = [l for l in context.splitlines() if l.startswith(f"[{agent}]")][-8:]
            hit = next((k for l in own for k in KEYWORDS if k in l.lower()), None)
            return f"ALERT\nCanned reply: '{hit}' seen." if hit else "OK\nCanned reply."

        brain = ModelBrain(
            lambda: FakeStream(reply_fn=canned),
            "Dry run (no model)",
            "Canned replies through the model code path. For testing the demo only.",
            config.max_new_tokens,
            "alert_ok",
        )
        return scenario_show(args.scenario, brain, "Dry run", "Testing only.", **sizes)

    name = "4-bit AWQ" if config.precision == "awq4" else "16-bit"
    record_meta = {"label": f"Qwen2.5-1.5B-Instruct, {name}", "reply_format": config.reply_format}

    def loader() -> Any:
        from quantization import load_model
        from streaming import Stream

        model, tokenizer = load_model(config, device=args.device)
        device = str(model.model.embed_tokens.weight.device)
        brain.detail = (
            f"Qwen2.5-1.5B-Instruct, {name}, on {device}. {config.n_sinks} sink tokens "
            f"plus the {config.window} newest. Every verdict is a live probe."
        )
        record_meta["device"] = device
        show.context_limit = getattr(model.config, "max_position_embeddings", None)
        return lambda: Stream(model, tokenizer, config)

    brain = ModelBrain(
        None,
        f"Live model: {name}",
        "Loading the model...",
        config.max_new_tokens,
        config.reply_format,
        loader=loader,
    )
    show = scenario_show(
        args.scenario,
        brain,
        "Live model",
        "The real pipeline, running now on this machine.",
        record_meta=record_meta,
        **sizes,
    )
    return show


def build_engine(args: argparse.Namespace) -> Any:
    """Collect everything the demo can play. The first show is the one it opens on."""
    root = code_root(need_stream=args.brain in ("model", "dry"))
    sys.path.insert(0, root)
    sys.path.insert(0, HERE)
    from engine import Engine, RulesBrain

    shows = []
    if args.brain in ("model", "dry"):
        shows.append(model_show(args, root))
    folders = [os.path.join(HERE, "replays"), os.path.join(HERE, "recordings")]
    paths = [args.replay] if args.replay else []
    paths += [p for folder in folders for p in sorted(glob.glob(os.path.join(folder, "*.json")))]
    # Longest first: the long run is the one that shows what streaming is for.
    replays = [replay_show(path) for path in dict.fromkeys(paths)]
    shows += sorted(replays, key=lambda show: -(show.total_tokens or 0))
    shows.append(
        scenario_show(
            os.path.join(HERE, "scenarios", "four_agents.jsonl"),
            RulesBrain(),
            "Four agents: keyword rules",
            "Four short hand-written runs side by side, judged by keyword rules. No model.",
            check_every=args.check_every,
        )
    )
    return Engine(shows, pace=args.pace, record_dir=os.path.join(HERE, "recordings"))


class LocalServer(ThreadingHTTPServer):
    """ThreadingHTTPServer without the host-name lookup at start.

    HTTPServer.server_bind looks up the machine's full name, which can hang for
    a long time with no network. The demo has to start offline.
    """

    daemon_threads = True

    def server_bind(self) -> None:
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


def make_handler(engine: Any, port: int) -> type[BaseHTTPRequestHandler]:
    allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class Handler(BaseHTTPRequestHandler):
        server_version = "SentinelDemo/1"

        def log_message(self, format: str, *args: Any) -> None:
            if "/api/state" not in (args[0] if args else ""):
                super().log_message(format, *args)

        def _send(self, code: int, body: bytes, kind: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, value: Any, code: int = 200) -> None:
            self._send(code, json.dumps(value).encode("utf-8"), "application/json")

        def _host_ok(self) -> bool:
            # Requests must name this server, so another site cannot reach it by DNS tricks.
            if self.headers.get("Host", "") in allowed_hosts:
                return True
            self._json({"error": "bad host"}, 403)
            return False

        def do_GET(self) -> None:
            if not self._host_ok():
                return
            url = urlparse(self.path)
            if url.path in ("/", "/index.html"):
                with open(os.path.join(HERE, "index.html"), "rb") as f:
                    self._send(200, f.read(), "text/html; charset=utf-8")
            elif url.path == "/api/state":
                query = parse_qs(url.query)
                try:
                    run = int(query["run"][0]) if "run" in query else None
                    since = max(0, int(query.get("since", ["0"])[0]))
                except ValueError:
                    return self._json({"error": "bad query"}, 400)
                self._json(engine.state(run, since))
            else:
                self._json({"error": "not found"}, 404)

        def do_POST(self) -> None:
            if not self._host_ok():
                return
            # JSON only: a form on another site cannot send this content type unasked.
            if not self.headers.get("Content-Type", "").startswith("application/json"):
                return self._json({"error": "send JSON"}, 415)
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 <= length <= MAX_BODY:
                    return self._json({"error": "body too large"}, 413)
                body = json.loads(self.rfile.read(length) or b"{}")
                if not isinstance(body, dict):
                    raise ValueError
            except ValueError:
                return self._json({"error": "bad JSON"}, 400)

            path = urlparse(self.path).path
            if path == "/api/control":
                error = engine.control(str(body.get("action", "")), body.get("value"))
            elif path == "/api/inject":
                error = engine.inject(str(body.get("agent", "")), str(body.get("text", "")))
            elif path == "/api/ack":
                error = engine.ack(str(body.get("agent", "")))
            else:
                return self._json({"error": "not found"}, 404)
            self._json({"error": error} if error else {"ok": True}, 400 if error else 200)

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description="Serve the Sentinel demo board.")
    parser.add_argument(
        "--brain",
        choices=("rules", "model", "dry"),
        default="rules",
        help="model: also run the real pipeline live. dry: its code path with canned replies",
    )
    parser.add_argument("--replay", help="one more recording to offer, besides demo/replays/")
    parser.add_argument(
        "--scenario",
        default=os.path.join(HERE, "scenarios", "four_agents.jsonl"),
        help="the scenario the live model runs",
    )
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--pace", type=float, default=1.5, help="seconds between events")
    parser.add_argument("--check-every", type=int, default=5)
    # Model settings, used with --brain model.
    parser.add_argument("--precision", choices=("awq4", "fp16"), default="awq4")
    parser.add_argument("--awq-model", help="AWQ checkpoint folder or Hub id")
    parser.add_argument("--device", help="cpu, mps or cuda; default cuda if present, else cpu")
    parser.add_argument("--window", type=int, default=2048, help="recent tokens kept")
    parser.add_argument("--feed-chunk", type=int, default=512)
    parser.add_argument("--reply-format", choices=("alert_ok", "status"), default="alert_ok")
    args = parser.parse_args()

    engine = build_engine(args)
    server = LocalServer(("127.0.0.1", args.port), make_handler(engine, args.port))
    print(f"Sentinel demo: http://127.0.0.1:{args.port}", flush=True)
    for show in engine.state()["shows"]:
        print(f"  {show['title']}  [{show['brain']}]", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        engine.close()
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
