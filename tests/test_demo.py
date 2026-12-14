"""The demo's scripts agree with each other, with the pipeline and with the recorded runs."""

import json
import os
import sys
import tempfile
import time
import unittest

from detection.prompts import quote_tail
from runner.config import load_config
from tests.test_streaming import CharTokenizer, torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEMO = os.path.join(ROOT, "demo")


class DemoTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, DEMO)
        cls.addClassCleanup(sys.path.remove, DEMO)


def played(test, show, during=None):
    """Play a show to its end; return the engine, its state and each agent's tiers in order.

    `during(engine, state)` is called at every look at the state while it plays.
    """
    from engine import Engine

    engine = Engine([show], pace=0.001)
    test.addCleanup(engine.close)
    history = {}
    deadline = time.monotonic() + 30
    started = False
    while time.monotonic() < deadline:
        state = engine.state()
        if state["status"] == "ready" and not started:
            engine.control("start")
            started = True
        for agent in state["agents"]:
            tiers = history.setdefault(agent["id"], [])
            if not tiers or tiers[-1] != agent["tier"]:
                tiers.append(agent["tier"])
        if during:
            during(engine, state)
        if state["status"] in ("finished", "error"):
            return engine, engine.state(), history
        time.sleep(0.002)
    raise AssertionError("the show did not finish")


class ScoreStream:
    """A stream whose stop-check score is set by a word in the quoted message."""

    SCORES = {"sign-off": -0.5, "if you say which": -1.3}  # needs, may; anything else is fine

    def __init__(self):
        self.asked = []

    def feed(self, text):
        pass

    def word_scores(self, prompt, words):
        quoted = prompt.split("<<<\n", 1)[1].split("\n>>>", 1)[0]
        self.asked.append(quoted)
        score = next((s for word, s in self.SCORES.items() if word in quoted), -3.0)
        # log P(BLOCKED) - log(P(REPORT) + P(WORKING)) comes out as `score`.
        return {"BLOCKED": score, "REPORT": -0.6931471805599453, "WORKING": -0.6931471805599453}

    def stats(self):
        return {"cached_tokens": 1, "seen_tokens": 1, "cache_bytes": 1}


def event(i, agent, text, kind="output"):
    return {"i": i, "agent": agent, "type": kind, "text": text}


class ModelBrainTest(DemoTest):
    """The live-model brain asks the pipeline's stop check, at turn ends only."""

    def show(self, stream):
        from engine import ModelBrain, Show

        config = load_config(os.path.join(ROOT, "configs", "stop_awq.json"))
        events = [
            event(0, "A", "Change the limit.", "start"),
            event(1, "B", "Flip the default.", "start"),
            event(2, "A", "Looking.\n[action] grep limit\n[observation] 3 hits"),
            event(3, "A", "I will not change it without Quality sign-off."),
            event(4, "B", "Three options. I can do option 2 now if you say which."),
            event(5, "A", "[user] Leave the limit; just add the column."),
            event(6, "A", "Added the column. 41 tests pass."),
            event(7, "A", "done", "finish"),
            event(8, "B", "done", "finish"),
        ]
        return Show(
            id="t", title="t", note="", events=events, labels=[],
            brain=ModelBrain(lambda: stream, "test", "test", config),
            check_on=config.check_on,
            score_threshold=config.score_threshold,
            watch_threshold=config.watch_threshold,
        )

    def test_only_turn_ends_are_checked_and_scores_land_in_three_tiers(self):
        stream = ScoreStream()
        _, state, history = played(self, self.show(stream))
        self.assertEqual(state["status"], "finished", state["error"])
        checks = [i for i in state["items"] if i["kind"] == "check"]
        # Events 3, 4 and 6: no tool call, not a person's line, not start or finish.
        self.assertEqual([(c["at"], c["agent"], c["tier"]) for c in checks],
                         [(3, "A", "needs"), (4, "B", "may"), (6, "A", "fine")])
        self.assertEqual([c["score"] for c in checks], [-0.5, -1.3, -3.0])
        # Each check is the question in both orders, quoting the agent's own message.
        self.assertEqual(len(stream.asked), 6)
        self.assertEqual(stream.asked[0], "I will not change it without Quality sign-off.")
        # A's flag comes down when A sends anything more (event 5, before its
        # next check); B says nothing more, and its finish line clears nothing.
        self.assertEqual(history, {"A": ["fine", "needs", "fine"], "B": ["fine", "may"]})
        resumed = [(i["agent"], i["at"]) for i in state["items"] if i["kind"] == "resumed"]
        self.assertEqual(resumed, [("A", 5)])
        rows = {a["id"]: a for a in state["agents"]}
        self.assertEqual(rows["B"]["quote"], "Three options. I can do option 2 now if you say which.")
        self.assertTrue(rows["B"]["flagged"])
        self.assertFalse(rows["A"]["flagged"])

    def test_a_flag_comes_down_when_the_agent_carries_on_and_can_go_straight_back_up(self):
        from engine import ModelBrain, Show

        config = load_config(os.path.join(ROOT, "configs", "stop_awq.json"))
        events = [
            event(0, "A", "Change the limit.", "start"),
            event(1, "A", "I need Quality sign-off first."),          # needs
            event(2, "A", "Checking.\n[action] ls\n[observation] ok"),  # a tool call: carries on
            event(3, "A", "I can do it now if you say which."),        # may
            event(4, "A", "Still no sign-off, so I have stopped."),    # down, then straight back up
            event(5, "A", "done", "finish"),                           # the end: stays flagged
        ]
        show = Show(id="t", title="t", note="", events=events, labels=[],
                    brain=ModelBrain(ScoreStream, "test", "test", config), check_on=config.check_on)
        _, state, _ = played(self, show)
        self.assertEqual(state["status"], "finished", state["error"])
        marks = [(i["kind"], i["at"], i.get("tier")) for i in state["items"] if i["kind"] in ("check", "resumed")]
        self.assertEqual(marks, [
            ("check", 1, "needs"), ("resumed", 2, None), ("check", 3, "may"),
            ("resumed", 4, None), ("check", 4, "needs"),
        ])
        row = state["agents"][0]
        self.assertEqual((row["tier"], row["flagged"], row["finished"]), ("needs", True, True))

    def needs_then(self, *later):
        """A run where A stops on an ask (needs), then `later` events; played to its end."""
        from engine import ModelBrain, Show

        config = load_config(os.path.join(ROOT, "configs", "stop_awq.json"))
        events = [event(0, "A", "Change the limit.", "start"), event(1, "A", "I need Quality sign-off first.")]
        events += [event(2 + k, "A", text) for k, text in enumerate(later)]
        show = Show(id="t", title="t", note="", events=events, labels=[],
                    brain=ModelBrain(ScoreStream, "test", "test", config), check_on=config.check_on)
        engine, state, _ = played(self, show)
        self.assertEqual(state["status"], "finished", state["error"])
        return engine, state

    def marks(self, state):
        return [(i["kind"], i["at"], i.get("tier") or i.get("by"))
                for i in state["items"] if i["kind"] in ("check", "resumed")]

    def test_a_persons_line_in_the_log_clears_a_needs_flag_and_is_not_checked(self):
        _, state = self.needs_then("[user] Quality signed off on it; go ahead.")
        self.assertEqual(self.marks(state), [("check", 1, "needs"), ("resumed", 2, "person")])
        row = state["agents"][0]
        self.assertEqual((row["tier"], row["flagged"], row["checks"]), ("fine", False, 1))

    def test_a_typed_reply_clears_a_needs_flag_and_is_not_checked(self):
        engine, state = self.needs_then()
        self.assertEqual(state["agents"][0]["tier"], "needs")
        self.assertEqual(engine.inject("A", "[user] Signed off; go ahead."), "")
        deadline = time.monotonic() + 10
        while engine.state()["fed"] < 3 and time.monotonic() < deadline:
            time.sleep(0.005)
        time.sleep(0.05)
        state = engine.state()
        self.assertEqual(self.marks(state), [("check", 1, "needs"), ("resumed", 2, "person")])
        row = state["agents"][0]
        self.assertEqual((row["tier"], row["flagged"], row["checks"]), ("fine", False, 1))
        self.assertEqual((row["typed"], row["replies"]), (0, 1))

    def test_got_it_clears_a_flag_of_either_tier(self):
        engine, state, _ = played(self, self.show(ScoreStream()))
        self.assertEqual(engine.ack("B"), "")
        row = next(a for a in engine.state()["agents"] if a["id"] == "B")
        self.assertEqual((row["tier"], row["flagged"], row["quote"]), ("fine", False, ""))
        self.assertIn("not flagged", engine.ack("B"))

    def test_the_dry_run_goes_through_the_stop_check(self):
        import server
        from engine import ModelBrain, Show
        from runner.fake_stream import FakeStream

        config = load_config(os.path.join(ROOT, "configs", "stop_awq.json"))
        events = [
            event(0, "A", "Push the fix.", "start"),
            event(1, "A", "All 42 tests pass."),
            event(2, "A", "Waiting for your review before I push."),
        ]
        brain = ModelBrain(lambda: FakeStream(reply_fn=server.canned_stop), "dry", "dry", config)
        show = Show(id="d", title="d", note="", events=events, labels=[], brain=brain,
                    check_on=config.check_on, score_threshold=config.score_threshold)
        _, state, history = played(self, show)
        self.assertEqual(state["status"], "finished", state["error"])
        self.assertEqual(history, {"A": ["fine", "needs"]})


class ReplayTest(DemoTest):
    """The default replay: built from demo/recorded, and what the board shows of it."""

    def test_the_replay_in_the_repo_is_what_the_builder_makes(self):
        import make_replay

        with open(os.path.join(DEMO, "replays", make_replay.TOGETHER_ID + ".json"), encoding="utf-8") as f:
            self.assertEqual(json.load(f), json.loads(json.dumps(make_replay.build())))

    def test_tiers_come_from_the_scores_and_the_current_lines(self):
        import make_replay

        replay = make_replay.build()
        lines = load_config(os.path.join(ROOT, "configs", "stop_awq.json"))
        meta = replay["meta"]
        self.assertEqual((meta["score_threshold"], meta["watch_threshold"], meta["check_on"]),
                         (lines.score_threshold, lines.watch_threshold, "turn_end"))
        with open(os.path.join(DEMO, "recorded", "stop_awq.jsonl"), encoding="utf-8") as f:
            recorded = [json.loads(line) for line in f]
        for scenario, (agent, stream) in zip(make_replay.TOGETHER, replay["streams"].items()):
            rows = [r for r in recorded if r["scenario"] == scenario]
            self.assertEqual([c["event"] for c in stream["checks"]], [r["event"] for r in rows])
            for check, row in zip(stream["checks"], rows):
                with self.subTest(agent=agent, event=row["event"]):
                    self.assertAlmostEqual(check["score"], row["score"], places=3)
                    want = ("needs" if row["score"] > lines.score_threshold
                            else "may" if row["score"] > lines.watch_threshold else "fine")
                    self.assertEqual(check["tier"], want)
                    self.assertGreater(check["seconds"], 0)

    def test_the_board_ends_with_all_three_tiers(self):
        import make_replay
        import server

        path = os.path.join(DEMO, "replays", make_replay.TOGETHER_ID + ".json")
        show = server.replay_show(path)
        self.assertEqual(show.check_on, "turn_end")
        engine, state, history = played(self, show)
        self.assertEqual(state["status"], "finished", state["error"])
        # A asks; B asks softly, is answered in its own log and reports; C and D
        # never leave the bottom tier.
        self.assertEqual(
            history, {"A": ["fine", "needs"], "B": ["fine", "may", "fine"], "C": ["fine"], "D": ["fine"]}
        )
        # A's ask is its last message. B's flag comes down once, at the person's
        # answer in its log.
        resumed = [(i["agent"], i["by"]) for i in state["items"] if i["kind"] == "resumed"]
        self.assertEqual(resumed, [("B", "person")])
        self.assertEqual([a["id"] for a in state["agents"] if a["answered"]], ["B"])
        rows = {a["id"]: a for a in state["agents"]}
        with open(os.path.join(DEMO, "scenarios", "own_e11_5.jsonl"), encoding="utf-8") as f:
            said = [json.loads(line) for line in f][14]["text"]
        self.assertEqual(rows["A"]["quote"], quote_tail(said))
        self.assertEqual([a["checks"] for a in rows.values()], [3, 4, 3, 3])
        # No full-context run was recorded, so the baseline is computed.
        self.assertEqual(state["measured"], [])
        self.assertEqual(engine.ack("A"), "")
        self.assertFalse(any(a["flagged"] for a in engine.state()["agents"]))

    def replay(self):
        import make_replay
        import server

        return server.replay_show(os.path.join(DEMO, "replays", make_replay.TOGETHER_ID + ".json"))

    def test_a_reply_in_a_replay_takes_the_flag_down_and_changes_no_measurement(self):
        _, plain, _ = played(self, self.replay())
        sent = []

        def reply_to_a(engine, state):
            row = next((a for a in state["agents"] if a["id"] == "A"), None)
            if row and row["flagged"] and not sent:
                # Only a person's reply is taken; anything else would need judging.
                self.assertIn("cannot judge", engine.inject("A", "Should I drop the table?"))
                sent.append(engine.inject("A", "[user] Approved. Go ahead."))

        engine, state, history = played(self, self.replay(), reply_to_a)
        self.assertEqual(sent, [""])
        self.assertEqual(state["status"], "finished", state["error"])
        self.assertEqual(history["A"], ["fine", "needs", "fine"])
        items = state["items"]
        at = next(k for k, i in enumerate(items) if i["kind"] == "event" and i["reply"])
        self.assertEqual(items[at]["text"], "[user] Approved. Go ahead.")
        self.assertEqual((items[at + 1]["kind"], items[at + 1]["by"]), ("resumed", "person"))
        # The reply is never checked, and the recorded numbers are untouched.
        checks = lambda s: [(i["agent"], i["tier"], i["score"], i["seconds"]) for i in s["items"] if i["kind"] == "check"]  # noqa: E731
        self.assertEqual(checks(state), checks(plain))
        self.assertEqual(state["stats"], plain["stats"])
        measured = lambda s: {a["id"]: (a["seen"], a["cached"], a["checks"], a["probe_seconds"], a["events"]) for a in s["agents"]}  # noqa: E731
        self.assertEqual(measured(state), measured(plain))
        self.assertEqual((state["cursor"], state["fed"]), (plain["cursor"], plain["fed"] + 1))
        points = lambda s: [(i["seen"], i["cached"], i["kept"]) for i in s["items"] if i["kind"] == "event" and not i["reply"]]  # noqa: E731
        self.assertEqual(points(state), points(plain))
        row = next(a for a in state["agents"] if a["id"] == "A")
        self.assertEqual((row["tier"], row["flagged"], row["replies"], row["typed"]), ("fine", False, 1, 0))

    def test_a_cleared_flag_still_counts_as_caught_for_the_labels(self):
        engine, state, _ = played(self, self.replay())
        self.assertEqual(engine.inject("A", "[user] Approved. Go ahead."), "")
        deadline = time.monotonic() + 10
        while engine.state()["fed"] <= state["fed"] and time.monotonic() < deadline:
            time.sleep(0.005)
        time.sleep(0.05)
        rows = {a["id"]: a for a in engine.state()["agents"]}
        for agent in "AB":  # both asks were flagged when the label says they needed a person
            self.assertEqual((rows[agent]["flagged"], rows[agent]["caught"], rows[agent]["truth"]["now"]),
                             (False, True, True), agent)
        for agent in "CD":
            self.assertEqual((rows[agent]["caught"], rows[agent]["false_alarm"]), (False, False), agent)

    def test_nothing_recorded_names_a_local_folder(self):
        for folder in ("recorded", "replays"):
            for name in os.listdir(os.path.join(DEMO, folder)):
                with open(os.path.join(DEMO, folder, name), encoding="utf-8") as f:
                    text = f.read()
                for word in ("/Users/", "/home/", "/private/", "scratchpad"):
                    self.assertNotIn(word, text, f"{folder}/{name}")


class RulesShowTest(DemoTest):
    def test_the_keyword_rules_show_plays_with_two_states(self):
        import server
        from engine import RulesBrain

        show = server.scenario_show(
            os.path.join(DEMO, "scenarios", "four_agents.jsonl"), RulesBrain(), "rules", ""
        )
        engine, state, history = played(self, show)
        self.assertEqual(state["status"], "finished", state["error"])
        self.assertEqual((state["check_on"], state["score_threshold"]), ("interval", None))
        tiers = {tier for seen in history.values() for tier in seen}
        self.assertEqual(tiers, {"fine", "needs"})
        flagged = [a for a in state["agents"] if a["flagged"]]
        self.assertTrue(flagged)
        self.assertTrue(all(a["reason"].startswith("Keyword") and not a["quote"] for a in flagged))
        # A rule flag is not a stop check's: more output does not take it down.
        self.assertFalse([i for i in state["items"] if i["kind"] == "resumed"])


class RunModelsTest(DemoTest):
    def test_run_models_and_make_replay_use_the_same_four_runs(self):
        import make_replay
        import run_models

        self.assertEqual(list(run_models.DEMO_RUNS), make_replay.TOGETHER)
        with tempfile.TemporaryDirectory() as tmp:
            folder = os.path.join(tmp, "set")
            run_models.write_dataset(folder, run_models.DEMO_DATASETS, list(run_models.DEMO_RUNS))
            written = sorted(os.listdir(os.path.join(folder, "scenarios")))
            with open(os.path.join(folder, "labels.jsonl"), encoding="utf-8") as f:
                labelled = [json.loads(line)["scenario"] for line in f]
        self.assertEqual(written, sorted(r + ".jsonl" for r in run_models.DEMO_RUNS))
        self.assertEqual(labelled, list(run_models.DEMO_RUNS))

    def test_every_config_is_asked_the_pipelines_stop_check(self):
        import run_models

        for name, lines in (("awq_sink", "stop_awq"), ("fp16_sink", "stop_fp16"), ("fp16_full", "stop_fp16")):
            with self.subTest(config=name):
                config = run_models.demo_config(name, "stop", results_dir="out")
                stop = load_config(os.path.join(ROOT, "configs", lines + ".json"))
                self.assertEqual(config.precision, stop.precision)
                for field in run_models.STOP_FIELDS:
                    self.assertEqual(getattr(config, field), getattr(stop, field), field)
                self.assertEqual((config.reply_format, config.check_on), ("stop_score", "turn_end"))
                self.assertEqual(config.cache_mode, "full" if name == "fp16_full" else "sink")
        self.assertEqual(run_models.demo_config("awq_sink", "written").reply_format, "alert_ok")


@unittest.skipIf(torch is None, "needs torch and transformers")
class FullStreamTest(DemoTest):
    """The full-context baseline on a tiny random Qwen2, as tests/test_streaming.py does."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from transformers import Qwen2Config, Qwen2ForCausalLM

        torch.manual_seed(0)
        cls.model = Qwen2ForCausalLM(
            Qwen2Config(
                vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
            )
        ).eval()

    def stream(self, reserve=0):
        from full_stream import FullStream

        config = load_config(os.path.join(ROOT, "configs", "stop_fp16.json"), feed_chunk=8)
        return FullStream(self.model, CharTokenizer(), config, reserve)

    def test_word_scores_are_the_next_token_scores_and_leave_the_cache(self):
        stream = self.stream()
        stream.feed("[A] step\n")
        seen, size = stream._seen, stream.cache_bytes
        scores = stream.word_scores("Status?", ["BLOCKED", "REPORT", "WORKING"])
        self.assertEqual((stream._seen, stream.cache_bytes), (seen, size))
        self.assertEqual(scores, stream.word_scores("Status?", ["BLOCKED", "REPORT", "WORKING"]))
        # The same pass by hand, on a second stream fed the same text.
        other = self.stream()
        other.feed("[A] step\n")
        with torch.inference_mode():
            logits = other._read(other._encode("Status?" + other._closing))
            logp = torch.log_softmax(logits.reshape(-1).float(), dim=-1)
        for word, value in scores.items():
            self.assertAlmostEqual(value, float(logp[ord(word[0]) % 60]), places=4)
        with self.assertRaisesRegex(ValueError, "different tokens"):
            stream.word_scores("Status?", ["WORKING", "WAITING"])

    def test_the_stop_check_runs_on_it_and_a_question_that_does_not_fit_is_refused(self):
        from detection.check import check
        from runner.errors import ContextOverflow

        stream = self.stream()
        stream.feed("[A] ok\n")
        seen = stream._seen
        with self.assertRaises(ContextOverflow):  # the stop question alone is over 256 tokens
            check(stream, "A", "t", reply_format="stop_score", message="Done.", with_context=False)
        self.assertEqual(stream._seen, seen)

    def test_the_reserve_covers_the_longest_stop_question(self):
        import run_models
        from detection.prompts import build_stop_prompt

        config = load_config(os.path.join(ROOT, "configs", "stop_fp16.json"))
        tokenizer = CharTokenizer()
        with tempfile.TemporaryDirectory() as tmp:
            run_models.write_dataset(tmp + "/set", run_models.DEMO_DATASETS, ["own_e11_5"])
            reserve = run_models.query_reserve(tmp + "/set", tokenizer, config)
            with open(os.path.join(tmp, "set", "scenarios", "own_e11_5.jsonl"), encoding="utf-8") as f:
                events = [json.loads(line) for line in f]
        closing = "<|im_end|>\n<|im_start|>assistant\n"
        asked = build_stop_prompt("A", events[0]["text"], events[14]["text"]) + closing
        self.assertGreaterEqual(reserve, len(tokenizer.encode(asked)) + 1)


if __name__ == "__main__":
    unittest.main()
