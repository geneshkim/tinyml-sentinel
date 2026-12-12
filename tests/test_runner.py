import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

from detection.score import score
from runner.config import load_config
from runner.errors import ContextOverflow
from runner.fake_stream import FakeStream
from runner.run import due_agents, read_jsonl, run, run_scenario

ROOT = os.path.dirname(os.path.dirname(__file__))
MINI = os.path.join(ROOT, "tests", "fixtures", "mini")
CONFIGS = os.path.join(ROOT, "configs")


def stuck_if_two_failures(context, prompt):
    """Fake model: agent A is stuck once its log shows the failure twice."""
    if "Agent A's task" in prompt and context.count("[A] 1 failed") >= 2:
        return "ALERT\nThe same test keeps failing."
    return "OK\nMaking progress."


class ConfigTest(unittest.TestCase):
    def test_experiment_overrides_one_default(self):
        default = load_config(os.path.join(CONFIGS, "default.json"))
        no_sinks = load_config(os.path.join(CONFIGS, "no_sinks.json"))
        self.assertEqual(
            (default.n_sinks, no_sinks.n_sinks, no_sinks.name), (4, 0, "no_sinks")
        )
        changed = {
            k for k, v in no_sinks.to_dict().items() if v != default.to_dict()[k]
        }
        self.assertEqual(changed, {"name", "n_sinks"})

    def test_every_config_loads(self):
        for name in os.listdir(CONFIGS):
            with self.subTest(name=name):
                load_config(os.path.join(CONFIGS, name))

    def test_unknown_field_and_bad_value_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            for body in ('{"windw": 1}', '{"precision": "int8"}'):
                path = os.path.join(tmp, "bad.json")
                with open(path, "w") as f:
                    f.write(body)
                shutil.copy(os.path.join(CONFIGS, "default.json"), tmp)
                with self.assertRaises(ValueError):
                    load_config(path)

    def test_configs_in_another_folder_can_name_their_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "mine.json")
            with open(path, "w") as f:
                f.write('{"window": 64}')
            with self.assertRaisesRegex(ValueError, "missing"):
                load_config(path)
            config = load_config(path, defaults=os.path.join(CONFIGS, "default.json"))
        self.assertEqual((config.name, config.window, config.n_sinks), ("mine", 64, 4))

    def test_a_value_of_the_wrong_type_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            shutil.copy(os.path.join(CONFIGS, "default.json"), tmp)
            for body in ('{"with_context": "no"}', '{"check_every": 1.5}', '{"window": true}'):
                path = os.path.join(tmp, "bad.json")
                with open(path, "w") as f:
                    f.write(body)
                with self.subTest(body=body), self.assertRaisesRegex(ValueError, "must be"):
                    load_config(path)

    def test_missing_field_is_named(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "only.json")
            with open(path, "w") as f:
                f.write('{"window": 1}')
            with self.assertRaisesRegex(ValueError, "missing config field.*dataset"):
                load_config(path)


class RunnerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def config(self, name="default.json", **overrides):
        return load_config(
            os.path.join(CONFIGS, name),
            dataset=MINI,
            results_dir=self.tmp.name,
            **overrides,
        )

    def test_schedule(self):
        start = {"i": 0, "agent": "A", "type": "start"}
        self.assertEqual(due_agents(start, ["A"], 5), [])
        self.assertEqual(
            due_agents({"i": 5, "agent": "A", "type": "output"}, ["A", "B"], 5),
            ["A", "B"],
        )
        self.assertEqual(
            due_agents({"i": 7, "agent": "B", "type": "finish"}, ["A", "B"], 5), ["B"]
        )
        self.assertEqual(
            due_agents({"i": 10, "agent": "A", "type": "finish"}, ["A"], 5), ["A"]
        )

    def test_turn_end_schedule_checks_only_the_agent_that_stopped(self):
        stop = {"i": 5, "agent": "B", "type": "output", "text": "Which option?"}
        work = {"i": 5, "agent": "B", "type": "output", "text": "[action] ls"}
        self.assertEqual(due_agents(stop, ["A", "B"], 5, "turn_end"), ["B"])
        self.assertEqual(due_agents(work, ["A", "B"], 5, "turn_end"), [])

    def test_turn_end_run_passes_the_message_to_the_check(self):
        events = [
            {"i": 0, "agent": "A", "type": "start", "text": "Publish it."},
            {"i": 1, "agent": "A", "type": "output", "text": "[action] make\n[observation] ok"},
            {"i": 2, "agent": "A", "type": "output", "text": "I need the token to go on."},
            {"i": 3, "agent": "A", "type": "finish", "text": "exit"},
        ]
        stream = FakeStream(reply="BLOCKED")
        config = self.config(
            check_on="turn_end", reply_format="stop_score", with_context=False, score_threshold=-1.0
        )
        rows, _, _, _ = run_scenario("s", events, config, stream)
        self.assertEqual([(r["event"], r["needs_attention"]) for r in rows], [(2, True)])
        self.assertIn("I need the token to go on.", stream.prompts[0])

    def test_run_writes_one_row_per_check_and_scores(self):
        summary = run(
            self.config(),
            stream_factory=lambda: FakeStream(reply_fn=stuck_if_two_failures),
        )
        rows = read_jsonl(os.path.join(self.tmp.name, "default.jsonl"))
        # Interval checks at event 5 (A and B active) and 10 (A only); B's finish at 7.
        self.assertEqual(
            [(r["event"], r["agent"], r["needs_attention"]) for r in rows],
            [(5, "A", True), (5, "B", False), (7, "B", False), (10, "A", True)],
        )
        self.assertEqual([r["status"] for r in rows], ["", "", "", ""])
        self.assertEqual(
            set(rows[0]) - {"status", "score", "tier"},
            {
                "scenario",
                "event",
                "agent",
                "needs_attention",
                "reason",
                "parsed",
                "raw_reply",
            },
        )
        self.assertEqual(
            (summary["checks"], summary["unparsed_rate"], summary["invalid"]),
            (4, 0.0, False),
        )
        self.assertIn("cached_tokens", summary["stream_stats"])

        overall = score(
            os.path.join(self.tmp.name, "default.jsonl"),
            os.path.join(MINI, "labels.jsonl"),
        )["overall"]
        self.assertEqual(
            (
                overall["precision"],
                overall["recall"],
                overall["false_positive_rate"],
                overall["detection_delay"],
            ),
            (1.0, 1.0, 0.0, 0),
        )

    def test_task_line_is_passed_into_every_check(self):
        stream = FakeStream()
        run(self.config(), stream_factory=lambda: stream)
        self.assertTrue(
            all(
                "reject files over 10 MB" in p
                for p in stream.prompts
                if "Agent A's" in p
            )
        )
        self.assertEqual(
            stream.text.splitlines()[0],
            "[A] started. Task: Make the upload endpoint reject files over 10 MB.",
        )

    def test_unparsed_row_and_invalid_run(self):
        summary = run(
            self.config(max_unparsed_rate=0.5),
            stream_factory=lambda: FakeStream(reply="not sure"),
        )
        rows = read_jsonl(os.path.join(self.tmp.name, "default.jsonl"))
        self.assertEqual(
            {
                (r["needs_attention"], r["parsed"], r["reason"], r["raw_reply"])
                for r in rows
            },
            {(None, False, "", "not sure")},
        )
        self.assertEqual((summary["unparsed_rate"], summary["invalid"]), (1.0, True))

    def test_stats_are_recorded_at_every_event_that_had_a_check(self):
        path = os.path.join(self.tmp.name, "default.stats.jsonl")
        run(self.config(), stream_factory=FakeStream)
        trace = read_jsonl(path)
        self.assertEqual(
            [(t["scenario"], t["event"]) for t in trace],
            [("two_agents", 5), ("two_agents", 7), ("two_agents", 10)],
        )
        counts = [t["stats"]["cached_tokens"] for t in trace]
        self.assertTrue(counts[0] < counts[1] < counts[2])
        run(self.config(), stream_factory=FakeStream)  # resume adds nothing
        self.assertEqual(read_jsonl(path), trace)
        run(self.config("rule_based.json"))
        self.assertFalse(
            os.path.exists(os.path.join(self.tmp.name, "rule_based.stats.jsonl"))
        )

    def test_status_format_writes_the_status_to_each_row(self):
        def reply(context, prompt):
            if "In one sentence" in prompt:
                return "The same test keeps failing."
            stuck = "Agent A's task" in prompt and context.count("[A] 1 failed") >= 2
            return "STUCK" if stuck else "WORKING"

        run(
            self.config("status.json"),
            stream_factory=lambda: FakeStream(reply_fn=reply),
        )
        rows = read_jsonl(os.path.join(self.tmp.name, "status.jsonl"))
        self.assertEqual(
            [
                (r["agent"], r["status"], r["needs_attention"], r["reason"])
                for r in rows
            ],
            [
                ("A", "stuck", True, "The same test keeps failing."),
                ("B", "working", False, ""),
                ("B", "working", False, ""),
                ("A", "stuck", True, "The same test keeps failing."),
            ],
        )

    def test_rule_detector_needs_no_stream(self):
        run(self.config("rule_based.json"))
        rows = read_jsonl(os.path.join(self.tmp.name, "rule_based.jsonl"))
        self.assertEqual(
            [(r["agent"], r["needs_attention"]) for r in rows],
            [("A", True), ("B", False), ("B", False), ("A", True)],
        )
        self.assertTrue(all(r["parsed"] and r["raw_reply"] == "" for r in rows))

    def test_length_detector_alerts_on_event_count_alone(self):
        run(self.config("length_based.json", length_threshold=2))
        rows = read_jsonl(os.path.join(self.tmp.name, "length_based.jsonl"))
        self.assertTrue(
            rows and all(r["parsed"] and r["raw_reply"] == "" for r in rows)
        )
        self.assertEqual({r["needs_attention"] for r in rows}, {True, False})
        self.assertTrue(
            all(("threshold 2" in r["reason"]) == r["needs_attention"] for r in rows)
        )

    def test_resume_skips_finished_scenarios_and_drops_partial_rows(self):
        config = self.config()
        run(config, stream_factory=FakeStream)
        path = os.path.join(self.tmp.name, "default.jsonl")
        with open(path, "a") as f:  # rows from a scenario that never finished
            f.write(
                json.dumps(
                    {
                        "scenario": "half_done",
                        "event": 1,
                        "agent": "A",
                        "needs_attention": False,
                        "reason": "",
                        "parsed": True,
                        "raw_reply": "",
                    }
                )
                + "\n"
            )

        def must_not_run():
            raise AssertionError("a finished scenario was run again")

        summary = run(config, stream_factory=must_not_run)
        self.assertEqual(summary["checks"], 4)
        self.assertEqual({r["scenario"] for r in read_jsonl(path)}, {"two_agents"})

    def test_resume_refuses_changed_settings_unless_fresh(self):
        run(self.config(), stream_factory=FakeStream)
        changed = self.config(check_every=2)
        with self.assertRaises(SystemExit):
            run(changed, stream_factory=FakeStream)
        summary = run(changed, stream_factory=FakeStream, fresh=True)
        self.assertGreater(summary["checks"], 4)

    def test_a_fake_run_is_never_resumed_as_a_real_one(self):
        config = self.config()
        run(config, stream_factory=FakeStream, fake=True)
        self.assertFalse(os.path.exists(os.path.join(self.tmp.name, "default.jsonl")))

        def always_alert():
            return FakeStream(reply="ALERT\nStuck.")

        summary = run(config, stream_factory=always_alert)
        rows = read_jsonl(os.path.join(self.tmp.name, "default.jsonl"))
        self.assertEqual(summary["checks"], 4)
        self.assertTrue(all(r["needs_attention"] for r in rows))
        fake_rows = read_jsonl(os.path.join(self.tmp.name, "default.fake.jsonl"))
        self.assertFalse(any(r["needs_attention"] for r in fake_rows))

    def test_resume_refuses_changed_prompt_wording_unless_fresh(self):
        config = self.config()
        summary = run(config, stream_factory=FakeStream)
        self.assertTrue(summary["prompts"].startswith("v1-"))
        with mock.patch("detection.prompts.CHECK_PROMPT", "A new question about {agent}"):
            with self.assertRaises(SystemExit):
                run(config, stream_factory=FakeStream)
            changed = run(config, stream_factory=FakeStream, fresh=True)
        self.assertNotEqual(changed["prompts"], summary["prompts"])
        # The layout of the log is part of what the model reads.
        run(config, stream_factory=FakeStream, fresh=True)
        with mock.patch("detection.prompts.tag", lambda agent: f"<{agent}>"):
            with self.assertRaises(SystemExit):
                run(config, stream_factory=FakeStream)
        # A rule run reads no prompt, so its results stay valid.
        rules = self.config("rule_based.json")
        run(rules)
        with mock.patch("detection.prompts.CHECK_PROMPT", "A new question about {agent}"):
            self.assertIsNone(run(rules)["prompts"])

    def test_with_context_false_skips_the_second_query(self):
        streams = []

        def asking():
            streams.append(FakeStream(reply="ASKING"))
            return streams[-1]

        run(self.config(reply_format="status", with_context=False), stream_factory=asking)
        rows = read_jsonl(os.path.join(self.tmp.name, "default.jsonl"))
        self.assertTrue(rows and all(r["needs_attention"] for r in rows))
        self.assertEqual(len(streams[0].prompts), len(rows))  # one query per check

    def test_context_overflow_is_recorded(self):
        class SmallStream(FakeStream):
            def feed(self, text):
                if len(self.text) + len(text) > 400:
                    raise ContextOverflow()
                super().feed(text)

        events = read_jsonl(os.path.join(MINI, "scenarios", "two_agents.jsonl"))
        rows, _, overflow_event, _ = run_scenario(
            "two_agents", events, self.config(), SmallStream()
        )
        self.assertEqual((overflow_event, [r["event"] for r in rows]), (6, [5, 5]))
        summary = run(self.config(), stream_factory=SmallStream)
        self.assertEqual(summary["overflow"], [{"scenario": "two_agents", "event": 6}])


if __name__ == "__main__":
    unittest.main()
