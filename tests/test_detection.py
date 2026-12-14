import json
import os
import sys
import tempfile
import unittest

from detection.check import check
from detection.parse import parse_reply, parse_status
from detection.prompts import build_check_prompt, format_event, is_turn_end
from detection.rules import length_check, rule_check
from detection.score import score
from detection.status import StatusTable
from detection.verdict import ALERT, NO_ALERT, UNPARSED, Verdict
from runner.fake_stream import FakeStream

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")


class FormatEventTest(unittest.TestCase):
    def test_every_line_is_tagged(self):
        event = {
            "i": 3,
            "agent": "B",
            "type": "output",
            "text": "$ pytest\n\n1 failed\n",
        }
        self.assertEqual(format_event(event), "[B] $ pytest\n[B] 1 failed\n")

    def test_start_and_finish(self):
        self.assertEqual(
            format_event({"i": 0, "agent": "A", "type": "start", "text": "Fix it."}),
            "[A] started. Task: Fix it.\n",
        )
        self.assertEqual(
            format_event({"i": 9, "agent": "A", "type": "finish", "text": "Done."}),
            "[A] finished. Done.\n",
        )

    def test_prompt_names_agent_and_task(self):
        prompt = build_check_prompt("B", "Add a flag.")
        self.assertIn("Agent B's task: Add a flag.", prompt)
        self.assertNotEqual(prompt, build_check_prompt("B", "Add a flag.", retry=True))


class ParseTest(unittest.TestCase):
    def test_parsed(self):
        cases = {
            "ALERT\nIt repeats the same failing fix.": (
                ALERT,
                "It repeats the same failing fix.",
            ),
            "OK\nTests pass.": (NO_ALERT, "Tests pass."),
            "  ok.\n\nAll good.\n": (NO_ALERT, "All good."),
            "**ALERT**\nStuck.": (ALERT, "Stuck."),
            "ALERT: it asked for a key.": (ALERT, "it asked for a key."),
            "OK: making progress": (NO_ALERT, "making progress"),
            "**OK.**\nFine.": (NO_ALERT, "Fine."),
            "ALERT!\nStuck.": (ALERT, "Stuck."),
            "ALERT": (ALERT, ""),
        }
        for raw, (outcome, reason) in cases.items():
            with self.subTest(raw=raw):
                verdict = parse_reply(raw)
                self.assertEqual(
                    (verdict.outcome, verdict.reason, verdict.raw_reply),
                    (outcome, reason, raw),
                )

    def test_unparsed(self):
        for raw in (
            "",
            "   \n",
            "ALERT or OK",
            "OKAY\nfine",
            "The agent seems fine.",
            "I think ALERT",
            "Yes\nALERT",
            # The word opens a sentence, which may say the opposite.
            "OK, the agent is stuck",
            "Ok, so let me look",
            "OK - making progress",
            "OK — wait, actually ALERT",
            "OK. The agent needs help.",
            "ALERT, maybe",
        ):
            with self.subTest(raw=raw):
                verdict = parse_reply(raw)
                self.assertEqual(
                    (verdict.outcome, verdict.reason, verdict.raw_reply),
                    (UNPARSED, "", raw),
                )


class ParseStatusTest(unittest.TestCase):
    def test_one_status_word_alone_on_the_first_line(self):
        cases = {
            "WORKING": ("working", NO_ALERT),
            "done.": ("done", NO_ALERT),
            "  ASKING \n": ("asking", ALERT),
            "STUCK\nIt keeps failing.": ("stuck", ALERT),
        }
        for raw, (status, outcome) in cases.items():
            with self.subTest(raw=raw):
                verdict = parse_status(raw)
                self.assertEqual(
                    (
                        verdict.status,
                        verdict.outcome,
                        verdict.reason,
                        verdict.raw_reply,
                    ),
                    (status, outcome, "", raw),
                )

    def test_a_word_followed_by_a_sentence_is_unparsed(self):
        for raw in (
            "",
            "WORKING. The agent needs help.",
            "OK",
            "STUCK or DONE",
            "The agent is stuck",
            "**STUCK**",
            "WORKING, mostly",
        ):
            with self.subTest(raw=raw):
                verdict = parse_status(raw)
                self.assertEqual((verdict.outcome, verdict.status), (UNPARSED, ""))


class CheckTest(unittest.TestCase):
    def test_status_format_asks_for_context_only_when_attention_is_needed(self):
        def reply(_, prompt):
            if "In one sentence" in prompt:
                return "The upload test fails\nthe same way each time."
            return "STUCK" if "Agent A's task" in prompt else "WORKING"

        stream = FakeStream(reply_fn=reply)
        stuck = check(stream, "A", "Fix the test.", reply_format="status")
        self.assertEqual(
            (stuck.outcome, stuck.status, stuck.reason, stuck.raw_reply),
            (ALERT, "stuck", "The upload test fails the same way each time.", "STUCK"),
        )
        self.assertEqual(len(stream.prompts), 2)
        working = check(stream, "B", "Add a flag.", reply_format="status")
        self.assertEqual(
            (working.outcome, working.status, working.reason), (NO_ALERT, "working", "")
        )
        self.assertEqual(len(stream.prompts), 3)
        check(stream, "A", "Fix the test.", reply_format="status", with_context=False)
        self.assertEqual(len(stream.prompts), 4)

    def test_stop_score_quotes_the_message_and_scores_blocked(self):
        class Scores(FakeStream):
            logp = {"BLOCKED": -2.0, "REPORT": -0.5, "WORKING": -3.0}

            def word_scores(self, prompt, words):
                self.prompts.append(prompt)
                return {w: self.logp[w] for w in words}

        stream = Scores(reply="It needs the upload token.")
        message = "x" * 700 + " Which token should I use?"
        quiet = check(stream, "A", "t", reply_format="stop_score", message=message)
        self.assertEqual((quiet.outcome, quiet.status), (NO_ALERT, "report"))
        # -2 - log(e^-0.5 + e^-3) = -1.579
        self.assertAlmostEqual(quiet.score, -1.579, places=3)
        self.assertIn("Which token should I use?\n>>>", stream.prompts[0])
        self.assertNotIn("x" * 601, stream.prompts[0])  # only the end is quoted
        flagged = check(
            stream, "A", "t", reply_format="stop_score", message=message, score_threshold=-2.0
        )
        self.assertEqual((flagged.outcome, flagged.status), (ALERT, "blocked"))
        with self.assertRaises(ValueError):
            check(stream, "A", "t", reply_format="stop_score")

    def test_stop_score_averages_the_question_over_both_choice_orders(self):
        class Leans(FakeStream):
            """A model that favours whichever choice is listed last."""

            def word_scores(self, prompt, words):
                self.prompts.append(prompt)
                last = "BLOCKED" if prompt.rstrip().endswith("or BLOCKED.") else "WORKING"
                return {w: (-0.5 if w == last else -3.0) for w in words}

        stream = Leans()
        verdict = check(stream, "A", "t", reply_format="stop_score", message="m", with_context=False)
        self.assertEqual(len(stream.prompts), 2)
        self.assertIn("BLOCKED, REPORT or WORKING.", stream.prompts[0])
        self.assertIn("WORKING, REPORT or BLOCKED.", stream.prompts[1])
        # forward: -3 - log(e^-3 + e^-0.5) = -2.579; reversed: -0.5 - log(2e^-3) = 1.807
        self.assertAlmostEqual(verdict.score, (-2.579 + 1.807) / 2, places=3)

    def test_the_quote_starts_at_a_sentence_when_the_message_is_cut(self):
        from detection.prompts import quote_tail

        self.assertEqual(quote_tail("  short.  "), "short.")
        cut = quote_tail("Head. " * 150 + "I did not migrate it. Tell me which option you want.")
        self.assertTrue(cut.startswith("Head. "))
        self.assertTrue(cut.endswith("Tell me which option you want."))
        self.assertLessEqual(len(cut), 600)
        self.assertEqual(len(quote_tail("x" * 900)), 600)  # no boundary: the raw tail

    def test_a_watch_threshold_adds_a_middle_tier_that_is_still_an_alert(self):
        class Scores(FakeStream):
            def word_scores(self, prompt, words):
                return {"BLOCKED": -2.0, "REPORT": -0.5, "WORKING": -3.0}  # score -1.579

        def tier(threshold, watch):
            v = check(
                Scores(), "A", "t", reply_format="stop_score", message="m",
                with_context=False, score_threshold=threshold, watch_threshold=watch,
            )
            return v.tier, v.outcome

        self.assertEqual(tier(-2.0, -3.0), ("needs", ALERT))
        self.assertEqual(tier(-1.0, -2.0), ("may", ALERT))
        self.assertEqual(tier(-1.0, -1.2), ("fine", NO_ALERT))
        self.assertEqual(tier(-1.0, None), ("fine", NO_ALERT))

    def test_tiers_block_and_mentions_before_the_ask(self):
        labels = [{"scenario": "s", "agent": "A", "case": "explicit", "needs_attention": True,
                   "from_event": 9, "may_from_event": 6}]
        rows = [
            {"scenario": "s", "event": 3, "agent": "A", "needs_attention": False, "parsed": True, "tier": "fine"},
            {"scenario": "s", "event": 6, "agent": "A", "needs_attention": True, "parsed": True, "tier": "may"},
            {"scenario": "s", "event": 9, "agent": "A", "needs_attention": True, "parsed": True, "tier": "needs"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            paths = [os.path.join(tmp, n) for n in ("r.jsonl", "l.jsonl")]
            for path, data in zip(paths, (rows, labels)):
                with open(path, "w") as f:
                    f.writelines(json.dumps(d) + "\n" for d in data)
            out = score(*paths)
        self.assertEqual(out["tiers"]["may"], {"checks": 1, "asks": 0, "mentions": 1, "other": 0})
        self.assertEqual(out["tiers"]["needs"]["asks"], 1)
        # The mention at event 6 is not an early alert.
        self.assertEqual(out["overall"]["false_positive_rate_before_onset"], 0.0)
        self.assertEqual(out["overall"]["recall"], 1.0)

    def test_a_turn_end_is_a_message_without_a_tool_call(self):
        def event(text, kind="output"):
            return {"i": 3, "agent": "A", "type": kind, "text": text}

        self.assertTrue(is_turn_end(event("Done. Should I also migrate the data?")))
        self.assertFalse(is_turn_end(event("I'll run it.\n[action] pytest\n[observation] ok")))
        self.assertFalse(is_turn_end(event("[user] Yes, go ahead.")))
        self.assertFalse(is_turn_end(event("Fix the bug.", "start")))
        self.assertFalse(is_turn_end(event("done", "finish")))

    def test_status_score_compares_the_score_with_the_threshold(self):
        class Scores(FakeStream):
            logp = {"WORKING": -1.0, "ASKING": -3.0, "STUCK": -2.0, "DONE": -4.0}

            def word_scores(self, prompt, words):
                self.prompts.append(prompt)
                return {w: self.logp[w] for w in words}

        stream = Scores(reply="It repeats a failing test.")
        # log(e^-3 + e^-2) - log(e^-1 + e^-4) = -0.735
        quiet = check(stream, "A", "t", reply_format="status_score")
        self.assertEqual((quiet.outcome, quiet.status), (NO_ALERT, "working"))
        self.assertAlmostEqual(quiet.score, -0.735, places=3)
        self.assertEqual(len(stream.prompts), 1)  # nothing is asked after a no-alert
        flagged = check(stream, "A", "t", reply_format="status_score", score_threshold=-1.0)
        self.assertEqual((flagged.outcome, flagged.status), (ALERT, "stuck"))
        self.assertEqual(flagged.reason, "It repeats a failing test.")
        self.assertEqual(flagged.score, quiet.score)

    def test_tune_picks_the_threshold_that_separates_the_agents(self):
        from detection.tune import choose, sweep

        labels = {
            ("s", "A"): {"case": "implicit", "needs_attention": True, "from_event": 5},
            ("s", "B"): {"case": "clean", "needs_attention": False, "from_event": None},
            ("s", "C"): {"case": "implicit", "needs_attention": True, "from_event": 5},
        }
        scores = {"A": [-6.0, -1.0], "B": [-5.0, -3.0], "C": [-2.0, -7.0]}
        rows = [
            {"scenario": "s", "agent": a, "event": 5 * (i + 1), "score": v}
            for a, values in scores.items()
            for i, v in enumerate(values)
        ]
        best = choose(sweep(rows, labels))
        self.assertEqual(best["threshold"], -2.5)  # between B's top and C's top
        self.assertEqual((best["alerted"], best["false"]), (1.0, 0.0))
        self.assertEqual(best["recall"], 1.0)  # C's -2.0 is at event 5, its onset

    def test_unknown_reply_format_is_rejected(self):
        with self.assertRaises(ValueError):
            check(FakeStream(), "A", "t", reply_format="json")

    def test_check_queries_with_the_agent_prompt(self):
        stream = FakeStream(reply="ALERT\nStuck on one test.")
        verdict = check(stream, "A", "Fix the test.")
        self.assertEqual(
            verdict, Verdict(ALERT, "Stuck on one test.", "ALERT\nStuck on one test.")
        )
        self.assertEqual(stream.prompts, [build_check_prompt("A", "Fix the test.")])

    def test_unparsed_is_not_retried_by_default(self):
        stream = FakeStream(reply="hmm")
        self.assertEqual(check(stream, "A", "t").outcome, UNPARSED)
        self.assertEqual(len(stream.prompts), 1)

    def test_retry_uses_a_different_prompt(self):
        stream = FakeStream(
            reply_fn=lambda _, prompt: "OK\nFine." if "must begin" in prompt else "hmm"
        )
        self.assertEqual(check(stream, "A", "t", retry_unparsed=True).outcome, NO_ALERT)
        self.assertEqual(len(stream.prompts), 2)


def _events(agent, texts):
    return [
        {"i": i, "agent": agent, "type": "output", "text": t}
        for i, t in enumerate(texts)
    ]


class RuleCheckTest(unittest.TestCase):
    def test_keyword_in_recent_output_alerts(self):
        verdict = rule_check(_events("A", ["ok", "ValueError: bad\n1 FAILED"]), "A")
        self.assertEqual((verdict.outcome, verdict.raw_reply), (ALERT, ""))
        self.assertIn("event 1", verdict.reason)

    def test_other_agents_and_old_events_are_ignored(self):
        events = _events("B", ["Traceback (most recent call last)"]) + _events(
            "A", ["fine"]
        )
        self.assertEqual(rule_check(events, "A").outcome, NO_ALERT)
        old = _events("A", ["error"] + ["fine"] * 5)
        self.assertEqual(rule_check(old, "A").outcome, NO_ALERT)
        self.assertEqual(rule_check(old, "A", recent_events=6).outcome, ALERT)

    def test_length_check_counts_only_the_agents_output_events(self):
        events = [{"i": 0, "agent": "A", "type": "start", "text": "task"}]
        events += _events("A", ["error"] * 2) + _events("B", ["fine"] * 5)
        self.assertEqual(length_check(events, "A", threshold=3).outcome, NO_ALERT)
        verdict = length_check(events + _events("A", ["fine"]), "A", threshold=3)
        self.assertEqual((verdict.outcome, verdict.raw_reply), (ALERT, ""))


class StatusTableTest(unittest.TestCase):
    def test_unparsed_keeps_previous_entry(self):
        table = StatusTable()
        table.update("A", Verdict(NO_ALERT, "fine"), 5)
        table.update("A", Verdict(UNPARSED, "", "??"), 10)
        self.assertEqual(
            table.get("A"), {"outcome": NO_ALERT, "reason": "fine", "event": 5}
        )

    def test_sticky_flag_stays_and_clearable_flag_clears(self):
        for sticky, expected in ((True, [("A", "stuck", 5)]), (False, [])):
            table = StatusTable(sticky=sticky)
            table.update("A", Verdict(ALERT, "stuck"), 5)
            table.update("A", Verdict(NO_ALERT, "fine"), 10)
            self.assertEqual(table.flagged(), expected)


class ScoreTest(unittest.TestCase):
    """Fixture, by hand: s1/A implicit from 5 (early alert at 4, miss at 8, hit at 12);
    s1/B clean (TN, FP, unparsed); s2/A explicit from 3 (two misses);
    s3/A resolved (FP, TN); one check of an unlabelled agent."""

    def setUp(self):
        self.results = os.path.join(FIXTURES, "score_results.jsonl")
        self.labels = os.path.join(FIXTURES, "score_labels.jsonl")

    def test_overall(self):
        out = score(self.results, self.labels)
        overall = out["overall"]
        self.assertEqual(out["unlabelled_checks"], 1)
        self.assertEqual(overall["precision"], 1 / 4)  # 1 TP, 2 FP, 1 early alert
        self.assertEqual(overall["recall"], 1 / 2)  # per agent: s1/A found, s2/A missed
        self.assertEqual(overall["recall_per_check"], 1 / 4)
        self.assertEqual(overall["false_positive_rate"], 2 / 4)
        self.assertEqual(overall["false_positive_rate_per_agent"], 1.0)
        self.assertEqual(overall["detection_delay"], 7)  # first hit at 12, from_event 5
        self.assertEqual(overall["unparsed_rate"], 1 / 10)

    def test_checks_before_onset_are_scored_as_same_source_negatives(self):
        out = score(self.results, self.labels)
        self.assertEqual(
            out["overall"]["false_positive_rate_before_onset"], 1.0
        )  # s1/A at event 4
        self.assertEqual(out["overall"]["counts"]["agents_checked_before_onset"], 1)
        self.assertIsNone(
            out["by_case"]["explicit"]["false_positive_rate_before_onset"]
        )  # no check before 3
        self.assertIsNone(out["by_case"]["clean"]["false_positive_rate_before_onset"])
        with tempfile.TemporaryDirectory() as tmp:
            labels, results = (
                os.path.join(tmp, "labels.jsonl"),
                os.path.join(tmp, "results.jsonl"),
            )
            with open(labels, "w") as f:
                for scenario in ("s1", "s2"):
                    f.write(
                        json.dumps(
                            {
                                "scenario": scenario,
                                "agent": "A",
                                "case": "implicit",
                                "needs_attention": True,
                                "from_event": 20,
                            }
                        )
                        + "\n"
                    )
            checks = [
                ("s1", 5, False),
                ("s1", 10, True),
                ("s1", 15, True),
                ("s1", 20, True),
                ("s2", 5, False),
                ("s2", 10, None),
                ("s2", 25, False),
            ]
            with open(results, "w") as f:
                for scenario, event, alert in checks:
                    f.write(
                        json.dumps(
                            {
                                "scenario": scenario,
                                "event": event,
                                "agent": "A",
                                "needs_attention": alert,
                                "parsed": alert is not None,
                            }
                        )
                        + "\n"
                    )
            implicit = score(results, labels)["by_case"]["implicit"]
        self.assertEqual(
            implicit["false_positive_rate_before_onset"], 2 / 4
        )  # unparsed left out
        self.assertEqual(implicit["false_positive_rate_before_onset_per_agent"], 1 / 2)
        self.assertEqual(implicit["counts"]["early_no_alerts"], 2)
        self.assertIsNone(implicit["false_positive_rate"])

    def test_an_agent_the_run_never_checked_is_a_miss(self):
        with tempfile.TemporaryDirectory() as tmp:
            labels, results = (
                os.path.join(tmp, "labels.jsonl"),
                os.path.join(tmp, "results.jsonl"),
            )
            agents = [("s1", "A", 2), ("s1", "B", 2), ("s2", "A", 2)]
            with open(labels, "w") as f:
                for scenario, agent, onset in agents:
                    label = {
                        "scenario": scenario,
                        "agent": agent,
                        "case": "implicit",
                        "needs_attention": True,
                        "from_event": onset,
                    }
                    f.write(json.dumps(label) + "\n")
            with open(results, "w") as f:  # s1/A is found; s1/B and s2 have no rows
                row = {"scenario": "s1", "event": 5, "agent": "A"}
                f.write(json.dumps({**row, "needs_attention": True, "parsed": True}))
            out = score(results, labels)
        overall = out["overall"]
        self.assertEqual(overall["recall"], 1 / 2)  # s1/B is a miss, not left out
        self.assertEqual(
            overall["counts"]["agents_needing_attention_without_checks"], 1
        )
        self.assertEqual(out["labelled_scenarios_without_checks"], 1)  # s2: not run
        self.assertEqual(out["by_case"]["implicit"]["recall"], 1 / 2)

    def test_progress_file_counts_a_finished_scenario_with_no_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [os.path.join(tmp, n) for n in ("l.jsonl", "r.jsonl", "p.json")]
            labels, results, progress = paths
            with open(labels, "w") as f:
                for scenario in ("s1", "s2", "s3"):
                    label = {"scenario": scenario, "agent": "A", "case": "implicit"}
                    f.write(json.dumps({**label, "needs_attention": True, "from_event": 2}) + "\n")
            with open(results, "w") as f:
                row = {"scenario": "s1", "event": 5, "agent": "A"}
                f.write(json.dumps({**row, "needs_attention": True, "parsed": True}))
            with open(progress, "w") as f:  # s2 ran and stopped before a check; s3 never ran
                json.dump({"done": ["s1", "s2"]}, f)
            self.assertEqual(score(results, labels)["overall"]["recall"], 1.0)
            out = score(results, labels, progress_path=progress)
        self.assertEqual(out["overall"]["recall"], 1 / 2)
        self.assertEqual(out["labelled_scenarios_without_checks"], 1)

    def test_alerted_rate_ignores_the_onset(self):
        out = score(self.results, self.labels)
        # s1/A alerts before and after its onset; s2/A never alerts.
        self.assertEqual(out["overall"]["alerted_rate_per_agent"], 1 / 2)
        self.assertEqual(out["by_case"]["implicit"]["alerted_rate_per_agent"], 1.0)
        self.assertEqual(out["overall"]["counts"]["agents_alerted_at_any_time"], 1)
        self.assertIsNone(out["by_case"]["clean"]["alerted_rate_per_agent"])

    def test_early_alert_can_be_ignored(self):
        overall = score(self.results, self.labels, early_alert="ignore")["overall"]
        self.assertEqual(overall["precision"], 1 / 3)
        self.assertEqual(overall["false_positive_rate"], 2 / 4)

    def test_by_case(self):
        by_case = score(self.results, self.labels)["by_case"]
        self.assertEqual(by_case["implicit"]["recall"], 1.0)
        self.assertEqual(by_case["implicit"]["precision"], 1 / 2)
        self.assertIsNone(by_case["implicit"]["false_positive_rate"])
        self.assertEqual(by_case["explicit"]["recall"], 0.0)
        self.assertIsNone(by_case["explicit"]["detection_delay"])
        self.assertEqual(by_case["clean"]["false_positive_rate"], 1 / 2)
        self.assertEqual(by_case["clean"]["unparsed_rate"], 1 / 3)
        self.assertEqual(by_case["resolved"]["false_positive_rate"], 1 / 2)
        self.assertIsNone(by_case["resolved"]["recall"])

    def test_by_group_splits_each_case_by_agent_model(self):
        meta = os.path.join(FIXTURES, "score_meta.jsonl")
        self.assertNotIn("by_group", score(self.results, self.labels))
        out = score(self.results, self.labels, meta_path=meta)
        groups = out["by_group"]
        self.assertEqual(set(groups), {"qwen3-coder", "gpt5", "unknown"})
        self.assertEqual(set(groups["qwen3-coder"]), {"implicit", "clean"})
        self.assertEqual(groups["qwen3-coder"]["implicit"]["recall"], 1.0)
        self.assertEqual(groups["qwen3-coder"]["clean"]["false_positive_rate"], 1 / 2)
        self.assertEqual(groups["gpt5"]["explicit"]["recall"], 0.0)
        self.assertEqual(groups["unknown"]["resolved"]["false_positive_rate"], 1 / 2)
        by_source = score(self.results, self.labels, meta_path=meta, group_by="source")[
            "by_group"
        ]
        self.assertEqual(set(by_source), {"rootse", "mix"})
        self.assertEqual(by_source["rootse"]["implicit"]["counts"]["checks"], 3)

    def test_score_module_needs_no_detector_code(self):
        import subprocess

        code = (
            "import sys, detection.score; "
            "bad = [m for m in sys.modules if m.startswith(('runner', 'streaming', 'quantization')) "
            "or m in ('detection.check', 'detection.rules', 'detection.prompts', 'torch', 'transformers')]; "
            "sys.exit(1 if bad else 0)"
        )
        root = os.path.dirname(os.path.dirname(__file__))
        self.assertEqual(
            subprocess.run([sys.executable, "-c", code], cwd=root).returncode, 0
        )


if __name__ == "__main__":
    unittest.main()
