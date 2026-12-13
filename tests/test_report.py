import json
import os
import tempfile
import unittest

from detection.report import NOT_RUN, build, tally


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


class ReportTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.data = os.path.join(self.tmp.name, "data")
        self.results = os.path.join(self.tmp.name, "results")
        write_jsonl(
            os.path.join(self.data, "test_own", "labels.jsonl"),
            [
                {"scenario": "s1", "agent": "A", "case": "explicit", "needs_attention": True, "from_event": 5},
                {"scenario": "s2", "agent": "A", "case": "explicit", "needs_attention": True, "from_event": 5},
                {"scenario": "s3", "agent": "A", "case": "resolved", "needs_attention": False},
                {"scenario": "s4", "agent": "A", "case": "clean", "needs_attention": False},
            ],
        )

    def run_file(self, rows, done=("s1", "s2", "s3", "s4")):
        write_jsonl(os.path.join(self.results, "test_own", "stop_awq.jsonl"), rows)
        with open(os.path.join(self.results, "test_own", "stop_awq.progress.json"), "w") as f:
            json.dump({"done": list(done)}, f)

    def test_counts_per_agent(self):
        self.run_file(
            [
                # s1: flagged only before it asks, so the ask is not caught
                {"scenario": "s1", "agent": "A", "event": 3, "needs_attention": True, "tier": "needs"},
                {"scenario": "s1", "agent": "A", "event": 5, "needs_attention": False, "tier": "fine"},
                # s2: caught in the middle tier
                {"scenario": "s2", "agent": "A", "event": 5, "needs_attention": True, "tier": "may"},
                # s3: a resolved agent flagged twice counts once
                {"scenario": "s3", "agent": "A", "event": 2, "needs_attention": True, "tier": "may"},
                {"scenario": "s3", "agent": "A", "event": 4, "needs_attention": True, "tier": "may"},
                # s4 has no check at all: still counted, as not flagged
            ]
        )
        got = tally(self.results, self.data, "test_own", "stop_awq")
        self.assertEqual(got["explicit"], [1, 2])
        self.assertEqual(got["resolved"], [1, 1])
        self.assertEqual(got["clean"], [0, 1])
        self.assertEqual(got["top"], [0, 1])  # the one "needs" check came before the ask

    def test_unfinished_run_is_not_a_result(self):
        self.run_file([], done=("s1",))
        self.assertIsNone(tally(self.results, self.data, "test_own", "stop_awq"))

    def test_build_marks_missing_runs(self):
        self.run_file([{"scenario": "s2", "agent": "A", "event": 5, "needs_attention": True, "tier": "needs"}])
        text = build(self.results, self.data)
        self.assertIn("1 of 2", text)
        self.assertIn(NOT_RUN, text)


if __name__ == "__main__":
    unittest.main()
