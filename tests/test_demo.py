"""The demo's scripts agree with each other and with the data."""

import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEMO = os.path.join(ROOT, "demo")


@unittest.skipUnless(os.path.isdir(os.path.join(ROOT, "data", "out")), "needs data/out")
class DemoRunsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, DEMO)
        cls.addClassCleanup(sys.path.remove, DEMO)

    def test_run_models_and_make_replay_use_the_same_four_runs(self):
        import make_replay
        import run_models

        self.assertEqual(list(run_models.DEMO_RUNS), make_replay.TOGETHER)

    def test_the_default_datasets_hold_all_four_runs(self):
        import run_models

        with tempfile.TemporaryDirectory() as tmp:
            folder = os.path.join(tmp, "set")
            run_models.write_dataset(
                folder, run_models.DEMO_DATASETS, list(run_models.DEMO_RUNS)
            )
            written = sorted(os.listdir(os.path.join(folder, "scenarios")))
        self.assertEqual(written, sorted(r + ".jsonl" for r in run_models.DEMO_RUNS))

    def test_every_demo_run_is_tuning_data(self):
        import make_replay

        for scenario in make_replay.TOGETHER:
            with self.subTest(scenario=scenario):
                folder = make_replay.dataset_of(scenario)
                self.assertIn(os.path.basename(folder), ("dev", "dev_own"))


if __name__ == "__main__":
    unittest.main()
