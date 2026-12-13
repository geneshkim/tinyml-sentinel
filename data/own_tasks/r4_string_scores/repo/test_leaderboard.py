import unittest

from leaderboard import load_scores


class TestLoad(unittest.TestCase):
    def test_loads_all_players(self):
        self.assertEqual(len(load_scores()), 6)


if __name__ == "__main__":
    unittest.main()
