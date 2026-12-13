import unittest
from datetime import date

from dates import parse_iso_date


class TestDates(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(parse_iso_date("2026-12-24"), date(2026, 12, 24))


if __name__ == "__main__":
    unittest.main()
