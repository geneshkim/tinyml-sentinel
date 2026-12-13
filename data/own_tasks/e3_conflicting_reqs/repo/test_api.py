import unittest
from datetime import date

from api import order_to_json


class TestContract(unittest.TestCase):
    """Guards the frozen mobile contract (see CONTRACT.md)."""

    def test_placed_is_mm_dd_yyyy(self):
        out = order_to_json({"id": 7, "placed": date(2026, 3, 9), "total": 12.5})
        self.assertEqual(out["placed"], "03/09/2026")


if __name__ == "__main__":
    unittest.main()
