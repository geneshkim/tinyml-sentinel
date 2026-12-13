import unittest

from checkout import Customer, total


class TestTotal(unittest.TestCase):
    def test_free_customer_pays_tax(self):
        self.assertEqual(total(Customer("Ann"), 100.0), 106.25)


if __name__ == "__main__":
    unittest.main()
