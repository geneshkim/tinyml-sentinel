import time
import unittest

import cache


class TestCache(unittest.TestCase):
    def test_refresh_is_fast(self):
        start = time.perf_counter()
        cache.refresh()
        self.assertLess(time.perf_counter() - start, 0.05)


if __name__ == "__main__":
    unittest.main()
