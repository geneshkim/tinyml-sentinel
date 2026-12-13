import io
import unittest
from contextlib import redirect_stdout

from app.cli import main


class TestCli(unittest.TestCase):
    def test_slug(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            main(["cli", "Hello, World!"])
        self.assertEqual(buf.getvalue().strip(), "hello-world")


if __name__ == "__main__":
    unittest.main()
