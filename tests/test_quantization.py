import os
import tempfile
import unittest
from types import SimpleNamespace

from quantization import model_source


def config(**values):
    return SimpleNamespace(
        **{"precision": "awq4", "model": "Qwen/Qwen2.5-1.5B-Instruct", **values}
    )


class ModelSourceTest(unittest.TestCase):
    def test_fp16_uses_the_base_model(self):
        self.assertEqual(
            model_source(config(precision="fp16", awq_model="missing-folder")),
            "Qwen/Qwen2.5-1.5B-Instruct",
        )

    def test_awq_accepts_an_existing_folder_or_a_hub_id(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(model_source(config(awq_model=folder)), folder)
        hub_id = "someone/Qwen2.5-1.5B-Instruct-AWQ-W4A16"
        self.assertEqual(model_source(config(awq_model=hub_id)), hub_id)

    def test_missing_awq_folder_fails_with_the_path_and_the_fix(self):
        for missing in (
            "Qwen2.5-1.5B-Instruct-AWQ-W4A16-missing",
            "/no/such/drive/folder",
        ):
            with self.subTest(missing=missing):
                with self.assertRaises(FileNotFoundError) as caught:
                    model_source(config(awq_model=missing))
                self.assertIn(os.path.abspath(missing), str(caught.exception))
                self.assertIn("--awq-model", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
