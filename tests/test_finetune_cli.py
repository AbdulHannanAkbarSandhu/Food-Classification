import tempfile
import unittest
from pathlib import Path

from finetune_model import validate_dataset


class FineTuneValidationTests(unittest.TestCase):
    def test_rejects_missing_dataset_splits(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                validate_dataset(Path(directory))

    def test_accepts_complete_non_duplicate_dataset(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for split in ("train", "valid", "test"):
                class_dir = root / split / "dish"
                class_dir.mkdir(parents=True)
                (class_dir / f"{split}.jpg").write_bytes(f"{split}".encode())
            report = validate_dataset(root)

        self.assertEqual(report["class_count"], 1)
        self.assertEqual(report["total_images"], 3)


if __name__ == "__main__":
    unittest.main()
