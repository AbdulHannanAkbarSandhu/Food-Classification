import tempfile
import unittest
from pathlib import Path

from dataset_audit import audit_dataset


class DatasetAuditTests(unittest.TestCase):
    def test_reports_missing_splits_and_class_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "train" / "burger").mkdir(parents=True)
            (root / "valid" / "burger").mkdir(parents=True)
            (root / "valid" / "rice").mkdir(parents=True)
            (root / "train" / "burger" / "one.jpg").write_bytes(b"same")
            (root / "valid" / "burger" / "two.jpg").write_bytes(b"same")
            report = audit_dataset(root)

        self.assertEqual(report["missing_splits"], ["test"])
        self.assertEqual(report["class_count"], 2)
        self.assertEqual(report["inconsistent_classes"]["train"], ["rice"])
        self.assertEqual(report["duplicate_file_count"], 2)

    def test_counts_supported_images_only(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for split in ("train", "valid", "test"):
                class_dir = root / split / "burger"
                class_dir.mkdir(parents=True)
                (class_dir / f"{split}.jpg").write_bytes(b"unique-" + split.encode())
                (class_dir / "notes.txt").write_text("not an image")
            report = audit_dataset(root)

        self.assertEqual(report["total_images"], 3)
        self.assertEqual(report["duplicate_file_count"], 0)


if __name__ == "__main__":
    unittest.main()
