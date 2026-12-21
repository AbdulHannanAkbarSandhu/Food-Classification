import json
import unittest
from pathlib import Path


class ClassMetadataTests(unittest.TestCase):
    def test_class_indices_are_unique_and_contiguous(self):
        mapping = json.loads(Path("class_names.json").read_text())
        indices = list(mapping.values())
        self.assertGreater(len(mapping), 1)
        self.assertEqual(len(indices), len(set(indices)))
        self.assertEqual(sorted(indices), list(range(len(indices))))

    def test_class_names_are_non_empty(self):
        mapping = json.loads(Path("class_names.json").read_text())
        self.assertTrue(all(name.strip() for name in mapping))


if __name__ == "__main__":
    unittest.main()
