import hashlib
import json
import unittest
from pathlib import Path


class ModelManifestTests(unittest.TestCase):
    def test_committed_artifact_hashes_match_manifest(self):
        manifest = json.loads(Path("model_manifest.json").read_text())
        for artifact in (manifest["model"], manifest["class_mapping"]):
            digest = hashlib.sha256(Path(artifact["path"]).read_bytes()).hexdigest()
            self.assertEqual(digest, artifact["sha256"], artifact["path"])

    def test_manifest_has_supported_input_shape(self):
        manifest = json.loads(Path("model_manifest.json").read_text())
        self.assertEqual(manifest["image_size"], [224, 224])


if __name__ == "__main__":
    unittest.main()
