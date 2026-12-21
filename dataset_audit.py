"""Audit an image-folder dataset for split consistency and duplicate leakage."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "valid", "test")


def audit_dataset(root: Path) -> dict:
    split_classes: dict[str, set[str]] = {}
    counts: dict[str, dict[str, int]] = {}
    digest_locations: defaultdict[str, list[str]] = defaultdict(list)
    missing_splits = []

    for split in SPLITS:
        split_root = root / split
        if not split_root.is_dir():
            missing_splits.append(split)
            split_classes[split] = set()
            counts[split] = {}
            continue
        classes = sorted(path.name for path in split_root.iterdir() if path.is_dir())
        split_classes[split] = set(classes)
        counts[split] = {}
        for class_name in classes:
            files = [
                path for path in (split_root / class_name).rglob("*")
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            ]
            counts[split][class_name] = len(files)
            for path in files:
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                digest_locations[digest].append(str(path.relative_to(root)))

    expected_classes = set().union(*split_classes.values())
    inconsistent_classes = {
        split: sorted(expected_classes - classes)
        for split, classes in split_classes.items()
        if expected_classes - classes
    }
    duplicates = [locations for locations in digest_locations.values() if len(locations) > 1]
    return {
        "root": str(root),
        "splits": counts,
        "missing_splits": missing_splits,
        "class_count": len(expected_classes),
        "inconsistent_classes": inconsistent_classes,
        "duplicate_groups": duplicates,
        "duplicate_file_count": sum(len(group) for group in duplicates),
        "total_images": sum(sum(split.values()) for split in counts.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = audit_dataset(args.root)
    rendered = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.write_text(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
