# Food classification model card

## Intended use

This model classifies food images into the classes listed in `class_names.json`. It is a research/demo component for downstream nutrition estimation, not a clinical or dietary decision system.

## Reproducibility

`model_manifest.json` records SHA-256 hashes for the committed model and class mapping. Validate the artifacts before inference with:

```bash
python -m unittest discover -s tests -v
```

Inference uses 224×224 images and EfficientNet-B0 preprocessing. Training and evaluation require the dataset and TensorFlow environment described in `README.md`.

Before training, run `python dataset_audit.py --root path/to/dataset --output audit.json`. Do not train until all three splits exist, class sets match, and duplicate groups have been reviewed.

## Reported performance and limitations

The README reports approximately 86% validation/test accuracy. Treat that as a historical project result until it is reproduced from a versioned dataset split. Report per-class precision/recall, confusion matrices, calibration, and an untouched holdout set before production use. Performance may vary with lighting, plating, portion size, and classes that are visually similar or underrepresented.
