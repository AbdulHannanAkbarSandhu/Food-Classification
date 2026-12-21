"""Reproducible EfficientNet fine-tuning with a mandatory dataset audit."""

import argparse
from pathlib import Path

from dataset_audit import audit_dataset


def validate_dataset(root: Path) -> dict:
    """Reject incomplete or leaking image-folder datasets before training."""
    report = audit_dataset(root)
    problems = []
    if report["missing_splits"]:
        problems.append(f"missing_splits={report['missing_splits']}")
    if report["inconsistent_classes"]:
        problems.append("inconsistent_classes")
    if report["duplicate_file_count"]:
        problems.append(f"duplicate_file_count={report['duplicate_file_count']}")
    if report["total_images"] == 0:
        problems.append("total_images=0")
    if problems:
        raise ValueError("Dataset audit failed: " + ", ".join(problems))
    return report


def fine_tune(args: argparse.Namespace) -> dict:
    report = validate_dataset(args.data_root)
    if args.audit_only:
        return report

    # TensorFlow is intentionally lazy so the audit can run on a CPU-only machine.
    import tensorflow as tf
    from tensorflow.keras.applications.efficientnet import preprocess_input
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
    from tensorflow.keras.losses import CategoricalCrossentropy
    from tensorflow.keras.models import load_model
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    tf.keras.utils.set_random_seed(args.seed)
    image_size = (args.image_size, args.image_size)
    train_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        rotation_range=15,
        zoom_range=0.2,
        horizontal_flip=True,
    )
    eval_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)
    train_gen = train_datagen.flow_from_directory(
        args.data_root / "train", target_size=image_size, batch_size=args.batch_size,
        class_mode="categorical", seed=args.seed,
    )
    valid_gen = eval_datagen.flow_from_directory(
        args.data_root / "valid", target_size=image_size, batch_size=args.batch_size,
        class_mode="categorical", shuffle=False,
    )
    test_gen = eval_datagen.flow_from_directory(
        args.data_root / "test", target_size=image_size, batch_size=args.batch_size,
        class_mode="categorical", shuffle=False,
    )

    model = load_model(args.model)
    for layer in model.layers[-args.unfreeze_last_layers:]:
        layer.trainable = True
    model.compile(
        optimizer=Adam(learning_rate=args.learning_rate),
        loss=CategoricalCrossentropy(label_smoothing=args.label_smoothing),
        metrics=["accuracy"],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    history = model.fit(
        train_gen,
        validation_data=valid_gen,
        epochs=args.epochs,
        callbacks=[
            ModelCheckpoint(args.output, save_best_only=True, monitor="val_accuracy", mode="max"),
            EarlyStopping(monitor="val_accuracy", patience=args.patience, restore_best_weights=True),
        ],
    )
    evaluation = model.evaluate(test_gen, return_dict=True)
    return {"audit": report, "history": history.history, "evaluation": evaluation}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("."))
    parser.add_argument("--model", type=Path, default=Path("best_model.h5"))
    parser.add_argument("--output", type=Path, default=Path("fine_tuned_model.keras"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--unfreeze-last-layers", type=int, default=20)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    result = fine_tune(args)
    if args.audit_only:
        print(f"audit_ok total_images={result['total_images']} classes={result['class_count']}")
    else:
        print(f"evaluation={result['evaluation']}")


if __name__ == "__main__":
    main()
