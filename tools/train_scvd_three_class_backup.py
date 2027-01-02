
"""Train a three-class SCVD VideoMAE classifier.

Expected dataset:
data/scvd_dataset/SCVD_converted_sec_split/
    Train/Normal, Train/Violence, Train/Weaponized
    Test/Normal, Test/Violence, Test/Weaponized

The pretrained VideoMAE backbone is frozen. Only the classification
head is trained to reduce CPU training cost.
"""
import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from transformers import AutoModelForVideoClassification, AutoProcessor
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

CLASSES = ["Normal", "Violence", "Weaponized"]
LABEL2ID = {name: i for i, name in enumerate(CLASSES)}
ID2LABEL = {i: name for name, i in LABEL2ID.items()}


def collect_videos(root, split, limit_per_class=0):
    rows = []

    for class_name in CLASSES:
        folder = root / split / class_name

        if not folder.is_dir():
            raise FileNotFoundError(f"Missing class folder: {folder}")

        files = sorted(folder.glob("*.avi"))

        if limit_per_class > 0:
            files = files[:limit_per_class]

        rows.extend((path, LABEL2ID[class_name]) for path in files)

    counts = {
        name: sum(label == LABEL2ID[name] for _, label in rows)
        for name in CLASSES
    }

    if any(count == 0 for count in counts.values()):
        raise ValueError(f"Missing class videos in {split}: {counts}")

    print(f"{split} videos: {counts}")
    return rows


def decode_video(path, frames_count):
    cap = cv2.VideoCapture(str(path))

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total < 2:
        cap.release()
        raise RuntimeError(f"Video has fewer than 2 frames: {path}")

    positions = np.linspace(
        0, total - 1, frames_count
    ).round().astype(int)

    frames = []

    for position in positions:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(position))
        ok, frame = cap.read()

        if ok:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    cap.release()

    if len(frames) < 2:
        raise RuntimeError(f"Could not decode video: {path}")

    while len(frames) < frames_count:
        frames.append(frames[-1])

    return frames[:frames_count]


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--dataset-root",
        default="data/scvd_dataset/SCVD_converted_sec_split",
    )
    parser.add_argument(
        "--base-model",
        default="MCG-NJU/videomae-base-finetuned-kinetics",
    )
    parser.add_argument(
        "--out",
        default="models/scvd-three-class",
    )
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-train-per-class", type=int, default=0)
    parser.add_argument("--max-test-per-class", type=int, default=0)
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    if args.epochs < 1 or args.frames < 2:
        parser.error("epochs must be positive and frames must be at least 2")

    if args.max_train_per_class < 0 or args.max_test_per_class < 0:
        parser.error("video limits cannot be negative")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    torch.set_num_threads(min(4, torch.get_num_threads()))

    device = torch.device("cpu")
    root = Path(args.dataset_root)

    train_rows = collect_videos(
        root, "Train", args.max_train_per_class
    )
    test_rows = collect_videos(
        root, "Test", args.max_test_per_class
    )

    print("\nLoading pretrained VideoMAE model...")
    print("First run may download model files from Hugging Face.")

    processor = AutoProcessor.from_pretrained(args.base_model)

    model = AutoModelForVideoClassification.from_pretrained(
        args.base_model,
        num_labels=3,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        ignore_mismatched_sizes=True,
    )

    if not hasattr(model, "classifier") or not hasattr(model, "videomae"):
        raise RuntimeError(
            "Unexpected VideoMAE architecture: classifier/backbone not found."
        )

    # Freeze the pretrained video backbone.
    for parameter in model.parameters():
        parameter.requires_grad = False

    # Train only the new three-class classification head.
    for parameter in model.classifier.parameters():
        parameter.requires_grad = True

    model.to(device)

    trainable = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )
    print(f"Trainable parameters: {trainable:,}")
    print(f"Device: {device}")

    class_counts = np.bincount(
        [label for _, label in train_rows],
        minlength=len(CLASSES),
    )

    class_weights = len(train_rows) / (
        len(CLASSES) * np.maximum(class_counts, 1)
    )

    weights = torch.tensor(
        class_weights, dtype=torch.float32, device=device
    )

    criterion = torch.nn.CrossEntropyLoss(weight=weights)

    optimizer = torch.optim.AdamW(
        model.classifier.parameters(),
        lr=1e-3,
    )

    def prepare(path):
        frames = decode_video(path, args.frames)
        encoded = processor([frames], return_tensors="pt")
        return {key: value.to(device) for key, value in encoded.items()}

    # Train the classification head.
    for epoch in range(args.epochs):
        random.shuffle(train_rows)
        model.eval()
        model.classifier.train()

        losses = []

        for index, (path, label) in enumerate(train_rows, start=1):
            inputs = prepare(path)
            target = torch.tensor([label], device=device)

            optimizer.zero_grad()

            output = model(**inputs)
            loss = criterion(output.logits, target)

            loss.backward()
            optimizer.step()

            losses.append(float(loss.detach().cpu()))

            if index % 25 == 0 or index == len(train_rows):
                print(
                    f"Epoch {epoch + 1}/{args.epochs} "
                    f"| Video {index}/{len(train_rows)} "
                    f"| Loss {np.mean(losses):.4f}"
                )

        print(
            f"Epoch {epoch + 1} complete. "
            f"Average loss: {np.mean(losses):.4f}"
        )

    # Evaluate on the separate Test folder.
    model.eval()
    y_true = []
    y_pred = []

    print("\nEvaluating test videos...")

    with torch.inference_mode():
        for index, (path, label) in enumerate(test_rows, start=1):
            inputs = prepare(path)
            logits = model(**inputs).logits
            prediction = int(logits.argmax(dim=-1).item())

            y_true.append(label)
            y_pred.append(prediction)

            if index % 25 == 0 or index == len(test_rows):
                print(f"Test video {index}/{len(test_rows)}")

    accuracy = accuracy_score(y_true, y_pred)

    metrics = {
        "classes": CLASSES,
        "base_model": args.base_model,
        "training_method": "frozen VideoMAE backbone; trainable classifier",
        "device": str(device),
        "epochs": args.epochs,
        "frames_per_video": args.frames,
        "train_videos": len(train_rows),
        "test_videos": len(test_rows),
        "accuracy": float(accuracy),
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=[0, 1, 2]
        ).tolist(),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=[0, 1, 2],
            target_names=CLASSES,
            output_dict=True,
            zero_division=0,
        ),
    }

    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(
        output_dir,
        safe_serialization=True,
    )
    processor.save_pretrained(output_dir)

    (output_dir / "training_metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )

    print("\nEvaluation results:")
    print(f"Accuracy: {accuracy:.4f}")
    print(json.dumps(metrics["confusion_matrix"], indent=2))
    print(f"\nModel saved to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
