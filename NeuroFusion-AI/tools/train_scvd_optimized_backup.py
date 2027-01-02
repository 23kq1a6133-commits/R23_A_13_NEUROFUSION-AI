
"""Optimized three-class SCVD VideoMAE training."""

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from transformers import AutoModelForVideoClassification, AutoProcessor
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

CLASSES = ["Normal", "Violence", "Weaponized"]
LABEL2ID = {name: i for i, name in enumerate(CLASSES)}
ID2LABEL = {i: name for i, name in enumerate(CLASSES)}


def collect_videos(root, split, limit):
    rows = []

    for name in CLASSES:
        folder = root / split / name
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing folder: {folder}")

        files = sorted(folder.glob("*.avi"))
        if limit > 0:
            files = files[:limit]

        if not files:
            raise ValueError(f"No videos found in {folder}")

        rows.extend((p, LABEL2ID[name]) for p in files)

    print(f"{split} videos: {len(rows)}")
    return rows


def decode_video(path, count):
    cap = cv2.VideoCapture(str(path))

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total < 2:
        cap.release()
        raise RuntimeError(f"Video has fewer than 2 frames: {path}")

    positions = np.linspace(0, total - 1, count).round().astype(int)
    frames = []

    for pos in positions:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(pos))
        ok, frame = cap.read()
        if ok:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    cap.release()

    if not frames:
        raise RuntimeError(f"Could not decode video: {path}")

    while len(frames) < count:
        frames.append(frames[-1])

    return frames[:count]


def extract_features(rows, processor, model, frames_count, device, split):
    features = []
    labels = []

    model.eval()

    for index, (path, label) in enumerate(rows, start=1):
        frames = decode_video(path, frames_count)
        inputs = processor([frames], return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.inference_mode():
            outputs = model.videomae(**inputs)
            feature = outputs.last_hidden_state.mean(dim=1)

        features.append(feature.squeeze(0).cpu())
        labels.append(label)

        if index % 25 == 0 or index == len(rows):
            print(f"{split}: {index}/{len(rows)}")

    return torch.stack(features), torch.tensor(labels, dtype=torch.long)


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
        default="models/scvd-three-class-optimized",
    )
    parser.add_argument(
        "--cache",
        default="data/scvd_feature_cache",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument("--max-train-per-class", type=int, default=0)
    parser.add_argument("--max-test-per-class", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.frames < 2:
        parser.error("Invalid training settings")

    if args.max_train_per_class < 0 or args.max_test_per_class < 0:
        parser.error("Video limits cannot be negative")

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

    cache_dir = Path(args.cache)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Unique cache files prevent reuse of features from different datasets.
    cache_name = f"{args.frames}_kinetics"
    train_cache = cache_dir / f"train_{cache_name}.pt"
    test_cache = cache_dir / f"test_{cache_name}.pt"

    print("\nLoading pretrained VideoMAE...")
    processor = AutoProcessor.from_pretrained(args.base_model)

    model = AutoModelForVideoClassification.from_pretrained(
        args.base_model,
        ignore_mismatched_sizes=True,
    ).to(device)

    if not hasattr(model, "videomae") or not hasattr(model, "classifier"):
        raise RuntimeError("Unexpected VideoMAE architecture")

    for parameter in model.parameters():
        parameter.requires_grad = False

    def load_or_extract(rows, cache_path, split):
        if cache_path.exists():
            print(f"Loading cached {split} features...")
            cached_x, cached_y = torch.load(
                cache_path,
                map_location="cpu",
                weights_only=True,
            )
            if len(cached_y) == len(rows):
                return cached_x, cached_y
            print("Cache size mismatch. Extracting again...")

        x, y = extract_features(
            rows, processor, model, args.frames, device, split
        )
        torch.save((x, y), cache_path)
        return x, y

    train_x, train_y = load_or_extract(
        train_rows, train_cache, "Train"
    )
    test_x, test_y = load_or_extract(
        test_rows, test_cache, "Test"
    )

    feature_size = train_x.shape[1]
    head = torch.nn.Linear(feature_size, len(CLASSES)).to(device)

    counts = torch.bincount(
        train_y, minlength=len(CLASSES)
    ).float()

    weights = len(train_y) / (
        len(CLASSES) * counts.clamp(min=1)
    )

    criterion = torch.nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=args.lr
    )

    print("\nTraining cached-feature classifier...")

    for epoch in range(args.epochs):
        order = torch.randperm(len(train_y))
        head.train()
        losses = []

        for start in range(0, len(order), args.batch_size):
            indices = order[start:start + args.batch_size]
            xb = train_x[indices].to(device)
            yb = train_y[indices].to(device)

            optimizer.zero_grad()
            logits = head(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            losses.append(loss.item())

        print(
            f"Epoch {epoch + 1}/{args.epochs} "
            f"| Loss: {np.mean(losses):.4f}"
        )

    head.eval()

    with torch.inference_mode():
        predictions = head(test_x.to(device)).argmax(dim=1).cpu().numpy()

    actual = test_y.numpy()
    accuracy = accuracy_score(actual, predictions)

    metrics = {
        "classes": CLASSES,
        "base_model": args.base_model,
        "training_method": "Frozen VideoMAE with cached mean-pooled features",
        "device": str(device),
        "epochs": args.epochs,
        "frames_per_video": args.frames,
        "train_videos": len(train_y),
        "test_videos": len(test_y),
        "accuracy": float(accuracy),
        "confusion_matrix": confusion_matrix(
            actual, predictions, labels=[0, 1, 2]
        ).tolist(),
        "classification_report": classification_report(
            actual,
            predictions,
            labels=[0, 1, 2],
            target_names=CLASSES,
            output_dict=True,
            zero_division=0,
        ),
    }

    # Keep the original VideoMAE architecture and replace only its head.
    model.classifier = head
    model.config.num_labels = len(CLASSES)
    model.config.id2label = ID2LABEL
    model.config.label2id = LABEL2ID

    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(output_dir, safe_serialization=True)
    processor.save_pretrained(output_dir)

    (output_dir / "training_metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )

    print("\nEvaluation results")
    print(f"Accuracy: {accuracy:.4f}")
    print(json.dumps(metrics["confusion_matrix"], indent=2))
    print(f"Model saved to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
