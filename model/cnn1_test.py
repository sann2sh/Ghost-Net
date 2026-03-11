#!/usr/bin/env python3
"""Test script for cnn1.py model on MFCC test manifest."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

# Reuse model architecture and device selection from training script.
from cnn1 import LightweightCNN, pick_device


def resolve_npy_path(file_name: str, dataset_root: Path) -> Path:
    rel = Path(file_name)
    return (dataset_root / rel).with_suffix(".npy")


def read_test_manifest(
    csv_path: Path,
    dataset_root: Path,
    label_to_id: Dict[str, int],
) -> Tuple[List[Path], List[str]]:
    paths: List[Path] = []
    labels: List[str] = []

    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or "file_name" not in reader.fieldnames or "Class" not in reader.fieldnames:
            raise ValueError(f"CSV {csv_path} must contain columns: file_name, Class")

        for row in reader:
            cls = row["Class"]
            if cls not in label_to_id:
                continue
            npy_path = resolve_npy_path(row["file_name"], dataset_root)
            if npy_path.exists():
                paths.append(npy_path)
                labels.append(cls)

    if not paths:
        raise RuntimeError(f"No valid test MFCC files found from manifest: {csv_path}")

    return paths, labels


class MFCCDataset(Dataset):
    def __init__(
        self,
        file_paths: List[Path],
        labels: List[str],
        label_to_id: Dict[str, int],
        target_frames: int,
    ):
        self.file_paths = file_paths
        self.label_ids = [label_to_id[lbl] for lbl in labels]
        self.target_frames = target_frames

    def __len__(self) -> int:
        return len(self.file_paths)

    def __getitem__(self, idx: int):
        mfcc = np.load(self.file_paths[idx]).astype(np.float32)
        _, frames = mfcc.shape

        if frames < self.target_frames:
            pad = self.target_frames - frames
            mfcc = np.pad(mfcc, ((0, 0), (0, pad)), mode="constant")
        elif frames > self.target_frames:
            mfcc = mfcc[:, : self.target_frames]

        mean = float(mfcc.mean())
        std = float(mfcc.std() + 1e-8)
        mfcc = (mfcc - mean) / std

        x = torch.from_numpy(mfcc).unsqueeze(0)
        y = torch.tensor(self.label_ids[idx], dtype=torch.long)
        return x, y


def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module,
) -> Tuple[List[int], List[int], float]:
    model.eval()
    preds_all: List[int] = []
    targets_all: List[int] = []
    losses: List[float] = []

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            losses.append(float(loss.item()))
            preds = torch.argmax(logits, dim=1)
            preds_all.extend(preds.cpu().tolist())
            targets_all.extend(y.cpu().tolist())

    mean_loss = float(np.mean(losses)) if losses else 0.0
    return preds_all, targets_all, mean_loss


def plot_confusion_matrix(y_true: List[int], y_pred: List[int], class_names: List[str], out_path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=False, cmap="Blues", cbar=True)
    plt.title("Test Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_test_metrics(acc: float, prec: float, rec: float, f1: float, loss: float, out_path: Path) -> None:
    names = ["Accuracy", "Precision", "Recall", "F1", "Loss"]
    values = [acc, prec, rec, f1, loss]

    plt.figure(figsize=(8, 5))
    bars = plt.bar(names, values)
    plt.title("Test Metrics")
    plt.ylabel("Score")
    plt.ylim(0, max(1.0, max(values) * 1.15))

    for bar, val in zip(bars, values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{val:.4f}",
            ha="center",
            va="bottom",
        )

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def next_output_index(output_dir: Path) -> int:
    """Return next index for files like test_metrics_1.png, test_metrics_2.png, ..."""
    max_idx = 0
    for p in output_dir.glob("*_*.png"):
        parts = p.stem.rsplit("_", 1)
        if len(parts) == 2 and parts[1].isdigit():
            max_idx = max(max_idx, int(parts[1]))

    for p in output_dir.glob("*_*.txt"):
        parts = p.stem.rsplit("_", 1)
        if len(parts) == 2 and parts[1].isdigit():
            max_idx = max(max_idx, int(parts[1]))

    return max_idx + 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test cnn1 model on MFCC test CSV")
    parser.add_argument("--dataset-root", default="dataset")
    parser.add_argument("--test-csv", default="dataset/mfcc_testing.csv")
    parser.add_argument("--checkpoint", default="model/output_cnn1/best_cnn1.pt")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--output-dir", default="model/output_cnn1_test")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    dataset_root = Path(args.dataset_root)
    test_csv = Path(args.test_csv)
    checkpoint_path = Path(args.checkpoint)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    device, backend_name = pick_device()
    print(f"Device: {device} ({backend_name})")

    checkpoint = torch.load(checkpoint_path, map_location=device)
    class_names = checkpoint["class_names"]
    target_frames = int(checkpoint["target_frames"])
    label_to_id = {name: i for i, name in enumerate(class_names)}

    test_paths, test_labels = read_test_manifest(test_csv, dataset_root, label_to_id)
    print(f"Test samples: {len(test_paths)} | Classes: {len(class_names)} | Target frames: {target_frames}")

    test_ds = MFCCDataset(test_paths, test_labels, label_to_id, target_frames)
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(backend_name == "CUDA"),
    )

    model = LightweightCNN(num_classes=len(class_names)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    criterion = nn.CrossEntropyLoss()

    y_pred, y_true, test_loss = evaluate(model, test_loader, device, criterion)

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

    print("\nTest metrics:")
    print(f"Loss     : {test_loss:.4f}")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-score : {f1:.4f}")

    run_idx = next_output_index(output_dir)
    metrics_path = output_dir / f"test_metrics_{run_idx}.txt"
    with metrics_path.open("w", encoding="utf-8") as f:
        f.write("Test metrics\n")
        f.write(f"Loss     : {test_loss:.6f}\n")
        f.write(f"Accuracy : {acc:.6f}\n")
        f.write(f"Precision: {prec:.6f}\n")
        f.write(f"Recall   : {rec:.6f}\n")
        f.write(f"F1-score : {f1:.6f}\n")

    cm_path = output_dir / f"test_confusion_matrix_{run_idx}.png"
    plot_confusion_matrix(y_true, y_pred, class_names, cm_path)
    metrics_plot_path = output_dir / f"test_metrics_{run_idx}.png"
    plot_test_metrics(acc, prec, rec, f1, test_loss, metrics_plot_path)
    print(f"Saved: {metrics_path}")
    print(f"Saved: {cm_path}")
    print(f"Saved: {metrics_plot_path}")


if __name__ == "__main__":
    main()
