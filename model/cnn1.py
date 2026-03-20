#!/usr/bin/env python3
"""Lightweight CNN training for MFCC features listed in CSV manifests.
(not standard, idk k ho yo)


Expected CSV columns:
- file_name (example: mfcc/class_folder/clip.wav)
- Class

The script maps each file path to a .npy MFCC file under dataset root.
"""

from __future__ import annotations

import argparse
import csv
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader, Dataset


def set_seed(seed: int) -> None:
	random.seed(seed)
	np.random.seed(seed)
	torch.manual_seed(seed)
	if torch.cuda.is_available():
		torch.cuda.manual_seed_all(seed)


def pick_device() -> Tuple[torch.device, str]:
	"""Choose best available device for Windows laptops and other platforms."""
	if torch.cuda.is_available():
		return torch.device("cuda"), "CUDA"

	# Optional DirectML fallback for Windows laptops without CUDA (AMD/Intel).
	try:
		import torch_directml  # type: ignore

		return torch_directml.device(), "DirectML"
	except Exception:
		return torch.device("cpu"), "CPU"


def resolve_npy_path(file_name: str, dataset_root: Path) -> Path:
	"""Convert CSV path entry to MFCC .npy path.

	CSV stores entries like: mfcc/subfolder/example.wav
	Real file on disk: dataset_root/mfcc/subfolder/example.npy
	"""
	rel = Path(file_name)
	return (dataset_root / rel).with_suffix(".npy")


def read_manifest(csv_path: Path, dataset_root: Path) -> Tuple[List[Path], List[str]]:
	paths: List[Path] = []
	labels: List[str] = []

	with csv_path.open("r", newline="", encoding="utf-8") as f:
		reader = csv.DictReader(f)
		if reader.fieldnames is None or "file_name" not in reader.fieldnames or "Class" not in reader.fieldnames:
			raise ValueError(f"CSV {csv_path} must contain columns: file_name, Class")

		for row in reader:
			npy_path = resolve_npy_path(row["file_name"], dataset_root)
			if npy_path.exists():
				paths.append(npy_path)
				labels.append(row["Class"])

	if not paths:
		raise RuntimeError(f"No valid MFCC files found from manifest: {csv_path}")

	return paths, labels


def infer_target_frames(paths: List[Path]) -> int:
	"""Use maximum time dimension from training set to pad/truncate consistently."""
	max_frames = 0
	for p in paths:
		mfcc = np.load(p, mmap_mode="r")
		if mfcc.ndim != 2:
			raise ValueError(f"Expected 2D MFCC array in {p}, got shape {mfcc.shape}")
		max_frames = max(max_frames, int(mfcc.shape[1]))

	if max_frames <= 0:
		raise RuntimeError("Could not infer target frame size from training data")
	return max_frames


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
		# Shape: (n_mfcc, frames)
		n_mfcc, frames = mfcc.shape

		if frames < self.target_frames:
			pad = self.target_frames - frames
			mfcc = np.pad(mfcc, ((0, 0), (0, pad)), mode="constant")
		elif frames > self.target_frames:
			mfcc = mfcc[:, : self.target_frames]

		# Z-score normalization per sample for stable training.
		mean = float(mfcc.mean())
		std = float(mfcc.std() + 1e-8)
		mfcc = (mfcc - mean) / std

		x = torch.from_numpy(mfcc).unsqueeze(0)  # (1, n_mfcc, frames)
		y = torch.tensor(self.label_ids[idx], dtype=torch.long)
		return x, y


class LightweightCNN(nn.Module):
	def __init__(self, num_classes: int):
		super().__init__()
		self.features = nn.Sequential(
			nn.Conv2d(1, 16, kernel_size=3, padding=1),
			nn.BatchNorm2d(16),
			nn.ReLU(inplace=True),
			nn.MaxPool2d(2),

			nn.Conv2d(16, 32, kernel_size=3, padding=1),
			nn.BatchNorm2d(32),
			nn.ReLU(inplace=True),
			nn.MaxPool2d(2),

			nn.Conv2d(32, 64, kernel_size=3, padding=1),
			nn.BatchNorm2d(64),
			nn.ReLU(inplace=True),
			nn.AdaptiveAvgPool2d((1, 1)),
		)
		self.classifier = nn.Sequential(
			nn.Flatten(),
			nn.Linear(64, 64),
			nn.ReLU(inplace=True),
			nn.Dropout(0.3),
			nn.Linear(64, num_classes),
		)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		x = self.features(x)
		return self.classifier(x)


@dataclass
class EpochMetrics:
	loss: float
	acc: float
	precision: float
	recall: float
	f1: float


def run_epoch(
	model: nn.Module,
	loader: DataLoader,
	criterion: nn.Module,
	device: torch.device,
	optimizer: torch.optim.Optimizer | None,
) -> EpochMetrics:
	train_mode = optimizer is not None
	model.train(train_mode)

	losses: List[float] = []
	all_preds: List[int] = []
	all_targets: List[int] = []

	for x, y in loader:
		x = x.to(device)
		y = y.to(device)

		logits = model(x)
		loss = criterion(logits, y)

		if train_mode:
			optimizer.zero_grad(set_to_none=True)
			loss.backward()
			optimizer.step()

		losses.append(float(loss.item()))
		preds = torch.argmax(logits, dim=1)
		all_preds.extend(preds.detach().cpu().tolist())
		all_targets.extend(y.detach().cpu().tolist())

	return EpochMetrics(
		loss=float(np.mean(losses)),
		acc=accuracy_score(all_targets, all_preds),
		precision=precision_score(all_targets, all_preds, average="macro", zero_division=0),
		recall=recall_score(all_targets, all_preds, average="macro", zero_division=0),
		f1=f1_score(all_targets, all_preds, average="macro", zero_division=0),
	)


def evaluate_predictions(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[List[int], List[int]]:
	model.eval()
	preds_all: List[int] = []
	targets_all: List[int] = []
	with torch.no_grad():
		for x, y in loader:
			x = x.to(device)
			logits = model(x)
			preds = torch.argmax(logits, dim=1)
			preds_all.extend(preds.cpu().tolist())
			targets_all.extend(y.tolist())
	return preds_all, targets_all


def plot_history(history: Dict[str, List[float]], out_dir: Path) -> None:
	out_dir.mkdir(parents=True, exist_ok=True)
	epochs = range(1, len(history["train_loss"]) + 1)

	plt.figure(figsize=(12, 4))

	plt.subplot(1, 3, 1)
	plt.plot(epochs, history["train_loss"], label="train")
	plt.plot(epochs, history["val_loss"], label="val")
	plt.title("Loss")
	plt.xlabel("Epoch")
	plt.legend()

	plt.subplot(1, 3, 2)
	plt.plot(epochs, history["train_acc"], label="train")
	plt.plot(epochs, history["val_acc"], label="val")
	plt.title("Accuracy")
	plt.xlabel("Epoch")
	plt.legend()

	plt.subplot(1, 3, 3)
	plt.plot(epochs, history["train_f1"], label="train")
	plt.plot(epochs, history["val_f1"], label="val")
	plt.title("F1 (macro)")
	plt.xlabel("Epoch")
	plt.legend()

	plt.tight_layout()
	plt.savefig(out_dir / "training_curves.png", dpi=150)
	plt.close()


def plot_confusion_matrix(
	y_true: List[int],
	y_pred: List[int],
	class_names: List[str],
	out_dir: Path,
) -> None:
	cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
	plt.figure(figsize=(10, 8))
	sns.heatmap(cm, annot=False, cmap="Blues", cbar=True)
	plt.title("Validation Confusion Matrix")
	plt.xlabel("Predicted")
	plt.ylabel("True")
	plt.tight_layout()
	plt.savefig(out_dir / "confusion_matrix.png", dpi=150)
	plt.close()


def next_checkpoint_path(out_dir: Path) -> Path:
	"""Return next checkpoint name like best_cnn1_1.pt, best_cnn1_2.pt, ..."""
	max_idx = 0
	for p in out_dir.glob("best_cnn1_*.pt"):
		stem = p.stem
		parts = stem.split("_")
		if len(parts) >= 3 and parts[-1].isdigit():
			max_idx = max(max_idx, int(parts[-1]))

	return out_dir / f"best_cnn1_{max_idx + 1}.pt"


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Train a lightweight CNN on MFCC .npy files")
	parser.add_argument("--dataset-root", default="dataset", help="Dataset root that contains mfcc/ and CSV files")
	parser.add_argument("--train-csv", default="dataset/mfcc_training.csv")
	parser.add_argument("--val-csv", default="dataset/mfcc_validation.csv")
	parser.add_argument("--output-dir", default="model/output_cnn1")
	parser.add_argument("--epochs", type=int, default=20)
	parser.add_argument("--batch-size", type=int, default=32)
	parser.add_argument("--lr", type=float, default=1e-3)
	parser.add_argument("--weight-decay", type=float, default=1e-4)
	parser.add_argument("--seed", type=int, default=42)
	parser.add_argument("--num-workers", type=int, default=0)
	return parser.parse_args()


def main() -> None:
	args = parse_args()
	set_seed(args.seed)

	dataset_root = Path(args.dataset_root)
	train_csv = Path(args.train_csv)
	val_csv = Path(args.val_csv)
	out_dir = Path(args.output_dir)
	out_dir.mkdir(parents=True, exist_ok=True)

	device, backend_name = pick_device()
	print(f"Device: {device} ({backend_name})")
	if backend_name == "CUDA":
		torch.backends.cudnn.benchmark = True

	train_paths, train_labels_text = read_manifest(train_csv, dataset_root)
	val_paths, val_labels_text = read_manifest(val_csv, dataset_root)

	class_names = sorted(set(train_labels_text))
	label_to_id = {name: i for i, name in enumerate(class_names)}

	# Ensures target frame width is learned from training data only.
	target_frames = infer_target_frames(train_paths)
	print(f"Classes: {len(class_names)} | Target frames: {target_frames}")
	print(f"Train samples: {len(train_paths)} | Val samples: {len(val_paths)}")

	train_ds = MFCCDataset(train_paths, train_labels_text, label_to_id, target_frames)
	val_ds = MFCCDataset(val_paths, val_labels_text, label_to_id, target_frames)

	pin_memory = backend_name == "CUDA"
	train_loader = DataLoader(
		train_ds,
		batch_size=args.batch_size,
		shuffle=True,
		num_workers=args.num_workers,
		pin_memory=pin_memory,
	)
	val_loader = DataLoader(
		val_ds,
		batch_size=args.batch_size,
		shuffle=False,
		num_workers=args.num_workers,
		pin_memory=pin_memory,
	)

	model = LightweightCNN(num_classes=len(class_names)).to(device)
	criterion = nn.CrossEntropyLoss()
	optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

	history: Dict[str, List[float]] = {
		"train_loss": [],
		"train_acc": [],
		"train_f1": [],
		"val_loss": [],
		"val_acc": [],
		"val_f1": [],
	}

	best_f1 = -1.0
	best_path = next_checkpoint_path(out_dir)

	for epoch in range(1, args.epochs + 1):
		train_m = run_epoch(model, train_loader, criterion, device, optimizer)
		with torch.no_grad():
			val_m = run_epoch(model, val_loader, criterion, device, optimizer=None)

		history["train_loss"].append(train_m.loss)
		history["train_acc"].append(train_m.acc)
		history["train_f1"].append(train_m.f1)
		history["val_loss"].append(val_m.loss)
		history["val_acc"].append(val_m.acc)
		history["val_f1"].append(val_m.f1)

		print(
			f"Epoch {epoch:02d}/{args.epochs} | "
			f"train loss {train_m.loss:.4f} acc {train_m.acc:.4f} rec {train_m.recall:.4f} f1 {train_m.f1:.4f} | "
			f"val loss {val_m.loss:.4f} acc {val_m.acc:.4f} rec {val_m.recall:.4f} f1 {val_m.f1:.4f}"
		)

		if val_m.f1 > best_f1:
			best_f1 = val_m.f1
			torch.save(
				{
					"model_state_dict": model.state_dict(),
					"class_names": class_names,
					"target_frames": target_frames,
				},
				best_path,
			)

	plot_history(history, out_dir)

	checkpoint = torch.load(best_path, map_location=device)
	model.load_state_dict(checkpoint["model_state_dict"])
	y_pred, y_true = evaluate_predictions(model, val_loader, device)
	plot_confusion_matrix(y_true, y_pred, class_names, out_dir)

	final_acc = accuracy_score(y_true, y_pred)
	final_prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
	final_rec = recall_score(y_true, y_pred, average="macro", zero_division=0)
	final_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

	print("\nBest model metrics on validation set:")
	print(f"Accuracy : {final_acc:.4f}")
	print(f"Precision: {final_prec:.4f}")
	print(f"Recall   : {final_rec:.4f}")
	print(f"F1-score : {final_f1:.4f}")
	print(f"Model saved at: {best_path}")
	print(f"Plots saved at: {out_dir / 'training_curves.png'} and {out_dir / 'confusion_matrix.png'}")


if __name__ == "__main__":
	main()
