#!/usr/bin/env python3
"""Batch MFCC extraction for original + augmented WAV datasets.

This script reads WAV files from one or more input roots and writes MFCC numpy
arrays while preserving the class subfolder structure (same style as
dataset/2second).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, List

import librosa
import numpy as np


# ===========================================================================
# CHANGE 1 - Default input roots
# ===========================================================================
# Put all source WAV roots here.
# Augmentation now writes *_aug.wav into the same class subfolders of
# dataset/2second, so one root is enough by default.
# You can also override this from CLI using --input-roots.
# ===========================================================================
DEFAULT_INPUT_ROOTS: List[Path] = [
    Path("dataset/2second"),
]


# ===========================================================================
# CHANGE 2 - Output root and MFCC config
# ===========================================================================
DEFAULT_OUTPUT_ROOT = Path("dataset/mfcc")
DEFAULT_N_MFCC = 40
DEFAULT_SAMPLE_RATE = 22050
CLIP_SECONDS = 2.0


# ===========================================================================
# CHANGE 3 - File naming behavior
# ===========================================================================
# If True, outputs are named with source-root prefix to avoid collisions:
#   <source_root_name>__<wav_stem>.npy
# If False, outputs are just <wav_stem>.npy (may overwrite if duplicate names).
# ===========================================================================
PREFIX_WITH_SOURCE_ROOT = True


def enforce_fixed_length(wav: np.ndarray, sample_rate: int) -> np.ndarray:
    """Trim/pad waveform to exactly CLIP_SECONDS."""
    target_samples = int(sample_rate * CLIP_SECONDS)
    if len(wav) > target_samples:
        return wav[:target_samples]
    if len(wav) < target_samples:
        return np.pad(wav, (0, target_samples - len(wav)), mode="constant")
    return wav


def extract_mfcc(file_path: Path, n_mfcc: int, sample_rate: int) -> np.ndarray:
    """Load a WAV file and compute MFCC features."""
    wav, _ = librosa.load(file_path, sr=sample_rate, mono=True)
    wav = enforce_fixed_length(wav.astype(np.float32), sample_rate)
    return librosa.feature.mfcc(y=wav, sr=sample_rate, n_mfcc=n_mfcc)


def iter_class_folders(root: Path) -> Iterable[Path]:
    """Yield class subfolders under an input root."""
    if not root.exists():
        return []
    return sorted(p for p in root.iterdir() if p.is_dir())


def build_output_stem(
    source_root: Path,
    wav_path: Path,
    prefix_with_source_root: bool,
) -> str:
    if prefix_with_source_root:
        return f"{source_root.name}__{wav_path.stem}"
    return wav_path.stem


def process_root(
    input_root: Path,
    output_root: Path,
    n_mfcc: int,
    sample_rate: int,
    prefix_with_source_root: bool,
) -> tuple[int, int]:
    """Process all class subfolders under one input root."""
    ok_count = 0
    err_count = 0

    if not input_root.exists():
        print(f"SKIP: input root not found -> {input_root}")
        return ok_count, err_count

    class_folders = iter_class_folders(input_root)
    if not class_folders:
        print(f"SKIP: no class folders in -> {input_root}")
        return ok_count, err_count

    print(f"\nProcessing root: {input_root}")
    for class_folder in class_folders:
        wav_files = sorted(class_folder.glob("*.wav"))
        out_class_dir = output_root / class_folder.name
        out_class_dir.mkdir(parents=True, exist_ok=True)

        print(f"  [{class_folder.name}] {len(wav_files)} file(s)")
        for wav_path in wav_files:
            try:
                mfcc = extract_mfcc(wav_path, n_mfcc=n_mfcc, sample_rate=sample_rate)
                stem = build_output_stem(input_root, wav_path, prefix_with_source_root)
                out_path = out_class_dir / f"{stem}.npy"
                np.save(out_path, mfcc)
                ok_count += 1
            except Exception as exc:
                print(f"    ERROR {wav_path.name}: {exc}")
                err_count += 1

    return ok_count, err_count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Batch MFCC extraction with mirrored class subfolder outputs."
    )
    parser.add_argument(
        "--input-roots",
        nargs="+",
        default=[str(p) for p in DEFAULT_INPUT_ROOTS],
        help="One or more WAV dataset roots (original + augmented).",
    )
    parser.add_argument(
        "--output-root",
        default=str(DEFAULT_OUTPUT_ROOT),
        help="Output root where class subfolders with .npy MFCC files are stored.",
    )
    parser.add_argument("--n-mfcc", type=int, default=DEFAULT_N_MFCC)
    parser.add_argument("--sample-rate", type=int, default=DEFAULT_SAMPLE_RATE)
    parser.add_argument(
        "--no-source-prefix",
        action="store_true",
        help="Do not prefix output file names with source root name.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    input_roots = [Path(p) for p in args.input_roots]
    output_root = Path(args.output_root)

    total_ok = 0
    total_err = 0
    for input_root in input_roots:
        ok, err = process_root(
            input_root=input_root,
            output_root=output_root,
            n_mfcc=args.n_mfcc,
            sample_rate=args.sample_rate,
            prefix_with_source_root=not args.no_source_prefix,
        )
        total_ok += ok
        total_err += err

    print("\nDone.")
    print(f"MFCC files written: {total_ok}")
    print(f"Errors: {total_err}")
    print(f"Output root: {output_root.resolve()}")


if __name__ == "__main__":
    main()
