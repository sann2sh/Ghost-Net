#!/usr/bin/env python3
"""
augmentation.py

Creates augmented WAV files from WAV files in dataset/2second.
For each original WAV, this script writes one augmented WAV in the same
subfolder with suffix "_aug.wav".

Augmentation branch is chosen randomly per file:
- "silence" branch: no additive noise, only volume augmentation (audiomentations)
- "birds" branch: add chirping-birds background noise using NumPy mixing
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import List

import librosa
import numpy as np
import scipy.io.wavfile

try:
    # Required by request: volume augmentation must use audiomentations.
    from audiomentations import Compose, Gain
except ImportError as exc:
    raise ImportError(
        "audiomentations is required for the silence branch. "
        "Install it with: pip install audiomentations"
    ) from exc

# ===========================================================================
# CHANGE 1 — Input root
# ===========================================================================
# INPUT_DIR: class folders with 2-second WAVs
# ===========================================================================
INPUT_DIR = Path("dataset/2second")


# ===========================================================================
# CHANGE 2 — Noise source folders (inside INPUT_DIR)
# ===========================================================================
# SILENCE_DIR_NAME: used only to trigger volume-only branch (no additive noise)
# BIRDS_DIR_NAME: provides background clips mixed using NumPy
# ===========================================================================
SILENCE_DIR_NAME = "Silence_________159"
BIRDS_DIR_NAME = "chirping_birds_270"


# ===========================================================================
# CHANGE 3 — Core audio settings
# ===========================================================================
# Keep duration fixed to exactly 2.0 seconds for every waveform.
# sample_rate must match your training pipeline expectations.
# ===========================================================================
SAMPLE_RATE = 22050
CLIP_SECONDS = 2.0
TARGET_SAMPLES = int(SAMPLE_RATE * CLIP_SECONDS)


# ===========================================================================
# CHANGE 4 — Randomness and augmentation ranges
# ===========================================================================
# SEED: for reproducibility
# Birds branch mixes noise with random SNR between BIRDS_SNR_DB_MIN..MAX.
# Silence branch uses audiomentations Gain in dB range below.
# ===========================================================================
SEED = 1337
BIRDS_SNR_DB_MIN = 6.0
BIRDS_SNR_DB_MAX = 18.0
GAIN_DB_MIN = -6.0
GAIN_DB_MAX = 6.0


def enforce_fixed_length(wav: np.ndarray) -> np.ndarray:
    """Trim or zero-pad to exactly TARGET_SAMPLES."""
    if len(wav) > TARGET_SAMPLES:
        return wav[:TARGET_SAMPLES]

    if len(wav) < TARGET_SAMPLES:
        pad = TARGET_SAMPLES - len(wav)
        return np.pad(wav, (0, pad), mode="constant")

    return wav


def load_wav_2s(wav_path: Path) -> np.ndarray:
    """Load mono waveform at target sample rate and enforce exact 2s length."""
    wav, _ = librosa.load(wav_path, sr=SAMPLE_RATE, mono=True)
    return enforce_fixed_length(wav.astype(np.float32))


def rms(x: np.ndarray, eps: float = 1e-9) -> float:
    return float(np.sqrt(np.mean(np.square(x), dtype=np.float64) + eps))


def mix_birds_with_numpy(clean: np.ndarray, birds: np.ndarray, rng: random.Random) -> np.ndarray:
    """
    NumPy-only additive noise mixing for the birds branch.
    We scale birds noise to a random SNR relative to clean audio.
    """
    birds = enforce_fixed_length(birds)

    clean_rms = rms(clean)
    birds_rms = rms(birds)

    snr_db = rng.uniform(BIRDS_SNR_DB_MIN, BIRDS_SNR_DB_MAX)
    target_noise_rms = clean_rms / (10.0 ** (snr_db / 20.0))

    scale = target_noise_rms / max(birds_rms, 1e-9)
    mixed = clean + (birds * scale)

    return np.clip(mixed, -1.0, 1.0).astype(np.float32)


def build_volume_augmenter() -> Compose:
    """audiomentations pipeline used only in the silence branch."""
    return Compose(
        [
            Gain(
                min_gain_db=GAIN_DB_MIN,
                max_gain_db=GAIN_DB_MAX,
                p=1.0,
            )
        ]
    )


def save_wav(wav: np.ndarray, out_path: Path) -> None:
    """Write float waveform [-1, 1] as int16 WAV."""
    wav_i16 = np.clip(wav, -1.0, 1.0)
    wav_i16 = (wav_i16 * 32767.0).astype(np.int16)
    scipy.io.wavfile.write(out_path, SAMPLE_RATE, wav_i16)


def get_wav_files(folder: Path, include_augmented: bool = False) -> List[Path]:
    wavs = sorted(folder.glob("*.wav"))
    if include_augmented:
        return wavs

    # Avoid recursive growth (_aug_aug.wav) on reruns.
    return [p for p in wavs if not p.stem.endswith("_aug")]


def process_all() -> None:
    if not INPUT_DIR.exists():
        raise FileNotFoundError(f"Input directory not found: {INPUT_DIR.resolve()}")

    birds_dir = INPUT_DIR / BIRDS_DIR_NAME
    silence_dir = INPUT_DIR / SILENCE_DIR_NAME

    if not birds_dir.exists():
        raise FileNotFoundError(f"Birds folder not found: {birds_dir.resolve()}")

    if not silence_dir.exists():
        raise FileNotFoundError(f"Silence folder not found: {silence_dir.resolve()}")

    birds_noise_files = get_wav_files(birds_dir)
    if not birds_noise_files:
        raise RuntimeError(f"No WAV files found in birds folder: {birds_dir.resolve()}")

    class_folders = sorted(d for d in INPUT_DIR.iterdir() if d.is_dir())
    if not class_folders:
        print("No class folders found; nothing to process.")
        return

    rng = random.Random(SEED)
    volume_augmenter = build_volume_augmenter()

    total_in = 0
    total_aug = 0

    for class_folder in class_folders:
        wav_files = get_wav_files(class_folder, include_augmented=False)

        print(f"[{class_folder.name}] original files: {len(wav_files)}")

        for wav_path in wav_files:
            clean = load_wav_2s(wav_path)
            total_in += 1

            branch = rng.choice(["silence", "birds"])

            if branch == "silence":
                # Request-specific behavior:
                # no additive noise; only volume augmentation via audiomentations.
                augmented = volume_augmenter(samples=clean, sample_rate=SAMPLE_RATE)
                augmented = enforce_fixed_length(augmented.astype(np.float32))
                tag = "aug_silence_vol"
            else:
                # Request-specific behavior:
                # add chirping bird background with NumPy mixing.
                birds_path = rng.choice(birds_noise_files)
                birds_noise = load_wav_2s(birds_path)
                augmented = mix_birds_with_numpy(clean, birds_noise, rng)
                tag = "aug_birds_np"

            # Write augmented WAV in the same class folder as source audio.
            out_aug_path = class_folder / f"{wav_path.stem}_aug.wav"
            save_wav(augmented, out_aug_path)
            total_aug += 1

    print("\nDone.")
    print(f"Input WAV files processed: {total_in}")
    print(f"Augmented WAV files written: {total_aug}")
    print("Expected ratio: ~1 new _aug.wav per original WAV file")


if __name__ == "__main__":
    process_all()
