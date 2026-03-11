#!/usr/bin/env python3
"""Standalone batch WAV -> mel spectrogram converter.

This file intentionally contains everything needed for mel generation so you
can run mel batching without depending on other preprocessing modules.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np


@dataclass
class AudioSettings:
    # STFT settings
    filter_length: int = 1024
    hop_length: int = 256
    win_length: int = 256
    mel_channels: int = 80
    sample_rate: int = 22050
    mel_fmin: float = 0.0
    mel_fmax: typing.Optional[float] = 8000.0
    ref_level_db: float = 20.0
    spec_gain: float = 1.0

    # Normalization
    signal_norm: bool = True
    min_level_db: float = -100.0
    max_norm: float = 4.0
    clip_norm: bool = True
    symmetric_norm: bool = True

    def __post_init__(self):
        if self.mel_fmax is not None:
            assert self.mel_fmax <= self.sample_rate // 2

        self._mel_basis = librosa.filters.mel(
            sr=self.sample_rate,
            n_fft=self.filter_length,
            n_mels=self.mel_channels,
            fmin=self.mel_fmin,
            fmax=self.mel_fmax,
        )

    def wav2mel(
        self, wav: np.ndarray, trim_silence: bool = False, trim_db: float = 60.0
    ) -> np.ndarray:
        if trim_silence:
            wav = self.trim_silence(wav, trim_db=trim_db)

        linear = librosa.stft(
            y=wav,
            n_fft=self.filter_length,
            hop_length=self.hop_length,
            win_length=self.win_length,
            pad_mode="reflect",
        )
        mel_amp = np.dot(self._mel_basis, np.abs(linear))
        mel_db = self.spec_gain * np.log10(np.maximum(1e-5, mel_amp))

        if self.signal_norm:
            mel_db = self.normalize(mel_db)

        return mel_db

    def normalize(self, mel_db: np.ndarray) -> np.ndarray:
        mel_norm = ((mel_db - self.ref_level_db) - self.min_level_db) / (
            -self.min_level_db
        )
        if self.symmetric_norm:
            mel_norm = ((2 * self.max_norm) * mel_norm) - self.max_norm
            if self.clip_norm:
                mel_norm = np.clip(mel_norm, -self.max_norm, self.max_norm)
        else:
            mel_norm = self.max_norm * mel_norm
            if self.clip_norm:
                mel_norm = np.clip(mel_norm, 0, self.max_norm)

        return mel_norm

    def trim_silence(
        self,
        wav: np.ndarray,
        trim_db: float = 60.0,
        margin_sec: float = 0.01,
        keep_sec: float = 0.1,
    ) -> np.ndarray:
        margin = int(self.sample_rate * margin_sec)
        wav = wav[margin:-margin]
        _, trim_index = librosa.effects.trim(
            wav,
            top_db=trim_db,
            frame_length=self.win_length,
            hop_length=self.hop_length,
        )

        keep_samples = int(self.sample_rate * keep_sec)
        trim_start, trim_end = (
            max(0, trim_index[0] - keep_samples),
            min(len(wav), trim_index[1] + keep_samples),
        )

        return wav[trim_start:trim_end]


# ===========================================================================
# CHANGE 1 — Input / Output directories
# ===========================================================================
INPUT_DIR = Path("dataset/2second")
OUTPUT_DIR = Path("dataset/melspec")


# ===========================================================================
# CHANGE 2 — Mel hyper-parameters
# ===========================================================================
AUDIO_SETTINGS = AudioSettings(
    sample_rate=22050,
    filter_length=1024,
    hop_length=256,
    win_length=256,
    mel_channels=80,
    mel_fmin=0.0,
    mel_fmax=8000.0,
    signal_norm=True,
    max_norm=4.0,
    symmetric_norm=True,
    min_level_db=-100.0,
    ref_level_db=20.0,
    spec_gain=1.0,
    clip_norm=True,
)


# ===========================================================================
# CHANGE 3 — Output options
# ===========================================================================
SAVE_NPY = True
SAVE_PNG = True
PNG_LIMIT = 5


# ===========================================================================
# CHANGE 4 — Optional silence trimming
# ===========================================================================
TRIM_SILENCE = False
TRIM_DB = 60.0


def wav_to_mel(wav_path: Path) -> np.ndarray:
    wav_array, _ = librosa.load(
        wav_path,
        sr=AUDIO_SETTINGS.sample_rate,
        mono=True,
    )

    return AUDIO_SETTINGS.wav2mel(
        wav_array,
        trim_silence=TRIM_SILENCE,
        trim_db=TRIM_DB,
    )


def save_mel(mel: np.ndarray, out_path_stem: Path, save_png: bool = False) -> None:
    if SAVE_NPY:
        np.save(out_path_stem.with_suffix(".npy"), mel)

    if save_png:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(4, 2))
        ax.imshow(mel, aspect="auto", origin="lower", cmap="magma")
        ax.axis("off")
        fig.savefig(out_path_stem.with_suffix(".png"), bbox_inches="tight", pad_inches=0, dpi=100)
        plt.close(fig)


def process_all() -> None:
    if not INPUT_DIR.exists():
        raise FileNotFoundError(
            f"Input directory not found: {INPUT_DIR.resolve()}\n"
            "Update INPUT_DIR in mel_batch.py."
        )

    class_folders = sorted(d for d in INPUT_DIR.iterdir() if d.is_dir())
    if not class_folders:
        print(f"No subfolders found in {INPUT_DIR}. Nothing to process.")
        return

    total_ok = 0
    total_err = 0

    for class_folder in class_folders:
        out_class_dir = OUTPUT_DIR / class_folder.name
        out_class_dir.mkdir(parents=True, exist_ok=True)

        wav_files = sorted(class_folder.glob("*.wav"))
        print(f"[{class_folder.name}] {len(wav_files)} WAV file(s) -> {out_class_dir}")

        png_count = 0
        for wav_path in wav_files:
            try:
                mel = wav_to_mel(wav_path)
                do_png = SAVE_PNG and (PNG_LIMIT is None or png_count < PNG_LIMIT)
                save_mel(mel, out_class_dir / wav_path.stem, save_png=do_png)
                if do_png:
                    png_count += 1
                total_ok += 1
            except Exception as exc:
                print(f"  ERROR {wav_path.name}: {exc}")
                total_err += 1

    print(f"\nDone. {total_ok} file(s) converted, {total_err} error(s).")
    print(f"Output directory: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    process_all()
