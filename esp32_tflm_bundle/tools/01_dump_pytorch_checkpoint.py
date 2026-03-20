#!/usr/bin/env python3
# REMARKS: Exports weights and metadata from best_cnn1.pt into NPZ/JSON for TensorFlow Lite conversion.

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch


def resolve_npy_path(file_name: str, dataset_root: Path) -> Path:
    return (dataset_root / Path(file_name)).with_suffix('.npy')


def infer_n_mfcc(train_csv: Path, dataset_root: Path) -> int:
    with train_csv.open('r', newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            path = resolve_npy_path(row['file_name'], dataset_root)
            if path.exists():
                mfcc = np.load(path, mmap_mode='r')
                if mfcc.ndim != 2:
                    raise ValueError(f'Expected 2D MFCC in {path}, got {mfcc.shape}')
                return int(mfcc.shape[0])
    raise RuntimeError('Could not infer n_mfcc from training CSV')


def main() -> None:
    parser = argparse.ArgumentParser(description='Dump PyTorch checkpoint as NPZ + JSON metadata')
    parser.add_argument('--checkpoint', default='model/output_cnn1/best_cnn1.pt')
    parser.add_argument('--train-csv', default='dataset_for_git/mfcc_training.csv')
    parser.add_argument('--dataset-root', default='dataset')
    parser.add_argument('--out-npz', default='esp32_tflm_bundle/artifacts/pytorch_weights.npz')
    parser.add_argument('--out-json', default='esp32_tflm_bundle/artifacts/model_meta.json')
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location='cpu')
    state_dict = checkpoint['model_state_dict']

    arrays = {}
    for key, tensor in state_dict.items():
        arrays[key.replace('.', '__')] = tensor.detach().cpu().numpy()

    out_npz = Path(args.out_npz)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_npz, **arrays)

    n_mfcc = infer_n_mfcc(Path(args.train_csv), Path(args.dataset_root))
    meta = {
        'remarks': 'Metadata for converting cnn1 PyTorch checkpoint to ESP32-friendly TFLite.',
        'class_names': list(checkpoint['class_names']),
        'target_frames': int(checkpoint['target_frames']),
        'n_mfcc': n_mfcc,
        'source_checkpoint': str(args.checkpoint),
    }

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(meta, indent=2), encoding='utf-8')

    print(f'Wrote: {out_npz}')
    print(f'Wrote: {out_json}')


if __name__ == '__main__':
    main()
