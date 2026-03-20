#!/usr/bin/env python3
# REMARKS: Builds a full-int8 TFLite model from exported NPZ weights and evaluates it on validation data.

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Iterator, List, Sequence, Tuple

import numpy as np
import tensorflow as tf


def resolve_npy_path(file_name: str, dataset_root: Path) -> Path:
    return (dataset_root / Path(file_name)).with_suffix('.npy')


def read_manifest(csv_path: Path, dataset_root: Path) -> Tuple[List[Path], List[str]]:
    paths: List[Path] = []
    labels: List[str] = []
    with csv_path.open('r', newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            p = resolve_npy_path(row['file_name'], dataset_root)
            if p.exists():
                paths.append(p)
                labels.append(row['Class'])
    if not paths:
        raise RuntimeError(f'No samples found for {csv_path}')
    return paths, labels


def preprocess_mfcc(path: Path, target_frames: int) -> np.ndarray:
    x = np.load(path).astype(np.float32)
    if x.ndim != 2:
        raise ValueError(f'Expected 2D MFCC in {path}, got {x.shape}')
    frames = x.shape[1]
    if frames < target_frames:
        x = np.pad(x, ((0, 0), (0, target_frames - frames)), mode='constant')
    elif frames > target_frames:
        x = x[:, :target_frames]
    x = (x - float(x.mean())) / float(x.std() + 1e-8)
    return x


def build_model(n_mfcc: int, target_frames: int, num_classes: int) -> tf.keras.Model:
    i = tf.keras.Input(shape=(n_mfcc, target_frames, 1), name='mfcc_input')
    x = tf.keras.layers.Conv2D(16, 3, padding='same', use_bias=True, name='conv1')(i)
    x = tf.keras.layers.BatchNormalization(epsilon=1e-5, momentum=0.9, name='bn1')(x)
    x = tf.keras.layers.ReLU(name='relu1')(x)
    x = tf.keras.layers.MaxPooling2D(pool_size=2, name='pool1')(x)

    x = tf.keras.layers.Conv2D(32, 3, padding='same', use_bias=True, name='conv2')(x)
    x = tf.keras.layers.BatchNormalization(epsilon=1e-5, momentum=0.9, name='bn2')(x)
    x = tf.keras.layers.ReLU(name='relu2')(x)
    x = tf.keras.layers.MaxPooling2D(pool_size=2, name='pool2')(x)

    x = tf.keras.layers.Conv2D(64, 3, padding='same', use_bias=True, name='conv3')(x)
    x = tf.keras.layers.BatchNormalization(epsilon=1e-5, momentum=0.9, name='bn3')(x)
    x = tf.keras.layers.ReLU(name='relu3')(x)
    x = tf.keras.layers.GlobalAveragePooling2D(name='gap')(x)
    x = tf.keras.layers.Dense(64, use_bias=True, name='fc1')(x)
    x = tf.keras.layers.ReLU(name='fc1_relu')(x)
    x = tf.keras.layers.Dropout(0.3, name='dropout')(x)
    o = tf.keras.layers.Dense(num_classes, use_bias=True, name='fc2')(x)
    return tf.keras.Model(inputs=i, outputs=o, name='cnn1_tinyml')


def load_weights(model: tf.keras.Model, npz_path: Path) -> None:
    d = np.load(npz_path)

    conv_map = {
        'conv1': ('features__0__weight', 'features__0__bias'),
        'conv2': ('features__4__weight', 'features__4__bias'),
        'conv3': ('features__8__weight', 'features__8__bias'),
    }
    bn_map = {
        'bn1': ('features__1__weight', 'features__1__bias', 'features__1__running_mean', 'features__1__running_var'),
        'bn2': ('features__5__weight', 'features__5__bias', 'features__5__running_mean', 'features__5__running_var'),
        'bn3': ('features__9__weight', 'features__9__bias', 'features__9__running_mean', 'features__9__running_var'),
    }
    fc_map = {
        'fc1': ('classifier__1__weight', 'classifier__1__bias'),
        'fc2': ('classifier__4__weight', 'classifier__4__bias'),
    }

    for name, (wk, bk) in conv_map.items():
        w = d[wk]
        b = d[bk]
        model.get_layer(name).set_weights([np.transpose(w, (2, 3, 1, 0)), b])

    for name, (gk, bk, mk, vk) in bn_map.items():
        model.get_layer(name).set_weights([d[gk], d[bk], d[mk], d[vk]])

    for name, (wk, bk) in fc_map.items():
        model.get_layer(name).set_weights([d[wk].T, d[bk]])


def representative_dataset(paths: Sequence[Path], target_frames: int) -> Iterator[List[np.ndarray]]:
    for p in paths:
        x = preprocess_mfcc(p, target_frames)
        yield [np.expand_dims(x, axis=(0, -1)).astype(np.float32)]


def evaluate_tflite(model_path: Path, val_paths: Sequence[Path], val_labels: Sequence[str], label_to_id: Dict[str, int], target_frames: int):
    interpreter = tf.lite.Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()

    input_d = interpreter.get_input_details()[0]
    output_d = interpreter.get_output_details()[0]
    in_scale, in_zp = input_d['quantization']
    out_scale, out_zp = output_d['quantization']

    y_true: List[int] = []
    y_pred: List[int] = []

    for p, label in zip(val_paths, val_labels):
        x = preprocess_mfcc(p, target_frames)
        x = np.expand_dims(x, axis=(0, -1))
        q = np.round(x / in_scale + in_zp)
        q = np.clip(q, -128, 127).astype(np.int8)
        interpreter.set_tensor(input_d['index'], q)
        interpreter.invoke()
        y = interpreter.get_tensor(output_d['index'])
        y = (y.astype(np.float32) - out_zp) * out_scale
        y_pred.append(int(np.argmax(y[0])))
        y_true.append(label_to_id[label])

    return y_true, y_pred


def confusion_matrix(y_true: Sequence[int], y_pred: Sequence[int], n: int) -> np.ndarray:
    cm = np.zeros((n, n), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def main() -> None:
    parser = argparse.ArgumentParser(description='Build full-int8 TFLite model for ESP32 TFLM')
    parser.add_argument('--weights-npz', default='esp32_tflm_bundle/artifacts/pytorch_weights.npz')
    parser.add_argument('--meta-json', default='esp32_tflm_bundle/artifacts/model_meta.json')
    parser.add_argument('--dataset-root', default='dataset')
    parser.add_argument('--train-csv', default='dataset_for_git/mfcc_training.csv')
    parser.add_argument('--val-csv', default='dataset_for_git/mfcc_validation.csv')
    parser.add_argument('--calibration-samples', type=int, default=128)
    parser.add_argument('--out-tflite', default='esp32_tflm_bundle/artifacts/cnn1_int8.tflite')
    parser.add_argument('--out-labels', default='esp32_tflm_bundle/artifacts/labels.txt')
    parser.add_argument('--out-report', default='esp32_tflm_bundle/artifacts/tflite_report.json')
    parser.add_argument('--out-datamap-json', default='esp32_tflm_bundle/artifacts/confusion_matrix_tflite_int8_datamap.json')
    parser.add_argument('--out-datamap-csv', default='esp32_tflm_bundle/artifacts/confusion_matrix_tflite_int8_datamap.csv')
    args = parser.parse_args()

    meta = json.loads(Path(args.meta_json).read_text(encoding='utf-8'))
    class_names = meta['class_names']
    target_frames = int(meta['target_frames'])
    n_mfcc = int(meta['n_mfcc'])

    train_paths, _ = read_manifest(Path(args.train_csv), Path(args.dataset_root))
    val_paths, val_labels = read_manifest(Path(args.val_csv), Path(args.dataset_root))

    model = build_model(n_mfcc=n_mfcc, target_frames=target_frames, num_classes=len(class_names))
    load_weights(model, Path(args.weights_npz))

    calib = train_paths[: min(args.calibration_samples, len(train_paths))]
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = lambda: representative_dataset(calib, target_frames)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8

    tflite_bytes = converter.convert()
    out_tflite = Path(args.out_tflite)
    out_tflite.parent.mkdir(parents=True, exist_ok=True)
    out_tflite.write_bytes(tflite_bytes)

    labels_text = '# REMARKS: Class labels aligned with output logits index order.\n' + '\n'.join(class_names) + '\n'
    Path(args.out_labels).write_text(labels_text, encoding='utf-8')

    label_to_id = {n: i for i, n in enumerate(class_names)}
    y_true, y_pred = evaluate_tflite(out_tflite, val_paths, val_labels, label_to_id, target_frames)
    cm = confusion_matrix(y_true, y_pred, len(class_names))

    datamap = {
        'remarks': 'Confusion matrix for full-int8 TFLite validation. Rows=true class, cols=predicted class.',
        'class_names': class_names,
        'matrix': cm.tolist(),
    }
    Path(args.out_datamap_json).write_text(json.dumps(datamap, indent=2), encoding='utf-8')
    np.savetxt(
        args.out_datamap_csv,
        cm,
        fmt='%d',
        delimiter=',',
        header='REMARKS: rows=true class index, cols=predicted class index',
        comments='# ',
    )

    acc = float(np.trace(cm) / np.sum(cm))
    report = {
        'remarks': 'Full-int8 TFLite model intended for ESP32 TensorFlow Lite Micro deployment.',
        'tflite_model': str(out_tflite),
        'labels': str(args.out_labels),
        'accuracy': acc,
        'source_meta': meta,
    }
    Path(args.out_report).write_text(json.dumps(report, indent=2), encoding='utf-8')

    print(f'Wrote: {out_tflite}')
    print(f'Wrote: {args.out_datamap_json}')
    print(f'Wrote: {args.out_report}')


if __name__ == '__main__':
    main()
