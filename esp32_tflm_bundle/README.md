REMARKS: Shareable ESP32 TensorFlow Lite Micro bundle generated from your cnn1 checkpoint.

# ESP32 TFLM Bundle (cnn1)

This folder contains scripts and outputs to convert your trained PyTorch model into a full-int8 TFLite model for ESP32 (TinyML/TFLite Micro pipeline).

## Folder layout

- `tools/01_dump_pytorch_checkpoint.py` : export PyTorch checkpoint weights and metadata.
- `tools/02_build_int8_tflite.py` : build full-int8 TFLite model and validation datamap.
- `tools/03_tflite_to_c_array.py` : convert `.tflite` into C array files.
- `artifacts/` : generated model and deployment artifacts.
- `esp_idf_example/main/` : drop-in location for model data files in an ESP-IDF project.

## Quick run (from repo root)

1. Dump checkpoint weights (uses existing `ghost_env`):

```powershell
.\ghost_env\Scripts\python.exe .\esp32_tflm_bundle\tools\01_dump_pytorch_checkpoint.py
```

2. Build int8 TFLite (requires Python 3.11 + TensorFlow):

```powershell
.\.esp32_tf_env\Scripts\python.exe .\esp32_tflm_bundle\tools\02_build_int8_tflite.py
```

3. Convert TFLite to C array files:

```powershell
.\.esp32_tf_env\Scripts\python.exe .\esp32_tflm_bundle\tools\03_tflite_to_c_array.py
```

## Deliver to friend

Send the whole `esp32_tflm_bundle` folder, especially:

- `artifacts/cnn1_int8.tflite`
- `artifacts/cnn1_model_data.h`
- `artifacts/cnn1_model_data.cc`
- `artifacts/labels.txt`
- `artifacts/model_meta.json`
- `artifacts/tflite_report.json`
- `artifacts/confusion_matrix_tflite_int8_datamap.json`
- `artifacts/confusion_matrix_tflite_int8_datamap.csv`

## Citation

Jacob, B., Kligys, S., Chen, B., Zhu, M., Tang, M., Howard, A., Adam, H., and Kalenichenko, D. Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference. CVPR 2018. arXiv:1712.05877.
