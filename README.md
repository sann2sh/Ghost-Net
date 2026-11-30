# Ghost-Net: Edge AI Bio-Acoustic Forest Monitoring

Ghost-Net is an end-to-end bio-acoustic threat detection pipeline designed to identify illegal logging, poaching, and human activity (chainsaws, gunshots, axe chops, handsaws, vehicles, helicopters vs. ambient forest sounds) using a lightweight **37.8 KB full-INT8 quantized CNN** targeting ESP32 + INMP441 I2S hardware, paired with a real-time **Flask + TFLite** inference and threat-alert dashboard.

---

## Model & Pipeline Overview

| Metric | Value |
| :--- | :--- |
| **Input Representation** | 2.0-second mono audio @ 22,050 Hz → **40 MFCCs × 87 frames** (per-sample Z-score normalized) |
| **Dataset** | **7,220 clips** across **12 classes** (`5,055` train / `1,084` val / `1,081` test) |
| **Architecture** | 3-block `LightweightCNN` (`Conv2d + BatchNorm + ReLU + MaxPool` → `AdaptiveAvgPool2d` → `FC`) — **28,460 parameters** |
| **Model Compression** | `best_cnn1.pt` (121 KB FP32) → `cnn1_int8.tflite` (**37.8 KB full-INT8**, **3.2× smaller**) → `cnn1_model_data.cc` C array |
| **PyTorch FP32 Test Performance** | **78.35% Accuracy** · 79.70% Macro Precision · 75.43% Macro Recall · 76.46% Macro F1 |
| **TFLite INT8 Val Performance** | **74.63% Accuracy** (`809 / 1,084` — e.g. `handsaw` 96.4%, `gunshot` 82.7%, `chainsaw` 80.6%) |

**12 Audio Classes:** `Silence`, `axechop`, `chainsaw`, `chirpingbirds`, `gunshot`, `handsaw`, `helicopter`, `insects`, `rain`, `thunderstorm`, `vehicleengine`, `wind`.

---

## Project Structure

```text
.
├── preprocessing/
│   ├── augmentation.py            # Gain (-6..+6 dB) & SNR background mixing (6..18 dB)
│   ├── batch_mfcc.py              # Batch 2s WAV → (40, 87) MFCC .npy extraction
│   └── mel_batch.py               # 80-bin mel spectrogram extractor
├── model/
│   ├── cnn1.py                    # PyTorch LightweightCNN training (Macro-F1 checkpointing)
│   └── cnn1_test.py               # Test-set evaluation + confusion matrix
├── esp32_tflm_bundle/
│   ├── tools/
│   │   ├── 01_dump_pytorch_checkpoint.py   # Export PyTorch state_dict → .npz
│   │   ├── 02_build_int8_tflite.py         # NCHW→NHWC Keras rebuild + calibrated INT8 TFLite
│   │   └── 03_tflite_to_c_array.py         # Emit 16-byte aligned C array for TFLite Micro
│   ├── artifacts/
│   │   ├── cnn1_int8.tflite                # 37.8 KB quantized INT8 model
│   │   ├── run_tflite_on_wav.py            # Offline WAV → MFCC → INT8 TFLite verification
│   │   ├── app.py                          # Multithreaded Flask live threat-alert server & UI
│   │   └── tflite_report.json              # Per-class INT8 evaluation metrics
│   └── esp_idf_example/                    # Exported C model array (cnn1_model_data.h/.cc)
├── esp_codes/
│   └── esp_mictest/
│       ├── esp_mictest.ino/                # ESP32 + INMP441 I2S 22.05 kHz PCM HTTP streamer
│       └── esp_mictest.py                  # Raw-PCM WAV capture receiver
├── dataset_for_git/                        # Extracted MFCC archive & split CSV manifests
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Data Preparation & Feature Extraction
```bash
python preprocessing/augmentation.py
python preprocessing/batch_mfcc.py
```

### 3. Train & Evaluate the PyTorch CNN
```bash
python model/cnn1.py
python model/cnn1_test.py
```

### 4. Quantize to Full-INT8 TFLite & Export C Array
```bash
python esp32_tflm_bundle/tools/01_dump_pytorch_checkpoint.py
python esp32_tflm_bundle/tools/02_build_int8_tflite.py
python esp32_tflm_bundle/tools/03_tflite_to_c_array.py
```

### 5. Run Live ESP32 → Flask → TFLite Threat Dashboard
1. Configure `YOUR_WIFI_SSID`, `YOUR_WIFI_PASSWORD`, and `serverHost` in `esp_codes/esp_mictest/esp_mictest.ino/esp_mictest.ino.ino` and flash to an ESP32 wired to an INMP441 I2S microphone.
2. Start the live inference and alerting dashboard:
```bash
python esp32_tflm_bundle/artifacts/app.py
```
The ESP32 streams 3-second 16-bit PCM chunks (`22,050 Hz`) to `POST /upload`; the Flask server returns `202 Accepted`, runs 40-MFCC extraction and thread-locked INT8 TFLite inference in a background worker, and pushes severity-ranked alerts (`critical` / `high` / `medium`) to the live web dashboard (`GET /api/alerts`).

To test offline on any local WAV file:
```bash
python esp32_tflm_bundle/artifacts/run_tflite_on_wav.py path/to/sample.wav
```

---

## Project Status
- Audio augmentation, 40-MFCC extraction, PyTorch training & evaluation: **Complete**
- Full-INT8 TFLite conversion (37.8 KB) & C-array export (`cnn1_model_data.cc`): **Complete**
- ESP32 + INMP441 I2S capture + real-time Flask INT8 inference & alert dashboard: **Complete**
- On-device ESP-IDF TFLite Micro inference firmware & LoRa alert transmission: **Planned**
