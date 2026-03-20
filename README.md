# 🌲 Ghost-Net: Edge AI for Acoustic Forest Monitoring

Ghost-Net is a decentralized bio-acoustic monitoring system that uses TinyML on ESP32 to detect environmental threats like chainsaws, gunshots, and other human activities in real time.

Instead of streaming raw audio, the system processes sound locally on-device and sends lightweight alerts over low-bandwidth networks — making it ideal for remote forests with no connectivity.

## 🚀 Features

- 🎧 Real-time environmental sound classification
- ⚡ Fully on-device inference using TinyML (ESP32)
- 🌐 Low-bandwidth alert system (LoRa-ready architecture)
- 🧠 Lightweight CNN trained on MFCC features
- 🔁 End-to-end pipeline: data → training → quantization → deployment

## 🧠 Model Overview

- **Input:** 2-second audio clips (22050 Hz)
- **Features:** 40 MFCC coefficients
- **Architecture:** Lightweight CNN
- **Classes (12):** Silence, chainsaw, gunshot, rain, wind, helicopter, etc.
- **Accuracy (INT8 TFLite):** ~74.6%

## 📂 Project Structure

```text
.
├── dataset/
│   ├── 2second/              # Raw audio dataset (WAV)
│   └── mfcc/                 # Extracted MFCC features (.npy)
│
├── augmentation.py           # Audio augmentation (noise + gain)
├── batch_mfcc.py             # MFCC feature extraction
├── mel_batch.py              # Mel spectrogram generator
│
├── cnn1.py                   # CNN training script
├── cnn1_test.py              # Model evaluation + confusion matrix
│
├── esp32_tflm_bundle/
│   ├── tools/                # Conversion scripts
│   ├── artifacts/            # TFLite + model outputs
│   └── esp_idf_example/      # ESP32 deployment files
│
├── esp_mictest.py            # ESP32 audio receiver (Flask server)
│
└── README.md
```

## 🔄 Full Pipeline

### 1. Data Preparation

- Collect 2-second WAV audio clips
- Organize into class folders
- Apply augmentation:

```bash
python augmentation.py
```

### 2. Feature Extraction (MFCC)

```bash
python batch_mfcc.py
```

- Converts WAV → MFCC (.npy)
- Ensures fixed-length audio inputs (2 seconds)

### 3. Model Training

```bash
python cnn1.py
```

- Trains CNN on MFCC dataset
- Uses CSV manifests for dataset mapping

### 4. Model Evaluation

```bash
python cnn1_test.py
```

Outputs:
- Accuracy, Precision, Recall, F1-score
- Confusion matrix

### 5. Convert to TinyML (ESP32)

**Step 1:** Export PyTorch weights
```bash
python esp32_tflm_bundle/tools/01_dump_pytorch_checkpoint.py
```

**Step 2:** Build INT8 TFLite model
```bash
python esp32_tflm_bundle/tools/02_build_int8_tflite.py
```

**Step 3:** Convert to C array
```bash
python esp32_tflm_bundle/tools/03_tflite_to_c_array.py
```

## ⚡ ESP32 Deployment

- Uses TensorFlow Lite Micro
- Model is embedded as a C array:
  - `cnn1_model_data.h`
  - `cnn1_model_data.cc`

**Workflow:**
1. ESP32 continuously listens via microphone
2. Auto-wakeup triggers on sound threshold
3. Audio processed into MFCC
4. Model performs inference locally
5. If threat detected → send alert

## 🧪 PC Verification Pipeline

Before deploying to ESP32:
1. Record real audio from ESP32
2. Save as `.wav`
3. Run preprocessing + inference on PC
4. Validate predictions

This ensures real-world performance matches training conditions.

## 📡 Real-Time Audio Testing

Run local server to receive ESP32 audio:

```bash
python esp_mictest.py
```

- Accepts raw PCM data
- Converts to WAV
- Stores test audio for debugging

## 🛠 Requirements

- Python 3.10+
- PyTorch
- TensorFlow (for TFLite conversion)
- librosa
- numpy
- audiomentations

## 🌍 Use Case

Ghost-Net is designed for:
- 🌲 Forest protection (illegal logging detection)
- 🐘 Wildlife conservation
- 🚫 Anti-poaching systems
- 📡 Remote monitoring without internet

## ⚠️ Project Status

🚧 **Ongoing Project**

- Core pipeline: ✅ Complete
- ESP32 prototype: ✅ Built
- Real-time deployment: 🔄 In progress
- Network integration (LoRa): 🔄 Planned

## 🤝 Contributing

Feel free to fork, improve, and experiment with:
- Better models (CNN, RNN, Transformers)
- More robust datasets
- Real-time edge optimizations