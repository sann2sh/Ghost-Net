from flask import Flask, request, jsonify, render_template_string
import time
import wave
import threading
import traceback
from pathlib import Path

import numpy as np
import librosa
import tensorflow as tf
from werkzeug.exceptions import ClientDisconnected

app = Flask(__name__)

# =========================================================
# Paths
# =========================================================
BASE_DIR = Path(__file__).resolve().parent
UPLOAD_FOLDER = BASE_DIR / "test_audio_uploads"
MODEL_PATH = BASE_DIR / "cnn1_int8.tflite"
LABELS_PATH = BASE_DIR / "labels.txt"

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

# =========================================================
# Audio config
# =========================================================
SAMPLE_RATE = 22050
BITS_PER_SAMPLE = 16
CHANNELS = 1
BYTES_PER_SAMPLE = BITS_PER_SAMPLE // 8
EXPECTED_DURATION_SEC = 3
EXPECTED_BYTES = SAMPLE_RATE * BYTES_PER_SAMPLE * EXPECTED_DURATION_SEC

# =========================================================
# Model preprocessing config
# =========================================================
CLIP_SECONDS = 2.0
N_MFCC = 40
TARGET_FRAMES = 87

# =========================================================
# Demo node metadata
# =========================================================
NODE_ID = "Node-A7"
NODE_LOCATION = "Sector 3, North Ridge"

# Only show alerts for these classes
ALERT_CLASSES = {
    "gunshot": "critical",
    "chainsaw": "high",
    "axechop": "medium",
    "handsaw": "medium",
    "vehicleengine": "medium",
    "helicopter": "medium",
}

# =========================================================
# Thread safety
# =========================================================
file_lock = threading.Lock()
state_lock = threading.Lock()
infer_lock = threading.Lock()

# =========================================================
# Live alert state
# =========================================================
alerts = []

# =========================================================
# Dashboard HTML
# =========================================================
DASHBOARD_HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>Ghost-Net Alert Dashboard</title>
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <style>
        body {
            font-family: Arial, sans-serif;
            background: #0b1220;
            color: #e5e7eb;
            margin: 0;
            padding: 24px;
        }
        .container {
            max-width: 1100px;
            margin: auto;
        }
        .header {
            background: #111827;
            border-radius: 18px;
            padding: 20px;
            margin-bottom: 20px;
        }
        .sub {
            color: #9ca3af;
            margin-top: 8px;
        }
        .alert {
            border-radius: 18px;
            padding: 18px;
            margin-bottom: 16px;
            box-shadow: 0 8px 24px rgba(0,0,0,0.25);
        }
        /* GUNSHOT */
.critical {
    background: linear-gradient(135deg, #7f1d1d, #dc2626);
}

/* CHAINSAW / SAW */
.high {
    background: linear-gradient(135deg, #b45309, #f97316);
}

/* NORMAL EVENTS */
.normal {
    background: linear-gradient(135deg, #1f2937, #4b5563);
}
        .meta {
            color: #e5e7eb;
            opacity: 0.9;
            margin-top: 8px;
        }
        .time {
            color: #d1d5db;
            font-size: 0.95rem;
            margin-top: 6px;
        }
        .pill {
            display: inline-block;
            padding: 5px 10px;
            border-radius: 999px;
            background: rgba(255,255,255,0.18);
            font-size: 0.85rem;
            margin-right: 8px;
        }
        .empty {
            background: #111827;
            border-radius: 18px;
            padding: 24px;
            color: #9ca3af;
        }
        .topbar {
            display: flex;
            justify-content: space-between;
            gap: 12px;
            align-items: center;
            flex-wrap: wrap;
        }
        .badge {
            background: #1f2937;
            color: #d1d5db;
            padding: 8px 12px;
            border-radius: 999px;
            font-size: 0.9rem;
        }
    </style>
</head>
<body>
<div class="container">
    <div class="header">
        <div class="topbar">
            <div>
                <h1 style="margin:0;">Ghost-Net Alert Dashboard</h1>
                <div class="sub">Live demo alert feed</div>
            </div>
            <div class="badge" id="count_badge">0 alerts</div>
        </div>
    </div>

    <div id="alerts_container" class="empty">No alerts yet.</div>
</div>

<script>
async function refreshAlerts() {
    try {
        const res = await fetch('/api/alerts');
        const data = await res.json();

        const container = document.getElementById('alerts_container');
        const countBadge = document.getElementById('count_badge');
        countBadge.textContent = `${data.alerts.length} alerts`;

        if (!data.alerts || data.alerts.length === 0) {
            container.className = 'empty';
            container.innerHTML = 'No alerts yet.';
            return;
        }

        container.className = '';
        container.innerHTML = '';

        data.alerts.forEach(alert => {
            const div = document.createElement('div');
            div.className = `alert ${alert.severity}`;
            div.innerHTML = `
                <div>
                    <span class="pill">${alert.severity.toUpperCase()}</span>
                    <span class="pill">${alert.node}</span>
                </div>
                <h2 style="margin:12px 0 8px 0;">${alert.title}</h2>
                <div class="meta">Location: ${alert.location}</div>
                <div class="time">${alert.timestamp}</div>
            `;
            container.appendChild(div);
        });
    } catch (e) {
        console.error(e);
    }
}

refreshAlerts();
setInterval(refreshAlerts, 2000);
</script>
</body>
</html>
"""

def load_labels(labels_path: Path):
    labels = []
    with open(labels_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("REMARKS"):
                continue
            labels.append(line)
    return labels

LABELS = load_labels(LABELS_PATH)

INTERPRETER = tf.lite.Interpreter(model_path=str(MODEL_PATH))
INTERPRETER.allocate_tensors()
INPUT_D = INTERPRETER.get_input_details()[0]
OUTPUT_D = INTERPRETER.get_output_details()[0]
IN_SCALE, IN_ZP = INPUT_D["quantization"]
OUT_SCALE, OUT_ZP = OUTPUT_D["quantization"]

def save_audio_with_wav_header(raw_data, filename):
    filepath = UPLOAD_FOLDER / filename
    with wave.open(str(filepath), "wb") as wav_file:
        wav_file.setnchannels(CHANNELS)
        wav_file.setsampwidth(BYTES_PER_SAMPLE)
        wav_file.setframerate(SAMPLE_RATE)
        wav_file.writeframes(raw_data)
    return filepath

def clean_old_files(max_files=20):
    try:
        with file_lock:
            files = [f for f in UPLOAD_FOLDER.iterdir() if f.suffix.lower() == ".wav"]
            files.sort(key=lambda p: p.stat().st_ctime)
            while len(files) > max_files:
                old_file = files.pop(0)
                try:
                    old_file.unlink()
                except Exception:
                    pass
    except Exception:
        traceback.print_exc()

def get_raw_data_safe(req, max_size: int, timeout=15):
    raw_data = b""
    start_time = time.time()

    while len(raw_data) < max_size:
        if time.time() - start_time > timeout:
            break

        remaining = max_size - len(raw_data)
        to_read = min(4096, remaining)

        try:
            chunk = req.stream.read(to_read)
            if not chunk:
                break
            raw_data += chunk
        except ClientDisconnected:
            break
        except Exception:
            traceback.print_exc()
            break

    return raw_data

def enforce_fixed_length(wav_data: np.ndarray, sample_rate: int, clip_seconds: float) -> np.ndarray:
    target_samples = int(sample_rate * clip_seconds)
    if len(wav_data) > target_samples:
        return wav_data[:target_samples]
    elif len(wav_data) < target_samples:
        return np.pad(wav_data, (0, target_samples - len(wav_data)), mode="constant")
    return wav_data

def extract_mfcc_from_wav(wav_path: Path):
    wav_data, _ = librosa.load(str(wav_path), sr=SAMPLE_RATE, mono=True)
    wav_data = wav_data.astype(np.float32)
    wav_fixed = enforce_fixed_length(wav_data, SAMPLE_RATE, CLIP_SECONDS)

    mfcc = librosa.feature.mfcc(
        y=wav_fixed,
        sr=SAMPLE_RATE,
        n_mfcc=N_MFCC
    ).astype(np.float32)

    return mfcc

def preprocess_mfcc_for_model(mfcc: np.ndarray):
    frames = mfcc.shape[1]

    if frames < TARGET_FRAMES:
        mfcc = np.pad(mfcc, ((0, 0), (0, TARGET_FRAMES - frames)), mode="constant")
    elif frames > TARGET_FRAMES:
        mfcc = mfcc[:, :TARGET_FRAMES]

    mfcc = (mfcc - float(mfcc.mean())) / float(mfcc.std() + 1e-8)
    x = np.expand_dims(mfcc, axis=(0, -1)).astype(np.float32)
    return x

def run_tflite_on_wav(wav_path: Path):
    mfcc = extract_mfcc_from_wav(wav_path)
    x = preprocess_mfcc_for_model(mfcc)

    q = np.round(x / IN_SCALE + IN_ZP)
    q = np.clip(q, -128, 127).astype(np.int8)

    with infer_lock:
        INTERPRETER.set_tensor(INPUT_D["index"], q)
        INTERPRETER.invoke()
        y_q = INTERPRETER.get_tensor(OUTPUT_D["index"])

    y = (y_q.astype(np.float32) - OUT_ZP) * OUT_SCALE

    pred_id = int(np.argmax(y[0]))
    pred_label = LABELS[pred_id] if pred_id < len(LABELS) else f"class_{pred_id}"
    return pred_label

def add_alert(predicted_class: str):
    if predicted_class not in ALERT_CLASSES:
        return

    severity = ALERT_CLASSES[predicted_class]
    title = f"{predicted_class} detected".replace("axechop", "axe chop").replace("vehicleengine", "vehicle engine")

    alert = {
        "title": title.title(),
        "severity": severity,
        "node": NODE_ID,
        "location": NODE_LOCATION,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    with state_lock:
        alerts.insert(0, alert)
        del alerts[12:]

def process_audio_background(raw_data):
    try:
        timestamp_ms = int(time.time() * 1000)
        filename = f"audio_{timestamp_ms}.wav"

        with file_lock:
            wav_path = save_audio_with_wav_header(raw_data, filename)

        predicted_class = run_tflite_on_wav(wav_path)
        add_alert(predicted_class)
        clean_old_files(max_files=20)

        print(f"[Alert] {predicted_class} | {NODE_ID} | {NODE_LOCATION}")

    except Exception as e:
        print(f"Error in background task: {e}")
        traceback.print_exc()

@app.route("/")
def dashboard():
    return render_template_string(DASHBOARD_HTML)

@app.route("/api/alerts")
def api_alerts():
    with state_lock:
        return jsonify({"alerts": alerts})

@app.route("/upload", methods=["POST"])
def upload_file():
    try:
        raw_data = get_raw_data_safe(request, EXPECTED_BYTES, timeout=15)
        size = len(raw_data)
        print(f"[{time.strftime('%H:%M:%S')}] Upload received: {size} bytes")

        if size < 100:
            return "Invalid audio data (too small)", 400

        threading.Thread(target=process_audio_background, args=(raw_data,), daemon=True).start()
        return "Accepted", 202

    except Exception as e:
        print(f"[Upload Error] {e}")
        traceback.print_exc()
        return "Server Error", 500

if __name__ == "__main__":
    print("Listening on http://0.0.0.0:5000")
    print("Dashboard at http://127.0.0.1:5000")
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)