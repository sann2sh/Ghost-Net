from pathlib import Path
import numpy as np
import librosa
import tensorflow as tf
import matplotlib.pyplot as plt
import soundfile as sf

# -----------------------------
# Robust paths: relative to THIS script file
# -----------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
MODEL_PATH = SCRIPT_DIR / "cnn1_int8.tflite"
LABELS_PATH = SCRIPT_DIR / "labels.txt"
DEBUG_DIR = SCRIPT_DIR / "debug_outputs"

# -----------------------------
# Model / preprocessing config
# -----------------------------
SAMPLE_RATE = 22050
CLIP_SECONDS = 2.0
N_MFCC = 40
TARGET_FRAMES = 87


def load_labels(labels_path: Path):
    labels = []
    with open(labels_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("REMARKS"):
                continue
            labels.append(line)
    return labels


def enforce_fixed_length(wav: np.ndarray, sample_rate: int, clip_seconds: float) -> np.ndarray:
    target_samples = int(sample_rate * clip_seconds)
    if len(wav) > target_samples:
        return wav[:target_samples]
    elif len(wav) < target_samples:
        return np.pad(wav, (0, target_samples - len(wav)), mode="constant")
    return wav


def save_debug_waveform_plot(wav: np.ndarray, out_path: Path):
    plt.figure(figsize=(10, 3))
    plt.plot(wav)
    plt.title("Waveform (2-second clipped/padded input)")
    plt.xlabel("Sample")
    plt.ylabel("Amplitude")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def save_debug_mfcc_plot(mfcc: np.ndarray, out_path: Path):
    plt.figure(figsize=(10, 4))
    plt.imshow(mfcc, aspect="auto", origin="lower")
    plt.colorbar()
    plt.title("MFCC")
    plt.xlabel("Frame")
    plt.ylabel("MFCC Coefficient")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def extract_mfcc_from_wav(wav_path: Path):
    # Load original for debug
    wav_native, sr_native = sf.read(str(wav_path), always_2d=False)

    # librosa load exactly like training MFCC script
    wav, _ = librosa.load(str(wav_path), sr=SAMPLE_RATE, mono=True)
    wav = wav.astype(np.float32)

    wav_fixed = enforce_fixed_length(wav, SAMPLE_RATE, CLIP_SECONDS)

    # Exact same MFCC call style as batch_mfcc.py
    mfcc = librosa.feature.mfcc(
        y=wav_fixed,
        sr=SAMPLE_RATE,
        n_mfcc=N_MFCC
    ).astype(np.float32)

    return wav_native, sr_native, wav, wav_fixed, mfcc


def preprocess_mfcc_for_model(mfcc: np.ndarray):
    mfcc_before = mfcc.copy()

    frames = mfcc.shape[1]
    if frames < TARGET_FRAMES:
        mfcc = np.pad(mfcc, ((0, 0), (0, TARGET_FRAMES - frames)), mode="constant")
    elif frames > TARGET_FRAMES:
        mfcc = mfcc[:, :TARGET_FRAMES]

    mean = float(mfcc.mean())
    std = float(mfcc.std() + 1e-8)
    mfcc_norm = (mfcc - mean) / std

    x = np.expand_dims(mfcc_norm, axis=(0, -1)).astype(np.float32)
    return mfcc_before, mfcc, mfcc_norm, x


def run_tflite(wav_path_str: str):
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)

    wav_path = Path(wav_path_str)
    if not wav_path.is_absolute():
        wav_path = (Path.cwd() / wav_path).resolve()

    labels = load_labels(LABELS_PATH)

    interpreter = tf.lite.Interpreter(model_path=str(MODEL_PATH))
    interpreter.allocate_tensors()

    input_d = interpreter.get_input_details()[0]
    output_d = interpreter.get_output_details()[0]

    in_scale, in_zp = input_d["quantization"]
    out_scale, out_zp = output_d["quantization"]

    print("Model path:", MODEL_PATH)
    print("Labels path:", LABELS_PATH)
    print("Input details:", input_d)
    print("Output details:", output_d)
    print("Input quantization:", in_scale, in_zp)
    print("Output quantization:", out_scale, out_zp)

    wav_native, sr_native, wav_resampled, wav_fixed, mfcc = extract_mfcc_from_wav(wav_path)

    print("\n--- WAV DEBUG ---")
    print("Input WAV path:", wav_path)
    print("Original sample rate:", sr_native)
    print("Original shape:", np.shape(wav_native))
    print("Resampled shape:", wav_resampled.shape)
    print("Fixed-length shape:", wav_fixed.shape)
    print("Expected fixed samples:", int(SAMPLE_RATE * CLIP_SECONDS))
    print("WAV min/max:", float(np.min(wav_fixed)), float(np.max(wav_fixed)))
    print("WAV mean:", float(np.mean(wav_fixed)))
    print("WAV std:", float(np.std(wav_fixed)))

    mfcc_before, mfcc_padded, mfcc_norm, x = preprocess_mfcc_for_model(mfcc)

    print("\n--- MFCC DEBUG ---")
    print("Raw MFCC shape:", mfcc_before.shape)
    print("Padded/trimmed MFCC shape:", mfcc_padded.shape)
    print("Normalized MFCC shape:", mfcc_norm.shape)
    print("Normalized MFCC min/max:", float(np.min(mfcc_norm)), float(np.max(mfcc_norm)))
    print("Normalized MFCC mean:", float(np.mean(mfcc_norm)))
    print("Normalized MFCC std:", float(np.std(mfcc_norm)))
    print("Model input float shape:", x.shape)

    q = np.round(x / in_scale + in_zp)
    q = np.clip(q, -128, 127).astype(np.int8)

    print("\n--- QUANT DEBUG ---")
    print("Quantized input min/max:", int(q.min()), int(q.max()))
    print("Quantized input dtype:", q.dtype)

    stem = wav_path.stem
    save_debug_waveform_plot(wav_fixed, DEBUG_DIR / f"{stem}_waveform.png")
    save_debug_mfcc_plot(mfcc_before, DEBUG_DIR / f"{stem}_mfcc_raw.png")
    save_debug_mfcc_plot(mfcc_padded, DEBUG_DIR / f"{stem}_mfcc_padded.png")
    save_debug_mfcc_plot(mfcc_norm, DEBUG_DIR / f"{stem}_mfcc_norm.png")

    np.save(DEBUG_DIR / f"{stem}_mfcc_raw.npy", mfcc_before)
    np.save(DEBUG_DIR / f"{stem}_mfcc_padded.npy", mfcc_padded)
    np.save(DEBUG_DIR / f"{stem}_mfcc_norm.npy", mfcc_norm)

    interpreter.set_tensor(input_d["index"], q)
    interpreter.invoke()

    y_q = interpreter.get_tensor(output_d["index"])
    y = (y_q.astype(np.float32) - out_zp) * out_scale

    pred_id = int(np.argmax(y[0]))
    pred_label = labels[pred_id] if pred_id < len(labels) else f"class_{pred_id}"

    top_ids = np.argsort(y[0])[::-1][:5]

    print("\nPrediction for:", wav_path)
    print("Predicted class:", pred_label, f"(index {pred_id})")
    print("\nTop 5:")
    for i in top_ids:
        label = labels[int(i)] if int(i) < len(labels) else f"class_{i}"
        print(f"  {int(i):2d}  {label:15s}  score={float(y[0][i]):.6f}")

    print("\nDebug files saved in:", DEBUG_DIR)


if __name__ == "__main__":
    wav_path = input("Enter WAV path: ").strip().strip('"')
    run_tflite(wav_path)