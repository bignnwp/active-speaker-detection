import csv
import wave
import numpy as np

from pathlib import Path
from collections import defaultdict
from scipy.signal import butter, sosfiltfilt
from scipy.fft import dct
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix

root = Path("data/asd/dev")
wav_dir = root / "input" / "clips"

# ---------- MFCC extraction ----------

def hz_to_mel(hz):
    return 2595.0 * np.log10(1.0 + hz / 700.0)

def mel_to_hz(mel):
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

def make_mel_filterbank(sr, n_fft=512, n_mels=26):
    low_mel = hz_to_mel(0)
    high_mel = hz_to_mel(sr / 2)

    mel_points = np.linspace(low_mel, high_mel, n_mels + 2)
    hz_points = mel_to_hz(mel_points)
    bins = np.floor((n_fft + 1) * hz_points / sr).astype(int)

    filters = np.zeros((n_mels, n_fft // 2 + 1))

    for m in range(1, n_mels + 1):
        left = bins[m - 1]
        center = bins[m]
        right = bins[m + 1]

        for k in range(left, center):
            if center > left and k < filters.shape[1]:
                filters[m - 1, k] = (k - left) / (center - left)

        for k in range(center, right):
            if right > center and k < filters.shape[1]:
                filters[m - 1, k] = (right - k) / (right - center)

    return filters

def extract_mfcc(segment, sr, filters):
    # 25 ms frames, 10 ms hop
    frame_len = int(0.025 * sr)
    hop = int(0.010 * sr)
    n_fft = 512

    if len(segment) < frame_len:
        segment = np.pad(segment, (0, frame_len - len(segment)))

    starts = range(0, len(segment) - frame_len + 1, hop)
    frames = np.array([
        segment[s:s + frame_len] for s in starts
    ])

    frames = frames * np.hamming(frame_len)[None, :]

    spectrum = np.abs(np.fft.rfft(frames, n=n_fft)) ** 2
    mel_energy = spectrum @ filters.T
    log_mel = np.log(np.maximum(mel_energy, 1e-10))

    coefficients = dct(log_mel, type=2, axis=1, norm="ortho")[:, :13]

    # Mean of 13 coefficients across frames
    return np.mean(coefficients, axis=0)

# ---------- Load labels ----------

with open(root / "faces.csv", encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

by_clip = defaultdict(list)
for r in rows:
    by_clip[r["clip_id"]].append(r)

# Same deterministic split as previous experiments
clip_ids = sorted(by_clip)
rng = np.random.default_rng(42)
rng.shuffle(clip_ids)

split = int(len(clip_ids) * 0.8)
train_ids = set(clip_ids[:split])
test_ids = set(clip_ids[split:])

data = []
filters = make_mel_filterbank(16000)

# ---------- Extract features ----------

for clip_id, observations in by_clip.items():
    path = wav_dir / f"{clip_id}.wav"

    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        audio = np.frombuffer(
            wf.readframes(wf.getnframes()), dtype=np.int16
        ).astype(np.float32) / 32768.0

    if sr != 16000:
        raise ValueError(f"Unexpected sample rate {sr}: {clip_id}")

    sos = butter(
        4, [300, 3400], btype="bandpass", fs=sr, output="sos"
    )
    band_audio = sosfiltfilt(sos, audio)

    window = int(sr * 0.2)

    for r in observations:
        t = float(r["t_s"])
        start = int(t * sr)
        end = min(start + window, len(audio))

        if end - start < int(sr * 0.025):
            continue

        raw_segment = audio[start:end]
        band_segment = band_audio[start:end]

        band_rms = float(np.sqrt(np.mean(band_segment ** 2)))
        mfcc = extract_mfcc(raw_segment, sr, filters)

        data.append((
            clip_id,
            band_rms,
            *mfcc.tolist(),
            int(r["speaking"])
        ))

train = [x for x in data if x[0] in train_ids]
test = [x for x in data if x[0] in test_ids]

# Feature layout: clip_id, band_rms, mfcc_0...mfcc_12, label
X_train_all = np.array([x[1:-1] for x in train])
y_train = np.array([x[-1] for x in train])

X_test_all = np.array([x[1:-1] for x in test])
y_test = np.array([x[-1] for x in test])

def report(name, model, x_train, x_test):
    model.fit(x_train, y_train)
    pred = model.predict(x_test)

    p, r, f1, _ = precision_recall_fscore_support(
        y_test, pred, average="binary", zero_division=0
    )
    tn, fp, fn, tp = confusion_matrix(
        y_test, pred, labels=[0, 1]
    ).ravel()

    print(f"\n=== {name} ===")
    print(f"Precision: {p:.4f}")
    print(f"Recall:    {r:.4f}")
    print(f"F1:        {f1:.4f}")
    print(f"TN={tn}, FP={fp}, FN={fn}, TP={tp}")

def make_model():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=42
        )
    )

# BAND RMS threshold baseline: same method as earlier
rms_train = X_train_all[:, 0]
rms_test = X_test_all[:, 0]

thresholds = np.unique(
    np.quantile(rms_train, np.linspace(0, 1, 201))
)

best = None
for threshold in thresholds:
    pred = (rms_train >= threshold).astype(int)
    _, _, f1, _ = precision_recall_fscore_support(
        y_train, pred, average="binary", zero_division=0
    )
    if best is None or f1 > best[0]:
        best = (f1, threshold)

rms_pred = (rms_test >= best[1]).astype(int)
p, r, f1, _ = precision_recall_fscore_support(
    y_test, rms_pred, average="binary", zero_division=0
)
tn, fp, fn, tp = confusion_matrix(
    y_test, rms_pred, labels=[0, 1]
).ravel()

print("Train clips:", len(train_ids))
print("Test clips:", len(test_ids))
print("Train observations:", len(train))
print("Test observations:", len(test))
print("MFCC coefficients: 13")

print("\n=== BAND RMS threshold baseline ===")
print(f"Threshold: {best[1]:.6f}")
print(f"Precision: {p:.4f}")
print(f"Recall:    {r:.4f}")
print(f"F1:        {f1:.4f}")
print(f"TN={tn}, FP={fp}, FN={fn}, TP={tp}")

# MFCC only
report(
    "MFCC only",
    make_model(),
    X_train_all[:, 1:],
    X_test_all[:, 1:]
)

# BAND RMS + MFCC
report(
    "BAND RMS + MFCC",
    make_model(),
    X_train_all,
    X_test_all
)
