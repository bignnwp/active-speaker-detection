import csv
import wave
import numpy as np
from pathlib import Path
from collections import defaultdict
from scipy.signal import butter, sosfiltfilt
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    precision_recall_fscore_support,
    confusion_matrix
)

root = Path("data/asd/dev")
wav_dir = root / "input" / "clips"

with open(root / "faces.csv", encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

by_clip = defaultdict(list)
for r in rows:
    by_clip[r["clip_id"]].append(r)

# Тот же split, что и в предыдущих экспериментах
clip_ids = sorted(by_clip)
rng = np.random.default_rng(42)
rng.shuffle(clip_ids)

split = int(len(clip_ids) * 0.8)
train_ids = set(clip_ids[:split])
test_ids = set(clip_ids[split:])

data = []

for clip_id, observations in by_clip.items():
    path = wav_dir / f"{clip_id}.wav"

    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        audio = np.frombuffer(
            wf.readframes(wf.getnframes()), dtype=np.int16
        ).astype(np.float32) / 32768.0

    # Полосовой фильтр 300–3400 Гц
    sos = butter(
        4, [300, 3400], btype="bandpass", fs=sr, output="sos"
    )
    filtered = sosfiltfilt(sos, audio)

    window = int(sr * 0.2)

    for r in observations:
        t = float(r["t_s"])
        start = int(t * sr)
        end = min(start + window, len(audio))

        if end - start < 2:
            continue

        segment = filtered[start:end]

        # Band RMS
        band_rms = float(np.sqrt(np.mean(segment ** 2)))

        # Zero-Crossing Rate
        signs = np.signbit(segment)
        zcr = float(np.mean(signs[1:] != signs[:-1]))

        label = int(r["speaking"])
        data.append((clip_id, band_rms, zcr, label))

train = [x for x in data if x[0] in train_ids]
test = [x for x in data if x[0] in test_ids]

X_train = np.array([[x[1], x[2]] for x in train])
y_train = np.array([x[3] for x in train])

X_test = np.array([[x[1], x[2]] for x in test])
y_test = np.array([x[3] for x in test])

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

# BAND RMS отдельно: подбираем порог только на train
thresholds = np.unique(
    np.quantile(X_train[:, 0], np.linspace(0, 1, 201))
)

best = None
for threshold in thresholds:
    pred = (X_train[:, 0] >= threshold).astype(int)
    _, _, f1, _ = precision_recall_fscore_support(
        y_train, pred, average="binary", zero_division=0
    )
    if best is None or f1 > best[0]:
        best = (f1, threshold)

band_pred = (X_test[:, 0] >= best[1]).astype(int)
p, r, f1, _ = precision_recall_fscore_support(
    y_test, band_pred, average="binary", zero_division=0
)
tn, fp, fn, tp = confusion_matrix(
    y_test, band_pred, labels=[0, 1]
).ravel()

print("Train clips:", len(train_ids))
print("Test clips:", len(test_ids))
print("Train observations:", len(train))
print("Test observations:", len(test))

print("\n=== BAND RMS threshold baseline ===")
print(f"Threshold: {best[1]:.6f}")
print(f"Precision: {p:.4f}")
print(f"Recall:    {r:.4f}")
print(f"F1:        {f1:.4f}")
print(f"TN={tn}, FP={fp}, FN={fn}, TP={tp}")

# ZCR отдельно
zcr_model = make_pipeline(
    StandardScaler(),
    LogisticRegression(class_weight="balanced", max_iter=1000)
)
report("ZCR only", zcr_model, X_train[:, 1:2], X_test[:, 1:2])

# BAND RMS + ZCR
combined_model = make_pipeline(
    StandardScaler(),
    LogisticRegression(class_weight="balanced", max_iter=1000)
)
report("BAND RMS + ZCR", combined_model, X_train, X_test)

print("\nFeature statistics:")
for name, values in [
    ("BAND RMS", X_train[:, 0]),
    ("ZCR", X_train[:, 1])
]:
    print(
        name,
        "median=", round(float(np.median(values)), 6),
        "p25=", round(float(np.percentile(values, 25)), 6),
        "p75=", round(float(np.percentile(values, 75)), 6)
    )
