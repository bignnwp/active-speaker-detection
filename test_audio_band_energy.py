import csv
import wave
import numpy as np
from pathlib import Path
from collections import defaultdict
from scipy.signal import butter, sosfiltfilt
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix

root = Path("data/asd/dev")
wav_dir = root / "input" / "clips"

with open(root / "faces.csv", encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

by_clip = defaultdict(list)
for r in rows:
    by_clip[r["clip_id"]].append(r)

# Точно такое же разделение клипов, как в предыдущем эксперименте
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

        if end <= start:
            continue

        # Энергия после полосовой фильтрации
        segment = filtered[start:end]
        band_rms = float(np.sqrt(np.mean(segment ** 2)))

        # Обычная RMS — для контрольного сравнения
        raw_segment = audio[start:end]
        raw_rms = float(np.sqrt(np.mean(raw_segment ** 2)))

        label = int(r["speaking"])
        data.append((clip_id, raw_rms, band_rms, label))

train = [x for x in data if x[0] in train_ids]
test = [x for x in data if x[0] in test_ids]

def evaluate(feature_index, name):
    X_train = np.array([x[feature_index] for x in train])
    y_train = np.array([x[3] for x in train])
    X_test = np.array([x[feature_index] for x in test])
    y_test = np.array([x[3] for x in test])

    thresholds = np.unique(
        np.quantile(X_train, np.linspace(0, 1, 201))
    )

    best = None
    for threshold in thresholds:
        pred = (X_train >= threshold).astype(int)
        p, r, f1, _ = precision_recall_fscore_support(
            y_train, pred, average="binary", zero_division=0
        )
        if best is None or f1 > best[0]:
            best = (f1, threshold, p, r)

    _, threshold, train_p, train_r = best

    pred_test = (X_test >= threshold).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(
        y_test, pred_test, average="binary", zero_division=0
    )
    tn, fp, fn, tp = confusion_matrix(
        y_test, pred_test, labels=[0, 1]
    ).ravel()

    print(f"\n=== {name} ===")
    print(f"Threshold: {threshold:.6f}")
    print(f"Train F1:  {best[0]:.4f}")
    print(f"Precision: {p:.4f}")
    print(f"Recall:    {r:.4f}")
    print(f"F1:        {f1:.4f}")
    print(f"TN={tn}, FP={fp}, FN={fn}, TP={tp}")

print("Train clips:", len(train_ids))
print("Test clips:", len(test_ids))
print("Train observations:", len(train))
print("Test observations:", len(test))

evaluate(1, "RAW RMS")
evaluate(2, "BAND RMS 300-3400 Hz")
