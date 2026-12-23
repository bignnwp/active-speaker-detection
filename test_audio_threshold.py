import csv
import wave
import numpy as np
from pathlib import Path
from collections import defaultdict
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix

root = Path("data/asd/dev")
wav_dir = root / "input" / "clips"

with open(root / "faces.csv", encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

by_clip = defaultdict(list)
for r in rows:
    by_clip[r["clip_id"]].append(r)

# Разделяем именно клипы, а не отдельные наблюдения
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

    window = int(sr * 0.2)

    for r in observations:
        t = float(r["t_s"])
        start = int(t * sr)
        segment = audio[start:start + window]

        if len(segment) == 0:
            continue

        rms = float(np.sqrt(np.mean(segment ** 2)))
        label = int(r["speaking"])
        data.append((clip_id, rms, label))

train = [(x, y) for cid, x, y in data if cid in train_ids]
test = [(x, y) for cid, x, y in data if cid in test_ids]

X_train = np.array([x for x, y in train])
y_train = np.array([y for x, y in train])
X_test = np.array([x for x, y in test])
y_test = np.array([y for x, y in test])

# Подбираем порог только на обучающих клипах
thresholds = np.unique(np.quantile(X_train, np.linspace(0, 1, 201)))

best = None
for threshold in thresholds:
    pred = (X_train >= threshold).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(
        y_train, pred, average="binary", zero_division=0
    )
    if best is None or f1 > best[0]:
        best = (f1, threshold, p, r)

best_f1, threshold, train_p, train_r = best

# Проверяем выбранный порог на ранее не виденных клипах
pred_test = (X_test >= threshold).astype(int)
p, r, f1, _ = precision_recall_fscore_support(
    y_test, pred_test, average="binary", zero_division=0
)

tn, fp, fn, tp = confusion_matrix(
    y_test, pred_test, labels=[0, 1]
).ravel()

print("Train clips:", len(train_ids))
print("Test clips:", len(test_ids))
print("Train observations:", len(train))
print("Test observations:", len(test))
print(f"\nSelected RMS threshold: {threshold:.6f}")
print(f"Train F1: {best_f1:.4f}")
print("\n=== TEST RESULTS ===")
print(f"Precision: {p:.4f}")
print(f"Recall:    {r:.4f}")
print(f"F1:        {f1:.4f}")
print(f"TN={tn}, FP={fp}, FN={fn}, TP={tp}")
