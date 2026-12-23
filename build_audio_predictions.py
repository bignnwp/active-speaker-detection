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
from sklearn.metrics import f1_score

root = Path("data/asd/dev")
wav_dir = root / "input" / "clips"

SR = 16000
WINDOW = int(SR * 0.2)
FRAME_LEN = int(SR * 0.025)
HOP = int(SR * 0.010)
N_FFT = 512
N_MELS = 26
N_MFCC = 13

def hz_to_mel(hz):
    return 2595.0 * np.log10(1.0 + hz / 700.0)

def mel_to_hz(mel):
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

def make_mel_filterbank():
    points = np.linspace(
        hz_to_mel(0), hz_to_mel(SR / 2), N_MELS + 2
    )
    bins = np.floor(
        (N_FFT + 1) * mel_to_hz(points) / SR
    ).astype(int)

    filters = np.zeros((N_MELS, N_FFT // 2 + 1))

    for m in range(1, N_MELS + 1):
        left, center, right = bins[m - 1:m + 2]

        for k in range(left, center):
            if center > left and k < filters.shape[1]:
                filters[m - 1, k] = (k - left) / (center - left)

        for k in range(center, right):
            if right > center and k < filters.shape[1]:
                filters[m - 1, k] = (right - k) / (right - center)

    return filters

def calculate_delta(values):
    padded = np.pad(values, ((2, 2), (0, 0)), mode="edge")
    result = np.zeros_like(values)
    denominator = 2 * sum(i * i for i in range(1, 3))

    for i in range(1, 3):
        result += i * (
            padded[2 + i:2 + i + len(values)]
            - padded[2 - i:2 - i + len(values)]
        )

    return result / denominator

def extract_features(segment, filters):
    if len(segment) < FRAME_LEN:
        segment = np.pad(segment, (0, FRAME_LEN - len(segment)))

    starts = range(0, len(segment) - FRAME_LEN + 1, HOP)

    frames = np.array([
        segment[s:s + FRAME_LEN] for s in starts
    ])

    frames *= np.hamming(FRAME_LEN)[None, :]
    spectrum = np.abs(np.fft.rfft(frames, n=N_FFT)) ** 2
    mel_energy = spectrum @ filters.T
    log_mel = np.log(np.maximum(mel_energy, 1e-10))

    mfcc = dct(
        log_mel, type=2, axis=1, norm="ortho"
    )[:, :N_MFCC]

    delta = calculate_delta(mfcc)
    delta2 = calculate_delta(delta)

    features = []
    for matrix in (mfcc, delta, delta2):
        features.extend(np.mean(matrix, axis=0))
        features.extend(np.std(matrix, axis=0))

    return np.asarray(features, dtype=np.float32)

# Читаем исходную разметку
with open(root / "faces.csv", encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

by_clip = defaultdict(list)
for idx, row in enumerate(rows):
    by_clip[row["clip_id"]].append((idx, row))

# Точное повторение разбиения seed=42
clip_ids = sorted(by_clip)
rng = np.random.default_rng(42)
rng.shuffle(clip_ids)

split = int(len(clip_ids) * 0.8)
train_ids = set(clip_ids[:split])
test_ids = set(clip_ids[split:])

filters = make_mel_filterbank()
records = []

for clip_num, (clip_id, observations) in enumerate(by_clip.items(), 1):
    path = wav_dir / f"{clip_id}.wav"

    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        audio = np.frombuffer(
            wf.readframes(wf.getnframes()),
            dtype=np.int16
        ).astype(np.float32) / 32768.0

    if sr != SR:
        raise ValueError(f"Unexpected sample rate: {clip_id}, {sr}")

    sos = butter(
        4, [300, 3400],
        btype="bandpass",
        fs=sr,
        output="sos"
    )
    band_audio = sosfiltfilt(sos, audio)

    for idx, row in observations:
        start = int(float(row["t_s"]) * sr)
        end = min(start + WINDOW, len(audio))

        if end - start < FRAME_LEN:
            continue

        raw_segment = audio[start:end]
        band_segment = band_audio[start:end]

        band_rms = float(np.sqrt(np.mean(band_segment ** 2)))
        dynamic = extract_features(raw_segment, filters)

        features = np.concatenate([
            np.array([band_rms], dtype=np.float32),
            dynamic
        ])

        records.append((
            idx,
            clip_id,
            row["face_id"],
            float(row["t_s"]),
            features,
            int(row["speaking"])
        ))

    print(f"Processed {clip_num}/{len(by_clip)}: {clip_id}")

train = [r for r in records if r[1] in train_ids]
test = [r for r in records if r[1] in test_ids]

X_train = np.stack([r[4] for r in train])
y_train = np.array([r[5] for r in train])

X_test = np.stack([r[4] for r in test])
y_test = np.array([r[5] for r in test])

print("\nTrain clips:", len(train_ids))
print("Test clips:", len(test_ids))
print("Train observations:", len(train))
print("Test observations:", len(test))
print("Feature count:", X_train.shape[1])

model = make_pipeline(
    StandardScaler(),
    LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        random_state=42
    )
)

print("\nTraining audio model...")
model.fit(X_train, y_train)

train_probs = model.predict_proba(X_train)[:, 1]
test_probs = model.predict_proba(X_test)[:, 1]

# Подбор порога только на обучающей выборке
thresholds = np.unique(
    np.quantile(train_probs, np.linspace(0, 1, 201))
)

best_f1 = -1
best_threshold = 0.5

for threshold in thresholds:
    score = f1_score(
        y_train,
        (train_probs >= threshold).astype(int),
        zero_division=0
    )
    if score > best_f1:
        best_f1 = score
        best_threshold = float(threshold)

pred = (test_probs >= best_threshold).astype(int)
test_f1 = f1_score(y_test, pred, zero_division=0)

print("\nAUDIO MODEL TEST RESULTS")
print("Threshold:", round(best_threshold, 4))
print("Train F1:", round(best_f1, 4))
print("Test F1:", round(test_f1, 4))

# Сохраняем ключи для точного сопоставления с видео
np.savez_compressed(
    root / "audio_predictions.npz",
    source_row=np.array([r[0] for r in test]),
    clip_id=np.array([r[1] for r in test]),
    face_id=np.array([r[2] for r in test]),
    t_s=np.array([r[3] for r in test]),
    y=y_test,
    probability=test_probs,
    prediction=pred,
    threshold=best_threshold
)

print("\nSaved:", root / "audio_predictions.npz")

# Дополнительно сохраняем вероятности на обучающих клипах для fusion
np.savez_compressed(
    root / "audio_train_predictions.npz",
    source_row=np.array([r[0] for r in train]),
    clip_id=np.array([r[1] for r in train]),
    face_id=np.array([r[2] for r in train]),
    t_s=np.array([r[3] for r in train]),
    y=y_train,
    probability=train_probs
)

print("Saved:", root / "audio_train_predictions.npz")
