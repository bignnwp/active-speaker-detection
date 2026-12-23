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
        hz_to_mel(0),
        hz_to_mel(SR / 2),
        N_MELS + 2
    )
    hz_points = mel_to_hz(points)
    bins = np.floor((N_FFT + 1) * hz_points / SR).astype(int)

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
    # Regression delta with a 5-frame context on each side.
    # values shape: frames x coefficients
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
        segment = np.pad(
            segment, (0, FRAME_LEN - len(segment))
        )

    starts = range(0, len(segment) - FRAME_LEN + 1, HOP)

    frames = np.array([
        segment[s:s + FRAME_LEN] for s in starts
    ])

    frames *= np.hamming(FRAME_LEN)[None, :]

    spectrum = np.abs(
        np.fft.rfft(frames, n=N_FFT)
    ) ** 2

    mel_energy = spectrum @ filters.T
    log_mel = np.log(np.maximum(mel_energy, 1e-10))

    mfcc = dct(
        log_mel, type=2, axis=1, norm="ortho"
    )[:, :N_MFCC]

    delta = calculate_delta(mfcc)
    delta2 = calculate_delta(delta)

    features = []

    # For MFCC, Delta and Delta-Delta:
    # mean and standard deviation across frames.
    for matrix in (mfcc, delta, delta2):
        features.extend(np.mean(matrix, axis=0))
        features.extend(np.std(matrix, axis=0))

    return np.asarray(features, dtype=np.float32)


# ---------- Read labels ----------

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

filters = make_mel_filterbank()
data = []

# ---------- Extract features ----------

for clip_id, observations in by_clip.items():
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

    for r in observations:
        start = int(float(r["t_s"]) * sr)
        end = min(start + WINDOW, len(audio))

        if end - start < FRAME_LEN:
            continue

        raw_segment = audio[start:end]
        band_segment = band_audio[start:end]

        band_rms = float(
            np.sqrt(np.mean(band_segment ** 2))
        )

        dynamic_features = extract_features(
            raw_segment, filters
        )

        data.append((
            clip_id,
            band_rms,
            *dynamic_features.tolist(),
            int(r["speaking"])
        ))

train = [x for x in data if x[0] in train_ids]
test = [x for x in data if x[0] in test_ids]

X_train = np.asarray([x[1:-1] for x in train])
y_train = np.asarray([x[-1] for x in train])

X_test = np.asarray([x[1:-1] for x in test])
y_test = np.asarray([x[-1] for x in test])

# Column 0 = BAND RMS
# Columns 1:27 = static MFCC mean/std
# Columns 27:53 = Delta mean/std
# Columns 53:79 = Delta-Delta mean/std


def metrics(y_true, pred):
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, pred,
        average="binary",
        zero_division=0
    )
    tn, fp, fn, tp = confusion_matrix(
        y_true, pred, labels=[0, 1]
    ).ravel()

    return p, r, f1, tn, fp, fn, tp


def print_metrics(name, result):
    p, r, f1, tn, fp, fn, tp = result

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


def evaluate_model(name, train_x, test_x):
    model = make_model()
    model.fit(train_x, y_train)

    # Standard threshold 0.5
    probabilities_train = model.predict_proba(train_x)[:, 1]
    probabilities_test = model.predict_proba(test_x)[:, 1]

    standard = metrics(
        y_test,
        (probabilities_test >= 0.5).astype(int)
    )
    print_metrics(name + " (threshold 0.5)", standard)

    # Tune threshold on training data only
    thresholds = np.unique(
        np.quantile(
            probabilities_train,
            np.linspace(0, 1, 201)
        )
    )

    best_f1 = -1
    best_threshold = 0.5

    for threshold in thresholds:
        pred = (probabilities_train >= threshold).astype(int)
        score = metrics(y_train, pred)[2]

        if score > best_f1:
            best_f1 = score
            best_threshold = threshold

    tuned = metrics(
        y_test,
        (probabilities_test >= best_threshold).astype(int)
    )

    print(f"Train-selected threshold: {best_threshold:.4f}")
    print_metrics(name + " (threshold tuned on train)", tuned)


print("Train clips:", len(train_ids))
print("Test clips:", len(test_ids))
print("Train observations:", len(train))
print("Test observations:", len(test))
print("Dynamic feature count:", X_train.shape[1] - 1)

# ---------- BAND RMS baseline ----------

rms_train = X_train[:, 0]
rms_test = X_test[:, 0]

thresholds = np.unique(
    np.quantile(rms_train, np.linspace(0, 1, 201))
)

best_f1 = -1
best_threshold = 0.0

for threshold in thresholds:
    pred = (rms_train >= threshold).astype(int)
    score = metrics(y_train, pred)[2]

    if score > best_f1:
        best_f1 = score
        best_threshold = threshold

rms_result = metrics(
    y_test,
    (rms_test >= best_threshold).astype(int)
)

print("\nRMS threshold:", round(best_threshold, 6))
print_metrics("BAND RMS baseline", rms_result)

# ---------- Experiments ----------

# Static MFCC statistics
evaluate_model(
    "Static MFCC",
    X_train[:, 1:27],
    X_test[:, 1:27]
)

# Delta and Delta-Delta only
evaluate_model(
    "Delta + Delta-Delta",
    X_train[:, 27:79],
    X_test[:, 27:79]
)

# Static + dynamic MFCC
evaluate_model(
    "MFCC + Delta + Delta-Delta",
    X_train[:, 1:79],
    X_test[:, 1:79]
)

# BAND RMS + all MFCC features
evaluate_model(
    "BAND RMS + MFCC + Delta + Delta-Delta",
    X_train,
    X_test
)
