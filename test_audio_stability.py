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
from sklearn.metrics import precision_recall_fscore_support

root = Path("data/asd/dev")
wav_dir = root / "input" / "clips"

SR = 16000
WINDOW = int(SR * 0.2)
FRAME_LEN = int(SR * 0.025)
HOP = int(SR * 0.010)
N_FFT = 512
N_MELS = 26
N_MFCC = 13

SEEDS = [42, 7, 21, 100, 2025]


def hz_to_mel(hz):
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def mel_to_hz(mel):
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def make_mel_filterbank():
    points = np.linspace(
        hz_to_mel(0), hz_to_mel(SR / 2), N_MELS + 2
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

    for matrix in (mfcc, delta, delta2):
        features.extend(np.mean(matrix, axis=0))
        features.extend(np.std(matrix, axis=0))

    return np.asarray(features, dtype=np.float32)


def get_metrics(y_true, pred):
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, pred,
        average="binary",
        zero_division=0
    )
    return p, r, f1


def choose_threshold(y_true, probabilities):
    thresholds = np.unique(
        np.quantile(probabilities, np.linspace(0, 1, 201))
    )

    best_f1 = -1
    best_threshold = 0.5

    for threshold in thresholds:
        pred = (probabilities >= threshold).astype(int)
        f1 = get_metrics(y_true, pred)[2]

        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold

    return best_threshold


# ---------- Load labels ----------

with open(root / "faces.csv", encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

by_clip = defaultdict(list)

for r in rows:
    by_clip[r["clip_id"]].append(r)

clip_ids = sorted(by_clip)
filters = make_mel_filterbank()

# ---------- Extract features once ----------

data = []

for clip_index, (clip_id, observations) in enumerate(by_clip.items(), 1):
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

        band_segment = band_audio[start:end]
        band_rms = float(np.sqrt(np.mean(band_segment ** 2)))

        dynamic = extract_features(
            audio[start:end], filters
        )

        data.append((
            clip_id,
            band_rms,
            *dynamic.tolist(),
            int(r["speaking"])
        ))

    if clip_index % 20 == 0:
        print(f"Processed clips: {clip_index}/{len(by_clip)}")

X = np.asarray([x[1:-1] for x in data], dtype=np.float32)
y = np.asarray([x[-1] for x in data], dtype=int)
row_clip_ids = np.asarray([x[0] for x in data])

print("\nFeature extraction complete.")
print("Total clips:", len(clip_ids))
print("Total observations:", len(data))


# ---------- Repeated holdout evaluation ----------

results_rms = []
results_full = []

for seed in SEEDS:
    rng = np.random.default_rng(seed)
    shuffled = clip_ids.copy()
    rng.shuffle(shuffled)

    split = int(len(shuffled) * 0.8)
    train_ids = set(shuffled[:split])
    test_ids = set(shuffled[split:])

    train_mask = np.isin(row_clip_ids, list(train_ids))
    test_mask = np.isin(row_clip_ids, list(test_ids))

    X_train, X_test = X[train_mask], X[test_mask]
    y_train, y_test = y[train_mask], y[test_mask]

    # 1. BAND RMS threshold baseline
    rms_train = X_train[:, 0]
    rms_test = X_test[:, 0]

    rms_threshold = choose_threshold(
        y_train,
        rms_train
    )

    rms_pred = (rms_test >= rms_threshold).astype(int)
    rms_metrics = get_metrics(y_test, rms_pred)
    results_rms.append(rms_metrics)

    # 2. BAND RMS + MFCC + Delta + Delta-Delta
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=42
        )
    )

    model.fit(X_train, y_train)

    train_prob = model.predict_proba(X_train)[:, 1]
    test_prob = model.predict_proba(X_test)[:, 1]

    threshold = choose_threshold(y_train, train_prob)

    full_pred = (test_prob >= threshold).astype(int)
    full_metrics = get_metrics(y_test, full_pred)
    results_full.append(full_metrics)

    print(f"\n========== SEED {seed} ==========")
    print(
        f"Train clips: {len(train_ids)}, "
        f"Test clips: {len(test_ids)}"
    )
    print(
        f"RMS:  P={rms_metrics[0]:.4f} "
        f"R={rms_metrics[1]:.4f} "
        f"F1={rms_metrics[2]:.4f}"
    )
    print(f"RMS threshold: {rms_threshold:.6f}")

    print(
        f"FULL: P={full_metrics[0]:.4f} "
        f"R={full_metrics[1]:.4f} "
        f"F1={full_metrics[2]:.4f}"
    )
    print(f"FULL threshold: {threshold:.4f}")


# ---------- Summary ----------

def print_summary(name, results):
    arr = np.asarray(results)

    print(f"\n===== {name} SUMMARY =====")

    for i, metric in enumerate(["Precision", "Recall", "F1"]):
        print(
            f"{metric}: "
            f"{arr[:, i].mean():.4f} "
            f"+/- {arr[:, i].std(ddof=1):.4f}"
        )

    print("F1 individual:", np.round(arr[:, 2], 4).tolist())


print_summary("BAND RMS", results_rms)
print_summary("BAND RMS + ALL MFCC", results_full)
