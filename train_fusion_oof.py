import csv
import wave
from pathlib import Path
from collections import defaultdict

import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.fft import dct

from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    precision_score, recall_score, f1_score, confusion_matrix
)

root = Path("data/asd/dev")
wav_dir = root / "input" / "clips"

SR = 16000
WINDOW = int(SR * 0.2)
FRAME_LEN = int(SR * 0.025)
HOP = int(SR * 0.010)
N_FFT = 512
N_MELS = 26
N_MFCC = 13
N_FOLDS = 5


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


def make_model(visual=False):
    kwargs = dict(
        class_weight="balanced",
        max_iter=2000,
        random_state=42
    )
    if visual:
        kwargs["solver"] = "liblinear"

    return make_pipeline(
        StandardScaler(),
        LogisticRegression(**kwargs)
    )


def make_keys(clips, faces, times):
    return [
        (str(c), str(f), round(float(t), 6))
        for c, f, t in zip(clips, faces, times)
    ]


def report(name, y, probs, threshold):
    pred = (probs >= threshold).astype(int)
    p = precision_score(y, pred, zero_division=0)
    r = recall_score(y, pred, zero_division=0)
    f = f1_score(y, pred, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0, 1]
    ).ravel()

    print(f"\n{name}")
    print(f"Threshold: {threshold:.4f}")
    print(f"Precision: {p:.4f}")
    print(f"Recall:    {r:.4f}")
    print(f"F1:        {f:.4f}")
    print(f"TN={tn} FP={fp} FN={fn} TP={tp}")


# --------------------------------------------------
# 1. Повторяем исходное разбиение клипов
# --------------------------------------------------

with open(root / "faces.csv", encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

by_clip = defaultdict(list)
for idx, row in enumerate(rows):
    by_clip[row["clip_id"]].append((idx, row))

clip_ids = sorted(by_clip)
rng = np.random.default_rng(42)
rng.shuffle(clip_ids)

split = int(len(clip_ids) * 0.8)
train_ids = set(clip_ids[:split])
test_ids = set(clip_ids[split:])

print("Train clips:", len(train_ids))
print("Test clips:", len(test_ids))


# --------------------------------------------------
# 2. Извлекаем аудиопризнаки
# --------------------------------------------------

filters = make_mel_filterbank()
audio_records = []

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

        audio_records.append((
            idx,
            clip_id,
            row["face_id"],
            float(row["t_s"]),
            features,
            int(row["speaking"])
        ))

    print(f"Audio processed {clip_num}/{len(by_clip)}: {clip_id}")


# --------------------------------------------------
# 3. Загружаем визуальные признаки и сопоставляем
# --------------------------------------------------

visual_data = np.load(root / "visual_dataset.npz")

visual_keys = make_keys(
    visual_data["clip_id"],
    visual_data["face_id"],
    visual_data["t_s"]
)

visual_map = {k: i for i, k in enumerate(visual_keys)}

audio_keys = make_keys(
    [r[1] for r in audio_records],
    [r[2] for r in audio_records],
    [r[3] for r in audio_records]
)

audio_map = {k: i for i, k in enumerate(audio_keys)}

if len(audio_map) != len(audio_keys):
    raise ValueError("Duplicate audio observation keys")

if len(visual_map) != len(visual_keys):
    raise ValueError("Duplicate visual observation keys")

if set(audio_map) != set(visual_map):
    raise ValueError(
        f"Audio/visual observations differ: "
        f"audio-only={len(set(audio_map)-set(visual_map))}, "
        f"visual-only={len(set(visual_map)-set(audio_map))}"
    )

all_keys = sorted(audio_map)

ai = [audio_map[k] for k in all_keys]
vi = [visual_map[k] for k in all_keys]

A = np.stack([audio_records[i][4] for i in ai])
V = visual_data["X"][vi]
y = np.array([audio_records[i][5] for i in ai])
groups = np.array([k[0] for k in all_keys])

visual_y = visual_data["y"][vi]
if not np.array_equal(y, visual_y):
    raise ValueError("Audio/visual labels differ")

train_mask = np.array([g in train_ids for g in groups])
test_mask = np.array([g in test_ids for g in groups])

A_train, A_test = A[train_mask], A[test_mask]
V_train, V_test = V[train_mask], V[test_mask]
y_train, y_test = y[train_mask], y[test_mask]
groups_train = groups[train_mask]

test_keys = [k for k, m in zip(all_keys, test_mask) if m]

print("\nAligned observations:", len(all_keys))
print("Train observations:", len(y_train))
print("Test observations:", len(y_test))
print("Audio features:", A.shape[1])
print("Visual features:", V.shape[1])


# --------------------------------------------------
# 4. Получаем OOF-вероятности базовых моделей
# --------------------------------------------------

oof_audio = np.zeros(len(y_train), dtype=np.float64)
oof_visual = np.zeros(len(y_train), dtype=np.float64)

gkf = GroupKFold(n_splits=N_FOLDS)

for fold, (fit_idx, val_idx) in enumerate(
    gkf.split(A_train, y_train, groups_train), 1
):
    print(f"\nOOF fold {fold}/{N_FOLDS}")
    print(
        "Fit clips:", len(set(groups_train[fit_idx])),
        "Validation clips:", len(set(groups_train[val_idx]))
    )

    audio_model = make_model()
    visual_model = make_model(visual=True)

    audio_model.fit(A_train[fit_idx], y_train[fit_idx])
    visual_model.fit(V_train[fit_idx], y_train[fit_idx])

    oof_audio[val_idx] = audio_model.predict_proba(
        A_train[val_idx]
    )[:, 1]

    oof_visual[val_idx] = visual_model.predict_proba(
        V_train[val_idx]
    )[:, 1]

print("\nOOF predictions completed.")


# --------------------------------------------------
# 5. Обучаем базовые модели на всех train-клипах
#    и получаем вероятности на test
# --------------------------------------------------

audio_full = make_model()
visual_full = make_model(visual=True)

audio_full.fit(A_train, y_train)
visual_full.fit(V_train, y_train)

test_audio_probs = audio_full.predict_proba(A_test)[:, 1]
test_visual_probs = visual_full.predict_proba(V_test)[:, 1]


# --------------------------------------------------
# 6. Обучаем fusion на OOF-вероятностях
# --------------------------------------------------

X_oof = np.column_stack([oof_audio, oof_visual])
X_test_fusion = np.column_stack([
    test_audio_probs, test_visual_probs
])

fusion = make_model()
fusion.fit(X_oof, y_train)

oof_fusion_probs = fusion.predict_proba(X_oof)[:, 1]
test_fusion_probs = fusion.predict_proba(X_test_fusion)[:, 1]


# --------------------------------------------------
# 7. Порог выбирается только по OOF train
# --------------------------------------------------

thresholds = np.unique(
    np.quantile(oof_fusion_probs, np.linspace(0, 1, 201))
)

best_threshold = 0.5
best_f1 = -1

for threshold in thresholds:
    score = f1_score(
        y_train,
        (oof_fusion_probs >= threshold).astype(int),
        zero_division=0
    )

    if score > best_f1:
        best_f1 = score
        best_threshold = float(threshold)


# --------------------------------------------------
# 8. Сравнение на отложенных test-клипах
# --------------------------------------------------

report("AUDIO OOF-REFIT BASELINE", y_test, test_audio_probs, 0.468)
report("VISUAL OOF-REFIT BASELINE", y_test, test_visual_probs, 0.555)
report("FUSION OOF TEST", y_test, test_fusion_probs, best_threshold)


# --------------------------------------------------
# 9. Сохраняем результаты
# --------------------------------------------------

np.savez_compressed(
    root / "fusion_oof_predictions.npz",
    clip_id=np.array([k[0] for k in test_keys]),
    face_id=np.array([k[1] for k in test_keys]),
    t_s=np.array([k[2] for k in test_keys]),
    y=y_test,
    audio_probability=test_audio_probs,
    visual_probability=test_visual_probs,
    probability=test_fusion_probs,
    prediction=(test_fusion_probs >= best_threshold).astype(int),
    threshold=best_threshold,
    oof_audio_probability=oof_audio,
    oof_visual_probability=oof_visual,
    oof_fusion_probability=oof_fusion_probs,
    train_y=y_train
)

print("\nSaved:", root / "fusion_oof_predictions.npz")
print("OOF threshold:", round(best_threshold, 4))
print("OOF train F1:", round(best_f1, 4))
print("\nOOF FUSION EXPERIMENT COMPLETED")
