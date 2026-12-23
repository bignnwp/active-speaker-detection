from pathlib import Path
import numpy as np

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    precision_score, recall_score, f1_score, confusion_matrix
)

root = Path("data/asd/dev")

audio_train = np.load(root / "audio_train_predictions.npz")
audio_test = np.load(root / "audio_predictions.npz")
visual = np.load(root / "visual_predictions.npz")

def make_keys(clips, faces, times):
    return [
        (str(c), str(f), round(float(t), 6))
        for c, f, t in zip(clips, faces, times)
    ]

# Обучающая выборка
ak_train = make_keys(
    audio_train["clip_id"], audio_train["face_id"], audio_train["t_s"]
)
vk_train = make_keys(
    visual["train_clip_id"], visual["train_face_id"], visual["train_t_s"]
)

am_train = {k: i for i, k in enumerate(ak_train)}
vm_train = {k: i for i, k in enumerate(vk_train)}

assert len(am_train) == len(ak_train), "Duplicate audio train keys"
assert len(vm_train) == len(vk_train), "Duplicate visual train keys"
assert set(am_train) == set(vm_train), "Train observations do not match"

train_keys = sorted(am_train)
ai = [am_train[k] for k in train_keys]
vi = [vm_train[k] for k in train_keys]

y_train = audio_train["y"][ai]
assert np.array_equal(y_train, visual["train_y"][vi]), "Train labels differ"

X_train = np.column_stack([
    audio_train["probability"][ai],
    visual["train_probability"][vi]
])

# Тестовая выборка
ak_test = make_keys(
    audio_test["clip_id"], audio_test["face_id"], audio_test["t_s"]
)
vk_test = make_keys(
    visual["clip_id"], visual["face_id"], visual["t_s"]
)

am_test = {k: i for i, k in enumerate(ak_test)}
vm_test = {k: i for i, k in enumerate(vk_test)}

assert len(am_test) == len(ak_test), "Duplicate audio test keys"
assert len(vm_test) == len(vk_test), "Duplicate visual test keys"
assert set(am_test) == set(vm_test), "Test observations do not match"

test_keys = sorted(am_test)
ati = [am_test[k] for k in test_keys]
vti = [vm_test[k] for k in test_keys]

y_test = audio_test["y"][ati]
assert np.array_equal(y_test, visual["y"][vti]), "Test labels differ"

X_test = np.column_stack([
    audio_test["probability"][ati],
    visual["probability"][vti]
])

print("Train observations:", len(y_train))
print("Test observations:", len(y_test))
print("Train/test alignment: PASSED")

# Обучаем fusion только на обучающей выборке
model = make_pipeline(
    StandardScaler(),
    LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        random_state=42
    )
)

model.fit(X_train, y_train)

train_probs = model.predict_proba(X_train)[:, 1]
test_probs = model.predict_proba(X_test)[:, 1]

# Подбираем порог только по обучающей выборке
thresholds = np.unique(np.quantile(train_probs, np.linspace(0, 1, 201)))
best_threshold = 0.5
best_f1 = -1

for threshold in thresholds:
    pred = (train_probs >= threshold).astype(int)
    score = f1_score(y_train, pred, zero_division=0)
    if score > best_f1:
        best_f1 = score
        best_threshold = float(threshold)

def report(name, y, probs, threshold):
    pred = (probs >= threshold).astype(int)
    p = precision_score(y, pred, zero_division=0)
    r = recall_score(y, pred, zero_division=0)
    f = f1_score(y, pred, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()

    print(f"\n{name}")
    print(f"Threshold: {threshold:.4f}")
    print(f"Precision: {p:.4f}")
    print(f"Recall:    {r:.4f}")
    print(f"F1:        {f:.4f}")
    print(f"TN={tn} FP={fp} FN={fn} TP={tp}")

report("AUDIO baseline", y_test, audio_test["probability"][ati],
       float(audio_test["threshold"]))
report("VISUAL baseline", y_test, visual["probability"][vti],
       float(visual["threshold"]))
report("FUSION tuned", y_test, test_probs, best_threshold)

np.savez_compressed(
    root / "fusion_predictions.npz",
    clip_id=np.array([k[0] for k in test_keys]),
    face_id=np.array([k[1] for k in test_keys]),
    t_s=np.array([k[2] for k in test_keys]),
    y=y_test,
    probability=test_probs,
    prediction=(test_probs >= best_threshold).astype(int),
    threshold=best_threshold
)

print("\nSaved:", root / "fusion_predictions.npz")
