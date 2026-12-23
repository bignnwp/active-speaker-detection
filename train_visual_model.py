import numpy as np
from pathlib import Path
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix

root = Path("data/asd/dev")
data = np.load(root / "visual_dataset.npz")

X = data["X"]
y = data["y"]
clip_ids = data["clip_id"]

unique_clips = sorted(set(clip_ids))
rng = np.random.default_rng(42)
rng.shuffle(unique_clips)

split = int(len(unique_clips) * 0.8)
train_clips = set(unique_clips[:split])
test_clips = set(unique_clips[split:])

train_mask = np.array([c in train_clips for c in clip_ids])
test_mask = np.array([c in test_clips for c in clip_ids])

X_train, y_train = X[train_mask], y[train_mask]
X_test, y_test = X[test_mask], y[test_mask]

print("Train clips:", len(train_clips))
print("Test clips:", len(test_clips))
print("Train observations:", len(y_train))
print("Test observations:", len(y_test))

model = make_pipeline(
    StandardScaler(),
    LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        solver="liblinear",
        random_state=42
    )
)

print("\nTraining visual model...")
model.fit(X_train, y_train)

train_probs = model.predict_proba(X_train)[:, 1]
test_probs = model.predict_proba(X_test)[:, 1]

thresholds = np.linspace(0.1, 0.9, 161)
best_threshold = 0.5
best_f1 = -1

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

precision = precision_score(y_test, pred, zero_division=0)
recall = recall_score(y_test, pred, zero_division=0)
f1 = f1_score(y_test, pred, zero_division=0)
tn, fp, fn, tp = confusion_matrix(
    y_test, pred, labels=[0, 1]
).ravel()

print("\nVISUAL MODEL TEST RESULTS")
print("Threshold:", round(best_threshold, 4))
print("Train F1:", round(best_f1, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1:", round(f1, 4))
print("TN:", tn, "FP:", fp, "FN:", fn, "TP:", tp)

np.savez_compressed(
    root / "visual_predictions.npz",
    train_clip_id=clip_ids[train_mask],
    train_face_id=data["face_id"][train_mask],
    train_t_s=data["t_s"][train_mask],
    train_y=y_train,
    train_probability=train_probs,
    clip_id=clip_ids[test_mask],
    face_id=data["face_id"][test_mask],
    t_s=data["t_s"][test_mask],
    y=y_test,
    probability=test_probs,
    prediction=pred,
    threshold=best_threshold
)

print("\nSaved train and test probabilities.")
