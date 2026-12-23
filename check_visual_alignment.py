import csv
import numpy as np
from pathlib import Path

root = Path("data/asd/dev")

with open(root / "faces.csv", encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

data = np.load(root / "visual_dataset.npz")

source = data["source_row"]
clip_ids = data["clip_id"]
face_ids = data["face_id"]
times = data["t_s"]
labels = data["y"]
X = data["X"]

expected_clip = np.array([rows[i]["clip_id"] for i in source])
expected_face = np.array([rows[i]["face_id"] for i in source])
expected_time = np.array([float(rows[i]["t_s"]) for i in source])
expected_labels = np.array([int(rows[i]["speaking"]) for i in source])

print("Feature matrix:", X.shape)
print("Source rows:", len(source))
print("Unique clips:", len(set(clip_ids)))
print("Unique face tracks:", len(set(zip(clip_ids, face_ids))))

print("\nAlignment checks:")
print("Source row indices unique:", len(set(source)) == len(source))
print("Clip IDs match:", np.array_equal(clip_ids, expected_clip))
print("Face IDs match:", np.array_equal(face_ids, expected_face))
print("Timestamps match:", np.allclose(times, expected_time))
print("Labels match:", np.array_equal(labels, expected_labels))

print("\nTimestamp range:", times.min(), "-", times.max())
print("Positive labels:", int(labels.sum()))
print("Negative labels:", int((labels == 0).sum()))
print("NaN features:", int(np.isnan(X).sum()))
print("Infinite features:", int(np.isinf(X).sum()))

assert len(source) == len(rows)
assert len(set(source)) == len(source)
assert np.array_equal(clip_ids, expected_clip)
assert np.array_equal(face_ids, expected_face)
assert np.allclose(times, expected_time)
assert np.array_equal(labels, expected_labels)
assert np.isfinite(X).all()

print("\nALL CHECKS PASSED")
