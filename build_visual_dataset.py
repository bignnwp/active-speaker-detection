import csv
import cv2
import numpy as np
from pathlib import Path
from collections import defaultdict

root = Path("data/asd/dev")
video_dir = root / "input" / "clips"
output = root / "visual_dataset.npz"

with open(root / "faces.csv", encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

# Индексируем наблюдения по клипам
by_clip = defaultdict(list)
for i, row in enumerate(rows):
    by_clip[row["clip_id"]].append((i, row))

# HOG для области рта: 64x32 пикселя
hog = cv2.HOGDescriptor(
    (64, 32), (16, 16), (8, 8), (8, 8), 9
)

mouth_images = [None] * len(rows)
hog_features = [None] * len(rows)
geometry = np.zeros((len(rows), 5), dtype=np.float32)

for clip_num, (clip_id, items) in enumerate(sorted(by_clip.items()), 1):
    path = video_dir / f"{clip_id}.mp4"
    cap = cv2.VideoCapture(str(path))

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")

    fps = cap.get(cv2.CAP_PROP_FPS)

    # Время кадра — середина аудиоокна
    frame_rows = defaultdict(list)
    for idx, row in items:
        t = float(row["t_s"])
        frame_idx = int(round((t + 0.1) * fps))
        frame_rows[frame_idx].append((idx, row))

    for frame_idx in sorted(frame_rows):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()

        if not ok:
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape

        for idx, row in frame_rows[frame_idx]:
            x1, y1, x2, y2 = [
                float(row[k]) for k in ("x1", "y1", "x2", "y2")
            ]

            # Ограничиваем координаты границами кадра
            x1 = max(0, min(w, int(np.floor(x1))))
            y1 = max(0, min(h, int(np.floor(y1))))
            x2 = max(0, min(w, int(np.ceil(x2))))
            y2 = max(0, min(h, int(np.ceil(y2))))

            if x2 - x1 < 2 or y2 - y1 < 2:
                continue

            face = gray[y1:y2, x1:x2]
            fh, fw = face.shape

            # Нижняя центральная часть лица — область рта
            mx1, mx2 = int(fw * 0.15), int(fw * 0.85)
            my1, my2 = int(fh * 0.55), int(fh * 0.95)
            mouth = face[my1:my2, mx1:mx2]

            if mouth.size == 0:
                continue

            mouth = cv2.resize(
                mouth, (64, 32), interpolation=cv2.INTER_AREA
            )

            mouth_images[idx] = mouth
            hog_features[idx] = hog.compute(mouth).flatten()

            geometry[idx] = [
                (x2 - x1) / w,
                (y2 - y1) / h,
                ((x1 + x2) / 2) / w,
                ((y1 + y2) / 2) / h,
                float(row["face_px"])
            ]

    cap.release()
    print(f"Processed {clip_num}/{len(by_clip)} clips: {clip_id}")

# Собираем признаки и временную динамику внутри одного face track
valid = [i for i in range(len(rows)) if mouth_images[i] is not None]
temporal = np.zeros((len(rows), 2), dtype=np.float32)

tracks = defaultdict(list)
for i in valid:
    row = rows[i]
    tracks[(row["clip_id"], row["face_id"])].append(i)

for indices in tracks.values():
    indices.sort(key=lambda i: float(rows[i]["t_s"]))

    for prev_i, curr_i in zip(indices, indices[1:]):
        dt = float(rows[curr_i]["t_s"]) - float(rows[prev_i]["t_s"])

        if 0 < dt <= 0.25:
            diff = cv2.absdiff(
                mouth_images[prev_i], mouth_images[curr_i]
            ).astype(np.float32) / 255.0

            temporal[curr_i] = [float(diff.mean()), float(diff.std())]

# Формируем матрицу признаков
hog_matrix = np.stack([hog_features[i] for i in valid]).astype(np.float32)

features = np.concatenate([
    hog_matrix,
    geometry[valid],
    temporal[valid]
], axis=1)

labels = np.array(
    [int(rows[i]["speaking"]) for i in valid],
    dtype=np.int8
)

np.savez_compressed(
    output,
    X=features,
    y=labels,
    clip_id=np.array([rows[i]["clip_id"] for i in valid]),
    face_id=np.array([rows[i]["face_id"] for i in valid]),
    t_s=np.array([float(rows[i]["t_s"]) for i in valid]),
    source_row=np.array(valid, dtype=np.int32)
)

print("\nDATASET CREATED")
print("Output:", output)
print("Valid observations:", len(valid), "/", len(rows))
print("Feature matrix:", features.shape)
print("Speaking:", int((labels == 1).sum()))
print("Not speaking:", int((labels == 0).sum()))
print("Missing visual observations:", len(rows) - len(valid))
