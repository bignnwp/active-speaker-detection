import csv
import cv2
import mediapipe as mp
import os
import time
import numpy as np

CSV_PATH = "data/asd/dev/input/faces.csv"
VIDEO_DIR = "data/asd/dev/input/clips"

with open(CSV_PATH, newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

tracks = {}
for r in rows:
    key = (r["clip_id"], r["face_id"])
    tracks.setdefault(key, []).append(r)

# Сортируем лица по размеру и выбираем 20 равномерно
items = []
for key, track in tracks.items():
    track.sort(key=lambda r: float(r["t_s"]))
    size = np.median([float(r["face_px"]) for r in track])
    if len(track) >= 5:
        items.append((size, key, track))

items.sort(key=lambda x: x[0])
indices = np.linspace(0, len(items)-1, min(20, len(items)), dtype=int)
selected = [items[i] for i in indices]

detector = mp.solutions.face_mesh.FaceMesh(
    static_image_mode=True,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5
)

stats = {"small": [0, 0], "medium": [0, 0], "large": [0, 0]}
start = time.time()

for size, key, track in selected:
    clip_id = key[0]
    cap = cv2.VideoCapture(
        os.path.join(VIDEO_DIR, clip_id + ".mp4")
    )
    fps = cap.get(cv2.CAP_PROP_FPS)

    sample_indices = np.linspace(
        0, len(track)-1, 5, dtype=int
    )

    for i in sample_indices:
        r = track[i]
        t = float(r["t_s"])
        cap.set(cv2.CAP_PROP_POS_FRAMES, round(t * fps))
        ok, frame = cap.read()
        if not ok:
            continue

        x1, y1, x2, y2 = [
            int(float(r[k])) for k in ("x1", "y1", "x2", "y2")
        ]

        face = frame[max(0,y1):min(480,y2),
                     max(0,x1):min(640,x2)]

        if face.size == 0:
            continue

        category = (
            "small" if size < 40 else
            "medium" if size < 80 else "large"
        )

        stats[category][1] += 1

        face = cv2.resize(
            face, (256, 256),
            interpolation=cv2.INTER_CUBIC
        )

        result = detector.process(
            cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        )

        if result.multi_face_landmarks:
            stats[category][0] += 1

    cap.release()

detector.close()

print("Время:", round(time.time() - start, 1), "сек.")
for name, (success, total) in stats.items():
    rate = success / total if total else 0
    print(f"{name}: {success}/{total}, {rate:.1%}")

print("Всего:", sum(x[0] for x in stats.values()),
      "/", sum(x[1] for x in stats.values()))