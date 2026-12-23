import csv
import cv2
import mediapipe as mp
import os
import numpy as np

CSV_PATH = "data/asd/dev/input/faces.csv"
VIDEO_DIR = "data/asd/dev/input/clips"

mp_face = mp.solutions.face_mesh

with open(CSV_PATH, newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

# Берём последовательность одного лица
tracks = {}
for r in rows:
    tracks.setdefault(r["face_id"], []).append(r)

face_id, track = max(tracks.items(), key=lambda x: len(x[1]))
track.sort(key=lambda r: float(r["t_s"]))

clip_id = track[0]["clip_id"]
video_path = os.path.join(VIDEO_DIR, clip_id + ".mp4")

# Индексы ориентиров губ FaceMesh
upper_lip = 13
lower_lip = 14

cap = cv2.VideoCapture(video_path)
fps = cap.get(cv2.CAP_PROP_FPS)

results = []

with mp_face.FaceMesh(
    static_image_mode=True,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5
) as mesh:

    for r in track[:30]:
        t = float(r["t_s"])
        cap.set(cv2.CAP_PROP_POS_FRAMES, round(t * fps))
        ok, frame = cap.read()
        if not ok:
            continue

        x1, y1, x2, y2 = [
            int(float(r[k])) for k in ("x1", "y1", "x2", "y2")
        ]

        face = frame[max(0,y1):min(480,y2), max(0,x1):min(640,x2)]
        if face.size == 0:
            continue

        rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        output = mesh.process(rgb)

        if not output.multi_face_landmarks:
            results.append((t, None))
            continue

        lm = output.multi_face_landmarks[0].landmark
        gap = np.linalg.norm([
            lm[upper_lip].x - lm[lower_lip].x,
            lm[upper_lip].y - lm[lower_lip].y
        ])

        results.append((t, gap))

cap.release()

valid = [v for _, v in results if v is not None]

print("Лицо:", face_id)
print("Кадров обработано:", len(results))
print("Успешных обнаружений:", len(valid))

if valid:
    print("Минимальный разрыв:", round(min(valid), 4))
    print("Максимальный разрыв:", round(max(valid), 4))
    print("Разница:", round(max(valid) - min(valid), 4))
    print("Значения по времени:")
    for t, v in results:
        print(f"{t:5.2f}s:", "не найдено" if v is None else f"{v:.4f}")