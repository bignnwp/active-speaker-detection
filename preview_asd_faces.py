import csv
import cv2
import os

csv_path = "data/asd/dev/input/faces.csv"
video_dir = "data/asd/dev/input/clips"
out_dir = "asd_face_preview"

os.makedirs(out_dir, exist_ok=True)

with open(csv_path, newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

seen = set()
saved = 0

for row in rows:
    clip_id = row["clip_id"]
    face_id = row["face_id"]

    if face_id in seen:
        continue
    seen.add(face_id)

    video = os.path.join(video_dir, clip_id + ".mp4")
    cap = cv2.VideoCapture(video)

    if not cap.isOpened():
        continue

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_index = round(float(row["t_s"]) * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame = cap.read()
    cap.release()

    if not ok:
        continue

    x1, y1, x2, y2 = [
        int(float(row[k])) for k in ("x1", "y1", "x2", "y2")
    ]

    h, w = frame.shape[:2]
    x1, x2 = max(0, x1), min(w, x2)
    y1, y2 = max(0, y1), min(h, y2)

    if x2 <= x1 or y2 <= y1:
        continue

    face = frame[y1:y2, x1:x2]

    if face.size == 0:
        continue

    path = os.path.join(out_dir, f"{saved:03d}.jpg")
    face_big = cv2.resize(face, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    cv2.imwrite(path, face_big)
    saved += 1

    if saved >= 30:
        break

print("Сохранено лиц:", saved)
print("Папка:", out_dir)