import csv
import cv2
import os

csv_path = "data/asd/dev/input/faces.csv"
video_dir = "data/asd/dev/input/clips"
out_dir = "asd_track_preview"
os.makedirs(out_dir, exist_ok=True)

with open(csv_path, newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

# Выбираем лицо, у которого больше всего наблюдений
tracks = {}
for r in rows:
    tracks.setdefault(r["face_id"], []).append(r)

face_id, track = max(tracks.items(), key=lambda x: len(x[1]))
track.sort(key=lambda r: float(r["t_s"]))

print("Лицо:", face_id)
print("Наблюдений:", len(track))

# Берём до 40 последовательных наблюдений
track = track[:40]
clip_id = track[0]["clip_id"]
video = os.path.join(video_dir, clip_id + ".mp4")

cap = cv2.VideoCapture(video)
fps = cap.get(cv2.CAP_PROP_FPS)

writer = cv2.VideoWriter(
    os.path.join(out_dir, "track.mp4"),
    cv2.VideoWriter_fourcc(*"mp4v"),
    5,
    (320, 320)
)

for r in track:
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

    face = cv2.resize(face, (320, 320))
    writer.write(face)

cap.release()
writer.release()

print("Видео сохранено:", os.path.join(out_dir, "track.mp4"))