import csv
import cv2
import numpy as np
from pathlib import Path

root = Path("data/asd/dev")
video_dir = root / "input" / "clips"

with open(root / "faces.csv", encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

clip_ids = sorted(set(r["clip_id"] for r in rows))

print("Clips in faces.csv:", len(clip_ids))
print("Face observations:", len(rows))

missing = []
problems = []
stats = []

for clip_id in clip_ids:
    path = video_dir / f"{clip_id}.mp4"

    if not path.exists():
        missing.append(clip_id)
        continue

    cap = cv2.VideoCapture(str(path))

    if not cap.isOpened():
        problems.append((clip_id, "cannot open"))
        continue

    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = frames / fps if fps > 0 else 0

    cap.release()

    stats.append((clip_id, fps, duration, width, height))

print("\nMissing MP4:", len(missing))
print("Unreadable MP4:", len(problems))

if missing:
    print("Missing examples:", missing[:10])

if problems:
    print("Unreadable examples:", problems[:10])

if stats:
    durations = np.array([x[2] for x in stats])
    fps_values = np.array([x[1] for x in stats])

    print("\nReadable videos:", len(stats))
    print("FPS min/max:", fps_values.min(), fps_values.max())
    print("Duration min/max:", durations.min(), durations.max())

    print("\nFirst 10 videos:")
    for item in stats[:10]:
        print(
            f"{item[0]}: FPS={item[1]:.3f}, "
            f"duration={item[2]:.3f}s, "
            f"size={item[3]}x{item[4]}"
        )

    print("\nFace coordinates:")
    print("x1 min/max:", min(float(r["x1"]) for r in rows),
          max(float(r["x1"]) for r in rows))
    print("y1 min/max:", min(float(r["y1"]) for r in rows),
          max(float(r["y1"]) for r in rows))
    print("x2 min/max:", min(float(r["x2"]) for r in rows),
          max(float(r["x2"]) for r in rows))
    print("y2 min/max:", min(float(r["y2"]) for r in rows),
          max(float(r["y2"]) for r in rows))
