import csv
import cv2
import wave
import numpy as np
from pathlib import Path

root = Path("data/asd/dev")
clips_dir = root / "input" / "clips"
out_dir = root / "error_previews"
out_dir.mkdir(exist_ok=True)

cases = [
    ("22a2c7bcdf", "265aea", 9.4, "false_positive_9_4"),
    ("22a2c7bcdf", "265aea", 11.0, "false_positive_11_0"),
    ("22a2c7bcdf", "265aea", 13.6, "false_positive_13_6"),
    ("f790afc0fb", "60ca83", 14.2, "missed_speech_14_2"),
    ("f790afc0fb", "371bc5", 22.2, "missed_speech_22_2"),
]

observations = {}
with open(root / "faces.csv", encoding="utf-8-sig", newline="") as f:
    for row in csv.DictReader(f):
        key = (row["clip_id"], row["face_id"])
        observations.setdefault(key, []).append(row)

for rows in observations.values():
    rows.sort(key=lambda r: float(r["t_s"]))

for clip_id, face_short, center, name in cases:
    matching = [
        (key, rows) for key, rows in observations.items()
        if key[0] == clip_id and key[1].endswith(face_short)
    ]

    if not matching:
        print("FACE NOT FOUND:", clip_id, face_short)
        continue

    (key, rows) = matching[0]
    face_id = key[1]

    video_path = clips_dir / f"{clip_id}.mp4"
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print("VIDEO OPEN FAILED:", video_path)
        continue

    fps = cap.get(cv2.CAP_PROP_FPS)
    tiles = []

    for offset in [-0.4, -0.2, 0.0, 0.2, 0.4]:
        target_t = center + offset

        nearest = min(rows, key=lambda r: abs(float(r["t_s"]) - target_t))
        row_t = float(nearest["t_s"])

        if abs(row_t - target_t) > 0.16:
            print("No nearby face observation:", name, target_t)
            continue

        # Match the visual feature extraction timestamp: t_s + 0.1 sec.
        frame_t = row_t + 0.1
        cap.set(cv2.CAP_PROP_POS_MSEC, frame_t * 1000)
        ok, frame = cap.read()

        if not ok:
            continue

        h, w = frame.shape[:2]
        x1 = max(0, int(float(nearest["x1"])))
        y1 = max(0, int(float(nearest["y1"])))
        x2 = min(w, int(float(nearest["x2"])))
        y2 = min(h, int(float(nearest["y2"])))

        face = frame[y1:y2, x1:x2]
        if face.size == 0:
            continue

        # Add context around the face and make a square crop.
        fh, fw = face.shape[:2]
        side = max(fh, fw)
        pad_y = max(0, (side - fh) // 2)
        pad_x = max(0, (side - fw) // 2)
        face = cv2.copyMakeBorder(
            face, pad_y, side - fh - pad_y,
            pad_x, side - fw - pad_x,
            cv2.BORDER_REPLICATE
        )

        face = cv2.resize(face, (180, 180))
        label = f"t={row_t:.2f}s"
        cv2.putText(face, label, (5, 17),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 255, 0), 1, cv2.LINE_AA)
        tiles.append(face)

    cap.release()

    if tiles:
        sheet = np.hstack(tiles)
        image_path = out_dir / f"{name}.jpg"
        cv2.imwrite(str(image_path), sheet)
        print("IMAGE:", image_path)

    # Save the corresponding two-second audio segment.
    wav_path = clips_dir / f"{clip_id}.wav"
    if wav_path.exists():
        with wave.open(str(wav_path), "rb") as src:
            params = src.getparams()
            rate = src.getframerate()
            start = max(0, int((center - 1.0) * rate))
            end = min(src.getnframes(), int((center + 1.0) * rate))
            src.setpos(start)
            audio = src.readframes(end - start)

        audio_path = out_dir / f"{name}.wav"
        with wave.open(str(audio_path), "wb") as dst:
            dst.setparams(params)
            dst.writeframes(audio)
        print("AUDIO:", audio_path)

print("\nPreview files saved in:", out_dir)
