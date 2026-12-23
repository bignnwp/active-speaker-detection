import csv
import wave
import numpy as np
from pathlib import Path
from collections import defaultdict

root = Path("data/asd/dev")
wav_dir = root / "input" / "clips"

rows = list(csv.DictReader(open(root / "faces.csv", encoding="utf-8-sig")))
labels = defaultdict(list)

for r in rows:
    labels[r["clip_id"]].append((float(r["t_s"]), int(r["speaking"])))

positive = []
negative = []
missing = []

for clip_id, observations in labels.items():
    path = wav_dir / f"{clip_id}.wav"
    if not path.exists():
        missing.append(clip_id)
        continue

    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        audio = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
        audio = audio.astype(np.float32) / 32768.0

    # RMS в окне 0.2 секунды, соответствующем шагу faces.csv
    window = int(sr * 0.2)

    for t, speaking in observations:
        start = int(t * sr)
        segment = audio[start:start + window]
        if len(segment) == 0:
            continue

        rms = float(np.sqrt(np.mean(segment ** 2)))
        (positive if speaking else negative).append(rms)

print("Clips processed:", len(labels) - len(missing))
print("Missing WAV:", len(missing))
print("Speaking=1 observations:", len(positive))
print("Speaking=0 observations:", len(negative))

for name, values in [("SPEAKING=1", positive), ("SPEAKING=0", negative)]:
    a = np.array(values)
    print(f"\n{name}")
    print("Mean RMS:", round(float(a.mean()), 5))
    print("Median RMS:", round(float(np.median(a)), 5))
    print("P25 / P75:", np.round(np.percentile(a, [25, 75]), 5))
