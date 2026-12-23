import csv
import numpy as np
from pathlib import Path

root = Path("data/asd/dev")
d = np.load(root / "fusion_oof_predictions.npz")

clips = d["clip_id"].astype(str)
faces = d["face_id"].astype(str)
times = d["t_s"]
y = d["y"].astype(int)

ap = d["audio_probability"]
vp = d["visual_probability"]
fp = d["probability"]

audio = (ap >= 0.468).astype(int)
visual = (vp >= 0.555).astype(int)
fusion = (fp >= float(d["threshold"])).astype(int)

selected = [
    "22a2c7bcdf",
    "f790afc0fb",
    "52929665ca",
    "9409ff2d55"
]

rows = []

for clip in selected:
    mask = clips == clip
    indices = np.where(mask)[0]

    print("\n" + "=" * 75)
    print("CLIP:", clip, "observations:", len(indices))
    print("Positive labels:", int(y[mask].sum()))

    changed = [
        i for i in indices
        if audio[i] != fusion[i]
    ]

    print("Audio/Fusion decisions changed:", len(changed))

    for i in changed:
        print(
            f" t={times[i]:5.2f}s face={faces[i]} "
            f"y={y[i]} audio={audio[i]} fusion={fusion[i]} "
            f"P_audio={ap[i]:.3f} P_video={vp[i]:.3f} "
            f"P_fusion={fp[i]:.3f}"
        )

    errors = [
        i for i in indices
        if fusion[i] != y[i]
    ]

    errors.sort(key=lambda i: abs(fp[i] - 0.5), reverse=True)

    print("\nMost confident Fusion errors:")
    for i in errors[:10]:
        kind = "FP" if fusion[i] == 1 else "FN"
        print(
            f" {kind} t={times[i]:5.2f}s face={faces[i]} "
            f"y={y[i]} P_audio={ap[i]:.3f} "
            f"P_video={vp[i]:.3f} P_fusion={fp[i]:.3f}"
        )

    for i in indices:
        if fusion[i] != y[i]:
            kind = "FP" if fusion[i] == 1 else "FN"
        else:
            kind = "TP" if y[i] == 1 else "TN"

        rows.append({
            "clip_id": clip,
            "face_id": faces[i],
            "t_s": round(float(times[i]), 3),
            "y": int(y[i]),
            "audio_prediction": int(audio[i]),
            "visual_prediction": int(visual[i]),
            "fusion_prediction": int(fusion[i]),
            "audio_probability": round(float(ap[i]), 5),
            "visual_probability": round(float(vp[i]), 5),
            "fusion_probability": round(float(fp[i]), 5),
            "fusion_error": kind,
            "audio_fusion_changed": int(audio[i] != fusion[i])
        })

out = root / "selected_clip_errors.csv"

with open(out, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

print("\nSaved:", out)
