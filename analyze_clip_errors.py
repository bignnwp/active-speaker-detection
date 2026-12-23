import csv
import numpy as np
from pathlib import Path
from sklearn.metrics import precision_score, recall_score, f1_score

root = Path("data/asd/dev")
data = np.load(root / "fusion_oof_predictions.npz")

clips = data["clip_id"].astype(str)
y = data["y"].astype(int)

audio_prob = data["audio_probability"]
visual_prob = data["visual_probability"]
fusion_prob = data["probability"]

thresholds = {
    "audio": 0.468,
    "visual": 0.555,
    "fusion": float(data["threshold"])
}

predictions = {
    "audio": (audio_prob >= thresholds["audio"]).astype(int),
    "visual": (visual_prob >= thresholds["visual"]).astype(int),
    "fusion": (fusion_prob >= thresholds["fusion"]).astype(int)
}


def metrics(y_true, pred):
    tp = int(np.sum((y_true == 1) & (pred == 1)))
    fp = int(np.sum((y_true == 0) & (pred == 1)))
    fn = int(np.sum((y_true == 1) & (pred == 0)))
    tn = int(np.sum((y_true == 0) & (pred == 0)))

    return {
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn
    }


print("GLOBAL TEST METRICS")
for name, pred in predictions.items():
    m = metrics(y, pred)
    print(
        f"{name:7s}: P={m['precision']:.4f} "
        f"R={m['recall']:.4f} F1={m['f1']:.4f} "
        f"TP={m['tp']} FP={m['fp']} "
        f"FN={m['fn']} TN={m['tn']}"
    )

unique_clips = sorted(set(clips))
report = []

for clip in unique_clips:
    mask = clips == clip
    yc = y[mask]

    row = {
        "clip_id": clip,
        "observations": int(mask.sum()),
        "positives": int(yc.sum()),
        "negatives": int(len(yc) - yc.sum())
    }

    for name, pred in predictions.items():
        m = metrics(yc, pred[mask])
        for key, value in m.items():
            row[f"{name}_{key}"] = value

    row["fusion_vs_audio_f1"] = (
        row["fusion_f1"] - row["audio_f1"]
    )
    row["fusion_vs_visual_f1"] = (
        row["fusion_f1"] - row["visual_f1"]
    )

    if row["fusion_vs_audio_f1"] > 0.000001:
        row["category"] = "Fusion лучше аудио"
    elif row["fusion_vs_audio_f1"] < -0.000001:
        row["category"] = "Fusion хуже аудио"
    else:
        row["category"] = "Одинаковый F1"

    report.append(row)

report.sort(key=lambda r: r["fusion_vs_audio_f1"], reverse=True)

fields = list(report[0].keys())
output = root / "clip_error_analysis.csv"

with open(output, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(report)

print("\nPER-CLIP COMPARISON")
print(
    f"{'CLIP':12s} {'N':>5s} {'POS':>5s} "
    f"{'AUDIO':>8s} {'VIDEO':>8s} {'FUSION':>8s} {'DELTA':>8s}"
)

for r in report:
    print(
        f"{r['clip_id']:12s} "
        f"{r['observations']:5d} "
        f"{r['positives']:5d} "
        f"{r['audio_f1']:8.3f} "
        f"{r['visual_f1']:8.3f} "
        f"{r['fusion_f1']:8.3f} "
        f"{r['fusion_vs_audio_f1']:+8.3f}"
    )

better = sum(r["fusion_vs_audio_f1"] > 0.000001 for r in report)
worse = sum(r["fusion_vs_audio_f1"] < -0.000001 for r in report)
equal = len(report) - better - worse

print("\nCLIP SUMMARY")
print("Total clips:", len(report))
print("Fusion better than audio:", better)
print("Fusion worse than audio:", worse)
print("Equal F1:", equal)

print("\nBEST CLIPS FOR FUSION")
for r in report[:5]:
    print(
        r["clip_id"],
        "delta F1 =", round(r["fusion_vs_audio_f1"], 3),
        "FP =", r["fusion_fp"],
        "FN =", r["fusion_fn"]
    )

print("\nWORST CLIPS FOR FUSION")
for r in report[-5:]:
    print(
        r["clip_id"],
        "delta F1 =", round(r["fusion_vs_audio_f1"], 3),
        "FP =", r["fusion_fp"],
        "FN =", r["fusion_fn"]
    )

print("\nSAVED:", output)
