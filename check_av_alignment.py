import numpy as np
from pathlib import Path

root = Path("data/asd/dev")

audio = np.load(root / "audio_predictions.npz")
visual = np.load(root / "visual_predictions.npz")

def make_keys(data):
    return [
        (str(c), str(f), round(float(t), 6))
        for c, f, t in zip(data["clip_id"], data["face_id"], data["t_s"])
    ]

ak = make_keys(audio)
vk = make_keys(visual)

aset = set(ak)
vset = set(vk)

print("Audio observations:", len(ak))
print("Visual observations:", len(vk))
print("Audio unique keys:", len(aset))
print("Visual unique keys:", len(vset))
print("Same observations:", aset == vset)
print("Audio-only observations:", len(aset - vset))
print("Visual-only observations:", len(vset - aset))

if aset == vset:
    ai = {key: i for i, key in enumerate(ak)}
    vi = {key: i for i, key in enumerate(vk)}

    ordered = sorted(aset)
    audio_y = np.array([audio["y"][ai[k]] for k in ordered])
    visual_y = np.array([visual["y"][vi[k]] for k in ordered])

    print("Labels identical:", np.array_equal(audio_y, visual_y))
    print("Same test clips:", set(audio["clip_id"]) == set(visual["clip_id"]))

    if not np.array_equal(audio_y, visual_y):
        print("WARNING: label mismatch!")
    else:
        print("\nALIGNMENT CHECK PASSED")
else:
    print("\nALIGNMENT CHECK FAILED")
