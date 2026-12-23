
import csv
import itertools
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms
from torchvision.models import mobilenet_v3_small

# Настройки
ROOT = Path(__file__).resolve().parent
IMAGE_DIR = ROOT / "data" / "mood" / "dev" / "input" / "img"
LABELS_FILE = ROOT / "data" / "mood" / "dev" / "labels.csv"
MODEL_FILE = ROOT / "solution" / "models" / "mood_mobilenetv3_small_v2.pth"

VAL_ACTORS = {
    "1019", "1059", "1074", "1006",
    "1011", "1024", "1037", "1087"
}

CLASSES = ["calm", "happy", "sad", "angry"]
CLASS_TO_ID = {name: i for i, name in enumerate(CLASSES)}

IMAGE_SIZE = 160
BATCH_SIZE = 32


class MoodDataset(Dataset):
    def __init__(self, rows):
        self.rows = rows
        self.transform = transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]

        with Image.open(IMAGE_DIR / (row["id"] + ".jpg")) as im:
            image = im.convert("RGB")

        return self.transform(image), CLASS_TO_ID[row["mood"]]


def macro_f1(truth, pred):
    scores = []

    for c in range(len(CLASSES)):
        tp = sum(y == c and p == c for y, p in zip(truth, pred))
        fp = sum(y != c and p == c for y, p in zip(truth, pred))
        fn = sum(y == c and p != c for y, p in zip(truth, pred))

        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0
        )
        scores.append(f1)

    return float(np.mean(scores))


def calm_error_rate(truth, pred):
    calm = CLASS_TO_ID["calm"]
    sad = CLASS_TO_ID["sad"]
    angry = CLASS_TO_ID["angry"]

    indexes = [i for i, y in enumerate(truth) if y == calm]

    if not indexes:
        return float("nan")

    errors = sum(pred[i] in (sad, angry) for i in indexes)
    return errors / len(indexes)


def main():
    if not MODEL_FILE.is_file():
        raise FileNotFoundError(f"Нет модели: {MODEL_FILE}")

    rows = []

    with open(LABELS_FILE, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["actor"] in VAL_ACTORS:
                if row["mood"] in CLASS_TO_ID:
                    if (IMAGE_DIR / (row["id"] + ".jpg")).is_file():
                        rows.append(row)

    print("Validation изображений:", len(rows))
    print("Validation актёров:", sorted(VAL_ACTORS))

    dataset = MoodDataset(rows)
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    checkpoint = torch.load(
        MODEL_FILE,
        map_location="cpu",
        weights_only=False
    )

    model = mobilenet_v3_small(weights=None)
    model.classifier[3] = nn.Linear(
        model.classifier[3].in_features,
        len(CLASSES)
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    all_probs = []
    truth = []

    with torch.no_grad():
        for images, labels in loader:
            logits = model(images)
            probs = torch.softmax(logits, dim=1)

            all_probs.append(probs.numpy())
            truth.extend(labels.numpy().tolist())

    probs = np.concatenate(all_probs, axis=0)
    truth = np.array(truth)

    # Обычный выбор класса без калибровки
    baseline_pred = probs.argmax(axis=1).tolist()
    baseline_f1 = macro_f1(truth.tolist(), baseline_pred)
    baseline_calm = calm_error_rate(truth.tolist(), baseline_pred)

    print("\n=== БАЗОВАЯ МОДЕЛЬ ===")
    print(f"Macro F1: {baseline_f1:.4f}")
    print(f"Calm -> sad/angry: {baseline_calm:.4f}")

    # Проверяем множители вероятностей каждого класса
    values = [0.8, 0.9, 1.0, 1.1, 1.2, 1.3,
            1.4, 1.5, 1.6]

    results = []

    for factors in itertools.product(
        [0.9, 1.0, 1.1, 1.2, 1.3],
        [0.5, 0.6, 0.7, 0.8, 0.9],
        [1.1, 1.2, 1.3, 1.4, 1.5],
        [0.7, 0.8, 0.9, 1.0, 1.1]
    ):
        adjusted = probs * np.array(factors)[None, :]
        pred = adjusted.argmax(axis=1).tolist()

        f1 = macro_f1(truth.tolist(), pred)
        calm_error = calm_error_rate(truth.tolist(), pred)

        results.append((f1, calm_error, factors))

    # Лучшие по Macro F1
    results.sort(key=lambda x: (-x[0], x[1]))

    print("\n=== ТОП-10 ПО MACRO F1 ===")

    for i, (f1, calm_error, factors) in enumerate(results[:10], 1):
        print(
            f"{i:2}. F1={f1:.4f} | "
            f"Calm error={calm_error:.4f} | "
            f"коэффициенты={dict(zip(CLASSES, factors))}"
        )

    # Лучшие варианты, у которых calm error не выше 0.10
    acceptable = [r for r in results if r[1] <= 0.10]

    print("\n=== ЛУЧШИЕ ПРИ CALM ERROR <= 0.10 ===")

    if acceptable:
        for i, (f1, calm_error, factors) in enumerate(acceptable[:5], 1):
            print(
                f"{i}. F1={f1:.4f} | "
                f"Calm error={calm_error:.4f} | "
                f"коэффициенты={dict(zip(CLASSES, factors))}"
            )
    else:
        print("Подходящих вариантов не найдено.")

    best = results[0]

    print("\n=== ИТОГ ===")
    print(f"Базовая Macro F1: {baseline_f1:.4f}")
    print(f"Лучшая Macro F1: {best[0]:.4f}")
    print(f"Базовый Calm error: {baseline_calm:.4f}")
    print(f"Лучший Calm error: {best[1]:.4f}")
    print("Коэффициенты:", dict(zip(CLASSES, best[2])))

    print("\nВеса модели не изменялись.")
    print("Результаты относятся только к dev validation.")


if __name__ == "__main__":
    main()
