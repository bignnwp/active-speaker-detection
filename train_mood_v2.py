
import csv
import random
from pathlib import Path
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from PIL import Image
from torchvision import transforms
from torchvision.models import (
    mobilenet_v3_small,
    MobileNet_V3_Small_Weights
)

# ---------------- CONFIG ----------------

SEED = 42
IMAGE_SIZE = 160
BATCH_SIZE = 32
EPOCHS = 12
LEARNING_RATE = 0.0003

VAL_ACTORS = {
    "1019", "1059", "1074", "1006",
    "1011", "1024", "1037", "1087"
}

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "mood" / "dev"
IMAGE_DIR = DATA_DIR / "input" / "img"
LABELS_FILE = DATA_DIR / "labels.csv"

OUTPUT_DIR = ROOT / "solution" / "models"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_FILE = OUTPUT_DIR / "mood_mobilenetv3_small_v2.pth"

CLASSES = ["calm", "happy", "sad", "angry"]
CLASS_TO_ID = {name: i for i, name in enumerate(CLASSES)}

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cpu")
print("Устройство:", device)


# ---------------- DATASET ----------------

class MoodDataset(Dataset):
    def __init__(self, rows, transform):
        self.rows = rows
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]

        with Image.open(IMAGE_DIR / (row["id"] + ".jpg")) as im:
            image = im.convert("RGB")

        return self.transform(image), CLASS_TO_ID[row["mood"]]


train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(7),
    transforms.ColorJitter(
        brightness=0.10,
        contrast=0.10,
        saturation=0.06
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

val_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def load_data():
    rows = []

    with open(LABELS_FILE, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["mood"] not in CLASS_TO_ID:
                continue

            if (IMAGE_DIR / (row["id"] + ".jpg")).is_file():
                rows.append(row)

    train_rows = [r for r in rows if r["actor"] not in VAL_ACTORS]
    val_rows = [r for r in rows if r["actor"] in VAL_ACTORS]

    train_actors = {r["actor"] for r in train_rows}
    val_actors = {r["actor"] for r in val_rows}

    assert not (train_actors & val_actors), "Пересечение актёров!"
    assert len(val_rows) > 0

    return train_rows, val_rows


# ---------------- OFFICIAL METRICS ----------------

def balanced_accuracy(truth, pred):
    recalls = []

    for c in range(len(CLASSES)):
        idx = [i for i, y in enumerate(truth) if y == c]

        if not idx:
            continue

        recalls.append(
            sum(pred[i] == c for i in idx) / len(idx)
        )

    return sum(recalls) / len(recalls) if recalls else float("nan")


def worst_group_gap(truth, pred, groups):
    overall = balanced_accuracy(truth, pred)
    per_group = {}

    for group in sorted(set(groups)):
        idx = [i for i, g in enumerate(groups) if g == group]

        if len(idx) < 30 or group.strip().lower() in ("", "unknown"):
            continue

        per_group[group] = balanced_accuracy(
            [truth[i] for i in idx],
            [pred[i] for i in idx]
        )

    if len(per_group) < 2:
        return float("nan"), per_group

    return max(0.0, overall - min(per_group.values())), per_group


def evaluate(model, loader, val_rows):
    model.eval()

    truth = []
    pred = []

    with torch.no_grad():
        for images, labels in loader:
            outputs = model(images.to(device))
            predictions = outputs.argmax(dim=1)

            truth.extend(labels.tolist())
            pred.extend(predictions.cpu().tolist())

    matrix = [[0] * len(CLASSES) for _ in CLASSES]

    for y, p in zip(truth, pred):
        matrix[y][p] += 1

    f1_values = []

    for c in range(len(CLASSES)):
        tp = matrix[c][c]
        fp = sum(matrix[j][c] for j in range(len(CLASSES))) - tp
        fn = sum(matrix[c]) - tp

        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0
        )

        f1_values.append(f1)

    macro_f1 = sum(f1_values) / len(f1_values)
    ba = balanced_accuracy(truth, pred)

    calm = CLASS_TO_ID["calm"]
    sad = CLASS_TO_ID["sad"]
    angry = CLASS_TO_ID["angry"]

    calm_indices = [i for i, y in enumerate(truth) if y == calm]

    calm_error = (
        sum(pred[i] in (sad, angry) for i in calm_indices)
        / len(calm_indices)
    )

    races = [r["race"] for r in val_rows]
    ages = [r["age_group"] for r in val_rows]

    race_gap, race_values = worst_group_gap(truth, pred, races)
    age_gap, age_values = worst_group_gap(truth, pred, ages)

    print("\nМатрица ошибок:")
    print("Классы:", CLASSES)

    for name, row in zip(CLASSES, matrix):
        print(name, row)

    print("\nRecall по классам:")

    for i, name in enumerate(CLASSES):
        total = sum(matrix[i])
        recall = matrix[i][i] / total if total else 0
        print(f"  {name}: {recall:.4f}")

    print(f"\nMacro F1: {macro_f1:.4f}")
    print(f"Balanced accuracy: {ba:.4f}")
    print(f"Calm -> sad/angry: {calm_error:.4f}")

    print(f"\nWorst race gap: {race_gap:.4f}")
    for group, value in race_values.items():
        print(f"  {group}: BA={value:.4f}")

    print(f"\nWorst age group gap: {age_gap:.4f}")
    for group, value in age_values.items():
        print(f"  {group}: BA={value:.4f}")

    return {
        "macro_f1": macro_f1,
        "balanced_accuracy": ba,
        "calm_error": calm_error,
        "race_gap": race_gap,
        "age_gap": age_gap
    }


# ---------------- TRAINING ----------------

def main():
    train_rows, val_rows = load_data()

    print("Train:", len(train_rows))
    print("Validation:", len(val_rows))

    print("Train actors:", len(set(r["actor"] for r in train_rows)))
    print("Validation actors:", len(set(r["actor"] for r in val_rows)))

    print("Train classes:", Counter(r["mood"] for r in train_rows))
    print("Validation classes:", Counter(r["mood"] for r in val_rows))

    train_dataset = MoodDataset(train_rows, train_transform)
    val_dataset = MoodDataset(val_rows, val_transform)

    counts = Counter(r["mood"] for r in train_rows)

    sampler = WeightedRandomSampler(
        [1.0 / counts[r["mood"]] for r in train_rows],
        num_samples=len(train_rows),
        replacement=True
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1
    model = mobilenet_v3_small(weights=weights)

    model.classifier[3] = nn.Linear(
        model.classifier[3].in_features,
        len(CLASSES)
    )

    model = model.to(device)

    for parameter in model.features.parameters():
        parameter.requires_grad = False

    optimizer = torch.optim.AdamW(
        model.classifier.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.0001
    )

    criterion = nn.CrossEntropyLoss()
    best_score = -1.0

    for epoch in range(EPOCHS):
        if epoch == 2:
            for parameter in model.features.parameters():
                parameter.requires_grad = True

            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=LEARNING_RATE * 0.2,
                weight_decay=0.0001
            )

        model.train()
        total_loss = 0.0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        average_loss = total_loss / max(1, len(train_loader))

        print(f"\nЭпоха {epoch + 1}/{EPOCHS}")
        print(f"Train loss: {average_loss:.4f}")

        metrics = evaluate(model, val_loader, val_rows)
        score = metrics["macro_f1"]

        if score > best_score:
            best_score = score

            torch.save({
                "model_state_dict": model.state_dict(),
                "classes": CLASSES,
                "image_size": IMAGE_SIZE,
                "best_macro_f1": best_score,
                "validation_actors": sorted(VAL_ACTORS),
                "weights": "MobileNet_V3_Small_Weights.IMAGENET1K_V1"
            }, MODEL_FILE)

            print("Сохранена новая лучшая модель:", MODEL_FILE)

    print("\nОбучение завершено.")
    print("Лучшая Macro F1:", round(best_score, 4))
    print("Модель:", MODEL_FILE)


if __name__ == "__main__":
    main()
