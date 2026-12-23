
import csv
import random
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from PIL import Image
from torchvision import transforms
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights


# ---------------- CONFIG ----------------

SEED = 42
IMAGE_SIZE = 160
BATCH_SIZE = 32
EPOCHS = 12
LEARNING_RATE = 0.0003

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "age" / "dev"
IMAGE_DIR = DATA_DIR / "input" / "img"
LABELS_FILE = DATA_DIR / "labels.csv"

OUTPUT_DIR = ROOT / "solution" / "models"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_FILE = OUTPUT_DIR / "age_mobilenetv3_small.pth"

CLASSES = ["child", "teen", "adult"]
CLASS_TO_ID = {name: i for i, name in enumerate(CLASSES)}

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cpu")
print("Устройство:", device)


# ---------------- DATA ----------------

class AgeDataset(Dataset):
    def __init__(self, rows, transform):
        self.rows = rows
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image_path = IMAGE_DIR / (row["id"] + ".jpg")

        with Image.open(image_path) as im:
            image = im.convert("RGB")

        image = self.transform(image)
        label = CLASS_TO_ID[row["age_group"]]

        return image, label


train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(8),
    transforms.ColorJitter(
        brightness=0.12,
        contrast=0.12,
        saturation=0.08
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


def load_rows():
    rows = []

    with open(LABELS_FILE, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["age_group"] not in CLASS_TO_ID:
                continue

            if (IMAGE_DIR / (row["id"] + ".jpg")).is_file():
                rows.append(row)

    if not rows:
        raise RuntimeError("Не найдено ни одного изображения с меткой.")

    return rows


def stratified_split(rows):
    groups = defaultdict(list)

    for row in rows:
        groups[row["age_group"]].append(row)

    train_rows = []
    val_rows = []

    for label, items in groups.items():
        random.shuffle(items)
        split = max(1, int(len(items) * 0.15))
        val_rows.extend(items[:split])
        train_rows.extend(items[split:])

    random.shuffle(train_rows)
    random.shuffle(val_rows)

    return train_rows, val_rows


# ---------------- METRICS ----------------

def evaluate(model, loader, val_rows):
    model.eval()

    all_true = []
    all_pred = []

    with torch.no_grad():
        for images, labels in loader:
            outputs = model(images.to(device))
            predictions = outputs.argmax(dim=1)

            all_true.extend(labels.tolist())
            all_pred.extend(predictions.cpu().tolist())

    recalls = {}

    for i, name in enumerate(CLASSES):
        indices = [j for j, y in enumerate(all_true) if y == i]

        if indices:
            recalls[name] = sum(
                all_pred[j] == i for j in indices
            ) / len(indices)
        else:
            recalls[name] = 0.0

    balanced_accuracy = sum(recalls.values()) / len(CLASSES)

    print("\nRecall по классам:")
    for name in CLASSES:
        print(f"  {name}: {recalls[name]:.4f}")

    print(f"Balanced accuracy: {balanced_accuracy:.4f}")

    # Проверка разницы recall между расовыми группами.
    # Группы менее 30 изображений не учитываются.
    race_results = defaultdict(lambda: [0, 0])

    for row, true, pred in zip(val_rows, all_true, all_pred):
        race = row.get("race", "unknown")
        if true == pred:
            race_results[race][0] += 1
        race_results[race][1] += 1

    race_accuracies = {
        race: correct / total
        for race, (correct, total) in race_results.items()
        if total >= 30
    }

    if len(race_accuracies) >= 2:
        race_gap = max(race_accuracies.values()) - min(
            race_accuracies.values()
        )
        print(f"Разница accuracy между расовыми группами: {race_gap:.4f}")
    else:
        race_gap = None
        print("Для оценки race gap недостаточно крупных групп.")

    return balanced_accuracy


# ---------------- TRAINING ----------------

def main():
    rows = load_rows()
    train_rows, val_rows = stratified_split(rows)

    print("Всего изображений:", len(rows))
    print("Обучение:", len(train_rows))
    print("Проверка:", len(val_rows))
    print("Классы:", Counter(r["age_group"] for r in train_rows))

    train_dataset = AgeDataset(train_rows, train_transform)
    val_dataset = AgeDataset(val_rows, val_transform)

    counts = Counter(r["age_group"] for r in train_rows)
    sample_weights = [
        1.0 / counts[row["age_group"]]
        for row in train_rows
    ]

    sampler = WeightedRandomSampler(
        sample_weights,
        num_samples=len(sample_weights),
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

    weights = MobileNet_V3_Small_Weights.DEFAULT
    model = mobilenet_v3_small(weights=weights)

    model.classifier[3] = nn.Linear(
        model.classifier[3].in_features,
        len(CLASSES)
    )

    model = model.to(device)

    # Сначала обучаем классификатор с замороженными признаками.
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
        # После двух эпох разрешаем дообучать всю сеть.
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

        score = evaluate(model, val_loader, val_rows)

        if score > best_score:
            best_score = score

            torch.save({
                "model_state_dict": model.state_dict(),
                "classes": CLASSES,
                "image_size": IMAGE_SIZE,
                "best_balanced_accuracy": best_score,
                "weights": "MobileNet_V3_Small_Weights.IMAGENET1K_V1"
            }, MODEL_FILE)

            print("Сохранена лучшая модель:", MODEL_FILE)

    print("\nОбучение завершено.")
    print(f"Лучшая balanced accuracy: {best_score:.4f}")
    print("Модель:", MODEL_FILE)


if __name__ == "__main__":
    main()
