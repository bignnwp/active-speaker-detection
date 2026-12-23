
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
from torchvision.models import mobilenet_v3_small


# ---------------- CONFIG ----------------

SEED = 42
IMAGE_SIZE = 160
BATCH_SIZE = 32
EPOCHS = 12
LEARNING_RATE = 0.0003

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "mood" / "dev"
IMAGE_DIR = DATA_DIR / "input" / "img"
LABELS_FILE = DATA_DIR / "labels.csv"

OUTPUT_DIR = ROOT / "solution" / "models"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_FILE = OUTPUT_DIR / "mood_mobilenetv3_small.pth"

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
        image_path = IMAGE_DIR / (row["id"] + ".jpg")

        with Image.open(image_path) as im:
            image = im.convert("RGB")

        image = self.transform(image)
        label = CLASS_TO_ID[row["mood"]]

        return image, label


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


def load_rows():
    rows = []

    with open(LABELS_FILE, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["mood"] not in CLASS_TO_ID:
                continue

            if (IMAGE_DIR / (row["id"] + ".jpg")).is_file():
                rows.append(row)

    if not rows:
        raise RuntimeError("Не найдено изображений с метками.")

    return rows


def stratified_split(rows):
    groups = defaultdict(list)

    for row in rows:
        groups[row["mood"]].append(row)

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

    # Confusion matrix: строки — истинный класс,
    # столбцы — предсказанный класс.
    matrix = [[0 for _ in CLASSES] for _ in CLASSES]

    for true, pred in zip(all_true, all_pred):
        matrix[true][pred] += 1

    f1_scores = []
    recalls = {}

    for i, name in enumerate(CLASSES):
        tp = matrix[i][i]
        fp = sum(matrix[j][i] for j in range(len(CLASSES))) - tp
        fn = sum(matrix[i]) - tp

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

        recalls[name] = recall
        f1_scores.append(f1)

    macro_f1 = sum(f1_scores) / len(f1_scores)

    print("\nМетрики по классам:")
    for name in CLASSES:
        print(f"  {name}: recall={recalls[name]:.4f}")

    print(f"Macro F1: {macro_f1:.4f}")

    calm_id = CLASS_TO_ID["calm"]
    calm_total = sum(matrix[calm_id])

    false_negative_calm = (
        matrix[calm_id][CLASS_TO_ID["sad"]] +
        matrix[calm_id][CLASS_TO_ID["angry"]]
    )

    calm_error = (
        false_negative_calm / calm_total if calm_total else 0.0
    )

    print(
        "Calm ошибочно определён как sad/angry:",
        f"{calm_error:.4f}"
    )

    print("\nМатрица ошибок:")
    print("Истинный класс / Предсказание:", CLASSES)
    for name, row in zip(CLASSES, matrix):
        print(name, row)

    # Демографические группы не используются как вход модели.
    # Они нужны только для оценки качества.
    predictions_by_group = {
        "race": defaultdict(lambda: [0, 0]),
        "age_group": defaultdict(lambda: [0, 0])
    }

    for row, true, pred in zip(val_rows, all_true, all_pred):
        for field in predictions_by_group:
            group = row.get(field, "unknown")
            if group and group != "unknown":
                item = predictions_by_group[field][group]
                item[1] += 1
                if true == pred:
                    item[0] += 1

    for field, groups in predictions_by_group.items():
        accuracies = {
            group: correct / total
            for group, (correct, total) in groups.items()
            if total >= 30
        }

        if len(accuracies) >= 2:
            gap = max(accuracies.values()) - min(accuracies.values())
            print(f"{field} accuracy gap: {gap:.4f}")
            for group, accuracy in sorted(accuracies.items()):
                print(f"  {group}: {accuracy:.4f}")
        else:
            print(f"{field}: недостаточно групп по 30 примеров.")

    return macro_f1


# ---------------- TRAINING ----------------

def main():
    rows = load_rows()
    train_rows, val_rows = stratified_split(rows)

    print("Всего изображений:", len(rows))
    print("Обучение:", len(train_rows))
    print("Проверка:", len(val_rows))
    print("Классы:", Counter(r["mood"] for r in train_rows))

    train_dataset = MoodDataset(train_rows, train_transform)
    val_dataset = MoodDataset(val_rows, val_transform)

    counts = Counter(r["mood"] for r in train_rows)

    sample_weights = [
        1.0 / counts[row["mood"]]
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

    weights = mobilenet_v3_small(
        weights=None
    )

    # Загружаем предварительно обученные ImageNet веса.
    from torchvision.models import MobileNet_V3_Small_Weights
    weights = MobileNet_V3_Small_Weights.DEFAULT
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

        score = evaluate(model, val_loader, val_rows)

        if score > best_score:
            best_score = score

            torch.save({
                "model_state_dict": model.state_dict(),
                "classes": CLASSES,
                "image_size": IMAGE_SIZE,
                "best_macro_f1": best_score,
                "weights": "MobileNet_V3_Small_Weights.IMAGENET1K_V1"
            }, MODEL_FILE)

            print("Сохранена лучшая модель:", MODEL_FILE)

    print("\nОбучение завершено.")
    print(f"Лучшая macro F1: {best_score:.4f}")
    print("Модель:", MODEL_FILE)


if __name__ == "__main__":
    main()
