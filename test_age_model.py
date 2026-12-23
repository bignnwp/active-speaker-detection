
from pathlib import Path
import torch
from PIL import Image
from torchvision import transforms
from torchvision.models import mobilenet_v3_small
import csv

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "solution" / "models" / "age_mobilenetv3_small.pth"
IMAGE_DIR = ROOT / "data" / "age" / "dev" / "input" / "img"
LABELS_FILE = ROOT / "data" / "age" / "dev" / "labels.csv"

device = torch.device("cpu")
checkpoint = torch.load(MODEL_PATH, map_location=device)

classes = checkpoint["classes"]
image_size = checkpoint["image_size"]

model = mobilenet_v3_small(weights=None)
model.classifier[3] = torch.nn.Linear(
    model.classifier[3].in_features,
    len(classes)
)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

transform = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

with open(LABELS_FILE, newline="", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))

print("Проверка предсказаний:\n")

with torch.no_grad():
    for row in rows[:10]:
        path = IMAGE_DIR / (row["id"] + ".jpg")

        with Image.open(path) as im:
            image = transform(im.convert("RGB")).unsqueeze(0)

        probabilities = torch.softmax(model(image), dim=1)[0]
        index = probabilities.argmax().item()

        print(
            row["id"],
            "| истинный:", row["age_group"],
            "| предсказан:", classes[index],
            "| уверенность:", f"{probabilities[index].item():.3f}"
        )

print("\nМодель успешно загрузилась и выполнила 10 предсказаний.")
