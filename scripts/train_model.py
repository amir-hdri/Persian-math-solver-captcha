import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import random
from collections import Counter

import cv2
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from config import BATCH_SIZE, CLASSES, DATASET_DIR, EPOCHS, LABELED_DIR, LEARNING_RATE, MODELS_DIR

RANDOM_SEED = 42
IMAGE_SIZE = 28


def normalize_character(image: np.ndarray, target_size: int = IMAGE_SIZE) -> np.ndarray:
    if image is None:
        return np.zeros((target_size, target_size), dtype=np.uint8)

    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    points = cv2.findNonZero(binary)
    if points is None:
        resized = cv2.resize(gray, (target_size, target_size), interpolation=cv2.INTER_AREA)
        return resized

    x, y, width, height = cv2.boundingRect(points)
    roi = binary[y : y + height, x : x + width]

    side = max(width, height)
    pad_x = (side - width) // 2
    pad_y = (side - height) // 2
    padded = cv2.copyMakeBorder(
        roi,
        pad_y,
        side - height - pad_y,
        pad_x,
        side - width - pad_x,
        cv2.BORDER_CONSTANT,
        value=0,
    )
    normalized = cv2.resize(padded, (target_size, target_size), interpolation=cv2.INTER_AREA)
    return normalized


def augment_image(image: np.ndarray) -> np.ndarray:
    output = image.copy()

    if random.random() < 0.75:
        angle = random.uniform(-14.0, 14.0)
        scale = random.uniform(0.88, 1.12)
        tx = random.uniform(-2.0, 2.0)
        ty = random.uniform(-2.0, 2.0)
        matrix = cv2.getRotationMatrix2D((IMAGE_SIZE / 2, IMAGE_SIZE / 2), angle, scale)
        matrix[0, 2] += tx
        matrix[1, 2] += ty
        output = cv2.warpAffine(
            output,
            matrix,
            (IMAGE_SIZE, IMAGE_SIZE),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

    if random.random() < 0.35:
        kernel_size = random.choice([2, 3])
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        output = cv2.erode(output, kernel, iterations=1) if random.random() < 0.5 else cv2.dilate(output, kernel, iterations=1)

    if random.random() < 0.35:
        output = cv2.GaussianBlur(output, (3, 3), random.uniform(0.2, 0.9))

    if random.random() < 0.4:
        noise = np.random.normal(0, random.uniform(2.0, 8.0), output.shape).astype(np.float32)
        output = np.clip(output.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    return output


class CaptchaDataset(Dataset):
    def __init__(self, samples, class_to_idx, augment=False):
        self.samples = samples
        self.class_to_idx = class_to_idx
        self.augment = augment

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        img = normalize_character(img, IMAGE_SIZE)
        if self.augment:
            img = augment_image(img)
        img = img.astype('float32') / 255.0
        img = torch.from_numpy(img).unsqueeze(0)
        return img, label


class SimpleCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


def collect_samples(dataset_root: Path, class_names: list[str]):
    class_to_idx = {name: index for index, name in enumerate(class_names)}
    samples = []
    for cls_name, cls_idx in class_to_idx.items():
        cls_dir = dataset_root / cls_name
        if cls_dir.exists():
            for img_path in sorted(cls_dir.glob("*.png")):
                samples.append((img_path, cls_idx))
    return samples, class_to_idx


def evaluate(model, data_loader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            predicted = outputs.argmax(dim=1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    mean_loss = total_loss / max(1, len(data_loader))
    accuracy = 100.0 * correct / max(1, total)
    return mean_loss, accuracy


def train():
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"🚀 استفاده از: {device}")

    dataset_root = DATASET_DIR if DATASET_DIR.exists() and any(DATASET_DIR.glob("*/*.png")) else LABELED_DIR
    samples, class_to_idx = collect_samples(dataset_root, CLASSES)
    if not samples:
        print("❌ هیچ داده‌ای پیدا نشد")
        return

    labels = [label for _, label in samples]
    train_indices, val_indices = train_test_split(
        np.arange(len(samples)),
        test_size=0.2,
        random_state=RANDOM_SEED,
        stratify=labels,
    )

    train_samples = [samples[index] for index in train_indices]
    val_samples = [samples[index] for index in val_indices]
    train_dataset = CaptchaDataset(train_samples, class_to_idx, augment=True)
    val_dataset = CaptchaDataset(val_samples, class_to_idx, augment=False)

    class_counts = Counter(label for _, label in train_samples)
    sample_weights = [1.0 / class_counts[label] for _, label in train_samples]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=sampler)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)

    num_classes = len(class_to_idx)
    model = SimpleCNN(num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=4)

    best_val_loss = float('inf')
    best_accuracy = 0.0
    early_stop_counter = 0
    early_stop_patience = 10

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        train_loss /= max(1, len(train_loader))
        val_loss, accuracy = evaluate(model, val_loader, criterion, device)

        print(f"Epoch {epoch+1}/{EPOCHS} - Loss: {train_loss:.4f} - Val Loss: {val_loss:.4f} - Acc: {accuracy:.2f}%")

        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_accuracy = accuracy
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "classes": list(class_to_idx.keys()),
                    "num_classes": num_classes,
                    "accuracy": best_accuracy,
                    "class_counts": {class_name: sum(1 for _, label in samples if label == index) for class_name, index in class_to_idx.items()},
                },
                MODELS_DIR / "Persian_math_solver_captcha.pth",
            )
            print("✅ مدل ذخیره شد")
            early_stop_counter = 0
        else:
            early_stop_counter += 1

        if early_stop_counter >= early_stop_patience:
            print(f"⏹️ توقف زودهنگام بعد از {epoch + 1} دوره")
            break

    print(f"✅ بهترین دقت اعتبارسنجی: {best_accuracy:.2f}%")

if __name__ == "__main__":
    train()
