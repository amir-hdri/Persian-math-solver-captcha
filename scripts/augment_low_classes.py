#!/usr/bin/env python3
import argparse
import random
from pathlib import Path

import cv2
import numpy as np


TARGET_SIZE = 28


def normalize_character(image: np.ndarray, target_size: int = TARGET_SIZE) -> np.ndarray:
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    points = cv2.findNonZero(binary)
    if points is None:
        return cv2.resize(gray, (target_size, target_size), interpolation=cv2.INTER_AREA)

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
    return cv2.resize(padded, (target_size, target_size), interpolation=cv2.INTER_AREA)


def augment_variant(image: np.ndarray) -> np.ndarray:
    output = image.copy()
    angle = random.uniform(-16.0, 16.0)
    scale = random.uniform(0.85, 1.15)
    tx = random.uniform(-2.5, 2.5)
    ty = random.uniform(-2.5, 2.5)
    matrix = cv2.getRotationMatrix2D((TARGET_SIZE / 2, TARGET_SIZE / 2), angle, scale)
    matrix[0, 2] += tx
    matrix[1, 2] += ty
    output = cv2.warpAffine(
        output,
        matrix,
        (TARGET_SIZE, TARGET_SIZE),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    if random.random() < 0.5:
        kernel_size = random.choice([2, 3])
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        output = cv2.erode(output, kernel, iterations=1) if random.random() < 0.5 else cv2.dilate(output, kernel, iterations=1)

    if random.random() < 0.35:
        output = cv2.GaussianBlur(output, (3, 3), random.uniform(0.2, 1.0))

    if random.random() < 0.45:
        noise = np.random.normal(0, random.uniform(2.0, 10.0), output.shape).astype(np.float32)
        output = np.clip(output.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    return output


def augment_class(class_dir: Path, target_count: int):
    originals = sorted(class_dir.glob("*.png"))
    if not originals:
        print(f"⚠️ کلاس {class_dir.name}: تصویر پایه پیدا نشد")
        return 0

    normalized = []
    for image_path in originals:
        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            continue
        normalized.append(normalize_character(image))

    if not normalized:
        print(f"⚠️ کلاس {class_dir.name}: تصاویر خوانده نشد")
        return 0

    existing_count = len(list(class_dir.glob("*.png")))
    if existing_count >= target_count:
        print(f"✅ کلاس {class_dir.name}: تعداد فعلی {existing_count} >= هدف {target_count}")
        return 0

    created = 0
    index = 0
    while existing_count + created < target_count:
        base = normalized[index % len(normalized)]
        variant = augment_variant(base)
        save_path = class_dir / f"aug_{class_dir.name}_{existing_count + created:04d}.png"
        cv2.imwrite(str(save_path), variant)
        created += 1
        index += 1

    print(f"✅ کلاس {class_dir.name}: {created} نمونه جدید ساخته شد (مجموع: {existing_count + created})")
    return created


def main():
    parser = argparse.ArgumentParser(description="Augment class images up to a target count.")
    parser.add_argument("--data-dir", default="data/labeled", help="Path to labeled dataset directory")
    parser.add_argument("--classes", nargs="+", default=["6", "7"], help="Class names to augment")
    parser.add_argument("--target-count", type=int, default=180, help="Target number of images per class")
    parser.add_argument(
        "--auto-balance",
        action="store_true",
        help="If enabled, target count is set to the max count among selected classes (or --target-count if larger).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    data_dir = Path(args.data_dir)
    classes = args.classes

    if args.auto_balance:
        counts = {}
        for class_name in classes:
            class_dir = data_dir / class_name
            counts[class_name] = len(list(class_dir.glob("*.png"))) if class_dir.exists() else 0
        dynamic_target = max(counts.values()) if counts else args.target_count
        args.target_count = max(args.target_count, dynamic_target)
        print(f"🎛️ auto-balance target count: {args.target_count}")

    created_total = 0
    for class_name in classes:
        class_dir = data_dir / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        created_total += augment_class(class_dir, args.target_count)

    print(f"🎯 مجموع نمونه‌های تولیدشده: {created_total}")


if __name__ == "__main__":
    main()
