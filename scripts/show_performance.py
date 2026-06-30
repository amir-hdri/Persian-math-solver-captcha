import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import cv2
import torch

from config import CLASSES, LABELED_DIR
from src.solver import CaptchaSolver
from src.solver.cnn_solver import segment_captcha


REPORTS_DIR = Path("reports")
REPORTS_DIR.mkdir(exist_ok=True)


def draw_card(image, title, subtitle):
    canvas = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    canvas = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)
    card = cv2.copyMakeBorder(canvas, 8, 52, 8, 8, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cv2.putText(card, title, (10, card.shape[0] - 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2)
    cv2.putText(card, subtitle, (10, card.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 60, 60), 1)
    return card


def main():
    solver = CaptchaSolver()
    raw_paths = sorted(Path("data/raw/captcha_images").glob("*.png"))
    segmentation_hits = sum(1 for path in raw_paths if len(segment_captcha(cv2.imread(str(path)))) == 3)

    class_rows = []
    total = 0
    correct = 0
    for class_name in CLASSES:
        class_dir = LABELED_DIR / class_name
        if not class_dir.exists():
            continue
        class_total = 0
        class_correct = 0
        for image_path in sorted(class_dir.glob("*.png")):
            image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                continue
            predicted, _ = solver.classify_char(cv2.resize(image, (28, 28), interpolation=cv2.INTER_AREA))
            class_total += 1
            class_correct += int(predicted == class_name)
        total += class_total
        correct += class_correct
        accuracy = (class_correct / class_total * 100) if class_total else 0.0
        class_rows.append(f"{class_name:>4}: {class_correct:>3}/{class_total:<3} = {accuracy:5.2f}%")

    solved = 0
    for path in raw_paths:
        result = solver.solve_file(path)
        solved += int(result.answer is not None)

    cards = []
    for path in raw_paths[:12]:
        image = cv2.imread(str(path))
        result = solver.solve(image)
        subtitle = f"conf={','.join(f'{score:.2f}' for score in result.confidences)}"
        cards.append(draw_card(image, f"{path.name}: {result.expression} = {result.answer}", subtitle))

    rows = []
    for index in range(0, len(cards), 3):
        row_cards = cards[index:index + 3]
        target_height = max(card.shape[0] for card in row_cards)
        normalized = [
            cv2.copyMakeBorder(card, 0, target_height - card.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            for card in row_cards
        ]
        rows.append(cv2.hconcat(normalized))
    target_width = max(row.shape[1] for row in rows)
    rows = [
        cv2.copyMakeBorder(row, 0, 0, 0, target_width - row.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255))
        for row in rows
    ]
    preview = cv2.vconcat(rows)
    preview_path = REPORTS_DIR / "performance_preview.png"
    cv2.imwrite(str(preview_path), preview)

    checkpoint = torch.load("models/Persian_math_solver_captcha.pth", map_location="cpu")
    model_accuracy = checkpoint.get("accuracy", 0.0)

    print(f"Model validation accuracy: {model_accuracy:.2f}%")
    print(f"Segmentation success: {segmentation_hits}/{len(raw_paths)} = {segmentation_hits / len(raw_paths) * 100:.2f}%")
    print(f"Character accuracy: {correct}/{total} = {correct / total * 100:.2f}%")
    print(f"Raw solve rate: {solved}/{len(raw_paths)} = {solved / len(raw_paths) * 100:.2f}%")
    print("Per-class accuracy:")
    for row in class_rows:
        print(f"  {row}")
    print(f"Preview image: {preview_path}")


if __name__ == "__main__":
    main()
