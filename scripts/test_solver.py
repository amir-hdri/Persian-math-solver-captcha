import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import cv2
from config import CLASSES, LABELED_DIR
from src.solver.cnn_solver import CaptchaSolver, segment_captcha

def test_solver():
    solver = CaptchaSolver()

    raw_paths = sorted(Path("data/raw/captcha_images").glob("*.png"))
    segmented = sum(1 for path in raw_paths if len(segment_captcha(cv2.imread(str(path)))) == 3)
    print(f"Segmentation: {segmented}/{len(raw_paths)} = {segmented / len(raw_paths) * 100:.2f}%")

    supported = [class_name for class_name in CLASSES if (LABELED_DIR / class_name).exists()]
    correct = 0
    total = 0
    for class_name in supported:
        for image_path in sorted((LABELED_DIR / class_name).glob("*.png")):
            image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                continue
            predicted, _ = solver.classify_char(cv2.resize(image, (28, 28), interpolation=cv2.INTER_AREA))
            total += 1
            correct += int(predicted == class_name)
    print(f"Character accuracy: {correct}/{total} = {correct / total * 100:.2f}%")

    solved = 0
    for path in raw_paths:
        result = solver.solve_file(path)
        solved += int(result.answer is not None)
    print(f"Raw solve rate: {solved}/{len(raw_paths)} = {solved / len(raw_paths) * 100:.2f}%")

if __name__ == "__main__":
    test_solver()
