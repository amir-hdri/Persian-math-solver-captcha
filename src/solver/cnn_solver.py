from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

from config import CLASSES, MODELS_DIR


SUPPORTED_CLASSES = tuple(CLASSES)
VALUE_MAP = {"0": 0, "1": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8}


def pad_and_resize(roi: np.ndarray, target_size: int = 28) -> np.ndarray:
    height, width = roi.shape[:2]
    max_dim = max(height, width)
    pad_top = (max_dim - height) // 2
    pad_bottom = max_dim - height - pad_top
    pad_left = (max_dim - width) // 2
    pad_right = max_dim - width - pad_left
    padded = cv2.copyMakeBorder(
        roi,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        cv2.BORDER_CONSTANT,
        value=0,
    )
    return cv2.resize(padded, (target_size, target_size), interpolation=cv2.INTER_AREA)


def normalize_character(image: np.ndarray, target_size: int = 28) -> np.ndarray:
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    points = cv2.findNonZero(binary)
    if points is None:
        return cv2.resize(gray, (target_size, target_size), interpolation=cv2.INTER_AREA)

    x, y, width, height = cv2.boundingRect(points)
    roi = binary[y : y + height, x : x + width]
    return pad_and_resize(roi, target_size=target_size)


def segment_captcha(image: np.ndarray) -> list[np.ndarray]:
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    binary = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)),
    )

    height, width = binary.shape[:2]
    count, _, stats, _ = cv2.connectedComponentsWithStats(binary)
    components: list[tuple[int, np.ndarray]] = []

    for index in range(1, count):
        x, y, comp_width, comp_height, area = stats[index]
        if comp_height > height * 0.85 or comp_width > width * 0.85:
            continue
        if comp_height < 10 or comp_width < 5 or area < 100:
            continue
        aspect_ratio = comp_width / comp_height if comp_height else 0
        if aspect_ratio > 4.0 or aspect_ratio < 0.15:
            continue

        roi = binary[y : y + comp_height, x : x + comp_width]
        components.append((x, pad_and_resize(roi)))

    components.sort(key=lambda item: item[0])
    if len(components) > 3:
        components = sorted(components, key=lambda item: int(np.count_nonzero(item[1])), reverse=True)[:3]
        components.sort(key=lambda item: item[0])
    return [roi for _, roi in components]


class SimpleCNN(nn.Module):
    def __init__(self, num_classes: int):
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
            nn.Linear(128, num_classes),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        features = self.features(inputs)
        return self.classifier(features)


class ModelClassifier:
    def __init__(self, model_path: Path):
        self.device = (
            torch.device("mps")
            if torch.backends.mps.is_available()
            else torch.device("cuda")
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
        checkpoint = torch.load(model_path, map_location=self.device)
        if isinstance(checkpoint, dict) and "model_state" in checkpoint:
            state_dict = checkpoint["model_state"]
            self.classes = list(checkpoint.get("classes", SUPPORTED_CLASSES))
        else:
            state_dict = checkpoint
            self.classes = list(SUPPORTED_CLASSES)

        output_keys = [key for key in state_dict if key.endswith("weight") and key.startswith("classifier.")]
        if not output_keys:
            raise KeyError("No classifier weights found in checkpoint.")
        num_classes = state_dict[sorted(output_keys)[-1]].shape[0]
        if len(self.classes) != num_classes:
            self.classes = list(SUPPORTED_CLASSES[:num_classes])

        self.model = SimpleCNN(num_classes).to(self.device)
        self.model.load_state_dict(state_dict)
        self.model.eval()

    @torch.no_grad()
    def predict_scores(self, image: np.ndarray) -> dict[str, float]:
        normalized = normalize_character(image, 28)
        tensor = torch.from_numpy(normalized).float().div(255.0).unsqueeze(0).unsqueeze(0).to(self.device)
        logits = self.model(tensor)
        probabilities = torch.softmax(logits, dim=1)[0]
        return {class_name: float(probabilities[index]) for index, class_name in enumerate(self.classes)}

    def predict(self, image: np.ndarray) -> tuple[str, float]:
        scores = self.predict_scores(image)
        label = max(scores, key=scores.get)
        return label, scores[label]


class TemplateClassifier:
    def __init__(self, templates_dir: Path):
        self.templates: dict[str, np.ndarray] = {}
        for class_name in SUPPORTED_CLASSES:
            template_path = templates_dir / f"{class_name}.png"
            image = cv2.imread(str(template_path), cv2.IMREAD_GRAYSCALE)
            if image is not None:
                self.templates[class_name] = cv2.resize(image, (28, 28), interpolation=cv2.INTER_AREA)

    def predict_scores(self, image: np.ndarray) -> dict[str, float]:
        normalized = normalize_character(image, 28)
        scores: dict[str, float] = {}
        for class_name, template in self.templates.items():
            scores[class_name] = float(cv2.matchTemplate(normalized, template, cv2.TM_CCOEFF_NORMED)[0][0])
        return scores

    def predict(self, image: np.ndarray) -> tuple[str, float]:
        scores = self.predict_scores(image)
        label = max(scores, key=scores.get)
        return label, scores[label]


@dataclass
class SolveResult:
    expression: str
    answer: int | None
    characters: list[str]
    confidences: list[float]


class CaptchaSolver:
    def __init__(self, model_path: Path | None = None):
        resolved_model = model_path or (MODELS_DIR / "Persian_math_solver_captcha.pth")
        self.classifier = ModelClassifier(resolved_model) if resolved_model.exists() else TemplateClassifier(MODELS_DIR / "templates")

    @staticmethod
    def _normalize_scores(scores: dict[str, float]) -> dict[str, float]:
        normalized: dict[str, float] = {}
        for label, score in scores.items():
            key = "plus" if label == "+" else label
            normalized[key] = max(score, normalized.get(key, float("-inf")))
        return normalized

    def classify_char(self, image: np.ndarray, allowed_classes: tuple[str, ...] | None = None) -> tuple[str, float]:
        scores = self._normalize_scores(self.classifier.predict_scores(image))
        if allowed_classes:
            scores = {label: score for label, score in scores.items() if label in allowed_classes}
        label = max(scores, key=scores.get)
        confidence = scores[label]
        return label, confidence

    def solve(self, image: np.ndarray) -> SolveResult:
        characters = segment_captcha(image)
        labels: list[str] = []
        confidences: list[float] = []

        allowed_by_position = (tuple(VALUE_MAP.keys()), ("plus",), tuple(VALUE_MAP.keys()))
        for index, character in enumerate(characters):
            allowed_classes = allowed_by_position[index] if index < len(allowed_by_position) else None
            label, confidence = self.classify_char(character, allowed_classes)
            labels.append(label)
            confidences.append(confidence)

        answer = None
        if len(labels) == 3 and labels[1] == "plus" and labels[0] in VALUE_MAP and labels[2] in VALUE_MAP:
            answer = VALUE_MAP[labels[0]] + VALUE_MAP[labels[2]]

        expression = "".join("+" if label == "plus" else label for label in labels)
        return SolveResult(expression=expression, answer=answer, characters=labels, confidences=confidences)

    def solve_file(self, image_path: str | Path) -> SolveResult:
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")
        return self.solve(image)
