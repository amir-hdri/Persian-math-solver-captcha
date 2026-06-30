"""
Lightweight CNN for Persian CAPTCHA character recognition.
Framework: PyTorch
Classes: 12 (digits 0-9 + operators + and -)
Input: 32x32x1 grayscale
Architecture: Custom LeNet-5 Enhanced
"""

import numpy as np
import torch
import torch.nn as nn

CNN_INPUT_SIZE = (32, 32)
NUM_CLASSES = 12

CLASS_MAP = {
    0: '0', 1: '1', 2: '2', 3: '3', 4: '4',
    5: '5', 6: '6', 7: '7', 8: '8', 9: '9',
    10: '+', 11: '-'
}
CHAR_TO_INDEX = {v: k for k, v in CLASS_MAP.items()}


class PersianDigitCNN(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.2),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.3),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.head(x)
        return x


class DigitCNN:
    def __init__(self, model_path=None):
        self.device = (
            torch.device("mps") if torch.backends.mps.is_available()
            else torch.device("cuda") if torch.cuda.is_available()
            else torch.device("cpu")
        )
        self.model = PersianDigitCNN().to(self.device)
        if model_path:
            self.load(model_path)

    def load(self, path):
        state = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state)
        self.model.eval()

    def save(self, path):
        torch.save(self.model.state_dict(), path)

    @torch.no_grad()
    def predict(self, img):
        self.model.eval()
        t = torch.from_numpy(img).float().div(255.0)
        if t.ndim == 2:
            t = t.unsqueeze(0).unsqueeze(0)
        elif t.ndim == 3:
            t = t.unsqueeze(0)
        t = t.to(self.device)
        logits = self.model(t)
        probs = torch.softmax(logits, dim=1)[0]
        idx = int(probs.argmax())
        return CLASS_MAP[idx], float(probs[idx])

    @torch.no_grad()
    def predict_batch(self, images):
        self.model.eval()
        t = torch.from_numpy(images).float().div(255.0)
        if t.ndim == 3:
            t = t.unsqueeze(1)
        t = t.to(self.device)
        logits = self.model(t)
        probs = torch.softmax(logits, dim=1)
        results = []
        for p in probs:
            idx = int(p.argmax())
            results.append((CLASS_MAP[idx], float(p[idx])))
        return results


def summary():
    model = PersianDigitCNN()
    model.eval()
    print("=" * 60)
    print(f"{'Layer':<35} {'Output Shape':<20} {'Params':>8}")
    print("=" * 60)
    total_params = 0
    x = torch.randn(1, 1, 32, 32)

    with torch.no_grad():
        for name, block in [("block1", model.block1), ("block2", model.block2), ("head", model.head)]:
            for i, layer in enumerate(block):
                x = layer(x)
                params = sum(p.numel() for p in layer.parameters())
                total_params += params
                shape_str = str(list(x.shape))
                lname = f"  {name}.{i} {layer.__class__.__name__}"
                print(f"{lname:<35} {shape_str:<20} {params:>8,}")

    print("=" * 60)
    print(f"")
    print(f">>> Total parameters : {total_params:,}")
    print(f">>> Input size       : 1 x {CNN_INPUT_SIZE[0]} x {CNN_INPUT_SIZE[1]}")
    print(f">>> Number of classes: {NUM_CLASSES}")
    print(f">>> Device           : mps / cuda / cpu")
    return model


if __name__ == "__main__":
    summary()
