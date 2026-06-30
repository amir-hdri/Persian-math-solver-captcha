import cv2
from pathlib import Path
from config import SCREENSHOT_DIR

def load_all_screenshots():
    screenshots = []
    for img_path in SCREENSHOT_DIR.glob("*.png"):
        img = cv2.imread(str(img_path))
        if img is not None:
            screenshots.append((img_path.name, img))
            print(f"  Loaded: {img_path.name}")
    print(f"Total: {len(screenshots)}")
    return screenshots
