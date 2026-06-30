import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import cv2
import numpy as np
from config import MODELS_DIR, LABELED_DIR, CLASSES

def build_templates():
    templates_dir = MODELS_DIR / "templates"
    templates_dir.mkdir(parents=True, exist_ok=True)
    
    for cls in CLASSES:
        class_dir = LABELED_DIR / cls
        if not class_dir.exists():
            print(f"Warning: Folder {cls} does not exist")
            continue
            
        images = list(class_dir.glob("*.png"))
        if not images:
            print(f"Warning: No images found in {cls}")
            continue
            
        templates = []
        for img_path in images:
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                templates.append(img)
        
        if templates:
            avg_template = np.mean(templates, axis=0).astype(np.uint8)
            output_path = templates_dir / f"{cls}.png"
            cv2.imwrite(str(output_path), avg_template)
            print(f"Template {cls}: {len(templates)} samples")

if __name__ == "__main__":
    build_templates()
