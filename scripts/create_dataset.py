#!/usr/bin/env python3
"""
Interactive labeling tool for CAPTCHA characters.
Shows each segmented character and asks for label.
Saves to data/labeled/{class_name}/
"""
import cv2
import numpy as np
from pathlib import Path
import json
import sys

# === CONFIG ===
CAPTCHA_DIR = Path("data/raw/captcha_images")
OUTPUT_DIR = Path("data/labeled")
LOG_FILE = Path("data/labeling_log.json")
VALID_LABELS = [str(i) for i in range(0, 9)] + ["+"]
WINDOW_NAME = "Label This Character"

def smart_segment(img_path):
    """Segment captcha into exactly 3 characters using smart filtering."""
    img = cv2.imread(str(img_path))
    if img is None:
        return None, None
    
    h_img, w_img = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary)
    
    comps = []
    for i in range(1, num_labels):
        x, y, w, h, area = stats[i]
        if h > h_img * 0.85 or w > w_img * 0.85:
            continue
        if h < 10 or w < 5:
            continue
        if area < 100:
            continue
        aspect = w / h if h > 0 else 0
        if aspect > 4.0 or aspect < 0.15:
            continue
        
        roi = binary[y:y+h, x:x+w]
        comps.append({"x": x, "y": y, "w": w, "h": h, "area": area, "roi": roi})
    
    # Keep top 3 by area, then sort left-to-right
    if len(comps) > 3:
        comps.sort(key=lambda c: c["area"], reverse=True)
        comps = comps[:3]
    
    comps.sort(key=lambda c: c["x"])
    return comps, img


def pad_and_resize(roi, target_size=32):
    """Pad ROI to square and resize to target_size x target_size."""
    h, w = roi.shape[:2]
    max_dim = max(h, w)
    pad_h = (max_dim - h) // 2
    pad_w = (max_dim - w) // 2
    padded = cv2.copyMakeBorder(roi, pad_h, max_dim - h - pad_h,
                                 pad_w, max_dim - w - pad_w,
                                 cv2.BORDER_CONSTANT, value=0)
    resized = cv2.resize(padded, (target_size, target_size), interpolation=cv2.INTER_AREA)
    return resized


def main():
    # Setup output dirs
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for label in VALID_LABELS:
        label_dir = OUTPUT_DIR / ("plus" if label == "+" else label)
        label_dir.mkdir(exist_ok=True)
    
    # Load previous progress
    log = {}
    if LOG_FILE.exists():
        log = json.loads(LOG_FILE.read_text())
    
    # Get all captcha files
    files = sorted(CAPTCHA_DIR.glob("*.png"))
    if not files:
        print(f"ERROR: No images found in {CAPTCHA_DIR}")
        return
    
    # Skip already labeled
    remaining = [f for f in files if f.name not in log]
    
    print(f"Total: {len(files)} | Already labeled: {len(log)} | Remaining: {len(remaining)}")
    print(f"Output: {OUTPUT_DIR.resolve()}")
    print(f"Valid labels: {VALID_LABELS}")
    print("=" * 50)
    print("Controls:")
    print("  - Type label: 0-8, +")
    print("  - 's' = skip character")
    print("  - 'n' = skip entire captcha")
    print("  - 'q' = quit and save")
    print("=" * 50)
    
    labeled_count = sum(len(v) for v in log.values() if isinstance(v, list))
    
    for idx, fpath in enumerate(remaining):
        comps, img_orig = smart_segment(fpath)
        
        if comps is None or len(comps) != 3:
            print(f"[{idx+1}/{len(remaining)}] {fpath.name} -> SKIP (got {len(comps) if comps else 0} components)")
            log[fpath.name] = "skipped"
            continue
        
        print(f"\n[{idx+1}/{len(remaining)}] {fpath.name} -> 3 components")
        
        # Show full captcha
        captcha_display = cv2.resize(img_orig, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
        cv2.imshow("Full CAPTCHA", captcha_display)
        
        labels_this = []
        skip_captcha = False
        quit_all = False
        
        char_names = ["digit1", "operator", "digit2"]
        
        for ci, comp in enumerate(comps):
            roi = comp["roi"]
            processed = pad_and_resize(roi, 32)
            
            # Show zoomed character
            display = cv2.resize(processed, (200, 200), interpolation=cv2.INTER_NEAREST)
            display_bgr = cv2.cvtColor(display, cv2.COLOR_GRAY2BGR)
            
            # Add hint text
            hint = char_names[ci]
            cv2.putText(display_bgr, hint, (5, 190), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.5, (0, 255, 0), 1)
            
            cv2.imshow(WINDOW_NAME, display_bgr)
            
            while True:
                print(f"  [{char_names[ci]}] label (0-8/+/s/n/q): ", end="", flush=True)
                key = cv2.waitKey(0) & 0xFF
                ch = chr(key) if 32 <= key < 127 else ""
                print(ch)
                
                if ch == 'q':
                    quit_all = True
                    break
                elif ch == 'n':
                    skip_captcha = True
                    break
                elif ch == 's':
                    labels_this.append(None)
                    break
                elif ch in VALID_LABELS:
                    labels_this.append(ch)
                    
                    # Save the character image
                    dir_name = "plus" if ch == "+" else ch
                    save_dir = OUTPUT_DIR / dir_name
                    count = len(list(save_dir.glob("*.png")))
                    save_path = save_dir / f"{fpath.stem}_c{ci}_{count:04d}.png"
                    cv2.imwrite(str(save_path), processed)
                    labeled_count += 1
                    break
                else:
                    print(f"    Invalid! Use: 0-8, +, s, n, q")
            
            if quit_all or skip_captcha:
                break
        
        if quit_all:
            log[fpath.name] = labels_this if labels_this else "quit"
            break
        
        log[fpath.name] = labels_this if not skip_captcha else "skipped"
        
        # Save progress every 10 captchas
        if (idx + 1) % 10 == 0:
            LOG_FILE.write_text(json.dumps(log, indent=2, ensure_ascii=False))
            print(f"  💾 Progress saved! ({labeled_count} chars labeled)")
    
    # Final save
    LOG_FILE.write_text(json.dumps(log, indent=2, ensure_ascii=False))
    cv2.destroyAllWindows()
    
    # Print summary
    print(f"\n{'='*50}")
    print(f"DONE! Total characters labeled: {labeled_count}")
    print(f"Distribution:")
    for label in VALID_LABELS:
        dir_name = "plus" if label == "+" else label
        d = OUTPUT_DIR / dir_name
        count = len(list(d.glob("*.png")))
        bar = "█" * (count // 2)
        print(f"  '{label}': {count:>4} {bar}")

if __name__ == "__main__":
    main()
