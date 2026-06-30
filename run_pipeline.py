#!/usr/bin/env python3
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from src.pipeline.load_screenshots import load_all_screenshots
from src.pipeline.crop_captcha import crop_and_save_all
from src.preprocessing.preprocess import preprocess_and_save_all

def run_pipeline():
    print("=" * 50)
    print("   CAPTCHA AI SOLVER - PIPELINE")
    print("=" * 50)
    
    print("\n[STEP 1] Loading screenshots...")
    screenshots = load_all_screenshots()
    if not screenshots:
        print("No screenshots found!")
        return
    
    print("\n[STEP 2] Cropping captcha regions...")
    captchas = crop_and_save_all(screenshots)
    
    print("\n[STEP 3] Preprocessing captchas...")
    processed = preprocess_and_save_all(captchas)
    
    print("\n" + "=" * 50)
    print(f"   Complete! Processed {len(processed)} images")
    print("=" * 50)

if __name__ == "__main__":
    run_pipeline()
