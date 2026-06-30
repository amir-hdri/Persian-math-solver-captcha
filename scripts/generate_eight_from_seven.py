#!/usr/bin/env python3
import argparse
from pathlib import Path

import cv2


def main():
    parser = argparse.ArgumentParser(description="Generate class 8 from class 7 by 180-degree rotation.")
    parser.add_argument("--data-dir", default="data/labeled", help="Root labeled dataset directory")
    parser.add_argument("--source-class", default="7", help="Source class name")
    parser.add_argument("--target-class", default="8", help="Target class name")
    parser.add_argument("--clear-target", action="store_true", help="Delete existing target class PNG files first")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    source_dir = data_dir / args.source_class
    target_dir = data_dir / args.target_class
    target_dir.mkdir(parents=True, exist_ok=True)

    if args.clear_target:
        for old_file in target_dir.glob("*.png"):
            old_file.unlink()

    source_paths = sorted(source_dir.glob("*.png"))
    if not source_paths:
        print(f"❌ No source PNG found in: {source_dir}")
        return

    created = 0
    for index, source_path in enumerate(source_paths):
        image = cv2.imread(str(source_path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            continue

        rotated = cv2.rotate(image, cv2.ROTATE_180)
        target_path = target_dir / f"from7_rot180_{index:04d}.png"
        cv2.imwrite(str(target_path), rotated)
        created += 1

    print(f"✅ Generated {created} images for class '{args.target_class}' from class '{args.source_class}'")


if __name__ == "__main__":
    main()
