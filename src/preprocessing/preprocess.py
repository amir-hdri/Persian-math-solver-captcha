import cv2
from config import PREPROCESSED_DIR

def preprocess_image(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    denoised = cv2.medianBlur(binary, 3)
    return denoised

def preprocess_and_save_all(captchas):
    PREPROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    processed = []
    for name, img in captchas:
        preprocessed = preprocess_image(img)
        save_path = PREPROCESSED_DIR / name
        cv2.imwrite(str(save_path), preprocessed)
        processed.append((name, preprocessed))
        print(f"  Preprocessed: {name}")
    print(f"Total: {len(processed)}")
    return processed
