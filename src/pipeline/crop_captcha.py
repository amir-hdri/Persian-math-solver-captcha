import cv2
from config import CROPPED_DIR

def crop_captcha(image, x=100, y=200, w=300, h=80):
    return image[y:y+h, x:x+w]

def crop_and_save_all(screenshots):
    CROPPED_DIR.mkdir(parents=True, exist_ok=True)
    captchas = []
    for name, img in screenshots:
        cropped = crop_captcha(img)
        save_path = CROPPED_DIR / name
        cv2.imwrite(str(save_path), cropped)
        captchas.append((name, cropped))
        print(f"  Cropped: {name}")
    print(f"Total: {len(captchas)}")
    return captchas
