import requests
import time
from pathlib import Path
import re

SAVE_DIR = Path("data/raw/captcha_images")
SAVE_DIR.mkdir(parents=True, exist_ok=True)

BASE_URL = "https://barname.utcms.ir"
LOGIN_PAGE = f"{BASE_URL}/Barname/Account/Login"

def download_captchas(count=600):
    session = requests.Session()
    
    for i in range(count):
        try:
            resp = session.get(LOGIN_PAGE, timeout=15, verify=True)
            html = resp.text
            
            match = re.search(r'id="dntCaptchaImg"[^>]*src="([^"]+)"', html)
            if not match:
                match = re.search(r'src="([^"]*DNTCaptchaImage/Show[^"]*)"', html)
            
            if not match:
                print(f"[{i+1}] ❌ تصویر پیدا نشد")
                continue
            
            img_url = match.group(1)
            if img_url.startswith("/"):
                img_url = BASE_URL + img_url
            
            img_resp = session.get(img_url, timeout=15)
            if img_resp.status_code == 200 and len(img_resp.content) > 100:
                save_path = SAVE_DIR / f"captcha_{i+1:04d}.png"
                with open(save_path, "wb") as f:
                    f.write(img_resp.content)
                print(f"[{i+1}/{count}] ✅ {save_path.name}")
            else:
                print(f"[{i+1}] ❌ خطا (status={img_resp.status_code})")
            time.sleep(1.5)
            
        except Exception as e:
            print(f"[{i+1}] ❌ {e}")
            time.sleep(3)
    
    total = len(list(SAVE_DIR.glob("*.png")))
    print(f"\n✅ مجموع: {total} تصویر")

if __name__ == "__main__":
    print("🔄 شروع دانلود...")
    download_captchas(count=600)
