import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.solver import CaptchaSolver

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python solve_captcha.py <image_path>")
        sys.exit(1)

    solver = CaptchaSolver()
    result = solver.solve_file(sys.argv[1])
    print(f"Expression: {result.expression}")
    print(f"Answer: {result.answer}")
    print(f"Confidences: {[round(score, 3) for score in result.confidences]}")
