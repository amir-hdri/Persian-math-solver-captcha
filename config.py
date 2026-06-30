from pathlib import Path

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
LABELED_DIR = DATA_DIR / "labeled"
MODELS_DIR = BASE_DIR / "models"
LOGS_DIR = BASE_DIR / "logs"

SCREENSHOT_DIR = RAW_DIR / "screenshots"
CROPPED_DIR = RAW_DIR / "cropped_captchas"
PREPROCESSED_DIR = PROCESSED_DIR / "preprocessed"
SEGMENTED_DIR = PROCESSED_DIR / "segmented"
DIGITS_DIR = PROCESSED_DIR / "digits"
DATASET_DIR = PROCESSED_DIR / "dataset"

# Classes for training (digits 0-8 and plus operator)
CLASSES = ['0', '1', '2', '3', '4', '5', '6', '7', '8', 'plus']

IMAGE_SIZE = (200, 32)
DIGIT_SIZE = (28, 28)
BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 0.001
