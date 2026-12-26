"""Central configuration, paths, label mappings, and model hyperparameters."""

from __future__ import annotations

import string
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
CACHE_DIR = DATA_DIR / "cache"
MODELS_DIR = ROOT_DIR / "models"
OUTPUTS_DIR = ROOT_DIR / "outputs"
TESTS_DIR = ROOT_DIR / "tests"

for _dir in (RAW_DATA_DIR, CACHE_DIR, MODELS_DIR, OUTPUTS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

SEED = 42
IMAGE_SIZE = 28
CRNN_IMG_HEIGHT = 32

# Standard MNIST / EMNIST intensity normalization (mean, std on [0, 1])
NORM_MEAN = 0.1307
NORM_STD = 0.3081

# Dataset class vocabularies
MNIST_LABELS: list[str] = list(string.digits)  # 0-9 (10 classes)

# EMNIST Balanced (47 classes): merges visually indistinguishable upper/lower pairs
EMNIST_BALANCED_LABELS: list[str] = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghnqrt")

# EMNIST ByClass (62 classes): 0-9, A-Z, a-z
EMNIST_BYCLASS_LABELS: list[str] = list(string.digits + string.ascii_uppercase + string.ascii_lowercase)

# EMNIST Letters (26 classes, 1-indexed in raw torchvision -> shifted to 0-25): A-Z
EMNIST_LETTERS_LABELS: list[str] = list(string.ascii_uppercase)

# CRNN sequence vocabulary: index 0 is reserved for CTC blank
CTC_BLANK_IDX = 0
CTC_BLANK_TOKEN = "<blank>"
# Full printable character set for words & sentences: digits + uppercase + lowercase + space
CRNN_CHARSET: list[str] = list(string.digits + string.ascii_uppercase + string.ascii_lowercase + " ")
CRNN_IDX_TO_CHAR: dict[int, str] = {i + 1: ch for i, ch in enumerate(CRNN_CHARSET)}
CRNN_CHAR_TO_IDX: dict[str, int] = {ch: i + 1 for i, ch in enumerate(CRNN_CHARSET)}
CRNN_NUM_CLASSES = len(CRNN_CHARSET) + 1  # +1 for CTC blank at index 0

DATASET_CONFIGS: dict[str, dict] = {
    "mnist": {
        "name": "MNIST Digits",
        "num_classes": len(MNIST_LABELS),
        "labels": MNIST_LABELS,
        "checkpoint": MODELS_DIR / "mnist_cnn_best.pt",
        "baseline_checkpoint": MODELS_DIR / "mnist_baseline_best.pt",
    },
    "emnist_balanced": {
        "name": "EMNIST Balanced (47 chars)",
        "emnist_split": "balanced",
        "num_classes": len(EMNIST_BALANCED_LABELS),
        "labels": EMNIST_BALANCED_LABELS,
        "checkpoint": MODELS_DIR / "emnist_balanced_cnn_best.pt",
        "baseline_checkpoint": MODELS_DIR / "emnist_balanced_baseline_best.pt",
    },
    "emnist_byclass": {
        "name": "EMNIST ByClass (62 chars)",
        "emnist_split": "byclass",
        "num_classes": len(EMNIST_BYCLASS_LABELS),
        "labels": EMNIST_BYCLASS_LABELS,
        "checkpoint": MODELS_DIR / "emnist_byclass_cnn_best.pt",
        "baseline_checkpoint": MODELS_DIR / "emnist_byclass_baseline_best.pt",
    },
    "emnist_letters": {
        "name": "EMNIST Letters (26 A-Z)",
        "emnist_split": "letters",
        "num_classes": len(EMNIST_LETTERS_LABELS),
        "labels": EMNIST_LETTERS_LABELS,
        "checkpoint": MODELS_DIR / "emnist_letters_cnn_best.pt",
    },
    "crnn_word": {
        "name": "CRNN Word & Sentence Recognizer (BiLSTM + CTC)",
        "num_classes": CRNN_NUM_CLASSES,
        "labels": CRNN_CHARSET,
        "checkpoint": MODELS_DIR / "crnn_word_best.pt",
    },
}
