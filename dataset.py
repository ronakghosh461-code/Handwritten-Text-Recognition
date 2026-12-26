"""Dataset loaders for MNIST, EMNIST (balanced/byclass/letters), and synthetic CRNN sequences."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

from src.config import (
    CRNN_CHAR_TO_IDX,
    CRNN_IMG_HEIGHT,
    DATASET_CONFIGS,
    NORM_MEAN,
    NORM_STD,
    RAW_DATA_DIR,
    SEED,
)
from src.preprocessing import fix_emnist_orientation

# Common words & phrases mixed with random strings so CRNN learns both real words and arbitrary sequences
SAMPLE_WORDS: list[str] = [
    "hello", "world", "handwriting", "recognition", "deep", "learning", "neural", "network",
    "python", "torch", "vision", "model", "image", "digit", "alphabet", "character",
    "sequence", "data", "train", "test", "quick", "brown", "fox", "jumps", "over", "lazy", "dog",
    "task", "code", "open", "fast", "smart", "write", "read", "paper", "note", "book",
    "science", "math", "logic", "future", "space", "time", "light", "wave", "matrix",
    "Hello", "World", "Deep", "Learning", "Neural", "Network", "Python", "Vision",
    "AI", "ML", "CNN", "CRNN", "OCR", "MNIST", "EMNIST", "Task3", "2026", "100", "42", "365",
]

SAMPLE_PHRASES: list[str] = [
    "Hello World", "Deep Learning", "Neural Net", "Task 3", "AI 2026",
    "Handwriting OCR", "CNN Model", "Open Source", "Quick Fox", "Good Morning",
    "Read Text", "Write Code", "Test 123", "Data Science", "Vision Lab",
]

ASCENDER_CHARS = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789bdfhklt")
DESCENDER_CHARS = set("gjpqy")


def get_char_transforms(augment: bool) -> transforms.Compose:
    """Return torchvision transform pipeline for 28x28 uint8 PIL images."""
    ops: list[Callable] = []
    if augment:
        ops.append(
            transforms.RandomAffine(
                degrees=10,
                translate=(0.08, 0.08),
                scale=(0.88, 1.12),
                shear=8,
            )
        )
    ops.extend([
        transforms.ToTensor(),
        transforms.Normalize((NORM_MEAN,), (NORM_STD,)),
    ])
    return transforms.Compose(ops)


class CharacterDataset(Dataset):
    """Unified 28x28 character dataset wrapper with EMNIST orientation correction."""

    def __init__(
        self,
        images: np.ndarray,
        targets: np.ndarray,
        transform: Callable | None = None,
    ) -> None:
        self.images = images  # uint8 (N, 28, 28), upright
        self.targets = targets.astype(np.int64)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        img_arr = self.images[idx]
        pil_img = Image.fromarray(img_arr, mode="L")
        if self.transform is not None:
            tensor = self.transform(pil_img)
        else:
            tensor = torch.from_numpy(img_arr).float().unsqueeze(0) / 255.0
            tensor = (tensor - NORM_MEAN) / NORM_STD
        return tensor, int(self.targets[idx])


def load_raw_arrays(dataset_name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Download/load (train_imgs, train_labels, test_imgs, test_labels) upright uint8 arrays."""
    if dataset_name not in ("mnist", "emnist_balanced", "emnist_byclass", "emnist_letters"):
        raise ValueError(f"Unsupported character dataset: {dataset_name}")

    if dataset_name == "mnist":
        tr = datasets.MNIST(root=str(RAW_DATA_DIR), train=True, download=True)
        te = datasets.MNIST(root=str(RAW_DATA_DIR), train=False, download=True)
        x_tr = tr.data.numpy().astype(np.uint8)
        y_tr = tr.targets.numpy().astype(np.int64)
        x_te = te.data.numpy().astype(np.uint8)
        y_te = te.targets.numpy().astype(np.int64)
        return x_tr, y_tr, x_te, y_te

    split = DATASET_CONFIGS[dataset_name]["emnist_split"]
    tr = datasets.EMNIST(root=str(RAW_DATA_DIR), split=split, train=True, download=True)
    te = datasets.EMNIST(root=str(RAW_DATA_DIR), split=split, train=False, download=True)
    x_tr = fix_emnist_orientation(tr.data.numpy().astype(np.uint8))
    y_tr = tr.targets.numpy().astype(np.int64)
    x_te = fix_emnist_orientation(te.data.numpy().astype(np.uint8))
    y_te = te.targets.numpy().astype(np.int64)

    # EMNIST 'letters' in torchvision uses 1..26 labels -> shift to 0..25
    if split == "letters":
        y_tr = y_tr - 1
        y_te = y_te - 1

    return x_tr, y_tr, x_te, y_te


def stratified_split_indices(targets: np.ndarray, val_ratio: float = 0.1, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """Split indices stratified by class label."""
    rng = np.random.default_rng(seed)
    train_idx: list[np.ndarray] = []
    val_idx: list[np.ndarray] = []
    for cls in np.unique(targets):
        cls_indices = np.where(targets == cls)[0]
        rng.shuffle(cls_indices)
        n_val = max(1, int(round(len(cls_indices) * val_ratio)))
        val_idx.append(cls_indices[:n_val])
        train_idx.append(cls_indices[n_val:])
    tr_all = np.concatenate(train_idx)
    va_all = np.concatenate(val_idx)
    rng.shuffle(tr_all)
    rng.shuffle(va_all)
    return tr_all, va_all


def build_char_dataloaders(
    dataset_name: str,
    batch_size: int = 256,
    val_ratio: float = 0.1,
    max_train_samples: int | None = None,
    seed: int = SEED,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Create train, validation, and untouched test DataLoaders for MNIST or EMNIST."""
    x_tr, y_tr, x_te, y_te = load_raw_arrays(dataset_name)
    tr_idx, va_idx = stratified_split_indices(y_tr, val_ratio=val_ratio, seed=seed)

    if max_train_samples is not None and len(tr_idx) > max_train_samples:
        # Stratified subsample for fast CPU iteration if requested
        rng = np.random.default_rng(seed)
        ratio = max_train_samples / len(tr_idx)
        sub_parts = []
        sub_y = y_tr[tr_idx]
        for cls in np.unique(sub_y):
            cls_pos = tr_idx[sub_y == cls]
            rng.shuffle(cls_pos)
            keep = max(1, int(round(len(cls_pos) * ratio)))
            sub_parts.append(cls_pos[:keep])
        tr_idx = np.concatenate(sub_parts)
        rng.shuffle(tr_idx)

    train_ds = CharacterDataset(x_tr[tr_idx], y_tr[tr_idx], transform=get_char_transforms(augment=True))
    val_ds = CharacterDataset(x_tr[va_idx], y_tr[va_idx], transform=get_char_transforms(augment=False))
    test_ds = CharacterDataset(x_te, y_te, transform=get_char_transforms(augment=False))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, val_loader, test_loader


class SyntheticHandwritingSeqDataset(Dataset):
    """Generates realistic handwritten word and multi-word sentence strips from EMNIST ByClass.

    Each sample is composed dynamically from real handwritten character specimens
    arranged along a baseline with natural proportional heights (ascenders/x-height/descenders),
    kerning, slant jitter, and spaces so the CRNN learns sequence modeling & CTC alignment.
    """

    def __init__(
        self,
        images: np.ndarray,
        targets: np.ndarray,
        labels: list[str],
        num_samples: int = 24000,
        seed: int = SEED,
        augment: bool = True,
    ) -> None:
        self.num_samples = num_samples
        self.seed = seed
        self.augment = augment
        self.labels = labels

        # Build fast lookup from character -> indices in images
        self.char_bank: dict[str, np.ndarray] = {}
        for idx, ch in enumerate(labels):
            cls_indices = np.where(targets == idx)[0]
            if len(cls_indices) > 0:
                self.char_bank[ch] = cls_indices

        self.images = images
        self.available_chars = [c for c in CRNN_CHAR_TO_IDX if c != " " and c in self.char_bank]
        self._rng = random.Random(seed)

    def __len__(self) -> int:
        return self.num_samples

    def _sample_text(self, rng: random.Random) -> str:
        mode = rng.random()
        if mode < 0.30:
            # 2-word sentence/phrase
            if rng.random() < 0.4:
                return rng.choice(SAMPLE_PHRASES)
            w1 = rng.choice(SAMPLE_WORDS)
            w2 = rng.choice(SAMPLE_WORDS)
            return f"{w1} {w2}"
        if mode < 0.58:
            # Single real word or number
            return rng.choice(SAMPLE_WORDS)
        if mode < 0.78:
            # Random alphanumeric word (4..9 chars) ensuring rare chars get full training signal
            length = rng.randint(4, 9)
            return "".join(rng.choice(self.available_chars) for _ in range(length))
        # Multi-part random phrase with space (e.g., "Ab3 xY9")
        len1 = rng.randint(2, 5)
        len2 = rng.randint(2, 5)
        p1 = "".join(rng.choice(self.available_chars) for _ in range(len1))
        p2 = "".join(rng.choice(self.available_chars) for _ in range(len2))
        return f"{p1} {p2}"

    def _render_glyph(self, ch: str, rng: random.Random) -> tuple[np.ndarray, int]:
        """Crop a real EMNIST glyph and scale to realistic baseline height."""
        pool = self.char_bank[ch]
        raw = self.images[int(pool[rng.randrange(len(pool))])]
        ys, xs = np.where(raw > 20)
        if len(ys) == 0:
            crop = raw
        else:
            crop = raw[int(ys.min()):int(ys.max()) + 1, int(xs.min()):int(xs.max()) + 1]

        ch_px, cw_px = crop.shape
        if ch in ASCENDER_CHARS:
            target_h = rng.randint(20, 24)
            y_base_bottom = 26
        elif ch in DESCENDER_CHARS:
            target_h = rng.randint(18, 22)
            y_base_bottom = 30
        else:
            target_h = rng.randint(14, 18)
            y_base_bottom = 26

        scale = target_h / float(max(1, ch_px))
        new_w = max(5, min(28, int(round(cw_px * scale * rng.uniform(0.9, 1.12)))))
        pil_glyph = Image.fromarray(crop).resize((new_w, target_h), Image.Resampling.BICUBIC)
        if self.augment:
            angle = rng.uniform(-7.0, 7.0)
            pil_glyph = pil_glyph.rotate(angle, resample=Image.Resampling.BILINEAR, expand=True)

        glyph_arr = np.asarray(pil_glyph, dtype=np.float32)
        if self.augment:
            glyph_arr = glyph_arr * rng.uniform(0.85, 1.15)
        glyph_arr = np.clip(glyph_arr, 0, 255)
        y_top = y_base_bottom - glyph_arr.shape[0] + rng.randint(-1, 1)
        y_top = max(1, min(CRNN_IMG_HEIGHT - glyph_arr.shape[0] - 1, y_top))
        return glyph_arr, y_top

    def render_text_strip(self, text: str, seed_override: int | None = None) -> np.ndarray:
        """Render a given text string into a (32, W) float32 [0, 1] strip."""
        rng = random.Random(seed_override) if seed_override is not None else self._rng
        glyphs: list[tuple[np.ndarray | None, int, int]] = []
        total_w = rng.randint(6, 10)  # left margin

        for idx, ch in enumerate(text):
            if ch == " ":
                space_w = rng.randint(10, 16)
                glyphs.append((None, 0, space_w))
                total_w += space_w
                continue
            if ch not in self.char_bank:
                continue
            g_arr, y_top = self._render_glyph(ch, rng)
            kerning = rng.randint(-1, 4) if idx > 0 and text[idx - 1] != " " else 0
            glyphs.append((g_arr, y_top, kerning))
            total_w += g_arr.shape[1] + kerning

        total_w += rng.randint(6, 10)  # right margin
        padded_w = max(32, int(np.ceil(total_w / 4.0) * 4))
        canvas = np.zeros((CRNN_IMG_HEIGHT, padded_w), dtype=np.float32)

        cursor_x = rng.randint(6, 9)
        for item, y_top, offset in glyphs:
            if item is None:
                cursor_x += offset
                continue
            cursor_x = max(1, cursor_x + offset)
            gh, gw = item.shape
            if cursor_x + gw >= padded_w:
                break
            patch = canvas[y_top:y_top + gh, cursor_x:cursor_x + gw]
            canvas[y_top:y_top + gh, cursor_x:cursor_x + gw] = np.maximum(patch, item)
            cursor_x += gw

        if self.augment and rng.random() < 0.35:
            noise = np.random.default_rng(rng.randrange(1_000_000)).normal(0.0, 4.0, canvas.shape).astype(np.float32)
            canvas = np.clip(canvas + noise, 0.0, 255.0)

        return (canvas / 255.0).astype(np.float32)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        # Deterministic per-index RNG for validation/test, varied for train
        local_rng = random.Random(self.seed + idx if not self.augment else self.seed + idx * 997 + self._rng.randrange(10000))
        text = self._sample_text(local_rng)
        strip_01 = self.render_text_strip(text, seed_override=local_rng.randrange(10_000_000))
        norm = (strip_01 - NORM_MEAN) / NORM_STD
        tensor = torch.from_numpy(norm).unsqueeze(0)  # (1, 32, W)
        target_ids = torch.tensor([CRNN_CHAR_TO_IDX[c] for c in text if c in CRNN_CHAR_TO_IDX], dtype=torch.long)
        return tensor, target_ids, text


def crnn_collate_fn(batch: list[tuple[torch.Tensor, torch.Tensor, str]]):
    """Pad variable-width CRNN strips to max width in batch (multiple of 4)."""
    imgs, targets, texts = zip(*batch)
    max_w = max(img.shape[2] for img in imgs)
    max_w = int(np.ceil(max_w / 4.0) * 4)
    pad_val = -NORM_MEAN / NORM_STD

    padded_imgs = torch.full((len(imgs), 1, CRNN_IMG_HEIGHT, max_w), fill_value=pad_val, dtype=torch.float32)
    input_lengths = torch.zeros(len(imgs), dtype=torch.long)
    for i, img in enumerate(imgs):
        w = img.shape[2]
        padded_imgs[i, :, :, :w] = img
        # CNN downsamples width by factor of 4
        input_lengths[i] = w // 4

    target_lengths = torch.tensor([len(t) for t in targets], dtype=torch.long)
    targets_concat = torch.cat(targets, dim=0)
    return padded_imgs, targets_concat, input_lengths, target_lengths, list(texts)


def build_crnn_dataloaders(
    batch_size: int = 64,
    train_samples: int = 24000,
    val_samples: int = 2400,
    test_samples: int = 3000,
    seed: int = SEED,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Build synthetic CRNN word/sentence train, val, and test DataLoaders from EMNIST ByClass."""
    x_tr, y_tr, x_te, y_te = load_raw_arrays("emnist_byclass")
    labels = DATASET_CONFIGS["emnist_byclass"]["labels"]
    tr_idx, va_idx = stratified_split_indices(y_tr, val_ratio=0.1, seed=seed)

    train_ds = SyntheticHandwritingSeqDataset(
        x_tr[tr_idx], y_tr[tr_idx], labels=labels, num_samples=train_samples, seed=seed, augment=True
    )
    val_ds = SyntheticHandwritingSeqDataset(
        x_tr[va_idx], y_tr[va_idx], labels=labels, num_samples=val_samples, seed=seed + 100_000, augment=False
    )
    test_ds = SyntheticHandwritingSeqDataset(
        x_te, y_te, labels=labels, num_samples=test_samples, seed=seed + 200_000, augment=False
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=crnn_collate_fn, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=crnn_collate_fn, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, collate_fn=crnn_collate_fn, num_workers=0)
    return train_loader, val_loader, test_loader
