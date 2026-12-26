"""Exploratory Data Analysis & Image Processing Visual Audit for MNIST, EMNIST, and CRNN strips."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from src.config import DATASET_CONFIGS, OUTPUTS_DIR, SEED
from src.dataset import SyntheticHandwritingSeqDataset, load_raw_arrays, stratified_split_indices
from src.preprocessing import segment_characters


def generate_eda_overview() -> None:
    """Create outputs/eda_overview.png auditing MNIST, EMNIST Balanced, and CRNN strips."""
    x_m, y_m, _, _ = load_raw_arrays("mnist")
    x_e, y_e, _, _ = load_raw_arrays("emnist_balanced")
    x_bc, y_bc, _, _ = load_raw_arrays("emnist_byclass")

    m_labels = DATASET_CONFIGS["mnist"]["labels"]
    e_labels = DATASET_CONFIGS["emnist_balanced"]["labels"]
    bc_labels = DATASET_CONFIGS["emnist_byclass"]["labels"]

    fig = plt.figure(figsize=(15, 11), dpi=150)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.1, 1.2, 1.0], hspace=0.42, wspace=0.25)

    # 1. MNIST class distribution
    ax1 = fig.add_subplot(gs[0, 0])
    counts_m = np.bincount(y_m, minlength=len(m_labels))
    ax1.bar(m_labels, counts_m, color="#38bdf8", edgecolor="#0284c7")
    ax1.set_title("MNIST Train Class Distribution (60,000 digits)", fontweight="bold")
    ax1.set_xlabel("Digit")
    ax1.set_ylabel("Count")
    ax1.grid(axis="y", alpha=0.25)

    # 2. MNIST sample grid
    ax2 = fig.add_subplot(gs[0, 1])
    grid_m = np.zeros((2 * 28, 10 * 28), dtype=np.uint8)
    rng = np.random.default_rng(SEED)
    for col, cls in enumerate(range(10)):
        idxs = np.where(y_m == cls)[0]
        picks = rng.choice(idxs, size=2, replace=False)
        for row, p in enumerate(picks):
            grid_m[row * 28:(row + 1) * 28, col * 28:(col + 1) * 28] = x_m[p]
    ax2.imshow(grid_m, cmap="gray")
    ax2.set_title("MNIST Sample Digits (0–9)", fontweight="bold")
    ax2.set_xticks([c * 28 + 14 for c in range(10)])
    ax2.set_xticklabels(m_labels)
    ax2.set_yticks([])

    # 3. EMNIST Balanced class distribution
    ax3 = fig.add_subplot(gs[1, 0])
    counts_e = np.bincount(y_e, minlength=len(e_labels))
    ax3.bar(range(len(e_labels)), counts_e, color="#a78bfa", width=0.75)
    ax3.set_title("EMNIST Balanced Train Distribution (112,800 chars, 47 classes)", fontweight="bold")
    ax3.set_xticks(range(0, len(e_labels), 2))
    ax3.set_xticklabels([e_labels[i] for i in range(0, len(e_labels), 2)], fontsize=8)
    ax3.set_ylabel("Count")
    ax3.grid(axis="y", alpha=0.25)

    # 4. EMNIST Balanced upright orientation verification grid
    ax4 = fig.add_subplot(gs[1, 1])
    rows_e, cols_e = 4, 12
    grid_e = np.zeros((rows_e * 28, cols_e * 28), dtype=np.uint8)
    for i in range(min(47, rows_e * cols_e)):
        r, c = divmod(i, cols_e)
        idxs = np.where(y_e == i)[0]
        pick = int(rng.choice(idxs))
        grid_e[r * 28:(r + 1) * 28, c * 28:(c + 1) * 28] = x_e[pick]
    ax4.imshow(grid_e, cmap="gray")
    ax4.set_title("EMNIST Balanced (Orientation-Corrected Upright Samples)", fontweight="bold")
    ax4.axis("off")

    # 5. Synthetic CRNN Word & Sentence Strips
    ax5 = fig.add_subplot(gs[2, :])
    tr_idx, _ = stratified_split_indices(y_bc, val_ratio=0.1, seed=SEED)
    seq_ds = SyntheticHandwritingSeqDataset(x_bc[tr_idx[:60000]], y_bc[tr_idx[:60000]], labels=bc_labels, num_samples=10, seed=SEED)
    phrases = ["Hello World", "Task 3 OCR", "Deep Learning", "AI 2026"]
    strips = [seq_ds.render_text_strip(p, seed_override=SEED + i) for i, p in enumerate(phrases)]
    max_w = max(s.shape[1] for s in strips)
    stacked = np.zeros((len(strips) * 40, max_w), dtype=np.float32)
    for i, s in enumerate(strips):
        stacked[i * 40 + 4:i * 40 + 36, :s.shape[1]] = s
    ax5.imshow(stacked, cmap="gray", aspect="auto")
    ax5.set_title("Synthetic Handwritten Word & Sentence Strips for CRNN (CNN + BiLSTM + CTC)", fontweight="bold")
    ax5.set_yticks([i * 40 + 20 for i in range(len(phrases))])
    ax5.set_yticklabels([f'"{p}"' for p in phrases], fontsize=10, fontweight="bold")
    ax5.set_xlabel("Horizontal Time Dimension (Downsampled 4x by CRNN Backbone)")

    fig.suptitle("Handwritten Character & Sequence Recognition — Dataset EDA", fontsize=15, fontweight="bold", y=0.98)
    out_path = OUTPUTS_DIR / "eda_overview.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved EDA overview to {out_path}")


def generate_preprocessing_demo() -> None:
    """Create outputs/preprocessing_demo.png visualizing image processing & segmentation."""
    x_bc, y_bc, _, _ = load_raw_arrays("emnist_byclass")
    bc_labels = DATASET_CONFIGS["emnist_byclass"]["labels"]
    seq_ds = SyntheticHandwritingSeqDataset(x_bc[:50000], y_bc[:50000], labels=bc_labels, num_samples=10, seed=SEED)

    # Render a realistic white-paper scan (dark ink on slightly off-white noisy background)
    strip = seq_ds.render_text_strip("Task 3 AI", seed_override=1234)
    h, w = strip.shape
    paper = np.full((h + 24, w + 24), 238.0, dtype=np.float32)
    paper[12:12 + h, 12:12 + w] -= strip * 200.0
    rng = np.random.default_rng(SEED)
    paper = np.clip(paper + rng.normal(0, 6, paper.shape), 0, 255).astype(np.uint8)

    seg = segment_characters(paper, deskew=True)

    fig, axes = plt.subplots(4, 1, figsize=(12, 8), dpi=150)
    axes[0].imshow(paper, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("1. Raw Input (Dark Ink on Off-White Noisy Background)", fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(seg.inverted_gray, cmap="gray", vmin=0, vmax=255)
    axes[1].set_title("2. Auto-Inverted Grayscale & Background Normalization", fontweight="bold")
    axes[1].axis("off")

    axes[2].imshow(seg.binary_mask, cmap="gray")
    for ch in seg.chars:
        x, y, bw, bh = ch.bbox
        rect = patches.Rectangle((x, y), bw, bh, linewidth=1.6, edgecolor="#38bdf8", facecolor="none")
        axes[2].add_patch(rect)
    axes[2].set_title(f"3. Otsu Binarization, Denoising & Connected-Component Boxes ({len(seg.chars)} chars)", fontweight="bold")
    axes[2].axis("off")

    if seg.chars:
        strip_28 = np.hstack([np.pad(c.patch_28x28, ((0, 0), (2, 2)), constant_values=30) for c in seg.chars])
        axes[3].imshow(strip_28, cmap="gray")
    axes[3].set_title("4. Deskewed & Center-of-Mass Normalized 28x28 Patches", fontweight="bold")
    axes[3].axis("off")

    plt.tight_layout()
    out_path = OUTPUTS_DIR / "preprocessing_demo.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved preprocessing demo to {out_path}")


if __name__ == "__main__":
    generate_eda_overview()
    generate_preprocessing_demo()
