"""Unit and integration tests for image processing, models, and CTC decoding."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

from src.config import CRNN_IDX_TO_CHAR, CRNN_NUM_CLASSES
from src.models import BaselineCNN, CharCNN, HandwritingCRNN, ctc_beam_search_decode, ctc_greedy_decode
from src.preprocessing import (
    auto_invert_to_white_on_black,
    binarize_handwriting,
    deskew_image,
    fix_emnist_orientation,
    normalize_to_28x28,
    otsu_threshold,
    prepare_crnn_strip,
    segment_characters,
)


def _draw_two_word_canvas() -> np.ndarray:
    """Create a synthetic dark-ink-on-white-paper two-word image."""
    img = Image.new("L", (240, 70), color=250)
    draw = ImageDraw.Draw(img)
    # Word 1: "1 0" (drawn as vertical bar + oval)
    draw.rectangle([20, 15, 25, 52], fill=20)
    draw.ellipse([38, 16, 56, 52], outline=20, width=4)
    # Space gap -> Word 2: "H"
    draw.rectangle([110, 15, 115, 52], fill=20)
    draw.rectangle([130, 15, 135, 52], fill=20)
    draw.rectangle([110, 31, 135, 36], fill=20)
    return np.asarray(img, dtype=np.uint8)


def test_fix_emnist_orientation_transposes_spatial_axes() -> None:
    arr = np.arange(2 * 28 * 28, dtype=np.uint8).reshape(2, 28, 28)
    fixed = fix_emnist_orientation(arr)
    assert fixed.shape == (2, 28, 28)
    assert np.array_equal(fixed[0], arr[0].T)
    assert np.array_equal(fixed[1], arr[1].T)


def test_auto_invert_and_otsu() -> None:
    canvas = _draw_two_word_canvas()
    inv = auto_invert_to_white_on_black(canvas)
    # Background should now be dark (~0) and strokes bright (>150)
    assert np.median(inv) < 20
    assert inv.max() > 180
    thresh = otsu_threshold(inv)
    assert 30 < thresh < 220
    mask = binarize_handwriting(inv)
    assert set(np.unique(mask)).issubset({0, 255})
    assert (mask > 0).sum() > 100


def test_normalize_to_28x28_centers_mass() -> None:
    blank = np.zeros((64, 64), dtype=np.uint8)
    blank[8:28, 40:46] = 255  # off-center vertical stroke
    patch = normalize_to_28x28(blank, deskew=False)
    assert patch.shape == (28, 28)
    assert patch.dtype == np.uint8
    ys, xs = np.where(patch > 50)
    assert 9.0 <= ys.mean() <= 18.0
    assert 9.0 <= xs.mean() <= 18.0


def test_deskew_preserves_shape_and_dtype() -> None:
    arr = np.zeros((32, 32), dtype=np.uint8)
    for y in range(6, 26):
        x = min(30, max(1, 10 + (y - 6) // 2))
        arr[y, x:x + 3] = 255
    out = deskew_image(arr)
    assert out.shape == (32, 32)
    assert out.dtype == np.uint8
    assert out.max() > 0


def test_segment_characters_detects_words_and_spaces() -> None:
    canvas = _draw_two_word_canvas()
    seg = segment_characters(canvas, deskew=True)
    # Expect 3 glyphs ('1', '0', 'H') with space_before=True on the 3rd glyph
    assert len(seg.chars) == 3
    assert seg.chars[0].space_before is False
    assert seg.chars[2].space_before is True
    for c in seg.chars:
        assert c.patch_28x28.shape == (28, 28)


def test_prepare_crnn_strip_output_dimensions() -> None:
    canvas = _draw_two_word_canvas()
    strip, meta = prepare_crnn_strip(canvas)
    assert meta["empty"] is False
    assert strip.shape[0] == 32
    assert strip.shape[1] % 4 == 0
    assert 0.0 <= strip.min() <= strip.max() <= 1.0


def test_models_forward_and_ctc_decoders() -> None:
    x = torch.randn(4, 1, 28, 28)
    assert BaselineCNN(10)(x).shape == (4, 10)
    assert CharCNN(47)(x).shape == (4, 47)

    crnn = HandwritingCRNN(CRNN_NUM_CLASSES)
    seq_in = torch.randn(2, 1, 32, 128)
    log_probs = crnn(seq_in)
    assert log_probs.shape == (32, 2, CRNN_NUM_CLASSES)

    # Synthetic deterministic CTC logits spelling "A B"
    t_steps = 10
    lp = torch.full((t_steps, 1, CRNN_NUM_CLASSES), -20.0)
    a_idx = next(k for k, v in CRNN_IDX_TO_CHAR.items() if v == "A")
    sp_idx = next(k for k, v in CRNN_IDX_TO_CHAR.items() if v == " ")
    b_idx = next(k for k, v in CRNN_IDX_TO_CHAR.items() if v == "B")
    seq = [a_idx, a_idx, 0, sp_idx, 0, b_idx, b_idx, 0, 0, 0]
    for t, tok in enumerate(seq):
        lp[t, 0, tok] = -0.01

    greedy_text, conf, spans = ctc_greedy_decode(lp, CRNN_IDX_TO_CHAR)[0]
    assert greedy_text == "A B"
    assert conf > 0.9
    assert len(spans) == 3

    beam_text, _ = ctc_beam_search_decode(lp[:, 0, :], CRNN_IDX_TO_CHAR, beam_width=4)
    assert beam_text == "A B"


def test_shadow_removal_and_thin_stroke_preservation() -> None:
    # Simulate an unevenly lit paper photo (bright left side 245, shadowed right side 110)
    h, w = 120, 260
    x_grad = np.linspace(245, 110, w, dtype=np.float32)[None, :]
    paper = np.repeat(x_grad, h, axis=0)
    # Draw dark ink '1' in bright region and '0' in shadowed region
    paper[25:95, 45:51] = 30.0
    yy, xx = np.ogrid[:h, :w]
    ring = ((yy - 60) ** 2 / (32 ** 2) + (xx - 190) ** 2 / (20 ** 2))
    paper[(ring >= 0.72) & (ring <= 1.25)] = 25.0

    seg = segment_characters(paper.astype(np.uint8), deskew=True)
    assert len(seg.chars) == 2

    # Thin 2px stroke on a 160x160 canvas should remain visible after 28x28 normalization
    thin = np.zeros((160, 160), dtype=np.uint8)
    thin[20:140, 79:81] = 255
    patch = normalize_to_28x28(thin, deskew=False)
    assert (patch > 60).sum() >= 18


def test_paper_on_dark_textured_table_isolation() -> None:
    # Dark textured table (80..120) with a bright white paper sheet (210) containing 2 strokes
    rng = np.random.default_rng(42)
    scene = rng.integers(75, 125, size=(200, 300), dtype=np.uint8)
    scene[30:170, 40:260] = 215
    # Two dark pen strokes on the paper
    scene[65:135, 95:102] = 35
    scene[65:135, 175:182] = 35
    scene[65:72, 175:205] = 35
    scene[128:135, 175:205] = 35
    scene[65:135, 198:205] = 35

    seg = segment_characters(scene, deskew=True)
    assert len(seg.chars) == 2
