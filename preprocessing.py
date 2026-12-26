"""Image processing pipeline for handwritten character and sequence recognition.

Includes:
  - EMNIST orientation correction (transpose fix for IDX storage order)
  - Grayscale normalization & automatic ink/paper polarity detection
  - Otsu & local adaptive thresholding + connected-component denoising
  - Moment-based slant deskewing
  - MNIST/EMNIST canonical 28x28 centering (20x20 fit + center-of-mass shift)
  - Multi-line & word/character segmentation with space-gap detection
  - CRNN strip preparation (aspect-preserving height=32 scaling)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage

from src.config import CRNN_IMG_HEIGHT, IMAGE_SIZE, NORM_MEAN, NORM_STD


@dataclass
class SegmentedChar:
    """A single segmented and normalized character candidate."""

    patch_28x28: np.ndarray
    bbox: tuple[int, int, int, int]  # (x, y, w, h) in preprocessed grayscale coords
    line_idx: int
    space_before: bool = False


@dataclass
class SegmentationResult:
    """Full output of the classical image-processing segmentation pipeline."""

    inverted_gray: np.ndarray
    binary_mask: np.ndarray
    chars: list[SegmentedChar]
    line_bboxes: list[tuple[int, int, int, int]]


def fix_emnist_orientation(arr: np.ndarray) -> np.ndarray:
    """Transpose raw EMNIST image(s) (..., H, W) -> (..., W, H) so glyphs are upright."""
    if arr.ndim < 2:
        raise ValueError(f"Expected at least 2D array, got shape {arr.shape}")
    return np.swapaxes(arr, -1, -2)


def image_to_grayscale(img: Image.Image | np.ndarray) -> np.ndarray:
    """Convert a PIL Image or NumPy array (RGB, RGBA, L, float, uint8) to uint8 grayscale."""
    if isinstance(img, Image.Image):
        if img.mode == "RGBA":
            arr = np.asarray(img, dtype=np.float32)
            alpha = arr[..., 3:4] / 255.0
            rgb = arr[..., :3]
            # Composite transparent background against white if ink is dark, else black
            opaque_mask = alpha[..., 0] > 0.1
            if np.any(opaque_mask):
                ink_mean = float(rgb[opaque_mask].mean())
                bg_val = 255.0 if ink_mean < 128.0 else 0.0
            else:
                bg_val = 0.0
            comp = rgb * alpha + bg_val * (1.0 - alpha)
            gray = 0.299 * comp[..., 0] + 0.587 * comp[..., 1] + 0.114 * comp[..., 2]
            return np.clip(gray, 0, 255).astype(np.uint8)
        return np.asarray(img.convert("L"), dtype=np.uint8)

    arr = np.asarray(img)
    if arr.ndim == 2:
        if np.issubdtype(arr.dtype, np.floating):
            scale = 255.0 if arr.max() <= 1.0 else 1.0
            return np.clip(arr * scale, 0, 255).astype(np.uint8)
        return np.clip(arr, 0, 255).astype(np.uint8)

    if arr.ndim == 3:
        if arr.shape[2] == 4:
            pil_img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGBA")
            return image_to_grayscale(pil_img)
        if arr.shape[2] == 3:
            if np.issubdtype(arr.dtype, np.floating) and arr.max() <= 1.0:
                arr = arr * 255.0
            gray = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
            return np.clip(gray, 0, 255).astype(np.uint8)
        if arr.shape[2] == 1:
            return image_to_grayscale(arr[..., 0])

    raise ValueError(f"Unsupported image shape: {arr.shape}")


def _downscale_if_large(gray: np.ndarray, max_dim: int = 800) -> np.ndarray:
    """Proportionally downscale high-res camera photos so CV kernels stay fast & consistent."""
    h, w = gray.shape
    m = max(h, w)
    if m <= max_dim:
        return gray
    scale = max_dim / float(m)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return np.asarray(Image.fromarray(gray).resize((new_w, new_h), Image.Resampling.BILINEAR), dtype=np.uint8)


def _extract_photo_ink(gray: np.ndarray) -> np.ndarray:
    """Extract dark ink from real-world photos of paper on textured/uneven backgrounds."""
    gf = gray.astype(np.float32)
    k = max(15, int(round(min(gray.shape) * 0.03)) | 1)
    k = min(k, 23)
    closed = ndimage.grey_closing(gf, size=(k, k))

    # Detect if a bright paper sheet sits on a genuinely darker desk/table background (bimodal scene)
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    p15, p75, p85 = np.percentile(closed, [15, 75, 85])
    if float(np.median(border)) < float(p75) - 40.0 and float(p85 - p15) > 55.0:
        paper_th = otsu_threshold(closed.astype(np.uint8))
        lbl, n_comp = ndimage.label(closed >= paper_th)
        if n_comp > 0:
            counts = np.bincount(lbl.ravel())
            counts[0] = 0
            paper_mask = ndimage.binary_fill_holes(lbl == int(np.argmax(counts)))
            paper_mask = ndimage.binary_erosion(paper_mask, iterations=5)
        else:
            paper_mask = np.ones_like(gray, dtype=bool)
    else:
        paper_mask = np.ones_like(gray, dtype=bool)

    ink = np.where(paper_mask, np.clip(closed - gf, 0.0, 255.0), 0.0)
    # Suppress subtle paper grain/creases before contrast stretching
    ink = np.where(ink >= 18.0, ink, 0.0)
    peak = float(np.percentile(ink, 99.8))
    if peak > 10.0:
        ink = np.clip(ink * (255.0 / peak), 0.0, 255.0)
    return ink.astype(np.uint8)


def auto_invert_to_white_on_black(gray: np.ndarray) -> np.ndarray:
    """Ensure foreground ink is bright (>127) on a dark (~0) background."""
    if gray.size == 0:
        return gray
    border_pixels = np.concatenate([
        gray[0, :],
        gray[-1, :],
        gray[:, 0],
        gray[:, -1],
    ])
    border_median = float(np.median(border_pixels))
    border_std = float(np.std(border_pixels))
    overall_median = float(np.median(gray))

    # Real-world camera photo: textured border OR significant midtone background/table inside padded canvas
    midtone_frac = float(np.mean((gray > 35) & (gray < 215)))
    if (border_std > 12.0 or midtone_frac > 0.25) and min(gray.shape) >= 48:
        return _extract_photo_ink(gray)

    # Light paper / white canvas has high border and overall median
    if border_median > 127.0 or overall_median > 140.0:
        inverted = 255 - gray
    else:
        inverted = gray.copy()

    # Subtract residual background floor cleanly so background stays 0
    bg_floor = float(np.percentile(inverted, 15))
    if bg_floor > 2.0:
        stretched = np.clip((inverted.astype(np.float32) - bg_floor) * (255.0 / max(1.0, 255.0 - bg_floor)), 0, 255)
        inverted = stretched.astype(np.uint8)

    return normalize_illumination(inverted)


def normalize_illumination(white_on_black: np.ndarray) -> np.ndarray:
    """Flatten uneven shadows/lighting on camera photos while preserving clean digital canvas."""
    if white_on_black.size == 0 or min(white_on_black.shape) < 24:
        return white_on_black

    # Estimate low-frequency background via morphological grey opening (removes foreground ink)
    k = max(15, int(round(min(white_on_black.shape) * 0.12)) | 1)
    k = min(k, 41)
    bg_est = ndimage.grey_opening(white_on_black.astype(np.float32), size=(k, k))
    bg_smooth = ndimage.gaussian_filter(bg_est, sigma=max(4.0, k / 3.0))

    # Only apply illumination flattening if background actually varies noticeably (photo/scan)
    if float(np.std(bg_smooth)) < 6.0 and float(np.percentile(bg_smooth, 90)) < 15.0:
        return white_on_black

    flattened = np.clip(white_on_black.astype(np.float32) - bg_smooth, 0.0, 255.0)
    peak = float(np.percentile(flattened, 99.5))
    if peak > 25.0:
        flattened = np.clip(flattened * (255.0 / peak), 0.0, 255.0)
    return flattened.astype(np.uint8)


def otsu_threshold(gray: np.ndarray) -> int:
    """Compute optimal Otsu threshold in [0, 255] using pure NumPy."""
    hist, _ = np.histogram(gray.ravel(), bins=256, range=(0, 256))
    total = gray.size
    if total == 0:
        return 127
    prob = hist.astype(np.float64) / total
    bins = np.arange(256, dtype=np.float64)
    omega = np.cumsum(prob)
    mu = np.cumsum(prob * bins)
    mu_total = mu[-1]

    denom = omega * (1.0 - omega)
    valid = denom > 1e-12
    between_var = np.zeros(256, dtype=np.float64)
    between_var[valid] = ((mu_total * omega[valid] - mu[valid]) ** 2) / denom[valid]
    max_var = float(between_var.max())
    if max_var <= 0.0:
        return 127
    # Average tied peak indices (critical when background & foreground form flat histogram plateaus)
    best_indices = np.where(between_var >= max_var - 1e-12)[0]
    return int(round(float(best_indices.mean())))


def binarize_handwriting(
    white_on_black: np.ndarray,
    use_adaptive: bool = False,
    min_component_area: int = 5,
) -> np.ndarray:
    """Threshold white-on-black grayscale image and remove tiny speckle noise."""
    if white_on_black.max() < 15:
        return np.zeros_like(white_on_black, dtype=np.uint8)

    if use_adaptive:
        local_bg = ndimage.uniform_filter(white_on_black.astype(np.float32), size=31)
        thresh = max(18.0, float(otsu_threshold(white_on_black)) * 0.65)
        mask = (white_on_black.astype(np.float32) - local_bg > 18.0) | (white_on_black > thresh)
    else:
        thresh = max(20, otsu_threshold(white_on_black))
        mask = white_on_black >= thresh

    # Remove tiny isolated pixel speckles
    labeled, n_comp = ndimage.label(mask, structure=np.ones((3, 3), dtype=int))
    if n_comp > 0 and min_component_area > 1:
        counts = np.bincount(labeled.ravel())
        keep = counts >= min_component_area
        keep[0] = False
        mask = keep[labeled]

    return mask.astype(np.uint8) * 255


def deskew_image(img: np.ndarray, max_skew: float = 0.45) -> np.ndarray:
    """Correct handwriting slant using second-order image moments."""
    arr = img.astype(np.float32)
    total = float(arr.sum())
    if total <= 1e-6:
        return img

    h, w = arr.shape
    y_idx, x_idx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx = float((x_idx * arr).sum() / total)
    cy = float((y_idx * arr).sum() / total)

    dx = x_idx - cx
    dy = y_idx - cy
    mu_02 = float(((dy ** 2) * arr).sum() / total)
    mu_11 = float((dx * dy * arr).sum() / total)

    if abs(mu_02) < 1e-3:
        return img

    skew = float(np.clip(mu_11 / mu_02, -max_skew, max_skew))
    if abs(skew) < 0.03:
        return img

    # Inverse mapping for scipy.ndimage.affine_transform: x_in = x_out + skew * (y_out - cy)
    matrix = np.array([[1.0, 0.0], [skew, 1.0]], dtype=np.float32)
    offset = np.array([0.0, -skew * cy], dtype=np.float32)
    warped = ndimage.affine_transform(arr, matrix, offset=offset, order=1, mode="constant", cval=0.0)
    return np.clip(warped, 0, 255).astype(np.uint8)


def normalize_to_28x28(
    white_on_black: np.ndarray,
    deskew: bool = True,
    inner_size: int = 20,
    target_size: int = IMAGE_SIZE,
) -> np.ndarray:
    """Crop tightly, preserve aspect ratio into 20x20, and center by center-of-mass on 28x28."""
    ys, xs = np.where(white_on_black > 15)
    if len(ys) == 0:
        return np.zeros((target_size, target_size), dtype=np.uint8)

    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = white_on_black[y0:y1, x0:x1]

    if deskew and min(crop.shape) >= 6:
        pad = 4
        padded = np.pad(crop, pad, mode="constant", constant_values=0)
        padded = deskew_image(padded)
        ys2, xs2 = np.where(padded > 10)
        if len(ys2) > 0:
            crop = padded[int(ys2.min()):int(ys2.max()) + 1, int(xs2.min()):int(xs2.max()) + 1]

    ch, cw = crop.shape
    scale = inner_size / float(max(ch, cw))

    # Preserve thin ballpoint/stylus strokes when downsampling large photos to 20x20
    fg_mask = crop > 30
    if fg_mask.any() and scale < 0.6:
        dist = ndimage.distance_transform_edt(fg_mask)
        median_radius = float(np.median(dist[fg_mask]))
        if median_radius * scale < 0.9:
            filter_sz = 3 if median_radius * scale >= 0.45 else 5
            crop = ndimage.maximum_filter(crop, size=filter_sz)

    new_h = max(1, int(round(ch * scale)))
    new_w = max(1, int(round(cw * scale)))

    resized = np.asarray(
        Image.fromarray(crop).resize((new_w, new_h), Image.Resampling.BICUBIC),
        dtype=np.float32,
    )

    canvas = np.zeros((target_size, target_size), dtype=np.float32)
    top = (target_size - new_h) // 2
    left = (target_size - new_w) // 2
    canvas[top:top + new_h, left:left + new_w] = resized

    # Shift to align center-of-mass with canvas center (13.5, 13.5)
    mass = float(canvas.sum())
    if mass > 1e-5:
        cy, cx = ndimage.center_of_mass(canvas)
        shift_y = (target_size / 2.0 - 0.5) - float(cy)
        shift_x = (target_size / 2.0 - 0.5) - float(cx)
        canvas = ndimage.shift(canvas, shift=(shift_y, shift_x), order=1, mode="constant", cval=0.0)

    # Renormalize dynamic range gently so faint pencil strokes stay crisp
    max_val = float(canvas.max())
    if max_val > 20.0:
        canvas = canvas * (255.0 / max_val)

    return np.clip(canvas, 0, 255).astype(np.uint8)


def _merge_vertical_fragments(
    boxes: list[tuple[int, int, int, int]],
    median_h: float,
) -> list[tuple[int, int, int, int]]:
    """Merge disconnected dots/accents (e.g. 'i', 'j', '=') with their vertical companion."""
    if len(boxes) <= 1:
        return boxes

    boxes = sorted(boxes, key=lambda b: b[0])
    merged = list(boxes)
    changed = True
    while changed:
        changed = False
        out: list[tuple[int, int, int, int]] = []
        used = [False] * len(merged)
        for i in range(len(merged)):
            if used[i]:
                continue
            x1, y1, w1, h1 = merged[i]
            for j in range(i + 1, len(merged)):
                if used[j]:
                    continue
                x2, y2, w2, h2 = merged[j]
                if x2 > x1 + w1 + 2:
                    break
                # Horizontal overlap relative to narrower box
                inter_w = max(0, min(x1 + w1, x2 + w2) - max(x1, x2))
                min_w = max(1, min(w1, w2))
                v_gap = max(0, max(y1, y2) - min(y1 + h1, y2 + h2))
                # Merge if one is small (dot/bar) or both strongly overlap horizontally & close vertically
                is_small = min(h1, h2) < 0.45 * median_h
                if inter_w / min_w >= 0.45 and v_gap <= 0.65 * median_h and (is_small or v_gap <= 0.35 * median_h):
                    nx0 = min(x1, x2)
                    ny0 = min(y1, y2)
                    nx1 = max(x1 + w1, x2 + w2)
                    ny1 = max(y1 + h1, y2 + h2)
                    x1, y1, w1, h1 = nx0, ny0, nx1 - nx0, ny1 - ny0
                    used[j] = True
                    changed = True
            used[i] = True
            out.append((x1, y1, w1, h1))
        merged = sorted(out, key=lambda b: b[0])
    return merged


def _split_wide_boxes(
    binary_line: np.ndarray,
    boxes: list[tuple[int, int, int, int]],
    line_y0: int,
    median_h: float,
) -> list[tuple[int, int, int, int]]:
    """Split anomalously wide touching components along vertical projection valleys."""
    out: list[tuple[int, int, int, int]] = []
    for x, y, w, h in boxes:
        if w <= max(18.0, 1.35 * median_h):
            out.append((x, y, w, h))
            continue

        ry0 = max(0, y - line_y0)
        ry1 = min(binary_line.shape[0], y + h - line_y0)
        sub = binary_line[ry0:ry1, x:x + w]
        v_proj = (sub > 0).sum(axis=0)
        # Search middle 50% for deepest valley
        start = max(3, int(w * 0.25))
        end = min(w - 3, int(w * 0.75))
        if end <= start:
            out.append((x, y, w, h))
            continue

        valley_rel = start + int(np.argmin(v_proj[start:end]))
        valley_val = int(v_proj[valley_rel])
        peak_val = max(1, int(v_proj.max()))
        # Only split if valley is genuinely thin (< 30% of peak stroke height)
        if valley_val <= max(2, int(0.28 * peak_val)):
            left_box = (x, y, valley_rel, h)
            right_box = (x + valley_rel, y, w - valley_rel, h)
            out.extend(_split_wide_boxes(binary_line, [left_box, right_box], line_y0, median_h))
        else:
            out.append((x, y, w, h))
    return out


def segment_characters(
    img: Image.Image | np.ndarray,
    deskew: bool = True,
    use_adaptive: bool = False,
) -> SegmentationResult:
    """Segment multi-line handwritten text into ordered 28x28 normalized character patches."""
    gray = _downscale_if_large(image_to_grayscale(img), max_dim=800)
    inv = auto_invert_to_white_on_black(gray)
    min_area = max(5, int(inv.shape[0] * inv.shape[1] * 0.00012))
    binary = binarize_handwriting(inv, use_adaptive=use_adaptive, min_component_area=min_area)

    h_proj = (binary > 0).sum(axis=1)
    active_rows = np.where(h_proj > 0)[0]
    if len(active_rows) == 0:
        return SegmentationResult(inv, binary, [], [])

    # Group contiguous active rows into text lines (bridging <= 2px gaps like 'i' dots)
    lines_y: list[tuple[int, int]] = []
    start_y = int(active_rows[0])
    prev_y = int(active_rows[0])
    for r in active_rows[1:]:
        r_int = int(r)
        if r_int - prev_y > 4:
            lines_y.append((start_y, prev_y + 1))
            start_y = r_int
        prev_y = r_int
    lines_y.append((start_y, prev_y + 1))

    # Merge tiny horizontal slices (e.g. a row of 'i' dots just above a line) into the nearest line below
    merged_lines_y: list[tuple[int, int]] = []
    i = 0
    while i < len(lines_y):
        y0, y1 = lines_y[i]
        if (y1 - y0) <= 7 and i + 1 < len(lines_y) and (lines_y[i + 1][0] - y1) <= 14:
            merged_lines_y.append((y0, lines_y[i + 1][1]))
            i += 2
        else:
            merged_lines_y.append((y0, y1))
            i += 1

    all_chars: list[SegmentedChar] = []
    line_bboxes: list[tuple[int, int, int, int]] = []

    for line_idx, (ly0, ly1) in enumerate(merged_lines_y):
        line_bin = binary[ly0:ly1, :]
        labeled, n_comp = ndimage.label(line_bin > 0, structure=np.ones((3, 3), dtype=int))
        if n_comp == 0:
            continue

        slices = ndimage.find_objects(labeled)
        raw_boxes: list[tuple[int, int, int, int]] = []
        for sl in slices:
            if sl is None:
                continue
            ys, xs = sl
            bw = int(xs.stop - xs.start)
            bh = int(ys.stop - ys.start)
            if bw * bh < 6:
                continue
            raw_boxes.append((int(xs.start), int(ly0 + ys.start), bw, bh))

        if not raw_boxes:
            continue

        median_h = float(np.median([b[3] for b in raw_boxes]))
        boxes = _merge_vertical_fragments(raw_boxes, median_h=max(8.0, median_h))
        boxes = _split_wide_boxes(line_bin, boxes, line_y0=ly0, median_h=max(8.0, median_h))
        boxes = sorted(boxes, key=lambda b: b[0])

        # Record full line bbox
        lx0 = min(b[0] for b in boxes)
        ly_min = min(b[1] for b in boxes)
        lx1 = max(b[0] + b[2] for b in boxes)
        ly_max = max(b[1] + b[3] for b in boxes)
        line_bboxes.append((lx0, ly_min, lx1 - lx0, ly_max - ly_min))

        # Estimate word-space gap threshold
        gaps = [boxes[k][0] - (boxes[k - 1][0] + boxes[k - 1][2]) for k in range(1, len(boxes))]
        pos_gaps = [g for g in gaps if g > 0]
        median_w = float(np.median([b[2] for b in boxes]))
        base_space_thresh = max(0.45 * median_h, 0.72 * median_w, 8.0)
        if len(pos_gaps) >= 3:
            # Blend fixed heuristic with local gap distribution
            min_gap = float(np.percentile(pos_gaps, 25))
            space_thresh = max(base_space_thresh, min_gap * 2.2)
        else:
            space_thresh = base_space_thresh

        for idx, (bx, by, bw, bh) in enumerate(boxes):
            pad_b = 2
            cx0 = max(0, bx - pad_b)
            cy0 = max(0, by - pad_b)
            cx1 = min(inv.shape[1], bx + bw + pad_b)
            cy1 = min(inv.shape[0], by + bh + pad_b)
            crop = inv[cy0:cy1, cx0:cx1].copy()
            # Mask out neighboring components in the padding border
            patch_mask = binary[cy0:cy1, cx0:cx1] > 0
            if patch_mask.any():
                crop = np.where(patch_mask, crop, 0)

            patch_28 = normalize_to_28x28(crop, deskew=deskew)
            space_before = False
            if idx == 0 and line_idx > 0:
                space_before = True
            elif idx > 0:
                gap = bx - (boxes[idx - 1][0] + boxes[idx - 1][2])
                if gap >= space_thresh:
                    space_before = True

            all_chars.append(
                SegmentedChar(
                    patch_28x28=patch_28,
                    bbox=(bx, by, bw, bh),
                    line_idx=line_idx,
                    space_before=space_before,
                )
            )

    return SegmentationResult(
        inverted_gray=inv,
        binary_mask=binary,
        chars=all_chars,
        line_bboxes=line_bboxes,
    )


def prepare_crnn_strip(
    img: Image.Image | np.ndarray,
    target_height: int = CRNN_IMG_HEIGHT,
    min_width: int = 32,
    max_width: int = 640,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Preprocess a single-line word/sentence image into a (target_height, W) float32 strip in [0, 1]."""
    gray = _downscale_if_large(image_to_grayscale(img), max_dim=800)
    inv = auto_invert_to_white_on_black(gray)
    mask = binarize_handwriting(inv, use_adaptive=False, min_component_area=4)

    ys, xs = np.where(mask > 0)
    if len(ys) == 0:
        blank = np.zeros((target_height, min_width), dtype=np.float32)
        return blank, {"empty": True, "crop_bbox": None, "width": min_width}

    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    # Suppress low background noise while retaining smooth anti-aliased strokes
    cleaned = np.where(inv >= 25, inv, 0).astype(np.uint8)
    crop = cleaned[y0:y1, x0:x1]

    ch, cw = crop.shape
    inner_h = target_height - 4  # 2px top + 2px bottom margin
    scale = inner_h / float(max(1, ch))
    new_w = max(8, int(round(cw * scale)))
    if new_w > max_width - 16:
        new_w = max_width - 16

    resized = np.asarray(
        Image.fromarray(crop).resize((new_w, inner_h), Image.Resampling.BICUBIC),
        dtype=np.float32,
    )
    if resized.max() > 15.0:
        resized = resized * (255.0 / float(resized.max()))

    # Pad horizontally (6px left, >=6px right) and round total width up to multiple of 4
    left_pad = 6
    raw_total_w = max(min_width, left_pad + new_w + 6)
    padded_w = int(np.ceil(raw_total_w / 4.0) * 4)

    strip = np.zeros((target_height, padded_w), dtype=np.float32)
    strip[2:2 + inner_h, left_pad:left_pad + new_w] = np.clip(resized, 0, 255) / 255.0

    return strip, {
        "empty": False,
        "crop_bbox": (x0, y0, x1 - x0, y1 - y0),
        "content_width": new_w,
        "width": padded_w,
    }


def patch_to_tensor_array(patch_28x28: np.ndarray) -> np.ndarray:
    """Normalize a uint8 [0, 255] 28x28 patch into float32 standardized tensor shape (1, 28, 28)."""
    arr = patch_28x28.astype(np.float32) / 255.0
    arr = (arr - NORM_MEAN) / NORM_STD
    return arr[np.newaxis, :, :]


def strip_to_tensor_array(strip_01: np.ndarray) -> np.ndarray:
    """Normalize a float32 [0, 1] (H, W) strip into (1, H, W) standardized tensor array."""
    arr = (strip_01.astype(np.float32) - NORM_MEAN) / NORM_STD
    return arr[np.newaxis, :, :]
