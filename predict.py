"""Inference API & CLI for single-character CNN, segmented-CNN, and CRNN sequence OCR."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from src.config import CTC_BLANK_IDX, CRNN_IDX_TO_CHAR, DATASET_CONFIGS, NORM_MEAN, NORM_STD
from src.models import (
    CharCNN,
    HandwritingCRNN,
    build_model,
    ctc_beam_search_decode,
    ctc_greedy_decode,
)
from src.preprocessing import (
    _downscale_if_large,
    auto_invert_to_white_on_black,
    binarize_handwriting,
    image_to_grayscale,
    normalize_to_28x28,
    patch_to_tensor_array,
    prepare_crnn_strip,
    segment_characters,
    strip_to_tensor_array,
)


class HandwritingPredictor:
    """Unified predictor loading trained MNIST CNN, EMNIST CNN, and CRNN checkpoints lazily."""

    def __init__(self, device: str | torch.device | None = None) -> None:
        self.device = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._models: dict[str, tuple[torch.nn.Module, dict[str, Any]]] = {}

    def available_models(self) -> dict[str, bool]:
        return {
            key: Path(cfg["checkpoint"]).exists()
            for key, cfg in DATASET_CONFIGS.items()
            if "checkpoint" in cfg
        }

    def _load(self, model_key: str) -> tuple[torch.nn.Module, dict[str, Any]]:
        if model_key in self._models:
            return self._models[model_key]

        if model_key not in DATASET_CONFIGS:
            raise ValueError(f"Unknown model key: {model_key!r}")
        ckpt_path = Path(DATASET_CONFIGS[model_key]["checkpoint"])
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found at {ckpt_path}. Run `python -m src.train` first."
            )

        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        model_type = ckpt.get("model_type", "crnn" if model_key == "crnn_word" else "cnn")
        num_classes = int(ckpt["num_classes"])
        model = build_model(model_type, num_classes=num_classes).to(self.device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        self._models[model_key] = (model, ckpt)
        return model, ckpt

    def predict_single_char(
        self,
        img: Image.Image | np.ndarray,
        model_key: str = "emnist_balanced",
        deskew: bool = True,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Classify a single handwritten digit or character image."""
        model, ckpt = self._load(model_key)
        labels: list[str] = ckpt["labels"]

        gray = _downscale_if_large(image_to_grayscale(img), max_dim=800)
        border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
        is_photo = float(np.std(border)) > 12.0 or float(np.mean((gray > 35) & (gray < 215))) > 0.25

        if is_photo:
            # For real-world camera photos, segment & isolate the primary central character
            seg = segment_characters(gray, deskew=deskew)
            if not seg.chars:
                return {
                    "mode": model_key,
                    "prediction": "",
                    "confidence": 0.0,
                    "top_k": [],
                    "empty": True,
                    "patch_28x28": np.zeros((28, 28), dtype=np.uint8),
                }
            ih, iw = seg.inverted_gray.shape
            cx_img, cy_img = iw / 2.0, ih / 2.0

            def _score_char(c: Any) -> float:
                x, y, w, h = c.bbox
                area = float(w * h)
                dist = np.hypot((x + w / 2.0) - cx_img, (y + h / 2.0) - cy_img)
                return area / (1.0 + dist / max(1.0, min(iw, ih)))

            best_char = max(seg.chars, key=_score_char)
            patch_28 = best_char.patch_28x28
        else:
            inv = auto_invert_to_white_on_black(gray)
            mask = binarize_handwriting(inv, min_component_area=4)
            if mask.max() == 0:
                return {
                    "mode": model_key,
                    "prediction": "",
                    "confidence": 0.0,
                    "top_k": [],
                    "empty": True,
                    "patch_28x28": np.zeros((28, 28), dtype=np.uint8),
                }

            # Keep clean foreground grayscale
            cleaned = np.where(mask > 0, inv, 0).astype(np.uint8)
            patch_28 = normalize_to_28x28(cleaned, deskew=deskew)
        tensor_np = patch_to_tensor_array(patch_28)
        tensor = torch.from_numpy(tensor_np).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = model(tensor)
            probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()

        top_indices = np.argsort(probs)[::-1][:top_k]
        top_list = [
            {"label": labels[int(idx)], "probability": float(probs[int(idx)])}
            for idx in top_indices
        ]
        return {
            "mode": model_key,
            "prediction": top_list[0]["label"],
            "confidence": top_list[0]["probability"],
            "top_k": top_list,
            "empty": False,
            "patch_28x28": patch_28,
        }

    def predict_segmented_text(
        self,
        img: Image.Image | np.ndarray,
        model_key: str = "emnist_balanced",
        deskew: bool = True,
        use_adaptive: bool = False,
    ) -> dict[str, Any]:
        """Segment multi-line handwritten text into characters and classify each with CNN."""
        model, ckpt = self._load(model_key)
        labels: list[str] = ckpt["labels"]

        seg = segment_characters(img, deskew=deskew, use_adaptive=use_adaptive)
        if not seg.chars:
            return {
                "mode": f"segmented_{model_key}",
                "text": "",
                "confidence": 0.0,
                "empty": True,
                "chars": [],
                "binary_mask": seg.binary_mask,
            }

        batch = np.stack([patch_to_tensor_array(c.patch_28x28) for c in seg.chars], axis=0)
        tensor = torch.from_numpy(batch).to(self.device)

        with torch.no_grad():
            logits = model(tensor)
            probs = torch.softmax(logits, dim=-1).cpu().numpy()

        pieces: list[str] = []
        char_details: list[dict[str, Any]] = []
        prev_line = 0
        confs: list[float] = []

        for idx, (ch_obj, prob_vec) in enumerate(zip(seg.chars, probs)):
            best_i = int(np.argmax(prob_vec))
            best_p = float(prob_vec[best_i])
            pred_char = labels[best_i]

            if idx > 0 and ch_obj.line_idx > prev_line:
                pieces.append("\n")
            elif ch_obj.space_before:
                pieces.append(" ")
            pieces.append(pred_char)
            prev_line = ch_obj.line_idx
            confs.append(best_p)

            top3_idx = np.argsort(prob_vec)[::-1][:3]
            char_details.append({
                "char": pred_char,
                "confidence": best_p,
                "bbox": list(ch_obj.bbox),
                "line_idx": ch_obj.line_idx,
                "space_before": ch_obj.space_before,
                "patch_28x28": ch_obj.patch_28x28,
                "top3": [{"label": labels[int(k)], "probability": float(prob_vec[int(k)])} for k in top3_idx],
            })

        return {
            "mode": f"segmented_{model_key}",
            "text": "".join(pieces),
            "confidence": float(np.mean(confs)) if confs else 0.0,
            "empty": False,
            "chars": char_details,
            "binary_mask": seg.binary_mask,
            "line_bboxes": [list(b) for b in seg.line_bboxes],
        }

    def predict_crnn_sequence(
        self,
        img: Image.Image | np.ndarray,
        decode_method: str = "beam",
        beam_width: int = 8,
    ) -> dict[str, Any]:
        """Recognize single-line or multi-line words/sentences end-to-end with HandwritingCRNN."""
        model, ckpt = self._load("crnn_word")
        idx_to_char: dict[int, str] = ckpt.get("idx_to_char", CRNN_IDX_TO_CHAR)

        gray = image_to_grayscale(img)
        inv = auto_invert_to_white_on_black(gray)
        binary = binarize_handwriting(inv, min_component_area=4)

        h_proj = (binary > 0).sum(axis=1)
        active_rows = np.where(h_proj > 0)[0]
        if len(active_rows) == 0:
            return {
                "mode": "crnn_word",
                "text": "",
                "confidence": 0.0,
                "empty": True,
                "lines": [],
                "strip_preview": np.zeros((32, 64), dtype=np.uint8),
            }

        # Split lines cleanly via vertical gaps > 5px
        raw_lines: list[tuple[int, int]] = []
        y_start = int(active_rows[0])
        prev_y = int(active_rows[0])
        for r in active_rows[1:]:
            r_int = int(r)
            if r_int - prev_y > 5:
                raw_lines.append((y_start, prev_y + 1))
                y_start = r_int
            prev_y = r_int
        raw_lines.append((y_start, prev_y + 1))

        # Merge tiny diacritic line slices
        merged_lines: list[tuple[int, int]] = []
        i = 0
        while i < len(raw_lines):
            ly0, ly1 = raw_lines[i]
            if (ly1 - ly0) <= 7 and i + 1 < len(raw_lines) and (raw_lines[i + 1][0] - ly1) <= 14:
                merged_lines.append((ly0, raw_lines[i + 1][1]))
                i += 2
            else:
                merged_lines.append((ly0, ly1))
                i += 1

        line_texts: list[str] = []
        line_results: list[dict[str, Any]] = []
        strip_previews: list[np.ndarray] = []

        for ly0, ly1 in merged_lines:
            pad_y0 = max(0, ly0 - 2)
            pad_y1 = min(inv.shape[0], ly1 + 2)
            line_crop = inv[pad_y0:pad_y1, :]
            strip_01, meta = prepare_crnn_strip(line_crop)
            if meta.get("empty"):
                continue

            tensor = torch.from_numpy(strip_to_tensor_array(strip_01)).unsqueeze(0).to(self.device)
            with torch.no_grad():
                log_probs = model(tensor)  # (T, 1, C)

            greedy_text, greedy_conf, spans = ctc_greedy_decode(
                log_probs, idx_to_char=idx_to_char, blank_idx=CTC_BLANK_IDX
            )[0]

            if decode_method == "beam":
                text, beam_conf = ctc_beam_search_decode(
                    log_probs[:, 0, :],
                    idx_to_char=idx_to_char,
                    beam_width=beam_width,
                    blank_idx=CTC_BLANK_IDX,
                )
                conf = greedy_conf if text == greedy_text else beam_conf
            else:
                text, conf = greedy_text, greedy_conf

            line_texts.append(text)
            line_results.append({
                "text": text,
                "greedy_text": greedy_text,
                "confidence": float(conf),
                "spans": spans,
                "num_steps": int(log_probs.shape[0]),
            })
            strip_previews.append((strip_01 * 255.0).clip(0, 255).astype(np.uint8))

        if strip_previews:
            max_w = max(s.shape[1] for s in strip_previews)
            stacked = np.zeros((len(strip_previews) * 32, max_w), dtype=np.uint8)
            for idx, s in enumerate(strip_previews):
                stacked[idx * 32:(idx + 1) * 32, :s.shape[1]] = s
        else:
            stacked = np.zeros((32, 64), dtype=np.uint8)

        mean_conf = float(np.mean([lr["confidence"] for lr in line_results])) if line_results else 0.0
        return {
            "mode": "crnn_word",
            "text": "\n".join(line_texts),
            "confidence": mean_conf,
            "empty": len(line_results) == 0,
            "lines": line_results,
            "strip_preview": stacked,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict handwritten digit, character, or word/sentence.")
    parser.add_argument("image_path", type=str, help="Path to input image (.png/.jpg/.bmp)")
    parser.add_argument(
        "--mode",
        type=str,
        default="crnn",
        choices=["mnist", "emnist_balanced", "emnist_byclass", "segmented_mnist", "segmented_emnist", "crnn"],
        help="Recognition mode",
    )
    parser.add_argument("--no-deskew", action="store_true", help="Disable moment-based slant deskewing")
    args = parser.parse_args()

    img = Image.open(args.image_path)
    predictor = HandwritingPredictor()

    if args.mode in ("mnist", "emnist_balanced", "emnist_byclass"):
        res = predictor.predict_single_char(img, model_key=args.mode, deskew=not args.no_deskew)
        out = {k: v for k, v in res.items() if k != "patch_28x28"}
    elif args.mode in ("segmented_mnist", "segmented_emnist"):
        base_key = "mnist" if args.mode == "segmented_mnist" else "emnist_balanced"
        res = predictor.predict_segmented_text(img, model_key=base_key, deskew=not args.no_deskew)
        out = {
            "mode": res["mode"],
            "text": res["text"],
            "confidence": res["confidence"],
            "num_chars": len(res["chars"]),
            "chars": [{"char": c["char"], "confidence": c["confidence"], "bbox": c["bbox"]} for c in res["chars"]],
        }
    else:
        res = predictor.predict_crnn_sequence(img)
        out = {k: v for k, v in res.items() if k != "strip_preview"}

    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
