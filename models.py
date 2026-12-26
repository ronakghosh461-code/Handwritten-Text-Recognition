"""Deep learning architectures for handwritten character & sequence recognition.

Models:
  1. BaselineCNN : Classic 2-block ConvNet baseline for benchmarking.
  2. CharCNN     : Residual Squeeze-and-Excitation CNN for 28x28 MNIST/EMNIST chars.
  3. HandwritingCRNN : CNN + 2-layer BiLSTM + CTC sequence recognizer for words/sentences.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class SEBlock(nn.Module):
    """Channel-wise Squeeze-and-Excitation attention block."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(4, channels // reduction)
        self.fc1 = nn.Linear(channels, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, channels, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        s = x.mean(dim=(2, 3))
        s = F.silu(self.fc1(s))
        s = torch.sigmoid(self.fc2(s)).view(b, c, 1, 1)
        return x * s


class ResSEBlock(nn.Module):
    """Residual 3x3 conv block with BatchNorm, SiLU, and SE channel attention."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dropout_p: float = 0.0,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.se = SEBlock(out_channels)
        self.drop = nn.Dropout2d(dropout_p) if dropout_p > 0.0 else nn.Identity()

        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = F.silu(self.bn1(self.conv1(x)))
        out = self.drop(out)
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        return F.silu(out + identity)


class BaselineCNN(nn.Module):
    """Lightweight classic 2-block CNN baseline for 28x28 character classification."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 14x14
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 7x7
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.35),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class CharCNN(nn.Module):
    """Residual Squeeze-and-Excitation CNN tailored for 28x28 handwritten characters."""

    def __init__(self, num_classes: int = 47, dropout: float = 0.25) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 24, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(2),  # 28 -> 14
        )
        self.stage1 = ResSEBlock(24, 48, dropout_p=0.05)
        self.pool1 = nn.MaxPool2d(2)  # 14 -> 7
        self.stage2 = ResSEBlock(48, 96, dropout_p=0.10)
        self.pool2 = nn.MaxPool2d(2)  # 7 -> 3
        self.stage3 = ResSEBlock(96, 128, dropout_p=0.10)

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.head = nn.Sequential(
            nn.Linear(128 * 2, 192, bias=False),
            nn.BatchNorm1d(192),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(192, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.pool1(self.stage1(x))
        x = self.pool2(self.stage2(x))
        x = self.stage3(x)
        feat = torch.cat([self.avg_pool(x).flatten(1), self.max_pool(x).flatten(1)], dim=1)
        return self.head(feat)


class HandwritingCRNN(nn.Module):
    """Convolutional Recurrent Neural Network (CNN + BiLSTM + CTC) for word/sentence OCR.

    Input shape:  (B, 1, 32, W)  where W >= 16 (preferably multiple of 4)
    Output shape: (T, B, num_classes) log-probabilities for CTCLoss, where T = W // 4.
    """

    def __init__(
        self,
        num_classes: int,
        rnn_hidden: int = 192,
        rnn_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.cnn = nn.Sequential(
            # (B, 1, 32, W) -> (B, 32, 16, W/2)
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # (B, 32, 16, W/2) -> (B, 64, 8, W/4)
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # (B, 64, 8, W/4) -> (B, 128, 4, W/4)
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
            # (B, 128, 4, W/4) -> (B, 256, 2, W/4)
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
            # (B, 256, 2, W/4) -> (B, 256, 1, W/4)
            nn.Conv2d(256, 256, kernel_size=(2, 1), bias=False),
            nn.BatchNorm2d(256),
            nn.SiLU(inplace=True),
        )
        self.rnn = nn.LSTM(
            input_size=256,
            hidden_size=rnn_hidden,
            num_layers=rnn_layers,
            bidirectional=True,
            dropout=dropout if rnn_layers > 1 else 0.0,
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(rnn_hidden * 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.cnn(x)  # (B, 256, 1, T)
        if feat.size(2) != 1:
            feat = feat.mean(dim=2, keepdim=True)
        feat = feat.squeeze(2).permute(2, 0, 1)  # (T, B, 256)
        seq_out, _ = self.rnn(feat)  # (T, B, 2*rnn_hidden)
        logits = self.classifier(seq_out)  # (T, B, num_classes)
        return F.log_softmax(logits, dim=-1)


def ctc_greedy_decode(
    log_probs: torch.Tensor,
    idx_to_char: dict[int, str],
    blank_idx: int = 0,
) -> list[tuple[str, float, list[dict]]]:
    """Decode CTC log-probabilities (T, B, C) via greedy argmax with collapse.

    Returns a list (one per batch item) of:
      (decoded_text, mean_char_confidence, char_spans)
    where char_spans records each decoded character's frame range and confidence.
    """
    probs = log_probs.exp()
    best_probs, best_ids = probs.max(dim=-1)  # (T, B)
    seq_len, batch_size = best_ids.shape
    results: list[tuple[str, float, list[dict]]] = []

    for b in range(batch_size):
        ids_b = best_ids[:, b].tolist()
        probs_b = best_probs[:, b].tolist()
        chars: list[str] = []
        spans: list[dict] = []
        prev_id = blank_idx
        current_run_probs: list[float] = []
        run_start = 0

        for t, (tok, p) in enumerate(zip(ids_b, probs_b)):
            if tok == blank_idx:
                if prev_id != blank_idx and current_run_probs:
                    spans[-1]["end_step"] = t - 1
                    spans[-1]["confidence"] = float(sum(current_run_probs) / len(current_run_probs))
                    current_run_probs = []
                prev_id = blank_idx
                continue

            if tok != prev_id:
                if prev_id != blank_idx and current_run_probs:
                    spans[-1]["end_step"] = t - 1
                    spans[-1]["confidence"] = float(sum(current_run_probs) / len(current_run_probs))
                ch = idx_to_char.get(tok, "?")
                chars.append(ch)
                current_run_probs = [p]
                run_start = t
                spans.append({"char": ch, "start_step": run_start, "end_step": t, "confidence": p})
            else:
                current_run_probs.append(p)
            prev_id = tok

        if prev_id != blank_idx and current_run_probs and spans:
            spans[-1]["end_step"] = seq_len - 1
            spans[-1]["confidence"] = float(sum(current_run_probs) / len(current_run_probs))

        text = "".join(chars).strip()
        mean_conf = float(sum(s["confidence"] for s in spans) / len(spans)) if spans else 0.0
        results.append((text, mean_conf, spans))

    return results


def ctc_beam_search_decode(
    log_probs_tb: torch.Tensor,
    idx_to_char: dict[int, str],
    beam_width: int = 8,
    blank_idx: int = 0,
    top_k_per_step: int = 6,
) -> tuple[str, float]:
    """Prefix beam search CTC decoder for a single sequence (T, C).

    Returns (decoded_text, sequence_confidence_proxy).
    """
    log_p = log_probs_tb.detach().cpu()
    t_steps, num_classes = log_p.shape
    neg_inf = -float("inf")

    # beam maps prefix tuple[int, ...] -> (log_prob_ending_blank, log_prob_ending_non_blank)
    beams: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, neg_inf)}

    def _log_sum_exp(a: float, b: float) -> float:
        if a == neg_inf:
            return b
        if b == neg_inf:
            return a
        m = a if a > b else b
        return m + math.log1p(math.exp(-abs(a - b)))

    for t in range(t_steps):
        step_lp = log_p[t]
        top_vals, top_idxs = torch.topk(step_lp, k=min(top_k_per_step, num_classes))
        candidates = [(int(idx), float(val)) for idx, val in zip(top_idxs, top_vals)]
        if blank_idx not in [c[0] for c in candidates]:
            candidates.append((blank_idx, float(step_lp[blank_idx])))

        next_beams: dict[tuple[int, ...], tuple[float, float]] = {}

        def _update(prefix: tuple[int, ...], pb_add: float, pnb_add: float) -> None:
            pb_cur, pnb_cur = next_beams.get(prefix, (neg_inf, neg_inf))
            next_beams[prefix] = (_log_sum_exp(pb_cur, pb_add), _log_sum_exp(pnb_cur, pnb_add))

        for prefix, (pb, pnb) in beams.items():
            p_total = _log_sum_exp(pb, pnb)
            for idx, lp in candidates:
                if idx == blank_idx:
                    _update(prefix, p_total + lp, neg_inf)
                else:
                    end_tok = prefix[-1] if prefix else None
                    new_prefix = prefix + (idx,)
                    if idx == end_tok:
                        # Repeat without blank keeps same prefix via non-blank,
                        # or extends prefix via previous blank
                        _update(prefix, neg_inf, pnb + lp)
                        _update(new_prefix, neg_inf, pb + lp)
                    else:
                        _update(new_prefix, neg_inf, p_total + lp)

        # Prune to beam_width
        ranked = sorted(
            next_beams.items(),
            key=lambda kv: _log_sum_exp(kv[1][0], kv[1][1]),
            reverse=True,
        )[:beam_width]
        beams = dict(ranked)

    best_prefix, (best_pb, best_pnb) = max(
        beams.items(),
        key=lambda kv: _log_sum_exp(kv[1][0], kv[1][1]),
    )
    best_log_prob = _log_sum_exp(best_pb, best_pnb)
    text = "".join(idx_to_char.get(i, "?") for i in best_prefix).strip()
    # Convert total log-prob into a normalized per-char confidence proxy in [0, 1]
    denom = max(1, len(best_prefix))
    conf_proxy = float(math.exp(best_log_prob / max(1.0, denom * 1.5)))
    conf_proxy = max(0.0, min(1.0, conf_proxy))
    return text, conf_proxy


def build_model(model_type: str, num_classes: int) -> nn.Module:
    """Factory for building supported models by name."""
    if model_type == "baseline":
        return BaselineCNN(num_classes=num_classes)
    if model_type == "cnn":
        return CharCNN(num_classes=num_classes)
    if model_type == "crnn":
        return HandwritingCRNN(num_classes=num_classes)
    raise ValueError(f"Unknown model_type: {model_type!r}")
