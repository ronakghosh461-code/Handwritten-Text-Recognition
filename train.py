"""End-to-end training, evaluation, and visualization for MNIST, EMNIST, and CRNN."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, top_k_accuracy_score
from tqdm import tqdm

from src.config import (
    CTC_BLANK_IDX,
    CRNN_CHARSET,
    CRNN_IDX_TO_CHAR,
    CRNN_NUM_CLASSES,
    DATASET_CONFIGS,
    MODELS_DIR,
    NORM_MEAN,
    NORM_STD,
    OUTPUTS_DIR,
    SEED,
)
from src.dataset import build_char_dataloaders, build_crnn_dataloaders
from src.models import (
    BaselineCNN,
    CharCNN,
    HandwritingCRNN,
    build_model,
    ctc_beam_search_decode,
    ctc_greedy_decode,
)


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def levenshtein_distance(seq1: str | list[str], seq2: str | list[str]) -> int:
    """Compute exact Levenshtein edit distance between two character or word sequences."""
    n, m = len(seq1), len(seq2)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        c1 = seq1[i - 1]
        for j in range(1, m + 1):
            cost = 0 if c1 == seq2[j - 1] else 1
            curr[j] = min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[m]


def evaluate_classifier(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> dict[str, Any]:
    """Run deterministic evaluation on a classification DataLoader."""
    model.eval()
    all_preds: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    total_loss = 0.0
    total_n = 0
    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            probs = torch.softmax(logits, dim=-1)
            preds = probs.argmax(dim=-1)

            total_loss += float(loss.item()) * len(y)
            total_n += len(y)
            all_preds.append(preds.cpu().numpy())
            all_probs.append(probs.cpu().numpy())
            all_targets.append(y.cpu().numpy())

    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_preds)
    y_prob = np.concatenate(all_probs)
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    top3 = float(top_k_accuracy_score(y_true, y_prob, k=min(3, y_prob.shape[1])))
    return {
        "loss": total_loss / max(1, total_n),
        "accuracy": acc,
        "macro_f1": macro_f1,
        "top3_accuracy": top3,
        "y_true": y_true,
        "y_pred": y_pred,
    }


def train_char_model(
    dataset_name: str,
    model_type: str,
    epochs: int,
    batch_size: int = 256,
    lr: float = 1.5e-3,
    max_train_samples: int | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Train and evaluate a 28x28 character classifier (BaselineCNN or CharCNN)."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = DATASET_CONFIGS[dataset_name]
    num_classes = cfg["num_classes"]
    labels = cfg["labels"]

    ckpt_key = "baseline_checkpoint" if model_type == "baseline" else "checkpoint"
    ckpt_path: Path = cfg.get(ckpt_key, MODELS_DIR / f"{dataset_name}_{model_type}_best.pt")

    print(f"\n=== Training {model_type.upper()} on {cfg['name']} ({epochs} epochs, device={device}) ===")
    train_loader, val_loader, test_loader = build_char_dataloaders(
        dataset_name=dataset_name,
        batch_size=batch_size,
        max_train_samples=max_train_samples,
        seed=SEED,
    )

    model = build_model(model_type, num_classes=num_classes).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=lr,
        epochs=epochs,
        steps_per_epoch=len(train_loader),
        pct_start=0.15,
    )

    history: dict[str, list[float]] = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = -1.0
    t_start = time.monotonic()

    for epoch in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        ep_correct = 0
        ep_total = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=False)
        for x, y in pbar:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            scheduler.step()

            ep_loss += float(loss.item()) * len(y)
            ep_correct += int((logits.argmax(dim=-1) == y).sum().item())
            ep_total += len(y)
            pbar.set_postfix(loss=f"{ep_loss / ep_total:.4f}", acc=f"{ep_correct / ep_total:.4f}")

        train_loss = ep_loss / max(1, ep_total)
        train_acc = ep_correct / max(1, ep_total)
        val_metrics = evaluate_classifier(model, val_loader, device)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_metrics["loss"])
        history["val_acc"].append(val_metrics["accuracy"])

        print(
            f"  Epoch {epoch:02d}/{epochs:02d} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc*100:.2f}% | "
            f"Val Loss: {val_metrics['loss']:.4f} Acc: {val_metrics['accuracy']*100:.2f}%"
        )

        if val_metrics["accuracy"] > best_val_acc:
            best_val_acc = val_metrics["accuracy"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_type": model_type,
                    "dataset_name": dataset_name,
                    "num_classes": num_classes,
                    "labels": labels,
                    "norm_mean": NORM_MEAN,
                    "norm_std": NORM_STD,
                    "val_accuracy": best_val_acc,
                },
                ckpt_path,
            )

    train_seconds = time.monotonic() - t_start
    best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    test_metrics = evaluate_classifier(model, test_loader, device)

    # Update checkpoint with final untouched test metrics & training history
    best_ckpt["params"] = n_params
    best_ckpt["train_seconds"] = round(train_seconds, 2)
    best_ckpt["history"] = history
    best_ckpt["test_accuracy"] = test_metrics["accuracy"]
    best_ckpt["test_macro_f1"] = test_metrics["macro_f1"]
    best_ckpt["test_top3_accuracy"] = test_metrics["top3_accuracy"]
    torch.save(best_ckpt, ckpt_path)

    print(
        f"--> {dataset_name} [{model_type}] Test Acc: {test_metrics['accuracy']*100:.2f}% | "
        f"Macro-F1: {test_metrics['macro_f1']*100:.2f}% | Top-3: {test_metrics['top3_accuracy']*100:.2f}% "
        f"({train_seconds:.1f}s)"
    )

    return {
        "dataset": dataset_name,
        "display_name": cfg["name"],
        "model_type": model_type,
        "num_classes": num_classes,
        "params": n_params,
        "train_seconds": round(train_seconds, 2),
        "best_val_accuracy": round(best_val_acc, 4),
        "test_accuracy": round(test_metrics["accuracy"], 4),
        "test_macro_f1": round(test_metrics["macro_f1"], 4),
        "test_top3_accuracy": round(test_metrics["top3_accuracy"], 4),
        "history": history,
        "y_true": test_metrics["y_true"],
        "y_pred": test_metrics["y_pred"],
        "labels": labels,
        "checkpoint": str(ckpt_path),
    }


def evaluate_crnn(
    model: HandwritingCRNN,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    use_beam_search: bool = False,
    max_beam_samples: int = 300,
) -> dict[str, Any]:
    """Evaluate CRNN with CTC Loss, Character Error Rate (CER), Word Error Rate (WER), and Exact Match."""
    model.eval()
    ctc_loss_fn = nn.CTCLoss(blank=CTC_BLANK_IDX, zero_infinity=True)
    total_loss = 0.0
    total_items = 0

    total_char_edits = 0
    total_chars = 0
    total_word_edits = 0
    total_words = 0
    exact_matches = 0

    sample_gallery: list[dict[str, Any]] = []

    with torch.no_grad():
        for imgs, targets_concat, input_lengths, target_lengths, gt_texts in loader:
            imgs = imgs.to(device)
            targets_concat = targets_concat.to(device)
            log_probs = model(imgs)  # (T, B, C)
            loss = ctc_loss_fn(log_probs, targets_concat, input_lengths, target_lengths)
            bs = imgs.size(0)
            total_loss += float(loss.item()) * bs
            total_items += bs

            greedy_outs = ctc_greedy_decode(log_probs, CRNN_IDX_TO_CHAR, blank_idx=CTC_BLANK_IDX)
            for i, (pred_text, conf, _) in enumerate(greedy_outs):
                gt = gt_texts[i]
                if use_beam_search and total_items - bs + i < max_beam_samples:
                    pred_text, conf = ctc_beam_search_decode(
                        log_probs[:input_lengths[i], i, :],
                        CRNN_IDX_TO_CHAR,
                        beam_width=6,
                        blank_idx=CTC_BLANK_IDX,
                    )

                total_char_edits += levenshtein_distance(pred_text, gt)
                total_chars += max(1, len(gt))
                pred_words = pred_text.split()
                gt_words = gt.split()
                total_word_edits += levenshtein_distance(pred_words, gt_words)
                total_words += max(1, len(gt_words))
                if pred_text == gt:
                    exact_matches += 1

                if len(sample_gallery) < 8:
                    sample_gallery.append({
                        "image": imgs[i, 0].cpu().numpy(),
                        "gt": gt,
                        "pred": pred_text,
                        "conf": conf,
                    })

    cer = total_char_edits / max(1, total_chars)
    wer = total_word_edits / max(1, total_words)
    seq_acc = exact_matches / max(1, total_items)
    return {
        "loss": total_loss / max(1, total_items),
        "cer": cer,
        "wer": wer,
        "seq_accuracy": seq_acc,
        "sample_gallery": sample_gallery,
    }


def train_crnn_model(
    epochs: int = 12,
    batch_size: int = 64,
    train_samples: int = 18000,
    val_samples: int = 1800,
    test_samples: int = 2000,
    lr: float = 1.5e-3,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Train and evaluate HandwritingCRNN for word & sentence recognition."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = DATASET_CONFIGS["crnn_word"]
    ckpt_path: Path = cfg["checkpoint"]

    print(f"\n=== Training HandwritingCRNN ({epochs} epochs, {train_samples} synthetic strips/epoch, device={device}) ===")
    train_loader, val_loader, test_loader = build_crnn_dataloaders(
        batch_size=batch_size,
        train_samples=train_samples,
        val_samples=val_samples,
        test_samples=test_samples,
        seed=SEED,
    )

    model = HandwritingCRNN(num_classes=CRNN_NUM_CLASSES).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"CRNN parameters: {n_params:,}")

    ctc_loss_fn = nn.CTCLoss(blank=CTC_BLANK_IDX, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=lr,
        epochs=epochs,
        steps_per_epoch=len(train_loader),
        pct_start=0.15,
    )

    history: dict[str, list[float]] = {"train_loss": [], "val_loss": [], "val_cer": [], "val_seq_acc": []}
    best_cer = float("inf")
    start_epoch = 1
    latest_path = MODELS_DIR / "crnn_word_latest.pt"
    if latest_path.exists():
        try:
            resume_ckpt = torch.load(latest_path, map_location=device, weights_only=False)
            if resume_ckpt.get("total_epochs") == epochs:
                model.load_state_dict(resume_ckpt["model_state_dict"])
                optimizer.load_state_dict(resume_ckpt["optimizer_state_dict"])
                scheduler.load_state_dict(resume_ckpt["scheduler_state_dict"])
                history = resume_ckpt["history"]
                best_cer = float(resume_ckpt["best_cer"])
                start_epoch = int(resume_ckpt["epoch"]) + 1
                print(f"[CRNN Resume] Resuming from epoch {start_epoch}/{epochs} (best Val CER: {best_cer*100:.2f}%)")
        except Exception:
            pass

    t_start = time.monotonic()

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        ep_loss = 0.0
        ep_items = 0

        pbar = tqdm(train_loader, desc=f"CRNN Epoch {epoch}/{epochs}", leave=False)
        for imgs, targets_concat, input_lengths, target_lengths, _ in pbar:
            imgs = imgs.to(device)
            targets_concat = targets_concat.to(device)
            optimizer.zero_grad(set_to_none=True)
            log_probs = model(imgs)
            loss = ctc_loss_fn(log_probs, targets_concat, input_lengths, target_lengths)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            scheduler.step()

            bs = imgs.size(0)
            ep_loss += float(loss.item()) * bs
            ep_items += bs
            pbar.set_postfix(ctc_loss=f"{ep_loss / ep_items:.4f}")

        train_loss = ep_loss / max(1, ep_items)
        val_metrics = evaluate_crnn(model, val_loader, device, use_beam_search=False)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_metrics["loss"])
        history["val_cer"].append(val_metrics["cer"])
        history["val_seq_acc"].append(val_metrics["seq_accuracy"])

        print(
            f"  CRNN Epoch {epoch:02d}/{epochs:02d} | "
            f"Train CTC: {train_loss:.4f} | Val CTC: {val_metrics['loss']:.4f} | "
            f"Val CER: {val_metrics['cer']*100:.2f}% | Val SeqAcc: {val_metrics['seq_accuracy']*100:.2f}%"
        )

        if val_metrics["cer"] < best_cer:
            best_cer = val_metrics["cer"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_type": "crnn",
                    "dataset_name": "crnn_word",
                    "num_classes": CRNN_NUM_CLASSES,
                    "charset": CRNN_CHARSET,
                    "idx_to_char": CRNN_IDX_TO_CHAR,
                    "norm_mean": NORM_MEAN,
                    "norm_std": NORM_STD,
                    "val_cer": best_cer,
                },
                ckpt_path,
            )

        torch.save(
            {
                "epoch": epoch,
                "total_epochs": epochs,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "history": history,
                "best_cer": best_cer,
            },
            latest_path,
        )

    train_seconds = time.monotonic() - t_start
    best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    test_metrics = evaluate_crnn(model, test_loader, device, use_beam_search=False)

    best_ckpt["params"] = n_params
    best_ckpt["train_seconds"] = round(train_seconds, 2)
    best_ckpt["history"] = history
    best_ckpt["test_cer"] = test_metrics["cer"]
    best_ckpt["test_wer"] = test_metrics["wer"]
    best_ckpt["test_seq_accuracy"] = test_metrics["seq_accuracy"]
    torch.save(best_ckpt, ckpt_path)

    print(
        f"--> CRNN Test CER: {test_metrics['cer']*100:.2f}% | "
        f"WER: {test_metrics['wer']*100:.2f}% | "
        f"Exact Sequence Acc: {test_metrics['seq_accuracy']*100:.2f}% ({train_seconds:.1f}s)"
    )

    return {
        "dataset": "crnn_word",
        "display_name": cfg["name"],
        "model_type": "crnn",
        "num_classes": CRNN_NUM_CLASSES,
        "params": n_params,
        "train_seconds": round(train_seconds, 2),
        "best_val_cer": round(best_cer, 4),
        "test_cer": round(test_metrics["cer"], 4),
        "test_wer": round(test_metrics["wer"], 4),
        "test_seq_accuracy": round(test_metrics["seq_accuracy"], 4),
        "history": history,
        "sample_gallery": test_metrics["sample_gallery"],
        "checkpoint": str(ckpt_path),
    }


def plot_training_curves(results: list[dict[str, Any]]) -> None:
    """Save outputs/training_curves.png showing loss and accuracy/CER across models."""
    char_res = [r for r in results if r["model_type"] != "crnn"]
    crnn_res = [r for r in results if r["model_type"] == "crnn"]

    cols = 2 + (1 if crnn_res else 0)
    fig, axes = plt.subplots(1, cols, figsize=(6 * cols, 4.6), dpi=150)
    if cols == 1:
        axes = [axes]

    # Plot 1: Validation Loss
    ax = axes[0]
    for r in char_res:
        label = f"{r['dataset']} ({r['model_type']})"
        ep = range(1, len(r["history"]["val_loss"]) + 1)
        ax.plot(ep, r["history"]["val_loss"], marker="o", markersize=3, label=label)
    ax.set_title("Character CNN Validation Loss", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    # Plot 2: Validation Accuracy
    ax = axes[1]
    for r in char_res:
        label = f"{r['dataset']} ({r['model_type']})"
        ep = range(1, len(r["history"]["val_acc"]) + 1)
        ax.plot(ep, [v * 100 for v in r["history"]["val_acc"]], marker="o", markersize=3, label=label)
    ax.set_title("Character CNN Validation Accuracy (%)", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    if crnn_res:
        ax = axes[2]
        r = crnn_res[0]
        ep = range(1, len(r["history"]["val_cer"]) + 1)
        ax.plot(ep, [v * 100 for v in r["history"]["val_cer"]], marker="o", color="#f43f5e", label="Val CER (%)")
        ax.plot(ep, [v * 100 for v in r["history"]["val_seq_acc"]], marker="s", color="#10b981", label="Val Seq Acc (%)")
        ax.set_title("CRNN Word/Sentence Sequence Metrics", fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Percentage (%)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)

    plt.tight_layout()
    out = OUTPUTS_DIR / "training_curves.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_confusion_matrices(results: list[dict[str, Any]]) -> None:
    """Save outputs/confusion_matrices.png for MNIST & EMNIST CNN test sets."""
    cnn_results = [r for r in results if r["model_type"] == "cnn"]
    if not cnn_results:
        return

    fig, axes = plt.subplots(1, len(cnn_results), figsize=(7 * len(cnn_results), 6), dpi=150)
    if len(cnn_results) == 1:
        axes = [axes]

    for ax, r in zip(axes, cnn_results):
        cm = confusion_matrix(r["y_true"], r["y_pred"], normalize="true")
        labels = r["labels"]
        if len(labels) <= 15:
            sns.heatmap(cm * 100, annot=True, fmt=".1f", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax, cbar=False)
        else:
            sns.heatmap(cm * 100, annot=False, cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax)
            ax.tick_params(axis="both", labelsize=6)
        ax.set_title(f"{r['display_name']} — CharCNN Test Confusion (%)", fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")

    plt.tight_layout()
    out = OUTPUTS_DIR / "confusion_matrices.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_model_comparison(results: list[dict[str, Any]]) -> None:
    """Save outputs/model_comparison.png comparing BaselineCNN vs CharCNN."""
    char_res = [r for r in results if r["model_type"] != "crnn"]
    if not char_res:
        return

    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=150)
    names = [f"{r['dataset']}\n({r['model_type']})" for r in char_res]
    accs = [r["test_accuracy"] * 100 for r in char_res]
    f1s = [r["test_macro_f1"] * 100 for r in char_res]

    x = np.arange(len(names))
    w = 0.35
    b1 = ax.bar(x - w / 2, accs, w, label="Test Accuracy (%)", color="#38bdf8")
    b2 = ax.bar(x + w / 2, f1s, w, label="Macro-F1 (%)", color="#a78bfa")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.2f}%", (bar.get_x() + bar.get_width() / 2, h), ha="center", va="bottom", fontsize=8)

    ax.set_ylim(0, 108)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("Score (%)")
    ax.set_title("Model Benchmark: BaselineCNN vs Residual SE-CharCNN", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()

    plt.tight_layout()
    out = OUTPUTS_DIR / "model_comparison.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_crnn_gallery(crnn_result: dict[str, Any]) -> None:
    """Save outputs/crnn_predictions.png showing sample CRNN test strip predictions."""
    gallery = crnn_result.get("sample_gallery", [])
    if not gallery:
        return

    n = len(gallery)
    fig, axes = plt.subplots(n, 1, figsize=(10, 1.5 * n), dpi=150)
    if n == 1:
        axes = [axes]

    for ax, item in zip(axes, gallery):
        img = item["image"] * NORM_STD + NORM_MEAN
        ax.imshow(np.clip(img, 0, 1), cmap="gray", aspect="auto")
        ok = item["pred"] == item["gt"]
        color = "#10b981" if ok else "#ef4444"
        ax.set_title(
            f"GT: '{item['gt']}'   |   CRNN Pred: '{item['pred']}'   (conf {item['conf']*100:.1f}%)",
            fontsize=10,
            fontweight="bold",
            color=color,
            loc="left",
        )
        ax.axis("off")

    plt.tight_layout()
    out = OUTPUTS_DIR / "crnn_predictions.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def _try_load_completed_char(
    dataset_name: str,
    model_type: str,
    batch_size: int,
    device: torch.device,
) -> dict[str, Any] | None:
    cfg = DATASET_CONFIGS[dataset_name]
    ckpt_key = "baseline_checkpoint" if model_type == "baseline" else "checkpoint"
    ckpt_path: Path = cfg.get(ckpt_key, MODELS_DIR / f"{dataset_name}_{model_type}_best.pt")
    if not ckpt_path.exists():
        return None
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    if "test_accuracy" not in ckpt or "history" not in ckpt:
        return None
    print(f"\n[Skip-Completed] Reusing {ckpt_path.name} (Test Acc: {ckpt['test_accuracy']*100:.2f}%)")
    _, _, test_loader = build_char_dataloaders(dataset_name=dataset_name, batch_size=batch_size, seed=SEED)
    model = build_model(model_type, num_classes=cfg["num_classes"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    test_metrics = evaluate_classifier(model, test_loader, device)
    return {
        "dataset": dataset_name,
        "display_name": cfg["name"],
        "model_type": model_type,
        "num_classes": cfg["num_classes"],
        "params": ckpt.get("params", sum(p.numel() for p in model.parameters())),
        "train_seconds": ckpt.get("train_seconds", 0.0),
        "best_val_accuracy": round(float(ckpt.get("val_accuracy", 0.0)), 4),
        "test_accuracy": round(test_metrics["accuracy"], 4),
        "test_macro_f1": round(test_metrics["macro_f1"], 4),
        "test_top3_accuracy": round(test_metrics["top3_accuracy"], 4),
        "history": ckpt["history"],
        "y_true": test_metrics["y_true"],
        "y_pred": test_metrics["y_pred"],
        "labels": cfg["labels"],
        "checkpoint": str(ckpt_path),
    }


def _try_load_completed_crnn(
    batch_size: int,
    test_samples: int,
    device: torch.device,
) -> dict[str, Any] | None:
    cfg = DATASET_CONFIGS["crnn_word"]
    ckpt_path: Path = cfg["checkpoint"]
    if not ckpt_path.exists():
        return None
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    if "test_cer" not in ckpt or "history" not in ckpt:
        return None
    print(f"\n[Skip-Completed] Reusing {ckpt_path.name} (Test CER: {ckpt['test_cer']*100:.2f}%)")
    _, _, test_loader = build_crnn_dataloaders(batch_size=batch_size, train_samples=100, val_samples=100, test_samples=test_samples, seed=SEED)
    model = HandwritingCRNN(num_classes=CRNN_NUM_CLASSES).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    test_metrics = evaluate_crnn(model, test_loader, device, use_beam_search=False)
    return {
        "dataset": "crnn_word",
        "display_name": cfg["name"],
        "model_type": "crnn",
        "num_classes": CRNN_NUM_CLASSES,
        "params": ckpt.get("params", sum(p.numel() for p in model.parameters())),
        "train_seconds": ckpt.get("train_seconds", 0.0),
        "best_val_cer": round(float(ckpt.get("val_cer", 0.0)), 4),
        "test_cer": round(test_metrics["cer"], 4),
        "test_wer": round(test_metrics["wer"], 4),
        "test_seq_accuracy": round(test_metrics["seq_accuracy"], 4),
        "history": ckpt["history"],
        "sample_gallery": test_metrics["sample_gallery"],
        "checkpoint": str(ckpt_path),
    }


def _save_progress_summary(results: list[dict[str, Any]], device: torch.device) -> None:
    summary_models = [
        {k: v for k, v in r.items() if k not in ("y_true", "y_pred", "sample_gallery", "labels")}
        for r in results
    ]
    summary = {"device": str(device), "models": summary_models}
    (OUTPUTS_DIR / "metrics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def run_all(
    mnist_epochs: int = 5,
    emnist_epochs: int = 7,
    crnn_epochs: int = 12,
    emnist_dataset: str = "emnist_balanced",
    emnist_max_train: int | None = None,
    crnn_train_samples: int = 12000,
    skip_crnn: bool = False,
    skip_completed: bool = True,
) -> dict[str, Any]:
    """Run the full training, evaluation, and reporting suite."""
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_results: list[dict[str, Any]] = []

    jobs = [
        ("mnist", "baseline", max(4, mnist_epochs - 1), 256, None),
        ("mnist", "cnn", mnist_epochs, 256, None),
        (emnist_dataset, "baseline", max(5, emnist_epochs - 2), 384, emnist_max_train),
        (emnist_dataset, "cnn", emnist_epochs, 384, emnist_max_train),
    ]
    for ds_name, m_type, ep, bs, max_tr in jobs:
        loaded = _try_load_completed_char(ds_name, m_type, bs, device) if skip_completed else None
        if loaded is not None:
            all_results.append(loaded)
        else:
            all_results.append(train_char_model(ds_name, m_type, epochs=ep, batch_size=bs, max_train_samples=max_tr, device=device))
        _save_progress_summary(all_results, device)

    # CRNN Sequence Model for Word & Sentence Recognition
    crnn_res = None
    if not skip_crnn:
        crnn_res = _try_load_completed_crnn(64, 2000, device) if skip_completed else None
        if crnn_res is None:
            crnn_res = train_crnn_model(
                epochs=crnn_epochs,
                train_samples=crnn_train_samples,
                device=device,
            )
        all_results.append(crnn_res)
        _save_progress_summary(all_results, device)

    plot_training_curves(all_results)
    plot_confusion_matrices(all_results)
    plot_model_comparison(all_results)
    if crnn_res is not None:
        plot_crnn_gallery(crnn_res)

    summary_path = OUTPUTS_DIR / "metrics_summary.json"
    print(f"\nSaved metrics summary to {summary_path}")
    return json.loads(summary_path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Handwritten Character & Sequence Recognition models.")
    parser.add_argument("--mnist-epochs", type=int, default=5)
    parser.add_argument("--emnist-epochs", type=int, default=7)
    parser.add_argument("--crnn-epochs", type=int, default=12)
    parser.add_argument("--emnist-dataset", type=str, default="emnist_balanced", choices=["emnist_balanced", "emnist_byclass", "emnist_letters"])
    parser.add_argument("--emnist-max-train", type=int, default=None)
    parser.add_argument("--crnn-train-samples", type=int, default=12000)
    parser.add_argument("--skip-crnn", action="store_true")
    parser.add_argument("--no-skip-completed", action="store_true")
    args = parser.parse_args()

    run_all(
        mnist_epochs=args.mnist_epochs,
        emnist_epochs=args.emnist_epochs,
        crnn_epochs=args.crnn_epochs,
        emnist_dataset=args.emnist_dataset,
        emnist_max_train=args.emnist_max_train,
        crnn_train_samples=args.crnn_train_samples,
        skip_crnn=args.skip_crnn,
        skip_completed=not args.no_skip_completed,
    )


if __name__ == "__main__":
    main()
