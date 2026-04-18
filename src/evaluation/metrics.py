"""
Evaluation metrics for music genre classification.
====================================================
Computes: accuracy, F1 (macro/weighted), per-class precision/recall,
confusion matrix, and top-k accuracy.
"""

import torch
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report,
)


def compute_metrics(
    logits: torch.Tensor,
    labels: torch.Tensor,
    prefix: str = "val",
    genre_names: list[str] | None = None,
) -> dict:
    """Compute comprehensive classification metrics.

    Parameters
    ----------
    logits : (N, C) raw model outputs
    labels : (N,) integer ground truth labels
    prefix : str for metric key naming
    genre_names : optional class names for per-class reporting

    Returns
    -------
    metrics : dict[str, float | np.ndarray]
    """
    preds = logits.argmax(dim=-1).numpy()
    labels_np = labels.numpy()
    probs = torch.softmax(logits, dim=-1).numpy()

    metrics = {
        f'{prefix}/accuracy': accuracy_score(labels_np, preds),
        f'{prefix}/f1_macro': f1_score(labels_np, preds, average='macro', zero_division=0),
        f'{prefix}/f1_weighted': f1_score(labels_np, preds, average='weighted', zero_division=0),
        f'{prefix}/precision_macro': precision_score(labels_np, preds, average='macro', zero_division=0),
        f'{prefix}/recall_macro': recall_score(labels_np, preds, average='macro', zero_division=0),
    }

    # Top-3 accuracy
    n_classes = logits.shape[1]
    k = min(3, n_classes)
    topk_preds = logits.topk(k, dim=-1).indices.numpy()
    topk_correct = sum(1 for i, l in enumerate(labels_np) if l in topk_preds[i])
    metrics[f'{prefix}/top{k}_accuracy'] = topk_correct / len(labels_np)

    # Confusion matrix
    cm = confusion_matrix(labels_np, preds)
    metrics[f'{prefix}/confusion_matrix'] = cm

    # Per-class metrics
    per_class_f1 = f1_score(labels_np, preds, average=None, zero_division=0)
    for i, f1_val in enumerate(per_class_f1):
        name = genre_names[i] if genre_names and i < len(genre_names) else str(i)
        metrics[f'{prefix}/f1_{name}'] = f1_val

    return metrics


def print_classification_report(
    logits: torch.Tensor,
    labels: torch.Tensor,
    genre_names: list[str],
):
    """Print a formatted classification report."""
    preds = logits.argmax(dim=-1).numpy()
    labels_np = labels.numpy()

    report = classification_report(
        labels_np, preds, target_names=genre_names, digits=4
    )
    print("\n" + "=" * 60)
    print("  CLASSIFICATION REPORT")
    print("=" * 60)
    print(report)
    print("=" * 60 + "\n")
