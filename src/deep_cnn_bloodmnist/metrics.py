from datetime import datetime
from pathlib import Path

import torch
from sklearn.metrics import balanced_accuracy_score, f1_score
from torch import nn
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm


def accuracy(output, target):
    """Accuracy from raw logits. Kept for the notebooks' final test evaluation."""
    target = target.view(-1)
    return (output.argmax(dim=1) == target).float().mean()


def compute_metrics(output, target) -> dict:
    """Metrics from raw logits.

    output: (N, C) logits — dim 0 = samples of the batch, dim 1 = classes.
    target: (N,) class indices (view(-1) flattens e.g. (N, 1) -> (N,)).
    """
    return metrics_from_predictions(output.argmax(dim=1), target)


def metrics_from_predictions(pred, target) -> dict:
    """Macro-F1 and balanced accuracy from predictions pred (N,) and labels target (N,).

    Both vectors are 1-D of length N (one class index per sample), so every metric
    reduces along the only dimension, dim 0. Macro-F1 averages the per-class F1 over
    the C classes with equal weight; balanced accuracy is the mean of the per-class
    recalls. Computed on the whole epoch at once, not averaged per batch (F1 is a
    ratio of counts, so averaging batch F1s would not give the global F1).
    """
    target = target.view(-1)
    y_true = target.cpu().numpy()
    y_pred = pred.cpu().numpy()
    return {
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
    }

