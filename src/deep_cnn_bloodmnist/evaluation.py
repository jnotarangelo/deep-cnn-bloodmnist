"""Reusable model evaluation helpers for notebooks."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import classification_report, confusion_matrix

from deep_cnn_bloodmnist.data import CLASS_NAMES


def predict(model, loader, device):
    """Return labels, predicted classes, and class probabilities as NumPy arrays.

    Args:
        model: PyTorch model returning one logit per class.
        loader: DataLoader yielding ``(images, labels)`` batches.
        device: Device on which inference is performed.

    Returns:
        Tuple ``(y_true, y_pred, y_prob)`` with shapes ``(N,)``, ``(N,)``,
        and ``(N, C)``.
    """
    model.to(device)
    model.eval()

    targets, predictions, probabilities = [], [], []
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images.to(device))
            batch_probabilities = torch.softmax(logits, dim=1)

            targets.append(labels.detach().cpu().numpy().reshape(-1))
            predictions.append(logits.argmax(dim=1).cpu().numpy())
            probabilities.append(batch_probabilities.cpu().numpy())

    return (
        np.concatenate(targets),
        np.concatenate(predictions),
        np.concatenate(probabilities),
    )


def per_class_report(y_true, y_pred, class_names=None):
    """Build a per-class precision, recall, F1-score, and support table."""
    class_names = list(CLASS_NAMES if class_names is None else class_names)
    labels = list(range(len(class_names)))

    report = classification_report(
        np.asarray(y_true).reshape(-1),
        np.asarray(y_pred).reshape(-1),
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    table = pd.DataFrame(report).transpose().loc[
        class_names, ["precision", "recall", "f1-score", "support"]
    ]
    table["support"] = table["support"].astype(int)
    table.index.name = "class"
    return table


def plot_confusion_matrix(
    y_true,
    y_pred,
    class_names=None,
    normalize=False,
    ax=None,
):
    """Plot a confusion matrix and return its Matplotlib Axes.

    Rows represent true classes and columns represent predicted classes. When
    ``normalize=True``, each row sums to one and diagonal values are recalls.
    """
    class_names = list(CLASS_NAMES if class_names is None else class_names)
    labels = list(range(len(class_names)))
    values = confusion_matrix(
        np.asarray(y_true).reshape(-1),
        np.asarray(y_pred).reshape(-1),
        labels=labels,
        normalize="true" if normalize else None,
    )

    if normalize:
        annotation_format = ".2f"
        title = "Row-normalized confusion matrix"
    else:
        annotation_format = "d"
        title = "Confusion matrix"

    if ax is None:
        _, ax = plt.subplots(figsize=(10, 8))

    sns.heatmap(
        values,
        annot=True,
        fmt=annotation_format,
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    plt.setp(ax.get_yticklabels(), rotation=0)
    ax.figure.tight_layout()
    return ax
