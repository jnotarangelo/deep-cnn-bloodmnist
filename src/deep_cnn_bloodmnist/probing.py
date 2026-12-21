"""Linear probing utilities: finding where information is encoded in a network.

Typical usage in a notebook:

    taps = {
        "pool1": (model.feature[2], "max"),
        "pool2": (model.feature[5], "max"),
        "lin1":  (model.classifier[1], "none"),
    }
    table = probe_layers(model, train_loader, val_loader, taps)

"""

import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F

from deep_cnn_bloodmnist.metrics import metrics_from_predictions
from deep_cnn_bloodmnist.utils import get_device, set_seed

@torch.no_grad()
def extract_features(model, loader, taps, max_samples=None, device=None):
    """Capture the activations of several layers in a single pass over `loader`.

    A forward hook is registered on each tapped module; the model runs in eval
    mode and no gradient is computed, so the weights stay frozen.

    Args:
        model: trained model.
        loader: DataLoader yielding ``(images, labels)`` batches.
        taps: dict mapping a name to ``(module, pooling)``. ``pooling`` is
            ``"max"`` or ``"mean"`` for global spatial pooling of convolutional
            maps ``(B, C, H, W) -> (B, C)``, or ``"none"`` to keep the
            activation as-is (vector output, e.g. after a Linear layer).
        max_samples: cap on the number of samples (first batches only).
        device: inference device, defaults to ``get_device()``.

    Returns:
        ``(features, labels)`` where ``features`` is a dict mapping each tap
        name to a ``(N, D)`` float tensor on CPU, and ``labels`` is the
        ``(N,)`` long tensor of class indices (shared by all taps).
    """
    device = device or get_device()
    model.to(device).eval()

    captured = {}

    def make_hook(name):
        def hook(_, __, output):
            captured[name] = output.detach()
        return hook

    handles = [module.register_forward_hook(make_hook(name))
               for name, (module, _) in taps.items()]
    features = {name: [] for name in taps}
    labels = []
    seen = 0
    try:
        for images, batch_labels in loader:
            model(images.to(device))
            for name, (_, pooling) in taps.items():
                activation = captured[name]
                if pooling == "max":
                    activation = activation.amax(dim=(2, 3))
                elif pooling == "mean":
                    activation = activation.mean(dim=(2, 3))
                elif pooling != "none":
                    raise ValueError(f"Unknown pooling: {pooling!r}")
                features[name].append(activation.cpu())
            labels.append(batch_labels.view(-1).cpu())
            seen += len(batch_labels)
            if max_samples is not None and seen >= max_samples:
                break
    finally:
        for handle in handles:
            handle.remove()

    features = {name: torch.cat(chunks) for name, chunks in features.items()}
    labels = torch.cat(labels)
    if max_samples is not None:
        features = {name: f[:max_samples] for name, f in features.items()}
        labels = labels[:max_samples]
    return features, labels


def train_linear_probe(train_features, train_labels, eval_features, eval_labels,
                       n_classes, epochs=500, lr=1e-2, seed=42, device=None):
    """Train a linear probe (a single ``nn.Linear``) on frozen features.

    Features are standardized with the train mean/std, then one linear layer
    is trained with cross-entropy. BloodMNIST is single-label (one class per
    image), unlike the multi-label TP example which used binary cross-entropy.

    Args:
        train_features, eval_features: ``(N, D)`` feature tensors.
        train_labels, eval_labels: ``(N,)`` class-index tensors.
        n_classes: number of output classes of the probe.
        epochs, lr: optimization budget of the probe.
        seed: fixed for reproducible probe initialization.
        device: training device, defaults to ``get_device()``.

    Returns:
        Dict with the trained ``probe``, its ``pred`` (predicted class indices
        on the eval split, e.g. to feed :func:`per_class_f1` or
        ``evaluation.per_class_report``), and its ``f1_macro`` /
        ``balanced_accuracy`` on the eval split (project metrics).
    """
    set_seed(seed)
    device = device or get_device()

    mu = train_features.mean(0)
    sd = train_features.std(0) + 1e-6
    x_train = ((train_features - mu) / sd).to(device)
    x_eval = ((eval_features - mu) / sd).to(device)
    y_train = train_labels.to(device)

    probe = nn.Linear(train_features.shape[1], n_classes).to(device)
    optimizer = torch.optim.Adam(probe.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(epochs):
        optimizer.zero_grad()
        loss_fn(probe(x_train), y_train).backward()
        optimizer.step()

    probe.eval()
    with torch.no_grad():
        pred = probe(x_eval).argmax(dim=1).cpu()
    metrics = metrics_from_predictions(pred, eval_labels)
    return {
        "probe": probe,
        "pred": pred,
        "f1_macro": metrics["f1_macro"],
        "balanced_accuracy": metrics["balanced_accuracy"],
    }


def probe_layers(model, train_loader, eval_loader, taps, n_classes,
                 max_train_samples=3000, epochs=500, lr=1e-2, seed=42, device=None):
    """Train one linear probe per tapped layer and return a comparison table.

    Features are extracted once per split (all taps share the same forward
    passes), then one probe per layer is trained on the train split and
    evaluated on the eval split.

    Args:
        model: trained model (weights stay frozen).
        train_loader, eval_loader: DataLoaders for probe training / evaluation.
        taps: dict mapping a name to ``(module, pooling)``, see
            :func:`extract_features`.
        n_classes: number of classes of the classification task.
        max_train_samples: cap on the number of training samples.
        epochs, lr, seed, device: see :func:`train_linear_probe`.

    Returns:
        A pandas DataFrame with one row per tap: ``layer``, ``dim`` (feature
        dimension), ``f1_macro`` and ``balanced_accuracy`` on the eval split.
    """
    train_features, train_labels = extract_features(
        model, train_loader, taps, max_samples=max_train_samples, device=device)
    eval_features, eval_labels = extract_features(
        model, eval_loader, taps, device=device)

    rows = []
    for name in taps:
        result = train_linear_probe(
            train_features[name], train_labels,
            eval_features[name], eval_labels,
            n_classes=n_classes, epochs=epochs, lr=lr, seed=seed, device=device)
        rows.append({
            "layer": name,
            "dim": train_features[name].shape[1],
            "f1_macro": result["f1_macro"],
            "balanced_accuracy": result["balanced_accuracy"],
        })
    return pd.DataFrame(rows)

def per_class_f1(pred_onehot, target_onehot):
    """Per-class F1 from one-hot predictions/targets (course-TP formula)."""
    tp = (pred_onehot * target_onehot).sum(0)
    fp = (pred_onehot * (1 - target_onehot)).sum(0)
    fn = ((1 - pred_onehot) * target_onehot).sum(0)
    return tp / (tp + 0.5 * (fp + fn) + 1e-9)


def one_vs_rest_probe(Xtr, ytr, Xva, yva, n_classes, epochs=500, lr=1e-2):
    """One binary probe per class: one Linear layer trained with
    BCE on one-hot targets. Returns the per-class F1 vector (no .mean())."""
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xva = (Xtr - mu) / sd, (Xva - mu) / sd
    Ytr = F.one_hot(ytr.long(), n_classes).float()
    lin = nn.Linear(Xtr.shape[1], n_classes)
    opt = torch.optim.Adam(lin.parameters(), lr=lr)
    for _ in range(epochs):
        opt.zero_grad()
        F.binary_cross_entropy_with_logits(lin(Xtr), Ytr).backward()
        opt.step()
    with torch.no_grad():
        p = (lin(Xva) > 0).float()
    Yva = F.one_hot(yva.long(), n_classes).float()
    return per_class_f1(p, Yva)
